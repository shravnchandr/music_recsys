"""Load the Last.fm-1K listening dataset.

Raw data: http://mtg.upf.edu/static/datasets/last.fm/lastfm-dataset-1K.tar.gz
(Celma, "Music Recommendation and Discovery", 2010). It holds about 19M scrobbles from
992 users, 2005-2009. Each row is one play: user, timestamp, artist, track.

`prepare_lastfm1k()` converts the raw TSV once into small integer-keyed Parquet files:

    data/lastfm1k/events.parquet   user_id, ts, track_id, artist_id   (one row per play)
    data/lastfm1k/tracks.parquet   track_id, artist_id, artist, track, plays
    data/lastfm1k/artists.parquet  artist_id, artist, plays
    data/lastfm1k/users.parquet    user_id, user, gender, age, country, registered

Ids are dense integers 0..n-1, numbered by popularity, so id 0 is the most played.
"""

from __future__ import annotations

import os
import tarfile
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp

_PLAYS_TSV = "userid-timestamp-artid-artname-traid-traname.tsv"
_PROFILE_TSV = "userid-profile.tsv"

ON_KAGGLE = Path("/kaggle/input").is_dir()
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW_ARCHIVE = DATA_DIR / "raw" / "lastfm-dataset-1K.tar.gz"


def _find_raw_dir() -> Path:
    """Where the raw TSVs are: $MUSICREC_RAW_DIR, else any attached Kaggle input, else data/raw/."""
    if os.environ.get("MUSICREC_RAW_DIR"):
        return Path(os.environ["MUSICREC_RAW_DIR"])
    if ON_KAGGLE:
        found = sorted(Path("/kaggle/input").rglob(_PLAYS_TSV))
        if found:
            return found[0].parent
    return DATA_DIR / "raw" / "lastfm-dataset-1K"


RAW_DIR = _find_raw_dir()
# The Parquet cache. On Kaggle it goes to /tmp so it isn't saved (and downloaded) as output.
OUT_DIR = Path(os.environ.get("MUSICREC_CACHE_DIR") or ("/tmp/musicrec/lastfm1k" if ON_KAGGLE else DATA_DIR / "lastfm1k"))


def _extract() -> None:
    if (RAW_DIR / _PLAYS_TSV).exists():
        return
    if not RAW_ARCHIVE.exists():
        raise FileNotFoundError(
            f"{RAW_ARCHIVE} not found. Download it with:\n"
            f"  curl -fL -A Mozilla/5.0 -o {RAW_ARCHIVE} "
            "http://mtg.upf.edu/static/datasets/last.fm/lastfm-dataset-1K.tar.gz"
        )
    with tarfile.open(RAW_ARCHIVE) as tar:
        tar.extractall(RAW_ARCHIVE.parent, filter="data")


def prepare_lastfm1k(force: bool = False) -> Path:
    """Convert the raw TSV into Parquet files under data/lastfm1k/. Safe to call twice."""
    if (OUT_DIR / "events.parquet").exists() and not force:
        return OUT_DIR
    _extract()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Track names can contain quote characters, so read without quoting.
    plays = pl.scan_csv(
        RAW_DIR / _PLAYS_TSV,
        separator="\t",
        has_header=False,
        quote_char=None,
        new_columns=["user", "ts", "artist_mbid", "artist", "track_mbid", "track"],
        schema_overrides={c: pl.String for c in ["user", "ts", "artist_mbid", "artist", "track_mbid", "track"]},
        truncate_ragged_lines=True,
    ).with_columns(
        pl.col("ts").str.to_datetime("%Y-%m-%dT%H:%M:%SZ", time_zone="UTC", strict=False),
        # About 1 in 9 plays has no MusicBrainz id. Fall back to the names as the key.
        artist_key=pl.coalesce("artist_mbid", "artist"),
        track_key=pl.coalesce(
            "track_mbid", pl.concat_str("artist", "track", separator="\x1f")
        ),
    ).filter(
        pl.col("ts").is_not_null()
        & pl.col("track").is_not_null()
        # Collection ended in mid-2009. Two plays are stamped 2010 and 2013; drop them.
        & (pl.col("ts") < pl.datetime(2010, 1, 1, time_zone="UTC"))
    )

    artists = (
        plays.group_by("artist_key")
        .agg(pl.col("artist").first(), plays=pl.len())
        .sort("plays", "artist_key", descending=[True, False])
        .with_row_index("artist_id")
        .collect()
    )
    tracks = (
        plays.group_by("track_key")
        .agg(pl.col("artist_key").first(), pl.col("artist").first(), pl.col("track").first(), plays=pl.len())
        .sort("plays", "track_key", descending=[True, False])
        .with_row_index("track_id")
        .collect()
        .join(artists.select("artist_key", "artist_id"), on="artist_key", how="left")
    )
    users = (
        plays.select("user").unique().sort("user").with_row_index("user_id").collect()
    )

    events = (
        plays.select("user", "ts", "track_key", "artist_key")
        .join(users.lazy(), on="user")
        .join(tracks.lazy().select("track_key", "track_id"), on="track_key")
        .join(artists.lazy().select("artist_key", "artist_id"), on="artist_key")
        .select(
            pl.col("user_id").cast(pl.UInt16),
            "ts",
            pl.col("track_id").cast(pl.UInt32),
            pl.col("artist_id").cast(pl.UInt32),
        )
        .sort("user_id", "ts")
    )
    events.sink_parquet(OUT_DIR / "events.parquet")

    tracks.select(
        pl.col("track_id").cast(pl.UInt32), pl.col("artist_id").cast(pl.UInt32), "artist", "track", "plays"
    ).write_parquet(OUT_DIR / "tracks.parquet")
    artists.select(pl.col("artist_id").cast(pl.UInt32), "artist", "plays").write_parquet(
        OUT_DIR / "artists.parquet"
    )

    profile = pl.read_csv(
        RAW_DIR / _PROFILE_TSV, separator="\t", quote_char=None, infer_schema=False,
        new_columns=["user", "gender", "age", "country", "registered"],
    ).with_columns(pl.col("age").cast(pl.Int16, strict=False))
    users.with_columns(pl.col("user_id").cast(pl.UInt16)).join(profile, on="user", how="left").write_parquet(
        OUT_DIR / "users.parquet"
    )
    return OUT_DIR


def load(name: str) -> pl.DataFrame:
    """Load one prepared table: 'events', 'tracks', 'artists' or 'users'."""
    prepare_lastfm1k()
    return pl.read_parquet(OUT_DIR / f"{name}.parquet")


def interaction_matrix(
    events: pl.DataFrame, item: str = "artist_id", n_users: int | None = None, n_items: int | None = None
) -> sp.csr_matrix:
    """Users × items sparse matrix of play counts. This is the input for most CF models."""
    counts = events.group_by("user_id", item).agg(plays=pl.len())
    n_users = n_users or int(events["user_id"].max()) + 1
    n_items = n_items or int(events[item].max()) + 1
    return sp.csr_matrix(
        (
            counts["plays"].to_numpy().astype(np.float32),
            (counts["user_id"].to_numpy().astype(np.int64), counts[item].to_numpy().astype(np.int64)),
        ),
        shape=(n_users, n_items),
    )


def decayed_matrix(
    events: pl.DataFrame, now, half_life_days: float, item: str = "artist_id", shape: tuple[int, int] | None = None
) -> sp.csr_matrix:
    """Like interaction_matrix, but each play counts 0.5 ** (age / half_life) instead of 1.

    A play from `now` counts 1, one from half_life_days earlier counts 0.5, and so on.
    It describes what a user is into *lately* rather than over all time.
    """
    age_days = (now - events["ts"]).dt.total_seconds() / 86400
    w = (
        events.select("user_id", item, w=0.5 ** (age_days / half_life_days))
        .group_by("user_id", item)
        .agg(pl.col("w").sum())
    )
    shape = shape or (int(events["user_id"].max()) + 1, int(events[item].max()) + 1)
    return sp.csr_matrix(
        (
            w["w"].to_numpy().astype(np.float32),
            (w["user_id"].to_numpy().astype(np.int64), w[item].to_numpy().astype(np.int64)),
        ),
        shape=shape,
    )
