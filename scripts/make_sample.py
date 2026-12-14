"""Write a small Last.fm-1K sample for quick local tests.

    uv run python scripts/make_sample.py [--users 100] [--seed 0]
    MUSICREC_CACHE_DIR=data/lastfm1k-sample uv run python -c "from musicrec.data import load; print(load('events').shape)"

Keeps a random subset of users with all their plays, and only the tracks and artists they
played. Ids are unchanged (so they're no longer dense), and `load()` reads the sample like the
full data when MUSICREC_CACHE_DIR points at it. Results on the sample are for smoke tests
only. Real numbers come from Kaggle runs on the full data.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from musicrec import data

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "lastfm1k-sample")
    a = ap.parse_args()

    events, tracks, artists, users = (data.load(n) for n in ["events", "tracks", "artists", "users"])
    keep = np.random.default_rng(a.seed).choice(users["user_id"].to_numpy(), a.users, replace=False)
    ev = events.filter(pl.col("user_id").is_in(keep))
    a.out.mkdir(parents=True, exist_ok=True)
    ev.write_parquet(a.out / "events.parquet")
    users.filter(pl.col("user_id").is_in(keep)).write_parquet(a.out / "users.parquet")
    tracks.filter(pl.col("track_id").is_in(ev["track_id"].unique().implode())).write_parquet(a.out / "tracks.parquet")
    artists.filter(pl.col("artist_id").is_in(ev["artist_id"].unique().implode())).write_parquet(a.out / "artists.parquet")
    size = sum(f.stat().st_size for f in a.out.glob("*.parquet")) / 1e6
    print(f"{a.users} users · {len(ev):,} plays · {size:.0f} MB → {a.out}")


if __name__ == "__main__":
    main()
