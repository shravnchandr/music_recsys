# music_recsys

Exploring how music recommenders work, using real listening data. Each model is built from
scratch first, then checked against a library implementation.

Every model change and its results are recorded in [EXPERIMENTS.md](EXPERIMENTS.md).

## Setup

```sh
uv sync
mkdir -p data/raw
curl -fL -A Mozilla/5.0 -o data/raw/lastfm-dataset-1K.tar.gz \
  http://mtg.upf.edu/static/datasets/last.fm/lastfm-dataset-1K.tar.gz   # ~640 MB
uv run jupyter lab notebooks/
```

The first notebook converts the raw TSV to Parquet (`data/lastfm1k/`). That takes about
30 seconds and only happens once. `data/` is git-ignored.

## Layout

| Path | What it is |
|------|------------|
| `src/musicrec/data.py` | Loads Last.fm-1K into integer-keyed Parquet tables and builds the users × items matrix |
| `src/musicrec/evaluate.py` | Temporal test and validation splits, top-k recommendation, metrics and significance tests |
| `src/musicrec/models.py` | Recommenders with a shared `fit(X)` / `score(users)` interface |
| `notebooks/` | One notebook per topic, in order |
| `EXPERIMENTS.md` | Log of every model change, its settings and its results |

## Notebooks

| # | Notebook | Topic |
|---|----------|-------|
| 01 | Explore the data | Sparsity, the long tail, repeat listening, sessions, time of day |
| 02 | Baselines and evaluation | Temporal split, metrics by hand, popularity baselines, why only new artists count |
| 03 | Item-item collaborative filtering | Cosine item-kNN by hand, the knobs, bootstrap significance, recency-weighted profiles, explanations |
| 04 | Matrix factorisation (ALS) | Implicit ALS by hand, validation-only tuning, taste-space map, first popularity-bias measurement |

## Dataset

Last.fm-1K (Òscar Celma, 2010) contains about 19M plays by 992 users between 2005 and
2009, with timestamps, artist and track names, and MusicBrainz ids. Its license allows
non-commercial use.
