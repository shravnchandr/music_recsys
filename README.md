# music_recsys

Exploring how music recommenders work, using real listening data. Each model is built from
scratch first, then checked against a library implementation.

Every model change and its results are recorded in [EXPERIMENTS.md](EXPERIMENTS.md).

## Setup

Notebooks run on Kaggle, so the data never needs to be downloaded locally. Locally you need
[uv](https://docs.astral.sh/uv/) and a Kaggle API token in `~/.kaggle/kaggle.json`.

```sh
uv sync
uv run python scripts/kaggle_run.py run notebooks/04_als.ipynb
```

`kaggle_run.py` uploads `src/musicrec` as a private Kaggle dataset, runs the notebook there
with Last.fm-1K attached ([`japarra27/lastfm-dataset`](https://www.kaggle.com/datasets/japarra27/lastfm-dataset),
which matches the original files by md5), and saves the executed notebook back over the
local copy. Kaggle installs the same numpy, scipy, polars and implicit versions as `uv.lock`,
so results match a local run exactly.

To run locally instead, download the data into `data/raw/` and use Jupyter:

```sh
mkdir -p data/raw
curl -fL -A Mozilla/5.0 -o data/raw/lastfm-dataset-1K.tar.gz \
  http://mtg.upf.edu/static/datasets/last.fm/lastfm-dataset-1K.tar.gz   # ~640 MB
uv run jupyter lab notebooks/
```

## Layout

| Path | What it is |
|------|------------|
| `src/musicrec/data.py` | Loads Last.fm-1K into integer-keyed Parquet tables and builds the users × items matrix |
| `src/musicrec/evaluate.py` | Temporal test and validation splits, top-k recommendation, metrics and significance tests |
| `src/musicrec/models.py` | Recommenders with a shared `fit(X)` / `score(users)` interface |
| `scripts/kaggle_run.py` | Runs a notebook on Kaggle and downloads the executed copy |
| `scripts/make_sample.py` | Writes a small user sample of the data for quick local tests |
| `notebooks/` | One notebook per topic, in order |
| `EXPERIMENTS.md` | Log of every model change, its settings and its results |

## Notebooks

| # | Notebook | Topic |
|---|----------|-------|
| 01 | Explore the data | Sparsity, the long tail, repeat listening, sessions, time of day |
| 02 | Baselines and evaluation | Temporal split, metrics by hand, popularity baselines, why only new artists count |
| 03 | Item-item collaborative filtering | Cosine item-kNN by hand, the knobs, bootstrap significance, recency-weighted profiles, explanations |
| 04 | Matrix factorisation (ALS) | Implicit ALS by hand, validation-only tuning, taste-space map, first popularity-bias measurement |
| 05 | Popularity bias | Exposure of head/mid/tail artists, calibration (ΔGAP) by user group, accuracy gaps and which metric shows them, demographics |

## Dataset

Last.fm-1K (Òscar Celma, 2010) contains about 19M plays by 992 users between 2005 and
2009, with timestamps, artist and track names, and MusicBrainz ids. Its license allows
non-commercial use.
