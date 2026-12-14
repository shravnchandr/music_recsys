# CLAUDE.md

Music recommendation research on real listening data. Python 3.12 with uv; the package is
`musicrec` (`src/musicrec/`), and the experiments live in numbered notebooks.

## Ground rules

- **Log every model change in `EXPERIMENTS.md`**: what changed, the settings, the results
  table, a significance check where one applies, and the conclusion. Update the scoreboard at the top.
- **Commit in small, logical pieces**, with scripts committed before the notebooks that use them.
- **Never commit `data/`** (large, and licensed for non-commercial use) or trained models.
- Approach: build each model from scratch first, then compare with a library implementation.
  Keep notebooks explanatory, since they're also for learning.
- Report results honestly. A difference counts only if `evaluate.paired_ci` excludes zero.
- **Tune settings on `evaluate.validation_split` only.** Evaluate each chosen model once on
  the test split. Choosing by test score overfits the test set; it happened once (E03) and was corrected in E04.

## Datasets (Kaggle refs)

| Use | Kaggle dataset | Notes |
|---|---|---|
| Main listening data | `japarra27/lastfm-dataset` | Last.fm-1K, md5-identical to the original |
| Artist metadata for bias analysis | `pieca111/music-artists-popularity` | Country, tags, global Last.fm listeners; joins on MusicBrainz id |
| Spotify artists and tracks for bias analysis | `yamaerenay/spotify-dataset-19212020-600k-tracks` | Followers, popularity, genres, audio features; joins on artist name |
| Playlists | `himanshuwagh/spotify-million` | Million Playlist Dataset mirror. Non-commercial research use only (user's decision, 2026-12-13) |
| Skip behaviour (sample) | `frasonfrancis/spotify-skip-action-datasets` | The official MSSD mini sample only; the full MSSD isn't publicly downloadable |

## Conventions

- Every model implements `fit(X)` (users × items CSR of play counts) and `score(users)`.
- Standard evaluation: `temporal_split(events, item="artist_id", test_frac=0.1, new_only=True)`,
  top-20, `recommend(..., exclude=split.train)`. Changing the setup counts as a model change and must be logged.
- The machine is an 8 GB M1. Batch any users × items scoring, and avoid dense item × item matrices.
- **Run notebooks on Kaggle**, not locally: `uv run python scripts/kaggle_run.py run notebooks/NN_*.ipynb`
  (add `--no-sync` if `src/` hasn't changed since the last sync). It saves the executed notebook,
  with outputs, over the local file. Kaggle logs and staging live in `build/kaggle/` (git-ignored).
  The user prefers not to keep datasets locally.
- **Quick local tests** use the 100-user sample in `data/lastfm1k-sample/` (22 MB, from
  `scripts/make_sample.py`): `MUSICREC_CACHE_DIR=data/lastfm1k-sample uv run python …`.
  Sample numbers are for smoke tests only. Report results only from Kaggle runs on the full data.
  The full data isn't kept locally (deleted 2026-12-13). Rebuilding the sample needs it
  downloaded again first (README, "run locally"). The sample's ids match the full data's.
- The Kaggle CLI runs through `uvx --python 3.12 --with six kaggle …`, and isn't a project dependency.
- New datasets: use a Kaggle copy when one exists and verify it against the original (md5 or
  row counts), or have a Kaggle job download it from the source.
