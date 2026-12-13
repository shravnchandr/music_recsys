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

## Conventions

- Every model implements `fit(X)` (users × items CSR of play counts) and `score(users)`.
- Standard evaluation: `temporal_split(events, item="artist_id", test_frac=0.1, new_only=True)`,
  top-20, `recommend(..., exclude=split.train)`. Changing the setup counts as a model change and must be logged.
- The machine is an 8 GB M1. Batch any users × items scoring, and avoid dense item × item matrices.
- Notebooks are saved with their outputs. Re-run them with
  `uv run jupyter nbconvert --to notebook --execute --inplace notebooks/NN_*.ipynb`.
