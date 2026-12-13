# Experiments

A running log of every model change, its settings and its results, newest last.

## Standard setup

Unless an entry says otherwise:

- **Data:** Last.fm-1K, 19,150,866 plays, 992 users, 176,892 artists (2005-02 to 2009-06).
- **Split:** temporal. Train on plays before 2009-02-02 16:02 UTC (the 90th percentile of
  timestamps) and test on plays after it.
- **Target:** artists the user had **never** played in training (`new_only=True`). That leaves
  851 test users with a median of 34 new artists each.
- **Ranking:** top 20 per user, excluding artists already played in training.
- **Significance:** paired bootstrap over users, 2,000 resamples, 95% interval (`evaluate.paired_ci`).

## Scoreboard

_No models yet._

---
