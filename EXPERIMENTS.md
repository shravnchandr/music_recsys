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
- **Tuning (from E04):** settings are chosen on `validation_split`. That split drops the test
  period and cuts the remaining plays at 2008-10-16 19:54 UTC, giving 687 validation users.
  The test set is used once per chosen model.

## Scoreboard

Current numbers (E05 onwards: Kaggle runs, deterministic tie-breaking).

| Model | Recall@20 | NDCG@20 | Coverage | Entry |
|---|---|---|---|---|
| Random | 0.0003 | 0.0003 | 9.2% | E02 |
| Popular, by listeners (all-time) | 0.0631 | 0.0617 | 0.20% | E02, E05 |
| Popular, by listeners (last 28 days) | 0.0738 | 0.0685 | 0.15% | E02, E05 |
| ItemKNN (k=100, log, all-time profile) | 0.0730 | 0.0727 | 1.07% | E03 |
| ItemKNN, 7-day half-life profile (validation-tuned) | 0.0758 | 0.0753 | 2.00% | E04, E05 |
| ~~ItemKNN, 30-day half-life profile~~ (test-tuned, superseded) | ~~0.0814~~ | ~~0.0810~~ | 1.54% | E03 |
| **ALS (64 factors, α=1, λ=10, log)** | **0.0844** | **0.0857** | 1.55% | E04 |

---

## E01 · Data preparation and exploration (notebook 01)

**Data decisions** (`data.prepare_lastfm1k`):
- Item keys use MusicBrainz ids where present. Otherwise they fall back to the names: the
  artist name, or artist + track name for tracks. About 1 in 9 plays has no MBID.
- Dropped 2 plays with impossible timestamps (2010 and 2013; collection ended 2009-06).
- Ids are dense and ordered by popularity (id 0 = most played). Result: 19,150,866 plays,
  992 users, 1,505,209 tracks and 176,892 artists.

**Findings that shape the evaluation:**

| Property | Value | Consequence |
|---|---|---|
| Density, user × artist | 0.52% | Models must generalise across users or items |
| Share of plays going to the top 1% of artists | 63% | Popularity is a strong, uninformative baseline; track coverage |
| Artists with fewer than 5 plays | 52% | Most of the catalogue is barely observed |
| Plays of an artist the user already played | 95% | Test on new artists only, or memorising favourites wins |
| Plays of a track the user already played | 76% | |
| Median session (30-minute gap) | 10 plays | Sequence models are worth trying |
| Next play by the same artist | 48% | Strong local structure |
| Listening by local hour | peaks 15:00–21:00, low ~05:00 | Time of day is a usable signal |

## E02 · Evaluation setup and baselines (notebook 02)

**Change:** introduced the standard setup above (temporal split, new artists only, top 20),
plus `models.Random`, `models.Popularity(by="plays"|"users")` and `models.Favourites`.

| Model | Precision@20 | Recall@20 | Hit rate@20 | NDCG@20 | Coverage |
|---|---|---|---|---|---|
| Random | 0.0003 | 0.0003 | 0.006 | 0.0003 | 9.18% |
| Popular, by plays | 0.0454 | 0.0595 | 0.364 | 0.0563 | 0.13% |
| Popular, by listeners | 0.0529 | 0.0632 | 0.393 | 0.0618 | 0.20% |
| Popular, by listeners, last 7 days | 0.0580 | 0.0713 | 0.443 | 0.0684 | 0.14% |
| **Popular, by listeners, last 28 days** | 0.0592 | **0.0735** | 0.450 | 0.0683 | 0.15% |
| Popular, by listeners, last 90 days | 0.0589 | 0.0728 | 0.447 | 0.0683 | 0.16% |
| Popular, by listeners, last 365 days | 0.0542 | 0.0651 | 0.416 | 0.0634 | 0.17% |

**Repeats counted as hits** (`new_only=False`, already-played artists not excluded):
own favourites 0.552 recall@20 vs popularity 0.232. This confirms the choice to test on new artists only.

**Recall@20 for all-time popularity, by user activity quartile** (lightest → heaviest):
0.098, 0.063, 0.046, 0.046. 61% of users get no hits.

**Conclusions:**
- Counting listeners beats counting plays, because heavy users' niche replays distort play counts.
- Recency helps: a 28-day window is about 16% better than all-time popularity. **It is the baseline to beat.**
- Popularity serves light users. Heavy users have already heard the head, and that's where personalisation must help.
- Capped recall@k dips at small k (it equals precision until k exceeds a user's number of new artists), so read the curve with care.

## E03 · Item-item collaborative filtering (notebook 03)

**Change:** added `models.ItemKNN`: cosine similarity over users × artists columns, the top k
neighbours per artist, and score = weighted profile · S. Defaults are k=100, weighting=log
(log1p of plays), min_users=5 (24,082 artists) and shrink=0. Also added
`models.weight`, `data.decayed_matrix`, `ItemKNN.score_with` and `evaluate.paired_ci`.
Fitting takes about 7 s.

**Default vs baseline:**

| Model | Precision@20 | Recall@20 | Hit rate@20 | NDCG@20 | Coverage |
|---|---|---|---|---|---|
| Popular, last 28 days | 0.0592 | 0.0735 | 0.450 | 0.0683 | 0.15% |
| ItemKNN (defaults) | 0.0658 | 0.0730 | 0.455 | 0.0727 | 1.08% |

Paired bootstrap on recall, ItemKNN minus popular (28d): −0.0005, 95% CI [−0.0094, +0.0079].
**Not significant.** ItemKNN is better for 24.1% of users and worse for 19.0%. The two lists
share 35% of their artists.

**Settings sweep** (one knob at a time from the defaults; recall@20 / coverage):

| Knob | Values → recall@20 (coverage) |
|---|---|
| weighting | count 0.0238 (2.86%) · **log 0.0730** (1.08%) · binary 0.0685 (0.59%) |
| k | 10: 0.0727 · 50: 0.0738 · 100: 0.0730 · 1000: 0.0773 |
| min_users | 2: 0.0724 · 5: 0.0730 · 20: 0.0742 |
| shrink | 0: 0.0730 · 10: 0.0752 · 50: 0.0713 |

Only weighting has a large effect. Raw counts let a single superfan dominate similarities.
The other knobs move results less than the noise (standard error of recall ≈ 0.005).

**Reachability ceiling:** artists below `min_users` can't be recommended. At min_users = 2, 5
and 20, the share of test artists that are reachable is 75%, 64% and 45%. This is the item
cold-start problem.

**Recency-weighted user profiles** (similarities unchanged; each user's plays decay with the given half-life):

| Half-life | Recall@20 | NDCG@20 | Coverage |
|---|---|---|---|
| 7 days | 0.0753 | 0.0747 | 2.02% |
| **30 days** | **0.0814** | **0.0810** | 1.56% |
| 90 days | 0.0788 | 0.0777 | 1.38% |
| 365 days | 0.0750 | 0.0746 | 1.15% |
| none | 0.0730 | 0.0727 | 1.08% |

- 30-day profile vs all-time profile: +0.0084, CI [+0.0045, +0.0124]. **Significant.**
- 30-day profile vs popular (28d): +0.0079, CI [−0.0023, +0.0168]. Not significant (yet).

> **Correction (E04):** the 30-day half-life was chosen by its test score. On the validation
> split the best half-life is 7 days (val recall: 7d 0.0997, 30d 0.0984, 90d 0.0963, 365d 0.0924),
> which scores **0.0753** on test. The 0.0814 figure is test-tuned and superseded.

**Library check:** `implicit` CosineRecommender(K=100) on log-weighted input scored 0.0705,
and BM25Recommender(K=100) on counts scored 0.0699. Ours scored 0.0730. They're close, so the
implementation is trusted. The differences come from the rare-artist cutoff and tie handling.

**Conclusions:**
- Item-kNN matches the best baseline on accuracy with 7× the coverage, and it gives
  personal, explainable lists ("because you played…").
- Recency of the user profile is the first significant improvement.
- About a third of discoveries are artists too rare for any collaborative model to recommend.

## E04 · Matrix factorisation, ALS (notebook 04)

**Change:** added `models.ALS`, implicit-feedback ALS (Hu, Koren & Volinsky 2008) with exact
per-row solves. Confidence is c = 1 + α·r, with r = log1p(plays); min_users=5; 10 iterations
(≈10 s). It provides `fold_in`/`score_with` for scoring alternative user profiles and
`similar` for neighbours by cosine of the factors. Also added `evaluate.validation_split`
and adopted the tuning protocol above.

**Defaults are poor:** factors=64, α=10, λ=0.1 gives test recall@20 0.0654 (coverage 2.3%),
below item-kNN.

**Validation grid** (factors=64, val recall@20):

| α \ λ | 0.1 | 10 | 100 |
|---|---|---|---|
| 0.3 | 0.1070 | 0.1095 | 0.0875 |
| **1** | 0.1081 | **0.1101** | 0.0991 |
| 3 | 0.1047 | 0.1058 | 0.1092 |
| 10 | 0.0892 | 0.0913 | 0.1033 |

Factors at α=1, λ=10: 16 → 0.1020, 32 → 0.1100, 64 → 0.1101, 128 → 0.1053.
**Chosen: factors=64, α=1, λ=10.** The optimum is broad, and α matters most: a high α
over-trusts each play. (An earlier test-set sweep, now discarded, pointed the same way:
α=1 gave 0.0820 against 0.0674 for α=10.)

**Test (evaluated once):**

| Model | Precision@20 | Recall@20 | Hit rate@20 | NDCG@20 | Coverage | Median listeners of recs |
|---|---|---|---|---|---|---|
| Popular, last 28 days | 0.0592 | 0.0735 | 0.450 | 0.0683 | 0.15% | 474 |
| ItemKNN, 7-day profile | 0.0662 | 0.0753 | 0.449 | 0.0747 | 2.02% | 302 |
| **ALS (64, α=1, λ=10)** | 0.0762 | **0.0844** | 0.517 | **0.0857** | 1.56% | 252 |
| `implicit` ALS, same settings | 0.0778 | 0.0849 | 0.517 | 0.0857 | 1.44% | 264 |

- ALS vs popular (28d): +0.0108, CI [+0.0012, +0.0202]. **Significant**, the first model to beat the baseline.
- ALS vs ItemKNN with the 7-day profile: +0.0091, CI [+0.0018, +0.0166]. **Significant.**
- Recency fold-in doesn't help ALS. 7-day profile: 0.0824, −0.0020 [−0.0058, +0.0012].
  30-day profile: 0.0847, +0.0004 [−0.0033, +0.0036]. (Validation: 7d 0.1083, 30d 0.1114, 90d 0.1112, none 0.1101.)
- `implicit` matches ours and fits in 1.7 s against 9.6 s (conjugate gradient in C++ vs exact solves in Python).

**Popularity bias, first measurement:** the artists users actually discovered in the test period
had a median of **14** training listeners, and 18% had **zero**. The models' recommendations
had medians between 252 and 474. Every model is far more mainstream than real discovery.

**Conclusions:**
- Tuned ALS is the best model so far and the first significant win over popularity.
- Tuning on test had inflated the E03 recency result (see the correction there). Validation-only tuning from now on.
- The gap between recommended and discovered popularity motivates the bias work in Part 2.

## E05 · Kaggle runs and deterministic tie-breaking (setup change)

**Change 1: where things run.** Notebooks now run on Kaggle (`scripts/kaggle_run.py`), with the
`musicrec` code uploaded as a private dataset and Last.fm-1K from `japarra27/lastfm-dataset`. All
three raw files are md5-identical to the original download. Kaggle installs numpy 2.5.5, scipy
1.18.1, polars 2.2.0 and implicit 0.7.3, matching `uv.lock` (on Python 3.13; local is 3.12). A
five-model check gave identical results locally and on Kaggle to 4 decimals.

**Change 2: tie-breaking in `evaluate.recommend`.** Before, `np.argpartition` chose among items
tied at the k-th score in a platform-dependent way, and Kaggle and local results differed slightly.
Now ties are ordered by item id. **Item ids are numbered by popularity, so ties resolve towards
more popular artists.** This matters mainly for popularity models with short windows (many equal
counts) and for users whose scores are all zero (ALS: 2 of 687 validation users, whose plays were
all below `min_users`). They now get a popularity fallback instead of an arbitrary list.

**Effect** (notebooks 01–04 re-run on Kaggle; only the following moved):

| Result | Before | After |
|---|---|---|
| Popular, by listeners (all-time) recall@20 | 0.0632 | 0.0631 |
| Popular, last 7 / 28 / 90 / 365 days recall@20 | 0.0713 / 0.0735 / 0.0728 / 0.0651 | 0.0712 / **0.0738** / 0.0727 / 0.0654 |
| Own favourites (repeats counted) recall@20 | 0.5524 | 0.5587 |
| ItemKNN k=10 / min_users=20 recall@20 | 0.0727 / 0.0742 | 0.0755 / 0.0757 |
| ItemKNN 7-day profile, test recall@20 | 0.0753 | **0.0758** |
| ItemKNN vs popular (28d) | −0.0005 [−0.0094, +0.0079] | −0.0008 [−0.0097, +0.0075] |
| ItemKNN 30-day vs popular (28d) | +0.0079 [−0.0023, +0.0168] | +0.0076 [−0.0026, +0.0166] |
| ALS validation grid | best 0.1101 | best 0.1113 (+0.0012 everywhere: the 2 zero-score users) |
| ItemKNN validation half-life (7 / 30 / 90 / 365 days) | 0.0997 / 0.0984 / 0.0963 / 0.0924 | 0.1009 / 0.0996 / 0.0974 / 0.0935 |
| ALS vs popular (28d) | +0.0108 [+0.0012, +0.0202] | +0.0106 [**+0.0009**, +0.0200] |
| ALS vs ItemKNN 7-day | +0.0091 [+0.0018, +0.0166] | +0.0085 [+0.0013, +0.0161] |

**No conclusion changes.** The validation choices are the same (ALS 64/α=1/λ=10, ItemKNN half-life
7 days), and ALS still significantly beats both. ALS's margin over recent popularity is now thin
(the interval's lower end is +0.0009).

**Also added:** `scripts/make_sample.py`, a 100-user local sample (22 MB) for smoke tests only.


## E06 · Popularity bias: exposure, calibration and who is served (notebook 05)

**Change:** no new model. Added `musicrec/bias.py` (artist popularity, head/mid/tail groups,
user mainstreaminess, GAP/ΔGAP, Gini, group CIs) and `evaluate.per_user` (per-user precision,
recall, hit and NDCG). Models: random, recent popularity (28d), ItemKNN 7-day profile, and ALS
(64, α=1, λ=10), as in E04/E05.

**Definitions:** artist popularity = share of users who played the artist in training. The head
is the top artists holding 20% of user-artist listening (645 artists, 0.4%), and the tail is the
bottom 20% (143,412 artists, 81%; median 1 listener). User mainstreaminess = share of the user's
artists in the head. Users split 20/60/20 into niche (178), diverse (519) and mainstream (154).

**Exposure** (share of 17,020 slots):

| Source | Head | Mid | Tail | Gini (≥5 listeners) | Top-100 share | Tail artists recommended |
|---|---|---|---|---|---|---|
| Listening (train) | 0.200 | 0.600 | 0.200 | | | |
| Discovered (test) | 0.121 | 0.568 | 0.311 | | | |
| Random | 0.002 | 0.183 | 0.815 | 0.915 (floor) | 1% | 13,233 |
| Recent popular | 0.994 | 0.006 | 0.000 | 0.997 | 95% | 0 |
| ItemKNN 7d | 0.702 | 0.298 | 0.000 | 0.957 | 48% | 0 |
| ALS | 0.708 | 0.292 | 0.000 | 0.959 | 31% | 0 |

**Calibration, ΔGAP by user group** (mean [95% CI]; 1.0 = recommendations twice as popular as the profile):

| Model | Niche | Diverse | Mainstream |
|---|---|---|---|
| Recent popular | 12.27 [10.40, 14.67] | 3.45 [3.34, 3.58] | 1.54 [1.46, 1.62] |
| ItemKNN 7d | 3.50 [2.51, 5.07] | 1.95 [1.82, 2.08] | 0.94 [0.82, 1.04] |
| ALS | 3.18 [2.32, 4.71] | 1.63 [1.56, 1.70] | 1.03 [0.97, 1.10] |

**Accuracy, niche − mainstream** (difference of group means, bootstrap 95% CI):

| Model | Recall@20 | Precision@20 | Hit rate | NDCG@20 |
|---|---|---|---|---|
| Recent popular | **−0.038 [−0.075, −0.004]** | +0.007 [−0.018, +0.031] | +0.032 [−0.071, +0.135] | −0.016 [−0.049, +0.013] |
| ItemKNN 7d | −0.030 [−0.067, +0.002] | +0.001 [−0.023, +0.025] | +0.064 [−0.044, +0.165] | −0.010 [−0.037, +0.018] |
| ALS | **−0.036 [−0.073, −0.002]** | −0.001 [−0.026, +0.024] | **+0.112 [+0.002, +0.210]** | −0.013 [−0.045, +0.016] |

Niche users discover a median of 87 new artists, diverse users 35 and mainstream users 8. The
share of those that are reachable (≥5 listeners) is 53%, 70% and 85%, and the share that are tail
artists is 42%, 26% and 13%.

**Demographics** (ALS; difference [95% CI]):

| Comparison | Users | Recall@20 | ΔGAP | Mainstreaminess |
|---|---|---|---|---|
| Women − men | 331 vs 434 | −0.005 [−0.024, +0.015] | **−0.75 [−1.42, −0.36]** | **+0.060 [+0.039, +0.082]** |
| Age <25 − 25+ | 143 vs 106 | −0.015 [−0.043, +0.012] | +0.82 [−0.23, +2.77] | +0.019 [−0.020, +0.059] |
| United States − rest of world | 192 vs 237 | +0.011 [−0.016, +0.037] | **−0.50 [−0.73, −0.29]** | **+0.044 [+0.014, +0.075]** |

**Conclusions:**
- No model ever recommends a tail artist, though tail artists are 31% of discoveries.
- Every model is miscalibrated towards popularity, most of all for niche users (ALS ≈ 4× as
  popular as a niche user's own artists, vs 2× for mainstream users). This reproduces Kowald et al. (2020).
- **The "niche users get less accurate recommendations" result depends on the metric.** It holds
  for recall but not for precision or NDCG, and hit rate favours niche users. The recall gap comes
  from niche users discovering about 10× more artists (recall's denominator), not from less precise lists.
- No demographic group has a significant accuracy gap. Men and listeners outside the US are pushed
  significantly further from their taste, which matches their lower mainstreaminess. "Mainstream" is
  defined by a mostly US/UK/European user base, so artist country is the next thing to check.
