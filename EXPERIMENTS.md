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

| Model | Recall@20 | NDCG@20 | Coverage | Entry |
|---|---|---|---|---|
| Random | 0.0003 | 0.0003 | 9.2% | E02 |
| Popular, by listeners (all-time) | 0.0632 | 0.0618 | 0.20% | E02 |
| Popular, by listeners (last 28 days) | 0.0735 | 0.0683 | 0.15% | E02 |
| ItemKNN (k=100, log, all-time profile) | 0.0730 | 0.0727 | 1.08% | E03 |
| **ItemKNN, 30-day half-life profile** | **0.0814** | **0.0810** | 1.56% | E03 |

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

**Library check:** `implicit` CosineRecommender(K=100) on log-weighted input scored 0.0705,
and BM25Recommender(K=100) on counts scored 0.0699. Ours scored 0.0730. They're close, so the
implementation is trusted. The differences come from the rare-artist cutoff and tie handling.

**Conclusions:**
- Item-kNN matches the best baseline on accuracy with 7× the coverage, and it gives
  personal, explainable lists ("because you played…").
- Recency of the user profile is the first significant improvement.
- About a third of discoveries are artists too rare for any collaborative model to recommend.
