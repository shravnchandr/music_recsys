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
