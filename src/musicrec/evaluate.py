"""Splitting, top-k recommendation and ranking metrics shared by every model.

Every model in the notebooks gets the same treatment:

    split = temporal_split(events, item="artist_id")   # train on the past, test on the future
    model.fit(split.train)                             # train is a users × items CSR matrix
    recs = recommend(model.score, split.test_users, k=20, exclude=split.train)
    report(recs, split.test, k=20)                     # recall, ndcg, ...

A model is anything with `score(user_ids) -> np.ndarray` of shape (len(user_ids), n_items).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Callable

import numpy as np
import polars as pl
import scipy.sparse as sp

from .data import interaction_matrix


@dataclass
class Split:
    train: sp.csr_matrix     # play counts before the cutoff
    test: sp.csr_matrix      # 1 where the user played the item after the cutoff (the "truth")
    test_users: np.ndarray   # users with at least one test item, the ones we evaluate
    cutoff: datetime


def temporal_split(
    events: pl.DataFrame, item: str = "artist_id", test_frac: float = 0.1, new_only: bool = True
) -> Split:
    """Train on the earliest (1 - test_frac) of plays, test on the rest.

    A random split would leak the future into training. Real recommenders only ever
    know the past, so we cut at a point in time.

    new_only=True keeps only test items the user never played in train. People replay
    the same artists constantly, so "predict what they'll play" is mostly "predict their
    favourites again". new_only measures discovery instead, which is the harder and more
    interesting question.
    """
    n_users = int(events["user_id"].max()) + 1
    n_items = int(events[item].max()) + 1
    cutoff = events["ts"].quantile(1 - test_frac, interpolation="lower")
    train = interaction_matrix(events.filter(pl.col("ts") < cutoff), item, n_users, n_items)
    test = interaction_matrix(events.filter(pl.col("ts") >= cutoff), item, n_users, n_items)
    test.data[:] = 1
    if new_only:
        seen = train.copy()
        seen.data[:] = 1
        test = (test - test.multiply(seen)).tocsr()
        test.eliminate_zeros()
    # Only evaluate users we know something about and who did something new afterwards.
    has_train = np.diff(train.indptr) > 0
    has_test = np.diff(test.indptr) > 0
    test_users = np.flatnonzero(has_train & has_test)
    return Split(train, test, test_users, cutoff)


def recommend(
    score: Callable[[np.ndarray], np.ndarray],
    users: np.ndarray,
    k: int = 20,
    exclude: sp.csr_matrix | None = None,
    batch: int = 256,
) -> np.ndarray:
    """Top-k item ids per user, best first. Items in `exclude` (already heard) are skipped."""
    out = np.empty((len(users), k), dtype=np.int64)
    for start in range(0, len(users), batch):
        u = users[start : start + batch]
        s = np.asarray(score(u), dtype=np.float32).copy()
        if exclude is not None:
            rows, cols = exclude[u].nonzero()
            s[rows, cols] = -np.inf
        top = np.argpartition(-s, k - 1, axis=1)[:, :k]      # the k best, unordered: O(n)
        kth = np.take_along_axis(s, top, 1).min(axis=1)       # the k-th best score per user
        for r in range(len(u)):
            # Everything scoring at least the k-th best, including all items tied with it.
            # Order by score, then by item id, so ties break the same way on every machine
            # (argpartition alone picks among ties in a platform-dependent way).
            cand = np.flatnonzero(s[r] >= kth[r])
            out[start + r] = cand[np.lexsort((cand, -s[r, cand]))[:k]]
    return out


def _hits(recs: np.ndarray, truth: sp.csr_matrix, users: np.ndarray) -> np.ndarray:
    """Boolean (n_users, k): was the j-th recommendation actually played?"""
    return np.asarray(truth[users[:, None], recs].todense()) > 0


def report(recs: np.ndarray, truth: sp.csr_matrix, users: np.ndarray, k: int | None = None) -> dict[str, float]:
    """Ranking metrics averaged over users.

    precision@k  share of the k recommendations that were played
    recall@k     share of the user's new items that we found (capped at k so it can reach 1)
    hit_rate@k   share of users with at least one hit
    ndcg@k       like recall, but a hit at rank 1 is worth more than a hit at rank k
    coverage     share of the whole catalogue that appears in anyone's list
    """
    k = k or recs.shape[1]
    recs = recs[:, :k]
    hits = _hits(recs, truth, users)
    n_true = np.diff(truth.indptr)[users]
    discount = 1 / np.log2(np.arange(2, k + 2))
    dcg = (hits * discount).sum(1)
    ideal = np.cumsum(discount)[np.minimum(n_true, k) - 1]
    return {
        f"precision@{k}": hits.mean(),
        f"recall@{k}": (hits.sum(1) / np.minimum(n_true, k)).mean(),
        f"hit_rate@{k}": hits.any(1).mean(),
        f"ndcg@{k}": (dcg / ideal).mean(),
        "coverage": len(np.unique(recs)) / truth.shape[1],
    }


def per_user_recall(recs: np.ndarray, truth: sp.csr_matrix, users: np.ndarray) -> np.ndarray:
    """recall@k for each user separately, to see who the model works for."""
    hits = _hits(recs, truth, users)
    return hits.sum(1) / np.minimum(np.diff(truth.indptr)[users], recs.shape[1])


def per_user(recs: np.ndarray, truth: sp.csr_matrix, users: np.ndarray) -> dict[str, np.ndarray]:
    """precision, recall, hit and ndcg for each user separately (same definitions as `report`)."""
    k = recs.shape[1]
    hits = _hits(recs, truth, users)
    n_true = np.diff(truth.indptr)[users]
    discount = 1 / np.log2(np.arange(2, k + 2))
    ideal = np.cumsum(discount)[np.minimum(n_true, k) - 1]
    return {"precision": hits.mean(1), "recall": hits.sum(1) / np.minimum(n_true, k),
            "hit": hits.any(1).astype(float), "ndcg": (hits * discount).sum(1) / ideal}


def compare(models: dict, split: Split, k: int = 20, exclude_seen: bool = True) -> pl.DataFrame:
    """Fit each model on split.train, recommend k items per test user, and tabulate metrics."""
    rows = []
    for name, model in models.items():
        model.fit(split.train)
        recs = recommend(model.score, split.test_users, k, exclude=split.train if exclude_seen else None)
        rows.append({"model": name, **{m: round(float(v), 4) for m, v in report(recs, split.test, split.test_users).items()}})
    return pl.DataFrame(rows)


def paired_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict[str, float]:
    """Is model A really better than model B? Bootstrap the per-user difference a - b.

    Resample users with replacement many times and recompute the mean difference. If the
    95% interval excludes 0, the gap is unlikely to be luck in who ended up in the test set.
    """
    d = a - b
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean_diff": round(float(d.mean()), 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4),
            "a_better": round(float((d > 0).mean()), 3), "b_better": round(float((d < 0).mean()), 3)}


def validation_split(events: pl.DataFrame, item: str = "artist_id", test_frac: float = 0.1,
                     val_frac: float = 0.1, new_only: bool = True) -> Split:
    """A split for tuning that never touches the test period.

    Drop the test period, then cut the remaining (training) plays the same way: the last
    `val_frac` of them become the validation target. Pick settings here, then evaluate the
    chosen model once on `temporal_split`. Choosing settings by their test score overfits
    the test set and flatters the winner.
    """
    test_cutoff = events["ts"].quantile(1 - test_frac, interpolation="lower")
    past = events.filter(pl.col("ts") < test_cutoff)
    split = temporal_split(past, item, test_frac=val_frac / (1 - test_frac), new_only=new_only)
    shape = (int(events["user_id"].max()) + 1, int(events[item].max()) + 1)   # same width as the test split
    split.train.resize(shape)
    split.test.resize(shape)
    return split
