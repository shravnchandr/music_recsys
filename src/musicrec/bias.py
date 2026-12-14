"""Measuring popularity bias: which artists get exposed, and which users get served well.

Definitions follow the popularity-bias literature, adapted to implicit listening data:

- **Artist popularity** p_i: the share of users who played artist i in training.
- **Artist groups** (Abdollahpouri et al. 2019): sort artists by popularity. The *head* is the
  most popular artists that together hold `head_share` (20%) of all user-artist listening; the
  *tail* is the least popular ones holding the last `tail_share` (20%); the *mid* is the rest.
- **User mainstreaminess**: the share of a user's training artists that are in the head. Users
  are split into *niche* (bottom 20%), *diverse* (middle 60%) and *mainstream* (top 20%), as in
  Abdollahpouri et al. (2021) and Kowald et al. (2020).
- **GAP** (group average popularity, Kowald et al. 2020): the mean popularity of the artists in a
  list. ΔGAP = (GAP(recommendations) − GAP(profile)) / GAP(profile) says how much more
  mainstream a user's recommendations are than their own listening. Zero means calibrated.
- **Gini** of exposure: 0 means every artist is recommended equally often; 1 means one artist gets
  every slot.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import scipy.sparse as sp

GROUPS = ("head", "mid", "tail")
USER_GROUPS = ("niche", "diverse", "mainstream")


def artist_popularity(train: sp.csr_matrix) -> np.ndarray:
    """p_i: the share of users who played each artist in training."""
    return np.asarray((train > 0).sum(axis=0), dtype=np.float64).ravel() / train.shape[0]


def artist_groups(train: sp.csr_matrix, head_share: float = 0.2, tail_share: float = 0.2) -> np.ndarray:
    """Label every artist 0 = head, 1 = mid, 2 = tail. Artists nobody played count as tail."""
    listeners = np.asarray((train > 0).sum(axis=0)).ravel()
    order = np.argsort(-listeners, kind="stable")
    cum = np.cumsum(listeners[order]) / listeners.sum()
    labels = np.empty(len(listeners), dtype=np.int8)
    labels[order] = np.where(cum <= head_share, 0, np.where(cum <= 1 - tail_share, 1, 2))
    labels[order[0]] = 0                                       # the single top artist is always head
    return labels


def mainstreaminess(train: sp.csr_matrix, groups: np.ndarray) -> np.ndarray:
    """Share of each user's training artists that are in the head (NaN for users with no plays)."""
    B = (train > 0).astype(np.float32)
    n = np.asarray(B.sum(axis=1)).ravel()
    head = np.asarray(B @ (groups == 0).astype(np.float32)).ravel()
    with np.errstate(invalid="ignore", divide="ignore"):
        return head / n


def user_groups(ms: np.ndarray, low: float = 0.2, high: float = 0.8) -> np.ndarray:
    """0 = niche (bottom 20% by mainstreaminess), 1 = diverse, 2 = mainstream (top 20%)."""
    ok = ~np.isnan(ms)
    lo, hi = np.quantile(ms[ok], [low, high])
    return np.where(ms <= lo, 0, np.where(ms >= hi, 2, 1)).astype(np.int8)


def profile_gap(train: sp.csr_matrix, pop: np.ndarray, users: np.ndarray) -> np.ndarray:
    """Mean popularity of the artists each user played in training."""
    B = (train[users] > 0).astype(np.float64)
    return np.asarray(B @ pop).ravel() / np.asarray(B.sum(axis=1)).ravel()


def list_gap(recs: np.ndarray, pop: np.ndarray) -> np.ndarray:
    """Mean popularity of each user's recommended artists."""
    return pop[recs].mean(axis=1)


def delta_gap(recs: np.ndarray, train: sp.csr_matrix, pop: np.ndarray, users: np.ndarray) -> np.ndarray:
    """Per user: (GAP(recs) − GAP(profile)) / GAP(profile). Positive means recommendations are more mainstream."""
    prof = profile_gap(train, pop, users)
    return (list_gap(recs, pop) - prof) / prof


def gini(counts: np.ndarray) -> float:
    """Gini coefficient of a non-negative vector (e.g. how often each artist was recommended)."""
    x = np.sort(np.asarray(counts, dtype=np.float64))
    n, total = len(x), x.sum()
    if total == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * total))


def exposure(recs: np.ndarray, n_items: int) -> np.ndarray:
    """How many recommendation slots each artist received across all users."""
    return np.bincount(recs.ravel(), minlength=n_items)


def group_shares(items: np.ndarray, groups: np.ndarray) -> dict[str, float]:
    """Share of a set of artist occurrences that falls in head, mid and tail."""
    g = groups[np.asarray(items).ravel()]
    return {name: float((g == k).mean()) for k, name in enumerate(GROUPS)}


def mean_ci(x: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and bootstrap 95% interval of one group's per-user values."""
    x = np.asarray(x, dtype=np.float64)
    x = x[~np.isnan(x)]
    boots = x[np.random.default_rng(seed).integers(0, len(x), (n_boot, len(x)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)


def by_group(values: dict[str, np.ndarray], labels: np.ndarray, names=USER_GROUPS) -> pl.DataFrame:
    """A table of mean [95% CI] per group for several per-user measures."""
    rows = []
    for k, name in enumerate(names):
        row = {"group": name, "users": int((labels == k).sum())}
        for measure, v in values.items():
            m, lo, hi = mean_ci(v[labels == k])
            row[measure] = f"{m:.4f} [{lo:.4f}, {hi:.4f}]"
        rows.append(row)
    return pl.DataFrame(rows)


def diff_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Difference of means between two independent groups of users, with a bootstrap 95% interval."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    boots = (a[rng.integers(0, len(a), (n_boot, len(a)))].mean(1)
             - b[rng.integers(0, len(b), (n_boot, len(b)))].mean(1))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(a.mean() - b.mean()), float(lo), float(hi)
