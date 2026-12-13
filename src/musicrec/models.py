"""Recommenders. Each one has the same two methods:

    fit(X)          X is a users × items CSR matrix of play counts (the training data)
    score(users)    returns a (len(users), n_items) array; higher means "recommend more"

Later notebooks add item-item CF, ALS, BPR and sequential models here.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


class Random:
    """Uniformly random scores. The floor: anything should beat this."""

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def fit(self, X: sp.csr_matrix) -> "Random":
        self.n_items = X.shape[1]
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return self.rng.random((len(users), self.n_items), dtype=np.float32)


class Popularity:
    """Everyone gets the same list: the most popular items.

    by="plays"  total play count. Heavy listeners dominate it.
    by="users"  number of distinct listeners. One vote per person.
    """

    def __init__(self, by: str = "users"):
        assert by in ("plays", "users")
        self.by = by

    def fit(self, X: sp.csr_matrix) -> "Popularity":
        counts = X.sum(axis=0) if self.by == "plays" else (X > 0).sum(axis=0)
        self.pop = np.asarray(counts, dtype=np.float32).ravel()
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return np.broadcast_to(self.pop, (len(users), len(self.pop)))


def weight(X: sp.csr_matrix, how: str) -> sp.csr_matrix:
    """How much one user's plays of an item should count.

    count   raw play counts: someone who played an artist 3,000 times dominates
    log     log(1 + plays): more plays still mean more, with diminishing returns
    binary  1 if played at all
    """
    W = X.astype(np.float32, copy=True)
    if how == "log":
        W.data = np.log1p(W.data)
    elif how == "binary":
        W.data[:] = 1
    elif how != "count":
        raise ValueError(how)
    return W


class ItemKNN:
    """Item-item collaborative filtering: "people who played X also played Y".

    1. Represent each item by its column of the users × items matrix: who played it.
    2. Similarity of two items = cosine of the angle between those columns.
    3. Keep only each item's k nearest neighbours (smaller, faster, and less noisy).
    4. A user's score for item j = sum over items i they played of weight(u, i) × sim(i, j).

    min_users  ignore items with fewer listeners: their similarities are mostly chance
    shrink     damp similarities built on few co-listeners: sim × co / (co + shrink)
    """

    def __init__(self, k: int = 100, weighting: str = "log", min_users: int = 5, shrink: float = 0.0, block: int = 2048):
        self.k, self.weighting, self.min_users, self.shrink, self.block = k, weighting, min_users, shrink, block

    def fit(self, X: sp.csr_matrix) -> "ItemKNN":
        n_items = X.shape[1]
        self.W = weight(X, self.weighting)
        listeners = np.asarray((X > 0).sum(axis=0)).ravel()
        self.items = np.flatnonzero(listeners >= self.min_users)   # model ids → real item ids

        # Dense users × kept-items matrix. Only 992 users, so this is small (≈ 100 MB).
        D = self.W[:, self.items].toarray()
        D /= np.linalg.norm(D, axis=0, keepdims=True)              # unit columns: dot = cosine
        B = (D > 0).astype(np.float32) if self.shrink else None    # for co-listener counts

        m, k = len(self.items), min(self.k, len(self.items) - 1)
        rows, cols, vals = [], [], []
        for start in range(0, m, self.block):
            stop = min(start + self.block, m)
            sim = D[:, start:stop].T @ D                           # (block × m) cosines
            if self.shrink:
                co = B[:, start:stop].T @ B                        # users who played both
                sim *= co / (co + self.shrink)
            sim[np.arange(stop - start), np.arange(start, stop)] = 0   # an item isn't its own neighbour
            nn = np.argpartition(-sim, k, axis=1)[:, :k]
            rows.append(np.repeat(np.arange(start, stop), k))
            cols.append(nn.ravel())
            vals.append(np.take_along_axis(sim, nn, 1).ravel())
        rows, cols, vals = (np.concatenate(a) for a in (rows, cols, vals))
        # S[i, j] = similarity of real item i to its neighbour j (zero elsewhere).
        self.S = sp.csr_matrix(
            (vals, (self.items[rows], self.items[cols])), shape=(n_items, n_items), dtype=np.float32
        )
        self.S.eliminate_zeros()
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return (self.W[users] @ self.S).toarray()

    def score_with(self, profile: sp.csr_matrix, users: np.ndarray) -> np.ndarray:
        """Score from a different description of each user, e.g. recency-weighted plays.
        The item similarities stay as fitted, and only "what the user is into" changes."""
        return (weight(profile, self.weighting)[users] @ self.S).toarray()

    def similar(self, item: int, n: int = 10) -> list[tuple[int, float]]:
        """The n items most similar to `item`, with their similarity."""
        row = self.S[item]
        top = np.argsort(-row.data)[:n]
        return [(int(row.indices[t]), float(row.data[t])) for t in top]

    def explain(self, user: int, item: int, n: int = 5) -> list[tuple[int, float]]:
        """Which of the user's items contributed most to recommending `item`."""
        contrib = self.W[user].multiply(self.S[:, item].T).tocsr()
        top = np.argsort(-contrib.data)[:n]
        return [(int(contrib.indices[t]), float(contrib.data[t])) for t in top]


class Favourites:
    """Each user's own most-played items. Only makes sense when repeats count as hits."""

    def fit(self, X: sp.csr_matrix) -> "Favourites":
        self.X = X
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return self.X[users].toarray()
