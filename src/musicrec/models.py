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


class Favourites:
    """Each user's own most-played items. Only makes sense when repeats count as hits."""

    def fit(self, X: sp.csr_matrix) -> "Favourites":
        self.X = X
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return self.X[users].toarray()
