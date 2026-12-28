"""Exact brute-force kNN index — the ground truth every ANN index is
measured against.  O(n * dim) per query, perfectly accurate."""

from __future__ import annotations

import numpy as np

from .base import BaseIndex
from .metrics import batch_distances


class ExactIndex(BaseIndex):
    kind = "exact"

    def __init__(self, dim: int, metric: str = "cosine"):
        super().__init__(dim, metric)
        self._matrix: np.ndarray | None = None  # cached vstack, invalidated on add

    def add(self, vector_id, vector, payload=None) -> None:
        self._register(vector_id, vector, payload)
        self._matrix = None

    def search(self, query, k: int = 10, predicate=None):
        """Return [(id, distance), ...] best-first, at most k entries
        (fewer if k > n or a predicate filters some out).

        Metadata filtering here is exact: the predicate is applied to every
        stored payload before ranking, so filtered results are still the
        true nearest neighbours among matching items.
        """
        q = self._check_search(query, k)
        if self._matrix is None:
            self._matrix = np.vstack(self.vectors)
        dists = batch_distances(q, self._matrix, self.metric)
        return self._format(range(len(self)), dists, k, predicate)

    def to_dict(self) -> dict:
        return self._state()

    @classmethod
    def from_dict(cls, state: dict) -> "ExactIndex":
        idx = cls(state["dim"], state["metric"])
        idx._restore_state(state)
        return idx
