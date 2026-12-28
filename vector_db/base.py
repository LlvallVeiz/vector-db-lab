"""Shared storage/validation for all index types.

An index stores parallel lists: ``ids``, ``vectors`` (list of arrays),
``payloads`` (dict or None) in insertion order.  Insertion order is the
tie-breaker everywhere, so exact search and an ANN index that happens to
scan everything (e.g. IVF with nprobe == nlist) return identical orderings.
"""

from __future__ import annotations

import numpy as np

from .metrics import check_metric


class BaseIndex:
    kind = "base"

    def __init__(self, dim: int, metric: str = "cosine"):
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = int(dim)
        self.metric = check_metric(metric)
        self.ids: list = []
        self.vectors: list[np.ndarray] = []
        self.payloads: list[dict | None] = []
        self._pos: dict = {}  # id -> insertion position

    def __len__(self) -> int:
        return len(self.ids)

    def _validate_vector(self, vector) -> np.ndarray:
        arr = np.asarray(vector, dtype=np.float64)
        if arr.ndim != 1 or arr.shape[0] != self.dim:
            raise ValueError(f"expected vector of dim {self.dim}, got shape {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("vector contains non-finite values")
        return arr.copy()

    def _register(self, vector_id, vector, payload) -> int:
        if vector_id in self._pos:
            raise ValueError(f"duplicate id {vector_id!r}")
        if payload is not None and not isinstance(payload, dict):
            raise TypeError("payload must be a dict or None")
        pos = len(self.ids)
        self.ids.append(vector_id)
        self.vectors.append(self._validate_vector(vector))
        self.payloads.append(dict(payload) if payload is not None else None)
        self._pos[vector_id] = pos
        return pos

    def add(self, vector_id, vector, payload: dict | None = None) -> None:
        raise NotImplementedError

    def add_many(self, vectors, ids=None, payloads=None) -> None:
        vectors = list(vectors)
        if ids is None:
            ids = list(range(len(self.ids), len(self.ids) + len(vectors)))
        ids = list(ids)
        if len(ids) != len(vectors):
            raise ValueError("ids and vectors must have the same length")
        if payloads is not None and len(payloads) != len(vectors):
            raise ValueError("payloads and vectors must have the same length")
        for i, (vid, vec) in enumerate(zip(ids, vectors)):
            self.add(vid, vec, payloads[i] if payloads is not None else None)

    def get(self, vector_id):
        """Return (vector copy, payload copy) for an id, or raise KeyError."""
        pos = self._pos[vector_id]
        payload = self.payloads[pos]
        return self.vectors[pos].copy(), (dict(payload) if payload else None)

    def _check_search(self, query, k: int) -> np.ndarray:
        if len(self) == 0:
            raise ValueError("cannot search an empty index")
        if k <= 0:
            raise ValueError("k must be positive")
        return self._validate_vector(query)

    def _format(self, positions, distances, k, predicate=None):
        """Sort candidate positions by (distance, insertion order), apply an
        optional payload predicate, and return [(id, distance), ...][:k]."""
        order = sorted(zip(distances, positions))  # distance, then insertion pos
        out = []
        for dist, pos in order:
            if predicate is not None and not predicate(self.payloads[pos] or {}):
                continue
            out.append((self.ids[pos], float(dist)))
            if len(out) >= k:
                break
        return out

    def memory_bytes(self) -> int:
        """Rough in-memory footprint: raw vectors + ids/payloads overhead.
        Subclasses add their structure (graph edges / inverted lists)."""
        vec = len(self) * self.dim * 8  # float64
        overhead = len(self) * 128      # ids, payload dicts, list slots (estimate)
        return vec + overhead

    def _state(self) -> dict:
        return {
            "kind": self.kind, "dim": self.dim, "metric": self.metric,
            "ids": list(self.ids),
            "vectors": [v.tolist() for v in self.vectors],
            "payloads": self.payloads,
        }

    def _restore_state(self, state: dict) -> None:
        self.ids = list(state["ids"])
        self.vectors = [np.asarray(v, dtype=np.float64) for v in state["vectors"]]
        self.payloads = state["payloads"]
        self._pos = {vid: i for i, vid in enumerate(self.ids)}
