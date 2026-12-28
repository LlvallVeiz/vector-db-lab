"""Distance metrics for vectors.

Conventions
-----------
Every metric in this package is expressed as a *distance*: smaller means
more similar.  That lets exact, HNSW and IVF search share one sorting rule.

===========  ============================================  ==================
metric       definition                                    range
===========  ============================================  ==================
cosine       ``1 - (a . b) / (||a|| ||b||)``              [0, 2]
euclidean    ``||a - b||_2``                               [0, inf)
manhattan    ``||a - b||_1``                               [0, inf)
dot          ``-(a . b)``  (negated inner product)         (-inf, inf)
===========  ============================================  ==================

Zero vectors and cosine: the angle of a zero vector is undefined.  We define
similarity 0 (distance 1.0) when exactly one vector is zero, and similarity 1
(distance 0.0) when both are zero, so results are always finite and a zero
vector is never spuriously "closest" to a real vector.
"""

from __future__ import annotations

import numpy as np

METRICS = ("cosine", "euclidean", "manhattan", "dot")


def check_metric(metric: str) -> str:
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; choose from {METRICS}")
    return metric


def _as_vector(v, name: str = "vector") -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _pair(a, b) -> tuple[np.ndarray, np.ndarray]:
    a, b = _as_vector(a, "a"), _as_vector(b, "b")
    if a.shape != b.shape:
        raise ValueError(f"dimension mismatch: {a.shape[0]} vs {b.shape[0]}")
    return a, b


def cosine_similarity(a, b) -> float:
    a, b = _pair(a, b)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    # Clip against floating-point overshoot (e.g. 1.0000000002).
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def cosine_distance(a, b) -> float:
    return 1.0 - cosine_similarity(a, b)


def euclidean_distance(a, b) -> float:
    a, b = _pair(a, b)
    return float(np.linalg.norm(a - b))


def manhattan_distance(a, b) -> float:
    a, b = _pair(a, b)
    return float(np.sum(np.abs(a - b)))


def dot_product(a, b) -> float:
    a, b = _pair(a, b)
    return float(np.dot(a, b))


def dot_distance(a, b) -> float:
    """Negated inner product, so that smaller = more similar."""
    return -dot_product(a, b)


_SCALAR = {
    "cosine": cosine_distance,
    "euclidean": euclidean_distance,
    "manhattan": manhattan_distance,
    "dot": dot_distance,
}


def distance(a, b, metric: str = "cosine") -> float:
    check_metric(metric)
    return _SCALAR[metric](a, b)


def normalize(v) -> np.ndarray:
    """Return a unit-norm copy; a zero vector is returned unchanged."""
    arr = _as_vector(v).copy()
    norm = np.linalg.norm(arr)
    return arr if norm == 0.0 else arr / norm


def batch_distances(query, matrix, metric: str = "cosine") -> np.ndarray:
    """Distances from one query (dim,) to every row of matrix (n, dim) -> (n,)."""
    check_metric(metric)
    q = _as_vector(query, "query")
    m = np.asarray(matrix, dtype=np.float64)
    if m.ndim != 2:
        raise ValueError(f"matrix must be 2-D, got shape {m.shape}")
    if m.shape[1] != q.shape[0]:
        raise ValueError(f"dimension mismatch: query {q.shape[0]} vs matrix {m.shape[1]}")
    if m.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    if metric == "euclidean":
        # ||q-x||^2 = ||q||^2 + ||x||^2 - 2 q.x  (clip tiny negatives from rounding)
        sq = np.sum(q * q) + np.sum(m * m, axis=1) - 2.0 * (m @ q)
        return np.sqrt(np.maximum(sq, 0.0))
    if metric == "manhattan":
        return np.sum(np.abs(m - q), axis=1)
    if metric == "dot":
        return -(m @ q)
    # cosine
    q_norm = np.linalg.norm(q)
    m_norms = np.linalg.norm(m, axis=1)
    denom = q_norm * m_norms
    sims = np.zeros(m.shape[0], dtype=np.float64)
    nonzero = denom > 0.0
    sims[nonzero] = np.clip((m[nonzero] @ q) / denom[nonzero], -1.0, 1.0)
    if q_norm == 0.0:
        sims[m_norms == 0.0] = 1.0  # both zero -> distance 0 (see module docstring)
    return 1.0 - sims


def pairwise_distances(a, b, metric: str = "cosine") -> np.ndarray:
    """Full (len(a), len(b)) distance matrix between two sets of vectors."""
    check_metric(metric)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("both inputs must be 2-D")
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"dimension mismatch: {a.shape[1]} vs {b.shape[1]}")
    if metric == "manhattan":
        return np.sum(np.abs(a[:, None, :] - b[None, :, :]), axis=2)
    if metric == "dot":
        return -(a @ b.T)
    if metric == "euclidean":
        sq = (np.sum(a * a, axis=1)[:, None] + np.sum(b * b, axis=1)[None, :]
              - 2.0 * (a @ b.T))
        return np.sqrt(np.maximum(sq, 0.0))
    # cosine
    a_norms = np.linalg.norm(a, axis=1)
    b_norms = np.linalg.norm(b, axis=1)
    denom = a_norms[:, None] * b_norms[None, :]
    sims = np.zeros_like(denom)
    nonzero = denom > 0.0
    sims[nonzero] = np.clip((a @ b.T)[nonzero] / denom[nonzero], -1.0, 1.0)
    both_zero = (a_norms[:, None] == 0.0) & (b_norms[None, :] == 0.0)
    sims[both_zero] = 1.0
    return 1.0 - sims
