"""Seeded synthetic clustered datasets with planted structure.

Real embedding collections are not uniformly random: they form clusters
(topics, classes, near-duplicates).  Uniform random points in high
dimensions are almost equidistant, which makes ANN recall look artificially
bad and unrepresentative.  So we plant Gaussian clusters: pick cluster
centres, then sample points around them.  Queries are fresh samples from the
same centres, so a good index should find same-cluster neighbours.
"""

from __future__ import annotations

import numpy as np


def make_clustered(n: int = 2000, dim: int = 32, n_clusters: int = 20,
                   cluster_std: float = 0.35, center_scale: float = 3.0,
                   seed: int = 42, normalize: bool = False):
    """Return ``(vectors, labels, centers)`` with shapes (n,dim), (n,), (c,dim).

    Centres are drawn N(0, center_scale^2 I); each point is its centre plus
    N(0, cluster_std^2 I) noise.  With the defaults centres are well separated
    relative to cluster spread (typical centre distance ~ center_scale*sqrt(2*dim)
    vs typical point-to-centre distance cluster_std*sqrt(dim)).
    """
    if n <= 0 or dim <= 0 or n_clusters <= 0:
        raise ValueError("n, dim and n_clusters must be positive")
    if cluster_std < 0 or center_scale <= 0:
        raise ValueError("cluster_std must be >= 0 and center_scale > 0")
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, center_scale, size=(n_clusters, dim))
    labels = rng.integers(0, n_clusters, size=n)
    vectors = centers[labels] + rng.normal(0.0, cluster_std, size=(n, dim))
    if normalize:
        vectors = _row_normalize(vectors)
        centers = _row_normalize(centers)
    return vectors, labels, centers


def make_queries(n_queries: int, centers, cluster_std: float = 0.35,
                 seed: int = 123, normalize: bool = False):
    """Fresh query points sampled around existing centres -> (queries, labels)."""
    centers = np.asarray(centers, dtype=np.float64)
    if centers.ndim != 2 or n_queries <= 0:
        raise ValueError("centers must be 2-D and n_queries positive")
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, len(centers), size=n_queries)
    queries = centers[labels] + rng.normal(0.0, cluster_std, size=(n_queries, centers.shape[1]))
    if normalize:
        queries = _row_normalize(queries)
    return queries, labels


def make_payloads(labels, prefix: str = "cluster") -> list[dict]:
    """Metadata payloads for filtering demos/tests, one dict per label."""
    return [{"cluster": int(c), "category": f"{prefix}-{int(c)}",
             "even_cluster": bool(int(c) % 2 == 0)} for c in labels]


def _row_normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return m / norms
