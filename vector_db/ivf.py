"""IVF (inverted file) index with a k-means coarse quantizer.

Idea (FAISS-style IVF, cf. Jégou et al., "Product quantization for nearest
neighbor search", IEEE TPAMI 2011, for the inverted-file lineage): partition
the space into ``nlist`` Voronoi cells with k-means.  Each cell owns an
inverted list of the vectors assigned to it.  A query only scans the
``nprobe`` cells whose centroids are closest to it, trading recall for speed:
nprobe=1 is fastest and roughest, nprobe=nlist scans everything and is exact.

k-means here is Lloyd's algorithm with k-means++ seeding (Arthur &
Vassilvitskii, 2007): the first centre is uniform-random, each next centre is
sampled with probability proportional to its squared distance to the nearest
already-chosen centre, which spreads centres out and avoids bad local minima.

Metric note: k-means itself optimises Euclidean inertia.  For cosine indexes
vectors are L2-normalised before clustering (on the unit sphere Euclidean
distance is monotone in cosine distance: ||a-b||^2 = 2 - 2cos), and centroids
are re-normalised; final candidate ranking always uses the index metric on
the original stored vectors.
"""

from __future__ import annotations

import numpy as np

from .base import BaseIndex
from .metrics import batch_distances, normalize


def kmeans(vectors, k: int, seed: int = 42, max_iter: int = 100, tol: float = 1e-6):
    """Return (centroids (k,dim), labels (n,), inertia). Deterministic per seed."""
    x = np.asarray(vectors, dtype=np.float64)
    if x.ndim != 2 or len(x) == 0:
        raise ValueError("vectors must be a non-empty 2-D array")
    if k <= 0 or k > len(x):
        raise ValueError(f"k must be in [1, {len(x)}], got {k}")
    rng = np.random.default_rng(seed)
    # --- k-means++ seeding ---
    centroids = [x[int(rng.integers(len(x)))]]
    closest_sq = np.sum((x - centroids[0]) ** 2, axis=1)
    for _ in range(1, k):
        total = closest_sq.sum()
        if total == 0.0:  # all points coincide with chosen centres
            centroids.append(x[int(rng.integers(len(x)))])
        else:
            pick = int(rng.choice(len(x), p=closest_sq / total))
            centroids.append(x[pick])
        closest_sq = np.minimum(closest_sq, np.sum((x - centroids[-1]) ** 2, axis=1))
    centroids = np.array(centroids)
    # --- Lloyd iterations ---
    labels = np.zeros(len(x), dtype=int)
    for _ in range(max_iter):
        dists = np.sum((x[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(dists, axis=1)
        new_centroids = centroids.copy()
        for c in range(k):
            members = x[new_labels == c]
            if len(members):
                new_centroids[c] = members.mean(axis=0)
            else:
                # Empty cluster: restart it at the worst-served point.
                new_centroids[c] = x[int(np.argmax(np.min(dists, axis=1)))]
        shift = float(np.max(np.linalg.norm(new_centroids - centroids, axis=1)))
        centroids, labels = new_centroids, new_labels
        if shift < tol:
            break
    inertia = float(np.sum((x - centroids[labels]) ** 2))
    return centroids, labels, inertia


class IVFIndex(BaseIndex):
    kind = "ivf"

    def __init__(self, dim: int, metric: str = "cosine", nlist: int = 32,
                 nprobe: int = 4, seed: int = 42):
        super().__init__(dim, metric)
        if nlist <= 0 or nprobe <= 0:
            raise ValueError("nlist and nprobe must be positive")
        self.nlist, self.nprobe, self.seed = int(nlist), int(nprobe), seed
        self.centroids: np.ndarray | None = None
        self.lists: list[list[int]] = []   # cell -> insertion positions
        self._trained = False
        self._matrix: np.ndarray | None = None  # cached vstack, invalidated on add

    # -- training / insertion ------------------------------------------------
    def _for_clustering(self, matrix: np.ndarray) -> np.ndarray:
        if self.metric != "cosine":
            return matrix
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return matrix / norms

    def train(self, vectors=None) -> None:
        """Fit the coarse quantizer on `vectors` (default: everything added
        so far) and (re)build the inverted lists from stored vectors."""
        data = np.vstack(self.vectors) if vectors is None else np.asarray(vectors, float)
        if len(data) == 0:
            raise ValueError("cannot train IVF on no vectors")
        k = min(self.nlist, len(data))
        centroids, _, _ = kmeans(self._for_clustering(data), k, seed=self.seed)
        if self.metric == "cosine":
            centroids = np.array([normalize(c) for c in centroids])
        self.centroids = centroids
        self._trained = True
        self.lists = [[] for _ in range(len(centroids))]
        for pos, vec in enumerate(self.vectors):
            self.lists[self._assign(vec)].append(pos)

    def _assign(self, vector: np.ndarray) -> int:
        return int(np.argmin(batch_distances(vector, self.centroids, self.metric)))

    def add(self, vector_id, vector, payload=None) -> None:
        pos = self._register(vector_id, vector, payload)
        self._matrix = None
        if self._trained:
            self.lists[self._assign(self.vectors[pos])].append(pos)
        # Before training, vectors just accumulate; train()/search() builds lists.

    def build(self) -> None:
        if not self._trained:
            self.train()

    # -- search ----------------------------------------------------------------
    def search(self, query, k: int = 10, nprobe: int | None = None, predicate=None):
        """Scan the `nprobe` nearest cells.  Metadata filtering is
        post-filtering over the scanned candidates (see hnsw.py docstring);
        widen nprobe if a selective predicate starves the result."""
        q = self._check_search(query, k)
        self.build()
        probe = min(self.nprobe if nprobe is None else nprobe, len(self.centroids))
        if probe <= 0:
            raise ValueError("nprobe must be positive")
        cell_dists = batch_distances(q, self.centroids, self.metric)
        cells = np.argsort(cell_dists, kind="stable")[:probe]
        positions = [pos for c in cells for pos in self.lists[int(c)]]
        if not positions:
            return []
        if self._matrix is None:
            self._matrix = np.vstack(self.vectors)
        dists = batch_distances(q, self._matrix[positions], self.metric)
        return self._format(positions, dists, k, predicate)

    def stats(self) -> dict:
        sizes = [len(lst) for lst in self.lists]
        return {"nodes": len(self), "nlist": len(self.lists),
                "nprobe": self.nprobe, "trained": self._trained,
                "list_sizes_min": min(sizes) if sizes else 0,
                "list_sizes_max": max(sizes) if sizes else 0,
                "list_sizes_mean": float(np.mean(sizes)) if sizes else 0.0}

    def memory_bytes(self) -> int:
        centroid_bytes = 0 if self.centroids is None else self.centroids.nbytes
        return super().memory_bytes() + centroid_bytes + len(self) * 8

    def to_dict(self) -> dict:
        self.build()
        state = self._state()
        state.update({"nlist": self.nlist, "nprobe": self.nprobe, "seed": self.seed,
                      "centroids": self.centroids.tolist(), "lists": self.lists})
        return state

    @classmethod
    def from_dict(cls, state: dict) -> "IVFIndex":
        idx = cls(state["dim"], state["metric"], nlist=state["nlist"],
                  nprobe=state["nprobe"], seed=state["seed"])
        idx._restore_state(state)
        idx.centroids = np.asarray(state["centroids"], dtype=np.float64)
        idx.lists = [list(lst) for lst in state["lists"]]
        idx._trained = True
        return idx
