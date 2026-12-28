"""HNSW (Hierarchical Navigable Small World) index, from scratch.

Reference: Malkov & Yashunin, "Efficient and robust approximate nearest
neighbor search using Hierarchical Navigable Small World graphs"
(IEEE TPAMI 42(4), 2020; arXiv:1603.09320).

Idea: build a stack of proximity graphs.  Every node lives on layer 0;
a geometrically shrinking subset also lives on layer 1, 2, ...  Search
starts at the sparse top layer, greedily walks to the closest node, drops
a layer, and repeats — like a skip list over geometry.  Upper layers give
long-range shortcuts, layer 0 gives precision.

Level assignment: ``level = floor(-ln(u) / ln(M))`` for u ~ Uniform(0,1),
i.e. P(level >= l) = M^-l, so each layer holds ~1/M of the layer below.

Parameters:
  M               max neighbours per node per layer (2M on layer 0)
  ef_construction candidate-list size while inserting (quality vs build time)
  ef_search       candidate-list size while querying (recall vs latency)

Neighbour selection uses the paper's *simple* heuristic (keep the M closest
candidates).  The paper's diversity heuristic (Algorithm 4) usually gives
slightly better recall on clustered data at extra cost; simple selection is
documented here as a deliberate trade-off and still reaches high recall with
a reasonable ef_search.

Metadata filtering is *post-filtering*: we over-fetch candidates from the
graph, drop those whose payload fails the predicate, and widen the fetch
(up to a full scan of candidates) if too few survive.  That keeps filtered
search correct in count but, unlike exact search, the surviving neighbours
are still approximate.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

from .base import BaseIndex


class HNSWIndex(BaseIndex):
    kind = "hnsw"

    def __init__(self, dim: int, metric: str = "cosine", M: int = 16,
                 ef_construction: int = 200, ef_search: int = 50, seed: int = 42):
        super().__init__(dim, metric)
        if M < 2:
            raise ValueError("M must be >= 2")
        if ef_construction < 1 or ef_search < 1:
            raise ValueError("ef values must be >= 1")
        self.M = int(M)
        self.ef_construction = int(ef_construction)
        self.ef_search = int(ef_search)
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self._mL = 1.0 / math.log(self.M)  # level multiplier, paper §4.1
        self.levels: list[int] = []                       # top level per node
        self.neighbors: list[list[list[int]]] = []        # [node][layer] -> [pos]
        self.entry_point: int | None = None               # position, not id
        self.max_level = -1
        self._norms: list[float] = []                     # cached ||vector||
        self._query_norm_cache: tuple | None = None       # (query array, norm)

    # -- construction -----------------------------------------------------
    def _random_level(self) -> int:
        u = float(self._rng.random())
        while u == 0.0:  # ln(0) guard; probability ~2^-53, but be safe
            u = float(self._rng.random())
        return min(int(math.floor(-math.log(u) * self._mL)), 32)

    def _dist(self, query: np.ndarray, pos: int) -> float:
        # Fast path: vectors were validated on insert, so skip re-validation
        # (this runs millions of times during construction).  Semantics are
        # identical to metrics.distance, including the zero-vector cosine rule.
        v = self.vectors[pos]
        if self.metric == "euclidean":
            diff = query - v
            return float(np.sqrt(diff @ diff))
        if self.metric == "manhattan":
            return float(np.sum(np.abs(query - v)))
        if self.metric == "dot":
            return float(-(query @ v))
        cache = self._query_norm_cache
        if cache is None or cache[0] is not query:
            q_norm = float(np.sqrt(query @ query))
            self._query_norm_cache = (query, q_norm)
        else:
            q_norm = cache[1]
        v_norm = self._norms[pos]
        if q_norm == 0.0 or v_norm == 0.0:
            return 0.0 if q_norm == v_norm else 1.0
        sim = float(query @ v) / (q_norm * v_norm)
        return 1.0 - max(-1.0, min(1.0, sim))

    def _search_layer(self, query, entry_points, ef: int, layer: int):
        """Greedy best-first search of one layer (paper Algorithm 2).

        Returns [(distance, pos), ...] of the ef closest found, best first.
        Two heaps: `candidates` (min-heap, to expand) and `found`
        (max-heap via negated distance, the current ef best).
        """
        visited = set(entry_points)
        candidates: list[tuple[float, int]] = []
        found: list[tuple[float, int]] = []  # (-dist, pos)
        for ep in entry_points:
            d = self._dist(query, ep)
            heapq.heappush(candidates, (d, ep))
            heapq.heappush(found, (-d, ep))
        while candidates:
            d, pos = heapq.heappop(candidates)
            worst = -found[0][0]
            if d > worst and len(found) >= ef:
                break  # nothing left can improve the ef best
            for nb in self.neighbors[pos][layer]:
                if nb in visited:
                    continue
                visited.add(nb)
                nd = self._dist(query, nb)
                if len(found) < ef or nd < -found[0][0]:
                    heapq.heappush(candidates, (nd, nb))
                    heapq.heappush(found, (-nd, nb))
                    if len(found) > ef:
                        heapq.heappop(found)
        return sorted((-neg_d, pos) for neg_d, pos in found)

    def _select_neighbors(self, candidates, m: int):
        """Simple heuristic: the m closest candidates (already best-first)."""
        return [pos for _, pos in candidates[:m]]

    def _prune(self, pos: int, layer: int, m_max: int) -> None:
        nbrs = self.neighbors[pos][layer]
        if len(nbrs) <= m_max:
            return
        ranked = sorted((self._dist(self.vectors[pos], nb), nb) for nb in nbrs)
        self.neighbors[pos][layer] = [nb for _, nb in ranked[:m_max]]

    def add(self, vector_id, vector, payload=None) -> None:
        pos = self._register(vector_id, vector, payload)
        vec = self.vectors[pos]
        self._norms.append(float(np.sqrt(vec @ vec)))
        level = self._random_level()
        self.levels.append(level)
        self.neighbors.append([[] for _ in range(level + 1)])
        if self.entry_point is None:
            self.entry_point, self.max_level = pos, level
            return
        q = self.vectors[pos]
        ep = [self.entry_point]
        # Phase 1: descend layers above the new node's level, ef=1 (greedy).
        for layer in range(self.max_level, level, -1):
            ep = [self._search_layer(q, ep, ef=1, layer=layer)[0][1]]
        # Phase 2: at each shared layer, connect to the M closest found.
        for layer in range(min(level, self.max_level), -1, -1):
            found = self._search_layer(q, ep, ef=self.ef_construction, layer=layer)
            m_max = 2 * self.M if layer == 0 else self.M
            chosen = self._select_neighbors(found, self.M)
            self.neighbors[pos][layer] = list(chosen)
            for nb in chosen:  # bidirectional links, pruned to m_max
                if pos not in self.neighbors[nb][layer]:
                    self.neighbors[nb][layer].append(pos)
                    self._prune(nb, layer, m_max)
            ep = [p for _, p in found]
        if level > self.max_level:
            self.entry_point, self.max_level = pos, level

    # -- search -------------------------------------------------------------
    def search(self, query, k: int = 10, ef_search: int | None = None, predicate=None):
        q = self._check_search(query, k)
        ef = max(self.ef_search if ef_search is None else ef_search, k)
        # Post-filtering needs extra candidates to have k survivors.
        fetch = k if predicate is None else min(len(self), max(k * 10, k + 50))
        while True:
            results = self._search_candidates(q, fetch, max(ef, fetch))
            formatted = self._format([p for _, p in results],
                                     [d for d, _ in results], k, predicate)
            if predicate is None or len(formatted) >= k or fetch >= len(self):
                return formatted
            fetch = min(len(self), fetch * 4)  # widen and retry

    def _search_candidates(self, q, k: int, ef: int):
        ep = [self.entry_point]
        for layer in range(self.max_level, 0, -1):
            ep = [self._search_layer(q, ep, ef=1, layer=layer)[0][1]]
        return self._search_layer(q, ep, ef=max(ef, k), layer=0)[:k]

    # -- introspection / persistence ---------------------------------------
    def stats(self) -> dict:
        per_level: dict[int, int] = {}
        degree_sum, degree_count = 0, 0
        for pos, level in enumerate(self.levels):
            for layer in range(level + 1):
                per_level[layer] = per_level.get(layer, 0) + 1
                degree_sum += len(self.neighbors[pos][layer])
                degree_count += 1
        return {
            "nodes": len(self), "max_level": self.max_level,
            "nodes_per_level": dict(sorted(per_level.items())),
            "avg_degree": degree_sum / degree_count if degree_count else 0.0,
            "total_edges": degree_sum, "M": self.M,
            "ef_construction": self.ef_construction, "ef_search": self.ef_search,
        }

    def memory_bytes(self) -> int:
        edges = sum(len(layer) for node in self.neighbors for layer in node)
        return super().memory_bytes() + edges * 8 + len(self) * 64

    def to_dict(self) -> dict:
        state = self._state()
        state.update({
            "M": self.M, "ef_construction": self.ef_construction,
            "ef_search": self.ef_search, "seed": self.seed,
            "levels": self.levels, "neighbors": self.neighbors,
            "entry_point": self.entry_point, "max_level": self.max_level,
        })
        return state

    @classmethod
    def from_dict(cls, state: dict) -> "HNSWIndex":
        """Restore the exact serialized graph (no rebuild), so search results
        after a round-trip are bit-for-bit the same as before."""
        idx = cls(state["dim"], state["metric"], M=state["M"],
                  ef_construction=state["ef_construction"],
                  ef_search=state["ef_search"], seed=state["seed"])
        idx._restore_state(state)
        idx._norms = [float(np.sqrt(v @ v)) for v in idx.vectors]
        idx.levels = list(state["levels"])
        idx.neighbors = [[list(layer) for layer in node] for node in state["neighbors"]]
        idx.entry_point = state["entry_point"]
        idx.max_level = state["max_level"]
        # Fast-forward the RNG past the draws already consumed, so nodes added
        # after a load get the same levels they would have had without saving.
        for _ in range(len(idx)):
            idx._random_level()
        return idx
