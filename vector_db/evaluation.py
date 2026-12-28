"""Recall / latency / memory evaluation against exact ground truth.

recall@k = |approx top-k  ∩  exact top-k| / k, averaged over queries.
It is the standard ANN quality measure: 1.0 means the approximate index
returned exactly the true neighbours (order within the top-k is ignored).
"""

from __future__ import annotations

import time

import numpy as np

from .exact import ExactIndex
from .hnsw import HNSWIndex
from .ivf import IVFIndex


def recall_at_k(approx_results, exact_results, k: int | None = None) -> float:
    """Mean recall@k.  Each result is a list of (id, distance) or bare ids."""
    if len(approx_results) != len(exact_results):
        raise ValueError("approx and exact result lists must align per query")
    if not exact_results:
        raise ValueError("no queries to evaluate")
    scores = []
    for approx, exact in zip(approx_results, exact_results):
        approx_ids = {r[0] if isinstance(r, (tuple, list)) else r for r in approx}
        exact_ids = [r[0] if isinstance(r, (tuple, list)) else r for r in exact]
        denom = k if k is not None else len(exact_ids)
        if denom == 0:
            raise ValueError("k / exact result size must be positive")
        scores.append(len(approx_ids & set(exact_ids[:denom])) / denom)
    return float(np.mean(scores))


def time_search(search_fn, queries) -> dict:
    """Run search_fn(q) per query; return results + mean/p95 latency in ms."""
    results, latencies_ms = [], []
    if len(queries):
        search_fn(queries[0])  # warm-up: caches/JIT-free but avoids first-call skew
    for q in queries:
        start = time.perf_counter()
        results.append(search_fn(q))
        latencies_ms.append((time.perf_counter() - start) * 1000.0)
    lat = np.array(latencies_ms)
    return {"results": results, "mean_ms": float(lat.mean()),
            "p95_ms": float(np.percentile(lat, 95)), "total_ms": float(lat.sum())}


def evaluate_index(index, queries, exact_results, k: int = 10, **search_kwargs) -> dict:
    timed = time_search(lambda q: index.search(q, k=k, **search_kwargs), queries)
    return {"recall_at_k": recall_at_k(timed["results"], exact_results, k),
            "mean_ms": timed["mean_ms"], "p95_ms": timed["p95_ms"],
            "memory_bytes": index.memory_bytes()}


def benchmark(vectors, queries, k: int = 10, metric: str = "cosine",
              payloads=None, ef_values=(10, 50, 200), nprobe_values=(1, 4, 16),
              nlist: int = 32, seed: int = 42) -> list[dict]:
    """Build exact/HNSW/IVF on the same data and sweep ef_search / nprobe.

    Returns one row dict per configuration: index, setting, recall_at_k,
    mean_ms, p95_ms, memory_bytes, build_ms.
    """
    vectors = np.asarray(vectors, dtype=np.float64)
    dim = vectors.shape[1]
    rows: list[dict] = []

    def timed_build(index):
        start = time.perf_counter()
        index.add_many(vectors, payloads=payloads)
        if isinstance(index, IVFIndex):
            index.build()
        return (time.perf_counter() - start) * 1000.0

    exact = ExactIndex(dim, metric)
    build_ms = timed_build(exact)
    exact_timed = time_search(lambda q: exact.search(q, k=k), queries)
    exact_results = exact_timed["results"]
    rows.append({"index": "exact", "setting": "-", "recall_at_k": 1.0,
                 "mean_ms": exact_timed["mean_ms"], "p95_ms": exact_timed["p95_ms"],
                 "memory_bytes": exact.memory_bytes(), "build_ms": build_ms})

    hnsw = HNSWIndex(dim, metric, seed=seed)
    build_ms = timed_build(hnsw)
    for ef in ef_values:
        row = evaluate_index(hnsw, queries, exact_results, k, ef_search=ef)
        rows.append({"index": "hnsw", "setting": f"ef_search={ef}",
                     "build_ms": build_ms, **row})

    ivf = IVFIndex(dim, metric, nlist=nlist, seed=seed)
    build_ms = timed_build(ivf)
    for nprobe in nprobe_values:
        row = evaluate_index(ivf, queries, exact_results, k, nprobe=nprobe)
        rows.append({"index": "ivf", "setting": f"nprobe={nprobe}",
                     "build_ms": build_ms, **row})
    return rows


def format_benchmark(rows: list[dict], k: int = 10) -> str:
    header = (f"{'index':<8} {'setting':<16} {f'recall@{k}':>9} {'mean ms':>9} "
              f"{'p95 ms':>9} {'build ms':>10} {'memory KB':>10}")
    lines = [header, "-" * len(header)]
    for r in rows:
        lines.append(f"{r['index']:<8} {r['setting']:<16} {r['recall_at_k']:>9.3f} "
                     f"{r['mean_ms']:>9.3f} {r['p95_ms']:>9.3f} "
                     f"{r['build_ms']:>10.1f} {r['memory_bytes'] / 1024:>10.1f}")
    return "\n".join(lines)
