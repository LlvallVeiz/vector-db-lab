"""Command-line interface: demo / bench / search / plot.

Examples:
    python -m vector_db demo
    python -m vector_db bench --n 5000 --dim 64
    python -m vector_db search --index hnsw --k 5 --category cluster-3
    python -m vector_db plot --out recall_latency.png
"""

from __future__ import annotations

import argparse

import numpy as np

from .dataset import make_clustered, make_payloads, make_queries
from .evaluation import benchmark, evaluate_index, format_benchmark
from .exact import ExactIndex
from .hnsw import HNSWIndex
from .ivf import IVFIndex


def _data(args):
    vectors, labels, centers = make_clustered(
        n=args.n, dim=args.dim, n_clusters=args.clusters, seed=args.seed)
    queries, query_labels = make_queries(args.queries, centers, seed=args.seed + 1)
    return vectors, labels, centers, queries, query_labels


def _build(kind, vectors, labels, args):
    payloads = make_payloads(labels)
    if kind == "exact":
        index = ExactIndex(args.dim, args.metric)
    elif kind == "hnsw":
        index = HNSWIndex(args.dim, args.metric, M=args.M,
                          ef_construction=args.ef_construction,
                          ef_search=args.ef_search, seed=args.seed)
    else:
        index = IVFIndex(args.dim, args.metric, nlist=args.nlist,
                         nprobe=args.nprobe, seed=args.seed)
    index.add_many(vectors, payloads=payloads)
    if isinstance(index, IVFIndex):
        index.build()
    return index


def cmd_demo(args) -> int:
    vectors, labels, _centers, queries, _ql = _data(args)
    print(f"dataset: n={args.n} dim={args.dim} clusters={args.clusters} "
          f"metric={args.metric} seed={args.seed}")
    exact = _build("exact", vectors, labels, args)
    exact_results = [exact.search(q, k=args.k) for q in queries]
    built = {"exact": exact}
    for kind in ("exact", "hnsw", "ivf"):
        index = built[kind] = exact if kind == "exact" else _build(kind, vectors, labels, args)
        stats = evaluate_index(index, queries, exact_results, k=args.k)
        print(f"{kind:<6} recall@{args.k}={stats['recall_at_k']:.3f}  "
              f"mean={stats['mean_ms']:.3f} ms  p95={stats['p95_ms']:.3f} ms  "
              f"memory={stats['memory_bytes'] / 1024:.1f} KB")
        if kind == "hnsw":
            s = index.stats()
            print(f"       hnsw layers={s['nodes_per_level']} "
                  f"avg_degree={s['avg_degree']:.1f} edges={s['total_edges']}")
        if kind == "ivf":
            s = index.stats()
            print(f"       ivf nlist={s['nlist']} nprobe={s['nprobe']} "
                  f"list sizes min/mean/max = {s['list_sizes_min']}/"
                  f"{s['list_sizes_mean']:.1f}/{s['list_sizes_max']}")
    # One concrete query, with a metadata filter, so the output is tangible.
    hnsw = built["hnsw"]
    print(f"\nexample query 0, top-{min(args.k, 5)} (hnsw):")
    for vid, dist in hnsw.search(queries[0], k=min(args.k, 5)):
        print(f"  id={vid:<6} distance={dist:.4f}  payload={hnsw.get(vid)[1]}")
    even = hnsw.search(queries[0], k=min(args.k, 5),
                       predicate=lambda p: p.get("even_cluster"))
    print("same query, filter even_cluster=True:")
    for vid, dist in even:
        print(f"  id={vid:<6} distance={dist:.4f}  payload={hnsw.get(vid)[1]}")
    return 0


def cmd_bench(args) -> int:
    vectors, labels, _c, queries, _ql = _data(args)
    rows = benchmark(vectors, queries, k=args.k, metric=args.metric,
                     payloads=make_payloads(labels), nlist=args.nlist, seed=args.seed)
    print(f"benchmark: n={args.n} dim={args.dim} queries={args.queries} "
          f"k={args.k} metric={args.metric}")
    print(format_benchmark(rows, k=args.k))
    return 0


def cmd_search(args) -> int:
    vectors, labels, _c, queries, query_labels = _data(args)
    index = _build(args.index, vectors, labels, args)
    query = queries[args.query_index % len(queries)]
    predicate = None
    if args.category:
        predicate = lambda p: p.get("category") == args.category  # noqa: E731
    print(f"index={args.index} query #{args.query_index} "
          f"(planted cluster {int(query_labels[args.query_index % len(queries)])})"
          + (f" filter category={args.category}" if args.category else ""))
    for rank, (vid, dist) in enumerate(index.search(query, k=args.k, predicate=predicate), 1):
        print(f"{rank:>3}. id={vid:<6} distance={dist:.4f}  payload={index.get(vid)[1]}")
    return 0


def cmd_plot(args) -> int:
    import matplotlib
    matplotlib.use("Agg")  # headless: save to file, never open a window
    import matplotlib.pyplot as plt

    vectors, labels, centers, queries, _ql = _data(args)
    rows = benchmark(vectors, queries, k=args.k, metric=args.metric,
                     payloads=make_payloads(labels), nlist=args.nlist, seed=args.seed)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for kind, marker in (("exact", "s"), ("hnsw", "o"), ("ivf", "^")):
        pts = [r for r in rows if r["index"] == kind]
        ax1.plot([r["mean_ms"] for r in pts], [r["recall_at_k"] for r in pts],
                 marker=marker, label=kind)
        for r in pts:
            ax1.annotate(r["setting"], (r["mean_ms"], r["recall_at_k"]),
                         fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax1.set_xlabel("mean query latency (ms)")
    ax1.set_ylabel(f"recall@{args.k}")
    ax1.set_title("Recall vs latency (exact / HNSW ef / IVF nprobe)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    # Cluster scatter on the first two dimensions (planted structure).
    scatter = ax2.scatter(vectors[:, 0], vectors[:, 1], c=labels, s=4, cmap="tab20")
    ax2.scatter(centers[:, 0], centers[:, 1], c="black", marker="x", s=60,
                label="centres")
    ax2.set_xlabel("dim 0")
    ax2.set_ylabel("dim 1")
    ax2.set_title(f"Planted clusters (first 2 of {args.dim} dims)")
    ax2.legend()
    fig.colorbar(scatter, ax=ax2, label="cluster")
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"saved plot to {args.out}")
    print(format_benchmark(rows, k=args.k))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vector-db-lab", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, fn in (("demo", cmd_demo), ("bench", cmd_bench),
                     ("search", cmd_search), ("plot", cmd_plot)):
        p = sub.add_parser(name)
        p.add_argument("--n", type=int, default=2000)
        p.add_argument("--dim", type=int, default=32)
        p.add_argument("--clusters", type=int, default=20)
        p.add_argument("--queries", type=int, default=50)
        p.add_argument("--k", type=int, default=10)
        p.add_argument("--metric", default="cosine",
                       choices=["cosine", "euclidean", "manhattan", "dot"])
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--M", type=int, default=16)
        p.add_argument("--ef-construction", type=int, default=200)
        p.add_argument("--ef-search", type=int, default=50)
        p.add_argument("--nlist", type=int, default=32)
        p.add_argument("--nprobe", type=int, default=4)
        p.set_defaults(fn=fn)
    sub.choices["search"].add_argument("--index", default="hnsw",
                                       choices=["exact", "hnsw", "ivf"])
    sub.choices["search"].add_argument("--query-index", type=int, default=0)
    sub.choices["search"].add_argument("--category", default=None,
                                       help="metadata filter, e.g. cluster-3")
    sub.choices["plot"].add_argument("--out", default="recall_latency.png")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
