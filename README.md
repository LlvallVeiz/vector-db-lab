# vector-db-lab

An approximate nearest-neighbour (ANN) vector database lab, built from
scratch in pure Python + NumPy. It implements the three index families every
vector database is built on — exact brute-force kNN, **HNSW** graph search,
and **IVF** (inverted file) partitioning — plus the machinery to measure
them honestly: synthetic clustered data, recall/latency/memory evaluation
against exact ground truth, metadata filtering, and JSON persistence.

No ANN library is used; the graph construction, greedy layer search,
k-means++ seeding and Lloyd iterations are all implemented in this repo so
the algorithms can be read, not just called.

## Quick start

Requires Python 3.12, NumPy, and Matplotlib (only for `plot`).

```bash
python -m vector_db demo     # build all three indexes, compare recall/latency
python -m vector_db bench    # sweep HNSW ef_search and IVF nprobe
python -m vector_db search --index hnsw --k 5 --category cluster-10
python -m vector_db plot --out recall_latency.png
# main.py is an equivalent entry point:  python main.py demo
```

Real output from `python -m vector_db demo` (n=2000, dim=32, 20 planted
clusters, cosine, seed=42; latencies vary by machine):

```
dataset: n=2000 dim=32 clusters=20 metric=cosine seed=42
exact  recall@10=1.000  mean=1.912 ms  p95=2.261 ms  memory=750.0 KB
hnsw   recall@10=0.998  mean=0.678 ms  p95=0.927 ms  memory=1281.1 KB
       hnsw layers={0: 2000, 1: 118, 2: 6} avg_degree=24.5 edges=51986
ivf    recall@10=1.000  mean=0.302 ms  p95=0.457 ms  memory=773.6 KB
       ivf nlist=32 nprobe=4 list sizes min/mean/max = 8/62.5/110

example query 0, top-5 (hnsw):
  id=806    distance=0.0051  payload={'cluster': 10, 'category': 'cluster-10', 'even_cluster': True}
  id=1446   distance=0.0065  payload={'cluster': 10, 'category': 'cluster-10', 'even_cluster': True}
  ...
```

And `python -m vector_db bench` — the recall/latency trade-off in one table:

```
index    setting          recall@10   mean ms    p95 ms   build ms  memory KB
-----------------------------------------------------------------------------
exact    -                    1.000     1.840     1.942       15.1      750.0
hnsw     ef_search=10         0.994     0.484     0.697     4833.1     1281.1
hnsw     ef_search=50         0.998     0.677     0.937     4833.1     1281.1
hnsw     ef_search=200        0.998     1.693     2.087     4833.1     1281.1
ivf      nprobe=1             0.844     0.191     0.294      244.0      773.6
ivf      nprobe=4             1.000     0.329     0.501      244.0     773.6
ivf      nprobe=16            1.000     1.068     1.668      244.0     773.6
```

Reading it: probing 1 of 32 IVF cells is ~10× faster than exact but misses
~16% of true neighbours; probing 4 cells recovers all of them on this
well-clustered data. HNSW pays a much larger build cost (graph construction
in pure Python) for sub-millisecond queries at 0.998 recall, and raising
`ef_search` past 50 buys no recall here — only latency.

## Library usage

```python
from vector_db import HNSWIndex, make_clustered, make_payloads, make_queries
from vector_db import save_index, load_index

vectors, labels, centers = make_clustered(n=2000, dim=32, n_clusters=20, seed=42)
queries, _ = make_queries(50, centers, seed=43)

index = HNSWIndex(dim=32, metric="cosine", M=16, ef_construction=200,
                  ef_search=50, seed=42)
index.add_many(vectors, payloads=make_payloads(labels))   # ids default to 0..n-1

index.search(queries[0], k=10)                            # [(id, distance), ...]
index.search(queries[0], k=10, predicate=lambda p: p["even_cluster"])
index.stats()          # nodes per layer, avg degree, total edges

save_index(index, "hnsw.json")                            # vectors+payloads+graph
restored = load_index("hnsw.json")                        # identical search results
```

All indexes share one API: `add(id, vector, payload=None)`,
`add_many(vectors, ids=None, payloads=None)`,
`search(query, k=10, predicate=None) -> [(id, distance), ...]` best-first,
`get(id)`, `stats()` (ANN indexes), `memory_bytes()`. Distances always mean
"smaller is more similar" (see Metrics). `k > n` returns n results;
searching an empty index or with a wrong-dimension vector raises
`ValueError`.

## Theory

### Metrics

| metric | distance | range |
|---|---|---|
| cosine | `1 − (a·b)/(‖a‖‖b‖)` | [0, 2] |
| euclidean | `‖a − b‖₂` | [0, ∞) |
| manhattan | `‖a − b‖₁` | [0, ∞) |
| dot | `−(a·b)` (negated inner product) | (−∞, ∞) |

Zero vectors have no angle, so cosine similarity is defined as 0
(distance 1.0) when exactly one vector is zero and 1 (distance 0.0) when
both are — results stay finite and a zero vector never looks "closest" to a
real one. Scalar, batch (`batch_distances`) and pairwise
(`pairwise_distances`) versions are provided; batch Euclidean uses
`‖q−x‖² = ‖q‖² + ‖x‖² − 2q·x`.

### Exact brute force

Score every stored vector, sort, take top-k: O(n·dim) per query, recall
exactly 1.0. This is the ground truth the ANN indexes are graded against,
and the right choice for small collections.

### HNSW

Malkov & Yashunin, *Efficient and robust approximate nearest neighbor search
using Hierarchical Navigable Small World graphs* (IEEE TPAMI 42(4), 2020;
arXiv:1603.09320).

Every node lives on layer 0; a geometrically shrinking subset also lives on
layers 1, 2, … A node's top level is drawn as

```
level = floor(−ln(u) / ln(M)),   u ~ Uniform(0, 1)
```

so `P(level ≥ l) = M^(−l)` and each layer holds roughly `1/M` of the layer
below (in the demo: 2000 → 118 → 6). Search starts at the entry point on the
sparse top layer, greedily walks to the closest node, drops a layer, and
repeats — a skip list over geometry. Upper layers provide long-range
shortcuts; layer 0 provides precision. At query time the layer-0 search
keeps a candidate list of size `ef_search`; during insertion each layer
keeps `ef_construction` candidates and links the new node to its `M` closest
(`2M` max degree on layer 0), with bidirectional links pruned to the cap.

Neighbour selection uses the paper's *simple* heuristic (M closest
candidates). The diversity heuristic (Algorithm 4) usually adds a little
recall on clustered data; simple selection is a deliberate, documented
trade-off. Construction is deterministic for a given seed.

### IVF

Partition the space into `nlist` Voronoi cells with k-means (the *coarse
quantizer*); each cell owns an inverted list of its vectors. A query scans
only the `nprobe` cells whose centroids are closest to it. `nprobe=1` is
fastest and roughest; `nprobe=nlist` scans everything and is exact (a test
asserts recall exactly 1.0 and identical ordering there).

k-means is Lloyd's algorithm with k-means++ seeding (Arthur &
Vassilvitskii, 2007): each new centre is sampled with probability
proportional to its squared distance to the nearest already-chosen centre,
which spreads centres out and avoids poor local minima. Empty clusters are
restarted at the worst-served point. For cosine indexes vectors are
L2-normalised before clustering (on the unit sphere `‖a−b‖² = 2 − 2cos`, so
Euclidean clustering matches cosine geometry); final ranking always uses
the index metric on the original vectors. This is the IVF family used by
FAISS (cf. Jégou et al., *Product quantization for nearest neighbor search*,
IEEE TPAMI 2011) — minus product quantization, which is out of scope here.

### Recall

```
recall@k = |approx top-k ∩ exact top-k| / k      (averaged over queries)
```

1.0 means the approximate index returned exactly the true neighbours (order
within the top-k is ignored). Latency is reported as mean and p95 per query
after a warm-up call; memory is an estimate (raw float64 vectors + structure
overhead), not a heap measurement.

### Data

Uniform random points in high dimensions are almost equidistant, which makes
ANN recall look artificially bad. The generator therefore plants Gaussian
clusters — centres `N(0, center_scale²I)`, points centre + `N(0,
cluster_std²I)` — and draws queries fresh from the same centres, closer to
how real embedding collections behave. Everything is seeded.

### Metadata filtering & persistence

Each vector may carry a payload dict; `search(..., predicate=...)` filters
on it. Exact search filters before ranking (still exact among matches).
HNSW/IVF use *post-filtering*: over-fetch candidates, drop non-matches,
widen the fetch if too few survive — correct count, approximate neighbours,
so very selective predicates cost more (HNSW) or need a larger `nprobe`
(IVF).

`save_index`/`load_index` write one JSON file with vectors, ids, payloads,
parameters and the structure itself (HNSW adjacency/levels/entry point; IVF
centroids/lists). Serializing the structure rather than rebuilding means a
round-trip preserves search results exactly. Payloads must be
JSON-serializable; ids must be ints or strings.

## Project layout

```
main.py                  CLI entry point (same as python -m vector_db)
vector_db/
  __init__.py            public API re-exports
  __main__.py            python -m vector_db
  metrics.py             cosine/euclidean/manhattan/dot, batch + pairwise
  base.py                shared storage, validation, result formatting
  exact.py               brute-force kNN (ground truth)
  hnsw.py                HNSW graph index (levels, greedy layer search)
  ivf.py                 k-means (k-means++ + Lloyd) and IVF index
  dataset.py             seeded clustered data + query generation
  evaluation.py          recall@k, latency timing, benchmark sweep
  persistence.py         JSON save/load for all index types
  cli.py                 demo / bench / search / plot subcommands
tests/
  test_metrics.py
  test_indexes.py
  test_dataset_eval_persistence.py
```

## Tests

```bash
python -m unittest discover -s tests -v
```

49 tests, ~10 s: metric known values (including zero-vector cosine),
brute-force vs manual computation, HNSW recall@10 ≥ 0.85 on seeded clustered
data (observed ≈ 0.99), IVF recall rising with `nprobe` and exactly 1.0 at
full probe, persistence round-trips preserving results bit-for-bit,
same-seed determinism, metadata filtering on all three indexes, and edge
cases (`k > n`, empty index, dimension mismatch, duplicate id).

## Limitations

- **In-memory, single-threaded, pure Python.** HNSW construction is the
  bottleneck (~5 s for 2000×32 here); a production system (FAISS, hnswlib)
  does this in C++ with SIMD. This is a lab for understanding the
  algorithms, not a serving engine.
- **No deletions or updates** — ids are insert-only; rebuild to remove.
- **No quantization** (PQ/SQ), no sharding/replication, no concurrent
  readers/writers, no WAL — persistence is a whole-index JSON snapshot.
- **Post-filtering only** for ANN metadata filters (see above); no
  filter-aware graph traversal.
- Recall numbers depend on data structure: on uniform-random high-dim data
  every ANN method degrades — try `--clusters 200` or a larger `--dim` in
  `bench` and watch recall fall.

## References

- Malkov & Yashunin (2020), HNSW — arXiv:1603.09320.
- Arthur & Vassilvitskii (2007), *k-means++: the advantages of careful seeding*.
- Jégou, Douze & Schmid (2011), *Product quantization for nearest neighbor
  search*, IEEE TPAMI 33(1) — IVF lineage.
