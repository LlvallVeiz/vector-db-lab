import unittest

import numpy as np

from vector_db import (ExactIndex, HNSWIndex, IVFIndex, make_clustered,
                       make_payloads, make_queries, recall_at_k)
from vector_db.metrics import distance


def clustered(n=1000, dim=32, clusters=10, seed=7, queries=30):
    vectors, labels, centers = make_clustered(n=n, dim=dim, n_clusters=clusters, seed=seed)
    qs, _ = make_queries(queries, centers, seed=seed + 100)
    return vectors, labels, qs


class TestExact(unittest.TestCase):
    def test_matches_manual_computation(self):
        rng = np.random.default_rng(3)
        vectors, q = rng.normal(size=(60, 6)), rng.normal(size=6)
        index = ExactIndex(6, "euclidean")
        index.add_many(vectors, ids=[f"v{i}" for i in range(60)])
        got = index.search(q, k=5)
        manual = sorted(((distance(q, v, "euclidean"), i) for i, v in enumerate(vectors)))[:5]
        self.assertEqual([g[0] for g in got], [f"v{i}" for _, i in manual])
        for (_, gd), (md, _) in zip(got, manual):
            self.assertAlmostEqual(gd, md)

    def test_k_greater_than_n_returns_n(self):
        index = ExactIndex(2)
        index.add_many([[1, 0], [0, 1], [1, 1]])
        self.assertEqual(len(index.search([1, 0], k=10)), 3)

    def test_empty_index_raises(self):
        with self.assertRaises(ValueError):
            ExactIndex(2).search([1, 0])

    def test_dimension_mismatch_raises(self):
        index = ExactIndex(3)
        with self.assertRaises(ValueError):
            index.add("a", [1, 2])
        index.add("a", [1, 2, 3])
        with self.assertRaises(ValueError):
            index.search([1, 2])

    def test_duplicate_id_raises(self):
        index = ExactIndex(2)
        index.add("a", [1, 0])
        with self.assertRaises(ValueError):
            index.add("a", [0, 1])

    def test_metadata_filter_exact(self):
        vectors, labels, queries = clustered(n=500)
        index = ExactIndex(32)
        index.add_many(vectors, payloads=make_payloads(labels))
        results = index.search(queries[0], k=10,
                               predicate=lambda p: p["category"] == "cluster-3")
        self.assertEqual(len(results), 10)
        for vid, _ in results:
            self.assertEqual(index.get(vid)[1]["category"], "cluster-3")

    def test_dot_metric_orders_by_similarity(self):
        index = ExactIndex(2, "dot")
        index.add_many([[1, 0], [2, 0], [0, 5]], ids=["a", "b", "c"])
        self.assertEqual([r[0] for r in index.search([1, 0], k=3)], ["b", "a", "c"])


class TestHNSW(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vectors, cls.labels, cls.queries = clustered()
        cls.exact = ExactIndex(32)
        cls.exact.add_many(cls.vectors, payloads=make_payloads(cls.labels))
        cls.exact_results = [cls.exact.search(q, k=10) for q in cls.queries]
        cls.hnsw = HNSWIndex(32, M=16, ef_construction=200, ef_search=50, seed=42)
        cls.hnsw.add_many(cls.vectors, payloads=make_payloads(cls.labels))

    def test_recall_at_10_at_least_085(self):
        approx = [self.hnsw.search(q, k=10) for q in self.queries]
        self.assertGreaterEqual(recall_at_k(approx, self.exact_results, 10), 0.85)

    def test_higher_ef_not_worse_recall(self):
        low = recall_at_k([self.hnsw.search(q, k=10, ef_search=10) for q in self.queries],
                          self.exact_results, 10)
        high = recall_at_k([self.hnsw.search(q, k=10, ef_search=200) for q in self.queries],
                           self.exact_results, 10)
        self.assertGreaterEqual(high, low)

    def test_stats_layers_shrink(self):
        stats = self.hnsw.stats()
        self.assertEqual(stats["nodes"], 1000)
        self.assertEqual(stats["nodes_per_level"][0], 1000)
        levels = sorted(stats["nodes_per_level"])
        counts = [stats["nodes_per_level"][lv] for lv in levels]
        self.assertEqual(counts, sorted(counts, reverse=True))
        self.assertGreater(stats["avg_degree"], 0)

    def test_degree_bounded(self):
        for node in self.hnsw.neighbors:
            for layer, nbrs in enumerate(node):
                self.assertLessEqual(len(nbrs), 2 * self.hnsw.M if layer == 0 else self.hnsw.M)

    def test_determinism_same_seed(self):
        other = HNSWIndex(32, M=16, ef_construction=200, ef_search=50, seed=42)
        other.add_many(self.vectors)
        self.assertEqual(self.hnsw.levels, other.levels)
        for q in self.queries[:5]:
            self.assertEqual(self.hnsw.search(q, k=10), other.search(q, k=10))

    def test_metadata_post_filter(self):
        results = self.hnsw.search(self.queries[0], k=10,
                                   predicate=lambda p: p.get("even_cluster"))
        self.assertEqual(len(results), 10)
        for vid, _ in results:
            self.assertTrue(self.hnsw.get(vid)[1]["even_cluster"])

    def test_k_greater_than_n_and_empty(self):
        small = HNSWIndex(2, seed=1)
        with self.assertRaises(ValueError):
            small.search([1, 0])
        small.add_many([[1, 0], [0, 1], [1, 1]])
        self.assertEqual(len(small.search([1, 0], k=10)), 3)

    def test_euclidean_metric_recall(self):
        exact = ExactIndex(32, "euclidean")
        exact.add_many(self.vectors)
        hnsw = HNSWIndex(32, "euclidean", ef_search=50, seed=42)
        hnsw.add_many(self.vectors)
        recall = recall_at_k([hnsw.search(q, k=10) for q in self.queries],
                             [exact.search(q, k=10) for q in self.queries], 10)
        self.assertGreaterEqual(recall, 0.85)


class TestIVF(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vectors, cls.labels, cls.queries = clustered()
        cls.exact = ExactIndex(32)
        cls.exact.add_many(cls.vectors, payloads=make_payloads(cls.labels))
        cls.exact_results = [cls.exact.search(q, k=10) for q in cls.queries]
        cls.ivf = IVFIndex(32, nlist=20, nprobe=4, seed=42)
        cls.ivf.add_many(cls.vectors, payloads=make_payloads(cls.labels))
        cls.ivf.build()

    def test_full_probe_is_exact(self):
        approx = [self.ivf.search(q, k=10, nprobe=20) for q in self.queries]
        self.assertEqual(recall_at_k(approx, self.exact_results, 10), 1.0)
        for a, e in zip(approx, self.exact_results):
            self.assertEqual([x[0] for x in a], [x[0] for x in e])

    def test_recall_increases_with_nprobe(self):
        recalls = [recall_at_k([self.ivf.search(q, k=10, nprobe=p) for q in self.queries],
                               self.exact_results, 10) for p in (1, 4, 20)]
        self.assertLessEqual(recalls[0], recalls[1])
        self.assertLessEqual(recalls[1], recalls[2])
        self.assertGreater(recalls[2], recalls[0])

    def test_lists_partition_all_vectors(self):
        flat = sorted(pos for lst in self.ivf.lists for pos in lst)
        self.assertEqual(flat, list(range(1000)))

    def test_add_after_train(self):
        ivf = IVFIndex(32, nlist=10, nprobe=10, seed=1)
        ivf.add_many(self.vectors[:200])
        ivf.build()
        ivf.add("new", self.queries[0])  # identical to query -> must rank first
        self.assertEqual(ivf.search(self.queries[0], k=1)[0][0], "new")

    def test_determinism_same_seed(self):
        other = IVFIndex(32, nlist=20, nprobe=4, seed=42)
        other.add_many(self.vectors)
        other.build()
        np.testing.assert_allclose(self.ivf.centroids, other.centroids)
        for q in self.queries[:5]:
            self.assertEqual(self.ivf.search(q, k=10), other.search(q, k=10))

    def test_metadata_post_filter(self):
        results = self.ivf.search(self.queries[0], k=10, nprobe=20,
                                  predicate=lambda p: p["category"] == "cluster-2")
        self.assertTrue(results)
        for vid, _ in results:
            self.assertEqual(self.ivf.get(vid)[1]["category"], "cluster-2")

    def test_empty_and_dim_mismatch(self):
        with self.assertRaises(ValueError):
            IVFIndex(4).search([1, 0, 0, 0])
        ivf = IVFIndex(4, nlist=2)
        ivf.add_many([[1, 0, 0, 0], [0, 1, 0, 0]])
        with self.assertRaises(ValueError):
            ivf.search([1, 0])


if __name__ == "__main__":
    unittest.main()
