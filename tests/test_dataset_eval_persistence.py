import tempfile
import unittest
from pathlib import Path

import numpy as np

from vector_db import (ExactIndex, HNSWIndex, IVFIndex, benchmark, kmeans,
                       load_index, make_clustered, make_payloads, make_queries,
                       recall_at_k, save_index)


class TestDataset(unittest.TestCase):
    def test_shapes_and_determinism(self):
        a, labels_a, centers_a = make_clustered(n=200, dim=8, n_clusters=5, seed=9)
        b, labels_b, _ = make_clustered(n=200, dim=8, n_clusters=5, seed=9)
        self.assertEqual(a.shape, (200, 8))
        self.assertEqual(centers_a.shape, (5, 8))
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(labels_a, labels_b)
        self.assertTrue(set(labels_a.tolist()) <= set(range(5)))

    def test_planted_structure_same_cluster_closer(self):
        vectors, labels, centers = make_clustered(n=1000, dim=16, n_clusters=10, seed=4)
        own = np.linalg.norm(vectors - centers[labels], axis=1).mean()
        other = np.linalg.norm(vectors - centers[(labels + 1) % 10], axis=1).mean()
        self.assertLess(own, other / 2)  # clusters are genuinely planted, not noise

    def test_queries_deterministic_and_normalized(self):
        _, _, centers = make_clustered(n=100, dim=8, n_clusters=4, seed=2)
        q1, _ = make_queries(20, centers, seed=5, normalize=True)
        q2, _ = make_queries(20, centers, seed=5, normalize=True)
        np.testing.assert_array_equal(q1, q2)
        np.testing.assert_allclose(np.linalg.norm(q1, axis=1), 1.0)

    def test_payloads(self):
        payloads = make_payloads([0, 3])
        self.assertEqual(payloads[1]["category"], "cluster-3")
        self.assertTrue(payloads[0]["even_cluster"])
        self.assertFalse(payloads[1]["even_cluster"])


class TestKMeans(unittest.TestCase):
    def test_recovers_planted_clusters(self):
        vectors, labels, _ = make_clustered(n=600, dim=8, n_clusters=6, seed=11)
        _, found, inertia = kmeans(vectors, 6, seed=0)
        # Purity: each found cluster's majority planted label covers most of it.
        correct = sum(np.bincount(labels[found == c]).max() for c in range(6))
        self.assertGreater(correct / 600, 0.9)
        self.assertGreater(inertia, 0)

    def test_kmeans_deterministic_and_bad_k(self):
        vectors, _, _ = make_clustered(n=100, dim=4, n_clusters=3, seed=1)
        c1, _, _ = kmeans(vectors, 3, seed=3)
        c2, _, _ = kmeans(vectors, 3, seed=3)
        np.testing.assert_array_equal(c1, c2)
        with self.assertRaises(ValueError):
            kmeans(vectors, 101)


class TestEvaluation(unittest.TestCase):
    def test_recall_known_values(self):
        exact = [[(1, 0.1), (2, 0.2), (3, 0.3), (4, 0.4)]]
        self.assertEqual(recall_at_k(exact, exact, 4), 1.0)
        self.assertEqual(recall_at_k([[(1, 0), (2, 0), (9, 0), (8, 0)]], exact, 4), 0.5)
        self.assertEqual(recall_at_k([[(9, 0)]], [[(1, 0)]], 1), 0.0)

    def test_benchmark_rows(self):
        vectors, labels, centers = make_clustered(n=500, dim=16, n_clusters=10, seed=6)
        queries, _ = make_queries(10, centers, seed=7)
        rows = benchmark(vectors, queries, k=10, payloads=make_payloads(labels),
                         ef_values=(10, 50), nprobe_values=(1, 8), nlist=16)
        self.assertEqual(len(rows), 1 + 2 + 2)
        self.assertEqual(rows[0]["index"], "exact")
        self.assertEqual(rows[0]["recall_at_k"], 1.0)
        for row in rows:
            self.assertGreaterEqual(row["recall_at_k"], 0.0)
            self.assertLessEqual(row["recall_at_k"], 1.0)
            self.assertGreater(row["mean_ms"], 0)
            self.assertGreater(row["memory_bytes"], 0)


class TestPersistence(unittest.TestCase):
    def _round_trip(self, index, queries):
        before = [index.search(q, k=10) for q in queries]
        with tempfile.TemporaryDirectory() as tmp:
            path = save_index(index, Path(tmp) / "index.json")
            loaded = load_index(path)
        self.assertEqual(type(loaded), type(index))
        self.assertEqual(len(loaded), len(index))
        after = [loaded.search(q, k=10) for q in queries]
        self.assertEqual(before, after)  # round-trip preserves results exactly
        return loaded

    def setUp(self):
        self.vectors, self.labels, centers = make_clustered(
            n=400, dim=16, n_clusters=8, seed=13)
        self.queries, _ = make_queries(8, centers, seed=14)
        self.payloads = make_payloads(self.labels)

    def test_exact_round_trip(self):
        index = ExactIndex(16)
        index.add_many(self.vectors, payloads=self.payloads)
        self._round_trip(index, self.queries)

    def test_hnsw_round_trip_preserves_graph(self):
        index = HNSWIndex(16, seed=42)
        index.add_many(self.vectors, payloads=self.payloads)
        loaded = self._round_trip(index, self.queries)
        self.assertEqual(loaded.levels, index.levels)
        self.assertEqual(loaded.neighbors, index.neighbors)
        self.assertEqual(loaded.get(0)[1], self.payloads[0])

    def test_ivf_round_trip(self):
        index = IVFIndex(16, nlist=16, nprobe=4, seed=42)
        index.add_many(self.vectors, payloads=self.payloads)
        index.build()
        loaded = self._round_trip(index, self.queries)
        np.testing.assert_allclose(loaded.centroids, index.centroids)

    def test_string_ids_survive(self):
        index = ExactIndex(2)
        index.add_many([[1, 0], [0, 1]], ids=["alpha", "beta"])
        loaded = self._round_trip(index, [np.array([1.0, 0.0])])
        self.assertEqual(loaded.search([1, 0], k=1)[0][0], "alpha")


if __name__ == "__main__":
    unittest.main()
