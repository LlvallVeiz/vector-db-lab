import math
import unittest

import numpy as np

from vector_db.metrics import (batch_distances, cosine_distance,
                               cosine_similarity, distance, dot_distance,
                               dot_product, euclidean_distance,
                               manhattan_distance, normalize, pairwise_distances)


class TestMetrics(unittest.TestCase):
    def test_cosine_identical(self):
        self.assertAlmostEqual(cosine_distance([1, 2, 3], [1, 2, 3]), 0.0)

    def test_cosine_opposite(self):
        self.assertAlmostEqual(cosine_distance([1, 0], [-1, 0]), 2.0)

    def test_cosine_orthogonal(self):
        self.assertAlmostEqual(cosine_distance([1, 0], [0, 1]), 1.0)

    def test_cosine_scale_invariant(self):
        self.assertAlmostEqual(cosine_distance([1, 1], [5, 5]), 0.0)

    def test_cosine_known_value(self):
        # cos between (1,0) and (1,1) is 1/sqrt(2)
        self.assertAlmostEqual(cosine_similarity([1, 0], [1, 1]), 1 / math.sqrt(2))

    def test_cosine_zero_vector(self):
        self.assertEqual(cosine_distance([0, 0], [1, 0]), 1.0)   # one zero
        self.assertEqual(cosine_distance([0, 0], [0, 0]), 0.0)   # both zero

    def test_euclidean_known(self):
        self.assertAlmostEqual(euclidean_distance([0, 0], [3, 4]), 5.0)

    def test_manhattan_known(self):
        self.assertAlmostEqual(manhattan_distance([1, -2], [4, 2]), 7.0)

    def test_dot(self):
        self.assertAlmostEqual(dot_product([1, 2], [3, 4]), 11.0)
        self.assertAlmostEqual(dot_distance([1, 2], [3, 4]), -11.0)

    def test_distance_dispatch_and_bad_metric(self):
        self.assertAlmostEqual(distance([0, 0], [3, 4], "euclidean"), 5.0)
        with self.assertRaises(ValueError):
            distance([0], [0], "hamming")

    def test_dimension_mismatch(self):
        with self.assertRaises(ValueError):
            euclidean_distance([1, 2], [1, 2, 3])

    def test_batch_matches_scalar(self):
        rng = np.random.default_rng(0)
        matrix, q = rng.normal(size=(50, 8)), rng.normal(size=8)
        for metric in ("cosine", "euclidean", "manhattan", "dot"):
            batch = batch_distances(q, matrix, metric)
            scalar = [distance(q, row, metric) for row in matrix]
            np.testing.assert_allclose(batch, scalar, rtol=1e-10, atol=1e-10)

    def test_batch_zero_vectors_cosine(self):
        d = batch_distances([0, 0], [[0, 0], [1, 0]], "cosine")
        np.testing.assert_allclose(d, [0.0, 1.0])

    def test_pairwise_shape_and_diagonal(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(10, 4))
        d = pairwise_distances(x, x, "euclidean")
        self.assertEqual(d.shape, (10, 10))
        np.testing.assert_allclose(np.diag(d), 0.0, atol=1e-12)
        np.testing.assert_allclose(d, d.T, atol=1e-12)

    def test_normalize(self):
        np.testing.assert_allclose(normalize([3, 4]), [0.6, 0.8])
        np.testing.assert_allclose(normalize([0, 0]), [0, 0])


if __name__ == "__main__":
    unittest.main()
