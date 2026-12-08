"""Unit tests for TorqueClusterer."""
import unittest
import numpy as np

from torque_clustering import TorqueClusterer


class TestTorqueClusterer(unittest.TestCase):
    def test_autonomous_multidensity_2d_detection(self) -> None:
        rng = np.random.default_rng(42)
        c1 = rng.normal([2.0, 6.0], [0.4, 0.3], size=(80, 2))
        c2 = rng.normal([6.5, 6.8], [0.3, 0.5], size=(65, 2))
        c3 = rng.normal([4.8, 2.2], [0.7, 0.4], size=(100, 2))
        X = np.vstack([c1, c2, c3])

        model = TorqueClusterer()
        labels = model.fit_predict(X)

        self.assertEqual(model.n_clusters_, 3)
        self.assertEqual(labels.shape, (245,))
        self.assertEqual(len(np.unique(labels)), 3)
        self.assertEqual(model.centers_.shape, (3, 2))
        # Each ground-truth block should map predominantly to one distinct label
        dominant = {int(np.bincount(labels[:80]).argmax()), int(np.bincount(labels[80:145]).argmax()), int(np.bincount(labels[145:]).argmax())}
        self.assertEqual(len(dominant), 3)

    def test_3d_lidar_like_point_cloud(self) -> None:
        rng = np.random.default_rng(7)
        p1 = rng.normal([0.0, 0.0, 1.0], 0.25, size=(40, 3))
        p2 = rng.normal([8.0, 5.0, 1.5], 0.35, size=(45, 3))
        p3 = rng.normal([-6.0, 7.0, 0.8], 0.30, size=(35, 3))
        X = np.vstack([p1, p2, p3])

        model = TorqueClusterer().fit(X)
        self.assertEqual(model.n_clusters_, 3)
        self.assertEqual(model.centers_.shape, (3, 3))

    def test_explicit_n_clusters_override(self) -> None:
        rng = np.random.default_rng(1)
        X = np.vstack([rng.normal([0, 0], 0.3, (30, 2)), rng.normal([5, 5], 0.3, (30, 2))])
        labels = TorqueClusterer(bandwidth=0.5).fit_predict(X, n_clusters=2)
        self.assertEqual(len(np.unique(labels)), 2)

    def test_duplicate_points_handled_gracefully(self) -> None:
        X = np.array([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0], [1.0, 2.0]])
        model = TorqueClusterer().fit(X, n_clusters=1)
        self.assertEqual(model.n_clusters_, 1)
        self.assertTrue(np.all(model.labels_ == 0))

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            TorqueClusterer(bandwidth=0.0)
        with self.assertRaises(ValueError):
            TorqueClusterer().fit(np.array([1.0, 2.0, 3.0]))
        with self.assertRaises(ValueError):
            TorqueClusterer().fit(np.array([[1.0, 2.0]]))
        with self.assertRaises(ValueError):
            TorqueClusterer().fit(np.array([[0.0, 0.0], [1.0, 1.0]]), n_clusters=5)


if __name__ == "__main__":
    unittest.main()
