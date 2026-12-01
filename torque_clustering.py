"""
Parameter-Free Autonomous Torque Clustering for Spatial & Sensor Point Clouds.
Inspired by gravitational mass-distance torque (tau_i = m_i * delta_i^2).
Author: Ramin Babazade
"""
from __future__ import annotations
import numpy as np


class TorqueClusterer:
    """Autonomous clustering via local density mass and nearest-higher-mass distance."""

    def __init__(self, bandwidth: float | None = None) -> None:
        self.bandwidth = bandwidth
        self.torque_: np.ndarray | None = None
        self.centers_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None

    def fit_predict(self, X: np.ndarray, n_clusters: int | None = None) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        dists = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
        sigma = self.bandwidth or float(np.percentile(dists[dists > 0], 15))

        mass = np.exp(-(dists ** 2) / (2.0 * sigma ** 2)).sum(axis=1)
        order = np.argsort(-mass)
        delta = np.zeros_like(mass)
        nearest_higher = np.zeros(len(X), dtype=int)

        for rank, idx in enumerate(order):
            if rank == 0:
                delta[idx] = dists[idx].max()
                nearest_higher[idx] = idx
            else:
                higher = order[:rank]
                rel_idx = int(np.argmin(dists[idx, higher]))
                nearest_higher[idx] = int(higher[rel_idx])
                delta[idx] = dists[idx, nearest_higher[idx]]

        self.torque_ = mass * (delta ** 2)
        ranked_torque = np.argsort(-self.torque_)

        if n_clusters is None:
            sorted_vals = self.torque_[ranked_torque]
            ratios = sorted_vals[:-1] / np.maximum(sorted_vals[1:], 1e-9)
            n_clusters = int(np.argmax(ratios[: min(15, len(ratios))])) + 1
            n_clusters = max(n_clusters, 2)

        center_indices = ranked_torque[:n_clusters]
        self.centers_ = X[center_indices]

        labels = -np.ones(len(X), dtype=int)
        for c_id, c_idx in enumerate(center_indices):
            labels[c_idx] = c_id

        for idx in order:
            if labels[idx] == -1:
                labels[idx] = labels[nearest_higher[idx]]

        self.labels_ = labels
        return labels


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    sample_cloud = np.vstack([
        rng.normal([2.0, 6.0], [0.5, 0.35], size=(80, 2)),
        rng.normal([6.5, 6.8], [0.3, 0.65], size=(65, 2)),
        rng.normal([4.8, 2.2], [0.8, 0.45], size=(100, 2)),
    ])
    model = TorqueClusterer()
    preds = model.fit_predict(sample_cloud)
    print(f"Detected {len(np.unique(preds))} autonomous spatial clusters across {len(sample_cloud)} points.")
