"""
Parameter-Free Autonomous Torque Clustering for Spatial & Sensor Point Clouds.

Inspired by gravitational mass-distance torque (tau_i = m_i * delta_i^2),
automatically discovering cluster centers across varying-density spatial
distributions without manually tuning K (K-Means) or epsilon (DBSCAN).

Author: Ramin Babazade
"""
from __future__ import annotations

import numpy as np


class TorqueClusterer:
    """Autonomous clustering via local density mass and nearest-higher-mass distance."""

    def __init__(self, bandwidth: float | None = None) -> None:
        if bandwidth is not None and bandwidth <= 0:
            raise ValueError("bandwidth must be positive when provided.")
        self.bandwidth = bandwidth
        self.bandwidth_: float | None = None
        self.mass_: np.ndarray | None = None
        self.delta_: np.ndarray | None = None
        self.torque_: np.ndarray | None = None
        self.centers_: np.ndarray | None = None
        self.center_indices_: np.ndarray | None = None
        self.n_clusters_: int | None = None
        self.labels_: np.ndarray | None = None

    def fit(self, X: np.ndarray, n_clusters: int | None = None) -> TorqueClusterer:
        """Fit the TorqueClusterer to an (N, D) spatial point cloud."""
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D array of shape (n_samples, n_features), got shape {X_arr.shape}.")
        n_samples = X_arr.shape[0]
        if n_samples < 2:
            raise ValueError("At least 2 samples are required for clustering.")
        if n_clusters is not None and (n_clusters < 1 or n_clusters > n_samples):
            raise ValueError(f"n_clusters must be between 1 and {n_samples}, got {n_clusters}.")

        dists = np.sqrt(((X_arr[:, None, :] - X_arr[None, :, :]) ** 2).sum(axis=2))
        pos_dists = dists[dists > 0]
        if self.bandwidth is not None:
            sigma = float(self.bandwidth)
        elif pos_dists.size > 0:
            sigma = float(np.percentile(pos_dists, 15))
            sigma = max(sigma, 1e-9)
        else:
            sigma = 1.0

        mass = np.exp(-(dists ** 2) / (2.0 * sigma ** 2)).sum(axis=1)
        order = np.argsort(-mass, kind="stable")
        delta = np.zeros_like(mass)
        nearest_higher = np.zeros(n_samples, dtype=int)

        for rank, idx in enumerate(order):
            if rank == 0:
                delta[idx] = dists[idx].max()
                nearest_higher[idx] = idx
            else:
                higher = order[:rank]
                rel_idx = int(np.argmin(dists[idx, higher]))
                nearest_higher[idx] = int(higher[rel_idx])
                delta[idx] = dists[idx, nearest_higher[idx]]

        torque = mass * (delta ** 2)
        ranked_torque = np.argsort(-torque, kind="stable")

        if n_clusters is None:
            sorted_vals = torque[ranked_torque]
            ratios = sorted_vals[:-1] / np.maximum(sorted_vals[1:], 1e-9)
            limit = min(15, len(ratios))
            detected = int(np.argmax(ratios[:limit])) + 1 if limit > 0 else 1
            k = min(max(detected, 2), n_samples)
        else:
            k = n_clusters

        center_indices = ranked_torque[:k]
        labels = -np.ones(n_samples, dtype=int)
        for c_id, c_idx in enumerate(center_indices):
            labels[c_idx] = c_id

        for idx in order:
            if labels[idx] == -1:
                labels[idx] = labels[nearest_higher[idx]]

        self.bandwidth_ = sigma
        self.mass_ = mass
        self.delta_ = delta
        self.torque_ = torque
        self.center_indices_ = center_indices
        self.centers_ = X_arr[center_indices]
        self.n_clusters_ = k
        self.labels_ = labels
        return self

    def fit_predict(self, X: np.ndarray, n_clusters: int | None = None) -> np.ndarray:
        """Fit the clusterer and return integer cluster labels for each point."""
        self.fit(X, n_clusters=n_clusters)
        assert self.labels_ is not None
        return self.labels_


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    sample_cloud = np.vstack([
        rng.normal([2.0, 6.0], [0.5, 0.35], size=(80, 2)),
        rng.normal([6.5, 6.8], [0.3, 0.65], size=(65, 2)),
        rng.normal([4.8, 2.2], [0.8, 0.45], size=(100, 2)),
    ])
    model = TorqueClusterer()
    preds = model.fit_predict(sample_cloud)
    print(f"Detected {model.n_clusters_} autonomous spatial clusters across {len(sample_cloud)} points.")
    print(f"Estimated bandwidth sigma={model.bandwidth_:.3f}, top-5 torque values={np.round(np.sort(model.torque_)[::-1][:5], 2)}")
