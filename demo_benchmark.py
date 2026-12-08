"""
Reproducible Spatial Point-Cloud & Torque Decision Graph Benchmark.

Generates a multi-density synthetic scene resembling roadside/LiDAR clusters
(compact pedestrian group, elongated cyclist trajectory, sparse vehicle cloud)
and plots both the clustered spatial points and the torque decision graph.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from torque_clustering import TorqueClusterer


def generate_multi_density_scene(seed: int = 42) -> np.ndarray:
    """Create a 3-cluster, multi-density 2D spatial point cloud."""
    rng = np.random.default_rng(seed)
    pedestrians = rng.normal([2.0, 6.0], [0.5, 0.35], size=(80, 2))
    cyclists = rng.normal([6.5, 6.8], [0.3, 0.65], size=(65, 2))
    vehicles = rng.normal([4.8, 2.2], [0.8, 0.45], size=(100, 2))
    return np.vstack([pedestrians, cyclists, vehicles])


def plot_benchmark(X: np.ndarray, model: TorqueClusterer, output_path: Path) -> None:
    """Render side-by-side spatial cluster plot and torque decision graph."""
    assert model.labels_ is not None
    assert model.centers_ is not None
    assert model.torque_ is not None
    assert model.n_clusters_ is not None

    fig, (ax_spatial, ax_torque) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)
    palette = ["#0F2C59", "#0284C7", "#059669", "#D97706", "#7C3AED"]

    for cid in range(model.n_clusters_):
        mask = model.labels_ == cid
        ax_spatial.scatter(
            X[mask, 0],
            X[mask, 1],
            s=36,
            alpha=0.85,
            color=palette[cid % len(palette)],
            label=f"Cluster {cid + 1} (n={mask.sum()})",
        )

    ax_spatial.scatter(
        model.centers_[:, 0],
        model.centers_[:, 1],
        marker="*",
        s=220,
        color="#DC2626",
        edgecolors="white",
        linewidths=0.8,
        zorder=5,
        label="Autonomous Torque Centers",
    )
    ax_spatial.set_title(
        f"Autonomous Spatial Point-Cloud Clustering\n(Zero Hyperparameters K or epsilon; Detected K={model.n_clusters_})",
        fontsize=11,
        fontweight="bold",
        color="#0F2C59",
    )
    ax_spatial.set_xlabel("Spatial X (m)")
    ax_spatial.set_ylabel("Spatial Y (m)")
    ax_spatial.grid(True, linestyle="--", alpha=0.4)
    ax_spatial.legend(loc="lower left", fontsize=8.5, framealpha=0.92)

    sorted_torque = np.sort(model.torque_)[::-1][:25]
    ranks = np.arange(1, len(sorted_torque) + 1)
    colors = ["#DC2626" if r <= model.n_clusters_ else "#94A3B8" for r in ranks]
    ax_torque.bar(ranks, sorted_torque, color=colors, width=0.75)

    if len(sorted_torque) > model.n_clusters_:
        gap_mid = 0.5 * (sorted_torque[model.n_clusters_ - 1] + sorted_torque[model.n_clusters_])
        ax_torque.axhline(gap_mid, color="#DC2626", linestyle="--", linewidth=1.2, label="Automatic Torque Gap Threshold")
        ax_torque.legend(loc="upper right", fontsize=8.5)

    ax_torque.set_title(
        r"Torque Decision Graph ($\tau_i = m_i \cdot \delta_i^2$)" + f"\nClear Spectral Gap Identifies K = {model.n_clusters_} Clusters",
        fontsize=11,
        fontweight="bold",
        color="#0F2C59",
    )
    ax_torque.set_xlabel("Point Rank (Sorted by Torque)")
    ax_torque.set_ylabel("Gravitational Torque")
    ax_torque.grid(True, axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Torque Clustering spatial benchmark and save plot.")
    parser.add_argument("--out", type=Path, default=Path("outputs/torque_clustering_benchmark.png"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    X = generate_multi_density_scene(seed=args.seed)
    model = TorqueClusterer().fit(X)
    plot_benchmark(X, model, args.out)
    print(f"Detected {model.n_clusters_} clusters across {len(X)} points. Saved benchmark plot to {args.out}")


if __name__ == "__main__":
    main()
