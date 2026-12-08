# Autonomous Torque Clustering for Spatial & LiDAR Point Clouds

[![Python](https://img.shields.io/badge/Python-3.10%2B-0F2C59?style=flat-square)](#)
[![Core](https://img.shields.io/badge/Core-Pure%20NumPy-0284C7?style=flat-square)](#)
[![Domain](https://img.shields.io/badge/Application-Spatial%20Perception%20%26%20Unsupervised%20ML-059669?style=flat-square)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate?style=flat-square)](LICENSE)

Clean Python/NumPy implementation of **Torque Clustering** ($\tau_i = m_i \cdot \delta_i^2$) designed for autonomous, hyperparameter-free segmentation of multi-density spatial returns (e.g., pedestrian groups, cyclist lanes, and vehicle LiDAR/radar point clouds) without manually tuning $K$ (as in $K$-Means) or $\epsilon$ / `min_samples` (as in DBSCAN).

![Torque Clustering Spatial Demo](assets/torque_clustering_demo.png)

---

## Why Torque Clustering for Spatial Perception?

Roadside and onboard LiDAR/radar scenes contain objects with strongly varying point densities—tight pedestrian clusters, elongated cyclist trajectories, and sparser vehicle returns at range:

| Method | Manual $K$ Required? | Density Threshold ($\epsilon$) Required? | Multi-Density Point-Cloud Robustness |
| :--- | :---: | :---: | :---: |
| **$K$-Means** | Yes | No | Struggles with non-spherical / uneven clusters |
| **DBSCAN** | No | Yes ($\epsilon$, `min_samples`) | Single global $\epsilon$ merges dense targets or fragments sparse ones |
| **Torque Clustering (`TorqueClusterer`)** | **No** | **No** | **Adapts automatically via local mass & spectral torque gap** |

---

## Algorithm Overview

Given an $N \times D$ spatial point cloud $X$:

1. **Local Density Mass ($m_i$):** Estimated with a Gaussian kernel over pairwise Euclidean distances $d_{ij}$ (default bandwidth $\sigma$ set automatically to the 15th percentile of positive pairwise distances):
   $$m_i = \sum_{j=1}^{N} \exp\!\left(-\frac{d_{ij}^2}{2\sigma^2}\right)$$
2. **Nearest-Higher-Mass Distance ($\delta_i$):** For every point $i$ other than the global density peak, compute distance to its nearest neighbor with strictly higher mass; the global peak receives $\delta_{\max} = \max_j d_{ij}$.
3. **Gravitational Torque ($\tau_i$):**
   $$\tau_i = m_i \cdot \delta_i^2$$
   True cluster modes simultaneously have high local mass $m_i$ and large separation $\delta_i$ from denser modes, producing a sharp spectral gap in the sorted torque sequence.
4. **Autonomous Center Selection & Assignment:** `TorqueClusterer` locates the largest adjacent ratio drop $\tau_{(r)} / \tau_{(r+1)}$ to determine $K$ automatically, then propagates labels down the descending-mass hierarchy in a single pass.

```mermaid
flowchart LR
    Cloud["Spatial / LiDAR Point Cloud (N x D)"] --> Mass["Compute Local Density Mass (m_i)"]
    Mass --> Delta["Find Nearest Higher-Mass Neighbor (delta_i)"]
    Delta --> Torque["Compute Torque: tau_i = m_i * delta_i^2"]
    Torque --> Gap["Detect Largest Spectral Torque Gap -> K Centers"]
    Gap --> Assign["Propagate Labels Along Mass Hierarchy"]
```

---

## Repository Structure

```text
Torqueclustering/
├── torque_clustering.py          # Pure-NumPy TorqueClusterer implementation & CLI demo
├── demo_benchmark.py             # Reproduces 2-panel spatial & torque decision graph plot
├── tests/
│   └── test_torque_clustering.py # Unit tests (2D/3D clouds, overrides, edge cases)
├── assets/
│   └── torque_clustering_demo.png
├── requirements.txt
├── .gitignore
└── LICENSE
```

---

## Quick Start

### 1. Install Dependencies & Run Core Demo
```bash
pip install -r requirements.txt
python torque_clustering.py
```

### 2. Python API Usage
```python
import numpy as np
from torque_clustering import TorqueClusterer

# Example 3D spatial / LiDAR-like returns (x, y, z)
points = np.vstack([
    np.random.normal([2.0, 6.0, 1.0], 0.35, size=(80, 3)),
    np.random.normal([6.5, 6.8, 1.2], 0.45, size=(65, 3)),
    np.random.normal([4.8, 2.2, 0.9], 0.60, size=(100, 3)),
])

clusterer = TorqueClusterer()
labels = clusterer.fit_predict(points)

print("Detected clusters:", clusterer.n_clusters_)
print("Cluster centers:\n", clusterer.centers_)
```

### 3. Generate the Benchmark Visualization
```bash
python demo_benchmark.py --out outputs/torque_clustering_benchmark.png
```

### 4. Run Unit Tests
```bash
python -m unittest discover -s tests -v
```

---

## Author & Portfolio Context

Developed by **Ramin Babazade** as part of autonomous perception and unsupervised ML research workflows.
- GitHub: [github.com/Rambzd](https://github.com/Rambzd)
- LinkedIn: [linkedin.com/in/rambzd](https://www.linkedin.com/in/rambzd)
- Website: [gaincollab.com](https://gaincollab.com)
