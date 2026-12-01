# Autonomous Torque Clustering for Spatial & LiDAR Point Clouds

[![Python](https://img.shields.io/badge/Python-3.10%2B-0F2C59?style=flat-square)](#)
[![Domain](https://img.shields.io/badge/Application-Spatial%20Perception%20%26%20Unsupervised%20ML-059669?style=flat-square)](#)

Clean Python/NumPy implementation of **Torque Clustering** ($\tau_i = m_i \cdot \delta_i^2$) designed for autonomous, hyperparameter-free segmentation of multi-density spatial returns (e.g., pedestrian groups, cyclist lanes, and vehicle LiDAR clusters) without manually tuning $K$ (as in $K$-Means) or $\epsilon$ (as in DBSCAN).

![Torque Clustering Spatial Demo](assets/torque_clustering_demo.png)

## Key Capabilities
- **Zero Manual $K$ or $\epsilon$ Tuning:** Automatically detects cluster centers via the largest spectral drop in gravitational torque $\tau_i = m_i \cdot \delta_i^2$.
- **Multi-Density Robustness:** Accurately separates compact pedestrian clusters from elongated cyclist trajectories and sparser vehicle point clouds.
- **Lightweight NumPy Core:** Zero heavy framework dependencies; drops directly into Python sensor-processing pipelines.

## Quick Start
```bash
pip install -r requirements.txt
python torque_clustering.py
```
