"""Shared stochastic field helpers used by simulation nodes (fingerprinted with the nodes that use them)."""
from __future__ import annotations

import numpy as np


def norm(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def blob_noise(rng: np.random.Generator, xyz: np.ndarray, spec: list[tuple[float, int, float]]) -> np.ndarray:
    """Sum of random spherical Gaussian blobs, normalised to unit std. spec = [(scale_deg, count, weight), ...]."""
    out = np.zeros(xyz.shape[0], dtype=np.float64)
    for scale_deg, count, weight in spec:
        centers = norm(rng.normal(size=(count, 3)))
        width = np.deg2rad(scale_deg) * np.exp(rng.normal(0.0, 0.25, size=count))
        a = rng.normal(0.0, 1.0, size=count)
        layer = np.zeros(xyz.shape[0], dtype=np.float64)
        for i in range(count):
            layer += a[i] * np.exp(-(1.0 - xyz @ centers[i]) / (1.0 - np.cos(width[i])))
        out += weight * (layer - layer.mean()) / (layer.std() + 1e-9)
    return out / (np.sqrt(sum(w * w for _, _, w in spec)) + 1e-12)
