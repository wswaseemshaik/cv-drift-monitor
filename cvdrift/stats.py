"""Small numeric helpers so monitor.py stays readable."""

from __future__ import annotations

import numpy as np


def mean_std(xs: list[float]) -> tuple[float, float]:
    if not xs:
        return 0.0, 0.0
    a = np.asarray(xs, dtype=np.float64)
    return float(a.mean()), float(a.std())


def centroid(vecs: list[np.ndarray] | np.ndarray) -> np.ndarray:
    a = np.asarray(vecs)
    return a.mean(axis=0)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    na = np.linalg.norm(a) + 1e-12
    nb = np.linalg.norm(b) + 1e-12
    return float(np.dot(a, b) / (na * nb))


def chi_square(p: np.ndarray, q: np.ndarray) -> float:
    """
    Symmetric chi-square distance, bounded roughly in [0, 2].

    Good for comparing normalized histograms.
    """
    p = np.asarray(p, dtype=np.float64).ravel()
    q = np.asarray(q, dtype=np.float64).ravel()
    denom = p + q + 1e-12
    return float(np.sum((p - q) ** 2 / denom))


def percent_change(before: float, after: float) -> float:
    if before == 0:
        return 0.0
    return (after - before) / before
