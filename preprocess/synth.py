"""Synthetic series and augmentation, after the Chronos paper (Ansari et al., 2024).

KernelSynth draws a series from a Gaussian process whose kernel is a random sum or
product of kernels from a fixed bank. TSMixup takes a convex combination of a few
real windows, each scaled to unit mean absolute value first.
"""

from __future__ import annotations

import numpy as np

# Periods in steps, for the usual sampling rates (hourly, daily, weekly, monthly, ...).
PERIODS = (4, 6, 7, 10, 12, 14, 24, 26, 30, 40, 48, 52, 60, 96, 168, 336, 365, 672)


def _bank(rng: np.random.Generator, x: np.ndarray, n: int) -> np.ndarray:
    """Return one kernel matrix drawn from the bank, on inputs x in [0, 1]."""
    d = x[:, None] - x[None, :]
    kind = rng.integers(6)
    if kind == 0:  # linear trend
        c = rng.choice([0.0, 1.0, 10.0])
        return (x[:, None] - c / 10) * (x[None, :] - c / 10)
    if kind == 1:  # smooth variation
        ls = rng.choice([0.1, 1.0, 10.0])
        return np.exp(-0.5 * (d / ls) ** 2)
    if kind == 2:  # seasonality
        p = rng.choice(PERIODS) / n
        return np.exp(-2.0 * np.sin(np.pi * np.abs(d) / p) ** 2)
    if kind == 3:  # variation at many scales
        a = rng.choice([0.1, 1.0, 10.0])
        return (1 + d**2 / (2 * a)) ** (-a)
    if kind == 4:  # noise
        return rng.choice([0.1, 1.0]) * np.eye(n)
    return np.ones((n, n)) * rng.choice([0.1, 1.0])  # constant offset


def kernel_synth(n: int, rng: np.random.Generator, max_kernels: int = 5) -> np.ndarray:
    """Draw one series of length n from a GP with a random composite kernel."""
    x = np.linspace(0.0, 1.0, n)
    k = _bank(rng, x, n)
    for _ in range(rng.integers(0, max_kernels)):
        other = _bank(rng, x, n)
        k = k + other if rng.random() < 0.5 else k * other
    k = k + 1e-5 * np.eye(n)
    w, v = np.linalg.eigh(k)  # robust to a kernel that is only positive semi-definite
    y = v @ (np.sqrt(np.clip(w, 0.0, None)) * rng.standard_normal(n))
    return y.astype(np.float32)


def tsmixup(windows: np.ndarray, rng: np.random.Generator, alpha: float = 1.5) -> np.ndarray:
    """Mix k windows (k, T) with Dirichlet weights after mean-absolute scaling.

    NaN counts as missing: a step is NaN in the result only if it is NaN in every window.
    """
    scale = np.nanmean(np.abs(windows), axis=1, keepdims=True)
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
    z = windows / scale
    w = rng.dirichlet(np.full(len(windows), alpha))[:, None]
    ok = np.isfinite(z)
    num = np.where(ok, z * w, 0.0).sum(0)
    den = np.where(ok, w, 0.0).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan).astype(np.float32)
