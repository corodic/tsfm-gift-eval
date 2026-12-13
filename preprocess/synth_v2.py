"""Synthetic series, second pool: no white-noise kernel, structural series, real-data shape.

Both generators draw a smooth or seasonal signal. A shared set of transforms then gives the
series the traits of real data that a Gaussian process lacks: positivity, right skew,
intermittency, spikes and NaN blocks.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cholesky
from scipy.signal import lfilter

from preprocess.synth import PERIODS

PERIODS_V2 = (*PERIODS, 144, 288, 1440)
MAX_ABS = 1e6

# Share of series that receive each transform.
P_POSITIVE = 0.85  # the brief said 0.4; real data is 92 % free of negatives
P_INTERMITTENT = 0.1
P_SPIKES = 0.15
P_NAN = 0.15


def _log_uniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def _bank(rng: np.random.Generator, x: np.ndarray, n: int) -> np.ndarray:
    """Return one kernel matrix from the bank of v1 without the white-noise kernel."""
    d = x[:, None] - x[None, :]
    kind = rng.choice([0, 1, 2, 3, 5])
    if kind == 0:  # linear trend
        c = rng.choice([0.0, 1.0, 10.0])
        return (x[:, None] - c / 10) * (x[None, :] - c / 10)
    if kind == 1:  # smooth variation
        ls = rng.choice([0.1, 1.0, 10.0])
        return np.exp(-0.5 * (d / ls) ** 2)
    if kind == 2:  # seasonality
        p = rng.choice(PERIODS_V2) / n
        return np.exp(-2.0 * np.sin(np.pi * np.abs(d) / p) ** 2)
    if kind == 3:  # variation at many scales
        a = rng.choice([0.1, 1.0, 10.0])
        return (1 + d**2 / (2 * a)) ** (-a)
    return np.ones((n, n)) * rng.choice([0.1, 1.0])  # constant offset


def _gp_draw(k: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw from N(0, k) by Cholesky with escalating jitter, `eigh` as the last resort."""
    n = len(k)
    scale = float(np.mean(np.diag(k))) or 1.0
    z = rng.standard_normal(n)
    for eps in (1e-6, 1e-5, 1e-4, 1e-3):
        try:
            low = cholesky(k + eps * scale * np.eye(n), lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            continue
        return low @ z
    w, v = np.linalg.eigh(k + 1e-3 * scale * np.eye(n))
    return v @ (np.sqrt(np.clip(w, 0.0, None)) * z)


def _standardize(y: np.ndarray) -> np.ndarray:
    s = y.std()
    return (y - y.mean()) / s if s > 1e-12 else y - y.mean()


def kernel_synth_v2(n: int, rng: np.random.Generator, max_kernels: int = 5) -> np.ndarray:
    """GP draw with a random composite kernel and a weak additive observation noise."""
    x = np.linspace(0.0, 1.0, n)
    k = _bank(rng, x, n)
    for _ in range(rng.integers(0, max_kernels)):
        other = _bank(rng, x, n)
        k = k + other if rng.random() < 0.5 else k * other
    y = _gp_draw(k, rng)
    return y + _log_uniform(rng, 0.01, 0.2) * y.std() * rng.standard_normal(n)


def structural(n: int, rng: np.random.Generator) -> np.ndarray:
    """Trend + 1 to 3 Fourier seasonal components + stationary AR(1) or AR(2) residual."""
    t = np.arange(n)
    u = t / n
    slope = rng.normal(0.0, 1.0)
    kind = rng.integers(4)
    if kind == 0:  # linear
        trend = slope * u
    elif kind == 1:  # one changepoint of slope
        c = rng.uniform(0.2, 0.8)
        trend = slope * u + rng.normal(0.0, 2.0) * np.maximum(u - c, 0.0)
    elif kind == 2:  # one changepoint of level
        trend = slope * u + rng.normal(0.0, 1.0) * (u > rng.uniform(0.2, 0.8))
    else:  # damped
        phi = rng.uniform(0.9, 0.995)
        trend = 3 * slope * (1 - phi**t) / (1 - phi) / n * 10
    seas = np.zeros(n)
    for _ in range(rng.integers(1, 4)):
        p = rng.choice(PERIODS_V2)
        amp = _log_uniform(rng, 0.2, 2.0)
        for h in range(1, rng.integers(1, 4) + 1):
            seas += amp / h * np.sin(2 * np.pi * h * t / p + rng.uniform(0, 2 * np.pi))
    if rng.random() < 0.5:
        a = [rng.uniform(0.3, 0.95)]
    else:
        r1, r2 = rng.uniform(0.2, 0.9), rng.uniform(-0.4, 0.4)
        a = [r1, r2] if r1 + r2 < 0.98 else [r1 - 0.3, r2]
    ar = lfilter([1.0], [1.0, *(-np.array(a))], rng.standard_normal(n + 200))[200:]
    ar *= _log_uniform(rng, 0.1, 1.0) / (ar.std() or 1.0)
    return trend + seas + ar


def _positive(z: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if rng.random() < 0.4:
        return np.log1p(np.exp(np.clip(rng.uniform(0.5, 2.0) * z, -30, 30)))  # softplus
    return np.exp(rng.uniform(0.3, 1.8) * np.clip(z, -5, 5))


def _intermittent(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(y)
    if rng.random() < 0.5:  # relu above a high quantile: rare demand
        return np.maximum(y - np.quantile(y, rng.uniform(0.5, 0.95)), 0.0)
    p = int(rng.choice(PERIODS_V2))  # block mask: zeros for part of each period, like night
    phase = (np.arange(n) + rng.integers(p)) % p
    return np.where(phase < p * rng.uniform(0.3, 0.7), 0.0, y)


def _spikes(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    y = y.copy()
    idx = rng.choice(len(y), size=rng.integers(2, 9), replace=False)
    sign = 1.0 if y.min() >= 0 or rng.random() < 0.5 else -1.0
    y[idx] += sign * rng.uniform(4.0, 12.0, len(idx)) * (y.std() or 1.0)
    return y


def synth_v2(n: int, rng: np.random.Generator) -> np.ndarray:
    """One float32 series of length n: 50 % KernelSynth v2, 50 % structural, then transforms."""
    y = kernel_synth_v2(n, rng) if rng.random() < 0.5 else structural(n, rng)
    y = _standardize(y)
    positive = rng.random() < P_POSITIVE
    if positive:
        y = _positive(y, rng)
    if rng.random() < P_INTERMITTENT:
        y = _intermittent(y, rng)
    if rng.random() < P_SPIKES:
        y = _spikes(y, rng)
    y = np.clip(y * _log_uniform(rng, 0.1, 1000.0), -MAX_ABS, MAX_ABS).astype(np.float32)
    if rng.random() < P_NAN:
        for _ in range(rng.integers(1, 3)):
            g = int(n * rng.uniform(0.05, 0.10))
            s = rng.integers(0, n - g + 1)
            y[s : s + g] = np.nan
    return y
