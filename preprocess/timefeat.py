"""Time information for the frequency and calendar embeddings.

A window carries three numbers, as one row of a float64 `time` array:
  0: log(seconds per step) for the frequency embedding, NaN for the unknown token (synthetic
     series, TSMixup, or a step length outside the training frequencies, such as 10S; a model
     with `freq_interpolate` reads column 2 instead, so 10S falls between 4S and T);
  1: the timestamp of the first step of the window, in Unix seconds (NaN: no calendar);
  2: the seconds per step (NaN: no calendar).
Calendar features are the sin and cos of five cycles at the first step of each patch, plus a
valid bit. They are computed in float64 numpy: float32 epoch seconds are exact to only ~2 minutes.
MULTIPATCH lists the (patch, context, horizon) of a model whose patch size follows the step length.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd

# The frequencies of the training slice (data/gep/datasets.json).
TRAIN_FREQS = (
    "4S", "T", "5T", "10T", "15T", "30T", "H", "6H", "D", "W", "W-SUN", "M", "MS", "Q-DEC", "A-DEC",
)  # fmt: skip
CYCLES = 5  # minute of hour, hour of day, day of week, day of month, month of year
N_CAL = 2 * CYCLES + 1  # sin and cos of each cycle, then the valid bit
# Outside [YEAR_MIN, YEAR_MAX], a window start counts as a placeholder. A model with
# calendar_min_year 1850 keeps the historical starts of cmip6, project_tycho and M3.
YEAR_MIN, YEAR_MAX = 1975, 2026
MONTH, QUARTER, YEAR = 2_629_746.0, 7_889_238.0, 31_556_952.0


def seconds_per_step(freq: str | None) -> float:
    """Mean length of one step in seconds (mean month and year lengths); NaN if unknown."""
    if not freq:
        return math.nan
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)  # pandas renamed T, H, M, Q, A
            offset = pd.tseries.frequencies.to_offset(freq)
    except ValueError:
        return math.nan
    if isinstance(offset, pd.offsets.Tick):
        return offset.nanos / 1e9
    kind = type(offset).__name__
    for prefix, seconds in (
        ("Week", 604_800.0),
        ("Month", MONTH),
        ("BusinessMonth", MONTH),
        ("Quarter", QUARTER),
        ("Year", YEAR),
        ("BusinessDay", 86_400.0),
    ):
        if kind.startswith(prefix):
            return offset.n * seconds
    return math.nan


KNOWN_SECONDS = np.array(sorted({seconds_per_step(f) for f in TRAIN_FREQS}))


def freq_feature(seconds: float) -> float:
    """log(seconds per step) if the step length is one of the training frequencies, else NaN."""
    if not np.isfinite(seconds) or not np.isclose(KNOWN_SECONDS, seconds, rtol=1e-6).any():
        return math.nan
    return math.log(seconds)


def calendar(
    start: np.ndarray, step: np.ndarray, n_patches: int, patch: int, min_year: int = YEAR_MIN
) -> np.ndarray:
    """Calendar features (B, n_patches, N_CAL) at the first step of each patch.

    `start` and `step` are (B,) seconds. A window gets all zeros (valid bit 0) when either is NaN or
    when the year of its first step is outside [min_year, YEAR_MAX].
    """
    start, step = np.asarray(start, np.float64), np.asarray(step, np.float64)
    first = np.where(np.isfinite(start), start, 0.0)
    years = np.floor(first).astype(np.int64).astype("datetime64[s]").astype("datetime64[Y]")
    year = years.astype(np.int64) + 1970
    valid = np.isfinite(start) & np.isfinite(step) & (year >= min_year) & (year <= YEAR_MAX)
    offsets = np.arange(n_patches, dtype=np.float64) * patch
    step_ok = np.where(valid, step, 0.0)
    seconds = np.where(valid, first, 0.0)[:, None] + offsets[None, :] * step_ok[:, None]
    stamps = np.floor(seconds).astype(np.int64).astype("datetime64[s]")
    days = stamps.astype("datetime64[D]")
    months = stamps.astype("datetime64[M]")
    minute = (stamps.astype("datetime64[m]") - stamps.astype("datetime64[h]")).astype(np.int64)
    hour = (stamps.astype("datetime64[h]") - days).astype(np.int64)
    weekday = (days.astype(np.int64) + 3) % 7  # 1970-01-01 was a Thursday; Monday is 0
    monthday = (days - months.astype("datetime64[D]")).astype(np.int64)
    month = months.astype(np.int64) % 12
    cycles = [minute / 60, hour / 24, weekday / 7, monthday / 31, month / 12]
    phase = 2 * np.pi * np.stack(cycles, -1)
    features = np.concatenate([np.sin(phase), np.cos(phase), np.ones_like(phase[..., :1])], -1)
    return np.where(valid[:, None, None], features, 0.0).astype(np.float32)


# Multi-patch buckets (patch, context, horizon), from daily steps down: each gives 64 context
# tokens and 16 future tokens, so one transformer serves the three.
MULTIPATCH = ((8, 512, 128), (16, 1024, 256), (32, 2048, 512))


def multipatch_bucket(seconds: float) -> int:
    """Index in MULTIPATCH for a step length in seconds.

    0 for daily and longer steps. 2 below 10 minutes, and for 15 minutes: a day of 96 steps fills
    3 patches of 32, and the 2048-step context holds 21 days. 1 for the others (10T, 30T, H, 6H,
    where a day of 144 steps fills 9 patches of 16), and for an unknown step length.
    """
    if not np.isfinite(seconds):
        return 1
    if seconds >= 86_400:
        return 0
    if seconds < 600 or np.isclose(seconds, 900):
        return 2
    return 1
