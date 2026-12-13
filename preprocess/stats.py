"""Compute descriptive statistics on the sampled series.

Writes, under data/stats/:
- series.parquet: one row per (series, variate): shape, time axis, missing values, value
  distribution, autocorrelation, trend and seasonal strength, dominant period.
- cross_series.parquet: one row per pair of series of one family that overlap in time.
- cross_variate.parquet: one row per multivariate series: correlation between its variates.
- families.parquet: per family checks of the time axis and duplicates.

Usage: uv run python -m preprocess.stats
"""

import argparse
import hashlib
import math
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal, stats
from statsmodels.tsa.seasonal import STL

from preprocess.frequency import Frequency, last_timestamp, parse_frequency, start_ordinal

DYNAMICS_MAX_POINTS = 20_000
MAX_SEASON_FOR_STL = 5_000
CROSS_SERIES_MAX = 30
CROSS_SERIES_MIN_OVERLAP = 30
NEAR_CONSTANT_MODE_SHARE = 0.95
RANDOM_MISSING_RUNS_RATIO = 0.5

type Stats = dict[str, float | int | str | bool]


@dataclass(frozen=True)
class AlignedSeries:
    """A univariate series placed on the integer time axis of its frequency (in base units)."""

    item_id: str
    first: int
    step: int
    values: np.ndarray


def missing_profile(values: np.ndarray) -> Stats:
    """Describe where the NaNs are: at the edges, scattered at random, or in blocks.

    A runs test classifies interior NaNs: with independent missingness at rate p, a series of n
    points holds about n * p * (1 - p) runs of NaNs. Far fewer runs than that means blocks.
    """
    missing = np.isnan(values)
    n_missing = int(missing.sum())
    profile: Stats = {"missing_rate": n_missing / len(values), "leading_missing": 0, "trailing_missing": 0}
    if n_missing == 0:
        return profile | {"missing_runs": 0, "max_missing_run": 0, "runs_ratio": np.nan, "missing_pattern": "none"}
    if n_missing == len(values):
        return profile | {"missing_runs": 1, "max_missing_run": len(values), "runs_ratio": np.nan,
                          "missing_pattern": "all"}  # fmt: skip
    observed = np.flatnonzero(~missing)
    interior = missing[observed[0] : observed[-1] + 1]
    starts = np.flatnonzero(np.diff(np.concatenate(([0], interior.astype(np.int8)))) == 1)
    ends = np.flatnonzero(np.diff(np.concatenate((interior.astype(np.int8), [0]))) == -1)
    run_lengths = ends - starts + 1
    rate = interior.mean()
    expected_runs = len(interior) * rate * (1 - rate)
    runs_ratio = len(run_lengths) / expected_runs if expected_runs > 0 else np.nan
    if len(run_lengths) == 0:
        pattern = "edges"
    elif runs_ratio >= RANDOM_MISSING_RUNS_RATIO:
        pattern = "scattered"
    else:
        pattern = "blocks"
    return profile | {
        "leading_missing": int(observed[0]),
        "trailing_missing": int(len(values) - 1 - observed[-1]),
        "missing_runs": len(run_lengths),
        "max_missing_run": int(run_lengths.max()) if len(run_lengths) else 0,
        "runs_ratio": runs_ratio,
        "missing_pattern": pattern,
    }


def value_profile(observed: np.ndarray) -> Stats:
    """Distribution of the observed values; NaN-free input."""
    if len(observed) == 0:
        return {}
    quantiles = np.quantile(observed, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    uniques, counts = np.unique(observed, return_counts=True)
    std = float(observed.std())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        skew = float(stats.skew(observed)) if std > 0 else np.nan
        kurtosis = float(stats.kurtosis(observed)) if std > 0 else np.nan
    mean = float(observed.mean())
    return {
        "mean": mean,
        "std": std,
        "cv": std / abs(mean) if mean != 0 else np.nan,
        "min": float(observed.min()),
        "q01": quantiles[0],
        "q05": quantiles[1],
        "q25": quantiles[2],
        "median": quantiles[3],
        "q75": quantiles[4],
        "q95": quantiles[5],
        "q99": quantiles[6],
        "max": float(observed.max()),
        "skew": skew,
        "kurtosis": kurtosis,
        "zero_share": float((observed == 0).mean()),
        "negative_share": float((observed < 0).mean()),
        "integer_valued": bool(np.all(observed == np.round(observed))),
        "n_unique": len(uniques),
        "mode_share": float(counts.max() / len(observed)),
        "constant": len(uniques) == 1,
        "near_constant": len(uniques) > 1 and counts.max() / len(observed) >= NEAR_CONSTANT_MODE_SHARE,
    }


def fill_interior(values: np.ndarray) -> np.ndarray:
    """Drop leading and trailing NaNs and fill the interior ones by linear interpolation."""
    observed = np.flatnonzero(~np.isnan(values))
    if len(observed) == 0:
        return values[:0]
    trimmed = values[observed[0] : observed[-1] + 1].astype(np.float64)
    gaps = np.isnan(trimmed)
    if gaps.any():
        positions = np.arange(len(trimmed))
        trimmed[gaps] = np.interp(positions[gaps], positions[~gaps], trimmed[~gaps])
    return trimmed


def autocorrelation(values: np.ndarray, max_lag: int) -> np.ndarray:
    """Sample ACF for lags 0..max_lag (FFT); NaN-free input."""
    centered = values - values.mean()
    spectrum = np.fft.rfft(centered, n=2 * len(centered))
    autocovariance = np.fft.irfft(spectrum * np.conj(spectrum))[: max_lag + 1]
    if autocovariance[0] <= 0:
        return np.full(max_lag + 1, np.nan)
    return autocovariance / autocovariance[0]


def _next_odd(value: int) -> int:
    return value if value % 2 else value + 1


def decomposition_strength(values: np.ndarray, season: int) -> tuple[float, float]:
    """Trend and seasonal strength in [0, 1] (Wang, Smith and Hyndman, 2006).

    With at least two full seasons, the decomposition is STL. Otherwise the trend is a centred moving
    average over a tenth of the series, and the seasonal strength is NaN.
    """
    if np.var(values) == 0:
        return np.nan, np.nan
    if 2 <= season <= MAX_SEASON_FOR_STL and len(values) >= 2 * season + 1:
        # R's stl() default jumps (window / 10): 16-30x faster here, same strengths to 3 decimals.
        trend_window = _next_odd(math.ceil(1.5 * season / (1 - 1.5 / 7)))
        fit = STL(
            values,
            period=season,
            robust=False,
            trend_jump=math.ceil(trend_window / 10),
            low_pass_jump=math.ceil(_next_odd(season) / 10),
        ).fit()
        remainder = fit.resid
        trend_strength = 1 - np.var(remainder) / np.var(fit.trend + remainder)
        seasonal_strength = 1 - np.var(remainder) / np.var(fit.seasonal + remainder)
        return max(0.0, trend_strength), max(0.0, seasonal_strength)
    window = max(3, len(values) // 10) | 1
    trend = pd.Series(values).rolling(window, center=True, min_periods=1).mean().to_numpy()
    return max(0.0, 1 - np.var(values - trend) / np.var(values)), np.nan


def spectrum_profile(values: np.ndarray) -> Stats:
    """Dominant period (in steps) of the linearly detrended series, its share of the power, and the
    normalised spectral entropy (1 = white noise, near 0 = one pure cycle)."""
    if len(values) < 8 or np.var(values) == 0:
        return {"dominant_period": np.nan, "peak_power_share": np.nan, "spectral_entropy": np.nan}
    frequencies, power = signal.periodogram(values, detrend="linear")
    frequencies, power = frequencies[1:], power[1:]
    total = power.sum()
    if total <= 0:
        return {"dominant_period": np.nan, "peak_power_share": np.nan, "spectral_entropy": np.nan}
    shares = power / total
    peak = int(np.argmax(power))
    entropy = -np.sum(shares[shares > 0] * np.log(shares[shares > 0])) / np.log(len(shares))
    return {
        "dominant_period": 1 / frequencies[peak],
        "peak_power_share": float(shares[peak]),
        "spectral_entropy": float(entropy),
    }


def dynamics_profile(values: np.ndarray, season: int) -> Stats:
    """Autocorrelation, decomposition strength and spectrum on the last DYNAMICS_MAX_POINTS filled points."""
    filled = fill_interior(values)[-max(DYNAMICS_MAX_POINTS, 3 * min(season, MAX_SEASON_FOR_STL)) :]
    if len(filled) < 8:
        return {"dynamics_points": len(filled)}
    max_lag = min(len(filled) - 1, max(1, season))
    acf = autocorrelation(filled, max_lag)
    diff_acf = autocorrelation(np.diff(filled), 1) if len(filled) > 2 else np.full(2, np.nan)
    trend_strength, seasonal_strength = decomposition_strength(filled, season)
    return {
        "dynamics_points": len(filled),
        "acf1": float(acf[1]),
        "acf_season": float(acf[season]) if 1 < season <= max_lag and len(filled) > 2 * season else np.nan,
        "diff_acf1": float(diff_acf[1]),
        "trend_strength": trend_strength,
        "seasonal_strength": seasonal_strength,
    } | spectrum_profile(filled)


def series_rows(row: dict[str, object], frequency: Frequency) -> list[Stats]:
    """One stats row per variate of one sampled series."""
    target = np.stack(row["target"]).astype(np.float64)
    covariates = row.get("past_feat_dynamic_real")
    n_covariates = 0 if covariates is None else len(covariates)
    start = pd.Timestamp(row["start"])
    base: Stats = {
        "family": row["family"],
        "subset": row["dataset_name"],
        "item_id": row["item_id"],
        "freq": row["freq"],
        "freq_label": frequency.label,
        "unit": frequency.unit,
        "model_season": frequency.model_season,
        "start": start,
        "end": last_timestamp(start, frequency, target.shape[1]),
        "length": target.shape[1],
        "n_variates": target.shape[0],
        "n_covariates": n_covariates,
    }
    rows = []
    for variate, values in enumerate(target):
        observed = values[~np.isnan(values)]
        rows.append(
            base
            | {"variate": variate}
            | missing_profile(values)
            | value_profile(observed)
            | dynamics_profile(values, frequency.model_season),
        )
    return rows


def _pair_correlation(first: np.ndarray, second: np.ndarray) -> float:
    jointly = ~(np.isnan(first) | np.isnan(second))
    if jointly.sum() < CROSS_SERIES_MIN_OVERLAP:
        return np.nan
    first, second = first[jointly], second[jointly]
    if first.std() == 0 or second.std() == 0:
        return np.nan
    return float(np.corrcoef(first, second)[0, 1])


def cross_variate_row(target: np.ndarray) -> Stats:
    """Mean and max absolute correlation between the variates of one series, on levels and on differences."""
    level_corr = [
        _pair_correlation(target[first], target[second]) for first, second in combinations(range(len(target)), 2)
    ]
    differences = np.diff(target, axis=1)
    diff_corr = [
        _pair_correlation(differences[first], differences[second])
        for first, second in combinations(range(len(target)), 2)
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return {
            "n_variates": len(target),
            "mean_abs_corr_level": float(np.nanmean(np.abs(level_corr))),
            "max_abs_corr_level": float(np.nanmax(np.abs(level_corr))),
            "mean_abs_corr_diff": float(np.nanmean(np.abs(diff_corr))),
            "valid_pairs": int(np.isfinite(level_corr).sum()),
        }


def cross_series_rows(series: list[AlignedSeries]) -> list[Stats]:
    """Correlation of each pair of series on their common time steps (levels and first differences)."""
    rows = []
    for first, second in combinations(series, 2):
        if first.step != second.step or (second.first - first.first) % first.step:
            continue
        begin = max(first.first, second.first)
        stop = min(first.first + first.step * len(first.values), second.first + second.step * len(second.values))
        overlap = (stop - begin) // first.step
        if overlap < CROSS_SERIES_MIN_OVERLAP:
            continue
        first_values = first.values[(begin - first.first) // first.step :][:overlap][-DYNAMICS_MAX_POINTS:]
        second_values = second.values[(begin - second.first) // second.step :][:overlap][-DYNAMICS_MAX_POINTS:]
        rows.append({
            "first": first.item_id,
            "second": second.item_id,
            "overlap": overlap,
            "corr_level": _pair_correlation(first_values, second_values),
            "corr_diff": _pair_correlation(np.diff(first_values), np.diff(second_values)),
        })
    return rows


def family_stats(path: Path) -> tuple[list[Stats], list[Stats], list[Stats], Stats]:
    """All statistics of one family sample file."""
    family = path.stem
    frame = pd.read_parquet(path)
    frame["family"] = family
    series: list[Stats] = []
    variates: list[Stats] = []
    aligned: list[AlignedSeries] = []
    bad_freq = 0
    digests = set()
    for row in frame.to_dict("records"):
        target = np.stack(row["target"]).astype(np.float64)
        digests.add(hashlib.sha1(target.tobytes(), usedforsecurity=False).hexdigest())
        try:
            frequency = parse_frequency(row["freq"])
        except ValueError:
            bad_freq += 1
            continue
        series.extend(series_rows(row, frequency))
        if len(target) > 1:
            variates.append({"family": family, "item_id": row["item_id"]} | cross_variate_row(target))
        if len(aligned) < CROSS_SERIES_MAX:
            first = start_ordinal(pd.Timestamp(row["start"]), frequency)
            aligned.append(AlignedSeries(row["item_id"], first, frequency.multiple, target[0]))
    pairs = [{"family": family} | pair for pair in cross_series_rows(aligned)]
    checks: Stats = {
        "family": family,
        "rows_sampled": len(frame),
        "subsets_sampled": frame["dataset_name"].nunique(),
        "freqs": ",".join(sorted(frame["freq"].unique())),
        "unparsed_freq_rows": bad_freq,
        "null_start_rows": int(frame["start"].isna().sum()),
        "duplicate_item_ids": int(frame.duplicated(["dataset_name", "item_id"]).sum()),
        "duplicate_series": len(frame) - len(digests),
    }
    return series, pairs, variates, checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", type=Path, default=Path("data/sample"))
    parser.add_argument("--out", type=Path, default=Path("data/stats"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)

    paths = sorted(args.sample.glob("*.parquet"), key=lambda path: -path.stat().st_size)
    series: list[Stats] = []
    pairs: list[Stats] = []
    variates: list[Stats] = []
    checks: list[Stats] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done, (family_series, family_pairs, family_variates, family_checks) in enumerate(
            pool.map(family_stats, paths),
            start=1,
        ):
            series += family_series
            pairs += family_pairs
            variates += family_variates
            checks.append(family_checks)
            print(f"[{done}/{len(paths)}] {family_checks['family']}: {len(family_series)} rows", file=sys.stderr)

    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(series).to_parquet(args.out / "series.parquet", index=False)
    pd.DataFrame(pairs).to_parquet(args.out / "cross_series.parquet", index=False)
    pd.DataFrame(variates).to_parquet(args.out / "cross_variate.parquet", index=False)
    pd.DataFrame(checks).to_parquet(args.out / "families.parquet", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
