"""Forecast metrics, NaN-aware, with the GIFT-Eval definitions (GluonTS evaluation).

Scores are first computed per series, then `aggregate` reduces them per dataset family:
- MASE: mean over series of MAE / in-sample seasonal-naive MAE.
- sMAPE: mean over series, in [0, 2].
- WQL (the GIFT-Eval "CRPS"): sum of quantile losses over all series and steps of a family,
  divided by the sum of |target|, then averaged over the quantile levels.
"""

import warnings

import numpy as np
import pandas as pd


def seasonal_error(history: np.ndarray, season: int) -> float:
    """Mean absolute error of the in-sample seasonal naive forecast (GluonTS falls back to lag 1)."""
    lag = season if len(history) > season else 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(np.nanmean(np.abs(history[lag:] - history[:-lag])))


def mase(target: np.ndarray, forecast: np.ndarray, history: np.ndarray, season: int) -> float:
    scale = seasonal_error(history, season)
    if not scale > 0:
        return np.nan
    return float(np.nanmean(np.abs(target - forecast)) / scale)


def smape(target: np.ndarray, forecast: np.ndarray) -> float:
    denominator = np.abs(target) + np.abs(forecast)
    valid = ~np.isnan(target) & (denominator > 0)
    if not valid.any():
        return np.nan
    return float(np.mean(2 * np.abs(target - forecast)[valid] / denominator[valid]))


def quantile_losses(target: np.ndarray, quantiles: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Per level, the sum over observed steps of 2 x the pinball loss (GluonTS `quantile_loss`)."""
    observed = ~np.isnan(target)
    errors = target[observed][None, :] - quantiles[:, observed]
    return 2 * np.sum(np.maximum(levels[:, None] * errors, (levels[:, None] - 1) * errors), axis=1)


def aggregate(item_scores: pd.DataFrame, levels: np.ndarray) -> pd.DataFrame:
    """Reduce per-series scores to one row per (family, model).

    `item_scores` has columns family, model, mase, smape, abs_target and ql_<level> for each level.
    """
    loss_columns = [f"ql_{level:.1f}" for level in levels]
    grouped = item_scores.groupby(["family", "model"])
    sums = grouped[[*loss_columns, "abs_target"]].sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        wql = (sums[loss_columns].to_numpy() / sums[["abs_target"]].to_numpy()).mean(axis=1)
    return pd.DataFrame({
        "mase": grouped["mase"].mean(),
        "smape": grouped["smape"].mean(),
        "wql": np.where(sums["abs_target"].to_numpy() > 0, wql, np.nan),
        "n_series": grouped.size(),
        "failures": grouped["failed"].sum(),
    }).reset_index()


def relative_to_reference(family_scores: pd.DataFrame, reference: str, metrics: list[str]) -> pd.DataFrame:
    """Divide each family's scores by the reference model's, then take the geometric mean over the
    families where every model has a finite positive score (the GIFT-Eval leaderboard summary)."""
    wide = family_scores.pivot(index="family", columns="model", values=metrics)
    rows = {}
    for metric in metrics:
        ratios = wide[metric].div(wide[metric][reference], axis=0)
        ratios = ratios[(ratios > 0).all(axis=1) & np.isfinite(ratios).all(axis=1)]
        ranks = wide[metric].loc[ratios.index].rank(axis=1)
        rows[f"{metric}_geomean_relative"] = np.exp(np.log(ratios).mean())
        rows[f"{metric}_mean_rank"] = ranks.mean()
        rows[f"{metric}_families"] = pd.Series(len(ratios), index=ratios.columns)
    return pd.DataFrame(rows).sort_values(f"{metrics[0]}_geomean_relative")
