"""Local statistical baselines. Each one fits a single NaN-free history and returns a point forecast
plus the quantiles 0.1 ... 0.9, the format that GIFT-Eval scores (MASE on the median, CRPS on quantiles).

- naive, seasonal_naive: references; GIFT-Eval normalises every score by seasonal naive.
- regression: OLS on intercept + linear trend + seasonal indicator functions.
- regression_arima: the same regression, then a non-seasonal AutoARIMA on its residuals.
- sarima: AutoARIMA with a seasonal part (Hyndman-Khandakar stepwise search).
- ets: AutoETS (exponential smoothing state-space model chosen by AICc).
"""

import os

# Cache the numba-compiled statsforecast kernels on disk; must be set before the import.
os.environ.setdefault("NIXTLA_NUMBA_CACHE", "1")

from collections.abc import Callable  # noqa: E402
from dataclasses import dataclass  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import norm  # noqa: E402
from statsforecast.models import AutoARIMA, AutoETS, Naive, SeasonalNaive  # noqa: E402

QUANTILE_LEVELS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
# Central prediction intervals whose bounds are the quantiles above.
_INTERVAL_LEVELS = [20, 40, 60, 80]
# Seasonal indicators above this period need too many columns: use Fourier terms instead.
MAX_INDICATOR_SEASON = 168
FOURIER_HARMONICS = 10
# The Kalman filter of a seasonal ARIMA has about `season` states, so one AutoARIMA search takes
# minutes at season 48. Above this cap, fit a non-seasonal ARIMA; regression_arima covers the season.
SARIMA_MAX_SEASON = 24
# Search bounds of every AutoARIMA here. The default search (p, q <= 5, P, Q <= 2) took 55 s on an
# hourly series of 2,048 steps; these bounds were 3.7x to 5.8x faster on 500 and 1,000 steps.
ARIMA_SEARCH = {"max_p": 2, "max_q": 2, "max_P": 1, "max_Q": 1, "max_order": 4, "nmodels": 30}
# statsforecast's ETS does not support seasons above 24.
ETS_MAX_SEASON = 24


@dataclass(frozen=True)
class Forecast:
    mean: np.ndarray
    quantiles: np.ndarray  # (len(QUANTILE_LEVELS), horizon)


type Model = Callable[[np.ndarray, int, int], Forecast]


def usable_season(season: int, n_obs: int, max_season: int) -> int:
    """Season length that a model can estimate: at least two full cycles, at most `max_season`."""
    return season if 2 <= season <= max_season and n_obs >= 2 * season else 1


def _from_intervals(output: dict[str, np.ndarray]) -> Forecast:
    columns = []
    for level in QUANTILE_LEVELS:
        if level < 0.5:
            columns.append(output[f"lo-{round((1 - 2 * level) * 100)}"])
        elif level > 0.5:
            columns.append(output[f"hi-{round((2 * level - 1) * 100)}"])
        else:
            columns.append(output["mean"])
    return Forecast(mean=output["mean"], quantiles=np.stack(columns))


def naive(history: np.ndarray, horizon: int, season: int) -> Forecast:
    return _from_intervals(Naive().forecast(y=history, h=horizon, level=_INTERVAL_LEVELS))


def seasonal_naive(history: np.ndarray, horizon: int, season: int) -> Forecast:
    season = usable_season(season, len(history), max_season=len(history))
    return _from_intervals(
        SeasonalNaive(season_length=season).forecast(y=history, h=horizon, level=_INTERVAL_LEVELS),
    )


def seasonal_design(steps: np.ndarray, n_history: int, season: int) -> np.ndarray:
    """Columns: intercept, linear trend, then one indicator per season position but the first
    (or Fourier pairs when the season is long). `steps` counts from the first history point."""
    columns = [np.ones(len(steps)), steps / n_history]
    if 2 <= season <= MAX_INDICATOR_SEASON:
        phase = steps % season
        columns += [(phase == position).astype(np.float64) for position in range(1, season)]
    elif season > MAX_INDICATOR_SEASON:
        for harmonic in range(1, FOURIER_HARMONICS + 1):
            angle = 2 * np.pi * harmonic * steps / season
            columns += [np.sin(angle), np.cos(angle)]
    return np.column_stack(columns)


def _fit_regression(history: np.ndarray, horizon: int, season: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Return the forecast mean, the in-sample residuals and the residual standard deviation."""
    season = usable_season(season, len(history), max_season=len(history))
    design = seasonal_design(np.arange(len(history) + horizon), len(history), season)
    fit_design, future_design = design[: len(history)], design[len(history) :]
    coefficients, *_ = np.linalg.lstsq(fit_design, history, rcond=None)
    residuals = history - fit_design @ coefficients
    degrees_of_freedom = max(1, len(history) - fit_design.shape[1])
    sigma = float(np.sqrt(np.sum(residuals**2) / degrees_of_freedom))
    return future_design @ coefficients, residuals, sigma


def regression(history: np.ndarray, horizon: int, season: int) -> Forecast:
    """Gaussian quantiles from the residual spread; parameter uncertainty is ignored."""
    mean, _, sigma = _fit_regression(history, horizon, season)
    return Forecast(mean=mean, quantiles=mean[None, :] + sigma * norm.ppf(QUANTILE_LEVELS)[:, None])


def regression_arima(history: np.ndarray, horizon: int, season: int) -> Forecast:
    """Deterministic trend and season by OLS, short-term dynamics by ARIMA on what is left."""
    mean, residuals, _ = _fit_regression(history, horizon, season)
    residual_forecast = _from_intervals(
        AutoARIMA(season_length=1, **ARIMA_SEARCH).forecast(y=residuals, h=horizon, level=_INTERVAL_LEVELS),
    )
    return Forecast(mean=mean + residual_forecast.mean, quantiles=mean[None, :] + residual_forecast.quantiles)


def sarima(history: np.ndarray, horizon: int, season: int) -> Forecast:
    season = usable_season(season, len(history), SARIMA_MAX_SEASON)
    return _from_intervals(
        AutoARIMA(season_length=season, **ARIMA_SEARCH).forecast(y=history, h=horizon, level=_INTERVAL_LEVELS),
    )


def ets(history: np.ndarray, horizon: int, season: int) -> Forecast:
    """Additive errors only ("AZZ"): with multiplicative errors, AICc picked models with exploding
    analytic intervals (80 % interval up to 1e22 wide; CRPS > 5x seasonal naive on 70 of 1,751 series)."""
    season = usable_season(season, len(history), ETS_MAX_SEASON)
    return _from_intervals(
        AutoETS(season_length=season, model="AZZ").forecast(y=history, h=horizon, level=_INTERVAL_LEVELS),
    )


MODELS: dict[str, Model] = {
    "naive": naive,
    "seasonal_naive": seasonal_naive,
    "regression": regression,
    "regression_arima": regression_arima,
    "sarima": sarima,
    "ets": ets,
}
