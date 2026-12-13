"""Frequency rules shared by the pipeline: parsing, seasonal periods and forecast horizons.

The data uses legacy pandas aliases ("H", "T", "A-DEC", ...) that pandas 3 rejects, so the
pipeline parses them itself instead of calling `pandas.tseries.frequencies.to_offset`.
"""

import re
from dataclasses import dataclass

import pandas as pd

_FREQ_PATTERN = re.compile(r"^(\d*)([A-Za-z]+)(?:-[A-Za-z]+)?$")

# Legacy and current pandas aliases mapped to one unit name.
_UNIT_ALIASES = {
    "S": "s",
    "s": "s",
    "T": "min",
    "min": "min",
    "H": "h",
    "h": "h",
    "D": "D",
    "B": "B",
    "W": "W",
    "M": "M",
    "ME": "M",
    "MS": "M",
    "Q": "Q",
    "QE": "Q",
    "QS": "Q",
    "A": "Y",
    "AS": "Y",
    "Y": "Y",
    "YE": "Y",
    "YS": "Y",
}

# GluonTS `get_seasonality` defaults. GIFT-Eval scales MASE with them, so we do too.
_MASE_SEASONALITY = {"s": 3600, "min": 1440, "h": 24, "D": 1, "B": 5, "W": 1, "M": 12, "Q": 4, "Y": 1}

# Seasonal period that the models and the data description use: the daily cycle for
# sub-daily data, the weekly cycle for daily data, the yearly cycle above.
_MODEL_SEASONALITY = {"s": 86400, "min": 1440, "h": 24, "D": 7, "B": 5, "W": 52, "M": 12, "Q": 4, "Y": 1}

# GIFT-Eval short-term horizons (PRED_LENGTH_MAP, with Q and Y from its M4 map).
_HORIZON = {"s": 60, "min": 48, "h": 48, "D": 30, "B": 30, "W": 8, "M": 12, "Q": 8, "Y": 6}

# Pandas period alias for each unit, used to place series on a common time axis.
_PERIOD_ALIAS = {"s": "s", "min": "min", "h": "h", "D": "D", "B": "B", "W": "W", "M": "M", "Q": "Q", "Y": "Y"}


@dataclass(frozen=True)
class Frequency:
    unit: str
    multiple: int

    @property
    def mase_season(self) -> int:
        return _divide_period(_MASE_SEASONALITY[self.unit], self.multiple)

    @property
    def model_season(self) -> int:
        return _divide_period(_MODEL_SEASONALITY[self.unit], self.multiple)

    @property
    def horizon(self) -> int:
        return _HORIZON[self.unit]

    @property
    def label(self) -> str:
        return self.unit if self.multiple == 1 else f"{self.multiple}{self.unit}"


def _divide_period(base_period: int, multiple: int) -> int:
    """Return the period in steps of `multiple` base units, or 1 if it does not divide evenly (GluonTS rule)."""
    period, remainder = divmod(base_period, multiple)
    return period if remainder == 0 and period > 0 else 1


def parse_frequency(freq: str) -> Frequency:
    match = _FREQ_PATTERN.match(freq.strip())
    if match is None or match.group(2) not in _UNIT_ALIASES:
        raise ValueError(f"unsupported frequency {freq!r}")
    return Frequency(unit=_UNIT_ALIASES[match.group(2)], multiple=int(match.group(1) or 1))


def start_ordinal(start: pd.Timestamp, frequency: Frequency) -> int:
    """Return the start as an integer count of base units, so that two series of one frequency can be aligned."""
    return pd.Period(start, freq=_PERIOD_ALIAS[frequency.unit]).ordinal


def last_timestamp(start: pd.Timestamp, frequency: Frequency, length: int) -> pd.Timestamp:
    """Timestamp of the last step: the time axis is implicit (start + i * freq)."""
    return (pd.Period(start, freq=_PERIOD_ALIAS[frequency.unit]) + (length - 1) * frequency.multiple).to_timestamp()


def family_of(subset: str) -> str:
    """Group yearly splits such as era5_1989 ... era5_2018 into one family."""
    return re.sub(r"_\d{4}$", "", subset)
