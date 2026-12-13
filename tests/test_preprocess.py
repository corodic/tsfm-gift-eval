import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from preprocess.catalog import RowGroup, row_groups_from_metadata
from preprocess.frequency import Frequency, family_of, last_timestamp, parse_frequency, start_ordinal
from preprocess.sample import plan_family
from preprocess.stats import (
    AlignedSeries,
    autocorrelation,
    cross_series_rows,
    decomposition_strength,
    fill_interior,
    missing_profile,
)


@pytest.mark.parametrize(
    ("alias", "unit", "multiple", "mase_season", "model_season", "horizon"),
    [
        ("5T", "min", 5, 288, 288, 48),
        ("H", "h", 1, 24, 24, 48),
        ("6H", "h", 6, 4, 4, 48),
        ("4S", "s", 4, 900, 21600, 60),
        ("D", "D", 1, 1, 7, 30),
        ("W-SUN", "W", 1, 1, 52, 8),
        ("MS", "M", 1, 12, 12, 12),
        ("Q-DEC", "Q", 1, 4, 4, 8),
        ("A-DEC", "Y", 1, 1, 1, 6),
    ],
)
def test_parse_frequency(
    alias: str,
    unit: str,
    multiple: int,
    mase_season: int,
    model_season: int,
    horizon: int,
) -> None:
    frequency = parse_frequency(alias)
    assert frequency == Frequency(unit, multiple)
    assert (frequency.mase_season, frequency.model_season, frequency.horizon) == (mase_season, model_season, horizon)


def test_parse_frequency_rejects_unknown_alias() -> None:
    with pytest.raises(ValueError, match="unsupported"):
        parse_frequency("fortnight")


def test_time_axis_helpers() -> None:
    frequency = parse_frequency("15T")
    first = start_ordinal(pd.Timestamp("2020-01-01 00:00"), frequency)
    second = start_ordinal(pd.Timestamp("2020-01-01 01:00"), frequency)
    assert second - first == 60
    assert last_timestamp(pd.Timestamp("2020-01-01"), frequency, 5) == pd.Timestamp("2020-01-01 01:00")


def test_family_of_merges_yearly_splits_only() -> None:
    assert family_of("era5_1999") == "era5"
    assert family_of("bdg-2_bear") == "bdg-2_bear"
    assert family_of("cif_2016_12") == "cif_2016_12"


def test_row_groups_from_metadata_counts_target_values(tmp_path: pytest.TempPathFactory) -> None:
    table = pa.table({
        "item_id": ["a", "b", "c"],
        "target": pa.array([[[1.0, 2.0, 3.0]], [[1.0, 2.0], [3.0, 4.0]], [[float("nan")] * 4]],
                           type=pa.list_(pa.list_(pa.float32()))),
    })  # fmt: skip
    path = tmp_path / "train-00000-of-00001.parquet"
    pq.write_table(table, path, row_group_size=2)
    groups = row_groups_from_metadata("era5_2001/train-00000-of-00001.parquet", pq.read_metadata(path))
    assert [(group.num_rows, group.num_values) for group in groups] == [(2, 7), (1, 4)]
    assert {group.family for group in groups} == {"era5"}


def _group(index: int, rows: int, megabytes: int) -> RowGroup:
    return RowGroup("s", "s", f"s/{index}.parquet", 0, rows, rows, megabytes * 1_000_000)


def test_plan_family_stops_at_target_and_respects_budget() -> None:
    groups = [_group(index, rows=100, megabytes=100) for index in range(10)]
    plan = plan_family(groups, series_target=150, min_row_groups=3, budget_bytes=250_000_000,
                       rng=np.random.default_rng(0))  # fmt: skip
    assert len(plan) == 2
    assert len({group.path for group in plan}) == 2


def test_plan_family_always_reads_one_row_group() -> None:
    plan = plan_family([_group(0, rows=10, megabytes=900)], 200, 3, 250_000_000, np.random.default_rng(0))
    assert len(plan) == 1


def test_missing_profile_patterns() -> None:
    values = np.arange(200.0)
    scattered = values.copy()
    scattered[::7] = np.nan
    blocks = values.copy()
    blocks[50:80] = np.nan
    edges = values.copy()
    edges[:10] = np.nan
    assert missing_profile(values)["missing_pattern"] == "none"
    assert missing_profile(scattered)["missing_pattern"] == "scattered"
    assert missing_profile(blocks)["missing_pattern"] == "blocks"
    assert missing_profile(edges)["missing_pattern"] == "edges"
    assert missing_profile(edges)["leading_missing"] == 10


def test_fill_interior_trims_and_interpolates() -> None:
    filled = fill_interior(np.array([np.nan, 1.0, np.nan, 3.0, np.nan]))
    np.testing.assert_allclose(filled, [1.0, 2.0, 3.0])


def test_autocorrelation_peaks_at_the_period() -> None:
    steps = np.arange(480)
    acf = autocorrelation(np.sin(2 * np.pi * steps / 24), max_lag=24)
    assert acf[0] == pytest.approx(1.0)
    assert acf[24] > 0.9
    assert acf[12] < -0.9


def test_decomposition_strength_separates_trend_and_season() -> None:
    rng = np.random.default_rng(0)
    steps = np.arange(24 * 30)
    seasonal = np.sin(2 * np.pi * steps / 24) + 0.1 * rng.normal(size=len(steps))
    trending = 0.05 * steps + 0.1 * rng.normal(size=len(steps))
    assert decomposition_strength(seasonal, 24)[1] > 0.9
    assert decomposition_strength(seasonal, 24)[0] < 0.5
    assert decomposition_strength(trending, 24)[0] > 0.9


def test_cross_series_rows_align_on_common_steps() -> None:
    base = np.sin(np.arange(100) / 5)
    first = AlignedSeries("a", first=0, step=1, values=base)
    shifted = AlignedSeries("b", first=10, step=1, values=base[10:])
    rows = cross_series_rows([first, shifted])
    assert rows[0]["overlap"] == 90
    assert rows[0]["corr_level"] == pytest.approx(1.0)
