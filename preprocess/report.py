"""Turn the catalog and the sample statistics into the figures and tables of the data report.

Writes reports/figures/data_*.png, reports/tables/family_stats.csv and reports/data_tables.md.
reports/data_description.md (written by hand) interprets them.

Usage: uv run python -m preprocess.report
"""

import argparse
import re
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# Reference palette of the dataviz method (light mode).
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
NEUTRAL, TEXT, TEXT_SECONDARY, GRID = "#cfcfcf", "#191919", "#666666", "#e6e6e6"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#1757ac", "#efefef", "#ec4647"])

# Domains of the LOTSA / GIFT-Eval taxonomy; the assignment of each family is ours.
DOMAINS = {
    "Transport": [
        "BEIJING_SUBWAY_30MIN", "HZMETRO", "LOS_LOOP", "PEMS03", "PEMS04", "PEMS07", "PEMS08", "PEMS_BAY",
        "Q-TRAFFIC", "SHMETRO", "covid_mobility", "largest", "pedestrian_counts", "rideshare_with_missing",
        "taxi_30min", "traffic_hourly", "traffic_weekly", "uber_tlc_daily", "uber_tlc_hourly",
        "vehicle_trips_with_missing",
    ],
    "Web/CloudOps": [
        "alibaba_cluster_trace", "azure_vm_traces", "borg_cluster_data", "extended_web_traffic_with_missing",
        "kaggle_web_traffic_weekly", "wiki-rolling_nips",
    ],
    "Energy": [
        "australian_electricity_demand", "bdg-2_bear", "bdg-2_fox", "bdg-2_panther", "bdg-2_rat", "borealis",
        "buildings_900k", "bull", "cockatoo", "covid19_energy", "elecdemand", "elf", "gfc12_load", "gfc14_load",
        "gfc17_load", "hog", "ideal", "kdd2022", "lcl", "london_smart_meters_with_missing", "pdb",
        "residential_load_power", "residential_pv_power", "sceaux", "smart", "solar_power", "spain",
        "wind_farms_with_missing", "wind_power",
    ],
    "Nature": [
        "beijing_air_quality", "china_air_quality", "cmip6", "era5", "oikolab_weather", "subseasonal",
        "subseasonal_precip", "sunspot_with_missing", "weather",
    ],
    "Healthcare": ["cdc_fluview_ilinet", "cdc_fluview_who_nrevss", "project_tycho"],
    "Sales": ["favorita_sales", "favorita_transactions", "m5"],
    "Econ/Fin": [
        "bitcoin_with_missing", "cif_2016_12", "cif_2016_6", "fred_md", "godaddy", "m1_monthly", "m1_quarterly",
        "m1_yearly", "monash_m3_monthly", "monash_m3_other", "monash_m3_quarterly", "monash_m3_yearly",
        "nn5_daily_with_missing", "nn5_weekly", "tourism_monthly", "tourism_quarterly", "tourism_yearly",
    ],
}  # fmt: skip
DOMAIN_OF = {family: domain for domain, families in DOMAINS.items() for family in families}
FREQUENCY_GROUPS = {"s": "sub-hourly", "min": "sub-hourly", "h": "hourly", "D": "daily", "W": "weekly"}
GROUP_ORDER = ["sub-hourly", "hourly", "daily", "weekly", "monthly+"]
UNIT_ORDER = ["s", "min", "h", "D", "W", "M", "Q", "Y"]
EXAMPLE_FAMILIES = [
    "tourism_quarterly", "m1_monthly", "nn5_weekly", "nn5_daily_with_missing",
    "traffic_hourly", "london_smart_meters_with_missing", "buildings_900k", "PEMS08",
]  # fmt: skip


def frequency_group(unit: str) -> str:
    return FREQUENCY_GROUPS.get(unit, "monthly+")


def family_table(
    subsets: pd.DataFrame,
    series: pd.DataFrame,
    pairs: pd.DataFrame,
    variates: pd.DataFrame,
) -> pd.DataFrame:
    """One row per family: population size from the catalog, everything else from the sample."""
    population = subsets.groupby("family").agg(
        subsets=("subset", "nunique"),
        n_series=("n_series", "sum"),
        observations=("total_values", "sum"),
        observations_exact=("total_values_exact", "all"),
        gigabytes=("bytes", lambda values: values.sum() / 1e9),
    )
    first_variate = series[series.variate == 0]
    shape = first_variate.groupby("family").agg(
        freq=("freq_label", "first"),
        unit=("unit", "first"),
        sampled=("item_id", "size"),
        variates=("n_variates", "median"),
        covariates=("n_covariates", "median"),
        length_min=("length", "min"),
        length_median=("length", "median"),
        length_max=("length", "max"),
        first_start=("start", "min"),
        last_end=("end", "max"),
    )
    with_missing = series.missing_rate > 0
    values = (
        series
        .assign(with_missing=with_missing, non_negative=series["min"] >= 0)
        .groupby("family")
        .agg(
            missing_pct=("missing_rate", lambda rates: 100 * rates.mean()),
            series_with_missing_pct=("with_missing", lambda flags: 100 * flags.mean()),
            blocks_pct=("missing_pattern", lambda patterns: 100 * (patterns == "blocks").mean()),
            scattered_pct=("missing_pattern", lambda patterns: 100 * (patterns == "scattered").mean()),
            constant_pct=("constant", lambda flags: 100 * flags.mean()),
            near_constant_pct=("near_constant", lambda flags: 100 * flags.mean()),
            integer_pct=("integer_valued", lambda flags: 100 * flags.mean()),
            non_negative_pct=("non_negative", lambda flags: 100 * flags.mean()),
            zero_share_pct=("zero_share", lambda shares: 100 * shares.median()),
            mean_median=("mean", "median"),
            median_median=("median", "median"),
            std_median=("std", "median"),
            q05_median=("q05", "median"),
            q95_median=("q95", "median"),
            min_q01=("min", lambda minima: minima.quantile(0.01)),
            max_q99=("max", lambda maxima: maxima.quantile(0.99)),
            skew_median=("skew", "median"),
            kurtosis_median=("kurtosis", "median"),
            acf1_median=("acf1", "median"),
            acf_season_median=("acf_season", "median"),
            trend_strength_median=("trend_strength", "median"),
            seasonal_strength_median=("seasonal_strength", "median"),
            spectral_entropy_median=("spectral_entropy", "median"),
            dominant_period_mode=("dominant_period", lambda periods: periods.round().mode().iloc[0]),
        )
    )
    cross = (
        pairs
        .assign(abs_level=pairs.corr_level.abs(), abs_diff=pairs.corr_diff.abs())
        .groupby("family")
        .agg(
            pairs=("abs_level", "size"),
            cross_series_abs_corr_level=("abs_level", "median"),
            cross_series_abs_corr_diff=("abs_diff", "median"),
        )
    )
    across = variates.groupby("family").agg(
        cross_variate_abs_corr_level=("mean_abs_corr_level", "median"),
        cross_variate_abs_corr_diff=("mean_abs_corr_diff", "median"),
    )
    table = population.join([shape, values, cross, across], how="left")
    table.insert(0, "domain", [DOMAIN_OF.get(family, "?") for family in table.index])
    return table.sort_values("observations", ascending=False)


def share_table(table: pd.DataFrame, key: str) -> pd.DataFrame:
    grouped = table.groupby(key).agg(
        families=("n_series", "size"),
        n_series=("n_series", "sum"),
        observations=("observations", "sum"),
    )
    grouped["series_pct"] = 100 * grouped.n_series / grouped.n_series.sum()
    grouped["observations_pct"] = 100 * grouped.observations / grouped.observations.sum()
    return grouped.sort_values("observations", ascending=False)


def scale_free_table(series: pd.DataFrame) -> pd.DataFrame:
    """Quantiles over all variate-series of the statistics that do not depend on the unit."""
    columns = ["missing_rate", "cv", "skew", "kurtosis", "zero_share", "mode_share", "acf1", "spectral_entropy"]
    return series[columns].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).T.rename(columns=lambda level: f"q{level:.2f}")


def missing_by_variate(series: pd.DataFrame) -> pd.DataFrame:
    """Missing-value rate (%) of each variate, in the multivariate families that have NaNs."""
    multivariate = series[(series.n_variates > 1) & (series.groupby("family").missing_rate.transform("max") > 0)]
    return multivariate.pivot_table(index="family", columns="variate", values="missing_rate", aggfunc="mean") * 100


def period_table(series: pd.DataFrame) -> pd.DataFrame:
    """Most frequent dominant periods (in steps) per frequency label, among variates with a spectrum."""
    rows = []
    for label, group in series.dropna(subset=["dominant_period"]).groupby("freq_label"):
        counts = group.dominant_period.round().value_counts(normalize=True).head(3)
        rows.append({
            "freq": label,
            "model_season": int(group.model_season.iloc[0]),
            "variates": len(group),
            "top_periods": ", ".join(f"{period:g} ({100 * share:.0f}%)" for period, share in counts.items()),
            "median_peak_power_share": group.peak_power_share.median(),
        })
    return pd.DataFrame(rows)


def apply_style() -> None:
    mpl.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.edgecolor": TEXT_SECONDARY,
        "axes.labelcolor": TEXT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "text.color": TEXT,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    })


def _horizontal_boxplot(axis: plt.Axes, data: list[pd.Series], labels: list[str]) -> None:
    axis.boxplot(
        data,
        orientation="horizontal",
        tick_labels=labels,
        widths=0.5,
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": "#cce3fd", "edgecolor": BLUE},
        medianprops={"color": BLUE, "linewidth": 2},
        whiskerprops={"color": BLUE},
        capprops={"color": BLUE},
    )


def plot_composition(table: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for axis, column, title in (
        (axes[0], "observations", "Share of all observations, top 12 families (%)"),
        (axes[1], "n_series", "Share of all series, top 12 families (%)"),
    ):
        shares = (100 * table[column] / table[column].sum()).sort_values().tail(12)
        axis.barh(shares.index, shares.to_numpy(), color=BLUE, height=0.6)
        for position, share in enumerate(shares.to_numpy()):
            axis.text(share + 0.5, position, f"{share:.1f}", va="center", fontsize=8, color=TEXT_SECONDARY)
        axis.set_title(title)
        axis.grid(axis="y", visible=False)
        axis.set_xlim(0, shares.max() * 1.15)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_lengths(first_variate: pd.DataFrame, path: Path) -> None:
    labels = sorted(
        first_variate.freq_label.unique(),
        key=lambda label: (
            UNIT_ORDER.index(first_variate[first_variate.freq_label == label].unit.iloc[0]),
            int(re.match(r"\d*", label).group() or 1),
        ),
    )
    data = [np.log10(first_variate[first_variate.freq_label == label].length) for label in labels]
    figure, axis = plt.subplots(figsize=(8, 4.2))
    _horizontal_boxplot(axis, data, labels)
    ticks = [1, 2, 3, 4, 5, 6]
    axis.set_xticks(ticks, [f"{10**tick:,}" for tick in ticks])
    axis.set_xlabel("series length in steps (log scale)")
    axis.set_title("Series length by sampling frequency (sample, one row per series)")
    axis.invert_yaxis()
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_missing(series: pd.DataFrame, path: Path) -> None:
    rates = series.groupby("family").missing_rate.mean().sort_values()
    rates = rates[rates > 0].tail(20)
    patterns = pd.crosstab(series.family, series.missing_pattern, normalize="index").reindex(rates.index)
    figure, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
    axes[0].barh(rates.index, 100 * rates.to_numpy(), color=BLUE, height=0.6)
    axes[0].set_title("Share of missing values (%)")
    left = np.zeros(len(patterns))
    for pattern, color in (
        ("none", NEUTRAL),
        ("edges", BLUE),
        ("scattered", ORANGE),
        ("blocks", AQUA),
        ("all", YELLOW),
    ):
        shares = 100 * patterns.get(pattern, pd.Series(0.0, index=patterns.index)).fillna(0).to_numpy()
        axes[1].barh(
            patterns.index, shares, left=left, color=color, height=0.6, label=pattern, edgecolor="white", linewidth=1
        )
        left += shares
    axes[1].set_title("Series by missing-value pattern (%)")
    axes[1].legend(ncols=5, loc="upper left", bbox_to_anchor=(0, -0.06), fontsize=8)
    for axis in axes:
        axis.grid(axis="y", visible=False)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_trend_season(first_variate: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(1, 5, figsize=(15, 3.4), sharex=True, sharey=True)
    for axis, group in zip(axes, GROUP_ORDER, strict=True):
        points = first_variate[first_variate.group == group].dropna(subset=["trend_strength", "seasonal_strength"])
        axis.scatter(points.trend_strength, points.seasonal_strength, s=4, alpha=0.25, color=BLUE, linewidths=0)
        axis.set_title(f"{group} (n={len(points):,})")
        axis.set_xlabel("trend strength")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
    axes[0].set_ylabel("seasonal strength")
    figure.suptitle("Trend vs seasonal strength (STL), one point per series", x=0.01, ha="left", fontweight="bold")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_autocorrelation(first_variate: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for axis, column, title in (
        (axes[0], "acf1", "Autocorrelation at lag 1"),
        (axes[1], "acf_season", "Autocorrelation at the seasonal lag"),
    ):
        groups = [group for group in GROUP_ORDER if first_variate[first_variate.group == group][column].notna().any()]
        data = [first_variate[first_variate.group == group][column].dropna() for group in groups]
        _horizontal_boxplot(axis, data, groups)
        axis.axvline(0, color=TEXT_SECONDARY, linewidth=0.8)
        axis.set_xlim(-1, 1)
        axis.set_title(title)
    axes[0].invert_yaxis()
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_cross_series(pairs: pd.DataFrame, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(7, 3.4))
    bins = np.linspace(-1, 1, 41)
    for column, color, label in (("corr_level", BLUE, "levels"), ("corr_diff", ORANGE, "first differences")):
        axis.hist(
            pairs[column].dropna(), bins=bins, histtype="step", linewidth=2, color=color, label=label, density=True
        )
    axis.set_xlabel("Pearson correlation between two series of one family, on common time steps")
    axis.set_ylabel("density")
    axis.set_title(f"Correlation between series ({len(pairs):,} pairs, {pairs.family.nunique()} families)")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_variate_correlation(sample_dir: Path, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 5))
    for axis, family in zip(axes, ("era5", "beijing_air_quality"), strict=True):
        row = pd.read_parquet(sample_dir / f"{family}.parquet").iloc[0]
        target = np.stack(row["target"]).astype(np.float64)
        correlation = pd.DataFrame(target.T).corr().to_numpy()
        image = axis.imshow(correlation, cmap=DIVERGING, vmin=-1, vmax=1)
        axis.set_title(f"{family}: {len(target)} variates of item {row['item_id']}")
        axis.set_xlabel("variate")
        axis.set_ylabel("variate")
        axis.grid(visible=False)
    figure.colorbar(image, ax=axes, shrink=0.8, label="Pearson correlation (levels)")
    figure.savefig(path)
    plt.close(figure)


def plot_examples(sample_dir: Path, series: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(2, 4, figsize=(12, 5))
    for axis, family in zip(axes.flat, EXAMPLE_FAMILIES, strict=True):
        row = pd.read_parquet(sample_dir / f"{family}.parquet").iloc[0]
        values = np.asarray(row["target"][0], dtype=np.float64)
        info = series[(series.family == family) & (series.item_id == row["item_id"])].iloc[0]
        window = values[-max(60, 4 * int(info.model_season)) :]
        axis.plot(np.arange(len(window)), window, color=BLUE, linewidth=1)
        axis.set_title(f"{family[:26]} ({info.freq_label})", fontsize=9)
        axis.set_xlabel(f"last {len(window)} steps")
    figure.suptitle("One sampled series per family: the last 4 seasonal cycles", x=0.01, ha="left", fontweight="bold")
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_scales(first_variate: pd.DataFrame, path: Path) -> None:
    positive = first_variate[first_variate["std"] > 0]
    domains = list(DOMAINS)
    data = [np.log10(positive[positive.domain == domain]["std"]) for domain in domains]
    figure, axis = plt.subplots(figsize=(8, 3.6))
    _horizontal_boxplot(axis, data, domains)
    axis.set_xlabel("log10 of the standard deviation of a series")
    axis.set_title("Scale of the series by domain (sample, one row per series)")
    axis.invert_yaxis()
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def markdown_table(frame: pd.DataFrame, digits: int = 2) -> str:
    """Integers with thousands separators, floats with `digits` decimals, NaN as an empty cell."""

    def cell(value: object) -> str:
        if isinstance(value, bool | np.bool_) or not isinstance(value, int | float | np.number):
            return str(value)
        if pd.isna(value):
            return ""
        if float(value).is_integer():
            return f"{int(value):,}"
        return f"{value:,.{digits}f}"

    return frame.map(cell).to_markdown(disable_numparse=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--catalog", type=Path, default=Path("data/catalog/subsets.parquet"))
    parser.add_argument("--stats", type=Path, default=Path("data/stats"))
    parser.add_argument("--sample", type=Path, default=Path("data/sample"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    args = parser.parse_args(argv)

    subsets = pd.read_parquet(args.catalog)
    series = pd.read_parquet(args.stats / "series.parquet")
    pairs = pd.read_parquet(args.stats / "cross_series.parquet")
    variates = pd.read_parquet(args.stats / "cross_variate.parquet")
    checks = pd.read_parquet(args.stats / "families.parquet").set_index("family")
    series["group"] = series.unit.map(frequency_group)
    series["domain"] = series.family.map(DOMAIN_OF)
    first_variate = series[series.variate == 0]

    table = family_table(subsets, series, pairs, variates)
    table["group"] = table.unit.map(frequency_group)
    figures, tables = args.reports / "figures", args.reports / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    table.to_csv(tables / "family_stats.csv", float_format="%.4g")

    apply_style()
    plot_composition(table, figures / "data_composition.png")
    plot_lengths(first_variate, figures / "data_lengths.png")
    plot_missing(series, figures / "data_missing.png")
    plot_trend_season(first_variate, figures / "data_trend_season.png")
    plot_autocorrelation(first_variate, figures / "data_autocorrelation.png")
    plot_cross_series(pairs, figures / "data_cross_series.png")
    plot_variate_correlation(args.sample, figures / "data_variate_correlation.png")
    plot_examples(args.sample, series, figures / "data_examples.png")
    plot_scales(first_variate, figures / "data_scales.png")

    quality = checks[
        ["rows_sampled", "duplicate_item_ids", "duplicate_series", "unparsed_freq_rows", "null_start_rows"]
    ]
    quality = quality.join(
        series.groupby("family").agg(
            all_missing_variates=("missing_pattern", lambda patterns: int((patterns == "all").sum())),
            constant_variates=("constant", "sum"),
        )
    )
    quality = quality[(quality.drop(columns="rows_sampled") > 0).any(axis=1)].sort_values(
        "duplicate_series",
        ascending=False,
    )
    totals = pd.DataFrame(
        {
            "value": [
                f"{subsets.subset.nunique()}",
                f"{table.index.nunique()}",
                f"{subsets.n_series.sum():,}",
                f"{subsets.total_values.sum() / 1e9:,.1f} B",
                f"{subsets.bytes.sum() / 1e9:,.0f} GB",
                f"{first_variate.shape[0]:,} series ({series.shape[0]:,} variates)",
            ],
        },
        index=["subsets", "families", "series", "observations (variates x steps)", "parquet size", "sample"],
    )
    family_columns = [
        "domain", "freq", "n_series", "observations", "sampled", "variates", "covariates", "length_min",
        "length_median", "length_max", "missing_pct", "series_with_missing_pct", "blocks_pct", "scattered_pct",
        "constant_pct", "near_constant_pct", "integer_pct", "non_negative_pct", "zero_share_pct", "mean_median",
        "median_median", "std_median", "min_q01", "q05_median", "q95_median", "max_q99", "skew_median",
        "kurtosis_median", "acf1_median", "acf_season_median", "trend_strength_median", "seasonal_strength_median",
        "dominant_period_mode", "cross_series_abs_corr_level", "cross_series_abs_corr_diff",
        "cross_variate_abs_corr_level",
    ]  # fmt: skip
    sections = [
        "# Data tables (generated by `python -m preprocess.report`)\n",
        "Population numbers come from the Parquet footers (`preprocess.catalog`); all other numbers come from "
        "the sample (`preprocess.sample`, `preprocess.stats`). `*_median` columns are medians over the sampled "
        "series of a per-series statistic; `min_q01` and `max_q99` are the 1 % quantile of the series minima "
        "and the 99 % quantile of the series maxima.\n",
        "## Totals\n", markdown_table(totals), "\n",
        "## By frequency group\n", markdown_table(share_table(table, "group")), "\n",
        "## By domain\n", markdown_table(share_table(table, "domain")), "\n",
        "## Scale-free statistics: quantiles over all variate-series\n",
        markdown_table(scale_free_table(series)), "\n",
        "## Missing values (%) per variate, multivariate families with NaNs\n",
        markdown_table(missing_by_variate(series), digits=1), "\n",
        "## Dominant periods (in steps) by frequency\n", markdown_table(period_table(series).set_index("freq")), "\n",
        "## Data-quality flags (families with at least one flag)\n", markdown_table(quality, digits=0), "\n",
        "## Per family (sorted by observations)\n", markdown_table(table[family_columns]), "\n",
    ]  # fmt: skip
    (args.reports / "data_tables.md").write_text("\n".join(sections))
    print(f"figures and tables -> {args.reports}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
