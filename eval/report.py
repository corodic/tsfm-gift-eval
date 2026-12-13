"""Turn the baseline scores into the tables and figures of the baseline report.

Writes reports/figures/baselines_*.png, reports/tables/baselines_*.csv and reports/baseline_tables.md.
reports/baselines.md (written by hand) interprets them.

Usage: uv run python -m validate.report
"""

import argparse
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from eval.metrics import aggregate, relative_to_reference  # noqa: E402
from model.baselines import QUANTILE_LEVELS  # noqa: E402
from preprocess.frequency import parse_frequency  # noqa: E402
from preprocess.report import (
    BLUE,
    DIVERGING,
    GROUP_ORDER,
    TEXT,
    TEXT_SECONDARY,
    apply_style,
    frequency_group,
    markdown_table,
)  # noqa: E402

REFERENCE = "seasonal_naive"
METRICS = ["mase", "wql"]


def group_summary(family_scores: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """Geometric mean of the scores relative to seasonal naive, per frequency group and model."""
    rows = []
    for group in GROUP_ORDER:
        members = family_scores[family_scores.family.map(groups) == group]
        if members.empty:
            continue
        summary = relative_to_reference(members, REFERENCE, METRICS)
        rows.append(summary[[f"{metric}_geomean_relative" for metric in METRICS]].assign(group=group))
    return pd.concat(rows).reset_index(names="model")


def plot_summary(summary: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    order = summary.sort_values("mase_geomean_relative", ascending=False).index
    for axis, metric, title in (
        (axes[0], "mase", "MASE relative to seasonal naive"),
        (axes[1], "wql", "CRPS (WQL) relative to seasonal naive"),
    ):
        values = summary.loc[order, f"{metric}_geomean_relative"]
        axis.barh(values.index, values.to_numpy(), color=BLUE, height=0.6)
        for position, value in enumerate(values.to_numpy()):
            axis.text(value + 0.01, position, f"{value:.3f}", va="center", fontsize=8, color=TEXT_SECONDARY)
        axis.axvline(1, color=TEXT, linewidth=0.8)
        axis.set_xlim(0, max(1.2, values.max() * 1.12))
        axis.set_title(title, fontsize=9)
        axis.grid(axis="y", visible=False)
    figure.suptitle(
        "Geometric mean over families of the score relative to seasonal naive (lower is better)",
        x=0.01,
        ha="left",
        fontweight="bold",
    )
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_groups(by_group: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    for axis, metric, title in ((axes[0], "mase", "MASE"), (axes[1], "wql", "CRPS (WQL)")):
        grid = by_group.pivot(index="model", columns="group", values=f"{metric}_geomean_relative")
        grid = grid[[group for group in GROUP_ORDER if group in grid.columns]]
        logs = np.log2(grid.to_numpy())
        limit = np.nanmax(np.abs(logs))
        axis.imshow(logs, cmap=DIVERGING, vmin=-limit, vmax=limit, aspect="auto")
        for (row, column), value in np.ndenumerate(grid.to_numpy()):
            axis.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=8, color=TEXT)
        axis.set_xticks(range(grid.shape[1]), grid.columns)
        axis.set_yticks(range(grid.shape[0]), grid.index)
        axis.set_title(f"{title} relative to seasonal naive, by frequency group (blue: better)", fontsize=9)
        axis.grid(visible=False)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores", type=Path, default=Path("data/results/baseline_scores.parquet"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    args = parser.parse_args(argv)

    scores = pd.read_parquet(args.scores)
    family_scores = aggregate(scores, QUANTILE_LEVELS)
    summary = relative_to_reference(family_scores, REFERENCE, METRICS)
    groups = scores.groupby("family").freq.first().map(lambda freq: frequency_group(parse_frequency(freq).unit))
    by_group = group_summary(family_scores, groups)
    cost = scores.groupby("model").agg(
        failures=("failed", "sum"),
        median_seconds=("seconds", "median"),
        total_seconds=("seconds", "sum"),
    )
    summary = summary.join(cost)

    tables, figures = args.reports / "tables", args.reports / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    family_scores.to_csv(tables / "baselines_by_family.csv", index=False, float_format="%.4g")
    summary.to_csv(tables / "baselines_summary.csv", float_format="%.4g")
    apply_style()
    plot_summary(summary, figures / "baselines_summary.png")
    plot_groups(by_group, figures / "baselines_by_group.png")

    wide_mase = family_scores.pivot(index="family", columns="model", values="mase")
    wide_wql = family_scores.pivot(index="family", columns="model", values="wql")
    wide_mase.insert(0, "group", wide_mase.index.map(groups))
    wide_wql.insert(0, "group", wide_wql.index.map(groups))
    sections = [
        "# Baseline tables (generated by `python -m validate.report`)\n",
        f"{scores.groupby(['family', 'subset', 'item_id', 'variate']).ngroups:,} series from "
        f"{scores.family.nunique()} families, one window each (the last H steps).\n",
        "## Summary: geometric mean over families of the score relative to seasonal naive\n",
        markdown_table(summary, digits=3),
        "\n## By frequency group (geometric mean relative to seasonal naive)\n",
        markdown_table(by_group.set_index(["group", "model"]), digits=3),
        "\n## MASE per family\n",
        markdown_table(wide_mase.sort_values(["group", "family"]), digits=3),
        "\n## CRPS (WQL) per family\n",
        markdown_table(wide_wql.sort_values(["group", "family"]), digits=3),
        "",
    ]
    (args.reports / "baseline_tables.md").write_text("\n".join(sections))
    print(markdown_table(summary, digits=3), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
