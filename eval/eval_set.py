"""Build the evaluation set: per family, up to N univariate series with their last H steps held out.

H is the GIFT-Eval short-term horizon of the frequency, with one window per series. A training
pipeline must exclude these windows: the (subset, item_id, variate) keys are in the output file.

Usage: uv run python -m validate.eval_set [--series-per-family 25]
"""

import argparse
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from preprocess.frequency import parse_frequency

MAX_HISTORY = 20_000
MIN_HISTORY_HORIZONS = 3
MIN_OBSERVED_SHARE = 0.5

type Item = dict[str, str | int | list[float]]


def split_window(values: np.ndarray, horizon: int) -> tuple[int, np.ndarray, np.ndarray] | None:
    """Trim the NaN edges, hold out the last `horizon` steps, and return (offset, history, future).

    Returns None when the history is shorter than MIN_HISTORY_HORIZONS horizons or when the history
    or the future is mostly missing.
    """
    observed = np.flatnonzero(~np.isnan(values))
    if len(observed) == 0:
        return None
    trimmed = values[observed[0] : observed[-1] + 1]
    if len(trimmed) < (MIN_HISTORY_HORIZONS + 1) * horizon:
        return None
    history, future = trimmed[:-horizon], trimmed[-horizon:]
    if np.isnan(history).mean() > 1 - MIN_OBSERVED_SHARE or np.isnan(future).mean() > 1 - MIN_OBSERVED_SHARE:
        return None
    offset = int(observed[0]) + max(0, len(history) - MAX_HISTORY)
    return offset, history[-MAX_HISTORY:], future


def family_items(frame: pd.DataFrame, family: str, series_per_family: int, rng: np.random.Generator) -> list[Item]:
    """Pick one random usable variate per series, then up to `series_per_family` series."""
    items = []
    for row in frame.to_dict("records"):
        frequency = parse_frequency(row["freq"])
        target = np.stack(row["target"]).astype(np.float64)
        for variate in rng.permutation(len(target)):
            window = split_window(target[variate], frequency.horizon)
            if window is None:
                continue
            offset, history, future = window
            items.append({
                "family": family,
                "subset": row["dataset_name"],
                "item_id": row["item_id"],
                "variate": int(variate),
                "freq": row["freq"],
                "horizon": frequency.horizon,
                "model_season": frequency.model_season,
                "mase_season": frequency.mase_season,
                "offset": offset,
                "history": history.astype(np.float32).tolist(),
                "future": future.astype(np.float32).tolist(),
            })
            break
    picked = rng.choice(len(items), size=min(len(items), series_per_family), replace=False) if items else []
    return [items[index] for index in sorted(picked)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", type=Path, default=Path("data/sample"))
    parser.add_argument("--out", type=Path, default=Path("data/eval/eval_set.parquet"))
    parser.add_argument("--series-per-family", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    items: list[Item] = []
    for path in sorted(args.sample.glob("*.parquet")):
        rng = np.random.default_rng([args.seed, zlib.crc32(path.stem.encode())])
        family = family_items(pd.read_parquet(path), path.stem, args.series_per_family, rng)
        if not family:
            print(f"{path.stem}: no usable series", file=sys.stderr)
        items += family
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(items).to_parquet(args.out, index=False)
    print(f"{len(items)} series from {len({item['family'] for item in items})} families -> {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
