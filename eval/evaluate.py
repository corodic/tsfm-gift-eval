"""Score every baseline on the evaluation set.

Each model sees the last max(CONTEXT_MIN, 3 x season) steps of the history, with interior NaNs
filled by linear interpolation. A model that raises or returns non-finite values is replaced by
the naive forecast for that series, and the failure is counted.

Writes data/results/baseline_scores.parquet (one row per series and model). With --models, only those
models run, and their rows replace the old ones in that file.

Usage: uv run python -m validate.evaluate [--workers 10] [--models ets sarima]
"""

import os

# One thread per worker process: otherwise each of the N processes starts a BLAS or numba thread
# pool as large as the machine, and N x cores threads compete for the cores.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from functools import partial  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from eval.metrics import mase, quantile_losses, smape  # noqa: E402
from model.baselines import MODELS, QUANTILE_LEVELS, Forecast, naive  # noqa: E402
from preprocess.stats import fill_interior  # noqa: E402

CONTEXT_MIN = 2048
MEDIAN_INDEX = int(np.flatnonzero(QUANTILE_LEVELS == 0.5)[0])

type Score = dict[str, str | int | float | bool]


def model_context(history: np.ndarray, season: int) -> np.ndarray:
    return fill_interior(history)[-max(CONTEXT_MIN, 3 * season) :]


def _checked(forecast: Forecast) -> Forecast:
    if not (np.isfinite(forecast.mean).all() and np.isfinite(forecast.quantiles).all()):
        raise ValueError("non-finite forecast")
    return forecast


def score_item(item: dict[str, object], model_names: list[str]) -> list[Score]:
    history = np.asarray(item["history"], dtype=np.float64)
    future = np.asarray(item["future"], dtype=np.float64)
    horizon, season = int(item["horizon"]), int(item["model_season"])
    context = model_context(history, season)
    scores = []
    for name in model_names:
        model = MODELS[name]
        started = time.perf_counter()
        failed = False
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                forecast = _checked(model(context, horizon, season))
        except Exception:  # noqa: BLE001 - any model error falls back to naive and is counted
            failed = True
            forecast = naive(context, horizon, season)
        seconds = time.perf_counter() - started
        median = forecast.quantiles[MEDIAN_INDEX]
        losses = quantile_losses(future, forecast.quantiles, QUANTILE_LEVELS)
        scores.append(
            {
                "family": item["family"],
                "subset": item["subset"],
                "item_id": item["item_id"],
                "variate": item["variate"],
                "freq": item["freq"],
                "model": name,
                "mase": mase(future, median, history, int(item["mase_season"])),
                "smape": smape(future, median),
                "abs_target": float(np.nansum(np.abs(future))),
                "failed": failed,
                "seconds": seconds,
                "context_length": len(context),
            }
            | {f"ql_{level:.1f}": float(loss) for level, loss in zip(QUANTILE_LEVELS, losses, strict=True)},
        )
    return scores


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-set", type=Path, default=Path("data/eval/eval_set.parquet"))
    parser.add_argument("--out", type=Path, default=Path("data/results/baseline_scores.parquet"))
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    args = parser.parse_args(argv)

    # Shuffle so that slow families spread over the workers.
    items = pd.read_parquet(args.eval_set).sample(frac=1, random_state=0).to_dict("records")
    scores: list[Score] = []
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done, item_scores in enumerate(
            pool.map(partial(score_item, model_names=args.models), items, chunksize=2), start=1
        ):
            scores += item_scores
            if done % 100 == 0 or done == len(items):
                print(f"[{done}/{len(items)}] {time.perf_counter() - started:.0f}s", file=sys.stderr)
    frame = pd.DataFrame(scores)
    if args.out.exists():
        previous = pd.read_parquet(args.out)
        frame = pd.concat([previous[~previous.model.isin(args.models)], frame], ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.out, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
