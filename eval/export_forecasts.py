"""Forecasts of our checkpoints on 8 real GIFT-Eval series, for the model lab of gift-forecast.

The model lab compares two models on real series without PyTorch: this script runs the checkpoints
once and writes their q10, q50 and q90 to a small JSON file that the lab serves at /api/forecasts.

    uv run python -m eval.export_forecasts \
        --out data/forecasts/sample_forecasts.json

A series is test instance `index` of a GIFT-Eval configuration, in the order of Dataset.test_data,
as notebooks/error_analysis_story.ipynb counts them. "raw" is the plain forecast (model.forecast);
"qpath" is the inference of the *_qpath results: --qpath 5 --flip --clamp-nonneg.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from eval.gifteval import TSFMPredictor
from model.train import pick_device
from model.tsfm import TSFM

# (configuration, term, test instance, why the series is in the set)
SERIES = [
    ("solar/10T", "medium", 36, "Daily cycle of 144 steps; M4 stays flat"),
    ("covid_deaths", "short", 2, "Weekly cycle of 7 days"),
    ("electricity/15T", "long", 29, "Horizon of 720 steps, more than one forecast pass"),
    ("bizitobs_application", "short", 0, "10-second steps, a step size outside training"),
    ("jena_weather/10T", "medium", 0, "Daily cycle at 10-minute steps"),
    ("us_births/M", "short", 0, "Monthly series with a 12-month cycle"),
    # The first all-zero context of the configuration (instance 0 is not flat).
    ("bitbrains_fast_storage/5T", "short", 468, "All-zero context"),
    ("m4_monthly", "short", 0, "Short monthly series"),
]
# Runs without inference options in OUR_RUNS of gift-forecast validate/gift_eval.py -> model id.
RUNS = {
    "patch_quantile": "model-1",
    "patch_point": "model-2",
    "bins_bins": "model-3",
    "patch_quantile_nosynth": "model-4",
    "patch_point_huber": "model-5",
    "final": "model-6",
    "ab_bins_bins_nosynth": "model-7",
    "ab_patch_bins_nosynth": "model-8",
    "ab_bins_quantile_nosynth": "model-9",
    "ab_nomixup": "model-10",
    "ab_synthv2_10": "model-11",
    "ab_synthv2_30": "model-12",
    "ab_temp025": "model-13",
    "ab_patch16": "model-14",
    "ab_timesfm_causal": "model-15",
    "ab_patchtst_flatten": "model-16",
    "ab_robust_scale": "model-17",
    "ab_rope_freq": "model-18",
    "ab_calendar_masked": "model-19",
    "final_v2": "model-20",
    "p2_rope": "model-21",
    "p2_conv1d": "model-22",
    "p2_patch16_rope": "model-23",
    "p2_ctx2048_h512": "model-24",
    "p2_multipatch_freq": "model-25",
    "l4_stack_p32": "model-29",
    "l4_stack_p16": "model-30",
    "l4_stack_ctx4096": "model-31",
    "l4_causal_v2_2048": "model-32",
    "l4_scale40m_gep": "model-33",
    "l4_flagship_bigdata": "model-34",
    "l4_causal40m_bigdata": "model-35",
    "coprime_p16_7_25": "model-36",
    "p3_short_boost": "model-37",
}
# Models with a Q-Path result on GIFT-Eval.
QPATH = {f"model-{n}" for n in (20, 24, 29, 30, 31, 32, 33, 34, 35, 36, 37)}
LEVELS = {"q10": 0.1, "q50": 0.5, "q90": 0.9}
DISPLAY_CONTEXT = 288
DECIMALS = 4


def values(array: np.ndarray) -> list[float | None]:
    """Rounded floats for JSON; a missing value (NaN) becomes null."""
    return [round(float(v), DECIMALS) if math.isfinite(v) else None for v in np.asarray(array)]


def quantile_record(forecast: np.ndarray, quantiles: tuple[float, ...]) -> dict[str, list]:
    """(Q, H) quantiles on the model's levels -> {"q10": [...], "q50": [...], "q90": [...]}."""
    levels = [round(q, 4) for q in quantiles]
    return {key: values(forecast[levels.index(level)]) for key, level in LEVELS.items()}


def open_instance(name: str, term: str, index: int):
    """Test instance `index` of a configuration; a multivariate one is split as in gifteval.run."""
    from gift_eval.data import Dataset

    probe = Dataset(name=name, term=term, to_univariate=False)
    ds = Dataset(name=name, term=term, to_univariate=probe.target_dim > 1)
    for k, (inp, lbl) in enumerate(ds.test_data):
        if k == index:
            return inp, lbl, ds.prediction_length, ds.freq
    raise IndexError(f"{name}/{term} has no test instance {index}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default=pick_device())
    args = ap.parse_args(argv)
    os.environ.setdefault("GIFT_EVAL", str(Path("data/gift_eval").resolve()))

    t0 = time.time()
    series = []
    for name, term, index, why in SERIES:
        inp, lbl, horizon, freq = open_instance(name, term, index)
        target = np.asarray(inp["target"], np.float32)
        series.append(
            {
                "id": f"{name}/{term}/{index}",
                "dataset": name,
                "term": term,
                "index": index,
                "item": str(inp.get("item_id", "")),
                "freq": freq,
                "horizon": horizon,
                "start": str(lbl["start"]),
                "why": why,
                "context": values(target[-DISPLAY_CONTEXT:]),
                "future": values(np.asarray(lbl["target"], np.float32)),
                "forecasts": {},
                "_entry": inp,
            }
        )
    print(f"{len(series)} series loaded in {time.time() - t0:.0f} s", file=sys.stderr)

    for run, model_id in RUNS.items():
        checkpoint = Path("runs") / run / "best.pt"
        if not checkpoint.exists():
            print(f"{run}: no {checkpoint}, skipped", file=sys.stderr)
            continue
        model = TSFM.load(str(checkpoint), args.device)
        modes = {"raw": {}}
        if model_id in QPATH and not model.cfg.multipatch:
            modes["qpath"] = {"qpath": 5, "flip": True, "clamp_nonneg": True}
        for item in series:
            for mode, options in modes.items():
                predictor = TSFMPredictor(
                    model, item["horizon"], args.device, freq=item["freq"], **options
                )
                forecast = predictor._batch([item["_entry"]])[0]  # (Q, H)
                item["forecasts"].setdefault(model_id, {})[mode] = quantile_record(
                    forecast, model.cfg.quantiles
                )
        print(
            f"{run} -> {model_id}: {', '.join(modes)} ({time.time() - t0:.0f} s)", file=sys.stderr
        )
        del model
        if args.device == "mps":
            torch.mps.empty_cache()

    payload = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "quantiles": LEVELS,
        "modes": {"raw": "plain forecast", "qpath": "Q-Path (K = 5) + flip + clamp"},
        "series": [
            {key: value for key, value in item.items() if key != "_entry"} for item in series
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8"
    )
    print(
        f"{args.out}: {args.out.stat().st_size / 1e6:.2f} MB in {time.time() - t0:.0f} s",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
