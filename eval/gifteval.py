"""GIFT-Eval evaluation, following the official notebooks (notebooks/naive.ipynb).

    uv run python -m eval.gifteval runs/patch_quantile/best.pt --name patch_quantile
    uv run python -m eval.gifteval --summary

The first form writes results/<name>/all_results.csv in the leaderboard format (97 rows).
Inference options: --flip, --clamp-nonneg, --qpath K (K quantile paths for rollouts), and
--ensemble other.pt (the mean of the quantiles of two checkpoints, each with the same options and
its own context length).
The second prints, for our runs and for reference models of the leaderboard, the geometric
mean over the 97 configurations of MASE and CRPS relative to Seasonal Naive.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from model.train import pick_device
from model.tsfm import TSFM, nan_quantiles
from preprocess.timefeat import freq_feature, seconds_per_step

SHORT = (
    "m4_yearly m4_quarterly m4_monthly m4_weekly m4_daily m4_hourly electricity/15T "
    "electricity/H electricity/D electricity/W solar/10T solar/H solar/D solar/W hospital "
    "covid_deaths us_births/D us_births/M us_births/W saugeenday/D saugeenday/M "
    "saugeenday/W temperature_rain_with_missing kdd_cup_2018_with_missing/H "
    "kdd_cup_2018_with_missing/D car_parts_with_missing restaurant hierarchical_sales/D "
    "hierarchical_sales/W LOOP_SEATTLE/5T LOOP_SEATTLE/H LOOP_SEATTLE/D SZ_TAXI/15T "
    "SZ_TAXI/H M_DENSE/H M_DENSE/D ett1/15T ett1/H ett1/D ett1/W ett2/15T ett2/H ett2/D "
    "ett2/W jena_weather/10T jena_weather/H jena_weather/D bitbrains_fast_storage/5T "
    "bitbrains_fast_storage/H bitbrains_rnd/5T bitbrains_rnd/H bizitobs_application "
    "bizitobs_service bizitobs_l2c/5T bizitobs_l2c/H"
).split()
MED_LONG = (
    "electricity/15T electricity/H solar/10T solar/H kdd_cup_2018_with_missing/H "
    "LOOP_SEATTLE/5T LOOP_SEATTLE/H SZ_TAXI/15T M_DENSE/H ett1/15T ett1/H ett2/15T "
    "ett2/H jena_weather/10T jena_weather/H bitbrains_fast_storage/5T bitbrains_rnd/5T "
    "bizitobs_application bizitobs_service bizitobs_l2c/5T bizitobs_l2c/H"
).split()
PRETTY = {
    "saugeenday": "saugeen",
    "temperature_rain_with_missing": "temperature_rain",
    "kdd_cup_2018_with_missing": "kdd_cup_2018",
    "car_parts_with_missing": "car_parts",
}
METRIC_COLS = [
    "MSE[mean]",
    "MSE[0.5]",
    "MAE[0.5]",
    "MASE[0.5]",
    "MAPE[0.5]",
    "sMAPE[0.5]",
    "MSIS",
    "RMSE[mean]",
    "NRMSE[mean]",
    "ND[0.5]",
    "mean_weighted_sum_quantile_loss",
]
LEADERBOARD = Path("data/leaderboard")
REFERENCES = [
    "Naive",
    "PatchTST",
    "Chronos_small",
    "Moirai_small",
    "TimesFM",
    "Toto-2.0-4m",
    "Fracast-0",
    "TiRex",
    "TimesFM-2.5",
    "Chronos-2",
]


# Q-Path: quantile levels that the K paths follow, and their pairing from pass to pass (Latin
# hypercube), from eval_tricks.py of the tsfm-inference-tricks session.
QPATH_PICKS = {5: [0, 2, 4, 6, 8], 9: list(range(9))}
QPATH_PERMS = {
    5: [[0, 1, 2, 3, 4], [2, 4, 1, 3, 0], [3, 0, 4, 1, 2], [1, 3, 0, 2, 4]],
    9: [
        [0, 1, 2, 3, 4, 5, 6, 7, 8],
        [4, 1, 7, 2, 6, 0, 8, 3, 5],
        [2, 6, 0, 8, 3, 5, 1, 7, 4],
        [6, 3, 5, 0, 8, 2, 4, 1, 7],
    ],
}


@torch.no_grad()
def forecast_qpath(
    model: TSFM, context: torch.Tensor, horizon: int, time: torch.Tensor | None, k: int
) -> torch.Tensor:
    """model.forecast() whose rollout follows K quantile paths instead of the median.

    The first pass is the plain forecast. Path j extends the context with quantile QPATH_PICKS[j]
    of it; each later pass forecasts every path, and the quantiles of a step are those of the
    K x Q pooled conditional quantiles. Paths then extend with a quantile of their own forecast,
    paired by QPATH_PERMS so a high path does not always pick a high quantile.
    """
    if model.cfg.multipatch:
        raise ValueError("Q-Path supports one patch size")
    c, steps, picks = model.cfg.context, model.pass_steps, QPATH_PICKS[k]
    ctx = context[:, -c:]
    if ctx.shape[1] < c:
        pad = torch.full((ctx.shape[0], c - ctx.shape[1]), float("nan"), device=ctx.device)
        ctx = torch.cat([pad, ctx], 1)
    b = ctx.shape[0]
    out, loc, sc = model(ctx, time)
    first = model.quantiles_scaled(out) * sc[..., None] + loc[..., None]  # (B, steps, Q)
    if horizon <= steps:
        return first[:, :horizon].transpose(1, 2)
    paths = torch.cat([ctx[:, None].expand(b, k, c), first[:, :, picks].transpose(1, 2)], 2)[
        :, :, -c:
    ]
    times = None
    if time is not None:
        times = time.detach().cpu().double().repeat_interleave(k, 0)
        times[:, 1] += steps * times[:, 2]
    parts, done, n = [first], steps, 1
    while done < horizon:
        out, loc, sc = model(paths.reshape(b * k, c), times)
        qk = (model.quantiles_scaled(out) * sc[..., None] + loc[..., None]).view(b, k, steps, -1)
        pooled = qk.permute(0, 2, 1, 3).reshape(b * steps, -1).float()
        parts.append(nan_quantiles(pooled, list(model.cfg.quantiles)).view(b, steps, -1))
        done += steps
        if done < horizon:
            perm = QPATH_PERMS[k][n % len(QPATH_PERMS[k])]
            ext = torch.stack([qk[:, j, :, picks[perm[j]]] for j in range(k)], 1)
            paths = torch.cat([paths, ext], 2)[:, :, -c:]
            if times is not None:
                times[:, 1] += steps * times[:, 2]
            n += 1
    return torch.cat(parts, 1)[:, :horizon].transpose(1, 2)


class TSFMPredictor:
    """A gluonts-style predictor: yields one QuantileForecast per test entry, in order."""

    def __init__(
        self,
        model: TSFM,
        prediction_length: int,
        device: str,
        batch_size: int = 512,
        clamp_nonneg: bool = False,
        flip: bool = False,
        freq: str | None = None,
        qpath: int = 0,
        partner: TSFM | None = None,
    ):
        self.model, self.h, self.dev, self.bs = model, prediction_length, device, batch_size
        self.clamp_nonneg, self.flip, self.qpath, self.partner = clamp_nonneg, flip, qpath, partner
        models = [m for m in (model, partner) if m is not None]
        self.context = max(m.cfg.context for m in models)  # each model reads its own last steps
        self.keys = [str(q) for q in model.cfg.quantiles] + ["mean"]
        self.step = seconds_per_step(freq)
        self.uses_time = any(
            m.cfg.use_freq_emb or m.cfg.use_calendar_emb or m.cfg.multipatch for m in models
        )

    def _time_row(self, entry: dict) -> list[float]:
        """Time row of the last `self.context` steps of an entry; see tsfm.timefeat."""
        start = float("nan")
        try:
            first = entry["start"] + (len(entry["target"]) - self.context)
            if entry["start"].to_timestamp().timestamp() != 0:  # 1970-01-01T00:00 is a placeholder
                start = first.to_timestamp().timestamp()
        except (OverflowError, ValueError, AttributeError):
            pass
        return [freq_feature(self.step), start, self.step]

    def _batch(self, entries: list[dict]) -> np.ndarray:
        c = self.context
        ctx = np.full((len(entries), c), np.nan, np.float32)
        for i, e in enumerate(entries):
            x = np.asarray(e["target"], np.float32)[-c:]
            ctx[i, c - len(x) :] = x
        t = torch.from_numpy(ctx).to(self.dev)
        time = None
        if self.uses_time:
            time = torch.tensor([self._time_row(e) for e in entries], dtype=torch.float64)
        fc = self._forecast(self.model, t, time)
        if self.partner is not None:  # the mean of the quantiles of the two models
            fc = 0.5 * (fc + self._forecast(self.partner, t, time))
        if self.clamp_nonneg:
            nonneg = (torch.nan_to_num(t, nan=0.0) >= 0).all(1)
            fc = torch.where(nonneg[:, None, None], fc.clamp(min=0), fc)
        return fc.cpu().numpy()

    def _forecast(self, model: TSFM, t: torch.Tensor, time: torch.Tensor | None) -> torch.Tensor:
        if time is not None and model.cfg.context < t.shape[1]:  # the row must start where it reads
            time = time.clone()
            time[:, 1] += (t.shape[1] - model.cfg.context) * time[:, 2]

        def run(x: torch.Tensor) -> torch.Tensor:
            if self.qpath:
                return forecast_qpath(model, x, self.h, time, self.qpath)
            return model.forecast(x, self.h, time)

        fc = run(t)
        if self.flip:  # quantile q of -Y is minus quantile (1 - q) of Y
            fc = 0.5 * (fc - run(-t).flip(1))
        return fc

    def predict(self, dataset, **kwargs):
        from gluonts.dataset.util import forecast_start
        from gluonts.model.forecast import QuantileForecast

        entries = list(dataset)
        for s in range(0, len(entries), self.bs):
            chunk = entries[s : s + self.bs]
            fc = self._batch(chunk)
            for e, q in zip(chunk, fc, strict=True):
                arrays = np.concatenate([q, q[len(q) // 2][None]], 0)  # mean := median
                yield QuantileForecast(
                    arrays,
                    start_date=forecast_start(e),
                    forecast_keys=self.keys,
                    item_id=e.get("item_id"),
                )


def configs(only: list[str] | None = None):
    for name in sorted(set(SHORT + MED_LONG)):
        for term in ("short", "medium", "long"):
            if term != "short" and name not in MED_LONG:
                continue
            if only and not any(o in name for o in only):
                continue
            yield name, term


def run(
    model_path: str,
    name: str,
    device: str,
    only: list[str] | None,
    freq_interpolate: bool = False,
    ensemble: str | None = None,
    **opts,
) -> Path:
    from gift_eval.data import Dataset
    from gluonts.ev.metrics import (
        MAE,
        MAPE,
        MASE,
        MSE,
        MSIS,
        ND,
        NRMSE,
        RMSE,
        SMAPE,
        MeanWeightedSumQuantileLoss,
    )
    from gluonts.model import evaluate_model
    from gluonts.time_feature import get_seasonality

    os.environ.setdefault("GIFT_EVAL", str(Path("data/gift_eval").resolve()))
    props = json.loads((LEADERBOARD / "dataset_properties.json").read_text())
    metrics = [
        MSE(forecast_type="mean"),
        MSE(forecast_type=0.5),
        MAE(),
        MASE(),
        MAPE(),
        SMAPE(),
        MSIS(),
        RMSE(),
        NRMSE(),
        ND(),
        MeanWeightedSumQuantileLoss(quantile_levels=[0.1 * i for i in range(1, 10)]),
    ]
    model = TSFM.load(model_path, device)
    model.cfg.freq_interpolate |= freq_interpolate
    partner = TSFM.load(ensemble, device) if ensemble else None
    out = Path("results") / name
    out.mkdir(parents=True, exist_ok=True)
    path = out / "all_results.csv"
    with open(path, "w", newline="") as f:
        csv.writer(f).writerow(
            ["dataset", "model"]
            + [f"eval_metrics/{m}" for m in METRIC_COLS]
            + ["domain", "num_variates"]
        )
    t0 = time.time()
    for ds_name, term in configs(only):
        key, freq = (ds_name.split("/") + [None])[:2]
        key = PRETTY.get(key.lower(), key.lower())
        freq = freq or props[key]["frequency"]
        probe = Dataset(name=ds_name, term=term, to_univariate=False)
        ds = Dataset(name=ds_name, term=term, to_univariate=probe.target_dim > 1)
        season = get_seasonality(ds.freq)
        pred = TSFMPredictor(
            model, ds.prediction_length, device, freq=ds.freq, partner=partner, **opts
        )
        res = evaluate_model(
            pred,
            test_data=ds.test_data,
            metrics=metrics,
            batch_size=512,
            axis=None,
            mask_invalid_label=True,
            allow_nan_forecast=False,
            seasonality=season,
        )
        row = [f"{key}/{freq}/{term}", name] + [res[m][0] for m in METRIC_COLS]
        with open(path, "a", newline="") as f:
            csv.writer(f).writerow(row + [props[key]["domain"], props[key]["num_variates"]])
        print(
            f"{key}/{freq}/{term}: MASE={res['MASE[0.5]'][0]:.3f} "
            f"CRPS={res['mean_weighted_sum_quantile_loss'][0]:.3f} "
            f"t={time.time() - t0:.0f}s",
            flush=True,
        )
    return path


def relative_scores(csv_path: Path) -> dict[str, float]:
    """Geometric mean over configurations of the ratio to Seasonal Naive."""
    sn = pd.read_csv(LEADERBOARD / "Seasonal_Naive.csv").set_index("dataset")
    df = pd.read_csv(csv_path).set_index("dataset").join(sn, rsuffix="_sn", how="inner")
    out = {"configs": len(df)}
    for label, col in (
        ("MASE", "eval_metrics/MASE[0.5]"),
        ("CRPS", "eval_metrics/mean_weighted_sum_quantile_loss"),
    ):
        ratio = (df[col] / df[col + "_sn"]).clip(lower=1e-6)
        out[label] = float(np.exp(np.log(ratio).mean()))
    return out


def summary() -> pd.DataFrame:
    rows = []
    for p in sorted(Path("results").glob("*/all_results.csv")):
        rows.append({"model": p.parent.name, "source": "this repo", **relative_scores(p)})
    for ref in REFERENCES:
        p = LEADERBOARD / f"{ref}.csv"
        if p.exists():
            rows.append({"model": ref, "source": "leaderboard", **relative_scores(p)})
    return pd.DataFrame(rows).sort_values("CRPS").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", nargs="?")
    ap.add_argument("--name")
    ap.add_argument("--only", nargs="*", help="substrings of dataset names, for quick checks")
    ap.add_argument("--clamp-nonneg", action="store_true")
    ap.add_argument("--flip", action="store_true")
    ap.add_argument("--qpath", type=int, default=0, choices=[0, 5, 9], help="quantile paths")
    ap.add_argument("--ensemble", help="a second checkpoint; the forecast is the mean of the two")
    ap.add_argument(
        "--freq-interpolate",
        action="store_true",
        help="frequency embedding for step lengths outside training (10S), without retraining",
    )
    ap.add_argument("--summary", action="store_true")
    # fp32 on every device, so scores from a CUDA GPU and from the Mac stay comparable.
    ap.add_argument("--device", default=pick_device())
    args = ap.parse_args()
    if args.summary:
        print(summary().to_string(float_format=lambda v: f"{v:.4f}"))
        return
    run(
        args.checkpoint,
        args.name,
        args.device,
        args.only,
        freq_interpolate=args.freq_interpolate,
        ensemble=args.ensemble,
        qpath=args.qpath,
        clamp_nonneg=args.clamp_nonneg,
        flip=args.flip,
    )


if __name__ == "__main__":
    main()
