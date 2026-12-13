"""Train any model variant directly from a localhost App JSON config or YAML preset:

    uv run python -m model.train model/configs/model-41.json --data data/gep --steps 8000
    uv run python -m model.train model/configs/presets/l4_flagship_bigdata.yaml

Validation uses held-out GiftEvalPretrain series only (never GIFT-Eval), with fixed windows,
so every variant and every checkpoint sees the same validation batches. Training & validation
metrics stream live into both `runs/<name>/log.jsonl` and `data/runs/<name>/train.jsonl`
so the Model Lab app (`uv run python -m app`) plots the run live.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from model.config_bridge import load_run_config
from model.tsfm import CLIP, TSFM, ModelConfig, pinball, scale
from preprocess.data import Store, WindowConfig, WindowSampler, WindowStream, windows_at

DEFAULTS: dict[str, Any] = {
    "data": "data/gep",
    "synth": "",
    "out": "runs",
    "app_runs": "data/runs",
    "model": {},
    "window": {},
    "steps": 8000,
    "batch_size": 256,
    "lr": 1e-3,
    "warmup": 300,
    "weight_decay": 0.05,
    "eval_every": 500,
    "val_batches": 40,
    "seed": 0,
    "workers": 6,
    "amp": True,  # bf16 autocast for the forward pass; validation stays in fp32
    "synth_steps": 0,  # curriculum: the first steps draw only from the synthetic pool
}

# Fixed validation windows shape for cross-run comparability.
REF_CONTEXT, REF_HORIZON = 1024, 256


def pick_device(explicit: str | None = None) -> str:
    if explicit:
        return explicit
    if os.environ.get("TSFM_DEVICE"):
        return os.environ["TSFM_DEVICE"]
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def fixed_val_batches(root: str, wcfg: WindowConfig, n: int, size: int) -> list:
    """Draw n fixed validation batches on the held-out split."""
    cfg = WindowConfig(
        context=REF_CONTEXT,
        horizon=REF_HORIZON,
        min_context=wcfg.min_context,
        synth_prob=0.0,
        mixup_prob=0.0,
        ts_root=wcfg.ts_root,
    )
    store = Store.open(root, cfg.ts_root)
    sampler = WindowSampler(store, "val", cfg, None, np.random.default_rng(1234))
    horizon = max(REF_HORIZON, wcfg.horizon)
    batches = []
    for _ in range(n):
        keys = []
        for _ in range(size):
            sampler.window()
            keys.append(sampler.last)
        batches.append(windows_at(store, keys, wcfg.context, horizon))
    return batches


@torch.no_grad()
def validate(model: TSFM, batches: list, dev: str) -> dict[str, float]:
    """Compute val_crps and val_mae over the first REF_HORIZON steps (and full H if > 256)."""
    model.eval()
    sums: dict[int, list[float]] = {}
    mid = len(model.cfg.quantiles) // 2
    for ctx, fut, times in batches:
        ctx, fut = ctx.to(dev), fut.to(dev)
        forecast = model.forecast(ctx, fut.shape[1], times).transpose(1, 2)
        loc, sc = scale(ctx)
        qs = (forecast - loc[..., None]) / sc[..., None]
        ok = torch.isfinite(fut)
        z = torch.where(ok, (fut - loc) / sc, 0.0).clamp(-CLIP, CLIP)
        crps = 2 * pinball(qs, z, model.q).mean(-1) * ok
        mae = (qs[..., mid] - z).abs() * ok
        for h in {REF_HORIZON, fut.shape[1]}:
            total = sums.setdefault(h, [0.0, 0.0, 0.0])
            total[0] += crps[:, :h].sum().item()
            total[1] += mae[:, :h].sum().item()
            total[2] += ok[:, :h].sum().item()
    model.train()
    crps, mae, count = sums[REF_HORIZON]
    out = {"val_crps": crps / count, "val_mae": mae / count}
    out |= {f"val_crps_{h}": s[0] / s[2] for h, s in sums.items() if h != REF_HORIZON}
    return out


def _append_app_log(app_log: Any, rec: dict[str, Any]) -> None:
    """Write one Model Lab formatted line (`train_loss`, `val_loss`, `elapsed_s`) for live plotting."""
    if app_log is None:
        return
    converted: dict[str, float] = {"step": rec["step"]}
    if "loss" in rec:
        converted["train_loss"] = rec["loss"]
    if "val_crps" in rec:
        converted["val_loss"] = rec["val_crps"]
    if "lr" in rec:
        converted["lr"] = rec["lr"]
    if "min" in rec:
        converted["elapsed_s"] = rec["min"] * 60.0
    if "train_loss" in converted or "val_loss" in converted:
        app_log.write(json.dumps(converted) + "\n")
        app_log.flush()


def train_from_config(
    config_path: str | Path,
    overrides: dict[str, Any] | None = None,
    device: str | None = None,
    hard_exit: bool = True,
) -> dict[str, Any]:
    """Run training from a JSON or YAML config path and return the summary dict."""
    raw = load_run_config(config_path)
    cfg = {**DEFAULTS, **raw}
    cfg["model"] = dict(cfg.get("model", {}))
    cfg["window"] = dict(cfg.get("window", {}))

    for key, val in (overrides or {}).items():
        if val is None:
            continue
        if key in ("horizon_weight", "relative_floor"):
            cfg["model"][key] = val
        elif key in ("crop_prob", "crop_min", "synth_prob", "mixup_prob", "family_temp", "ts_root"):
            cfg["window"][key] = val
        else:
            cfg[key] = val

    # Auto-detect calendar sidecar alongside data/gep if present and not explicitly set.
    if not cfg["window"].get("ts_root"):
        candidate_ts = Path(f"{cfg['data']}_ts")
        if (candidate_ts / "start.npy").exists():
            cfg["window"]["ts_root"] = str(candidate_ts)

    torch.manual_seed(cfg["seed"])
    dev = pick_device(device)
    amp = cfg["amp"] and dev != "cpu" and (dev != "cuda" or torch.cuda.is_bf16_supported())
    pinned = dev == "cuda"
    mcfg = ModelConfig(**cfg["model"])
    wcfg = WindowConfig(
        context=mcfg.context, horizon=mcfg.horizon, multipatch=mcfg.multipatch, **cfg["window"]
    )
    run = Path(cfg["out"]) / cfg["name"]
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.yaml").write_text(yaml.safe_dump(cfg))
    (run / "model.json").write_text(json.dumps(asdict(mcfg), indent=1))

    app_log = None
    if cfg.get("app_runs"):
        app_dir = Path(cfg["app_runs"]) / cfg["name"]
        app_dir.mkdir(parents=True, exist_ok=True)
        app_log = open(app_dir / "train.jsonl", "a", encoding="utf-8")

    model = TSFM(mcfg).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": cfg["weight_decay"]},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg["lr"],
        betas=(0.9, 0.95),
    )

    def lr_at(step: int) -> float:
        if step < cfg["warmup"]:
            return (step + 1) / cfg["warmup"]
        t = (step - cfg["warmup"]) / max(1, cfg["steps"] - cfg["warmup"])
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    def loader(window: WindowConfig, seed: int) -> DataLoader:
        stream = WindowStream(cfg["data"], "train", window, cfg["synth"], cfg["batch_size"], seed)
        return DataLoader(
            stream,
            batch_size=None,
            num_workers=cfg["workers"],
            persistent_workers=cfg["workers"] > 0,
            prefetch_factor=4 if cfg["workers"] > 0 else None,
            pin_memory=pinned,
        )

    batches = iter(loader(wcfg, cfg["seed"]))
    if cfg["synth_steps"]:
        early = iter(loader(replace(wcfg, synth_prob=1.0), cfg["seed"] + 1))
        batches = itertools.chain(itertools.islice(early, cfg["synth_steps"]), batches)
    val = fixed_val_batches(cfg["data"], wcfg, cfg["val_batches"], cfg["batch_size"])
    print(f"{cfg['name']}: {n_params / 1e6:.2f}M parameters on {dev}", flush=True)

    log = open(run / "log.jsonl", "a", encoding="utf-8")
    best, t0, losses, skipped = float("inf"), time.time(), [], 0
    log_every = min(50, max(1, cfg["steps"]))
    for step, (ctx, fut, times) in enumerate(batches, start=1):
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=amp):
            ctx, fut = ctx.to(dev, non_blocking=pinned), fut.to(dev, non_blocking=pinned)
            loss = model.loss(ctx, fut, times)
        if not torch.isfinite(loss):
            skipped += 1
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        opt.step()
        sched.step()
        losses.append(loss.item())
        if step % log_every == 0 or step == cfg["steps"]:
            rec = {
                "step": step,
                "loss": float(np.mean(losses)),
                "lr": sched.get_last_lr()[0],
                "grad_norm": gnorm,
                "min": (time.time() - t0) / 60,
                "skipped": skipped,
            }
            losses = []
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            _append_app_log(app_log, rec)
        if step % cfg["eval_every"] == 0 or step == cfg["steps"]:
            rec = {"step": step, **validate(model, val, dev), "min": (time.time() - t0) / 60}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            _append_app_log(app_log, rec)
            model.save(str(run / "last.pt"), step=step)
            if rec["val_crps"] < best:
                best = rec["val_crps"]
                model.save(str(run / "best.pt"), **rec)
        if step >= cfg["steps"]:
            break
    summary = {
        "name": cfg["name"],
        "params": n_params,
        "steps": cfg["steps"],
        "best_val_crps": best,
        "minutes": (time.time() - t0) / 60,
        "skipped": skipped,
    }
    log.close()
    if app_log is not None:
        app_log.close()
    (run / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)
    if hard_exit and cfg["workers"] > 0:
        # On macOS, freeing the endless DataLoader iterator can hang on worker processes.
        sys.stdout.flush()
        os._exit(0)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Train a TSFM from a Model Lab JSON config or YAML preset.")
    ap.add_argument("config", help="Path to model/configs/<id>.json or YAML preset")
    ap.add_argument("--name", help="Override run name")
    ap.add_argument("--data", help="Series memmap store (default: data/gep)")
    ap.add_argument("--ts-root", help="Timestamp calendar sidecar directory")
    ap.add_argument("--synth", help="Synthetic pool .npy path (empty disables)")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--eval-every", type=int)
    ap.add_argument("--val-batches", type=int)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--crop-prob", type=float)
    ap.add_argument("--horizon-weight", type=float)
    ap.add_argument("--synth-prob", type=float)
    ap.add_argument("--out", help="Checkpoint output directory (default: runs)")
    ap.add_argument("--app-runs", help="Model Lab live logs directory (default: data/runs)")
    ap.add_argument("--device", choices=["cpu", "mps", "cuda"], help="Force device")
    args = ap.parse_args()
    overrides = {
        k: getattr(args, k)
        for k in (
            "name",
            "data",
            "ts_root",
            "synth",
            "steps",
            "batch_size",
            "lr",
            "eval_every",
            "val_batches",
            "workers",
            "crop_prob",
            "horizon_weight",
            "synth_prob",
            "out",
            "app_runs",
        )
    }
    train_from_config(args.config, overrides=overrides, device=args.device, hard_exit=True)


if __name__ == "__main__":
    main()
