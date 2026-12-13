"""Bridge between Model Lab JSON configs (`model/configs/*.json`) and PyTorch `TSFM`.

Allows launching `uv run python -m model.train model/configs/<id>.json` directly on any
config created or edited in the localhost Model Lab app (`uv run python -m app`).
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

from model.arch import describe
from model.tsfm import ModelConfig

MODEL_TRAINING_KEYS = frozenset(
    {
        "huber_delta",
        "causal_positions",
        "freq_interpolate",
        "calendar_min_year",
        "relative_floor",
        "horizon_weight",
    }
)
WINDOW_TRAINING_KEYS = frozenset(
    {
        "synth_prob",
        "mixup_prob",
        "family_temp",
        "min_context",
        "ts_root",
        "crop_prob",
        "crop_min",
    }
)


def lab_json_to_model_config(cfg: dict[str, Any]) -> ModelConfig:
    """Convert a Model Lab architecture JSON dict into a PyTorch `ModelConfig`."""
    desc = describe(cfg)
    if desc.errors:
        raise ValueError("Invalid architecture config: " + "; ".join(desc.errors))

    blocks: list[dict[str, Any]] = cfg.get("blocks", [])
    by_type = {b["type"]: b for b in blocks if isinstance(b, dict) and "type" in b}
    transformers = [b for b in blocks if isinstance(b, dict) and b.get("type") == "transformer"]

    scaler = by_type.get("scaler", {})
    patch_emb = by_type.get("patch_embed")
    bin_emb = by_type.get("bin_embed")
    future_tok = by_type.get("future_tokens")
    freq_emb = by_type.get("freq_embed")
    cal_emb = by_type.get("calendar_embed")
    step_head = by_type.get("step_head")
    flatten_head = by_type.get("flatten_head")
    quantile_head = by_type.get("quantile_head")

    causal = any(bool(t.get("causal", False)) for t in transformers)
    if flatten_head is not None:
        backbone = "patchtst_flatten"
    elif causal:
        backbone = "causal_decoder"
    else:
        backbone = "encoder_future"
        if future_tok is None and quantile_head is None:
            raise ValueError("Encoder models require a future_tokens block or flatten_head.")

    scaling = "robust" if scaler.get("method") == "robust" else "mean_std"
    scale_jump = bool(scaler.get("jump", False))

    if bin_emb is not None and patch_emb is None:
        inp = "bins"
        n_bins = int(bin_emb.get("bins", 512))
        bin_range = float(bin_emb.get("bin_range", 10.0))
        bin_dim = int(bin_emb.get("bin_dim", 32))
        conv_channels = 0
        conv_kernel = 7
        multipatch = False
        coprime_patches: tuple[int, ...] = ()
    else:
        inp = "patch"
        pe = patch_emb or {}
        n_bins = 512
        bin_range = 10.0
        bin_dim = 32
        conv_channels = int(pe.get("conv_channels", 0))
        conv_kernel = int(pe.get("conv_kernel", 7))
        multipatch = bool(pe.get("multipatch", False))
        raw_coprime = str(pe.get("coprime_patches", "")).strip()
        coprime_patches = tuple(int(x) for x in raw_coprime.split(",") if x.strip())

    head = step_head or flatten_head or quantile_head or {}
    if quantile_head is not None and step_head is None and flatten_head is None:
        output = "quantile"
        step_dim = 64
        out_patch = int(quantile_head.get("output_patch", 128)) if causal else 128
        flatten_dim = 8
    elif flatten_head is not None:
        output = str(flatten_head.get("output", "quantile"))
        step_dim = int(flatten_head.get("step_dim", 64))
        n_bins = int(flatten_head.get("bins", n_bins))
        out_patch = 128
        flatten_dim = int(flatten_head.get("flatten_dim", 8))
    else:
        output = str(head.get("output", "quantile"))
        step_dim = int(head.get("step_dim", 64))
        n_bins = int(head.get("bins", n_bins))
        steps_per_tok = int(head.get("steps_per_token", 0))
        out_patch = steps_per_tok if steps_per_tok > 0 else 128
        flatten_dim = 8

    n_layers = sum(int(t.get("layers", 4)) for t in transformers) if transformers else 6
    n_heads = int(transformers[0].get("heads", 4)) if transformers else 4
    d_ff = int(transformers[0].get("d_ff", 1024)) if transformers else 1024
    pos_emb = "rope" if any(bool(t.get("rope", False)) for t in transformers) else "learned"

    use_freq = freq_emb is not None
    freq_dropout = float(freq_emb.get("dropout", 20)) / 100.0 if use_freq else 0.2
    use_cal = cal_emb is not None
    cal_dropout = float(cal_emb.get("dropout", 25)) / 100.0 if use_cal else 0.25

    training = cfg.get("training") if isinstance(cfg.get("training"), dict) else {}
    desc_text = str(cfg.get("description", ""))
    huber_delta = float(training.get("huber_delta", 1.0 if "Huber" in desc_text else 0.0))

    kwargs: dict[str, Any] = {
        "context": int(cfg.get("context_length", 2048)),
        "horizon": int(cfg.get("max_horizon", 512)),
        "patch": int(cfg.get("patch_length", 32)),
        "d_model": int(cfg.get("d_model", 256)),
        "n_layers": n_layers,
        "n_heads": n_heads,
        "d_ff": d_ff,
        "step_dim": step_dim,
        "input": inp,
        "output": output,
        "n_bins": n_bins,
        "bin_range": bin_range,
        "bin_emb": bin_dim,
        "huber_delta": huber_delta,
        "backbone": backbone,
        "pos_emb": pos_emb,
        "use_freq_emb": use_freq,
        "use_calendar_emb": use_cal,
        "scaling": scaling,
        "out_patch": out_patch,
        "flatten_dim": flatten_dim,
        "freq_dropout": freq_dropout,
        "calendar_dropout": cal_dropout,
        "conv_channels": conv_channels,
        "conv_kernel": conv_kernel,
        "multipatch": multipatch,
        "freq_interpolate": bool(training.get("freq_interpolate", use_freq)),
        "calendar_min_year": int(training.get("calendar_min_year", 1850 if use_cal else 1975)),
        "scale_jump": scale_jump,
        "relative_floor": bool(training.get("relative_floor", False)),
        "coprime_patches": coprime_patches,
        "horizon_weight": float(training.get("horizon_weight", 0.0)),
    }
    if "causal_positions" in training:
        kwargs["causal_positions"] = int(training["causal_positions"])
    return ModelConfig(**kwargs)


def load_run_config(config_path: str | Path) -> dict[str, Any]:
    """Load either a YAML training preset or a Model Lab JSON config (`model/configs/<id>.json`)."""
    path = Path(config_path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        raw = json.loads(text)
        mcfg = lab_json_to_model_config(raw)
        training = raw.get("training") if isinstance(raw.get("training"), dict) else {}
        window: dict[str, Any] = {k: training[k] for k in WINDOW_TRAINING_KEYS if k in training}
        run_cfg: dict[str, Any] = {
            "name": path.stem,
            "model": asdict(mcfg),
            "window": window,
        }
        for key, value in training.items():
            if key not in MODEL_TRAINING_KEYS and key not in WINDOW_TRAINING_KEYS:
                run_cfg[key] = value
        # Default synth off unless explicitly requested in training block or CLI
        run_cfg.setdefault("synth", "")
        return run_cfg

    raw = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a mapping in {path}")
    raw.setdefault("name", path.stem)
    return raw
