"""Copy the results of the tsfm-takehome session into this repository (see reports/tsfm_takehome.md).

- results/<run>/all_results.csv, the GIFT-Eval metrics per configuration -> reports/gift_eval/<run>.csv
- runs/<run>/log.jsonl, the training log -> data/runs/<model id>/train.jsonl in the model lab format:
  "loss" becomes train_loss, "val_crps" becomes val_loss and "min" (minutes) becomes elapsed_s.
  The copy keeps the date of the source log, so that the model lab does not show the run as live.
- runs/<run>/model.json, every field of the PyTorch ModelConfig -> model/configs/<model id>.json, when
  that config does not exist yet. The config gets the same parameter count as the PyTorch model, which
  the import checks against runs/<run>/summary.json. Model 1 to 6 predate model.json: their configs are
  written by hand.

Usage: uv run python -m eval.import_runs --source <path to tsfm-takehome>
"""

import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path

from app.state import arch_name, model_features
from eval.gift_eval import OUR_RUNS, OURS
from model.arch import describe

CONFIGS = Path("model/configs")


def lab_config(model: dict[str, object], name: str, description: str) -> dict[str, object]:
    """A model lab config (model/arch.py blocks) for a TSFM ModelConfig with every field present."""
    causal = model["backbone"] == "causal_decoder"
    method = "causal" if causal else "robust" if model["scaling"] == "robust" else "standard"
    blocks: list[dict[str, object]] = [{"type": "scaler", "method": method}]
    if model.get("scale_jump"):
        blocks[0]["jump"] = True
    if model["input"] == "patch":
        embed: dict[str, object] = {"type": "patch_embed", "observed_mask": True, "hidden": model["d_ff"]}
        if model.get("conv_channels"):
            embed |= {"conv_channels": model["conv_channels"], "conv_kernel": model["conv_kernel"]}
        if model.get("multipatch"):
            embed["multipatch"] = True
        if model.get("coprime_patches"):
            embed["coprime_patches"] = ",".join(str(width) for width in model["coprime_patches"])
        blocks.append(embed)
    else:
        bins = {"bins": model["n_bins"], "bin_range": round(model["bin_range"]), "bin_dim": model["bin_emb"]}
        blocks.append({"type": "bin_embed", **bins})
    if model["backbone"] == "encoder_future":
        blocks.append({"type": "future_tokens"})
    if model["use_freq_emb"]:
        blocks.append({"type": "freq_embed", "hidden": 32, "dropout": round(100 * model["freq_dropout"])})
    if model["use_calendar_emb"]:
        blocks.append({"type": "calendar_embed", "dropout": round(100 * model["calendar_dropout"])})
    if model["pos_emb"] == "learned":
        blocks.append({"type": "position", "method": "learned"})
    blocks.append({
        "type": "transformer",
        "layers": model["n_layers"],
        "heads": model["n_heads"],
        "d_ff": model["d_ff"],
        "ffn": "gelu",
        "causal": causal,
        "norm": "pre",
        "norm_type": "rmsnorm",
        "rope": model["pos_emb"] == "rope",
    })
    head = {"output": model["output"], "step_dim": model["step_dim"], "bins": model["n_bins"]}
    if model["backbone"] == "patchtst_flatten":
        blocks.append({"type": "flatten_head", **head, "flatten_dim": model["flatten_dim"]})
    else:
        step_head = {"type": "step_head", **head, "steps_per_token": model["out_patch"] if causal else 0}
        if model.get("multipatch"):
            step_head["multipatch"] = True
        blocks.append(step_head)
    sizes = {
        "context_length": model["context"],
        "patch_length": model["patch"],
        "d_model": model["d_model"],
        "max_horizon": model["horizon"],
    }
    return {"name": name, "description": description, **sizes, "blocks": blocks}


def run_note(source: Path, run: str) -> str:
    """The comment on the first line of the overnight, Phase 2, or L4 config of a run, or ""."""
    folder = (
        "l4"
        if run.startswith(("l4_", "coprime_", "p3_"))
        else "phase2"
        if run.startswith("p2_")
        else "overnight"
    )
    path = source / "configs" / folder / f"{run}.yaml"
    first = path.read_text().splitlines()[0] if path.exists() else ""
    return first.removeprefix("# ").strip() if first.startswith("#") else ""


def convert_log(text: str) -> str:
    """Training log lines of tsfm-takehome -> model lab lines; other lines are dropped."""
    lines = []
    for line in text.splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict) or not isinstance(record.get("step"), int):
            continue
        converted: dict[str, float] = {"step": record["step"]}
        for source, target, factor in (
            ("loss", "train_loss", 1),
            ("val_crps", "val_loss", 1),
            ("lr", "lr", 1),
            ("min", "elapsed_s", 60),
        ):
            value = record.get(source)
            if isinstance(value, int | float) and math.isfinite(value):
                converted[target] = value * factor
        if "train_loss" in converted or "val_loss" in converted:
            lines.append(json.dumps(converted))
    return "".join(f"{line}\n" for line in lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("data/runs"))
    args = parser.parse_args(argv)

    OURS.mkdir(parents=True, exist_ok=True)
    # Runs validated again on the anchor's windows (ab_temp025 drew its own windows with its temperature).
    state = args.source / "logs" / "overnight_state.json"
    revalidated = json.loads(state.read_text()).get("revalidated", {}) if state.exists() else {}
    for run, (model_id, inference) in OUR_RUNS.items():
        results = args.source / "results" / run / "all_results.csv"
        if not results.exists() or sum(1 for _ in results.open()) < 98:
            print(f"{run}: no complete GIFT-Eval results, skipped", file=sys.stderr)
            continue
        shutil.copyfile(results, OURS / f"{run}.csv")
        log = args.source / "runs" / run / "log.jsonl"
        if inference or not log.exists():
            continue
        model_json = args.source / "runs" / run / "model.json"
        config_path = CONFIGS / f"{model_id}.json"
        if model_json.exists() and not config_path.exists():
            summary = json.loads((args.source / "runs" / run / "summary.json").read_text())
            number = model_id.removeprefix("model-")
            steps = f"{summary['steps']:,} steps, best validation CRPS {summary['best_val_crps']:.4f}"
            if run in revalidated:
                steps = (
                    f"{summary['steps']:,} steps, best validation CRPS {revalidated[run]:.4f} on the windows of the "
                    f"other runs ({summary['best_val_crps']:.4f} on its own windows, as in the curve)"
                )
            campaign = (
                "the L4 cloud campaign"
                if run.startswith("l4_")
                else "the Phase 3 M5 initiatives"
                if run.startswith(("coprime_", "p3_"))
                else "Phase 2"
                if run.startswith("p2_")
                else "the overnight ablations"
            )
            description = f"Run {run} of {campaign}. {run_note(args.source, run)} {steps}."
            config = lab_config(json.loads(model_json.read_text()), f"Model {number}", description)
            if features := model_features(config, description):
                config["name"] = f"M{number} · {arch_name(features)}"
            counted = describe(config).parameters
            if counted != summary["params"]:
                print(f"{run}: the lab counts {counted:,} parameters, PyTorch {summary['params']:,}", file=sys.stderr)
            config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        target = args.runs / model_id / "train.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(convert_log(log.read_text()))
        stat = log.stat()
        os.utime(target, (stat.st_atime, stat.st_mtime))
        print(f"{run} -> {target}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
