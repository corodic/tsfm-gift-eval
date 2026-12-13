"""GIFT-Eval scores of our runs and of the published models that the brief names, on the 97 official configurations.

The leaderboard space (huggingface.co/spaces/Salesforce/GIFT-Eval) keeps one all_results.csv per model with the
metrics of each configuration, and a config.json with the model type. Our runs keep the same file in
reports/gift_eval/<run>.csv (validate.import_tsfm copies them from the tsfm-takehome session). As on the
leaderboard, each score is divided by the Seasonal Naive score of the same configuration, then the geometric
mean is taken over the configurations.

The selection holds the models that the take-home email names (Chronos, TimesFM, Moirai, Timer and Sundial,
Timestral; TabICL has no entry) and the references of reports/tsfm_takehome.md.

Writes reports/tables/gift_eval.csv, and reports/tables/gift_eval_slices.csv with the same scores on
slices of the configurations: step size, horizon (term), univariate or multivariate, and domain.

Usage: uv run python -m eval.gift_eval
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

SPACE = "Salesforce/GIFT-Eval"
REVISION = "9893f8452ce3b81e3a2a86355c21aa1126974bf6"  # 2026-12-07
REFERENCE = "Seasonal_Naive"
METRICS = {
    "eval_metrics/MASE[0.5]": "mase",
    "eval_metrics/mean_weighted_sum_quantile_loss": "crps",
    "eval_metrics/MSIS": "msis",
}
OURS = Path("reports/gift_eval")
# Runs of the tsfm-takehome session -> (model id in model/configs, inference). They trained on GiftEvalPretrain and
# synthetic series only, so they are zero-shot in the leaderboard's sense: no GIFT-Eval test data, no train split.
OUR_RUNS = {
    "patch_quantile": ("model-1", ""),
    "patch_point": ("model-2", ""),
    "bins_bins": ("model-3", ""),
    "bins_bins_tricks": ("model-3", "inference tricks"),
    "patch_quantile_nosynth": ("model-4", ""),
    "patch_point_huber": ("model-5", ""),
    "final": ("model-6", ""),
    "final_tricks": ("model-6", "inference tricks"),
    # The overnight ablations (tsfm-takehome scripts/run_overnight.sh), in campaign order.
    "ab_bins_bins_nosynth": ("model-7", ""),
    "ab_patch_bins_nosynth": ("model-8", ""),
    "ab_bins_quantile_nosynth": ("model-9", ""),
    "ab_nomixup": ("model-10", ""),
    "ab_synthv2_10": ("model-11", ""),
    "ab_synthv2_30": ("model-12", ""),
    "ab_temp025": ("model-13", ""),
    "ab_patch16": ("model-14", ""),
    "ab_timesfm_causal": ("model-15", ""),
    "ab_patchtst_flatten": ("model-16", ""),
    "ab_robust_scale": ("model-17", ""),
    "ab_rope_freq": ("model-18", ""),
    "ab_calendar_masked": ("model-19", ""),
    "final_v2": ("model-20", ""),
    "final_v2_tricks": ("model-20", "inference tricks"),
    # Phase 2 and its bonus queue (tsfm-takehome scripts/run_phase2.sh).
    "p2_rope": ("model-21", ""),
    "p2_conv1d": ("model-22", ""),
    "p2_patch16_rope": ("model-23", ""),
    "p2_ctx2048_h512": ("model-24", ""),
    "p2_multipatch_freq": ("model-25", ""),
    "final_v2_qpath": ("model-20", "Q-Path + inference tricks"),
    # The targeted block (tsfm-takehome scripts/run_targeted.sh), after the fix for flat contexts.
    "p2_ctx2048_h512_qpath": ("model-24", "Q-Path + inference tricks"),
    "ensemble_m24_fv2": ("model-24", "ensemble with Model 20, Q-Path + inference tricks"),
    "p2_causal_v2": ("model-26", ""),
    "p2_2stage_synth": ("model-27", ""),
    "p2_causal_ctx2048": ("model-28", ""),
    # L4 cloud weekend campaign (scripts/run_l4_weekend.sh).
    "l4_stack_p32": ("model-29", ""),
    "l4_stack_p32_qpath": ("model-29", "Q-Path + inference tricks"),
    "l4_stack_p16": ("model-30", ""),
    "l4_stack_p16_qpath": ("model-30", "Q-Path + inference tricks"),
    "l4_stack_ctx4096": ("model-31", ""),
    "l4_stack_ctx4096_qpath": ("model-31", "Q-Path + inference tricks"),
    "l4_causal_v2_2048": ("model-32", ""),
    "l4_causal_v2_2048_qpath": ("model-32", "Q-Path + inference tricks"),
    "l4_ensemble_s1": ("model-31", "ensemble with Model 32, Q-Path + inference tricks"),
    "l4_scale40m_gep": ("model-33", ""),
    "l4_scale40m_gep_qpath": ("model-33", "Q-Path + inference tricks"),
    "l4_flagship_bigdata": ("model-34", ""),
    "l4_flagship_bigdata_qpath": ("model-34", "Q-Path + inference tricks"),
    "l4_causal40m_bigdata": ("model-35", ""),
    "l4_causal40m_bigdata_qpath": ("model-35", "Q-Path + inference tricks"),
    "l4_ensemble_flagship": ("model-34", "ensemble with Model 35, Q-Path + inference tricks"),
    "l4_ensemble_gep_big": ("model-34", "ensemble with Model 33, Q-Path + inference tricks"),
    # Corentin's coprime multi-scale patch tokenizer ablation (p=16 + coprime windows 7 & 25).
    "coprime_p16_7_25": ("model-36", ""),
    "coprime_p16_7_25_qpath": ("model-36", "Q-Path + inference tricks"),
    # Overnight M5 initiatives: Model 30 + Model 20 ensemble, and short/M boost (crop + horizon_weight).
    "ensemble_m30_m20": ("model-30", "ensemble with Model 20, Q-Path + inference tricks"),
    "p3_short_boost": ("model-37", ""),
    "p3_short_boost_qpath": ("model-37", "Q-Path + inference tricks"),
    "ensemble_m37_m20": ("model-37", "ensemble with Model 20, Q-Path + inference tricks"),
    # Evening M5 campaign: M33+M20 ensemble, p16+Conv+short_boost, Multi-Tokenizer (16+7), 5.3M 24k.
    "ensemble_m33_m20": ("model-33", "ensemble with Model 20, Q-Path + inference tricks"),
    "p3_p16_conv_short": ("model-38", ""),
    "p3_p16_conv_short_qpath": ("model-38", "Q-Path + inference tricks"),
    "p3_multitok_7_16_short": ("model-39", ""),
    "p3_multitok_7_16_short_qpath": ("model-39", "Q-Path + inference tricks"),
    "p3_5m_24k_short": ("model-40", ""),
    "p3_5m_24k_short_qpath": ("model-40", "Q-Path + inference tricks"),
    "ensemble_m33_m40": ("model-33", "ensemble with Model 40, Q-Path + inference tricks"),
    "ensemble_m40_m20": ("model-40", "ensemble with Model 20, Q-Path + inference tricks"),
}
# Folder in the space -> (label, input tokens: "patch", "bin" or "" for a model without tokens).
PUBLISHED = {
    "Seasonal_Naive": ("Seasonal naive", ""),
    "PatchTST": ("PatchTST, trained on each dataset", "patch"),
    "Chronos_small": ("Chronos-small", "bin"),
    "chronos_bolt_small": ("Chronos-Bolt-small", "patch"),
    "Chronos-2": ("Chronos-2", "patch"),
    "Chronos-3 (Tiny)": ("Chronos-3 Tiny", "patch"),
    "Chronos-3 (Base)": ("Chronos-3 Base", "patch"),
    "Chronos-3 (Large)": ("Chronos-3 Large", "patch"),
    "TimesFM": ("TimesFM v1", "patch"),
    "TimesFM-2.5": ("TimesFM-2.5", "patch"),
    "TimesFM-3": ("TimesFM-3", "patch"),
    "Moirai_small": ("Moirai-small", "patch"),
    "Moirai2": ("Moirai-2", "patch"),
    "sundial_base_128m": ("Sundial-base", "patch"),
    "Timer-S1": ("Timer-S1", "patch"),
    "Timestral-5M": ("Timestral-5M", "patch"),
    "Timestral-209M": ("Timestral-209M", "patch"),
    "Toto-2.0-4m": ("Toto-2.0-4m", "patch"),
}


def relative_scores(results: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Per model, the geometric mean over configurations of each metric divided by the reference's.

    `results` has one row per (model, dataset) with the metric columns of METRICS; `dataset` names the
    configuration, such as "m4_hourly/H/short". Configurations without a reference score are skipped.
    """
    rows = {}
    for column, name in METRICS.items():
        wide = results.pivot(index="dataset", columns="model", values=column)
        ratios = wide.div(wide[reference], axis=0)
        rows[name] = np.exp(np.log(ratios.where((ratios > 0) & np.isfinite(ratios))).mean())
        rows[f"{name}_configs"] = ratios.notna().sum()
    return pd.DataFrame(rows).sort_values("crps")


# Slice values, in display order. "step" is the step size of the configuration, shortest first.
SLICES = {
    "step": ["10S", "5T", "10T", "15T", "H", "D", "W", "M", "Q", "A"],
    "term": ["short", "medium", "long"],
    "variates": ["univariate", "multivariate"],
    "domain": ["Econ/Fin", "Energy", "Healthcare", "Nature", "Sales", "Transport", "Web/CloudOps"],
}


def slice_labels(dataset: str, domain: str, variates: int) -> dict[str, str]:
    """The slice values of one configuration, such as "electricity/15T/long" of 370 variates."""
    _, freq, term = dataset.split("/")
    return {
        "step": freq,
        "term": term,
        "variates": "univariate" if variates == 1 else "multivariate",
        "domain": domain,
    }


def slice_scores(results: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Per model and slice value, the scores of `relative_scores` on the configurations of that slice."""
    labels = pd.DataFrame(
        [slice_labels(*row) for row in zip(results.dataset, results.domain, results.num_variates, strict=True)],
        index=results.index,
    )
    rows = []
    for kind in labels.columns:
        for value in labels[kind].unique():
            scores = relative_scores(results[labels[kind] == value], reference)
            rows += [
                {"key": key, "kind": kind, "value": value, "crps": item.crps, "mase": item.mase, "msis": item.msis}
                | {"configs": int(item.crps_configs)}
                for key, item in scores.iterrows()
            ]
    return pd.DataFrame(rows)


def tokens_of(config: dict[str, object]) -> str:
    types = {block.get("type") for block in config.get("blocks", []) if isinstance(block, dict)}
    return "bin" if "bin_embed" in types else "patch" if "patch_embed" in types else ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", type=Path, default=Path("model/configs"))
    parser.add_argument("--out", type=Path, default=Path("reports/tables/gift_eval.csv"))
    args = parser.parse_args(argv)

    frames, rows = [], {}
    for folder, (label, tokens) in PUBLISHED.items():
        download = {"repo_type": "space", "revision": REVISION}
        frames.append(
            pd.read_csv(hf_hub_download(SPACE, f"results/{folder}/all_results.csv", **download)).assign(model=folder)
        )
        model_type = json.loads(Path(hf_hub_download(SPACE, f"results/{folder}/config.json", **download)).read_text())
        rows[folder] = {"label": label, "config": "", "inference": "", "ours": False, "tokens": tokens}
        rows[folder]["zero_shot"] = model_type.get("model_type") == "zero-shot"
    for run, (model_id, inference) in OUR_RUNS.items():
        key = f"ours/{run}"
        if not (OURS / f"{run}.csv").exists() or not (args.configs / f"{model_id}.json").exists():
            continue  # a run that failed or is not imported yet
        frames.append(pd.read_csv(OURS / f"{run}.csv").assign(model=key))
        config = json.loads((args.configs / f"{model_id}.json").read_text())
        label = f"{config['name']} + {inference}" if inference else str(config["name"])
        rows[key] = {"label": label, "config": model_id, "inference": inference, "ours": True, "zero_shot": True}
        rows[key]["tokens"] = tokens_of(config)
    results = pd.concat(frames, ignore_index=True)
    # Every leaderboard file has the domain and variate count of each configuration; fill gaps from the others.
    known = results.dropna(subset=["domain"]).groupby("dataset")[["domain", "num_variates"]].first()
    results["domain"] = results.dataset.map(known.domain)
    results["num_variates"] = results.dataset.map(known.num_variates)
    scores = relative_scores(results, REFERENCE)
    table = pd.DataFrame(
        [
            {"key": key, **rows[key]}
            | {metric: scores.loc[key, metric] for metric in ("crps", "mase", "msis")}
            | {"configs": int(scores.loc[key, "crps_configs"])}
            for key in scores.index
        ],
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False, float_format="%.6f")
    slice_scores(results, REFERENCE).to_csv(
        args.out.with_name("gift_eval_slices.csv"), index=False, float_format="%.6f"
    )
    print(
        table[["label", "crps", "mase", "configs", "ours", "zero_shot", "tokens"]].to_string(index=False),
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
