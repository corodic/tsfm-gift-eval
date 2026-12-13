"""What the model lab shows, computed from file contents that the shell has read. No I/O here.

Inputs, by model id (the file name of model/configs/<id>.json):
- the config text;
- data/runs/<id>/train.jsonl: one JSON object per line, with "step", "train_loss" and, on some lines,
  "val_loss". Other numbers on the line (lr, elapsed_s, ...) show as the run's last values;
- per-series scores in data/results/*.parquet, with the columns of validate.evaluate and model = <id>.

The GIFT-Eval leaderboard is a separate benchmark (the 97 official test configurations), from
reports/tables/gift_eval.csv, with the same scores per slice of the configurations (step size, horizon,
univariate or multivariate, domain) from reports/tables/gift_eval_slices.csv. validate.gift_eval writes both.
"""

import json
import math
import re
from dataclasses import asdict, dataclass
from statistics import fmean

import pandas as pd

from eval.gift_eval import SLICES
from eval.metrics import aggregate, relative_to_reference
from eval.report import METRICS, REFERENCE, group_summary
from model.arch import (
    META_KEYS,
    BinEmbed,
    Block,
    CalendarEmbed,
    FlattenHead,
    FreqEmbed,
    FutureTokens,
    PatchEmbed,
    QuantileHead,
    Scaler,
    Sizes,
    StepHead,
    Transformer,
    describe,
    parse_block,
    parse_fields,
    schema,
)
from model.baselines import MODELS, QUANTILE_LEVELS
from preprocess.frequency import parse_frequency
from preprocess.report import frequency_group

MAX_POINTS = 400
# A run whose log changed in the last LIVE_SECONDS shows as training.
LIVE_SECONDS = 120

type Point = tuple[float, float | None, float | None]  # step, train loss, validation loss


@dataclass(frozen=True)
class RunLog:
    text: str
    modified: float  # seconds since the epoch


def _number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def downsample(points: list[Point], limit: int) -> list[Point]:
    """Average consecutive points into at most `limit` points; each keeps the last step of its bucket."""
    if len(points) <= limit:
        return points
    size = math.ceil(len(points) / limit)
    result = []
    for start in range(0, len(points), size):
        bucket = points[start : start + size]
        train = [point[1] for point in bucket if point[1] is not None]
        validation = [point[2] for point in bucket if point[2] is not None]
        result.append((bucket[-1][0], fmean(train) if train else None, fmean(validation) if validation else None))
    return result


def parse_run(log: RunLog, now: float) -> dict[str, object] | None:
    points: list[Point] = []
    last: dict[str, float] = {}
    for line in log.text.splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict) or not _number(record.get("step")):
            continue
        train, validation = record.get("train_loss"), record.get("val_loss")
        if not (_number(train) or _number(validation)):
            continue
        points.append((record["step"], train if _number(train) else None, validation if _number(validation) else None))
        last |= {key: value for key, value in record.items() if _number(value)}
    if not points:
        return None
    validation_losses = [point[2] for point in points if point[2] is not None]
    return {
        "points": downsample(points, MAX_POINTS),
        "steps": points[-1][0],
        "best_val_loss": min(validation_losses) if validation_losses else None,
        "last": last,
        "updated": log.modified,
        "live": now - log.modified < LIVE_SECONDS,
    }


def _finite(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def leaderboard(scores: pd.DataFrame) -> list[dict[str, object]]:
    """Each model's scores relative to seasonal naive, as in reports/baselines.md, best MASE first."""
    if scores.empty or REFERENCE not in set(scores.model):
        return []
    family_scores = aggregate(scores, QUANTILE_LEVELS)
    summary = relative_to_reference(family_scores, REFERENCE, METRICS)
    groups = scores.groupby("family").freq.first().map(lambda freq: frequency_group(parse_frequency(freq).unit))
    by_group = group_summary(family_scores, groups)
    windows = scores.groupby("model").size()
    rows = []
    for model, row in summary.iterrows():
        group_rows = by_group[by_group.model == model]
        rows.append({
            "model": model,
            "baseline": model in MODELS,
            "mase": _finite(row.mase_geomean_relative),
            "wql": _finite(row.wql_geomean_relative),
            "mase_rank": _finite(row.mase_mean_rank),
            "wql_rank": _finite(row.wql_mean_rank),
            "families": int(row.mase_families),
            "windows": int(windows[model]),
            "groups": {
                item.group: {"mase": _finite(item.mase_geomean_relative), "wql": _finite(item.wql_geomean_relative)}
                for item in group_rows.itertuples()
            },
        })
    return rows


def gift_eval_board(table: pd.DataFrame, names: dict[str, str]) -> list[dict[str, object]]:
    """Rows of reports/tables/gift_eval.csv, best CRPS first. An "ours" row takes its name from its config,
    so that a renamed model keeps one name everywhere."""
    rows = []
    for item in table.fillna("").itertuples():
        label = item.label
        if item.config in names:
            label = f"{names[item.config]} + {item.inference}" if item.inference else names[item.config]
        rows.append({
            "key": item.key,
            "label": label,
            "config": item.config,
            "inference": item.inference,
            "ours": bool(item.ours),
            "zero_shot": bool(item.zero_shot),
            "tokens": item.tokens,
            "crps": float(item.crps),
            "mase": float(item.mase),
            "msis": _finite(float(getattr(item, "msis", math.nan) or math.nan)),
        })
    return sorted(rows, key=lambda row: row["crps"])


def gift_eval_slices(table: pd.DataFrame) -> dict[str, object]:
    """Slice scores of reports/tables/gift_eval_slices.csv for the page.

    kinds: the values of each kind, in display order; configs: the configurations of each slice;
    scores: {model key: {kind: {value: {"crps": x, "mase": y, "msis": z}}}}.
    """
    if table.empty:
        return {"kinds": {}, "configs": {}, "scores": {}}
    present = table.groupby("kind").value.unique()
    kinds = {kind: [v for v in order if v in set(present.get(kind, []))] for kind, order in SLICES.items()}
    configs: dict[str, dict[str, int]] = {}
    scores: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for item in table.itertuples():
        configs.setdefault(item.kind, {})[item.value] = int(item.configs)
        by_kind = scores.setdefault(item.key, {}).setdefault(item.kind, {})
        msis = _finite(float(getattr(item, "msis", math.nan)))
        by_kind[item.value] = {"crps": float(item.crps), "mase": float(item.mase), "msis": msis}
    return {"kinds": kinds, "configs": configs, "scores": scores}


OUTPUT_NAMES = {"quantile": "Q", "bins": "Bins", "point": "Point"}
SCALING_NAMES = {"standard": "std", "mean_abs": "mean abs", "robust": "robust", "causal": "causal"}
# The description of a tsfm-takehome run starts with "Run <run> of" and names the options that differ from
# the defaults of the campaign (tsfm.data.WindowConfig, and synth_prob 0 after Model 1 to 6).
RUN_NOTE = re.compile(r"^Run (\w+) of ")
SYNTH_NOTE = re.compile(r"(\d+) % synthetic (v2|data)")
MIXUP_NOTE = re.compile(r"TSMixup (\d+(?:\.\d+)?)")
TEMPERATURE_NOTE = re.compile(r"family temperature (\d+(?:\.\d+)?)")
SHARED_VAL_NOTE = re.compile(r"best validation CRPS (\d+\.\d+) on the windows of the other runs")
LOSS_NOTE = re.compile(r"\((MSE|Huber) loss")


def training_notes(description: str) -> dict[str, object]:
    """The training options of a tsfm-takehome run from its description, or {} for another model.

    synth: share and version of the synthetic series ("10 % v1"), None for none; mixup: TSMixup share;
    temperature: family temperature; short_boost: random context cropping with a front-weighted loss.
    """
    run = RUN_NOTE.match(description)
    if not run:
        return {}
    synth = SYNTH_NOTE.search(description)
    mixup = MIXUP_NOTE.search(description)
    temperature = TEMPERATURE_NOTE.search(description)
    return {
        "run": run[1],
        "synth": f"{synth[1]} % {'v2' if synth[2] == 'v2' else 'v1'}" if synth and synth[1] != "0" else None,
        "mixup": 0.0 if "no TSMixup" in description else float(mixup[1]) if mixup else 0.2,
        "temperature": float(temperature[1]) if temperature else 0.5,
        "short_boost": "context cropping" in description,
    }


def run_details(description: str) -> dict[str, object]:
    """Two facts of a tsfm-takehome run description, or {} for another model.

    val_shared: the best validation CRPS on the windows of the other runs, for a run whose curve used its own
    windows (the family temperature draws other windows), else None; loss: "MSE" or "Huber" for a point head.
    """
    if not RUN_NOTE.match(description):
        return {}
    shared = SHARED_VAL_NOTE.search(description)
    loss = LOSS_NOTE.search(description)
    return {"val_shared": float(shared[1]) if shared else None, "loss": loss[1] if loss else None}


def arch_name(features: dict[str, object]) -> str:
    """The model name after "M<n> · ": input→output, then the architecture modules in a fixed order.
    Sizes and training options are fields of the page, never parts of the name."""
    modules = {
        "Causal": features["backbone"] == "Causal",
        "RoPE": features["rope"],
        "Freq": features["freq"],
        "Calendar": features["calendar"],
        "Conv": features["conv1d"],
        "Multi-Tokenizer": bool(features["coprime"]),
        "Multipatch": features["patches"] == "Multipatch",
        "Flatten": features["backbone"] == "Flatten",
        "Robust": features["scaling"] == "robust",
    }
    return " + ".join([f"{features['input']}→{features['output']}", *(name for name, used in modules.items() if used)])


def _first[T](blocks: list[Block], kind: type[T]) -> T | None:
    return next((block for block in blocks if isinstance(block, kind)), None)


def model_features(config: dict[str, object], description: str) -> dict[str, object] | None:
    """The columns of the ablation matrix: the architecture from the config, with the defaults of each block,
    the training options of training_notes and the facts of run_details. None for a config with problems."""
    errors: list[str] = []
    sizes = parse_fields(Sizes, config, "", errors, META_KEYS)
    raw_blocks = config.get("blocks")
    if not isinstance(raw_blocks, list):
        return None
    parsed = [parse_block(raw, number, errors) for number, raw in enumerate(raw_blocks, start=1)]
    blocks = [block for block in parsed if block is not None]
    if errors or not blocks:
        return None
    scaler, patch = _first(blocks, Scaler), _first(blocks, PatchEmbed)
    transformers = [block for block in blocks if isinstance(block, Transformer)]
    head = _first(blocks, StepHead) or _first(blocks, FlattenHead) or _first(blocks, QuantileHead)
    if isinstance(head, FlattenHead):
        backbone = "Flatten"
    elif any(block.causal for block in transformers):
        backbone = "Causal"
    else:
        backbone = "Encoder+Future" if _first(blocks, FutureTokens) else "Encoder"
    patches = str(sizes.patch_length)
    if patch and patch.multipatch:
        patches = "Multipatch"
    elif patch and patch.coprime_patches:
        patches = f"{sizes.patch_length} + {patch.coprime_patches.replace(',', '/')} Coprime"
    output = None
    if isinstance(head, QuantileHead):
        output = "Q"
    elif head:
        output = OUTPUT_NAMES[head.output]
    return {
        "backbone": backbone,
        "input": "Patch" if patch else "Bins" if _first(blocks, BinEmbed) else None,
        "output": output,
        "patches": patches,
        "coprime": patch.coprime_patches.replace(",", " + ") if patch and patch.coprime_patches else None,
        "context": sizes.context_length,
        "horizon": sizes.max_horizon,
        "d_model": sizes.d_model,
        "layers": sum(block.layers for block in transformers),
        "heads": transformers[0].heads if transformers else None,
        "rope": any(block.rope for block in transformers),
        "freq": _first(blocks, FreqEmbed) is not None,
        "calendar": _first(blocks, CalendarEmbed) is not None,
        "conv1d": bool(patch and patch.conv_channels),
        "scaling": f"{SCALING_NAMES[scaler.method]}{' + jump' if scaler.jump else ''}" if scaler else None,
        **training_notes(description),
        **run_details(description),
    }


def model_entry(
    model_id: str, text: str, run: dict[str, object] | None, scores: object, gift_eval: object
) -> dict[str, object]:
    try:
        config = json.loads(text)
    except json.JSONDecodeError as error:
        config = {}
        problem = f"model/configs/{model_id}.json is not valid JSON: {error}."
    else:
        problem = None if isinstance(config, dict) else f"model/configs/{model_id}.json is not a JSON object."
    if problem or not isinstance(config, dict):
        arch = {"errors": [problem], "parameters": 0, "breakdown": {}, "tokens": 0, "future_tokens": 0, "graph": None}
        config = {}
    else:
        arch = asdict(describe(config))
    return {
        "id": model_id,
        "name": str(config.get("name", model_id)),
        "description": str(config.get("description", "")),
        "parent": config.get("parent"),
        "config": config,
        "arch": arch,
        "features": model_features(config, str(config.get("description", ""))),
        "run": run,
        "scores": scores,
        "gift_eval": gift_eval,
    }


def build_state(
    configs: dict[str, str],
    runs: dict[str, RunLog],
    scores: pd.DataFrame,
    gift_eval: pd.DataFrame,
    slices: pd.DataFrame,
    now: float,
) -> dict[str, object]:
    """`gift_eval` and `slices` are the two GIFT-Eval tables, or empty frames."""
    board = leaderboard(scores)
    by_model = {row["model"]: row for row in board}
    models = []
    for model_id, text in sorted(configs.items()):
        run = parse_run(runs[model_id], now) if model_id in runs else None
        models.append(model_entry(model_id, text, run, by_model.get(model_id), None))
    gift_rows = gift_eval_board(gift_eval, {model["id"]: model["name"] for model in models})
    for model in models:
        model["gift_eval"] = next(
            (row for row in gift_rows if row["config"] == model["id"] and not row["inference"]), None
        )
    return {
        "models": models,
        "leaderboard": board,
        "gift_eval": gift_rows,
        "gift_slices": gift_eval_slices(slices),
        "schema": schema(),
    }
