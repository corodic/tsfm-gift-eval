import json
from pathlib import Path

import numpy as np
import pytest

from model.arch import Node, describe
from model.baselines import (
    MAX_INDICATOR_SEASON,
    MODELS,
    QUANTILE_LEVELS,
    regression,
    seasonal_design,
    usable_season,
)


def test_usable_season_needs_two_cycles_and_a_cap() -> None:
    assert usable_season(24, n_obs=48, max_season=52) == 24
    assert usable_season(24, n_obs=47, max_season=52) == 1
    assert usable_season(96, n_obs=1000, max_season=52) == 1


def test_seasonal_design_uses_indicators_then_fourier() -> None:
    steps = np.arange(100)
    assert seasonal_design(steps, 100, season=12).shape == (100, 2 + 11)
    assert seasonal_design(steps, 100, season=1).shape == (100, 2)
    assert seasonal_design(steps, 100, season=MAX_INDICATOR_SEASON + 1).shape == (100, 2 + 2 * 10)


def test_regression_recovers_trend_and_season_exactly() -> None:
    season, horizon = 7, 14
    steps = np.arange(70 + horizon)
    profile = np.array([3.0, -1.0, 0.5, 2.0, -2.0, 0.0, -2.5])
    series = 10 + 0.2 * steps + profile[steps % season]
    forecast = regression(series[:70], horizon, season)
    np.testing.assert_allclose(forecast.mean, series[70:], atol=1e-8)
    np.testing.assert_allclose(forecast.quantiles[4], series[70:], atol=1e-8)


@pytest.mark.parametrize("name", list(MODELS))
def test_every_model_returns_finite_ordered_quantiles(name: str) -> None:
    rng = np.random.default_rng(0)
    steps = np.arange(120)
    history = 50 + 0.1 * steps + 5 * np.sin(2 * np.pi * steps / 12) + rng.normal(size=len(steps))
    forecast = MODELS[name](history, 12, 12)
    assert forecast.mean.shape == (12,)
    assert forecast.quantiles.shape == (len(QUANTILE_LEVELS), 12)
    assert np.isfinite(forecast.quantiles).all()
    assert (np.diff(forecast.quantiles, axis=0) >= -1e-9).all()


CONFIGS = Path(__file__).parents[1] / "model" / "configs"


def small(*blocks: dict[str, object]) -> dict[str, object]:
    return {"context_length": 64, "patch_length": 8, "d_model": 64, "max_horizon": 24, "blocks": list(blocks)}


def walk(node: Node) -> list[Node]:
    children = [child for row in node.graph.rows for child in row] if node.graph else []
    return [node, *[item for child in children for item in walk(child)]]


# The seeds, counted with the matching torch.nn modules (nn.TransformerEncoderLayer, nn.MultiheadAttention), and
# Model 1 to 6, whose counts the tsfm-takehome session measured on its PyTorch models (runs/<run>/summary.json).
@pytest.mark.parametrize(
    ("name", "count"),
    [
        ("encoder-s", 3_274_272),
        ("decoder-s", 4_779_136),
        ("model-1", 5_618_761),
        ("model-2", 5_618_241),
        ("model-3", 5_584_672),
        ("model-4", 5_618_761),
        ("model-5", 5_618_241),
        ("model-6", 5_584_672),
    ],
)
def test_seed_configs_are_valid_and_match_the_pytorch_count(name: str, count: int) -> None:
    description = describe(json.loads((CONFIGS / f"{name}.json").read_text()))
    assert description.errors == ()
    assert description.parameters == count
    assert sum(description.breakdown.values()) == count


@pytest.mark.parametrize(("ffn", "count"), [("gelu", 39_368), ("swiglu", 47_368)])
def test_count_follows_the_sizes(ffn: str, count: int) -> None:
    # patch 16·64 + 64, attention 4·64² + 4·64, two LayerNorms 4·64, final LayerNorm 2·64, head 64·72 + 72,
    # feed-forward 2·64·128 + 128 + 64 (gelu) or 3·64·128 (swiglu).
    config = small(
        {"type": "patch_embed"},
        {"type": "transformer", "layers": 1, "heads": 4, "d_ff": 128, "ffn": ffn},
        {"type": "quantile_head", "output_patch": 8},
    )
    assert describe(config).parameters == count


def test_every_group_holds_the_sum_of_its_graph() -> None:
    for path in CONFIGS.glob("*.json"):
        graph = describe(json.loads(path.read_text())).graph
        for top in [node for row in graph.rows for node in row]:
            for node in walk(top):
                if node.graph:
                    children = sum(child.params * child.repeat for row in node.graph.rows for child in row)
                    assert node.params == children + sum(skip.params for skip in node.graph.skips)


def test_future_tokens_set_the_shapes() -> None:
    description = describe(
        small(
            {"type": "patch_embed"},
            {"type": "future_tokens"},
            {"type": "position"},
            {"type": "quantile_head", "output_patch": 8},
        )
    )
    assert (description.tokens, description.future_tokens) == (8, 3)
    assert description.graph.dims_out == "B × 24 × 9"
    # learned positions cover the 8 context and 3 future tokens
    assert description.breakdown["embed"] == (16 * 64 + 64) + 64 + 11 * 64


@pytest.mark.parametrize(
    ("blocks", "problem"),
    [
        (
            [{"type": "patch_embed"}, {"type": "future_tokens"}, {"type": "quantile_head", "output_patch": 8}],
            "position",
        ),
        ([{"type": "patch_embed"}, {"type": "quantile_head", "output_patch": 8}, {"type": "residual_mlp"}], "last"),
        ([{"type": "patch_embed"}, {"type": "transformer", "heads": 3}, {"type": "quantile_head"}], "multiple of 3"),
        ([{"type": "patch_embed"}, {"type": "future_tokens"}, {"type": "position"}, {"type": "quantile_head"}], "(8)"),
        ([{"type": "transformer"}, {"type": "patch_embed"}, {"type": "quantile_head"}], "after the tokenizer"),
    ],
)
def test_order_and_size_problems(blocks: list[dict[str, object]], problem: str) -> None:
    description = describe(small(*blocks))
    assert any(problem in error for error in description.errors), description.errors
    assert description.graph is not None


@pytest.mark.parametrize(
    "config",
    [
        small({"type": "patch_embed"}, {"type": "transformer", "layers": "4"}, {"type": "quantile_head"}),
        small({"type": "patch_embed", "observed_mask": 1}, {"type": "quantile_head"}),
        small({"type": "patch_embed"}, {"type": "transformer", "layers": 0}, {"type": "quantile_head"}),
        small({"type": "patch_embed", "colour": "red"}, {"type": "quantile_head"}),
        small({"type": "convolution"}, {"type": "quantile_head"}),
        {**small({"type": "patch_embed"}), "patch_length": True},
        {"context_length": 64, "blocks": "patch_embed"},
    ],
)
def test_bad_values_give_errors_and_no_graph(config: dict[str, object]) -> None:
    description = describe(config)
    assert description.errors
    assert description.graph is None
