import json

import numpy as np
import pandas as pd
import pytest

from eval.eval_set import split_window
from eval.gift_eval import relative_scores, slice_labels, slice_scores
from eval.import_runs import convert_log, lab_config
from eval.metrics import aggregate, mase, quantile_losses, relative_to_reference, seasonal_error, smape
from model.arch import describe

LEVELS = np.array([0.1, 0.5, 0.9])


def test_seasonal_error_and_mase() -> None:
    history = np.array([1.0, 2.0, 4.0, 7.0])
    assert seasonal_error(history, season=1) == pytest.approx(2.0)
    assert seasonal_error(history, season=2) == pytest.approx(4.0)
    assert seasonal_error(history, season=9) == pytest.approx(2.0)
    target = np.array([10.0, np.nan, 12.0])
    assert mase(target, np.array([11.0, 0.0, 12.0]), history, season=1) == pytest.approx(0.25)
    assert np.isnan(mase(target, target, np.ones(5), season=1))


def test_smape_skips_nan_and_zero_pairs() -> None:
    target = np.array([1.0, np.nan, 0.0])
    assert smape(target, np.array([3.0, 5.0, 0.0])) == pytest.approx(1.0)


def test_quantile_losses_are_twice_the_pinball_loss() -> None:
    target = np.array([10.0, np.nan])
    quantiles = np.array([[8.0, 0.0], [10.0, 0.0], [13.0, 0.0]])
    np.testing.assert_allclose(quantile_losses(target, quantiles, LEVELS), [2 * 0.1 * 2, 0.0, 2 * 0.1 * 3])


def test_aggregate_divides_summed_losses_by_summed_targets() -> None:
    scores = pd.DataFrame({
        "family": ["f", "f"],
        "model": ["m", "m"],
        "mase": [1.0, 3.0],
        "smape": [0.1, 0.3],
        "abs_target": [10.0, 30.0],
        "failed": [False, True],
        "ql_0.1": [4.0, 4.0],
        "ql_0.5": [8.0, 0.0],
        "ql_0.9": [0.0, 12.0],
    })
    row = aggregate(scores, LEVELS).iloc[0]
    assert row.mase == pytest.approx(2.0)
    assert row.wql == pytest.approx((8 / 40 + 8 / 40 + 12 / 40) / 3)
    assert row.failures == 1


def test_relative_to_reference_uses_the_geometric_mean() -> None:
    family_scores = pd.DataFrame({
        "family": ["a", "a", "b", "b"],
        "model": ["ref", "new", "ref", "new"],
        "mase": [1.0, 2.0, 4.0, 2.0],
    })
    summary = relative_to_reference(family_scores, reference="ref", metrics=["mase"])
    assert summary.loc["ref", "mase_geomean_relative"] == pytest.approx(1.0)
    assert summary.loc["new", "mase_geomean_relative"] == pytest.approx(1.0)
    assert summary.loc["new", "mase_mean_rank"] == pytest.approx(1.5)


def test_split_window_trims_edges_and_holds_out_the_horizon() -> None:
    values = np.concatenate([[np.nan] * 3, np.arange(40.0), [np.nan] * 2])
    offset, history, future = split_window(values, horizon=8)
    assert offset == 3
    np.testing.assert_array_equal(future, np.arange(32.0, 40.0))
    np.testing.assert_array_equal(history, np.arange(32.0))


def test_split_window_rejects_short_or_mostly_missing_series() -> None:
    assert split_window(np.arange(31.0), horizon=8) is None
    mostly_missing = np.arange(100.0)
    mostly_missing[90:99] = np.nan
    assert split_window(mostly_missing, horizon=10) is None


def test_relative_scores_take_the_geometric_mean_over_configurations() -> None:
    results = pd.DataFrame({
        "model": ["ref", "ref", "new", "new"],
        "dataset": ["a/H/short", "b/D/short", "a/H/short", "b/D/short"],
        "eval_metrics/MASE[0.5]": [2.0, 1.0, 1.0, 2.0],
        "eval_metrics/mean_weighted_sum_quantile_loss": [1.0, 4.0, 0.5, 1.0],
        "eval_metrics/MSIS": [0.0, 2.0, 3.0, 1.0],  # a zero reference MSIS leaves its configuration out
    })
    scores = relative_scores(results, reference="ref")
    assert scores.loc["new", "mase"] == pytest.approx(1.0)
    assert scores.loc["new", "crps"] == pytest.approx((0.5 * 0.25) ** 0.5)
    assert scores.loc["new", "crps_configs"] == 2
    assert scores.loc["new", "msis"] == pytest.approx(0.5)


def test_convert_log_keeps_the_losses_and_drops_the_summary() -> None:
    log = "\n".join([
        '{"step": 50, "loss": 6.1, "lr": 0.0001, "grad_norm": 0.3, "min": 0.5, "skipped": 0}',
        '{"step": 2000, "val_crps": 0.64, "val_mae": 0.78, "min": 5.0}',
        '{"name": "final", "params": 5584672, "steps": 30000}',
        "not json",
    ])
    lines = [json.loads(line) for line in convert_log(log).splitlines()]
    assert lines == [
        {"step": 50, "train_loss": 6.1, "lr": 0.0001, "elapsed_s": 30.0},
        {"step": 2000, "val_loss": 0.64, "elapsed_s": 300.0},
    ]


# The defaults of tsfm.model.ModelConfig (tsfm-takehome), which runs/<run>/model.json spells out.
TSFM_DEFAULTS = {
    "context": 1024,
    "horizon": 256,
    "patch": 32,
    "d_model": 256,
    "n_layers": 6,
    "n_heads": 4,
    "d_ff": 1024,
    "step_dim": 64,
    "input": "patch",
    "output": "quantile",
    "n_bins": 512,
    "bin_range": 10.0,
    "bin_emb": 32,
    "backbone": "encoder_future",
    "pos_emb": "learned",
    "use_freq_emb": False,
    "use_calendar_emb": False,
    "scaling": "mean_std",
    "out_patch": 128,
    "flatten_dim": 8,
    "freq_dropout": 0.2,
    "calendar_dropout": 0.25,
}
BINS = {"input": "bins", "output": "bins"}
CAUSAL = {"backbone": "causal_decoder", "out_patch": 128, "step_dim": 16}


# Counts that PyTorch gave for the same models in tsfm-takehome (runs/ and runs_smoke/ summaries).
@pytest.mark.parametrize(
    ("model", "count"),
    [
        ({}, 5_618_761),
        (BINS, 5_584_672),
        ({**BINS, **CAUSAL}, 5_557_792),
        (CAUSAL, 5_616_025),
        ({"backbone": "patchtst_flatten", "flatten_dim": 8, "step_dim": 8}, 5_618_009),
        ({**BINS, "patch": 16}, 5_200_672),
        ({**BINS, "scaling": "robust"}, 5_584_672),
        ({**BINS, "pos_emb": "rope", "use_freq_emb": True}, 5_583_200),
        ({**BINS, "pos_emb": "rope", "use_freq_emb": True, "use_calendar_emb": True}, 5_583_200 + 11 * 256 + 256),
        # Phase 2 (counted with the tsfm-takehome code of scripts/run_phase2.sh).
        ({"pos_emb": "rope"}, 5_608_521),
        ({"pos_emb": "rope", "conv_channels": 2, "conv_kernel": 7}, 5_690_715),
        ({"pos_emb": "rope", "patch": 16}, 5_304_393),
        ({"pos_emb": "rope", "context": 2048, "horizon": 512}, 5_608_521),
        ({"pos_emb": "rope", "multipatch": True, "patch": 32, "context": 2048, "horizon": 512}, 6_592_073),
        ({**CAUSAL, "out_patch": 256, "pos_emb": "rope", "scale_jump": True}, 6_134_937),
        ({**CAUSAL, "pos_emb": "rope", "context": 2048}, 5_607_833),
    ],
)
def test_lab_config_counts_the_pytorch_parameters(model: dict[str, object], count: int) -> None:
    description = describe(lab_config({**TSFM_DEFAULTS, **model}, "Model 99", ""))
    assert description.errors == ()
    assert description.parameters == count


def test_slice_labels_read_the_configuration_name() -> None:
    assert slice_labels("electricity/15T/long", "Energy", 370) == {
        "step": "15T",
        "term": "long",
        "variates": "multivariate",
        "domain": "Energy",
    }
    assert slice_labels("m4_yearly/A/short", "Econ/Fin", 1)["step"] == "A"
    assert slice_labels("bizitobs_application/10S/short", "Web/CloudOps", 2)["step"] == "10S"


def test_slice_scores_use_only_the_configurations_of_each_slice() -> None:
    results = pd.DataFrame({
        "model": ["ref", "ref", "new", "new"],
        "dataset": ["a/H/short", "b/D/short", "a/H/short", "b/D/short"],
        "domain": ["Energy", "Sales", "Energy", "Sales"],
        "num_variates": [1, 3, 1, 3],
        "eval_metrics/MASE[0.5]": [2.0, 1.0, 1.0, 2.0],
        "eval_metrics/mean_weighted_sum_quantile_loss": [1.0, 4.0, 0.5, 1.0],
        "eval_metrics/MSIS": [2.0, 2.0, 1.0, 3.0],
    })
    scores = slice_scores(results, "ref").set_index(["key", "kind", "value"])
    assert scores.loc[("new", "step", "H"), "crps"] == pytest.approx(0.5)
    assert scores.loc[("new", "step", "D"), "msis"] == pytest.approx(1.5)
    assert scores.loc[("new", "variates", "multivariate"), "mase"] == pytest.approx(2.0)
    assert scores.loc[("new", "term", "short"), "configs"] == 2
