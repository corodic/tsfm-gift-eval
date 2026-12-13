import json
import threading
from collections.abc import Iterator
from http.client import HTTPConnection
from pathlib import Path

import pandas as pd
import pytest

from app.__main__ import Paths, Server, State
from app.state import (
    LIVE_SECONDS,
    RunLog,
    arch_name,
    build_state,
    downsample,
    gift_eval_board,
    gift_eval_slices,
    leaderboard,
    model_features,
    parse_run,
    run_details,
    training_notes,
)

LOG = "\n".join([
    json.dumps({"step": 1, "train_loss": 2.0, "lr": 1e-4}),
    "not json",
    json.dumps({"train_loss": 1.0}),
    json.dumps({"step": 2, "train_loss": 1.5, "val_loss": 1.7, "lr": 2e-4}),
    json.dumps({"step": 3, "train_loss": float("nan")}),
    json.dumps({"step": 4, "train_loss": 1.2, "val_loss": 1.4}),
])


def test_parse_run_skips_bad_lines_and_marks_live_runs() -> None:
    run = parse_run(RunLog(LOG, modified=1000.0), now=1000.0 + LIVE_SECONDS - 1)
    assert run["points"] == [(1, 2.0, None), (2, 1.5, 1.7), (4, 1.2, 1.4)]
    assert run["best_val_loss"] == 1.4
    assert run["last"] == {"step": 4, "train_loss": 1.2, "val_loss": 1.4, "lr": 2e-4}
    assert run["live"]
    assert not parse_run(RunLog(LOG, modified=1000.0), now=1000.0 + LIVE_SECONDS)["live"]
    assert parse_run(RunLog("not json\n", modified=0.0), now=0.0) is None


def test_downsample_averages_buckets_and_keeps_their_last_step() -> None:
    points = [(float(step), float(step), None) for step in range(10)]
    assert downsample(points, 5) == [
        (1.0, 0.5, None),
        (3.0, 2.5, None),
        (5.0, 4.5, None),
        (7.0, 6.5, None),
        (9.0, 8.5, None),
    ]
    assert downsample(points, 20) == points


def scores(model: str, factor: float) -> pd.DataFrame:
    return pd.DataFrame({
        "family": ["a", "b"],
        "model": [model, model],
        "freq": ["H", "D"],
        "mase": [1.0 * factor, 2.0 * factor],
        "smape": [0.1, 0.1],
        "abs_target": [10.0, 10.0],
        "failed": [False, False],
        **{f"ql_{level / 10:.1f}": [factor, factor] for level in range(1, 10)},
    })


def test_leaderboard_divides_by_seasonal_naive() -> None:
    rows = leaderboard(pd.concat([scores("seasonal_naive", 1.0), scores("encoder-s", 0.5)], ignore_index=True))
    by_model = {row["model"]: row for row in rows}
    assert by_model["encoder-s"]["mase"] == pytest.approx(0.5)
    assert by_model["encoder-s"]["wql"] == pytest.approx(0.5)
    assert by_model["encoder-s"]["groups"]["hourly"]["mase"] == pytest.approx(0.5)
    assert by_model["seasonal_naive"]["baseline"]
    assert not by_model["encoder-s"]["baseline"]
    assert leaderboard(scores("encoder-s", 0.5)) == []


def test_state_reports_a_config_that_is_not_json() -> None:
    state = build_state({"broken": "{"}, {}, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), now=0.0)
    entry = state["models"][0]
    assert entry["arch"]["graph"] is None
    assert "not valid JSON" in entry["arch"]["errors"][0]


def test_gift_eval_board_names_our_rows_after_their_config() -> None:
    table = pd.DataFrame({
        "key": ["Chronos-2", "ours/final_tricks", "Seasonal_Naive"],
        "label": ["Chronos-2", "Model 6 + inference tricks", "Seasonal naive"],
        "config": [None, "model-6", None],
        "inference": [None, "inference tricks", None],
        "ours": [False, True, False],
        "zero_shot": [False, True, False],
        "tokens": ["patch", "bin", None],
        "crps": [0.4854, 0.628, 1.0],
        "mase": [0.698, 0.913, 1.0],
    })
    rows = gift_eval_board(table, {"model-6": "Final model"})
    assert [row["label"] for row in rows] == ["Chronos-2", "Final model + inference tricks", "Seasonal naive"]
    assert (rows[1]["ours"], rows[1]["zero_shot"], rows[1]["tokens"]) == (True, True, "bin")
    assert rows[2]["tokens"] == ""


def test_gift_eval_slices_keep_the_display_order_and_the_counts() -> None:
    table = pd.DataFrame({
        "key": ["ours/final", "ours/final", "Chronos-2", "ours/final"],
        "kind": ["step", "step", "step", "variates"],
        "value": ["W", "H", "H", "univariate"],
        "crps": [0.7, 0.5, 0.4, 0.6],
        "mase": [0.9, 0.8, 0.7, 0.85],
        "msis": [1.1, 0.9, 0.8, float("inf")],
        "configs": [8, 31, 31, 54],
    })
    slices = gift_eval_slices(table)
    assert slices["kinds"]["step"] == ["H", "W"]
    assert slices["configs"]["step"] == {"W": 8, "H": 31}
    assert slices["scores"]["ours/final"]["variates"]["univariate"] == {"crps": 0.6, "mase": 0.85, "msis": None}
    assert gift_eval_slices(pd.DataFrame())["scores"] == {}


COPRIME = {
    "context_length": 2048,
    "patch_length": 16,
    "max_horizon": 512,
    "blocks": [
        {"type": "scaler", "method": "standard"},
        {"type": "patch_embed", "hidden": 1024, "coprime_patches": "7,25"},
        {"type": "future_tokens"},
        {"type": "freq_embed"},
        {"type": "calendar_embed"},
        {"type": "transformer", "layers": 6, "heads": 4, "rope": True},
        {"type": "step_head", "output": "quantile"},
    ],
}
CAUSAL_BINS = {
    "context_length": 1024,
    "blocks": [
        {"type": "scaler", "method": "causal", "jump": True},
        {"type": "bin_embed"},
        {"type": "transformer", "causal": True},
        {"type": "transformer", "layers": 2},
        {"type": "step_head", "output": "bins", "steps_per_token": 128},
    ],
}


def test_model_features_read_the_blocks_with_their_defaults() -> None:
    coprime = model_features(COPRIME, "")
    assert {key: coprime[key] for key in ("backbone", "input", "output", "patches", "coprime")} == {
        "backbone": "Encoder+Future",
        "input": "Patch",
        "output": "Q",
        "patches": "16 + 7/25 Coprime",
        "coprime": "7 + 25",
    }
    assert (coprime["context"], coprime["horizon"], coprime["d_model"]) == (2048, 512, 256)
    assert (coprime["rope"], coprime["freq"], coprime["calendar"], coprime["conv1d"]) == (True, True, True, False)
    assert "run" not in coprime
    causal = model_features(CAUSAL_BINS, "")
    assert [causal[key] for key in ("backbone", "input", "output", "patches")] == ["Causal", "Bins", "Bins", "32"]
    # Block defaults: 4 layers and 8 heads per transformer, no RoPE.
    assert (causal["layers"], causal["heads"], causal["rope"]) == (6, 8, False)
    assert causal["scaling"] == "causal + jump"
    assert model_features({"blocks": [{"type": "nope"}]}, "") is None
    assert model_features({}, "") is None


def test_training_notes_read_the_options_that_a_run_names() -> None:
    assert training_notes("Encoder-only patch transformer in the style of PatchTST.") == {}
    defaults = training_notes("Run p2_rope of Phase 2. The anchor with RoPE.")
    assert defaults == {"run": "p2_rope", "synth": None, "mixup": 0.2, "temperature": 0.5, "short_boost": False}
    assert training_notes("Run a of the session: 10 % synthetic data, 8,000 steps.")["synth"] == "10 % v1"
    assert training_notes("Run a of the session: 0 % synthetic data.")["synth"] is None
    assert training_notes("Run a of the overnight ablations. Block B: 30 % synthetic v2.")["synth"] == "30 % v2"
    assert training_notes("Run a of the overnight ablations. Block B: no TSMixup.")["mixup"] == 0.0
    assert training_notes("Run a of the overnight ablations. Block B: family temperature 0.25.")["temperature"] == 0.25
    assert training_notes("Run a of Phase 3. Model 30 twin + random context cropping (25%, 32..2048).")["short_boost"]


def test_run_details_read_the_shared_validation_and_the_point_loss() -> None:
    assert run_details("Encoder-only patch transformer in the style of PatchTST.") == {}
    plain = "Run ab_rope_freq of the overnight ablations. Block D: RoPE. 8,000 steps, best validation CRPS 0.5464."
    assert run_details(plain) == {"val_shared": None, "loss": None}
    revalidated = (
        "Run ab_temp025 of the overnight ablations. Block B: family temperature 0.25. 8,000 steps, best validation "
        "CRPS 0.5917 on the windows of the other runs (0.6504 on its own windows, as in the curve)."
    )
    assert run_details(revalidated)["val_shared"] == 0.5917
    assert run_details("Run patch_point_huber of the session: point out (Huber loss (delta 1)).")["loss"] == "Huber"


def test_arch_name_lists_the_architecture_modules_only() -> None:
    assert arch_name(model_features(COPRIME, "Run a of Phase 3. 10 % synthetic data.")) == (
        "Patch→Q + RoPE + Freq + Calendar + Multi-Tokenizer"
    )
    assert arch_name(model_features(CAUSAL_BINS, "")) == "Bins→Bins + Causal"
    robust = {**COPRIME, "blocks": [{"type": "scaler", "method": "robust"}, *COPRIME["blocks"][1:]]}
    assert arch_name(model_features(robust, "")).endswith("+ Multi-Tokenizer + Robust")


def test_the_configs_of_the_session_follow_the_naming_convention() -> None:
    for path in Path("model/configs").glob("model-*.json"):
        config = json.loads(path.read_text(encoding="utf-8"))
        features = model_features(config, config.get("description", ""))
        if features and "run" in features:
            assert config["name"] == f"M{path.stem.removeprefix('model-')} · {arch_name(features)}", path.name


def test_state_gives_each_model_its_features() -> None:
    state = build_state({"m": json.dumps(COPRIME)}, {}, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), now=0.0)
    assert state["models"][0]["features"]["patches"] == "16 + 7/25 Coprime"


@pytest.fixture
def server(tmp_path: Path) -> Iterator[Server]:
    server = Server(0, State(Paths(tmp_path, tmp_path, tmp_path, tmp_path)), tmp_path / "forecasts.json")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def get(server: Server, path: str, host: str | None = None) -> tuple[int, bytes]:
    connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    connection.request("GET", path, headers={"Host": host} if host else {})
    response = connection.getresponse()
    return response.status, response.read()


def test_forecasts_endpoint_serves_the_export_or_an_empty_object(server: Server) -> None:
    assert get(server, "/api/forecasts") == (200, b"{}")
    server.forecasts.write_text('{"series": []}')
    status, body = get(server, "/api/forecasts")
    assert (status, json.loads(body)) == (200, {"series": []})
    assert get(server, "/api/forecasts", host="attacker.example")[0] == 403
