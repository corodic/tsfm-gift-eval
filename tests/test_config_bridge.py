"""End-to-end tests: App JSON config creation -> PyTorch TSFM exact parity -> live CPU training."""

from __future__ import annotations

import json
import threading
from http.client import HTTPConnection
from pathlib import Path

import numpy as np

from app.__main__ import Paths, Server, State
from app.state import RunLog, parse_run
from model.arch import describe
from model.config_bridge import lab_json_to_model_config
from model.train import train_from_config
from model.tsfm import TSFM

CONFIGS = Path(__file__).parents[1] / "model" / "configs"


def test_every_model_json_matches_pytorch_parameter_count() -> None:
    paths = sorted(CONFIGS.glob("model-*.json"))
    assert len(paths) >= 30
    for path in paths:
        cfg = json.loads(path.read_text(encoding="utf-8"))
        desc = describe(cfg)
        assert not desc.errors, f"{path.name}: {desc.errors}"
        mcfg = lab_json_to_model_config(cfg)
        pt_model = TSFM(mcfg)
        pt_params = sum(p.numel() for p in pt_model.parameters())
        assert pt_params == desc.parameters, f"{path.name}: PyTorch {pt_params:,} != arch {desc.parameters:,}"


def _make_tiny_store(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    n_series, length = 12, 1600
    vals = np.cumsum(rng.normal(0.0, 0.2, size=(n_series, length)).astype(np.float32), axis=1)
    vals.reshape(-1).tofile(root / "values.f32")
    lengths = np.full(n_series, length, dtype=np.int64)
    np.savez(
        root / "index.npz",
        offset=np.arange(0, n_series * length, length, dtype=np.int64),
        length=lengths,
        dataset=np.zeros(n_series, dtype=np.int32),
        is_val=np.array([i >= 8 for i in range(n_series)], dtype=bool),
    )
    (root / "datasets.json").write_text(
        json.dumps([{"id": 0, "name": "tiny_hourly", "freq": "H", "family": "tiny"}]),
        encoding="utf-8",
    )


def test_app_save_config_and_launch_training_end_to_end(tmp_path: Path) -> None:
    configs_dir = tmp_path / "configs"
    runs_dir = tmp_path / "app_runs"
    results_dir = tmp_path / "results"
    tables_dir = tmp_path / "tables"
    for d in (configs_dir, runs_dir, results_dir, tables_dir):
        d.mkdir(parents=True, exist_ok=True)

    server = Server(0, State(Paths(configs_dir, runs_dir, results_dir, tables_dir)), tmp_path / "forecasts.json")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        tiny_cfg = {
            "name": "M99 · Patch→Q + RoPE",
            "context_length": 128,
            "patch_length": 16,
            "d_model": 32,
            "max_horizon": 64,
            "training": {
                "steps": 2,
                "batch_size": 4,
                "lr": 1e-3,
                "warmup": 1,
                "eval_every": 2,
                "val_batches": 1,
                "workers": 0,
                "crop_prob": 0.25,
                "horizon_weight": 0.5,
                "relative_floor": True,
            },
            "blocks": [
                {"type": "scaler", "method": "standard"},
                {"type": "patch_embed", "observed_mask": True, "hidden": 64},
                {"type": "future_tokens"},
                {
                    "type": "transformer",
                    "layers": 1,
                    "heads": 2,
                    "d_ff": 64,
                    "ffn": "gelu",
                    "causal": False,
                    "norm": "pre",
                    "norm_type": "rmsnorm",
                    "rope": True,
                },
                {"type": "step_head", "output": "quantile", "step_dim": 16, "bins": 512, "steps_per_token": 0},
            ],
        }
        conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        body = json.dumps({"id": "model-99", "config": tiny_cfg}).encode("utf-8")
        conn.request("POST", "/api/configs", body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        assert resp.status == 200
        saved = json.loads(resp.read())
        assert saved["id"] == "model-99"
        assert "uv run python -m model.train" in saved["command"]

        # Reject invalid ID (path traversal) and invalid config
        conn.request(
            "POST",
            "/api/configs",
            body=json.dumps({"id": "../evil", "config": tiny_cfg}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert conn.getresponse().status == 400
    finally:
        server.shutdown()
        server.server_close()

    # Launch training directly from the JSON file saved by the app (CPU, 2 steps)
    store_dir = tmp_path / "tiny_store"
    _make_tiny_store(store_dir)
    saved_json = configs_dir / "model-99.json"
    summary = train_from_config(
        saved_json,
        overrides={
            "data": str(store_dir),
            "out": str(tmp_path / "ckpts"),
            "app_runs": str(runs_dir),
            "workers": 0,
        },
        device="cpu",
        hard_exit=False,
    )
    assert summary["steps"] == 2
    assert summary["params"] == saved["parameters"]
    assert (tmp_path / "ckpts" / "model-99" / "best.pt").is_file()
    live_log = runs_dir / "model-99" / "train.jsonl"
    assert live_log.is_file()
    parsed = parse_run(RunLog(live_log.read_text(encoding="utf-8"), modified=100.0), now=105.0)
    assert parsed is not None
    assert parsed["steps"] == 2
    assert parsed["best_val_loss"] is not None
