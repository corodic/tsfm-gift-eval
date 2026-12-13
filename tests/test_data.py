import json

import numpy as np
import pytest
import torch

from preprocess.data import Store, WindowConfig, WindowSampler
from preprocess.synth import kernel_synth, tsmixup


@pytest.fixture
def store(tmp_path):
    """Two sub-datasets: 'a' has 4 long series, 'b' has 1 short one (val) and 1 long one."""
    rng = np.random.default_rng(0)
    series = [rng.normal(size=300) for _ in range(4)] + [rng.normal(size=20), np.arange(500.0)]
    series[1][50:60] = np.nan
    values = np.concatenate(series).astype(np.float32)
    values.tofile(tmp_path / "values.f32")
    lengths = np.array([len(s) for s in series])
    np.savez(
        tmp_path / "index.npz",
        offset=np.r_[0, np.cumsum(lengths)[:-1]],
        length=lengths,
        dataset=np.array([0, 0, 0, 0, 1, 1], np.int32),
        is_val=np.array([0, 0, 0, 0, 1, 0], bool),
    )
    (tmp_path / "datasets.json").write_text(
        json.dumps([{"id": 0, "name": "a"}, {"id": 1, "name": "b"}])
    )
    return Store.open(tmp_path)


def test_batches_have_padded_windows_with_observed_context(store):
    cfg = WindowConfig(context=64, horizon=16, mixup_prob=0.3)
    ctx, fut, _ = WindowSampler(store, "train", cfg, None, np.random.default_rng(1)).batch(64)
    assert ctx.shape == (64, 64) and fut.shape == (64, 16)
    assert (torch.isfinite(ctx).sum(1) >= 1).all()
    assert (torch.isfinite(fut).sum(1) >= 1).all()


def test_val_split_only_draws_val_series(store):
    cfg = WindowConfig(context=64, horizon=16, mixup_prob=0.0)
    ctx, fut, _ = WindowSampler(store, "val", cfg, None, np.random.default_rng(2)).batch(32)
    # The only val series has 20 steps, so at most 20 steps are observed in a window.
    assert (torch.isfinite(ctx).sum(1) + torch.isfinite(fut).sum(1) <= 20).all()


def test_synthetic_share_follows_the_config(store):
    synth = np.full((10, 100), 1e6, np.float32)  # easy to recognise
    cfg = WindowConfig(context=64, horizon=16, synth_prob=0.5, mixup_prob=0.0)
    ctx, _, _ = WindowSampler(store, "train", cfg, synth, np.random.default_rng(3)).batch(400)
    share = (torch.nan_to_num(ctx).abs().amax(1) > 1e5).float().mean().item()
    assert 0.4 < share < 0.6


def test_kernel_synth_gives_finite_varied_series():
    rng = np.random.default_rng(0)
    ys = np.stack([kernel_synth(256, rng) for _ in range(8)])
    assert np.isfinite(ys).all() and (ys.std(1) > 0).all()


def test_tsmixup_keeps_steps_that_any_window_observes():
    w = np.array([[1.0, np.nan, np.nan], [2.0, 4.0, np.nan]], np.float32)
    out = tsmixup(w, np.random.default_rng(0))
    assert np.isfinite(out[:2]).all() and np.isnan(out[2])


def test_yearly_splits_of_one_source_share_one_weight(tmp_path):
    names = ["era5_2000", "era5_2001", "era5_2002", "m4"]
    values = np.zeros(400, np.float32)
    values.tofile(tmp_path / "values.f32")
    np.savez(
        tmp_path / "index.npz",
        offset=np.arange(4) * 100,
        length=np.full(4, 100),
        dataset=np.arange(4, dtype=np.int32),
        is_val=np.zeros(4, bool),
    )
    (tmp_path / "datasets.json").write_text(json.dumps([{"name": n} for n in names]))
    sampler = WindowSampler(
        Store.open(tmp_path),
        "train",
        WindowConfig(context=32, horizon=8),
        None,
        np.random.default_rng(0),
    )
    # era5 has 3x the points of m4, so with temperature 0.5 it gets sqrt(3) times the weight.
    assert np.isclose(sampler.ds_p[:3].sum() / sampler.ds_p[3], np.sqrt(3))


def test_time_rows_follow_the_source_of_each_window(tmp_path):
    """Real windows carry their frequency and start; synthetic and TSMixup windows carry none."""
    values = np.arange(1000, dtype=np.float32)
    values.tofile(tmp_path / "values.f32")
    np.savez(
        tmp_path / "index.npz",
        offset=np.array([0, 500]),
        length=np.array([500, 500]),
        dataset=np.array([0, 0], np.int32),
        is_val=np.zeros(2, bool),
    )
    (tmp_path / "datasets.json").write_text(json.dumps([{"name": "a", "freq": "H"}]))
    ts = tmp_path / "ts"
    ts.mkdir()
    np.save(ts / "start.npy", np.array([1.7e9, 1.8e9]))
    store = Store.open(tmp_path, ts)
    cfg = WindowConfig(context=64, horizon=16, synth_prob=0.0, mixup_prob=0.0)
    ctx, _, time = WindowSampler(store, "train", cfg, None, np.random.default_rng(0)).batch(50)
    assert time.dtype == torch.float64 and time.shape == (50, 3)
    assert np.allclose(time[:, 0], np.log(3600)) and (time[:, 2] == 3600).all()
    # The value of a step is its index in values.f32: the last context step tells the series
    # and, 63 steps before it, the index of the first step of the window (negative if padded).
    last = torch.nan_to_num(ctx, nan=-1).amax(1).double()
    series = (last >= 500).double()
    expected = 1.7e9 + series * 1e8 + (last - 63 - series * 500) * 3600
    assert torch.allclose(time[:, 1], expected)
    synth = np.zeros((4, 200), np.float32)
    mixed = WindowConfig(context=64, horizon=16, synth_prob=0.5, mixup_prob=1.0)
    _, _, time = WindowSampler(store, "train", mixed, synth, np.random.default_rng(1)).batch(40)
    assert torch.isnan(time).all()
