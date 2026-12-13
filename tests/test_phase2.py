"""Phase 2 options: the Conv1d stem, the multi-patch model and its bucket batches, the fixed
validation windows for any context, and the time options (interpolated frequency, history)."""

import json
import math

import numpy as np
import pandas as pd
import pytest
import torch

from model.train import fixed_val_batches
from model.tsfm import TSFM, ModelConfig
from preprocess.data import BucketSampler, Store, WindowConfig, WindowSampler
from preprocess.timefeat import MULTIPATCH, calendar, multipatch_bucket, seconds_per_step

SMALL = dict(d_model=32, n_layers=2, n_heads=2, d_ff=64, step_dim=8)


def small(**kw) -> TSFM:
    torch.manual_seed(0)
    return TSFM(ModelConfig(**{"context": 64, "horizon": 16, "patch": 8, **SMALL, **kw}))


def multipatch() -> TSFM:
    torch.manual_seed(0)
    return TSFM(ModelConfig(patch=32, context=2048, horizon=512, multipatch=True, **SMALL))


def rows(freq: str | None, b: int) -> torch.Tensor:
    step = seconds_per_step(freq)
    return torch.tensor([[math.nan, 1.7e9, step]] * b, dtype=torch.float64)


def n_params(model: TSFM) -> int:
    return sum(p.numel() for p in model.parameters())


# ---------- Conv1d stem ----------


def test_conv_stem_adds_its_layers_and_a_wider_patch_embedding():
    k, channels, p, d_ff, d = 7, 2, 8, 64, 32
    conv = (2 * 16 * k + 16) + (16 * channels + channels)
    assert n_params(small(conv_channels=channels)) - n_params(small()) == conv + channels * p * (
        d_ff + d
    )


def test_conv_features_are_zero_on_missing_steps():
    model = small(conv_channels=2).eval()
    values = torch.randn(3, 64)
    ok = torch.rand(3, 64) > 0.3
    feats = model.conv_features(torch.where(ok, values, 0.0), ok)
    per_step = feats.view(3, 8, 2, 8).transpose(1, 2).reshape(3, 2, 64)
    assert (per_step[~ok[:, None, :].expand(-1, 2, -1)] == 0).all()
    ctx = torch.where(ok, values, float("nan"))
    loss = model.train().loss(ctx, torch.randn(3, 16))
    assert math.isfinite(loss.item())
    loss.backward()
    assert model.conv_stem[0].weight.grad.abs().sum() > 0


def test_conv_stem_keeps_the_causal_decoder_causal():
    model = small(backbone="causal_decoder", out_patch=12, conv_channels=2).eval()
    ctx = torch.randn(2, 64).cumsum(1) + 5
    later = ctx.clone()
    later[:, 40:] = later[:, 40:] * 7 + 100  # patches 5, 6 and 7 change
    h1, _, _, _ = model.encode(ctx)
    h2, _, _, _ = model.encode(later)
    assert torch.allclose(h1[:, :5], h2[:, :5], atol=1e-5)


# ---------- multi-patch ----------


@pytest.mark.parametrize(
    "freq,bucket",
    [("10s", 2), ("4s", 2), ("T", 2), ("5T", 2), ("15T", 2), ("10T", 1), ("30T", 1), ("H", 1),
     ("6H", 1), ("D", 0), ("W-SUN", 0), ("M", 0), ("Q-DEC", 0), ("A-DEC", 0), (None, 1)],
)  # fmt: skip
def test_buckets_follow_the_step_length(freq, bucket):
    assert multipatch_bucket(seconds_per_step(freq)) == bucket


def test_every_bucket_has_64_context_and_16_future_tokens():
    assert all(c // p == 64 and h // p == 16 for p, c, h in MULTIPATCH)


def test_multipatch_trains_every_bucket_through_one_transformer():
    model = multipatch()
    names = {
        n.split(".")[0] + "." + n.split(".")[1]
        for n, _ in model.named_parameters()
        if "_by" in n or "embeds" in n
    }
    assert names == {f"{m}.{p}" for m in ("embeds", "to_steps_by") for p, _, _ in MULTIPATCH}
    for p, c, h in MULTIPATCH:
        ctx = torch.randn(2, c)
        ctx[0, : c // 2] = float("nan")
        loss = model.loss(ctx, torch.randn(2, h), rows("H", 2))
        assert math.isfinite(loss.item())
        model.zero_grad()
        loss.backward()
        grads = {
            n for n, w in model.named_parameters() if w.grad is not None and w.grad.abs().sum() > 0
        }
        assert f"embeds.{p}.hidden.weight" in grads and "blocks.0.qkv.weight" in grads
        assert not any(n.startswith("embeds.") and f".{p}." not in n for n in grads)


def test_multipatch_forecast_routes_each_row_to_its_bucket():
    model = multipatch().eval()
    ctx = torch.randn(6, 2048).cumsum(1)
    time = torch.cat([rows("D", 2), rows("H", 2), rows("10s", 2)])
    fc = model.forecast(ctx, 200, time)
    assert fc.shape == (6, 9, 200) and torch.isfinite(fc).all()
    for bucket, sl in ((0, slice(0, 2)), (1, slice(2, 4)), (2, slice(4, 6))):
        alone = model.rollout(ctx[sl], 200, None, bucket)
        assert torch.allclose(fc[sl], alone, atol=1e-4)
    # The daily rows read only their last 512 steps.
    older = ctx.clone()
    older[:, :1536] += 50.0
    assert torch.allclose(model.forecast(older, 200, time)[:2], fc[:2], atol=1e-4)
    assert not torch.allclose(model.forecast(older, 200, time)[2:], fc[2:], atol=1e-4)


# ---------- bucket batches ----------


@pytest.fixture
def three_freq_store(tmp_path):
    """Sub-datasets 'daily', 'hourly' and 'five_min', each with 3 series of 3000 steps."""
    values = np.random.default_rng(0).normal(size=9 * 3000).astype(np.float32)
    values.tofile(tmp_path / "values.f32")
    np.savez(
        tmp_path / "index.npz",
        offset=np.arange(9) * 3000,
        length=np.full(9, 3000),
        dataset=np.repeat(np.arange(3, dtype=np.int32), 3),
        is_val=np.tile(np.array([0, 0, 1], bool), 3),
    )
    meta = [
        {"name": "daily", "freq": "D"},
        {"name": "hourly", "freq": "H"},
        {"name": "five_min", "freq": "5T"},
    ]
    (tmp_path / "datasets.json").write_text(json.dumps(meta))
    ts = tmp_path / "ts"
    ts.mkdir()
    np.save(ts / "start.npy", np.r_[0.0, np.full(8, 1.7e9)])
    return tmp_path


def test_a_bucket_batch_has_one_step_length_and_the_shape_of_its_bucket(three_freq_store):
    store = Store.open(three_freq_store)
    sampler = BucketSampler(
        store, "train", WindowConfig(mixup_prob=0.3), None, np.random.default_rng(0)
    )
    seen = []
    for _ in range(60):
        ctx, fut, time = sampler.batch(8)
        bucket = MULTIPATCH.index(next(g for g in MULTIPATCH if g[1] == ctx.shape[1]))
        assert fut.shape[1] == MULTIPATCH[bucket][2]
        steps = time[:, 2][torch.isfinite(time[:, 2])]
        assert all(multipatch_bucket(float(s)) == bucket for s in steps)
        seen.append(bucket)
    # Three sub-datasets of equal size: each bucket gets about a third of the batches.
    assert set(seen) == {0, 1, 2} and max(np.bincount(seen)) < 35


def test_a_placeholder_start_has_no_calendar(three_freq_store):
    store = Store.open(three_freq_store, three_freq_store / "ts")
    assert math.isnan(store.start[0]) and store.start[1] == 1.7e9


# ---------- fixed validation windows ----------


def test_validation_windows_match_the_earlier_batches_and_extend_back(three_freq_store):
    root = str(three_freq_store)
    ts = str(three_freq_store / "ts")
    old_cfg = WindowConfig(context=1024, horizon=256, synth_prob=0.0, mixup_prob=0.0, ts_root=ts)
    old = WindowSampler(Store.open(root, ts), "val", old_cfg, None, np.random.default_rng(1234))
    expected = [old.batch(16) for _ in range(2)]
    same = fixed_val_batches(root, WindowConfig(ts_root=ts), 2, 16)
    for (c1, f1, t1), (c2, f2, t2) in zip(expected, same, strict=True):
        assert torch.equal(c1.nan_to_num(-9), c2.nan_to_num(-9)) and torch.equal(
            f1.nan_to_num(-9), f2.nan_to_num(-9)
        )
        assert torch.equal(t1.nan_to_num(-9), t2.nan_to_num(-9))
    longer = fixed_val_batches(root, WindowConfig(context=2048, horizon=512, ts_root=ts), 2, 16)
    for (c1, f1, t1), (c2, f2, t2) in zip(expected, longer, strict=True):
        assert c2.shape[1] == 2048 and f2.shape[1] == 512  # validate() scores 256 and 512 steps
        assert torch.equal(c1.nan_to_num(-9), c2[:, -1024:].nan_to_num(-9))
        assert torch.equal(f1.nan_to_num(-9), f2[:, :256].nan_to_num(-9))
        shift = (t1[:, 1] - t2[:, 1]) / t1[:, 2]  # the window starts 1024 steps earlier
        known = torch.isfinite(shift)
        assert known.any() and torch.allclose(shift[known], torch.full_like(shift[known], 1024.0))


def test_robust_scale_of_a_context_with_no_observed_step_is_finite():
    from model.tsfm import robust_scale

    context = torch.full((2, 8), float("nan"))
    context[1, :3] = torch.tensor([1.0, 2.0, 5.0])
    loc, sc = robust_scale(context)
    assert loc[:, 0].tolist() == [0.0, 2.0] and torch.isfinite(sc).all()
    forecast = small(scaling="robust").eval().forecast(torch.full((1, 64), float("nan")), 20)
    assert torch.isfinite(forecast).all()


# ---------- time options ----------


def test_historical_starts_count_only_with_the_history_option():
    start = np.array(
        [pd.Timestamp("1900-01-01").timestamp(), pd.Timestamp("2020-01-01").timestamp()]
    )
    step = np.full(2, 86400.0)
    assert calendar(start, step, 2, 8)[:, 0, -1].tolist() == [0.0, 1.0]
    assert calendar(start, step, 2, 8, min_year=1850)[:, 0, -1].tolist() == [1.0, 1.0]
    model = small(use_calendar_emb=True, calendar_min_year=1850).eval()
    time = torch.tensor([[math.nan, start[0], 86400.0]], dtype=torch.float64)
    assert model.time_embedding(time, 1, 10, torch.device("cpu")).abs().sum() > 0


def test_interpolated_frequency_gives_10s_its_own_embedding():
    ten_s = torch.tensor([[math.nan, math.nan, 10.0]], dtype=torch.float64)
    plain = small(use_freq_emb=True).eval()
    emb = plain.time_embedding(ten_s, 1, 1, torch.device("cpu"))
    assert torch.allclose(emb[0, 0], plain.freq_unknown)
    interp = small(use_freq_emb=True, freq_interpolate=True).eval()
    emb = interp.time_embedding(ten_s, 1, 1, torch.device("cpu"))
    assert not torch.allclose(emb[0, 0], interp.freq_unknown)
    unknown = torch.tensor([[math.nan, math.nan, math.nan]], dtype=torch.float64)
    assert torch.allclose(
        interp.time_embedding(unknown, 1, 1, torch.device("cpu"))[0, 0], interp.freq_unknown
    )


# ---------- scale jump, validation over 512 steps, Q-Path, ensemble ----------


def test_scale_jump_keeps_the_causal_decoder_causal():
    model = small(backbone="causal_decoder", out_patch=12, scale_jump=True).eval()
    assert n_params(model) - n_params(small(backbone="causal_decoder", out_patch=12)) == 2 * 32 + 32
    ctx = torch.randn(2, 64).cumsum(1) + 5
    later = ctx.clone()
    later[:, 40:] = later[:, 40:] * 7 + 100
    h1, _, _, _ = model.encode(ctx)
    h2, _, _, _ = model.encode(later)
    assert torch.allclose(h1[:, :5], h2[:, :5], atol=1e-5)
    assert math.isfinite(model.train().loss(ctx, torch.randn(2, 16)).item())


def test_validation_scores_the_first_256_steps_and_the_whole_horizon(three_freq_store):
    from model.train import validate

    root, ts = str(three_freq_store), str(three_freq_store / "ts")
    model = multipatch()
    short = validate(
        model,
        fixed_val_batches(root, WindowConfig(context=2048, horizon=256, ts_root=ts), 1, 8),
        "cpu",
    )
    both = validate(
        model,
        fixed_val_batches(root, WindowConfig(context=2048, horizon=512, ts_root=ts), 1, 8),
        "cpu",
    )
    assert set(short) == {"val_crps", "val_mae"} and set(both) == {
        "val_crps",
        "val_mae",
        "val_crps_512",
    }
    assert math.isclose(short["val_crps"], both["val_crps"], rel_tol=1e-5)


def test_qpath_keeps_the_first_pass_and_pools_the_paths():
    from eval.gifteval import forecast_qpath

    model = small().eval()  # 16 steps per pass
    ctx = torch.randn(4, 64).cumsum(1)
    plain = model.forecast(ctx, 40)
    paths = forecast_qpath(model, ctx, 40, None, 5)
    assert paths.shape == plain.shape and torch.isfinite(paths).all()
    assert torch.allclose(paths[..., :16], plain[..., :16])
    assert torch.allclose(forecast_qpath(model, ctx, 16, None, 5), model.forecast(ctx, 16))
    assert (paths.diff(dim=1) >= -1e-5).all()
    assert not torch.allclose(paths[..., 16:], plain[..., 16:])  # later passes pool the paths


def test_an_ensemble_is_the_mean_of_the_two_forecasts():
    from eval.gifteval import TSFMPredictor

    first, second = small().eval(), small(input="bins", output="bins", n_bins=64, bin_emb=8).eval()
    entries = [{"target": np.random.default_rng(i).normal(size=80).cumsum()} for i in range(3)]
    alone = [TSFMPredictor(m, 20, "cpu")._batch(entries) for m in (first, second)]
    both = TSFMPredictor(first, 20, "cpu", partner=second)._batch(entries)
    assert np.allclose(both, 0.5 * (alone[0] + alone[1]), atol=1e-5)


def test_an_ensemble_reads_the_context_length_of_each_model():
    from eval.gifteval import TSFMPredictor

    long = small().eval()  # 64 steps
    short = small(context=32, use_freq_emb=True, use_calendar_emb=True).eval()
    start = pd.Period("2020-01-01 00:00", freq="h")
    entries = [
        {"target": np.random.default_rng(i).normal(size=80).cumsum(), "start": start}
        for i in range(3)
    ]
    alone = [TSFMPredictor(m, 20, "cpu", freq="h")._batch(entries) for m in (long, short)]
    both = TSFMPredictor(long, 20, "cpu", freq="h", partner=short)._batch(entries)
    assert np.allclose(both, 0.5 * (alone[0] + alone[1]), atol=1e-5)


# ---------- flat contexts (all zeros) in the causal decoder ----------


@pytest.mark.parametrize("scale_jump", [False, True])
def test_a_flat_context_forecasts_its_level_at_every_pass(scale_jump):
    from eval.gifteval import forecast_qpath

    model = small(backbone="causal_decoder", out_patch=12, scale_jump=scale_jump).eval()
    ctx = torch.zeros(4, 64)  # all zeros, all 5, no observed step, zeros with gaps
    ctx[1] = 5.0
    ctx[2] = math.nan
    ctx[3, ::3] = math.nan
    level = torch.tensor([0.0, 5.0, 0.0, 0.0])[:, None, None]
    for fc in (model.forecast(ctx, 50), forecast_qpath(model, ctx, 50, None, 5)):  # 5 passes
        assert torch.equal(fc, level.expand(4, 9, 50))
    spread = model.forecast(torch.randn(1, 64), 50)
    assert (spread[:, -1] > spread[:, 0]).all()  # a context with a scale keeps its quantiles


def test_a_zero_prefix_leaks_no_unit_into_the_scale_jump_or_the_loss():
    model = small(backbone="causal_decoder", out_patch=12, scale_jump=True).eval()
    ctx = torch.randn(2, 64).cumsum(1) + 3
    ctx[:, :20] = 0.0  # two flat patches, then the series starts
    fut = torch.randn(2, 16).cumsum(1) + 3
    h1, _, _, _ = model.encode(ctx)
    h2, _, _, _ = model.encode(ctx * 1000)
    assert torch.allclose(h1, h2, atol=1e-4)
    assert torch.isclose(model.loss(ctx, fut), model.loss(ctx * 1000, fut * 1000), rtol=1e-4)


# ---------- series in tiny units (cmip6, era5) ----------


@pytest.mark.parametrize(
    "kw", [{}, {"scaling": "robust"}, {"backbone": "causal_decoder", "out_patch": 12}]
)
def test_the_relative_floor_keeps_the_scale_of_a_series_in_tiny_units(kw):
    """A std under 1e-6 made the default floor give the scale of a flat context (cmip6_1960 in
    the multipatch validation: forecasts about 1e4 times too wide). The default stays as it was
    for the earlier checkpoints."""
    ctx = torch.randn(2, 64).cumsum(1) + 30
    for relative in (False, True):
        model = small(relative_floor=relative, **kw).eval()
        unit, tiny = model.forecast(ctx, 16), model.forecast(ctx * 1e-7, 16)
        assert torch.allclose(tiny, unit * 1e-7, rtol=1e-3, atol=0) == relative


# ---------- coprime multi-scale patch tokenizer ----------


def test_coprime_windows_right_align_for_shorter_and_longer_widths():
    vals = torch.arange(32, dtype=torch.float32)[None]
    ok = torch.ones_like(vals, dtype=torch.bool)
    short = TSFM.coprime_windows(vals, ok, q=5, p=8)
    assert short.shape == (1, 4, 10)
    assert short[0, 0, :5].tolist() == [3.0, 4.0, 5.0, 6.0, 7.0]
    assert short[0, 3, :5].tolist() == [27.0, 28.0, 29.0, 30.0, 31.0]
    assert short[0, :, 5:].eq(1.0).all()
    wide = TSFM.coprime_windows(vals, ok, q=13, p=8)
    assert wide.shape == (1, 4, 26)
    assert wide[0, 0, :13].tolist() == [0.0] * 5 + list(range(8))
    assert wide[0, 0, 13:].tolist() == [0.0] * 5 + [1.0] * 8
    assert wide[0, 1, :13].tolist() == list(range(3, 16))
    assert wide[0, 1, 13:].eq(1.0).all()


def test_coprime_patches_train_forecast_and_stay_causal():
    model = small(patch=8, coprime_patches=(5, 13)).train()
    ctx = torch.randn(3, 64)
    fut = torch.randn(3, 16)
    loss = model.loss(ctx, fut)
    assert math.isfinite(loss.item())
    loss.backward()
    assert all(p.grad is not None for p in model.coprime_embeds.parameters())
    assert all(p.grad is not None for p in model.coprime_fuse.parameters())
    fc = model.eval().forecast(ctx, 30)
    assert fc.shape == (3, 9, 30) and torch.isfinite(fc).all()
    causal = small(backbone="causal_decoder", out_patch=12, patch=8, coprime_patches=(5, 13)).eval()
    later = ctx.clone()
    later[:, 40:] = later[:, 40:] * 5 + 50
    h1, _, _, _ = causal.encode(ctx)
    h2, _, _, _ = causal.encode(later)
    assert torch.allclose(h1[:, :5], h2[:, :5], atol=1e-5)


def test_random_context_cropping_and_horizon_weight(three_freq_store):
    store = Store.open(str(three_freq_store), str(three_freq_store / "ts"))
    cfg = WindowConfig(
        context=256, horizon=64, synth_prob=0.0, mixup_prob=0.0, crop_prob=1.0, crop_min=32
    )
    sampler = WindowSampler(store, "train", cfg, None, np.random.default_rng(7))
    ctx, fut, _ = sampler.batch(32)
    lens = torch.isfinite(ctx).sum(1)
    assert (lens >= 1).all() and (lens < 256).any()
    model = small(context=64, horizon=32, horizon_weight=0.5).train()
    loss = model.loss(torch.randn(4, 64), torch.randn(4, 32))
    assert math.isfinite(loss.item())
    loss.backward()
