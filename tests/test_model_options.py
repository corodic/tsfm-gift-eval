"""The options added for the overnight ablations: backbones, RoPE, frequency and calendar
embeddings, robust scaling, and loading the checkpoints of the earlier runs."""

import dataclasses
import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from model.tsfm import TSFM, ModelConfig, apply_rope, prefix_scale, robust_scale, rope_tables, scale
from preprocess.timefeat import N_CAL, calendar, freq_feature, seconds_per_step

BACKBONES = ["encoder_future", "causal_decoder", "patchtst_flatten"]


def small(**kw) -> TSFM:
    torch.manual_seed(0)
    base = dict(
        context=64,
        horizon=16,
        patch=8,
        d_model=32,
        n_layers=2,
        n_heads=2,
        d_ff=64,
        step_dim=8,
        n_bins=64,
        bin_emb=8,
        out_patch=12,  # not a multiple of the patch: the decoder rolls out unevenly
        flatten_dim=4,
    )
    return TSFM(ModelConfig(**{**base, **kw}))


def time_rows(b: int, freq: str = "h", start: str = "2024-03-04 05:06") -> torch.Tensor:
    step = seconds_per_step(freq)
    return torch.tensor([[freq_feature(step), pd.Timestamp(start).timestamp(), step]] * b)


@pytest.mark.parametrize(
    "backbone,inp,out", list(itertools.product(BACKBONES, ["patch", "bins"], ["quantile", "bins"]))
)
def test_every_backbone_trains_and_forecasts(backbone, inp, out):
    model = small(backbone=backbone, input=inp, output=out, use_freq_emb=True, pos_emb="rope")
    ctx = torch.randn(4, 64)
    ctx[0, :40] = float("nan")  # short series, left-padded
    ctx[1, 10:12] = float("nan")
    fut = torch.randn(4, 16)
    fut[2, 5:] = float("nan")
    loss = model.loss(ctx, fut, time_rows(4))
    assert math.isfinite(loss.item())
    loss.backward()
    fc = model.forecast(torch.randn(3, 30), horizon=40, time=time_rows(3))
    assert fc.shape == (3, 9, 40) and torch.isfinite(fc).all()
    assert (fc.diff(dim=1) >= -1e-5).all()


def test_causal_decoder_tokens_do_not_see_later_steps():
    model = small(backbone="causal_decoder").eval()
    ctx = torch.randn(2, 64).cumsum(1) + 5
    later = ctx.clone()
    later[:, 40:] = later[:, 40:] * 7 + 100  # patches 5, 6 and 7 change
    h1, loc1, sc1, _ = model.encode(ctx)
    h2, loc2, sc2, _ = model.encode(later)
    assert torch.allclose(h1[:, :5], h2[:, :5], atol=1e-5)
    assert torch.allclose(loc1[:, :5], loc2[:, :5]) and torch.allclose(sc1[:, :5], sc2[:, :5])
    assert not torch.allclose(h1[:, 5:], h2[:, 5:])


def test_prefix_scale_ends_with_the_scale_of_the_whole_context():
    ctx = torch.randn(3, 64) * 4 + 10
    ctx[0, :20] = float("nan")
    loc, sc = prefix_scale(ctx, 8)
    full_loc, full_sc = scale(ctx)
    assert loc.shape == (3, 8, 1)
    assert torch.allclose(loc[:, -1], full_loc, atol=1e-4)
    assert torch.allclose(sc[:, -1], full_sc, atol=1e-4)


def test_causal_loss_covers_every_position_or_a_sample():
    model = small(backbone="causal_decoder", causal_positions=3)
    loss = model.loss(torch.randn(2, 64), torch.randn(2, 16))
    assert math.isfinite(loss.item())


def test_rope_keeps_norms_and_depends_on_relative_position():
    cos, sin = rope_tables(16, 8, torch.device("cpu"))
    q, k = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)
    qs, ks = q.expand(1, 16, 1, 8), k.expand(1, 16, 1, 8)
    rq, rk = apply_rope(qs, cos, sin), apply_rope(ks, cos, sin)
    assert torch.allclose(rq.norm(dim=-1), qs.norm(dim=-1), atol=1e-5)
    near = (rq[0, 2, 0] * rk[0, 5, 0]).sum()
    far = (rq[0, 9, 0] * rk[0, 12, 0]).sum()
    assert torch.allclose(near, far, atol=1e-5)


def test_frequency_embedding_uses_the_unknown_token():
    model = small(use_freq_emb=True).eval()
    ctx = torch.randn(1, 64)
    known, _, _ = model(ctx, time_rows(1, "h"))
    other, _, _ = model(ctx, time_rows(1, "D"))
    unknown, _, _ = model(ctx, torch.tensor([[math.nan, math.nan, math.nan]]))
    assert not torch.allclose(known, other)
    assert not torch.allclose(known, unknown)
    model.train()
    model.cfg.freq_dropout = 1.0
    dropped, _, _ = model(ctx, time_rows(1, "h"))
    assert torch.allclose(dropped, unknown, atol=1e-6)


def test_frequency_outside_training_is_unknown():
    assert math.isnan(freq_feature(seconds_per_step("10s")))
    assert math.isclose(freq_feature(seconds_per_step("H")), math.log(3600))
    assert math.isclose(seconds_per_step("W-SUN"), 7 * 86400)


def test_calendar_features_and_their_validity():
    start = np.array([pd.Timestamp("2024-03-04 05:06").timestamp(), math.nan, -2.2e9])
    feats = calendar(start, np.array([3600.0, 3600.0, 3600.0]), 5, 8)
    assert feats.shape == (3, 5, N_CAL)
    assert (feats[0, :, -1] == 1).all()  # valid bit
    assert (feats[1:] == 0).all()  # no start, and a placeholder year (1900)
    hours = np.arctan2(feats[0, :, 1], feats[0, :, 6]) % (2 * np.pi) / (2 * np.pi) * 24
    assert np.allclose(hours, [5, 13, 21, 5, 13])  # patches of 8 hours from 05:06
    model = small(use_calendar_emb=True).eval()
    ctx = torch.randn(1, 64)
    a, _, _ = model(ctx, time_rows(1, start="2024-03-04 05:06"))
    b, _, _ = model(ctx, time_rows(1, start="2024-07-14 17:00"))
    assert not torch.allclose(a, b)


def test_robust_scale_resists_spikes_and_falls_back_on_flat_series():
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0, 1000.0], [0.0, 0.0, 0.0, 0.0, 5.0], [3.0] * 5])
    loc, sc = robust_scale(x)
    assert loc[0, 0] == 3.0 and sc[0, 0] < 3  # the spike moves neither
    assert loc[1, 0] == 0.0 and math.isclose(sc[1, 0].item(), scale(x[1:2])[1].item())
    assert sc[2, 0] == 1.0
    model = small(scaling="robust")
    assert math.isfinite(model.loss(torch.randn(2, 64), torch.randn(2, 16)).item())


def test_a_checkpoint_without_the_new_fields_loads(tmp_path):
    model = small(input="bins", output="bins").eval()
    ck = {
        "config": {
            k: v
            for k, v in dataclasses.asdict(model.cfg).items()
            if k in ModelConfig.__dataclass_fields__ and k not in NEW_FIELDS
        },
        "state": model.state_dict(),
    }
    torch.save(ck, tmp_path / "old.pt")
    loaded = TSFM.load(str(tmp_path / "old.pt"))
    ctx = torch.randn(2, 64)
    assert torch.allclose(loaded.forecast(ctx, 20), model.forecast(ctx, 20))


NEW_FIELDS = {
    "backbone",
    "pos_emb",
    "use_freq_emb",
    "use_calendar_emb",
    "scaling",
    "out_patch",
    "causal_positions",
    "flatten_dim",
    "freq_dropout",
    "calendar_dropout",
    "conv_channels",
    "conv_kernel",
    "multipatch",
    "freq_interpolate",
    "calendar_min_year",
    "scale_jump",
    "relative_floor",
}


@pytest.mark.skipif(not Path("runs/final/best.pt").exists(), reason="needs the final checkpoint")
def test_the_final_checkpoint_still_forecasts():
    model = TSFM.load("runs/final/best.pt")
    fc = model.forecast(torch.randn(2, 500).cumsum(1), 300)
    assert fc.shape == (2, 9, 300) and torch.isfinite(fc).all()
