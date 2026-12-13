import itertools
import math

import pytest
import torch

from model.tsfm import TSFM, ModelConfig, pinball, scale

VARIANTS = list(itertools.product(["patch", "bins"], ["point", "quantile", "bins"]))


def small(inp: str, out: str) -> TSFM:
    torch.manual_seed(0)
    return TSFM(
        ModelConfig(
            context=64,
            horizon=16,
            patch=8,
            d_model=32,
            n_layers=2,
            n_heads=2,
            d_ff=64,
            step_dim=16,
            input=inp,
            output=out,
            n_bins=64,
            bin_emb=8,
        )
    )


def test_scale_ignores_missing_steps():
    x = torch.tensor([[1.0, 3.0, float("nan")], [5.0, 5.0, 5.0]])
    loc, sc = scale(x)
    assert torch.allclose(loc[:, 0], torch.tensor([2.0, 5.0]))
    assert torch.allclose(sc[:, 0], torch.tensor([1.0, 1.0]))  # constant series gets scale 1


def test_pinball_is_zero_at_the_target_and_asymmetric():
    q = torch.tensor([0.1, 0.9])
    assert pinball(torch.tensor([[2.0, 2.0]]), torch.tensor([2.0]), q).abs().sum() == 0
    under = pinball(torch.tensor([[1.0, 1.0]]), torch.tensor([2.0]), q)
    assert torch.allclose(under, torch.tensor([[0.1, 0.9]]))


def test_bins_quantiles_stay_inside_the_bin_that_holds_all_mass():
    model = small("patch", "bins")
    logits = torch.full((1, 1, 64), -1e9)
    logits[..., 40] = 0.0
    qs = model.quantiles_scaled(logits)
    lo, hi = model.edges[40], model.edges[41]
    assert ((qs >= lo) & (qs <= hi)).all()
    assert (qs.diff(dim=-1) >= 0).all()


@pytest.mark.parametrize("inp,out", VARIANTS)
def test_every_variant_trains_and_forecasts_long_horizons(inp, out):
    model = small(inp, out)
    ctx = torch.randn(4, 64)
    ctx[0, :40] = float("nan")  # short series, left-padded
    ctx[1, 10:12] = float("nan")  # missing steps inside the context
    fut = torch.randn(4, 16)
    fut[2, 5:] = float("nan")  # series ends inside the horizon
    loss = model.loss(ctx, fut)
    assert math.isfinite(loss.item())
    loss.backward()
    fc = model.forecast(torch.randn(3, 30), horizon=40)  # shorter context, 3 passes
    assert fc.shape == (3, 9, 40) and torch.isfinite(fc).all()
    assert (fc.diff(dim=1) >= -1e-5).all()  # quantiles are ordered


def test_forecast_is_in_original_units():
    model = small("patch", "quantile")
    ctx = torch.randn(2, 64) * 0.01 + 1000.0
    fc = model.forecast(ctx, horizon=16)
    assert (fc > 900).all() and (fc < 1100).all()


@pytest.mark.parametrize("inp,out", [("patch", "quantile"), ("bins", "bins"), ("patch", "point")])
def test_overfits_one_batch(inp, out):
    """A sanity gate: if the model cannot fit one fixed batch, the pipeline is broken."""
    model = small(inp, out)
    t = torch.arange(80, dtype=torch.float32)
    phase = torch.rand(8, 1) * 6.28
    series = torch.sin(t / 4 + phase) * 3 + 10
    ctx, fut = series[:, :64], series[:, 64:]
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = model.loss(ctx, fut).item()
    for _ in range(300):
        opt.zero_grad()
        loss = model.loss(ctx, fut)
        loss.backward()
        opt.step()
    assert loss.item() < 0.2 * first


def test_huber_point_loss_grows_linearly_for_large_errors():
    model = TSFM(
        ModelConfig(
            context=64,
            horizon=16,
            patch=8,
            d_model=32,
            n_layers=1,
            n_heads=2,
            d_ff=64,
            step_dim=16,
            output="point",
            huber_delta=1.0,
        )
    )
    ctx = torch.randn(2, 64)
    small = model.loss(ctx, torch.zeros(2, 16))
    big = model.loss(ctx, torch.full((2, 16), 30.0) * ctx.std() + ctx.mean())
    assert big < 40 * small.clamp(min=1.0)  # MSE would grow by about 900x
