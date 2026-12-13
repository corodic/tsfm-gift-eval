"""A patch transformer whose input representation, target and backbone are swappable.

Input  "patch": each patch of P steps (values and a missing-value mask) goes through a
                residual MLP, as in PatchTST and TimesFM.
       "bins":  each step is quantized into one of B bins and embedded, then the P step
                embeddings of a patch are concatenated, as in Chronos v1 (tokens per bin).
Output "point":    one value per future step, MSE loss (TimesFM v1, PatchTST), or Huber.
       "quantile": Q quantiles per future step, pinball loss (Chronos-2, TimesFM 2.5).
       "bins":     a categorical distribution over the B bins, cross-entropy (Chronos v1).
Backbone "encoder_future": the encoder reads the context patches plus horizon/P learned
                "future" tokens, and the head reads the future tokens: the whole horizon comes
                out in one pass (the default, and the backbone of Model 1 to 6).
         "causal_decoder": TimesFM style. Causal attention over the context patches; every
                token forecasts the `out_patch` steps after its patch, so one window trains
                every position. Each token is scaled by the steps up to its patch (causal
                scaling, as in Toto), so no token sees later steps through its scale; the last
                token gets the scale of the whole context. Longer horizons roll out. A flat
                context (one observed value, such as all zeros) has no scale: its forecast is
                that value at every pass, and tokens with a flat prefix have no loss.
         "patchtst_flatten": PatchTST style. The encoder reads the context patches only; their
                outputs are narrowed, flattened and mapped to the horizon by Linear layers.
Options: rotary position embeddings (pos_emb "rope"), a frequency embedding (log seconds per
step, with an unknown token), calendar features (see tsfm.timefeat), and robust scaling
(median and IQR). All three outputs convert to quantiles, so one evaluation serves every variant.
Phase 2 options: a Conv1d stem over the steps before the patch embedding (conv_channels), and
"multipatch": the patch size, context and horizon follow the step length (timefeat.MULTIPATCH),
with one patch embedding and one step projection per patch size around a shared transformer.
"scale_jump" (causal decoder): each token also reads how its causal scale moved from the previous
token, log(sc_i / sc_i-1) and (loc_i - loc_i-1) / sc_i, so tokens with other scales share one frame.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from preprocess.timefeat import MULTIPATCH, N_CAL, calendar, multipatch_bucket

QUANTILES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
CLIP = 50.0  # scaled values are clipped to [-CLIP, CLIP] for stability
BACKBONES = ("encoder_future", "causal_decoder", "patchtst_flatten")


@dataclass
class ModelConfig:
    context: int = 1024
    horizon: int = 256
    patch: int = 32
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 4
    d_ff: int = 1024
    step_dim: int = 64
    input: str = "patch"  # "patch" | "bins"
    output: str = "quantile"  # "point" | "quantile" | "bins"
    n_bins: int = 512
    bin_range: float = 10.0  # bins split [-bin_range, bin_range] in scaled space
    bin_emb: int = 32
    huber_delta: float = 0.0  # point output only: 0 means MSE, > 0 means Huber loss
    quantiles: tuple[float, ...] = field(default=QUANTILES)
    # Options added after Model 1 to 6; the defaults rebuild those models exactly.
    backbone: str = "encoder_future"
    pos_emb: str = "learned"  # "learned" | "rope"
    use_freq_emb: bool = False
    use_calendar_emb: bool = False
    scaling: str = "mean_std"  # "mean_std" | "robust"
    out_patch: int = 128  # causal_decoder: steps that each token forecasts
    causal_positions: int = 0  # causal_decoder: positions in the loss per batch, 0 for all
    flatten_dim: int = 8  # patchtst_flatten: width of each token before the flatten
    freq_dropout: float = 0.2  # training: share of windows that get the unknown frequency
    calendar_dropout: float = 0.25  # training: share of windows that lose their calendar
    # Phase 2 options; the defaults rebuild every earlier model.
    conv_channels: int = 0  # patch input: channels of a Conv1d stem over the steps, 0 for none
    conv_kernel: int = 7
    multipatch: bool = (
        False  # patch, context, horizon per step length; the config holds the largest
    )
    freq_interpolate: bool = (
        False  # frequency embedding for any step length, not only training ones
    )
    calendar_min_year: int = 1975  # calendar: an earlier window start counts as a placeholder
    scale_jump: bool = False  # causal_decoder: each token reads the change of its causal scale
    relative_floor: bool = False  # a scale counts as zero only under 1e-6 of the level; see floor()
    coprime_patches: tuple[int, ...] = ()  # extra right-aligned patch widths fused with base patch
    horizon_weight: float = 0.0  # >0: weight step t by (1 + t/64)^(-horizon_weight) in loss

    def __post_init__(self):
        assert self.context % self.patch == 0 and self.horizon % self.patch == 0
        assert self.input in ("patch", "bins") and self.output in ("point", "quantile", "bins")
        assert self.backbone in BACKBONES and self.pos_emb in ("learned", "rope")
        assert self.scaling in ("mean_std", "robust")
        assert self.d_model % self.n_heads == 0 and (self.d_model // self.n_heads) % 2 == 0
        if self.conv_channels:
            assert self.input == "patch" and self.conv_kernel % 2 == 1
        if self.multipatch:
            assert (self.patch, self.context, self.horizon) == MULTIPATCH[-1]
            assert self.input == "patch" and self.backbone == "encoder_future"
            assert not (self.use_calendar_emb or self.conv_channels)
        if self.scale_jump:
            assert self.backbone == "causal_decoder"
        self.quantiles = tuple(self.quantiles)
        self.coprime_patches = tuple(self.coprime_patches)
        if self.coprime_patches:
            assert self.input == "patch" and not self.multipatch
            assert all(0 < q <= self.context for q in self.coprime_patches)


def floor(loc: torch.Tensor, relative: bool = False) -> torch.Tensor:
    """A scale at or under this counts as zero: 1e-6 * (1 + |loc|), or 1e-6 * |loc| when relative.

    The default floor is absolute below a level of 1, so a series in tiny units (cmip6 and era5
    precipitation, near 1e-6) with a std under 1e-6 gets the scale of a flat context, and its
    forecast is about 1e4 times too wide. The relative floor keeps its std.
    """
    return 1e-6 * (loc.abs() if relative else 1 + loc.abs())


def scale(context: torch.Tensor, relative_floor: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and std of the observed context steps: (B, 1) each; 1 for a std under floor()."""
    ok = torch.isfinite(context)
    n = ok.sum(1, keepdim=True).clamp(min=1)
    x = torch.where(ok, context, 0.0)
    loc = x.sum(1, keepdim=True) / n
    var = (torch.where(ok, context - loc, 0.0) ** 2).sum(1, keepdim=True) / n
    std = var.sqrt()
    return loc, torch.where(std > floor(loc, relative_floor), std, torch.ones_like(std))


def nan_quantiles(x: torch.Tensor, levels: list[float]) -> torch.Tensor:
    """Quantiles (B, L) of the finite values of each row of x (B, T), by linear interpolation."""
    ok = torch.isfinite(x)
    n = ok.sum(1, keepdim=True)
    ordered = torch.where(ok, x, torch.full_like(x, float("inf"))).sort(1).values
    pos = (n - 1).clamp(min=0).to(x.dtype) * torch.tensor(levels, dtype=x.dtype, device=x.device)
    lo, hi = pos.floor().long(), pos.ceil().long()
    low, high = ordered.gather(1, lo), ordered.gather(1, hi)
    return low + (high - low) * (pos - lo)


def robust_scale(
    context: torch.Tensor, relative_floor: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Median and IQR / 1.349 of the observed steps; the std, then 1, when the IQR is zero.

    A context with no observed step gets the location 0 and the scale 1, as in scale().
    """
    q25, median, q75 = nan_quantiles(context, [0.25, 0.5, 0.75]).unbind(1)
    median = torch.where(torch.isfinite(context).any(1), median, 0.0)
    loc, iqr = median[:, None], ((q75 - q25) / 1.349)[:, None]
    _, std = scale(context, relative_floor)
    return loc, torch.where(iqr > floor(loc, relative_floor), iqr, std)


def prefix_scale(
    context: torch.Tensor, patch: int, relative_floor: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and std of the observed steps up to the end of each patch: (B, N, 1) each.

    The scale of a token never depends on later steps. A flat prefix (one observed value, to
    float precision, or none) has no scale and gets 0; see norm_scale().
    """
    b = context.shape[0]
    ok_flat = torch.isfinite(context)
    first = context.gather(1, ok_flat.float().argmax(1, keepdim=True)).nan_to_num(0.0)
    x, ok = context.view(b, -1, patch), ok_flat.view(b, -1, patch)
    shifted = torch.where(ok, x - first[:, :, None], 0.0)  # small running sums of squares
    count = ok.sum(-1).cumsum(1).clamp(min=1)
    mean = shifted.sum(-1).cumsum(1) / count
    std = ((shifted**2).sum(-1).cumsum(1) / count - mean**2).clamp(min=0).sqrt()
    loc = first + mean
    sc = torch.where(std > floor(loc, relative_floor), std, torch.zeros_like(std))
    return loc[..., None], sc[..., None]


def norm_scale(loc: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
    """The scale that normalizes the steps: sc, or the absolute level of a flat prefix (sc 0),
    1 at level 0. Only prefix_scale() gives 0, so for the other scalings this is sc."""
    level = torch.where(loc.abs() > 0, loc.abs(), torch.ones_like(loc))
    return torch.where(sc > 0, sc, level)


def pinball(pred: torch.Tensor, target: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Pinball loss for pred (..., Q) and target (...); returns (..., Q)."""
    diff = target.unsqueeze(-1) - pred
    return torch.maximum(q * diff, (q - 1) * diff)


def rope_tables(n: int, dim: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (10000 ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    angles = torch.outer(torch.arange(n, device=device, dtype=torch.float32), inv)
    return angles.cos()[:, None], angles.sin()[:, None]  # (T, 1, dim / 2): broadcast over heads


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate pairs of channels of x (B, T, heads, dim) by the angle of each position."""
    x1, x2 = x[..., 0::2].float(), x[..., 1::2].float()
    rotated = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)
    return rotated.to(x.dtype)


class ResidualMLP(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, d_out: int):
        super().__init__()
        self.hidden = nn.Linear(d_in, d_hidden)
        self.out = nn.Linear(d_hidden, d_out)
        self.skip = nn.Linear(d_in, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(F.silu(self.hidden(x))) + self.skip(x)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.norm1 = nn.RMSNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.norm2 = nn.RMSNorm(cfg.d_model)
        self.ff = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_ff), nn.GELU(), nn.Linear(cfg.d_ff, cfg.d_model)
        )

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor] | None
    ) -> torch.Tensor:
        """`mask` (B, 1, T or 1, T) is True where a query may read a key."""
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, self.n_heads, -1).unbind(2)
        if rope is not None:
            q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        att = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask
        )
        x = x + self.proj(att.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(self.norm2(x))


class TSFM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        p, d = cfg.patch, cfg.d_model
        self.n_ctx = cfg.context // p
        self.n_fut = cfg.horizon // p if cfg.backbone == "encoder_future" else 0
        self.register_buffer("q", torch.tensor(cfg.quantiles), persistent=False)
        self.register_buffer(
            "edges", torch.linspace(-cfg.bin_range, cfg.bin_range, cfg.n_bins + 1), persistent=False
        )
        if cfg.multipatch:
            self.embeds = nn.ModuleDict(
                {str(q): ResidualMLP(2 * q, cfg.d_ff, d) for q, _, _ in MULTIPATCH}
            )
        elif cfg.input == "patch":
            self.embed = ResidualMLP((2 + cfg.conv_channels) * p, cfg.d_ff, d)
        else:
            self.bin_emb = nn.Embedding(cfg.n_bins + 1, cfg.bin_emb)  # last id = missing
            self.embed = nn.Linear(p * cfg.bin_emb, d)
        if cfg.backbone == "encoder_future":
            self.future = nn.Parameter(torch.randn(d) * 0.02)
        if cfg.pos_emb == "learned":
            self.pos = nn.Parameter(torch.randn(self.n_ctx + self.n_fut, d) * 0.02)
        if cfg.use_freq_emb:
            self.freq_mlp = nn.Sequential(nn.Linear(1, 32), nn.GELU(), nn.Linear(32, d))
            self.freq_unknown = nn.Parameter(torch.randn(d) * 0.02)
        if cfg.use_calendar_emb:
            self.calendar = nn.Linear(N_CAL, d)
        if cfg.conv_channels:
            self.conv_stem = nn.Sequential(
                nn.Conv1d(2, 16, cfg.conv_kernel), nn.SiLU(), nn.Conv1d(16, cfg.conv_channels, 1)
            )
        if cfg.coprime_patches:
            branch_d = d // 2
            self.coprime_embeds = nn.ModuleList(
                ResidualMLP(2 * q, d, branch_d) for q in cfg.coprime_patches
            )
            self.coprime_fuse = ResidualMLP(d + len(cfg.coprime_patches) * branch_d, d, d)
        if cfg.scale_jump:
            self.jump = nn.Linear(2, d)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = nn.RMSNorm(d)
        out_dim = {"point": 1, "quantile": len(cfg.quantiles), "bins": cfg.n_bins}[cfg.output]
        if cfg.backbone == "patchtst_flatten":
            self.flat_proj = nn.Linear(d, cfg.flatten_dim)
            self.to_steps = nn.Linear(self.n_ctx * cfg.flatten_dim, cfg.horizon * cfg.step_dim)
        elif cfg.multipatch:
            self.to_steps_by = nn.ModuleDict(
                {str(q): nn.Linear(d, q * cfg.step_dim) for q, _, _ in MULTIPATCH}
            )
        else:
            self.to_steps = nn.Linear(d, self.steps_per_token * cfg.step_dim)
        self.head = nn.Sequential(nn.GELU(), nn.Linear(cfg.step_dim, out_dim))

    @property
    def steps_per_token(self) -> int:
        return self.cfg.out_patch if self.cfg.backbone == "causal_decoder" else self.cfg.patch

    @property
    def pass_steps(self) -> int:
        """Steps that one forward pass forecasts."""
        return self.cfg.out_patch if self.cfg.backbone == "causal_decoder" else self.cfg.horizon

    def geometry(self, bucket: int | None) -> tuple[int, int, int]:
        """(patch, context, horizon) of a bucket of MULTIPATCH, or of the config for None."""
        return (
            (self.cfg.patch, self.cfg.context, self.cfg.horizon)
            if bucket is None
            else MULTIPATCH[bucket]
        )

    # ---------- representation ----------

    def scale(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, 1) location and scale of each window; (B, N, 1), one per token, for the decoder,
        where a flat prefix gets the scale 0."""
        relative = self.cfg.relative_floor
        if self.cfg.backbone == "causal_decoder":
            return prefix_scale(context, self.cfg.patch, relative)
        if self.cfg.scaling == "robust":
            return robust_scale(context, relative)
        return scale(context, relative)

    def bucketize(self, z: torch.Tensor) -> torch.Tensor:
        """Bin id of each scaled value, clamped to the outer bins."""
        return torch.bucketize(z.clamp(-self.cfg.bin_range, self.cfg.bin_range), self.edges[1:-1])

    def conv_features(self, values: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
        """Conv1d stem over the scaled steps and the mask -> (B, N, conv_channels * P).

        A step that is missing gets 0. The causal decoder pads on the left only, so no token reads
        the steps of the next patch, which it forecasts.
        """
        k = self.cfg.conv_kernel
        pad = (k - 1, 0) if self.cfg.backbone == "causal_decoder" else (k // 2, k // 2)
        x = F.pad(torch.stack([values, ok.to(values.dtype)], 1), pad)
        feats = self.conv_stem(x) * ok[:, None, :]  # (B, channels, C)
        b, channels, c = feats.shape
        return feats.view(b, channels, self.n_ctx, c // self.n_ctx).transpose(1, 2).flatten(2)

    @staticmethod
    def coprime_windows(
        values: torch.Tensor, ok: torch.Tensor, q: int, p: int
    ) -> torch.Tensor:
        """Right-aligned windows of length q ending at each patch end (i+1)*p -> (B, N, 2*q)."""
        if q >= p:
            pad = q - p
            v = F.pad(values, (pad, 0), value=0.0).unfold(1, q, p)
            m = F.pad(ok.float(), (pad, 0), value=0.0).unfold(1, q, p)
        else:
            v = values[:, p - q :].unfold(1, q, p)
            m = ok[:, p - q :].float().unfold(1, q, p)
        return torch.cat([v, m], -1)

    def tokens(self, z: torch.Tensor, ok: torch.Tensor, bucket: int | None = None) -> torch.Tensor:
        b, p = z.shape[0], self.geometry(bucket)[0]
        if self.cfg.input == "patch":
            values = torch.where(ok, z, 0.0)
            parts = [values.view(b, self.n_ctx, p), ok.float().view(b, self.n_ctx, p)]
            if self.cfg.conv_channels:
                parts.append(self.conv_features(values, ok))
            embed = self.embeds[str(p)] if self.cfg.multipatch else self.embed
            tok = embed(torch.cat(parts, -1))
            if self.cfg.coprime_patches:
                branches = [
                    emb(self.coprime_windows(values, ok, q, p))
                    for q, emb in zip(self.cfg.coprime_patches, self.coprime_embeds, strict=True)
                ]
                tok = tok + self.coprime_fuse(torch.cat([tok, *branches], -1))
            return tok
        ids = torch.where(ok, self.bucketize(z), self.cfg.n_bins)
        return self.embed(self.bin_emb(ids).view(b, self.n_ctx, -1))

    def time_embedding(
        self, time: torch.Tensor | None, b: int, n: int, dev: torch.device
    ) -> torch.Tensor | None:
        """Frequency and calendar embeddings (B, n, d) from `time` (B, 3), see tsfm.timefeat."""
        cfg, out = self.cfg, None
        if not (cfg.use_freq_emb or cfg.use_calendar_emb):
            return None
        rows = np.full((b, 3), np.nan) if time is None else time.detach().cpu().double().numpy()
        drop = np.random.default_rng() if self.training else None
        if cfg.use_freq_emb:
            logs = rows[:, 0]
            if cfg.freq_interpolate:  # log seconds of any step length, not only training ones
                logs = np.log(np.where(rows[:, 2] > 0, rows[:, 2], np.nan))
            known = np.isfinite(logs)
            if drop is not None:
                known &= drop.random(b) >= cfg.freq_dropout
            value = np.where(known, (logs - 8.0) / 6.0, 0.0)
            emb = self.freq_mlp(torch.from_numpy(value).float().to(dev)[:, None])
            emb = torch.where(torch.from_numpy(known).to(dev)[:, None], emb, self.freq_unknown)
            out = emb[:, None, :].expand(b, n, -1)
        if cfg.use_calendar_emb:
            start = rows[:, 1].copy()
            if drop is not None:
                start[drop.random(b) < cfg.calendar_dropout] = np.nan
            feats = calendar(start, rows[:, 2], n, cfg.patch, cfg.calendar_min_year)
            feats = torch.from_numpy(feats).to(dev)
            cal = self.calendar(feats)
            out = cal if out is None else out + cal
        return out

    # ---------- forward ----------

    def encode(
        self, context: torch.Tensor, time: torch.Tensor | None = None, bucket: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """context (B, C) raw with NaN -> hidden tokens (B, T, d), loc, scale, observed patches."""
        b = context.shape[0]
        loc, sc = self.scale(context)
        norm = norm_scale(loc, sc)
        ok = torch.isfinite(context)
        if loc.dim() == 3:  # one scale per token
            z = ((context.view(b, self.n_ctx, -1) - loc) / norm).reshape(b, -1).clamp(-CLIP, CLIP)
        else:
            z = ((context - loc) / norm).clamp(-CLIP, CLIP)
        x = self.tokens(z, ok, bucket)
        if self.cfg.scale_jump:  # loc and sc are (B, N, 1): one per token
            prev_loc = torch.cat([loc[:, :1], loc[:, :-1]], 1)
            prev_norm = torch.cat([norm[:, :1], norm[:, :-1]], 1)
            jump = torch.cat([(norm / prev_norm).log(), (loc - prev_loc) / norm], -1)
            # A jump needs a scale on both sides: from a flat prefix, log(sc / 1) has units.
            both = (sc > 0) & (torch.cat([sc[:, :1], sc[:, :-1]], 1) > 0)
            x = x + self.jump(torch.where(both, jump, 0.0).clamp(-CLIP, CLIP))
        dev = x.device
        seen = ok.view(b, self.n_ctx, -1).any(-1)
        keep = seen
        if self.n_fut:
            x = torch.cat([x, self.future.expand(b, self.n_fut, -1)], 1)
            keep = torch.cat([seen, torch.ones_like(seen[:, : self.n_fut])], 1)
        n = x.shape[1]
        extra = self.time_embedding(time, b, n, dev)
        if extra is not None:
            x = x + extra.to(x.dtype)
        rope = None
        if self.cfg.pos_emb == "learned":
            x = x + self.pos
        else:
            rope = rope_tables(n, self.cfg.d_model // self.cfg.n_heads, dev)
        if self.cfg.backbone == "causal_decoder":
            causal = torch.ones(n, n, dtype=torch.bool, device=dev).tril()
            eye = torch.eye(n, dtype=torch.bool, device=dev)
            mask = (causal & keep[:, None, None, :]) | eye  # a query always reads itself
        else:
            mask = keep[:, None, None]
        for blk in self.blocks:
            x = blk(x, mask, rope)
        return self.norm(x), loc, sc, seen

    def head_out(self, h: torch.Tensor, bucket: int | None = None) -> torch.Tensor:
        """Hidden tokens -> head output (B, tokens, steps, out_dim); (B, H, out_dim) for flatten."""
        cfg = self.cfg
        if cfg.backbone == "patchtst_flatten":
            flat = self.flat_proj(h).flatten(1)
            return self.head(self.to_steps(flat).view(h.shape[0], cfg.horizon, cfg.step_dim))
        if cfg.multipatch:
            p = self.geometry(bucket)[0]
            return self.head(self.to_steps_by[str(p)](h).view(*h.shape[:2], p, cfg.step_dim))
        steps = self.to_steps(h).view(*h.shape[:2], self.steps_per_token, cfg.step_dim)
        return self.head(steps)

    def forward(
        self, context: torch.Tensor, time: torch.Tensor | None = None, bucket: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """context (B, C) raw with NaN -> head output (B, pass_steps, out_dim), loc, scale.

        A multipatch model needs the bucket of the batch; C is then the context of that bucket.
        The causal decoder gives a flat context the scale 0, so its forecast is its level.
        """
        h, loc, sc, _ = self.encode(context, time, bucket)
        if self.cfg.backbone == "patchtst_flatten":
            return self.head_out(h), loc, sc
        if self.cfg.backbone == "causal_decoder":
            return self.head_out(h[:, -1:])[:, 0], loc[:, -1], sc[:, -1]
        out = self.head_out(h[:, self.n_ctx :], bucket)
        return out.reshape(context.shape[0], self.geometry(bucket)[2], -1), loc, sc

    def step_loss(self, out: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Loss per step of head output (..., out_dim) against scaled targets z (...)."""
        cfg = self.cfg
        if cfg.output == "point":
            if cfg.huber_delta > 0:
                return F.huber_loss(out[..., 0], z, reduction="none", delta=cfg.huber_delta)
            return (out[..., 0] - z) ** 2
        if cfg.output == "quantile":
            return pinball(out, z, self.q).mean(-1)
        flat = out.reshape(-1, out.shape[-1])
        return F.cross_entropy(flat, self.bucketize(z).reshape(-1), reduction="none").view(z.shape)

    def loss(
        self, context: torch.Tensor, future: torch.Tensor, time: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.cfg.backbone == "causal_decoder":
            return self.causal_loss(context, future, time)
        bucket = None
        if self.cfg.multipatch:  # a training batch comes from one bucket, with its context
            bucket = [c for _, c, _ in MULTIPATCH].index(context.shape[1])
        out, loc, sc = self(context, time, bucket)
        ok = torch.isfinite(future)
        z = torch.where(ok, (future - loc) / sc, 0.0).clamp(-CLIP, CLIP)
        per = self.step_loss(out, z)
        if self.cfg.horizon_weight > 0:
            steps = torch.arange(per.shape[1], device=per.device, dtype=per.dtype)
            hw = (1.0 + steps / 64.0).pow(-self.cfg.horizon_weight)
            hw = hw / hw.mean()
            w = ok * hw[None, :]
            return (per * w).sum() / w.sum().clamp(min=1e-8)
        return (per * ok).sum() / ok.sum().clamp(min=1)

    def causal_loss(
        self, context: torch.Tensor, future: torch.Tensor, time: torch.Tensor | None
    ) -> torch.Tensor:
        """Every observed context position forecasts the out_patch steps after its patch."""
        cfg = self.cfg
        h, loc, sc, seen = self.encode(context, time)
        series = torch.cat([context, future], 1)
        pad = series.new_full((series.shape[0], cfg.out_patch + cfg.patch), float("nan"))
        series = torch.cat([series, pad], 1)
        positions = torch.arange(self.n_ctx, device=h.device)
        if cfg.causal_positions and cfg.causal_positions < self.n_ctx:
            others = torch.randperm(self.n_ctx - 1, device=h.device)[: cfg.causal_positions - 1]
            positions = torch.cat([others, positions[-1:]]).sort().values
        steps = torch.arange(cfg.out_patch, device=h.device)
        index = (positions[:, None] + 1) * cfg.patch + steps
        target = series[:, index]  # (B, positions, out_patch)
        loc, sc = loc[:, positions], sc[:, positions]
        # A token with a flat prefix forecasts its level (see forward()), so it has no loss.
        ok = torch.isfinite(target) & seen[:, positions, None] & (sc > 0)
        z = (target - loc) / norm_scale(loc, sc)
        z = torch.where(ok, z, 0.0).clamp(-CLIP, CLIP)
        per = self.step_loss(self.head_out(h[:, positions]), z)
        return (per * ok).sum() / ok.sum().clamp(min=1)

    def quantiles_scaled(self, out: torch.Tensor) -> torch.Tensor:
        """Head output (B, H, out_dim) -> quantiles (B, H, Q) in scaled space."""
        if self.cfg.output == "point":
            return out.expand(-1, -1, len(self.cfg.quantiles))
        if self.cfg.output == "quantile":
            return out.sort(-1).values
        cdf = out.softmax(-1).cumsum(-1)  # (B, H, n_bins)
        i = torch.searchsorted(cdf, self.q.expand(*cdf.shape[:2], -1).contiguous())
        i = i.clamp(max=self.cfg.n_bins - 1)
        hi = cdf.gather(-1, i)
        lo = torch.where(i > 0, cdf.gather(-1, (i - 1).clamp(min=0)), torch.zeros_like(hi))
        frac = ((self.q - lo) / (hi - lo).clamp(min=1e-8)).clamp(0, 1)
        return self.edges[i] + frac * (self.edges[i + 1] - self.edges[i])

    @torch.no_grad()
    def forecast(
        self, context: torch.Tensor, horizon: int, time: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Raw context (B, T) with NaN -> quantiles (B, Q, horizon) in original units.

        `time` (B, 3) describes the last `cfg.context` steps (see tsfm.timefeat). Longer horizons
        roll forward: the median of each pass extends the context, and the window start moves.
        A multipatch model sends each row to the bucket of its step length (time[:, 2]).
        """
        if not self.cfg.multipatch:
            return self.rollout(context, horizon, time, None)
        seconds = np.full(len(context), np.nan) if time is None else time[:, 2].double().numpy()
        buckets = np.array([multipatch_bucket(s) for s in seconds])
        out = None
        for bucket in np.unique(buckets):
            rows = np.flatnonzero(buckets == bucket)
            sub = None
            if time is not None:
                sub = time[rows].detach().cpu().double().clone()
                # The rows describe the last cfg.context steps; this bucket reads fewer.
                sub[:, 1] += (self.cfg.context - MULTIPATCH[bucket][1]) * sub[:, 2]
            part = self.rollout(
                context[torch.as_tensor(rows, device=context.device)], horizon, sub, int(bucket)
            )
            if out is None:
                out = part.new_empty(len(context), *part.shape[1:])
            out[torch.as_tensor(rows, device=out.device)] = part
        return out

    def rollout(
        self, context: torch.Tensor, horizon: int, time: torch.Tensor | None, bucket: int | None
    ) -> torch.Tensor:
        """forecast() for one bucket (None: the config's own patch, context and horizon)."""
        c = self.geometry(bucket)[1]
        steps = self.pass_steps if bucket is None else self.geometry(bucket)[2]
        ctx = context[:, -c:]
        if ctx.shape[1] < c:
            pad = torch.full((ctx.shape[0], c - ctx.shape[1]), float("nan"), device=ctx.device)
            ctx = torch.cat([pad, ctx], 1)
        time = None if time is None else time.detach().cpu().double().clone()
        parts, done = [], 0
        mid = len(self.cfg.quantiles) // 2
        while done < horizon:
            out, loc, sc = self(ctx, time, bucket)
            qs = self.quantiles_scaled(out) * sc[..., None] + loc[..., None]
            parts.append(qs)
            done += steps
            ctx = torch.cat([ctx, qs[..., mid]], 1)[:, -c:]
            if time is not None:
                time[:, 1] += steps * time[:, 2]
        return torch.cat(parts, 1)[:, :horizon].transpose(1, 2)

    def save(self, path: str, **extra) -> None:
        torch.save({"config": asdict(self.cfg), "state": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> TSFM:
        ck = torch.load(path, map_location=device, weights_only=False)
        model = cls(ModelConfig(**ck["config"]))
        model.load_state_dict(ck["state"])
        return model.to(device).eval()
