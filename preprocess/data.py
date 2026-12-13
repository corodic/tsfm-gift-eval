"""Training windows from the GiftEvalPretrain slice, mixed with synthetic series.

A batch holds raw values: the model scales each window itself, from its context.
Missing steps are NaN. Context is left-padded and future is right-padded with NaN.
Each window also carries its time row (see tsfm.timefeat): the frequency of its sub-dataset,
and the timestamp of its first step when a start sidecar (data/gep_ts/start.npy, aligned
with the store) exists. Synthetic and TSMixup windows get no time information.
A multipatch run draws each batch from one bucket of step lengths (timefeat.MULTIPATCH).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from preprocess.synth import tsmixup
from preprocess.timefeat import MULTIPATCH, freq_feature, multipatch_bucket, seconds_per_step

NO_TIME = np.full(3, np.nan)


@dataclass
class Store:
    """The flat series file written by scripts/download_gep.py."""

    values: np.ndarray
    offset: np.ndarray
    length: np.ndarray
    dataset: np.ndarray
    is_val: np.ndarray
    names: list[str]
    step: np.ndarray | None = None  # seconds per step of each sub-dataset
    start: np.ndarray | None = None  # Unix seconds of the first value of each series

    @classmethod
    def open(cls, root: str | Path, ts_root: str | Path | None = None) -> Store:
        root = Path(root)
        idx = np.load(root / "index.npz")
        meta = json.loads((root / "datasets.json").read_text())
        start = None
        if ts_root is not None and (Path(ts_root) / "start.npy").exists():
            start = np.load(Path(ts_root) / "start.npy")
            assert len(start) == len(idx["offset"]), "the start sidecar is not aligned"
            start = np.where(start == 0.0, np.nan, start)  # 1970-01-01T00:00: 78 weather series
        return cls(
            values=np.memmap(root / "values.f32", dtype=np.float32, mode="r"),
            offset=idx["offset"],
            length=idx["length"],
            dataset=idx["dataset"],
            is_val=idx["is_val"],
            names=[m["name"] for m in meta],
            step=np.array([seconds_per_step(m.get("freq")) for m in meta]),
            start=start,
        )

    def series(self, i: int) -> np.ndarray:
        return self.values[self.offset[i] : self.offset[i] + self.length[i]]


@dataclass
class WindowConfig:
    context: int = 1024
    horizon: int = 256
    min_context: int = 8
    # A source family (cmip6_1850, cmip6_1855, ... -> cmip6) gets a weight proportional to
    # its points ** temperature; its sub-datasets share that weight by their points.
    temperature: float = 0.5
    synth_prob: float = 0.1  # share of windows drawn from the KernelSynth pool
    mixup_prob: float = 0.2  # share of real windows replaced by a TSMixup of 2 or 3 windows
    ts_root: str | None = None  # folder of the start sidecar, for calendar features
    multipatch: bool = False  # batches from one bucket of timefeat.MULTIPATCH, with its shape
    crop_prob: float = 0.0  # share of windows whose context is randomly left-cropped
    crop_min: int = 32  # shortest cropped context length


def place(x: np.ndarray, t: int, context: int, horizon: int) -> np.ndarray:
    """The window of x cut at step t: `context` steps before t, then `horizon` steps from t.

    The context is left-padded and the future right-padded with NaN.
    """
    out = np.full(context + horizon, np.nan, np.float32)
    ctx = x[max(0, t - context) : t]
    fut = x[t : t + horizon]
    out[context - len(ctx) : context] = ctx
    out[context : context + len(fut)] = fut
    return out


def time_row(store: Store, i: int, first: int) -> np.ndarray:
    """Time row of a window of series i whose first step has index `first` (see tsfm.timefeat)."""
    step = store.step[store.dataset[i]] if store.step is not None else np.nan
    start = np.nan
    if store.start is not None and np.isfinite(step):
        start = store.start[i] + first * step
    return np.array([freq_feature(step), start, step])


def windows_at(
    store: Store, keys: list[tuple[int, int]], context: int, horizon: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Context, future and time rows of the windows (series, cut step) of `keys`, as in batch()."""
    windows = np.stack([place(store.series(i), t, context, horizon) for i, t in keys])
    times = np.stack([time_row(store, i, t - context) for i, t in keys])
    w = torch.from_numpy(windows)
    return w[:, :context], w[:, context:], torch.from_numpy(times)


class WindowSampler:
    """Draws (context, future) windows. Pure numpy, so tests can use it without workers."""

    def __init__(
        self,
        store: Store,
        split: str,
        cfg: WindowConfig,
        synth: np.ndarray | None,
        rng: np.random.Generator,
    ):
        self.store, self.cfg, self.synth, self.rng = store, cfg, synth, rng
        self.last: tuple[int, int] | None = None  # (series, cut step) of the last real window
        keep = store.is_val if split == "val" else ~store.is_val
        keep &= store.length > cfg.min_context
        self.by_ds = [np.flatnonzero(keep & (store.dataset == d)) for d in range(len(store.names))]
        points = np.array([store.length[ix].sum() for ix in self.by_ds], dtype=np.float64)
        family = np.array([re.sub(r"_\d{4}$", "", n) for n in store.names])
        fam_points = {f: points[family == f].sum() for f in set(family)}
        fam_w = {f: v**cfg.temperature for f, v in fam_points.items()}
        w = np.array(
            [
                fam_w[f] * p / fam_points[f] if p > 0 else 0.0
                for f, p in zip(family, points, strict=True)
            ]
        )
        self.ds_p = w / w.sum()

    def _cut(self, x: np.ndarray) -> tuple[np.ndarray, int] | None:
        """A window and the index, in x, of its first step (negative when left-padded)."""
        c, h = self.cfg.context, self.cfg.horizon
        t = int(self.rng.integers(self.cfg.min_context, len(x)))
        out = place(x, t, c, h)
        if not np.isfinite(out[:c]).any() or not np.isfinite(out[c:]).any():
            return None
        return out, t - c

    def _real(self) -> tuple[np.ndarray, np.ndarray]:
        while True:
            d = self.rng.choice(len(self.ds_p), p=self.ds_p)
            i = self.rng.choice(self.by_ds[d])
            cut = self._cut(self.store.series(i))
            if cut is not None:
                w, first = cut
                self.last = (int(i), first + self.cfg.context)
                return w, time_row(self.store, i, first)

    def _synthetic(self) -> np.ndarray:
        while True:
            cut = self._cut(self.synth[self.rng.integers(len(self.synth))])
            if cut is not None:
                return cut[0]

    def window(self) -> tuple[np.ndarray, np.ndarray]:
        """A window (context + horizon) and its time row; see tsfm.timefeat."""
        if self.synth is not None and self.rng.random() < self.cfg.synth_prob:
            w, tm = self._synthetic(), NO_TIME
        elif self.rng.random() < self.cfg.mixup_prob:
            parts = [self._real()[0] for _ in range(self.rng.integers(2, 4))]
            w, tm = tsmixup(np.stack(parts), self.rng), NO_TIME
        else:
            w, tm = self._real()
        if self.cfg.crop_prob > 0 and self.rng.random() < self.cfg.crop_prob:
            c = self.cfg.context
            if c > self.cfg.crop_min:
                keep = int(np.exp(self.rng.uniform(np.log(self.cfg.crop_min), np.log(c))))
                keep = max(self.cfg.crop_min, min(c, keep))
                if np.isfinite(w[c - keep : c]).any():
                    w = w.copy()
                    w[: c - keep] = np.nan
        return w, tm

    def batch(self, size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Context (B, C), future (B, H) and time rows (B, 3), the last as float64."""
        windows, times = zip(*(self.window() for _ in range(size)), strict=True)
        w = torch.from_numpy(np.stack(windows))
        return w[:, : self.cfg.context], w[:, self.cfg.context :], torch.from_numpy(np.stack(times))


class BucketSampler:
    """Whole batches from one bucket of timefeat.MULTIPATCH, with the window shape of the bucket.

    A bucket is drawn with the summed weight of its sub-datasets, then each window of the batch
    comes from those sub-datasets, so every sub-dataset keeps its WindowSampler weight on average.
    """

    def __init__(
        self,
        store: Store,
        split: str,
        cfg: WindowConfig,
        synth: np.ndarray | None,
        rng: np.random.Generator,
    ):
        self.rng = rng
        steps = store.step if store.step is not None else np.full(len(store.names), np.nan)
        bucket = np.array([multipatch_bucket(s) for s in steps])
        self.samplers, weights = [], []
        for b, (_, context, horizon) in enumerate(MULTIPATCH):
            sampler = WindowSampler(
                store, split, replace(cfg, context=context, horizon=horizon), synth, rng
            )
            p = np.where(bucket == b, sampler.ds_p, 0.0)
            weights.append(p.sum())
            if p.sum() > 0:
                sampler.ds_p = p / p.sum()
            self.samplers.append(sampler)
        self.p = np.array(weights) / sum(weights)

    def batch(self, size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.samplers[self.rng.choice(len(self.p), p=self.p)].batch(size)


class WindowStream(IterableDataset):
    """Endless batches for a DataLoader; each worker gets its own random stream."""

    def __init__(
        self,
        root: str,
        split: str,
        cfg: WindowConfig,
        synth_path: str | None,
        batch_size: int,
        seed: int,
    ):
        self.root, self.split, self.cfg = root, split, cfg
        self.synth_path, self.batch_size, self.seed = synth_path, batch_size, seed

    def __iter__(self):
        info = get_worker_info()
        wid = info.id if info else 0
        synth = None
        if self.synth_path and self.cfg.synth_prob > 0:
            synth = np.load(self.synth_path, mmap_mode="r")
        sampler = (BucketSampler if self.cfg.multipatch else WindowSampler)(
            Store.open(self.root, self.cfg.ts_root),
            self.split,
            self.cfg,
            synth,
            np.random.default_rng([self.seed, wid]),
        )
        while True:
            yield sampler.batch(self.batch_size)
