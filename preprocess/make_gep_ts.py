"""Build data/gep_ts/start.npy: the timestamp of the first stored value of each series of data/gep.

download_gep.py read only `freq` and `target`, so the store has no timestamps. This script
replays its selection loop (same seed, defaults, shard order and random calls) with the extra
column `start`. It checks every replayed series against data/gep and aborts if one differs.

Output (in --out):
  start.npy   float64 seconds since the Unix epoch, NaN if unknown, in the order of index.npz
  meta.json   series count, valid count, and per sub-dataset the share of placeholder starts
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem
from pandas.tseries.frequencies import to_offset

REPO = "theforecastingcompany/GiftEvalPretrain"
MIN_LEN = 16
RETRY_WAITS = (2, 5, 15, 30, 60, 120, 300)


def retry(fn):
    """Call fn, and retry with a backoff if it raises."""
    for wait in (*RETRY_WAITS, None):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - network errors come in many types
            if wait is None:
                raise
            print(f"  retry in {wait}s after {type(e).__name__}: {e}", flush=True)
            time.sleep(wait)


def list_shards() -> dict[str, list[str]]:
    shards: dict[str, list[str]] = defaultdict(list)
    for f in HfApi().list_repo_tree(REPO, repo_type="dataset", recursive=True):
        if f.path.endswith(".parquet"):
            shards[f.path.split("/")[0]].append(f.path)
    return {k: sorted(v) for k, v in sorted(shards.items())}


def trim_nan(x: np.ndarray) -> np.ndarray:
    ok = np.flatnonzero(np.isfinite(x))
    return x[ok[0] : ok[-1] + 1] if ok.size else x[:0]


_offsets: dict[str, object] = {}


def first_stamp(start_ms: int | None, freq: str | None, steps: int) -> float:
    """Seconds since the epoch of start + steps * freq, or NaN if it is unknown or out of range."""
    if start_ms is None or freq is None:
        return float("nan")
    try:
        if freq not in _offsets:
            _offsets[freq] = to_offset(freq)
        ts = pd.Timestamp(start_ms, unit="ms") + steps * _offsets[freq]
        return ts.value / 1e9
    except (ValueError, OverflowError, TypeError, KeyError):
        return float("nan")


def fail(msg: str) -> None:
    raise SystemExit(f"ALIGNMENT ERROR: {msg}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default="data/gep")
    ap.add_argument("--out", default="data/gep_ts")
    # The defaults below must equal those of download_gep.py.
    ap.add_argument("--points-per-dataset", "--max-points", type=int, default=3_000_000)
    ap.add_argument("--max-series-len", type=int, default=20_000)
    ap.add_argument("--max-shards", type=int, default=3)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    store = Path(args.store)
    idx = np.load(store / "index.npz")
    s_off, s_len, s_ds, s_val = idx["offset"], idx["length"], idx["dataset"], idx["is_val"]
    values = np.memmap(store / "values.f32", dtype=np.float32, mode="r")
    names = [m["name"] for m in json.loads((store / "datasets.json").read_text())]
    n_stored = len(s_off)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    fs = HfFileSystem()
    shards = retry(list_shards)
    if len(shards) != len(names) or list(shards) != names:
        fail("sub-dataset list differs from datasets.json")
    print(f"{len(shards)} sub-datasets, {n_stored:,} stored series", flush=True)

    starts = np.full(n_stored, np.nan)
    n = 0  # replayed series count
    t0 = time.time()

    def read_shard(path: str, budget: int, state: dict, base: int):
        """Replay one shard. Return its records; the caller commits them."""
        rng.bit_generator.state = state
        recs, got, pos = [], 0, base
        with fs.open(f"datasets/{REPO}/{path}", "rb") as f:
            pf = pq.ParquetFile(f)
            for rg in rng.permutation(pf.metadata.num_row_groups):
                table = pf.read_row_group(int(rg), columns=["freq", "start", "target"])
                freqs = table.column("freq").to_pylist()
                start_ms = table.column("start").cast(pa.int64()).to_pylist()
                for item, freq, ms in zip(
                    table.column("target").to_pylist(), freqs, start_ms, strict=True
                ):
                    val = rng.random() < args.val_frac
                    for variate in item:
                        raw = np.asarray(variate, dtype=np.float32)
                        x = trim_nan(raw)
                        if x.size < MIN_LEN or not np.isfinite(x).any():
                            continue
                        steps = int(np.flatnonzero(np.isfinite(raw))[0])
                        if x.size > args.max_series_len:
                            crop = rng.integers(0, x.size - args.max_series_len + 1)
                            x = x[crop : crop + args.max_series_len]
                            steps += int(crop)
                        recs.append((pos, x.size, val, x[0], x[-1], first_stamp(ms, freq, steps)))
                        pos += 1
                        got += x.size
                    if got >= budget:
                        break
                if got >= budget:
                    break
        return recs

    for ds_id, (name, files) in enumerate(shards.items()):
        picked = rng.choice(files, size=min(args.max_shards, len(files)), replace=False)
        budget = args.points_per_dataset // len(picked)
        n_ds = 0
        for path in picked:
            state = rng.bit_generator.state
            recs = retry(lambda: read_shard(path, budget, state, n))  # noqa: B023
            for pos, size, val, first, last, stamp in recs:
                if pos >= n_stored:
                    fail(f"replay passed the stored series count {n_stored}")
                if s_ds[pos] != ds_id or bool(s_val[pos]) != bool(val):
                    fail(f"series {pos}: dataset or is_val flag differs")
                if size != s_len[pos]:
                    fail(f"series {pos}: replayed length {size} != stored {s_len[pos]}")
                o = int(s_off[pos])
                stored = values[o], values[o + size - 1]
                if not np.array_equal([first, last], stored, equal_nan=True):
                    fail(f"series {pos}: first or last value differs")
                starts[pos] = stamp
            n += len(recs)
            n_ds += len(recs)
        print(
            f"[{ds_id + 1}/{len(shards)}] {name} series={n_ds} t={time.time() - t0:.0f}s",
            flush=True,
        )

    if n != n_stored:
        fail(f"replayed {n} series, index.npz has {n_stored}")

    np.save(out / "start.npy", starts)
    year = pd.to_datetime(starts, unit="s", errors="coerce").year.to_numpy()
    valid = np.isfinite(starts)
    placeholder = valid & ((year < 1975) | (year > 2026))
    per_ds = {}
    for i, name in enumerate(names):
        m = s_ds == i
        v = int((m & valid).sum())
        per_ds[name] = {
            "series": int(m.sum()),
            "valid": v,
            "placeholder_share": float((m & placeholder).sum() / v) if v else None,
        }
    meta = {"series": n_stored, "valid": int(valid.sum()), "datasets": per_ds}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(
        f"done: {n_stored:,} series, {int(valid.sum()):,} valid, t={time.time() - t0:.0f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
