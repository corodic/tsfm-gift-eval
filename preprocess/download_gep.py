"""Download a stratified slice of GiftEvalPretrain into one flat float32 file.

Every sub-dataset contributes at most `--points-per-dataset` points, read from up to
`--max-shards` random shards, so small and large sources both appear in the slice.
Multivariate targets are split into univariate series (channel independence).
The train/validation split is by item, so the variates of one item never straddle it.

Output (in --out):
  values.f32     all series, back to back, float32 (NaN kept for missing values)
  index.npz      offset, length, dataset id and is_val flag for each series
  datasets.json  name, frequency, series and point counts for each sub-dataset
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

REPO = "theforecastingcompany/GiftEvalPretrain"
MIN_LEN = 16


def list_shards() -> dict[str, list[str]]:
    shards: dict[str, list[str]] = defaultdict(list)
    for f in HfApi().list_repo_tree(REPO, repo_type="dataset", recursive=True):
        if f.path.endswith(".parquet"):
            shards[f.path.split("/")[0]].append(f.path)
    return {k: sorted(v) for k, v in sorted(shards.items())}


def trim_nan(x: np.ndarray) -> np.ndarray:
    ok = np.flatnonzero(np.isfinite(x))
    return x[ok[0] : ok[-1] + 1] if ok.size else x[:0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/gep")
    # --max-points 15000000 gives about 1.5 to 2B points; pass the same flags to make_gep_ts.py.
    ap.add_argument("--points-per-dataset", "--max-points", type=int, default=3_000_000)
    ap.add_argument("--max-series-len", type=int, default=20_000)
    ap.add_argument("--max-shards", type=int, default=3)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    fs = HfFileSystem()
    shards = list_shards()
    print(f"{len(shards)} sub-datasets", flush=True)

    offsets, lengths, ds_ids, is_val = [], [], [], []
    meta = []
    offset = 0
    t0 = time.time()
    with open(out / "values.f32", "wb") as fout:
        for ds_id, (name, files) in enumerate(shards.items()):
            picked = rng.choice(files, size=min(args.max_shards, len(files)), replace=False)
            budget = args.points_per_dataset // len(picked)
            n_series = n_points = 0
            freq = None
            for path in picked:
                got = 0
                with fs.open(f"datasets/{REPO}/{path}", "rb") as f:
                    pf = pq.ParquetFile(f)
                    for rg in rng.permutation(pf.metadata.num_row_groups):
                        table = pf.read_row_group(int(rg), columns=["freq", "target"])
                        freq = freq or table.column("freq")[0].as_py()
                        for item in table.column("target").to_pylist():
                            val = rng.random() < args.val_frac
                            for variate in item:
                                x = trim_nan(np.asarray(variate, dtype=np.float32))
                                if x.size < MIN_LEN or not np.isfinite(x).any():
                                    continue
                                if x.size > args.max_series_len:
                                    start = rng.integers(0, x.size - args.max_series_len + 1)
                                    x = x[start : start + args.max_series_len]
                                x.tofile(fout)
                                offsets.append(offset)
                                lengths.append(x.size)
                                ds_ids.append(ds_id)
                                is_val.append(val)
                                offset += x.size
                                got += x.size
                                n_series += 1
                                n_points += x.size
                            if got >= budget:
                                break
                        if got >= budget:
                            break
            meta.append(
                {"id": ds_id, "name": name, "freq": freq, "series": n_series, "points": n_points}
            )
            print(
                f"[{ds_id + 1}/{len(shards)}] {name} freq={freq} series={n_series} "
                f"points={n_points:,} total={offset:,} t={time.time() - t0:.0f}s",
                flush=True,
            )

    np.savez(
        out / "index.npz",
        offset=np.asarray(offsets, np.int64),
        length=np.asarray(lengths, np.int64),
        dataset=np.asarray(ds_ids, np.int32),
        is_val=np.asarray(is_val, bool),
    )
    (out / "datasets.json").write_text(json.dumps(meta, indent=1))
    print(f"done: {len(offsets):,} series, {offset:,} points", flush=True)


if __name__ == "__main__":
    main()
