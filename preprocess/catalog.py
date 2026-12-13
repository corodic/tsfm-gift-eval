"""Describe the GiftEvalPretrain Parquet files from their footers only.

A footer holds the number of series and the number of target values of each row group, so the
catalog describes the 878 GB dataset for a few kB per file. The sampler uses it to choose row groups.

Usage: uv run python -m preprocess.catalog [--max-files-per-subset 4]
"""

import argparse
import json
import sys
import time
import urllib.request
import zlib
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

from preprocess.frequency import family_of

REPO_ID = "theforecastingcompany/GiftEvalPretrain"
REVISION = "a48e0a0021b5d9624ea2e6cfb8ff11fec53fa6c7"
INFO_URL = f"https://datasets-server.huggingface.co/info?dataset={REPO_ID}"
RETRY_DELAYS_S = (2, 5, 15)


@dataclass(frozen=True)
class RowGroup:
    subset: str
    family: str
    path: str
    row_group: int
    num_rows: int
    num_values: int
    compressed_bytes: int


def row_groups_from_metadata(path: str, metadata: pq.FileMetaData) -> list[RowGroup]:
    """Return one RowGroup per row group; num_values counts the leaf floats of `target` (variates x steps)."""
    subset = path.split("/")[0]
    target_columns = [
        index for index in range(metadata.num_columns) if metadata.schema.column(index).path.startswith("target.")
    ]
    groups = []
    for index in range(metadata.num_row_groups):
        group = metadata.row_group(index)
        groups.append(
            RowGroup(
                subset=subset,
                family=family_of(subset),
                path=path,
                row_group=index,
                num_rows=group.num_rows,
                num_values=sum(group.column(column).num_values for column in target_columns),
                compressed_bytes=sum(group.column(column).total_compressed_size for column in range(group.num_columns)),
            ),
        )
    return groups


def choose_files(subset: str, paths: list[str], max_files: int, seed: int) -> list[str]:
    """Pick at most `max_files` shards of a subset, the same ones for a given seed."""
    if len(paths) <= max_files:
        return sorted(paths)
    rng = np.random.default_rng([seed, zlib.crc32(subset.encode())])
    return sorted(rng.choice(sorted(paths), size=max_files, replace=False).tolist())


def subset_table(
    groups: list[RowGroup],
    file_sizes: dict[str, int],
    series_counts: dict[str, int],
) -> pd.DataFrame:
    """Summarise each subset: exact series count, and total values extrapolated from the footers that were read."""
    files_by_subset: dict[str, list[str]] = defaultdict(list)
    for path in file_sizes:
        files_by_subset[path.split("/")[0]].append(path)
    frame = pd.DataFrame([asdict(group) for group in groups])
    read = frame.groupby("subset").agg(
        rows_read=("num_rows", "sum"),
        values_read=("num_values", "sum"),
        files_read=("path", "nunique"),
    )
    rows = []
    for subset, paths in sorted(files_by_subset.items()):
        rows_read, values_read, files_read = read.loc[subset, ["rows_read", "values_read", "files_read"]]
        all_read = files_read == len(paths)
        n_series = int(rows_read) if all_read else series_counts.get(subset)
        if n_series is None:
            raise ValueError(f"no exact series count for partly read subset {subset}")
        values_per_series = values_read / rows_read
        rows.append({
            "subset": subset,
            "family": family_of(subset),
            "n_files": len(paths),
            "files_read": int(files_read),
            "bytes": sum(file_sizes[path] for path in paths),
            "n_series": n_series,
            "values_per_series": values_per_series,
            "total_values": round(values_per_series * n_series),
            "total_values_exact": bool(all_read),
        })
    return pd.DataFrame(rows)


def _with_retry[T](action: Callable[[], T]) -> T:
    for delay in RETRY_DELAYS_S:
        try:
            return action()
        except OSError as error:
            print(f"retry in {delay}s after: {error}", file=sys.stderr)
            time.sleep(delay)
    return action()


def _read_footer(fs: HfFileSystem, path: str) -> list[RowGroup]:
    def read() -> list[RowGroup]:
        with fs.open(f"datasets/{REPO_ID}@{REVISION}/{path}", "rb", block_size=64 * 1024) as handle:
            return row_groups_from_metadata(path, pq.read_metadata(handle))

    return _with_retry(read)


def _series_counts() -> dict[str, int]:
    with urllib.request.urlopen(INFO_URL, timeout=60) as response:  # noqa: S310 (fixed https URL)
        info = json.load(response)["dataset_info"]
    return {name: entry["splits"]["train"]["num_examples"] for name, entry in info.items() if name != "default"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("data/catalog"))
    parser.add_argument("--max-files-per-subset", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args(argv)

    entries = HfApi().list_repo_tree(REPO_ID, repo_type="dataset", revision=REVISION, recursive=True)
    file_sizes = {entry.path: entry.size for entry in entries if entry.path.endswith(".parquet")}
    paths_by_subset: dict[str, list[str]] = defaultdict(list)
    for path in file_sizes:
        paths_by_subset[path.split("/")[0]].append(path)
    chosen = [
        path
        for subset, paths in sorted(paths_by_subset.items())
        for path in choose_files(subset, paths, args.max_files_per_subset, args.seed)
    ]
    print(f"{len(file_sizes)} files in {len(paths_by_subset)} subsets; reading {len(chosen)} footers", file=sys.stderr)

    fs = HfFileSystem()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        groups = [
            group for file_groups in pool.map(lambda path: _read_footer(fs, path), chosen) for group in file_groups
        ]

    subsets = subset_table(groups, file_sizes, _series_counts())
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([asdict(group) for group in groups]).to_parquet(args.out / "row_groups.parquet", index=False)
    subsets.to_parquet(args.out / "subsets.parquet", index=False)
    print(
        f"{subsets.n_series.sum():,} series, ~{subsets.total_values.sum() / 1e9:.1f} B values, "
        f"{subsets.bytes.sum() / 1e9:.1f} GB -> {args.out}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
