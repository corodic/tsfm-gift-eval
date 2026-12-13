"""Download a seeded random sample of series for each dataset family.

The smallest unit that Parquet can read is a row group (about 100 MB here), so the sampler picks
random row groups from the catalog until the family has enough series or its byte budget is spent,
then keeps a uniform random subset of the series it read. Writes data/sample/<family>.parquet.

Usage: uv run python -m preprocess.sample [--series-per-family 200] [--budget-mb 250]
"""

import argparse
import sys
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from preprocess.catalog import REPO_ID, REVISION, RowGroup


def family_rng(family: str, seed: int) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(family.encode())])


def plan_family(
    groups: list[RowGroup],
    series_target: int,
    min_row_groups: int,
    budget_bytes: int,
    rng: np.random.Generator,
) -> list[RowGroup]:
    """Pick row groups in random order until the family has `series_target` series from at least
    `min_row_groups` row groups. Always pick one; skip any later one that would exceed the budget."""
    chosen: list[RowGroup] = []
    rows = spent = 0
    for index in rng.permutation(len(groups)):
        group = groups[index]
        if chosen and spent + group.compressed_bytes > budget_bytes:
            continue
        chosen.append(group)
        rows += group.num_rows
        spent += group.compressed_bytes
        if rows >= series_target and len(chosen) >= min_row_groups:
            break
    return chosen


def pick_rows(n_rows: int, series_target: int, rng: np.random.Generator) -> np.ndarray:
    return np.sort(rng.choice(n_rows, size=min(n_rows, series_target), replace=False))


def _read_family(fs: HfFileSystem, plan: list[RowGroup], series_target: int, rng: np.random.Generator) -> pa.Table:
    tables = []
    for group in plan:
        with fs.open(f"datasets/{REPO_ID}@{REVISION}/{group.path}", "rb") as handle:
            tables.append(pq.ParquetFile(handle).read_row_group(group.row_group))
    table = pa.concat_tables(tables)
    return table.take(pick_rows(table.num_rows, series_target, rng))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--catalog", type=Path, default=Path("data/catalog/row_groups.parquet"))
    parser.add_argument("--out", type=Path, default=Path("data/sample"))
    parser.add_argument("--series-per-family", type=int, default=200)
    parser.add_argument("--min-row-groups", type=int, default=3)
    parser.add_argument("--budget-mb", type=int, default=250)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)

    groups_by_family: dict[str, list[RowGroup]] = defaultdict(list)
    for record in pd.read_parquet(args.catalog).to_dict("records"):
        groups_by_family[record["family"]].append(RowGroup(**record))
    plans = {
        family: plan_family(
            groups,
            args.series_per_family,
            args.min_row_groups,
            args.budget_mb * 1_000_000,
            family_rng(family, args.seed),
        )
        for family, groups in sorted(groups_by_family.items())
    }
    total_bytes = sum(group.compressed_bytes for plan in plans.values() for group in plan)
    print(f"{len(plans)} families, {total_bytes / 1e9:.2f} GB of row groups to read", file=sys.stderr)

    args.out.mkdir(parents=True, exist_ok=True)
    fs = HfFileSystem()

    def sample_family(family: str) -> str:
        target = args.out / f"{family}.parquet"
        if not target.exists():
            # The row-pick generator is separate from the planning one, so a rerun picks the same rows.
            table = _read_family(fs, plans[family], args.series_per_family, family_rng(family, args.seed + 1))
            pq.write_table(table, target, compression="zstd")
        return family

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for done, family in enumerate(pool.map(sample_family, plans), start=1):
            print(f"[{done}/{len(plans)}] {family}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
