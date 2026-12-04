"""Extract a read-only snapshot of the POW tables to Parquet. Reads DATABASE_URL_READONLY from the environment."""

import argparse
import os
import time
from pathlib import Path

from pow_ml.data.extract import SNAPSHOT_TABLES, extract_snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--include-synthetic", action="store_true", required=True)
    parser.add_argument(
        "--tables",
        type=lambda raw: tuple(name.strip() for name in raw.split(",") if name.strip()),
        default=SNAPSHOT_TABLES,
        help="comma-separated table names; default is the POW Django tables",
    )
    args = parser.parse_args()

    url = os.environ.get("DATABASE_URL_READONLY")
    if not url:
        raise SystemExit("DATABASE_URL_READONLY is not set")

    start = time.perf_counter()
    manifest = extract_snapshot(url, args.out, include_synthetic=args.include_synthetic, tables=args.tables)
    seconds = time.perf_counter() - start

    total_bytes = sum(p.stat().st_size for p in args.out.glob("*.parquet"))
    print(f"snapshot_hash: {manifest.snapshot_hash}")
    print(f"is_synthetic: {manifest.is_synthetic}")
    print(f"duration_seconds: {seconds:.1f}")
    print(f"parquet_bytes: {total_bytes}")
    for entry in manifest.tables:
        print(f"{entry.name}: {entry.rows} rows")


if __name__ == "__main__":
    main()
