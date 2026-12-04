"""Extract a read-only snapshot of the POW tables to Parquet. Reads DATABASE_URL_READONLY from the environment."""

import argparse
import os
import time
from pathlib import Path

from pow_ml.data.extract import extract_snapshot

POW_TABLES = (
    "accounts_engineerprofile",
    "challenges_challenge",
    "challenges_application",
    "submissions_submission",
    "quizzes_quizanswer",
    "events_event",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--include-synthetic", action="store_true", required=True)
    args = parser.parse_args()

    url = os.environ.get("DATABASE_URL_READONLY")
    if not url:
        raise SystemExit("DATABASE_URL_READONLY is not set")

    start = time.perf_counter()
    manifest = extract_snapshot(url, args.out, include_synthetic=args.include_synthetic, tables=POW_TABLES)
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
