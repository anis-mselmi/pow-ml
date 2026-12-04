"""Build a quiz_answers snapshot for pow-skill from the events table of a read-only extract.

Each quiz_answer event becomes one answer: actor_id is the engineer key, created_at is answered_at.
Reads DATABASE_URL_READONLY from the environment. Writes a derived snapshot with its own manifest.
"""

import argparse
import os
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text

from pow_ml.data.extract import write_frames

QUERY = text(
    "SELECT actor_id AS engineer_id, payload->>'question_id' AS question_id, payload->>'skill' AS skill, "
    "(payload->>'difficulty')::int AS difficulty, (payload->>'correct')::boolean AS correct, "
    "created_at AS answered_at FROM events_event WHERE type = 'quiz_answer' ORDER BY created_at, id"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    url = os.environ.get("DATABASE_URL_READONLY")
    if not url:
        raise SystemExit("DATABASE_URL_READONLY is not set")

    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            conn.execute(text("SET TRANSACTION READ ONLY"))
            frame = pd.read_sql(QUERY, conn)
    finally:
        engine.dispose()

    manifest = write_frames({"quiz_answers": frame}, args.out, is_synthetic=True)
    print(f"snapshot_hash: {manifest.snapshot_hash}")
    print(f"quiz_answers: {len(frame)} rows, {frame['engineer_id'].nunique()} engineers")


if __name__ == "__main__":
    main()
