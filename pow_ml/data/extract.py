"""Read-only snapshot of POW tables into versioned Parquet files with a sha256 manifest."""

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from sqlalchemy import Connection, create_engine, text

# Default names are the Django tables of the POW app (contract request #7). Override with the tables argument.
SNAPSHOT_TABLES = (
    "events_event",
    "accounts_engineerprofile",
    "challenges_challenge",
    "challenges_application",
    "submissions_submission",
    "submissions_evaluation",
    "submissions_evidencecheck",
    "quizzes_quizanswer",
)


@dataclass(frozen=True)
class TableEntry:
    name: str
    rows: int
    sha256: str
    file: str


@dataclass(frozen=True)
class Manifest:
    created_at: str
    snapshot_hash: str
    tables: tuple[TableEntry, ...]
    is_synthetic: bool

    def to_json(self) -> str:
        return json.dumps(
            {
                "created_at": self.created_at,
                "snapshot_hash": self.snapshot_hash,
                "is_synthetic": self.is_synthetic,
                "tables": [t.__dict__ for t in self.tables],
            },
            indent=2,
        )


def _enforce_read_only(conn: Connection) -> None:
    if conn.dialect.name == "postgresql":
        conn.execute(text("SET TRANSACTION READ ONLY"))
        status = conn.execute(text("SELECT current_setting('transaction_read_only')")).scalar()
        if status != "on":
            raise RuntimeError("could not open a read-only transaction")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_snapshot(
    database_url: str,
    out_dir: Path,
    *,
    include_synthetic: bool,
    tables: tuple[str, ...] = SNAPSHOT_TABLES,
) -> Manifest:
    """Copy the given tables from a read-only connection into out_dir as Parquet with a manifest.json.

    Only synthetic-inclusive extracts are supported for now: filtering out synthetic rows needs the
    user-to-profile link, which the extract does not yet read. The manifest records the label so the
    serving layer never treats a snapshot that contains synthetic rows as real.
    """
    if not include_synthetic:
        raise NotImplementedError("real-only extract is not implemented; pass include_synthetic=True")
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = create_engine(database_url)
    entries: list[TableEntry] = []
    try:
        with engine.connect() as conn:
            _enforce_read_only(conn)
            for table in tables:
                frame = pd.read_sql(text(f'SELECT * FROM "{table}"'), conn)
                path = out_dir / f"{table}.parquet"
                frame.to_parquet(path, index=False)
                entries.append(TableEntry(name=table, rows=len(frame), sha256=_file_sha256(path), file=path.name))
    finally:
        engine.dispose()
    return _write_manifest(out_dir, entries, is_synthetic=include_synthetic)


def write_frames(frames: dict[str, pd.DataFrame], out_dir: Path, is_synthetic: bool) -> Manifest:
    """Write in-memory frames (used for synthetic snapshots) with the same manifest format."""
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for table, frame in frames.items():
        path = out_dir / f"{table}.parquet"
        frame.to_parquet(path, index=False)
        entries.append(TableEntry(name=table, rows=len(frame), sha256=_file_sha256(path), file=path.name))
    return _write_manifest(out_dir, entries, is_synthetic=is_synthetic)


def _write_manifest(out_dir: Path, entries: list[TableEntry], is_synthetic: bool) -> Manifest:
    combined = hashlib.sha256("".join(f"{e.name}:{e.sha256}" for e in entries).encode()).hexdigest()
    manifest = Manifest(
        created_at=datetime.now(UTC).isoformat(),
        snapshot_hash=combined,
        tables=tuple(entries),
        is_synthetic=is_synthetic,
    )
    (out_dir / "manifest.json").write_text(manifest.to_json(), encoding="utf-8")
    return manifest


def load_snapshot(out_dir: Path) -> tuple[Manifest, dict[str, pd.DataFrame]]:
    """Load a snapshot, verifying every table's sha256 against the manifest."""
    raw = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    entries = tuple(TableEntry(**t) for t in raw["tables"])
    manifest = Manifest(
        created_at=raw["created_at"],
        snapshot_hash=raw["snapshot_hash"],
        tables=entries,
        is_synthetic=raw["is_synthetic"],
    )
    frames: dict[str, pd.DataFrame] = {}
    for entry in entries:
        path = out_dir / entry.file
        if _file_sha256(path) != entry.sha256:
            raise ValueError(f"checksum mismatch for {entry.name}")
        frames[entry.name] = pd.read_parquet(path)
    return manifest, frames
