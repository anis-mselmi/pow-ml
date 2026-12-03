"""Artifact metadata shared by every model: versions, data snapshot, metrics and the synthetic flag."""

import json
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pow_ml import FEATURE_SCHEMA_VERSION, __version__


@dataclass(frozen=True)
class ArtifactMetadata:
    name: str
    model_version: str
    package_version: str
    feature_schema_version: int
    training_snapshot_hash: str | None
    metrics: dict[str, float | str] = field(default_factory=dict)
    synthetic: bool = True
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    git_sha: str | None = field(default_factory=lambda: _git_sha())

    @classmethod
    def new(
        cls,
        name: str,
        model_version: str,
        training_snapshot_hash: str | None,
        metrics: dict[str, float | str],
        synthetic: bool,
    ) -> "ArtifactMetadata":
        return cls(
            name=name,
            model_version=model_version,
            package_version=__version__,
            feature_schema_version=FEATURE_SCHEMA_VERSION,
            training_snapshot_hash=training_snapshot_hash,
            metrics=metrics,
            synthetic=synthetic,
        )


def _git_sha() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def write_metadata(directory: Path, metadata: ArtifactMetadata) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "metadata.json").write_text(json.dumps(asdict(metadata), indent=2), encoding="utf-8")


def read_metadata(directory: Path) -> ArtifactMetadata:
    raw: dict[str, Any] = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    return ArtifactMetadata(**raw)
