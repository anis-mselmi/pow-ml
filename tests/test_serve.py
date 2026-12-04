import dataclasses
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from pow_ml import FEATURE_SCHEMA_VERSION
from pow_ml.artifacts import ArtifactMetadata, write_metadata
from pow_ml.data.splits import time_split
from pow_ml.data.synthetic import SyntheticDataset, generate
from pow_ml.models.skill_irt import SkillIRT
from pow_ml.schemas import QuizAnswerIn
from pow_ml.serve import EMBED_BASE_REVISION, load_all
from tests.factories import challenge, engineer, skill

ALL_NONE: dict[str, str | None] = {"skill": None, "embed": None, "rank": None, "score": None}


@pytest.fixture(scope="module")
def trained() -> tuple[SkillIRT, SyntheticDataset]:
    data = generate(seed=4, n_engineers=40, n_challenges=8, n_days=120, impressions_per_engineer=4)
    split = time_split(data.quiz_answers, "answered_at")
    model = SkillIRT(seed=0)
    model.fit(split.train, split.validation)
    return model, data


def _write_skill(
    root: Path,
    revision: str,
    model: SkillIRT,
    *,
    synthetic: bool,
    name: str = "pow-skill",
    feature_schema_version: int = FEATURE_SCHEMA_VERSION,
) -> None:
    directory = root / "pow-skill" / revision
    model.save(directory)
    meta = ArtifactMetadata.new(
        name=name,
        model_version=f"pow-skill-test-{revision}",
        training_snapshot_hash=None,
        metrics={"test": 1.0},
        synthetic=synthetic,
    )
    write_metadata(directory, dataclasses.replace(meta, feature_schema_version=feature_schema_version))


def _answers(frame: pd.DataFrame, engineer_id: str) -> list[QuizAnswerIn]:
    rows: list[dict[Any, Any]] = frame[frame["engineer_id"] == engineer_id].to_dict("records")
    return [
        QuizAnswerIn(
            engineer_id=str(r["engineer_id"]),
            question_id=str(r["question_id"]),
            skill=str(r["skill"]),
            difficulty=int(r["difficulty"]),
            correct=bool(r["correct"]),
            time_ms=1000,
        )
        for r in rows
    ]


def test_synthetic_artifact_is_never_served(trained: tuple[SkillIRT, SyntheticDataset], tmp_path: Path) -> None:
    model, _ = trained
    _write_skill(tmp_path, "v1", model, synthetic=True)
    status = load_all({**ALL_NONE, "skill": "v1"}, tmp_path).components["skill"]
    assert status.enabled is False
    assert "synthetic" in status.reason


def test_incompatible_feature_schema_is_disabled(trained: tuple[SkillIRT, SyntheticDataset], tmp_path: Path) -> None:
    model, _ = trained
    _write_skill(tmp_path, "v1", model, synthetic=False, feature_schema_version=FEATURE_SCHEMA_VERSION + 1)
    status = load_all({**ALL_NONE, "skill": "v1"}, tmp_path).components["skill"]
    assert status.enabled is False
    assert "incompatible feature_schema_version" in status.reason


def test_corrupt_model_file_is_disabled_not_raised(trained: tuple[SkillIRT, SyntheticDataset], tmp_path: Path) -> None:
    model, _ = trained
    _write_skill(tmp_path, "v1", model, synthetic=False)
    (tmp_path / "pow-skill" / "v1" / "model.npz").write_bytes(b"not a numpy archive")
    status = load_all({**ALL_NONE, "skill": "v1"}, tmp_path).components["skill"]
    assert status.enabled is False
    assert "failed to load" in status.reason


def test_wrong_artifact_name_is_disabled(trained: tuple[SkillIRT, SyntheticDataset], tmp_path: Path) -> None:
    model, _ = trained
    _write_skill(tmp_path, "v1", model, synthetic=False, name="pow-rank")
    status = load_all({**ALL_NONE, "skill": "v1"}, tmp_path).components["skill"]
    assert status.enabled is False
    assert "expected pow-skill" in status.reason


def test_real_flagged_artifact_serves_skill_levels(trained: tuple[SkillIRT, SyntheticDataset], tmp_path: Path) -> None:
    """Built with synthetic=False only to exercise the enabled path. No real model has been trained yet."""
    model, data = trained
    frame = data.quiz_answers
    _write_skill(tmp_path, "v1", model, synthetic=False)
    predictor = load_all({**ALL_NONE, "skill": "v1"}, tmp_path)
    status = predictor.components["skill"]
    assert status.enabled is True and status.source == "model"

    engineer_id = str(frame["engineer_id"].iloc[0])
    result = predictor.skill_levels(engineer_id, _answers(frame, engineer_id))
    assert result.source == "model"
    assert result.model_version == "pow-skill-test-v1"
    assert result.levels
    assert all(0.0 <= v <= 1.0 for v in result.levels.values())
    assert predictor.info()["skill_source"] == "model"


def test_model_error_falls_back_to_rules_and_logs(
    trained: tuple[SkillIRT, SyntheticDataset],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    model, data = trained
    frame = data.quiz_answers
    _write_skill(tmp_path, "v1", model, synthetic=False)
    predictor = load_all({**ALL_NONE, "skill": "v1"}, tmp_path)

    def boom(self: SkillIRT, answers: pd.DataFrame) -> dict[str, dict[str, float]]:
        raise RuntimeError("simulated inference failure")

    monkeypatch.setattr(SkillIRT, "infer", boom)
    engineer_id = str(frame["engineer_id"].iloc[0])
    with caplog.at_level(logging.WARNING, logger="pow_ml.serve"):
        result = predictor.skill_levels(engineer_id, _answers(frame, engineer_id))
    assert result.source == "rules"
    assert any("skill model failed" in r.getMessage() for r in caplog.records)


def test_served_skill_levels_match_direct_inference(trained: tuple[SkillIRT, SyntheticDataset], tmp_path: Path) -> None:
    model, data = trained
    frame = data.quiz_answers
    _write_skill(tmp_path, "v1", model, synthetic=False)
    predictor = load_all({**ALL_NONE, "skill": "v1"}, tmp_path)
    engineer_id = str(frame["engineer_id"].iloc[0])
    direct = model.infer(frame[frame["engineer_id"] == engineer_id])[engineer_id]
    served = predictor.skill_levels(engineer_id, _answers(frame, engineer_id)).levels
    for key, value in direct.items():
        assert served[key] == pytest.approx(value)


@pytest.mark.serve
def test_embed_base_revision_loads_and_scores_similarity(tmp_path: Path) -> None:
    pytest.importorskip("sentence_transformers")
    predictor = load_all({**ALL_NONE, "embed": EMBED_BASE_REVISION}, tmp_path)
    status = predictor.components["embed"]
    assert status.enabled is True
    assert status.model_version == EMBED_BASE_REVISION
    eng = engineer("e-1", skills=[skill("Python", 4)], specialization="Backend", interests=["Backend"])
    chal = challenge("c-1", technologies=["Python"], category="Backend")
    value = predictor.similarity(eng, chal)
    assert value is not None and -1.0 <= value <= 1.0


@pytest.mark.slow
def test_rules_ranking_60_challenges_p95_under_150ms(tmp_path: Path) -> None:
    predictor = load_all(ALL_NONE, tmp_path)
    eng = engineer("e-1", skills=[skill("Python", 4), skill("SQL", 3)], specialization="Backend", interests=["Backend"])
    challenges = [challenge(f"c-{i}", technologies=["Python", "SQL", "Docker"], category="Backend") for i in range(60)]
    timings: list[float] = []
    for _ in range(40):
        start = time.perf_counter()
        predictor.rank(eng, challenges)
        timings.append((time.perf_counter() - start) * 1000)
    assert float(np.percentile(timings, 95)) < 150.0
