import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")

from pow_ml.artifacts import ArtifactMetadata, write_metadata
from pow_ml.data.scoring import ScoreFrame, snapshot_score_frame, synthetic_score_frame
from pow_ml.data.splits import time_split
from pow_ml.data.synthetic import generate
from pow_ml.features.submission import SUBMISSION_FEATURE_NAMES, submission_features
from pow_ml.models.score import MIN_DIFFS_FOR_CODE, ScoreModel
from pow_ml.schemas import RUBRIC_CRITERIA, RUBRIC_MAX, SubmissionEvidence, SubmissionIn
from pow_ml.serve import SYNTHETIC_SUFFIX, load_all
from tests.factories import challenge

pytestmark = pytest.mark.serve
ALL_NONE: dict[str, str | None] = {"skill": None, "embed": None, "rank": None, "score": None}


@pytest.fixture(scope="module")
def frame() -> ScoreFrame:
    return synthetic_score_frame(generate(seed=4, n_engineers=150, n_challenges=40))


@pytest.fixture(scope="module")
def trained(frame: ScoreFrame) -> ScoreModel:
    split = time_split(frame.rows, "submitted_at")
    return ScoreModel(params={"n_estimators": 30}).fit(split.train)


def _submission(**evidence: object) -> SubmissionIn:
    return SubmissionIn(
        id="s-1",
        challenge=challenge("c-1", technologies=["Python", "Docker"], category="Backend"),
        engineer_id="e-1",
        explanation="- Added tests with pytest\n- Chose a cache instead of a queue because it is simpler",
        evidence=SubmissionEvidence(has_figma=False, **evidence),
    )


def test_unknown_evidence_stays_missing_not_zero() -> None:
    features = submission_features(_submission(commits=4))
    assert list(features) == list(SUBMISSION_FEATURE_NAMES)
    assert features["commits"] == 4.0
    assert math.isnan(features["lines_added"]) and math.isnan(features["tests_pass_ratio"])
    assert features["explanation_has_list"] == 1.0 and features["explanation_mentions_tests"] == 1.0
    assert features["explanation_mentions_tradeoffs"] == 1.0 and features["challenge_n_technologies"] == 2.0


def test_drafts_stay_on_the_rubric_scale_with_a_confidence(
    trained: ScoreModel, frame: ScoreFrame, tmp_path: Path
) -> None:
    drafts, confidence = trained.predict(frame.rows.head(20))
    assert list(drafts.columns) == list(RUBRIC_CRITERIA)
    assert ((drafts >= 0) & (drafts <= RUBRIC_MAX)).all().all()
    assert ((confidence >= 0) & (confidence <= 1)).all()
    trained.save(tmp_path)
    again, _ = ScoreModel.load(tmp_path).predict(frame.rows.head(20))
    assert np.allclose(drafts.to_numpy(), again.to_numpy())


def test_code_features_are_used_only_with_enough_diffs(frame: ScoreFrame, tmp_path: Path) -> None:
    rows = frame.rows.head(MIN_DIFFS_FOR_CODE + 10)
    diffs: list[str | None] = [f"+ def f{i}(): return {i}" if i % 10 else None for i in range(len(rows))]

    def encoder(texts: list[str]) -> np.ndarray:
        rng = np.random.default_rng(len(texts))
        return rng.normal(size=(len(texts), 48))

    model = ScoreModel(params={"n_estimators": 10}).fit(rows, diffs, encoder)
    assert 0 < model.code_dims <= 32
    drafts, _ = model.predict(rows.head(5), diffs[:5], encoder)
    assert len(drafts) == 5
    model.save(tmp_path)
    assert ScoreModel.load(tmp_path).code_dims == model.code_dims
    assert ScoreModel(params={"n_estimators": 10}).fit(rows.head(10), diffs[:10], encoder).code_dims == 0


def test_snapshot_rows_use_the_latest_evaluation_in_steps_of_twenty() -> None:
    steps = {c: 4 for c in RUBRIC_CRITERIA}
    submissions = pd.DataFrame(
        [
            {
                "id": 1,
                "challenge_id": 7,
                "engineer_id": 3,
                "explanation": "Fixed it",
                "figma_url": "",
                "submitted_at": pd.Timestamp("2026-11-01T00:00Z"),
            }
        ]
    )
    evaluations = pd.DataFrame(
        [
            {
                "submission_id": 1,
                "scores": {c: 2 for c in RUBRIC_CRITERIA},
                "created_at": pd.Timestamp("2026-11-02T00:00Z"),
            },
            {"submission_id": 1, "scores": steps, "created_at": pd.Timestamp("2026-11-05T00:00Z")},
        ]
    )
    challenges = pd.DataFrame(
        [
            {
                "id": 7,
                "title": "t",
                "summary": "s",
                "description": "d",
                "technologies": ["Python"],
                "field": "Backend",
                "difficulty": "advanced",
                "max_effort_hours": 10,
            }
        ]
    )
    evidence = pd.DataFrame(
        [
            {
                "submission_id": 1,
                "kind": "github-pr",
                "result": {"commits": {"total": 6}},
                "checked_at": pd.Timestamp("2026-11-01T01:00Z"),
            }
        ]
    )
    built = snapshot_score_frame(submissions, evaluations, challenges, evidence)
    row = built.rows.iloc[0]
    assert row["correctness"] == 80.0 and row["commits"] == 6.0 and row["challenge_difficulty"] == 3.0


def _write(model: ScoreModel, root: Path, revision: str, synthetic: bool) -> None:
    directory = root / "pow-score" / revision
    model.save(directory)
    write_metadata(
        directory, ArtifactMetadata.new("pow-score", f"pow-score-test-{revision}", None, {}, synthetic=synthetic)
    )


def test_synthetic_score_artifact_is_never_served(trained: ScoreModel, tmp_path: Path) -> None:
    _write(trained, tmp_path, "v1", synthetic=True)
    predictor = load_all({**ALL_NONE, "score": "v1"}, tmp_path)
    assert predictor.components["score"].enabled is False
    assert predictor.score(_submission()).draft is None


def test_real_score_artifact_returns_an_advisory_draft_and_falls_back_on_error(
    trained: ScoreModel, tmp_path: Path
) -> None:
    _write(trained, tmp_path, "v2", synthetic=False)
    predictor = load_all({**ALL_NONE, "score": "v2"}, tmp_path)
    result = predictor.score(_submission(commits=3))
    assert result.source == "model" and result.draft is not None and result.confidence is not None
    assert result.model_version == "pow-score-test-v2"

    class Broken:
        def predict(self, *_: object) -> None:
            raise RuntimeError("boom")

    predictor._score = type(predictor._score)(model=Broken(), encoder=None)  # type: ignore[arg-type,misc]
    assert predictor.score(_submission()).source == "rules"


def test_synthetic_artifact_serves_only_with_the_demo_opt_in_and_is_labelled(
    trained: ScoreModel, tmp_path: Path
) -> None:
    _write(trained, tmp_path, "demo", synthetic=True)
    refused = load_all({**ALL_NONE, "score": "demo"}, tmp_path)
    assert refused.components["score"].enabled is False
    demo = load_all({**ALL_NONE, "score": "demo"}, tmp_path, allow_synthetic=True)
    status = demo.components["score"]
    assert status.enabled and status.synthetic
    assert status.model_version.endswith(SYNTHETIC_SUFFIX)
    assert demo.info()["score_synthetic"] == "yes"
    result = demo.score(_submission(commits=2))
    assert result.source == "model" and result.model_version.endswith(SYNTHETIC_SUFFIX)
