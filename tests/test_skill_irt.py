import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pow_ml import FEATURE_SCHEMA_VERSION
from pow_ml.artifacts import ArtifactMetadata, read_metadata, write_metadata
from pow_ml.data.splits import time_split
from pow_ml.data.synthetic import generate
from pow_ml.evaluate import probability_metrics
from pow_ml.models.skill_irt import SkillIRT

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def split() -> object:
    data = generate(seed=5, n_engineers=80, n_challenges=10, n_days=200, impressions_per_engineer=5)
    return time_split(data.quiz_answers, "answered_at")


@pytest.fixture(scope="module")
def fitted(split: object) -> SkillIRT:
    model = SkillIRT(seed=0)
    model.fit(split.train, split.validation)  # type: ignore[attr-defined]
    return model


def test_infer_before_fit_raises(split: object) -> None:
    with pytest.raises(RuntimeError):
        SkillIRT().infer(split.train)  # type: ignore[attr-defined]


def test_levels_are_in_unit_interval(fitted: SkillIRT, split: object) -> None:
    levels = fitted.infer(split.test)  # type: ignore[attr-defined]
    assert levels
    assert all(0.0 <= v <= 1.0 for skills in levels.values() for v in skills.values())


def test_more_correct_answers_mean_higher_level(fitted: SkillIRT) -> None:
    rows = []
    for i in range(12):
        rows.append(
            {
                "engineer_id": "strong",
                "question_id": f"q{i}",
                "skill": "Python",
                "difficulty": 3,
                "correct": True,
            }
        )
        rows.append(
            {
                "engineer_id": "weak",
                "question_id": f"q{i}",
                "skill": "Python",
                "difficulty": 3,
                "correct": False,
            }
        )
    levels = fitted.infer(pd.DataFrame(rows))
    assert levels["strong"]["python"] > levels["weak"]["python"]


def test_unseen_questions_use_the_declared_difficulty_prior(fitted: SkillIRT) -> None:
    unseen = pd.DataFrame(
        [
            {"engineer_id": "e", "question_id": "never-seen", "skill": "Rust", "difficulty": 5, "correct": True},
        ]
    )
    thetas = fitted.infer_thetas(unseen)
    proba = fitted.predict_proba(unseen, thetas)
    assert proba.shape == (1,)
    assert np.isfinite(proba).all()
    assert 0.0 < proba[0] < 1.0


def test_model_beats_base_rate_on_held_out_answers(fitted: SkillIRT, split: object) -> None:
    thetas = fitted.infer_thetas(split.train)  # type: ignore[attr-defined]
    test = split.test  # type: ignore[attr-defined]
    y = test["correct"].astype(int).to_numpy()
    model = probability_metrics(y, fitted.predict_proba(test, thetas))
    base = probability_metrics(y, np.full(len(y), float(split.train["correct"].mean())))  # type: ignore[attr-defined]
    assert model["log_loss"] < base["log_loss"]
    assert model["auc"] > 0.5


def test_save_and_load_give_identical_predictions(fitted: SkillIRT, split: object, tmp_path: Path) -> None:
    fitted.save(tmp_path / "skill")
    loaded = SkillIRT.load(tmp_path / "skill")
    test = split.test  # type: ignore[attr-defined]
    thetas = fitted.infer_thetas(split.train)  # type: ignore[attr-defined]
    np.testing.assert_allclose(fitted.predict_proba(test, thetas), loaded.predict_proba(test, thetas))


def test_metadata_round_trip_flags_synthetic(tmp_path: Path) -> None:
    meta = ArtifactMetadata.new(
        name="pow-skill",
        model_version="pow-skill-test",
        training_snapshot_hash=None,
        metrics={"irt_log_loss": 0.5},
        synthetic=True,
    )
    write_metadata(tmp_path, meta)
    loaded = read_metadata(tmp_path)
    assert loaded.synthetic is True
    assert loaded.feature_schema_version == FEATURE_SCHEMA_VERSION
    assert loaded.metrics == {"irt_log_loss": 0.5}


def test_train_script_writes_synthetic_artifact(tmp_path: Path) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import train_skill  # type: ignore[import-not-found]

        data = generate(seed=2, n_engineers=40, n_challenges=8, n_days=120, impressions_per_engineer=4)
        metrics = train_skill.run(data.quiz_answers, tmp_path / "out", snapshot_hash=None, synthetic=True, seed=0)
    finally:
        sys.path.remove(str(ROOT / "scripts"))
    meta = read_metadata(tmp_path / "out")
    assert meta.synthetic is True
    assert meta.name == "pow-skill"
    assert set(metrics) >= {"irt_log_loss", "rules_log_loss", "base_rate_log_loss", "beats_rules"}
    assert (tmp_path / "out" / "model.npz").exists()
