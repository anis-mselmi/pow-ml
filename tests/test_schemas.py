from datetime import datetime

import pytest
from pydantic import ValidationError

from pow_ml.schemas import (
    RUBRIC_CRITERIA,
    ChallengeIn,
    EngineerIn,
    RubricScores,
    SkillLevels,
    SubmissionEvidence,
)
from tests.factories import challenge, engineer, skill


def test_valid_engineer_round_trips() -> None:
    eng = engineer(skills=[skill("Python", 4)])
    assert EngineerIn.model_validate(eng.model_dump()) == eng


@pytest.mark.parametrize(
    "payload",
    [
        {"name": "Python", "level": 6, "evidence": "verified"},
        {"name": "Python", "level": 0, "evidence": "verified"},
        {"name": "Python", "level": 3, "evidence": "hearsay"},
        {"name": "", "level": 3, "evidence": "record"},
    ],
)
def test_skill_rejects_bad_values(payload: dict[str, object]) -> None:
    from pow_ml.schemas import SkillIn

    with pytest.raises(ValidationError):
        SkillIn.model_validate(payload)


def test_extra_fields_are_rejected() -> None:
    data = engineer().model_dump()
    data["fullName"] = "Yasmine Ben Ali"
    with pytest.raises(ValidationError):
        EngineerIn.model_validate(data)


def test_difficulty_must_be_in_range() -> None:
    with pytest.raises(ValidationError):
        challenge(difficulty=6)
    with pytest.raises(ValidationError):
        challenge(difficulty=0)


def test_naive_deadline_is_rejected() -> None:
    with pytest.raises(ValidationError):
        ChallengeIn.model_validate({**challenge().model_dump(), "deadline": datetime(2027, 1, 1)})


def test_diff_text_is_capped_at_200_kb() -> None:
    evidence = {
        "lines_added": 1,
        "lines_removed": 0,
        "files_changed": 1,
        "test_files_changed": 0,
        "commits": 1,
        "review_rounds": 0,
        "has_figma": False,
        "diff_text": "x" * (200 * 1024 + 1),
    }
    with pytest.raises(ValidationError):
        SubmissionEvidence.model_validate(evidence)


RUBRIC_VALUES = {
    "correctness": 80.0,
    "code_quality": 75.0,
    "problem_solving": 70.0,
    "testing": 60.0,
    "documentation": 70.0,
    "communication": 85.0,
}


def test_rubric_scores_use_the_app_criteria_on_a_0_to_100_scale() -> None:
    assert RUBRIC_CRITERIA == (
        "correctness",
        "code_quality",
        "problem_solving",
        "testing",
        "documentation",
        "communication",
    )
    RubricScores.model_validate(RUBRIC_VALUES)
    with pytest.raises(ValidationError):
        RubricScores.model_validate({**RUBRIC_VALUES, "correctness": 101.0})
    with pytest.raises(ValidationError):
        RubricScores.model_validate({**RUBRIC_VALUES, "correctness": 8.0, "problem_solving": 10.5, "x": 1})


def test_rubric_rejects_the_removed_architecture_criterion() -> None:
    values = {**RUBRIC_VALUES, "architecture": 70.0}
    with pytest.raises(ValidationError):
        RubricScores.model_validate(values)


def test_evidence_counts_from_github_may_be_null() -> None:
    evidence = SubmissionEvidence.model_validate(
        {"lines_added": None, "lines_removed": None, "files_changed": None, "has_figma": True}
    )
    assert evidence.lines_added is None
    assert evidence.commits is None
    assert evidence.has_figma is True


def test_skill_levels_must_be_in_unit_interval() -> None:
    with pytest.raises(ValidationError):
        SkillLevels(levels={"python": 1.2}, source="rules", model_version="rules-1")
