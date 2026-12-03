from datetime import datetime

import pytest
from pydantic import ValidationError

from pow_ml.schemas import (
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


def test_rubric_scores_are_bounded() -> None:
    values = {
        c: 5.0 for c in ("correctness", "code_quality", "testing", "documentation", "architecture", "communication")
    }
    RubricScores.model_validate(values)
    with pytest.raises(ValidationError):
        RubricScores.model_validate({**values, "correctness": 11.0})


def test_skill_levels_must_be_in_unit_interval() -> None:
    with pytest.raises(ValidationError):
        SkillLevels(levels={"python": 1.2}, source="rules", model_version="rules-1")
