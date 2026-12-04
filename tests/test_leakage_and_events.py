from datetime import UTC, datetime

import pytest
from pydantic import BaseModel, ValidationError

from pow_ml import FEATURE_SCHEMA_VERSION, __version__
from pow_ml.events import PAYLOAD_MODELS, Event, EventType, validate_payload
from pow_ml.features.match import FEATURE_NAMES, match_features
from pow_ml.features.rank import RANK_FEATURE_NAMES
from pow_ml.rules import RulesPredictor
from pow_ml.schemas import ChallengeIn, EngineerIn, SubmissionIn
from tests.factories import NOW, challenge, engineer, skill

DEMOGRAPHIC_FIELDS = {
    "name",
    "full_name",
    "fullname",
    "gender",
    "age",
    "date_of_birth",
    "location",
    "city",
    "country",
    "university",
    "school",
    "photo",
    "avatar",
    "avatar_color",
    "bio",
    "email",
    "phone",
}


def _schema_fields() -> set[str]:
    models: list[type[BaseModel]] = [EngineerIn, ChallengeIn, SubmissionIn, *PAYLOAD_MODELS.values()]
    return {name.casefold() for model in models for name in model.model_fields}


def test_no_demographic_field_exists_in_input_or_event_schemas() -> None:
    assert not _schema_fields() & DEMOGRAPHIC_FIELDS


def test_no_demographic_feature_exists() -> None:
    assert not {n.casefold() for n in (*FEATURE_NAMES, *RANK_FEATURE_NAMES)} & DEMOGRAPHIC_FIELDS


@pytest.mark.parametrize("field", ["location", "fullName", "gender", "university", "bio", "photo"])
def test_engineer_input_rejects_demographic_fields(field: str) -> None:
    data = engineer().model_dump()
    data[field] = "x"
    with pytest.raises(ValidationError):
        EngineerIn.model_validate(data)


def test_headline_and_bio_do_not_change_the_match() -> None:
    chal = challenge(technologies=["Python"], category="Backend")
    base = engineer(skills=[skill("Python", 4)], headline="Backend engineer")
    other = engineer(skills=[skill("Python", 4)], headline="Totally different words")
    assert match_features(base, chal).as_vector() == match_features(other, chal).as_vector()
    predictor = RulesPredictor(clock=lambda: NOW)
    assert predictor.rank(base, [chal]).items[0].score == predictor.rank(other, [chal]).items[0].score


def test_submission_has_no_engineer_demographics() -> None:
    assert "engineer_id" in SubmissionIn.model_fields
    assert not {"name", "location", "university"} & set(SubmissionIn.model_fields)


def test_every_event_type_has_a_payload_model() -> None:
    assert set(PAYLOAD_MODELS) == set(EventType)


def _envelope(event_type: EventType, payload: dict[str, object]) -> Event:
    return Event(
        id="evt-1",
        type=event_type,
        actor_id="u-1",
        entity_id="c-1",
        model_version=None,
        created_at=datetime(2026, 6, 1, tzinfo=UTC),
        payload=payload,
    )


def test_valid_quiz_answer_payload_is_accepted() -> None:
    event = _envelope(
        EventType.QUIZ_ANSWER,
        {"question_id": "q1", "skill": "Python", "difficulty": 3, "correct": True, "time_ms": 4000},
    )
    assert validate_payload(event).model_dump()["correct"] is True


def test_payload_with_unknown_key_is_rejected() -> None:
    event = _envelope(EventType.APPLIED, {"challenge_id": "c-1", "favourite_colour": "blue"})
    with pytest.raises(ValueError):
        validate_payload(event)


def test_match_impression_requires_score_in_unit_interval() -> None:
    event = _envelope(
        EventType.MATCH_IMPRESSION,
        {"position": 0, "score": 1.5, "source": "rules", "model_version": "rules-1", "feature_snapshot": {}},
    )
    with pytest.raises(ValueError):
        validate_payload(event)


def test_package_exposes_version_and_feature_schema() -> None:
    import tomllib
    from pathlib import Path

    project = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    assert __version__ == project["project"]["version"]
    assert FEATURE_SCHEMA_VERSION == 2
