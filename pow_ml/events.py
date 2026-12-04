from datetime import datetime
from enum import StrEnum
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from pow_ml.schemas import RubricScores


class EventType(StrEnum):
    MATCH_IMPRESSION = "match_impression"
    CHALLENGE_VIEWED = "challenge_viewed"
    CHALLENGE_SAVED = "challenge_saved"
    APPLIED = "applied"
    QUIZ_ANSWER = "quiz_answer"
    QUIZ_COMPLETED = "quiz_completed"
    SUBMISSION_CREATED = "submission_created"
    DRAFT_SCORE_SHOWN = "draft_score_shown"
    EVALUATION_SUBMITTED = "evaluation_submitted"
    CERTIFICATE_ISSUED = "certificate_issued"
    PIPELINE_STAGE_CHANGED = "pipeline_stage_changed"
    HIRED = "hired"


class _Payload(BaseModel):
    model_config = ConfigDict(extra="forbid")


Surface = Literal["engineer_matches", "recruiter_candidates"]


class MatchImpressionPayload(_Payload):
    """Read model. session_id and surface are absent on events written before v0.7.0."""

    position: int = Field(ge=0)
    score: float = Field(ge=0.0, le=1.0)
    source: Literal["model", "rules"]
    model_version: str
    feature_snapshot: dict[str, float]
    session_id: str | None = Field(default=None, min_length=1)
    surface: Surface | None = None


class MatchImpressionWritePayload(MatchImpressionPayload):
    """Write model (v0.7.0+). A UUID session_id is shared by every impression in one /matches or /candidates list."""

    session_id: str = Field(min_length=1)
    surface: Surface

    @field_validator("session_id")
    @classmethod
    def _uuid(cls, value: str) -> str:
        try:
            UUID(value)
        except ValueError as exc:
            raise ValueError("session_id must be a UUID") from exc
        return value


class ChallengeViewedPayload(_Payload):
    source: str | None = None


class ChallengeSavedPayload(_Payload):
    saved: bool


class AppliedPayload(_Payload):
    challenge_id: str = Field(min_length=1)


class QuizAnswerPayload(_Payload):
    question_id: str = Field(min_length=1)
    skill: str = Field(min_length=1)
    difficulty: int = Field(ge=1, le=5)
    correct: bool
    time_ms: int = Field(ge=0)


class QuizCompletedPayload(_Payload):
    quiz_id: str = Field(min_length=1)
    questions: int = Field(ge=0)
    pass_rate: float = Field(ge=0.0, le=1.0)


class SubmissionCreatedPayload(_Payload):
    challenge_id: str = Field(min_length=1)


class DraftScoreShownPayload(_Payload):
    submission_id: str = Field(min_length=1)
    draft: RubricScores | None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    source: Literal["model", "rules"]


class EvaluationSubmittedPayload(_Payload):
    submission_id: str = Field(min_length=1)
    final: RubricScores
    decision: Literal["accept", "reject", "needs_work"]
    draft: RubricScores | None
    overridden: bool


class CertificateIssuedPayload(_Payload):
    certificate_id: str = Field(min_length=1)
    challenge_id: str = Field(min_length=1)


class PipelineStageChangedPayload(_Payload):
    from_stage: str
    to_stage: str


class HiredPayload(_Payload):
    vacancy_id: str | None = None


PAYLOAD_MODELS: dict[EventType, type[_Payload]] = {
    EventType.MATCH_IMPRESSION: MatchImpressionPayload,
    EventType.CHALLENGE_VIEWED: ChallengeViewedPayload,
    EventType.CHALLENGE_SAVED: ChallengeSavedPayload,
    EventType.APPLIED: AppliedPayload,
    EventType.QUIZ_ANSWER: QuizAnswerPayload,
    EventType.QUIZ_COMPLETED: QuizCompletedPayload,
    EventType.SUBMISSION_CREATED: SubmissionCreatedPayload,
    EventType.DRAFT_SCORE_SHOWN: DraftScoreShownPayload,
    EventType.EVALUATION_SUBMITTED: EvaluationSubmittedPayload,
    EventType.CERTIFICATE_ISSUED: CertificateIssuedPayload,
    EventType.PIPELINE_STAGE_CHANGED: PipelineStageChangedPayload,
    EventType.HIRED: HiredPayload,
}


class Event(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    type: EventType
    actor_id: str = Field(min_length=1)
    entity_id: str = Field(min_length=1)
    model_version: str | None = None
    created_at: datetime
    payload: dict[str, Any]


def validate_payload(event: Event, *, write: bool = False) -> _Payload:
    """Validate an event's payload; raises ValueError if invalid.

    Reading uses PAYLOAD_MODELS, which accepts pre-v0.7.0 match impressions. Writing a match impression
    requires session_id and surface.
    """
    model = (
        MatchImpressionWritePayload
        if write and event.type is EventType.MATCH_IMPRESSION
        else PAYLOAD_MODELS[event.type]
    )
    try:
        return model.model_validate(event.payload)
    except ValidationError as exc:
        raise ValueError(f"invalid payload for {event.type.value}: {exc}") from exc
