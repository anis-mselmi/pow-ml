from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_DIFF_BYTES = 200 * 1024

RUBRIC_CRITERIA = (
    "correctness",
    "code_quality",
    "problem_solving",
    "testing",
    "documentation",
    "communication",
)
RUBRIC_MAX = 100.0


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


EvidenceKind = Literal["verified", "record", "self_declared"]
Source = Literal["model", "rules"]


class SkillIn(_Strict):
    name: str = Field(min_length=1)
    level: int = Field(ge=1, le=5)
    evidence: EvidenceKind


class EngineerHistory(_Strict):
    accepted_count: int = Field(ge=0)
    submitted_count: int = Field(ge=0)
    quiz_pass_rate: float | None = Field(default=None, ge=0.0, le=1.0)


class EngineerIn(_Strict):
    id: str = Field(min_length=1)
    headline: str
    specialization: str
    skills: list[SkillIn]
    interests: list[str]
    availability_hours_per_week: int = Field(ge=0, le=168)
    preferred_difficulty: int | None = Field(default=None, ge=1, le=5)
    history: EngineerHistory


class ChallengeIn(_Strict):
    id: str = Field(min_length=1)
    title: str
    summary: str
    description: str
    technologies: list[str]
    category: str
    difficulty: int = Field(ge=1, le=5)
    effort_hours: int = Field(ge=0, le=1000)
    compensation_tnd: float | None = Field(default=None, ge=0.0)
    deadline: datetime | None = None
    published: bool

    @field_validator("deadline")
    @classmethod
    def _deadline_is_aware(cls, value: datetime | None) -> datetime | None:
        if value is not None and value.tzinfo is None:
            raise ValueError("deadline must be timezone-aware")
        return value


class QuizAnswerIn(_Strict):
    engineer_id: str = Field(min_length=1)
    question_id: str = Field(min_length=1)
    skill: str = Field(min_length=1)
    difficulty: int = Field(ge=1, le=5)
    correct: bool
    time_ms: int = Field(ge=0)


class SubmissionEvidence(_Strict):
    lines_added: int | None = Field(default=None, ge=0)
    lines_removed: int | None = Field(default=None, ge=0)
    files_changed: int | None = Field(default=None, ge=0)
    test_files_changed: int | None = Field(default=None, ge=0)
    tests_passed: int | None = Field(default=None, ge=0)
    tests_total: int | None = Field(default=None, ge=0)
    lint_warnings: int | None = Field(default=None, ge=0)
    commits: int | None = Field(default=None, ge=0)
    review_rounds: int | None = Field(default=None, ge=0)
    diff_text: str | None = None
    has_figma: bool

    @field_validator("diff_text")
    @classmethod
    def _diff_size_cap(cls, value: str | None) -> str | None:
        if value is not None and len(value.encode("utf-8")) > MAX_DIFF_BYTES:
            raise ValueError("diff_text exceeds 200 KB")
        return value


class SubmissionIn(_Strict):
    id: str = Field(min_length=1)
    challenge: ChallengeIn
    engineer_id: str = Field(min_length=1)
    explanation: str
    evidence: SubmissionEvidence


class MatchOut(_Strict):
    id: str
    score: float = Field(ge=0.0, le=1.0)
    eligible: bool
    reasons: list[str]
    missing_skills: list[str]
    features: dict[str, float] | None = None


class RankResult(_Strict):
    items: list[MatchOut]
    source: Source
    model_version: str


class RubricScores(_Strict):
    correctness: float = Field(ge=0.0, le=RUBRIC_MAX)
    code_quality: float = Field(ge=0.0, le=RUBRIC_MAX)
    problem_solving: float = Field(ge=0.0, le=RUBRIC_MAX)
    testing: float = Field(ge=0.0, le=RUBRIC_MAX)
    documentation: float = Field(ge=0.0, le=RUBRIC_MAX)
    communication: float = Field(ge=0.0, le=RUBRIC_MAX)


class ScoreResult(_Strict):
    draft: RubricScores | None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    source: Source
    model_version: str


class SkillLevels(_Strict):
    levels: dict[str, float]
    source: Source
    model_version: str

    @field_validator("levels")
    @classmethod
    def _levels_in_unit_interval(cls, value: dict[str, float]) -> dict[str, float]:
        if any(not 0.0 <= level <= 1.0 for level in value.values()):
            raise ValueError("skill levels must be within [0, 1]")
        return value
