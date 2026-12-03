from typing import Protocol

from pow_ml.schemas import (
    ChallengeIn,
    EngineerIn,
    QuizAnswerIn,
    RankResult,
    ScoreResult,
    SkillLevels,
    SubmissionIn,
)


class PredictorProtocol(Protocol):
    def rank(self, engineer: EngineerIn, challenges: list[ChallengeIn]) -> RankResult:
        """Rank challenges for one engineer; every input challenge is returned exactly once."""
        ...

    def rank_candidates(self, challenge: ChallengeIn, engineers: list[EngineerIn]) -> RankResult:
        """Rank engineers for one challenge; every input engineer is returned exactly once."""
        ...

    def score(self, submission: SubmissionIn) -> ScoreResult:
        """Return an advisory draft rubric for a submission, or no draft when no model is available."""
        ...

    def skill_levels(self, engineer_id: str, answers: list[QuizAnswerIn]) -> SkillLevels:
        """Return a per-skill level in [0, 1] from quiz answers."""
        ...

    def info(self) -> dict[str, str]:
        """Describe the predictor: name, package version, model version and feature schema version."""
        ...
