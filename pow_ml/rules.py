from collections.abc import Callable, Iterable
from datetime import UTC, datetime

from pow_ml import FEATURE_SCHEMA_VERSION, __version__
from pow_ml.features.common import normalise
from pow_ml.features.match import RULES_WEIGHTS, MatchFeatures, match_features
from pow_ml.features.rank import rank_features
from pow_ml.schemas import (
    ChallengeIn,
    EngineerIn,
    MatchOut,
    QuizAnswerIn,
    RankResult,
    ScoreResult,
    SkillLevels,
    SubmissionIn,
)

RULES_MODEL_VERSION = "rules-1"
WEIGHTS: dict[str, float] = RULES_WEIGHTS
SKILL_PRIOR = 0.5
SKILL_PRIOR_STRENGTH = 2.0
SCORE_DECIMALS = 4

Clock = Callable[[], datetime]


def _weighted_score(features: MatchFeatures) -> float:
    total = (
        features.skill_coverage * WEIGHTS["skill_coverage"]
        + features.difficulty_fit * WEIGHTS["difficulty_fit"]
        + features.interest_fit * WEIGHTS["interest_fit"]
        + features.availability_fit * WEIGHTS["availability_fit"]
    )
    return round(min(1.0, max(0.0, total)), SCORE_DECIMALS)


def _eligibility(challenge: ChallengeIn, now: datetime) -> str | None:
    if not challenge.published:
        return "Challenge is not published"
    if challenge.deadline is not None and challenge.deadline < now:
        return "Challenge deadline has passed"
    return None


def _reasons(features: MatchFeatures, engineer: EngineerIn, challenge: ChallengeIn, blocked: str | None) -> list[str]:
    reasons: list[str] = []
    if blocked is not None:
        reasons.append(blocked)
    total = len(features.coverage)
    if total:
        reasons.append(f"Covers {len(features.matched)} of {total} required technologies")
    else:
        reasons.append("No technologies listed for this challenge")
    if features.missing:
        reasons.append(f"No measured skill in: {', '.join(features.missing)}")
    if features.interest_fit == 1.0:
        reasons.append(f"{challenge.category} matches your specialization or top interest")
    elif features.interest_fit == 0.85:
        reasons.append(f"{challenge.category} is in your interests")
    else:
        reasons.append(f"{challenge.category} is outside your listed interests")
    if engineer.preferred_difficulty is None:
        reasons.append("No preferred difficulty set")
    else:
        gap = abs(engineer.preferred_difficulty - challenge.difficulty)
        if gap == 0:
            reasons.append("Difficulty matches your preferred level")
        elif gap == 1:
            reasons.append("Difficulty is one level from your preferred level")
        else:
            reasons.append(f"Difficulty is {gap} levels from your preferred level")
    if challenge.effort_hours <= engineer.availability_hours_per_week:
        reasons.append("Effort fits your weekly availability")
    else:
        reasons.append(
            f"Effort of {challenge.effort_hours}h exceeds your {engineer.availability_hours_per_week}h per week"
        )
    return reasons


def _feature_dict(engineer: EngineerIn, challenge: ChallengeIn, features: MatchFeatures) -> dict[str, float]:
    return rank_features(engineer, challenge, features)


def _sorted(items: list[MatchOut]) -> list[MatchOut]:
    return sorted(items, key=lambda m: (not m.eligible, -m.score, m.id))


class RulesPredictor:
    def __init__(self, clock: Clock | None = None) -> None:
        self._clock: Clock = clock if clock is not None else (lambda: datetime.now(UTC))

    def rank(self, engineer: EngineerIn, challenges: list[ChallengeIn]) -> RankResult:
        now = self._clock()
        items = []
        for challenge in challenges:
            blocked = _eligibility(challenge, now)
            features = match_features(engineer, challenge)
            items.append(
                MatchOut(
                    id=challenge.id,
                    score=_weighted_score(features),
                    eligible=blocked is None,
                    reasons=_reasons(features, engineer, challenge, blocked),
                    missing_skills=features.missing,
                    features=_feature_dict(engineer, challenge, features),
                )
            )
        return RankResult(items=_sorted(items), source="rules", model_version=RULES_MODEL_VERSION)

    def rank_candidates(self, challenge: ChallengeIn, engineers: list[EngineerIn]) -> RankResult:
        now = self._clock()
        blocked = _eligibility(challenge, now)
        items = []
        for engineer in engineers:
            features = match_features(engineer, challenge)
            items.append(
                MatchOut(
                    id=engineer.id,
                    score=_weighted_score(features),
                    eligible=blocked is None,
                    reasons=_reasons(features, engineer, challenge, blocked),
                    missing_skills=features.missing,
                    features=_feature_dict(engineer, challenge, features),
                )
            )
        return RankResult(items=_sorted(items), source="rules", model_version=RULES_MODEL_VERSION)

    def score(self, submission: SubmissionIn) -> ScoreResult:
        return ScoreResult(draft=None, confidence=None, source="rules", model_version=RULES_MODEL_VERSION)

    def skill_levels(self, engineer_id: str, answers: list[QuizAnswerIn]) -> SkillLevels:
        return SkillLevels(
            levels=_smoothed_accuracy(answers, engineer_id),
            source="rules",
            model_version=RULES_MODEL_VERSION,
        )

    def info(self) -> dict[str, str]:
        return {
            "name": "rules",
            "version": __version__,
            "model_version": RULES_MODEL_VERSION,
            "feature_schema_version": str(FEATURE_SCHEMA_VERSION),
        }


def _smoothed_accuracy(answers: Iterable[QuizAnswerIn], engineer_id: str) -> dict[str, float]:
    weighted_correct: dict[str, float] = {}
    total_weight: dict[str, float] = {}
    for answer in answers:
        if answer.engineer_id != engineer_id:
            continue
        key = normalise(answer.skill)
        weight = float(answer.difficulty)
        weighted_correct[key] = weighted_correct.get(key, 0.0) + (weight if answer.correct else 0.0)
        total_weight[key] = total_weight.get(key, 0.0) + weight
    return {
        key: round(
            (weighted_correct[key] + SKILL_PRIOR * SKILL_PRIOR_STRENGTH) / (total_weight[key] + SKILL_PRIOR_STRENGTH),
            SCORE_DECIMALS,
        )
        for key in total_weight
    }
