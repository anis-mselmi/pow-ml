from dataclasses import dataclass

from pow_ml.features.common import ALIAS_DISCOUNT, LEVEL_WEIGHT, SKILL_ALIASES, normalise
from pow_ml.schemas import ChallengeIn, EngineerIn, SkillIn

FEATURE_NAMES: tuple[str, ...] = ("skill_coverage", "difficulty_fit", "interest_fit", "availability_fit")

DIFFICULTY_FIT: tuple[float, ...] = (1.0, 0.7, 0.35, 0.1, 0.0)
NEUTRAL_DIFFICULTY_FIT = 0.5
MATCH_THRESHOLD = 0.5


@dataclass(frozen=True)
class SkillCoverage:
    tech: str
    weight: float
    covered: bool


@dataclass(frozen=True)
class MatchFeatures:
    skill_coverage: float
    difficulty_fit: float
    interest_fit: float
    availability_fit: float
    coverage: tuple[SkillCoverage, ...]

    @property
    def matched(self) -> list[str]:
        return [c.tech for c in self.coverage if c.covered]

    @property
    def missing(self) -> list[str]:
        return [c.tech for c in self.coverage if not c.covered]

    def as_vector(self) -> tuple[float, ...]:
        return (self.skill_coverage, self.difficulty_fit, self.interest_fit, self.availability_fit)


def _skill_weight(skills: list[SkillIn], tech: str) -> float:
    target = normalise(tech)
    direct = next((s for s in skills if normalise(s.name) == target), None)
    if direct is not None:
        return LEVEL_WEIGHT[direct.level]
    for alias in SKILL_ALIASES.get(target, ()):
        related = next((s for s in skills if normalise(s.name) == alias), None)
        if related is not None:
            return LEVEL_WEIGHT[related.level] * ALIAS_DISCOUNT
    return 0.0


def _difficulty_fit(engineer: EngineerIn, challenge: ChallengeIn) -> float:
    if engineer.preferred_difficulty is None:
        return NEUTRAL_DIFFICULTY_FIT
    return DIFFICULTY_FIT[abs(engineer.preferred_difficulty - challenge.difficulty)]


def _interest_fit(engineer: EngineerIn, challenge: ChallengeIn) -> float:
    field = normalise(challenge.category)
    interests = [normalise(i) for i in engineer.interests]
    if normalise(engineer.specialization) == field or (interests and interests[0] == field):
        return 1.0
    if field in interests:
        return 0.85
    return 0.3


def _availability_fit(engineer: EngineerIn, challenge: ChallengeIn) -> float:
    if challenge.effort_hours <= engineer.availability_hours_per_week:
        return 1.0
    return max(0.2, engineer.availability_hours_per_week / challenge.effort_hours)


def match_features(engineer: EngineerIn, challenge: ChallengeIn) -> MatchFeatures:
    coverage = tuple(
        SkillCoverage(tech=tech, weight=weight, covered=weight >= MATCH_THRESHOLD)
        for tech, weight in ((t, _skill_weight(engineer.skills, t)) for t in challenge.technologies)
    )
    skill_coverage = sum(c.weight for c in coverage) / len(coverage) if coverage else 0.0
    return MatchFeatures(
        skill_coverage=skill_coverage,
        difficulty_fit=_difficulty_fit(engineer, challenge),
        interest_fit=_interest_fit(engineer, challenge),
        availability_fit=_availability_fit(engineer, challenge),
        coverage=coverage,
    )
