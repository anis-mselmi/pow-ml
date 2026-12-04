"""pow-rank features: the single definition used by the rules (logged at impression time), training and serving.

Every value is computed from the engineer and challenge as they are when a list is shown, so a logged snapshot is a
leak-free training row. No demographic attribute is used: name, location, university and biography are not inputs.
"""

import math

from pow_ml.features.match import FEATURE_NAMES as MATCH_FEATURE_NAMES
from pow_ml.features.match import RULES_WEIGHTS, MatchFeatures, match_features
from pow_ml.schemas import ChallengeIn, EngineerIn

RANK_FEATURE_NAMES: tuple[str, ...] = (
    *MATCH_FEATURE_NAMES,
    "matched_ratio",
    "max_tech_level",
    "difficulty_gap",
    "effort_over_availability",
    "log_compensation",
    "n_technologies",
    "accepted_count",
    "submitted_count",
    "quiz_pass_rate",
)

MISSING_PASS_RATE = -1.0
MAX_EFFORT_RATIO = 10.0


def _max_tech_level(engineer: EngineerIn, challenge: ChallengeIn) -> float:
    wanted = {t.casefold() for t in challenge.technologies}
    levels = [s.level for s in engineer.skills if s.name.casefold() in wanted]
    return float(max(levels, default=0))


def rank_features(engineer: EngineerIn, challenge: ChallengeIn, match: MatchFeatures | None = None) -> dict[str, float]:
    """The ranking feature vector as an ordered dict (order is RANK_FEATURE_NAMES)."""
    m = match if match is not None else match_features(engineer, challenge)
    n_tech = len(m.coverage)
    effort_ratio = challenge.effort_hours / max(engineer.availability_hours_per_week, 1)
    values = (
        *m.as_vector(),
        len(m.matched) / n_tech if n_tech else 0.0,
        _max_tech_level(engineer, challenge),
        float(engineer.preferred_difficulty - challenge.difficulty) if engineer.preferred_difficulty else 0.0,
        min(effort_ratio, MAX_EFFORT_RATIO),
        math.log1p(challenge.compensation_tnd or 0.0),
        float(n_tech),
        float(engineer.history.accepted_count),
        float(engineer.history.submitted_count),
        engineer.history.quiz_pass_rate if engineer.history.quiz_pass_rate is not None else MISSING_PASS_RATE,
    )
    return dict(zip(RANK_FEATURE_NAMES, (float(v) for v in values), strict=True))


def vector(features: dict[str, float]) -> list[float]:
    """Features in schema order. A snapshot missing a feature (older schema) raises KeyError."""
    return [features[name] for name in RANK_FEATURE_NAMES]


def rules_score(features: dict[str, float]) -> float:
    """The RulesPredictor score from a feature vector (same weights), used as the baseline on logged rows."""
    total = sum(features[name] * weight for name, weight in RULES_WEIGHTS.items())
    return min(1.0, max(0.0, total))
