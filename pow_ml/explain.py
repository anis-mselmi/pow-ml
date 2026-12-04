"""Plain-language reasons for pow-rank scores: TreeSHAP contributions mapped to fixed sentences. No generated text.

LightGBM computes the TreeSHAP values itself (`pred_contrib=True`), so serving needs no extra library.
"""

from collections.abc import Callable

import numpy as np

from pow_ml.features.rank import RANK_FEATURE_NAMES, vector
from pow_ml.models.rank import RankModel

Template = Callable[[float], str]

POSITIVE: dict[str, Template] = {
    "skill_coverage": lambda v: "Your measured skills cover most of the listed technologies",
    "difficulty_fit": lambda v: "Difficulty is close to your preferred level",
    "interest_fit": lambda v: "The field matches your specialization or interests",
    "availability_fit": lambda v: "The effort fits your weekly hours",
    "matched_ratio": lambda v: f"You have {round(v * 100)}% of the listed technologies",
    "max_tech_level": lambda v: f"Strong measured level ({int(v)}/5) in one of the technologies",
    "difficulty_gap": lambda v: "The challenge is at or below your preferred difficulty",
    "effort_over_availability": lambda v: "The effort is small compared with your weekly hours",
    "log_compensation": lambda v: "The compensation is above average",
    "n_technologies": lambda v: "A focused challenge with few technologies",
    "accepted_count": lambda v: "You have accepted contributions on POW",
    "submitted_count": lambda v: "You have submitted solutions on POW before",
    "quiz_pass_rate": lambda v: "Your quiz pass rate is high",
}

NEGATIVE: dict[str, Template] = {
    "skill_coverage": lambda v: "Few of the listed technologies are covered by your measured skills",
    "difficulty_fit": lambda v: "Difficulty is far from your preferred level",
    "interest_fit": lambda v: "The field is outside your specialization and interests",
    "availability_fit": lambda v: "The effort is more than your weekly hours",
    "matched_ratio": lambda v: f"You have {round(v * 100)}% of the listed technologies",
    "max_tech_level": lambda v: "No strong measured level in the listed technologies",
    "difficulty_gap": lambda v: "The challenge is above your preferred difficulty",
    "effort_over_availability": lambda v: "The effort is large compared with your weekly hours",
    "log_compensation": lambda v: "The compensation is below average",
    "n_technologies": lambda v: "The challenge spans many technologies",
    "accepted_count": lambda v: "No accepted contributions on POW yet",
    "submitted_count": lambda v: "No submitted solutions on POW yet",
    "quiz_pass_rate": lambda v: "No quiz results yet" if v < 0 else "Your quiz pass rate is low",
}

MIN_CONTRIBUTION = 1e-3


def contributions(model: RankModel, rows: list[dict[str, float]]) -> np.ndarray:
    """TreeSHAP contribution per feature (rows x features); the bias column is dropped."""
    matrix = np.asarray([vector(r) for r in rows])
    raw = np.asarray(model.booster.predict(matrix, pred_contrib=True))
    return raw[:, : len(RANK_FEATURE_NAMES)]


def reasons(features: dict[str, float], contribution: np.ndarray, k: int = 3) -> list[str]:
    """The k largest contributions as sentences, strongest first; tiny contributions are skipped."""
    order = np.argsort(-np.abs(contribution), kind="mergesort")
    out: list[str] = []
    for index in order[:k]:
        value = float(contribution[index])
        if abs(value) < MIN_CONTRIBUTION:
            continue
        name = RANK_FEATURE_NAMES[index]
        template = POSITIVE[name] if value > 0 else NEGATIVE[name]
        sentence = template(features[name])
        if sentence not in out:
            out.append(sentence)
    return out


def explain(model: RankModel, rows: list[dict[str, float]], k: int = 3) -> list[list[str]]:
    shap = contributions(model, rows)
    return [reasons(row, shap[i], k) for i, row in enumerate(rows)]
