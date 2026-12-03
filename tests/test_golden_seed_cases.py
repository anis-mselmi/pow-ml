from collections.abc import Callable

import pytest

from pow_ml.features.match import match_features
from pow_ml.rules import RulesPredictor
from pow_ml.schemas import ChallengeIn, EngineerIn
from tests.factories import NOW, challenge, engineer, skill

AVAILABLE = 40


def _yasmine() -> EngineerIn:
    return engineer(
        "e-yasmine",
        skills=[
            skill("React", 4),
            skill("TypeScript", 4),
            skill("Git", 4),
            skill("Node.js", 3),
            skill("Java", 3),
            skill("Spring Boot", 3),
            skill("PostgreSQL", 3),
            skill("Accessibility", 3),
            skill("Figma", 2),
        ],
        specialization="Full-stack",
        interests=["Full-stack", "Frontend", "Backend"],
        hours=AVAILABLE,
        preferred_difficulty=2,
    )


def _react_auth() -> ChallengeIn:
    return challenge(
        "ch-react-auth",
        technologies=["React", "TypeScript", "React Router", "Testing Library"],
        category="Frontend",
        difficulty=2,
        effort_hours=12,
    )


def _lucas() -> EngineerIn:
    return engineer(
        "e-lucas",
        skills=[
            skill("Java", 5),
            skill("Spring Boot", 4),
            skill("PostgreSQL", 4),
            skill("Redis", 3),
            skill("Docker", 3),
            skill("Git", 4),
        ],
        specialization="Backend",
        interests=["Backend", "DevOps & Cloud"],
        hours=AVAILABLE,
        preferred_difficulty=3,
    )


def _spring_api() -> ChallengeIn:
    return challenge(
        "ch-spring-api",
        technologies=["Java", "Spring Boot", "PostgreSQL", "Redis"],
        category="Backend",
        difficulty=3,
        effort_hours=14,
    )


def _amina() -> EngineerIn:
    return engineer(
        "e-amina",
        skills=[
            skill("Python", 5),
            skill("PyTorch", 4),
            skill("Machine Learning", 4),
            skill("ONNX", 3),
            skill("SQL", 3),
            skill("Docker", 3),
        ],
        specialization="Data & ML",
        interests=["Data & ML", "Backend"],
        hours=AVAILABLE,
        preferred_difficulty=4,
    )


def _ml_inference() -> ChallengeIn:
    return challenge(
        "ch-ml-inference",
        technologies=["Python", "PyTorch", "ONNX", "Machine Learning"],
        category="Data & ML",
        difficulty=4,
        effort_hours=20,
    )


CASES = [
    pytest.param(
        _yasmine,
        _react_auth,
        82,
        (72, 100, 85),
        ["React", "TypeScript", "React Router", "Testing Library"],
        [],
        id="yasmine-react-auth",
    ),
    pytest.param(
        _lucas,
        _spring_api,
        94,
        (89, 100, 100),
        ["Java", "Spring Boot", "PostgreSQL", "Redis"],
        [],
        id="lucas-spring-api",
    ),
    pytest.param(
        _amina,
        _ml_inference,
        94,
        (89, 100, 100),
        ["Python", "PyTorch", "ONNX", "Machine Learning"],
        [],
        id="amina-ml-inference",
    ),
]


@pytest.mark.parametrize(("make_engineer", "make_challenge", "app_score", "app_parts", "matched", "missing"), CASES)
def test_rules_reproduce_app_seed_scores(
    make_engineer: Callable[[], EngineerIn],
    make_challenge: Callable[[], ChallengeIn],
    app_score: int,
    app_parts: tuple[int, int, int],
    matched: list[str],
    missing: list[str],
) -> None:
    eng = make_engineer()
    chal = make_challenge()
    result = RulesPredictor(clock=lambda: NOW).rank(eng, [chal])
    item = result.items[0]

    assert round(item.score * 100) == app_score
    assert item.eligible is True
    assert item.missing_skills == missing
    assert result.source == "rules"

    feats = match_features(eng, chal)
    assert round(feats.skill_coverage * 100) == app_parts[0]
    assert round(feats.difficulty_fit * 100) == app_parts[1]
    assert round(feats.interest_fit * 100) == app_parts[2]
    assert feats.matched == matched
