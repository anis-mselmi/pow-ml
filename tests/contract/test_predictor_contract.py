from collections.abc import Callable
from pathlib import Path

import pytest

from pow_ml.interface import PredictorProtocol
from pow_ml.rules import RulesPredictor
from pow_ml.schemas import (
    ChallengeIn,
    EngineerIn,
    QuizAnswerIn,
    RankResult,
    ScoreResult,
    SkillLevels,
)
from pow_ml.serve import load_all
from tests.factories import NOW, answer, challenge, engineer, skill, submission

PREDICTOR_FACTORIES: list[Callable[[], PredictorProtocol]] = [
    lambda: RulesPredictor(clock=lambda: NOW),
    lambda: load_all({"skill": None, "embed": None, "rank": None, "score": None}, Path("no-such-cache")),
    lambda: load_all({"skill": "v9", "embed": None, "rank": "v1", "score": None}, Path("no-such-cache"), hub_token=""),
]


@pytest.fixture(params=PREDICTOR_FACTORIES, ids=["rules", "model-all-none", "model-gated"])
def predictor(request: pytest.FixtureRequest) -> PredictorProtocol:
    factory: Callable[[], PredictorProtocol] = request.param
    return factory()


def _engineers() -> list[EngineerIn]:
    return [
        engineer("e-a", skills=[skill("Python", 4)], specialization="Backend", interests=["Backend"]),
        engineer("e-b", skills=[], specialization="Frontend", interests=[], hours=0, preferred_difficulty=None),
    ]


def _challenges() -> list[ChallengeIn]:
    return [
        challenge("c-a", technologies=["Python"], category="Backend", difficulty=2),
        challenge("c-b", technologies=[], category="Frontend", difficulty=5, effort_hours=0, published=False),
        challenge("c-c", technologies=["Docker"], category="Backend", deadline=NOW.replace(year=2020)),
    ]


def test_rank_returns_each_challenge_once(predictor: PredictorProtocol) -> None:
    result = predictor.rank(_engineers()[0], _challenges())
    assert isinstance(result, RankResult)
    assert sorted(i.id for i in result.items) == ["c-a", "c-b", "c-c"]


def test_rank_candidates_returns_each_engineer_once(predictor: PredictorProtocol) -> None:
    result = predictor.rank_candidates(_challenges()[0], _engineers())
    assert sorted(i.id for i in result.items) == ["e-a", "e-b"]


def test_ineligible_challenges_are_last(predictor: PredictorProtocol) -> None:
    result = predictor.rank(_engineers()[0], _challenges())
    eligible = [i.eligible for i in result.items]
    assert eligible == sorted(eligible, reverse=True)
    assert all(0.0 <= i.score <= 1.0 for i in result.items)


def test_empty_inputs_do_not_raise(predictor: PredictorProtocol) -> None:
    assert predictor.rank(_engineers()[0], []).items == []
    assert predictor.rank_candidates(_challenges()[0], []).items == []


def test_empty_skill_profile_still_scores(predictor: PredictorProtocol) -> None:
    result = predictor.rank(_engineers()[1], _challenges())
    assert all(0.0 <= i.score <= 1.0 for i in result.items)


def test_score_returns_valid_result(predictor: PredictorProtocol) -> None:
    result = predictor.score(submission())
    assert isinstance(result, ScoreResult)
    assert result.source in ("model", "rules")
    assert result.model_version


def test_skill_levels_are_in_unit_interval(predictor: PredictorProtocol) -> None:
    answers: list[QuizAnswerIn] = [
        answer("e-a", "Python", 3, True),
        answer("e-a", "Python", 2, False),
        answer("e-a", "SQL", 5, True),
    ]
    result = predictor.skill_levels("e-a", answers)
    assert isinstance(result, SkillLevels)
    assert all(0.0 <= v <= 1.0 for v in result.levels.values())


def test_skill_levels_with_no_answers_is_empty(predictor: PredictorProtocol) -> None:
    assert predictor.skill_levels("e-a", []).levels == {}


def test_info_reports_name_and_versions(predictor: PredictorProtocol) -> None:
    info = predictor.info()
    assert {"name", "version", "model_version", "feature_schema_version"} <= info.keys()
    assert all(isinstance(v, str) for v in info.values())


def test_predictor_result_is_serialisable(predictor: PredictorProtocol) -> None:
    result = predictor.rank(_engineers()[0], _challenges())
    assert RankResult.model_validate(result.model_dump()) == result


def test_match_items_carry_the_feature_vector(predictor: PredictorProtocol) -> None:
    from pow_ml.features.match import FEATURE_NAMES
    from pow_ml.features.rank import RANK_FEATURE_NAMES

    result = predictor.rank(_engineers()[0], _challenges())
    for item in result.items:
        assert item.features is not None
        assert list(item.features) == list(RANK_FEATURE_NAMES)
        assert all(0.0 <= item.features[name] <= 1.0 for name in FEATURE_NAMES)
