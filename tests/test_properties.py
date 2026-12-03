from datetime import UTC, datetime, timedelta

from hypothesis import given, settings
from hypothesis import strategies as st

from pow_ml.rules import RulesPredictor
from pow_ml.schemas import ChallengeIn, EngineerIn
from tests.factories import NOW, challenge, engineer, skill

TECHS = ["Python", "SQL", "PostgreSQL", "Docker", "Docker Compose", "React", "Java", "Spring Boot", "Figma"]
LEVELS = st.integers(min_value=1, max_value=5)

skill_strategy = st.builds(skill, name=st.sampled_from(TECHS), level=LEVELS)

engineer_strategy = st.builds(
    engineer,
    engineer_id=st.text(alphabet="abcdef", min_size=1, max_size=4),
    skills=st.lists(skill_strategy, max_size=6),
    specialization=st.sampled_from(["Backend", "Frontend", "Data & ML"]),
    hours=st.integers(min_value=0, max_value=60),
    preferred_difficulty=st.one_of(st.none(), st.integers(min_value=1, max_value=5)),
)

challenge_strategy = st.builds(
    challenge,
    challenge_id=st.uuids().map(str),
    technologies=st.lists(st.sampled_from(TECHS), max_size=5),
    category=st.sampled_from(["Backend", "Frontend", "Data & ML"]),
    difficulty=st.integers(min_value=1, max_value=5),
    effort_hours=st.integers(min_value=0, max_value=200),
    published=st.booleans(),
    deadline=st.one_of(
        st.none(),
        st.datetimes(min_value=datetime(2025, 1, 1), max_value=datetime(2028, 1, 1)).map(
            lambda d: d.replace(tzinfo=UTC)
        ),
    ),
)


@settings(max_examples=200, deadline=None)
@given(
    eng=engineer_strategy, challenges=st.lists(challenge_strategy, min_size=0, max_size=12, unique_by=lambda c: c.id)
)
def test_rank_returns_each_challenge_once_with_bounded_scores_and_ineligible_last(
    eng: EngineerIn, challenges: list[ChallengeIn]
) -> None:
    result = RulesPredictor(clock=lambda: NOW).rank(eng, challenges)

    returned_ids = [item.id for item in result.items]
    assert sorted(returned_ids) == sorted(c.id for c in challenges)
    assert all(0.0 <= item.score <= 1.0 for item in result.items)

    eligibility = [item.eligible for item in result.items]
    assert eligibility == sorted(eligibility, reverse=True)


@settings(max_examples=100, deadline=None)
@given(
    chal=challenge_strategy,
    engineers=st.lists(engineer_strategy, min_size=0, max_size=10, unique_by=lambda e: e.id),
)
def test_rank_candidates_returns_each_engineer_once(chal: ChallengeIn, engineers: list[EngineerIn]) -> None:
    result = RulesPredictor(clock=lambda: NOW).rank_candidates(chal, engineers)
    assert sorted(item.id for item in result.items) == sorted(e.id for e in engineers)
    assert all(0.0 <= item.score <= 1.0 for item in result.items)


def test_deadline_passed_is_ineligible_and_ranked_last() -> None:
    eng = engineer(skills=[skill("Python", 5)], specialization="Backend")
    open_chal = challenge("open", technologies=["Python"], category="Backend", deadline=NOW + timedelta(days=5))
    expired = challenge("expired", technologies=["Python"], category="Backend", deadline=NOW - timedelta(days=1))
    result = RulesPredictor(clock=lambda: NOW).rank(eng, [expired, open_chal])
    assert [item.id for item in result.items] == ["open", "expired"]
    assert result.items[1].eligible is False
    assert "Challenge deadline has passed" in result.items[1].reasons
