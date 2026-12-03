from datetime import UTC, datetime

from pow_ml.schemas import (
    ChallengeIn,
    EngineerHistory,
    EngineerIn,
    EvidenceKind,
    QuizAnswerIn,
    SkillIn,
    SubmissionEvidence,
    SubmissionIn,
)

NOW = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
FUTURE = datetime(2027, 1, 1, tzinfo=UTC)
PAST = datetime(2025, 1, 1, tzinfo=UTC)


def skill(name: str, level: int, evidence: EvidenceKind = "verified") -> SkillIn:
    return SkillIn(name=name, level=level, evidence=evidence)


def engineer(
    engineer_id: str = "e-1",
    skills: list[SkillIn] | None = None,
    specialization: str = "Backend",
    interests: list[str] | None = None,
    hours: int = 40,
    preferred_difficulty: int | None = 3,
    headline: str = "Backend engineer",
) -> EngineerIn:
    return EngineerIn(
        id=engineer_id,
        headline=headline,
        specialization=specialization,
        skills=skills or [],
        interests=interests if interests is not None else [specialization],
        availability_hours_per_week=hours,
        preferred_difficulty=preferred_difficulty,
        history=EngineerHistory(accepted_count=0, submitted_count=0, quiz_pass_rate=None),
    )


def challenge(
    challenge_id: str = "c-1",
    technologies: list[str] | None = None,
    category: str = "Backend",
    difficulty: int = 3,
    effort_hours: int = 10,
    published: bool = True,
    deadline: datetime | None = FUTURE,
) -> ChallengeIn:
    return ChallengeIn(
        id=challenge_id,
        title="Challenge",
        summary="Summary",
        description="Description",
        technologies=technologies if technologies is not None else [],
        category=category,
        difficulty=difficulty,
        effort_hours=effort_hours,
        compensation_tnd=None,
        deadline=deadline,
        published=published,
    )


def answer(engineer_id: str, skill_name: str, difficulty: int, correct: bool, question_id: str = "q") -> QuizAnswerIn:
    return QuizAnswerIn(
        engineer_id=engineer_id,
        question_id=question_id,
        skill=skill_name,
        difficulty=difficulty,
        correct=correct,
        time_ms=1000,
    )


def submission(challenge_obj: ChallengeIn | None = None) -> SubmissionIn:
    return SubmissionIn(
        id="s-1",
        challenge=challenge_obj or challenge(),
        engineer_id="e-1",
        explanation="I added caching and tests.",
        evidence=SubmissionEvidence(
            lines_added=120,
            lines_removed=10,
            files_changed=4,
            test_files_changed=2,
            tests_passed=10,
            tests_total=10,
            lint_warnings=0,
            commits=3,
            review_rounds=1,
            diff_text="+ def f(): ...",
            has_figma=False,
        ),
    )
