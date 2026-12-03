"""Training labels derived from logged events. Definitions follow docs/BRIEF.md Phase 2."""

import pandas as pd

RANK_LABELS = {0: "shown", 1: "applied", 2: "passed_quiz", 3: "accepted"}


def rank_label(applied: bool, quiz_passed: bool, accepted: bool) -> int:
    if accepted:
        return 3
    if quiz_passed:
        return 2
    if applied:
        return 1
    return 0


def ranking_labels(impressions: pd.DataFrame) -> pd.DataFrame:
    """Map impression outcome flags to graded ranking labels (0 shown .. 3 accepted)."""
    required = {"session_id", "engineer_id", "challenge_id", "applied", "quiz_passed", "accepted"}
    missing = required - set(impressions.columns)
    if missing:
        raise ValueError(f"impressions missing columns: {sorted(missing)}")
    out = impressions[["session_id", "engineer_id", "challenge_id"]].copy()
    out["label"] = [
        rank_label(bool(a), bool(q), bool(c))
        for a, q, c in zip(impressions["applied"], impressions["quiz_passed"], impressions["accepted"], strict=True)
    ]
    return out


def scorer_labels(submissions: pd.DataFrame, criteria: tuple[str, ...]) -> pd.DataFrame:
    """Final rubric grades per submission, one column per criterion."""
    missing = set(criteria) - set(submissions.columns)
    if missing:
        raise ValueError(f"submissions missing rubric columns: {sorted(missing)}")
    return submissions[["id", *criteria]].rename(columns={"id": "submission_id"})


def skill_labels(quiz_answers: pd.DataFrame) -> pd.DataFrame:
    """Correct/incorrect per quiz answer, the target for pow-skill."""
    return quiz_answers[["engineer_id", "skill", "difficulty", "correct"]].astype({"correct": "int8"})
