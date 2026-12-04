"""pow-score training rows: features of a submission and the final rubric grades a reviewer gave it (0-100).

The snapshot path rebuilds each SubmissionIn the same way the app sends it (evidence counts only when measured), so
training and serving see the same features.
"""

from dataclasses import dataclass
from typing import Any

import pandas as pd

from pow_ml.data.synthetic import SyntheticDataset
from pow_ml.features.submission import SUBMISSION_FEATURE_NAMES, submission_features
from pow_ml.schemas import RUBRIC_CRITERIA, ChallengeIn, SubmissionEvidence, SubmissionIn

DIFFICULTY_LEVEL = {"beginner": 1, "intermediate": 2, "advanced": 3, "expert": 4}
GITHUB_COMMIT_PAGE = 100
STEP_POINTS = 20.0
FRAME_COLUMNS = ["submission_id", "challenge_id", "submitted_at", *SUBMISSION_FEATURE_NAMES, *RUBRIC_CRITERIA]


@dataclass(frozen=True)
class ScoreFrame:
    rows: pd.DataFrame
    diffs: list[str | None]


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [{str(k): v for k, v in row.items()} for row in frame.to_dict("records")]


def _challenge_from_synthetic(row: dict[str, Any]) -> ChallengeIn:
    return ChallengeIn(
        id=str(row["id"]),
        title=str(row["title"]),
        summary=str(row["summary"]),
        description=str(row["description"]),
        technologies=[str(t) for t in row["technologies"]],
        category=str(row["category"]),
        difficulty=int(row["difficulty"]),
        effort_hours=int(row["effort_hours"]),
        compensation_tnd=None,
        deadline=None,
        published=True,
    )


def synthetic_score_frame(dataset: SyntheticDataset) -> ScoreFrame:
    """Rows from the synthetic generator. Pipeline testing only; never evidence about POW users."""
    challenges = {str(r["id"]): _challenge_from_synthetic(r) for r in _records(dataset.challenges)}
    rows = []
    for sub in _records(dataset.submissions):
        submission = SubmissionIn(
            id=str(sub["id"]),
            challenge=challenges[str(sub["challenge_id"])],
            engineer_id=str(sub["engineer_id"]),
            explanation=f"Changed {sub['files_changed']} files with {sub['commits']} commits.",
            evidence=SubmissionEvidence(
                lines_added=int(sub["lines_added"]),
                lines_removed=int(sub["lines_removed"]),
                files_changed=int(sub["files_changed"]),
                test_files_changed=int(sub["test_files_changed"]),
                tests_passed=int(sub["tests_passed"]),
                tests_total=int(sub["tests_total"]),
                lint_warnings=int(sub["lint_warnings"]),
                commits=int(sub["commits"]),
                review_rounds=int(sub["review_rounds"]),
                has_figma=bool(sub["has_figma"]),
            ),
        )
        rows.append(
            {
                "submission_id": str(sub["id"]),
                "challenge_id": str(sub["challenge_id"]),
                "submitted_at": sub["submitted_at"],
                **submission_features(submission),
                **{c: float(sub[c]) for c in RUBRIC_CRITERIA},
            }
        )
    frame = pd.DataFrame(rows, columns=FRAME_COLUMNS)
    return ScoreFrame(rows=frame, diffs=[None] * len(frame))


def _commit_count(result: Any) -> int | None:
    commits = result.get("commits") if isinstance(result, dict) else None
    if not isinstance(commits, dict) or not isinstance(commits.get("total"), int):
        return None
    total = int(commits["total"])
    return None if total >= GITHUB_COMMIT_PAGE else total


def snapshot_score_frame(
    submissions: pd.DataFrame, evaluations: pd.DataFrame, challenges: pd.DataFrame, evidence: pd.DataFrame
) -> ScoreFrame:
    """Rows from an app snapshot: submissions_submission, submissions_evaluation (latest per submission),
    challenges_challenge and submissions_evidencecheck. Reviewer steps 1-5 become 0-100 (step x 20)."""
    latest = evaluations.sort_values("created_at", kind="mergesort").groupby("submission_id").tail(1)
    grades: dict[int, dict[str, Any]] = {int(r["submission_id"]): r["scores"] for r in _records(latest)}
    by_challenge = {int(r["id"]): r for r in _records(challenges)}
    commits: dict[int, int | None] = {}
    for r in _records(evidence[evidence["kind"] == "github-pr"].sort_values("checked_at", kind="mergesort")):
        commits[int(r["submission_id"])] = _commit_count(r["result"])
    rows = []
    for sub in _records(submissions):
        scores = grades.get(int(sub["id"]))
        ch = by_challenge.get(int(sub["challenge_id"]))
        if scores is None or ch is None or sub["submitted_at"] is None or pd.isna(sub["submitted_at"]):
            continue
        submission = SubmissionIn(
            id=str(sub["id"]),
            challenge=ChallengeIn(
                id=str(ch["id"]),
                title=str(ch["title"]),
                summary=str(ch["summary"]),
                description=str(ch["description"]),
                technologies=[str(t) for t in ch["technologies"]],
                category=str(ch["field"]),
                difficulty=DIFFICULTY_LEVEL[str(ch["difficulty"])],
                effort_hours=int(ch["max_effort_hours"]),
                compensation_tnd=None,
                deadline=None,
                published=True,
            ),
            engineer_id=str(sub["engineer_id"]),
            explanation=str(sub["explanation"] or ""),
            evidence=SubmissionEvidence(commits=commits.get(int(sub["id"])), has_figma=bool(sub["figma_url"])),
        )
        rows.append(
            {
                "submission_id": str(sub["id"]),
                "challenge_id": str(sub["challenge_id"]),
                "submitted_at": pd.Timestamp(sub["submitted_at"]),
                **submission_features(submission),
                **{c: float(scores[c]) * STEP_POINTS for c in RUBRIC_CRITERIA},
            }
        )
    frame = pd.DataFrame(rows, columns=FRAME_COLUMNS)
    return ScoreFrame(rows=frame, diffs=[None] * len(frame))
