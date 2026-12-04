"""Ranking training rows: one row per shown challenge, grouped by session, with a graded label (labels.rank_label).

Real rows use the feature snapshot logged with each impression, so features are as of the moment the list was shown.
Impressions logged under an older feature schema lack the ranking features and are left out (and counted).
"""

from dataclasses import dataclass
from typing import Any

import pandas as pd

from pow_ml.data.synthetic import SyntheticDataset
from pow_ml.features.rank import RANK_FEATURE_NAMES, rank_features
from pow_ml.labels import rank_label
from pow_ml.schemas import ChallengeIn, EngineerHistory, EngineerIn, SkillIn

PASSED_STATUSES = frozenset({"qualified", "submitted", "completed"})
ACCEPTED_STATUSES = frozenset({"completed"})
FRAME_COLUMNS = ["session_id", "engineer_id", "challenge_id", "shown_at", "label", *RANK_FEATURE_NAMES]


@dataclass(frozen=True)
class RankFrame:
    rows: pd.DataFrame
    dropped_old_schema: int
    sessions: int


def _engineer(row: Any, skills: list[SkillIn]) -> EngineerIn:
    return EngineerIn(
        id=str(row.id),
        headline=str(row.headline),
        specialization=str(row.specialization),
        skills=skills,
        interests=[str(i) for i in row.interests],
        availability_hours_per_week=int(row.availability_hours_per_week),
        preferred_difficulty=int(row.preferred_difficulty),
        history=EngineerHistory(accepted_count=0, submitted_count=0, quiz_pass_rate=None),
    )


def _challenge(row: Any) -> ChallengeIn:
    return ChallengeIn(
        id=str(row.id),
        title=str(row.title),
        summary=str(row.summary),
        description=str(row.description),
        technologies=[str(t) for t in row.technologies],
        category=str(row.category),
        difficulty=int(row.difficulty),
        effort_hours=int(row.effort_hours),
        compensation_tnd=None,
        deadline=None,
        published=True,
    )


def synthetic_rank_frame(dataset: SyntheticDataset) -> RankFrame:
    """Ranking rows from the synthetic generator. Pipeline testing only; never evidence about POW users."""
    skills_by_engineer: dict[str, list[SkillIn]] = {
        str(eid): [
            SkillIn(name=str(s), level=int(lv), evidence="verified")
            for s, lv in zip(g["skill"], g["level"], strict=True)
        ]
        for eid, g in dataset.engineer_skills.groupby("engineer_id")
    }
    engineers = {str(r.id): _engineer(r, skills_by_engineer.get(str(r.id), [])) for r in dataset.engineers.itertuples()}
    challenges = {str(r.id): _challenge(r) for r in dataset.challenges.itertuples()}
    rows = []
    for imp in dataset.impressions.itertuples():
        features = rank_features(engineers[str(imp.engineer_id)], challenges[str(imp.challenge_id)])
        rows.append(
            {
                "session_id": str(imp.session_id),
                "engineer_id": str(imp.engineer_id),
                "challenge_id": str(imp.challenge_id),
                "shown_at": imp.shown_at,
                "label": rank_label(bool(imp.applied), bool(imp.quiz_passed), bool(imp.accepted)),
                **features,
            }
        )
    frame = pd.DataFrame(rows, columns=FRAME_COLUMNS)
    return RankFrame(rows=frame, dropped_old_schema=0, sessions=int(frame["session_id"].nunique()))


def snapshot_rank_frame(events: pd.DataFrame, applications: pd.DataFrame) -> RankFrame:
    """Ranking rows from an app snapshot: events_event (match_impression) and challenges_application.

    Applications count only when made at or after the impression (no outcome from before the list was shown).
    """
    impressions = events[events["type"] == "match_impression"].copy()
    payloads = impressions["payload"].map(lambda p: p or {})
    snapshots = payloads.map(lambda p: p.get("feature_snapshot") or {})
    complete = snapshots.map(lambda s: all(name in s for name in RANK_FEATURE_NAMES))
    dropped = int((~complete).sum())
    impressions = impressions[complete]
    snapshots = snapshots[complete]
    payloads = payloads[complete]
    base = pd.DataFrame(
        {
            "session_id": payloads.map(lambda p: p.get("session_id")).astype("string"),
            "engineer_id": impressions["actor_id"].astype(str),
            "challenge_id": impressions["entity_id"].astype(str),
            "shown_at": pd.to_datetime(impressions["created_at"], utc=True),
        }
    )
    for name in RANK_FEATURE_NAMES:
        base[name] = snapshots.map(lambda s, n=name: float(s[n])).to_numpy()
    base = base[base["session_id"].notna()]
    apps = applications.assign(
        engineer_id=applications["engineer_id"].astype(str),
        challenge_id=applications["challenge_id"].astype(str),
        applied_at=pd.to_datetime(applications["applied_at"], utc=True),
    )[["engineer_id", "challenge_id", "applied_at", "status"]]
    merged = base.merge(apps, on=["engineer_id", "challenge_id"], how="left")
    applied = merged["applied_at"].notna() & (merged["applied_at"] >= merged["shown_at"])
    passed = applied & merged["status"].isin(PASSED_STATUSES)
    accepted = applied & merged["status"].isin(ACCEPTED_STATUSES)
    merged["label"] = [rank_label(a, p, c) for a, p, c in zip(applied, passed, accepted, strict=True)]
    frame = merged[FRAME_COLUMNS].reset_index(drop=True)
    return RankFrame(rows=frame, dropped_old_schema=dropped, sessions=int(frame["session_id"].nunique()))
