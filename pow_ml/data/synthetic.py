"""Synthetic POW-like data for pipeline tests only. Every row is flagged is_synthetic=True."""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

from pow_ml.schemas import RUBRIC_CRITERIA, RUBRIC_MAX

SKILLS = [
    "Python",
    "PyTorch",
    "Machine Learning",
    "ONNX",
    "SQL",
    "PostgreSQL",
    "Docker",
    "React",
    "TypeScript",
    "Java",
    "Spring Boot",
    "Redis",
    "Figma",
]
SPECIALIZATIONS = ["Backend", "Frontend", "Full-stack", "Data & ML", "DevOps & Cloud"]
START = datetime(2025, 1, 1, tzinfo=UTC)


@dataclass(frozen=True)
class SyntheticDataset:
    engineers: pd.DataFrame
    engineer_skills: pd.DataFrame
    challenges: pd.DataFrame
    quiz_answers: pd.DataFrame
    impressions: pd.DataFrame
    submissions: pd.DataFrame

    def tables(self) -> dict[str, pd.DataFrame]:
        return {
            "engineers": self.engineers,
            "engineer_skills": self.engineer_skills,
            "challenges": self.challenges,
            "quiz_answers": self.quiz_answers,
            "impressions": self.impressions,
            "submissions": self.submissions,
        }


def generate(
    seed: int = 0,
    n_engineers: int = 200,
    n_challenges: int = 80,
    n_days: int = 540,
    impressions_per_engineer: int = 30,
) -> SyntheticDataset:
    rng = np.random.default_rng(seed)
    engineers, skills = _engineers(rng, n_engineers)
    challenges = _challenges(rng, n_challenges, n_days)
    quiz = _quiz_answers(rng, engineers, skills, n_days)
    impressions = _impressions(rng, engineers, skills, challenges, n_days, impressions_per_engineer)
    submissions = _submissions(rng, impressions, challenges, skills)
    return SyntheticDataset(
        engineers=engineers,
        engineer_skills=skills,
        challenges=challenges,
        quiz_answers=quiz,
        impressions=impressions,
        submissions=submissions,
    )


def _engineers(rng: np.random.Generator, n: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    skill_rows = []
    for i in range(n):
        eid = f"syn-e-{i:04d}"
        spec = str(rng.choice(SPECIALIZATIONS))
        interests = list(rng.choice(SPECIALIZATIONS, size=2, replace=False))
        rows.append(
            {
                "id": eid,
                "headline": f"{spec} engineer",
                "specialization": spec,
                "interests": interests,
                "availability_hours_per_week": int(rng.choice([0, 10, 20, 30, 40])),
                "preferred_difficulty": int(rng.integers(1, 5)),
                "is_synthetic": True,
            }
        )
        chosen = rng.choice(SKILLS, size=int(rng.integers(3, 7)), replace=False)
        for skill in chosen:
            skill_rows.append(
                {
                    "engineer_id": eid,
                    "skill": str(skill),
                    "level": int(rng.integers(1, 6)),
                    "evidence": str(rng.choice(["verified", "record", "self_declared"])),
                    "is_synthetic": True,
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(skill_rows)


def _challenges(rng: np.random.Generator, n: int, n_days: int) -> pd.DataFrame:
    rows = []
    for i in range(n):
        created = START + timedelta(days=int(rng.integers(0, n_days)))
        category = str(rng.choice(SPECIALIZATIONS))
        techs = list(rng.choice(SKILLS, size=int(rng.integers(2, 5)), replace=False))
        rows.append(
            {
                "id": f"syn-c-{i:04d}",
                "title": f"{category} challenge on {techs[0]} and {techs[1]}",
                "summary": f"Improve a {category.lower()} component that uses {', '.join(techs)}.",
                "description": f"Synthetic challenge text for pipeline tests. Work with {', '.join(techs)}.",
                "category": category,
                "technologies": techs,
                "difficulty": int(rng.integers(1, 6)),
                "effort_hours": int(rng.choice([4, 8, 12, 16, 24, 32])),
                "published": True,
                "created_at": created,
                "is_synthetic": True,
            }
        )
    return pd.DataFrame(rows)


QUESTIONS_PER_SKILL = 12


def _question_bank(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for skill in SKILLS:
        for k in range(QUESTIONS_PER_SKILL):
            rows.append(
                {
                    "question_id": f"syn-q-{skill.lower().replace(' ', '-')}-{k:02d}",
                    "skill": skill,
                    "difficulty": int(rng.integers(1, 6)),
                }
            )
    return pd.DataFrame(rows)


def _quiz_answers(rng: np.random.Generator, engineers: pd.DataFrame, skills: pd.DataFrame, n_days: int) -> pd.DataFrame:
    bank = _question_bank(rng)
    rows = []
    for _, row in skills.iterrows():
        pool = bank[bank["skill"] == row["skill"]]
        picks = rng.choice(len(pool), size=int(rng.integers(3, 8)), replace=False)
        for idx in picks:
            question = pool.iloc[int(idx)]
            difficulty = int(question["difficulty"])
            p_correct = _sigmoid(1.2 * (int(row["level"]) - difficulty) + 0.3)
            rows.append(
                {
                    "engineer_id": row["engineer_id"],
                    "question_id": question["question_id"],
                    "skill": row["skill"],
                    "difficulty": difficulty,
                    "correct": bool(rng.random() < p_correct),
                    "time_ms": int(rng.integers(3_000, 90_000)),
                    "answered_at": START + timedelta(days=int(rng.integers(0, n_days))),
                    "is_synthetic": True,
                }
            )
    return pd.DataFrame(rows)


def _match_signal(engineer_row: pd.Series, skill_map: dict[str, int], challenge_row: pd.Series) -> float:
    techs = list(challenge_row["technologies"])
    coverage = sum(skill_map.get(t, 0) for t in techs) / (5 * max(len(techs), 1))
    gap = abs(int(engineer_row["preferred_difficulty"]) - int(challenge_row["difficulty"]))
    field_bonus = 1.0 if engineer_row["specialization"] == challenge_row["category"] else 0.0
    return 2.5 * coverage + 0.5 * (1 - gap / 4) + 0.5 * field_bonus - 1.6


def _impressions(
    rng: np.random.Generator,
    engineers: pd.DataFrame,
    skills: pd.DataFrame,
    challenges: pd.DataFrame,
    n_days: int,
    per_engineer: int,
) -> pd.DataFrame:
    skill_maps: dict[str, dict[str, int]] = {
        str(eid): {str(k): int(v) for k, v in zip(g["skill"], g["level"], strict=True)}
        for eid, g in skills.groupby("engineer_id")
    }
    eng_index = engineers.set_index("id")
    challenge_index = challenges.set_index("id")
    rows = []
    for session_no, (eid, eng) in enumerate(eng_index.iterrows()):
        shown_ids = rng.choice(challenges["id"].to_numpy(), size=min(per_engineer, len(challenges)), replace=False)
        base_time = START + timedelta(days=int(rng.integers(0, n_days)))
        for position, cid in enumerate(shown_ids):
            ch = challenge_index.loc[cid]
            signal = _match_signal(eng, skill_maps.get(str(eid), {}), ch)
            applied = bool(rng.random() < _sigmoid(2.0 * signal))
            quiz_passed = applied and bool(rng.random() < _sigmoid(2.0 * signal + 0.3))
            accepted = quiz_passed and bool(rng.random() < _sigmoid(2.0 * signal - 0.2))
            rows.append(
                {
                    "session_id": f"syn-s-{session_no:05d}",
                    "engineer_id": eid,
                    "challenge_id": cid,
                    "position": position,
                    "shown_at": base_time + timedelta(minutes=position),
                    "applied": applied,
                    "quiz_passed": quiz_passed,
                    "accepted": accepted,
                    "is_synthetic": True,
                }
            )
    return pd.DataFrame(rows)


def _submissions(
    rng: np.random.Generator, impressions: pd.DataFrame, challenges: pd.DataFrame, skills: pd.DataFrame
) -> pd.DataFrame:
    accepted = impressions[impressions["accepted"]].reset_index(drop=True)
    diff = challenges.set_index("id")["difficulty"]
    rows = []
    for i, imp in accepted.iterrows():
        base = float(np.clip(75.0 - 8.0 * diff.loc[imp["challenge_id"]] + rng.normal(0, 10), 0, RUBRIC_MAX))
        grades = {c: float(np.clip(base + rng.normal(0, 8), 0, RUBRIC_MAX)) for c in RUBRIC_CRITERIA}
        rows.append(
            {
                "id": f"syn-sub-{i:05d}",
                "engineer_id": imp["engineer_id"],
                "challenge_id": imp["challenge_id"],
                "submitted_at": imp["shown_at"] + timedelta(days=7),
                "lines_added": int(rng.integers(10, 800)),
                "lines_removed": int(rng.integers(0, 200)),
                "files_changed": int(rng.integers(1, 20)),
                "test_files_changed": int(rng.integers(0, 6)),
                "tests_passed": int(rng.integers(0, 20)),
                "tests_total": 20,
                "lint_warnings": int(rng.integers(0, 15)),
                "commits": int(rng.integers(1, 12)),
                "review_rounds": int(rng.integers(0, 4)),
                "has_figma": bool(rng.random() < 0.2),
                **grades,
                "is_synthetic": True,
            }
        )
    return pd.DataFrame(rows)


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))
