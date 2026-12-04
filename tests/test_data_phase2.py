import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from pow_ml.data.extract import SNAPSHOT_TABLES, extract_snapshot, load_snapshot, write_frames
from pow_ml.data.splits import session_time_split, time_split
from pow_ml.data.synthetic import SyntheticDataset, generate
from pow_ml.labels import rank_label, ranking_labels, scorer_labels, skill_labels
from pow_ml.schemas import RUBRIC_CRITERIA


@pytest.fixture(scope="module")
def dataset() -> SyntheticDataset:
    return generate(seed=7, n_engineers=40, n_challenges=20, n_days=200, impressions_per_engineer=10)


def test_generation_is_deterministic() -> None:
    a = generate(seed=3, n_engineers=10, n_challenges=8, n_days=60, impressions_per_engineer=5)
    b = generate(seed=3, n_engineers=10, n_challenges=8, n_days=60, impressions_per_engineer=5)
    for name, frame in a.tables().items():
        pd.testing.assert_frame_equal(frame, b.tables()[name])


def test_every_synthetic_row_is_flagged(dataset: SyntheticDataset) -> None:
    tables = dataset.tables()
    for name, frame in tables.items():
        assert len(frame) > 0, name
        assert frame["is_synthetic"].all(), name


def test_rank_label_hierarchy() -> None:
    assert rank_label(False, False, False) == 0
    assert rank_label(True, False, False) == 1
    assert rank_label(True, True, False) == 2
    assert rank_label(True, True, True) == 3
    assert rank_label(False, False, True) == 3


def test_ranking_labels_cover_all_grades(dataset: SyntheticDataset) -> None:
    labels = ranking_labels(dataset.impressions)
    assert set(labels["label"].unique()) <= {0, 1, 2, 3}
    assert len(labels) == len(dataset.impressions)


def test_ranking_labels_reject_missing_columns() -> None:
    with pytest.raises(ValueError):
        ranking_labels(pd.DataFrame({"session_id": [], "engineer_id": [], "challenge_id": []}))


def test_scorer_and_skill_labels(dataset: SyntheticDataset) -> None:
    scores = scorer_labels(dataset.submissions, RUBRIC_CRITERIA)
    assert list(scores.columns) == ["submission_id", *RUBRIC_CRITERIA]
    skills = skill_labels(dataset.quiz_answers)
    assert set(skills["correct"].unique()) <= {0, 1}
    with pytest.raises(ValueError):
        scorer_labels(pd.DataFrame({"id": []}), RUBRIC_CRITERIA)


def test_time_split_is_ordered_and_complete(dataset: SyntheticDataset) -> None:
    frame = dataset.impressions
    split = time_split(frame, "shown_at")
    assert len(split.train) + len(split.validation) + len(split.test) == len(frame)
    assert len(split.train) > 0 and len(split.validation) > 0 and len(split.test) > 0
    assert split.train["shown_at"].max() <= split.validation["shown_at"].min()
    assert split.validation["shown_at"].max() <= split.test["shown_at"].min()


def test_time_split_rejects_bad_fractions(dataset: SyntheticDataset) -> None:
    with pytest.raises(ValueError):
        time_split(dataset.impressions, "shown_at", val_fraction=0.6, test_fraction=0.5)


def test_session_split_never_straddles_sessions(dataset: SyntheticDataset) -> None:
    frame = dataset.impressions
    split = session_time_split(frame, "session_id", "shown_at")
    sets = [set(s.session_id) for s in (split.train, split.validation, split.test)]
    assert not (sets[0] & sets[1]) and not (sets[1] & sets[2]) and not (sets[0] & sets[2])
    assert sum(len(s) for s in (split.train, split.validation, split.test)) == len(frame)


def test_write_frames_then_load_verifies_checksums(tmp_path: Path, dataset: SyntheticDataset) -> None:
    manifest = write_frames(dataset.tables(), tmp_path / "snap", is_synthetic=True)
    loaded_manifest, frames = load_snapshot(tmp_path / "snap")
    assert loaded_manifest.snapshot_hash == manifest.snapshot_hash
    assert loaded_manifest.is_synthetic is True
    assert set(frames) == set(dataset.tables())


def test_tampered_snapshot_is_rejected(tmp_path: Path, dataset: SyntheticDataset) -> None:
    out = tmp_path / "snap"
    write_frames(dataset.tables(), out, is_synthetic=True)
    pd.DataFrame({"x": [1]}).to_parquet(out / "impressions.parquet", index=False)
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_snapshot(out)


def test_extract_snapshot_reads_tables_and_writes_manifest(tmp_path: Path) -> None:
    db = tmp_path / "pow.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE events (id TEXT, type TEXT, actor_id TEXT, entity_id TEXT, payload TEXT)")
    con.executemany(
        "INSERT INTO events VALUES (?, ?, ?, ?, ?)",
        [("e1", "applied", "u1", "c1", "{}"), ("e2", "hired", "u2", "c1", "{}")],
    )
    con.commit()
    con.close()

    manifest = extract_snapshot(
        f"sqlite:///{db.as_posix()}", tmp_path / "out", include_synthetic=True, tables=("events",)
    )
    assert manifest.is_synthetic is True
    assert manifest.tables[0].rows == 2
    _, frames = load_snapshot(tmp_path / "out")
    assert len(frames["events"]) == 2


def test_default_tables_are_the_pow_django_tables() -> None:
    assert SNAPSHOT_TABLES == (
        "events_event",
        "accounts_engineerprofile",
        "challenges_challenge",
        "challenges_application",
        "submissions_submission",
        "submissions_evaluation",
        "submissions_evidencecheck",
        "quizzes_quizanswer",
    )


def test_extract_without_synthetic_rows_is_refused(tmp_path: Path) -> None:
    db = tmp_path / "pow.db"
    sqlite3.connect(db).close()
    with pytest.raises(NotImplementedError, match="include_synthetic"):
        extract_snapshot(f"sqlite:///{db.as_posix()}", tmp_path / "out", include_synthetic=False, tables=("events",))
