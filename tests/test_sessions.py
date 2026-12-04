import uuid
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from pow_ml.data.sessions import DERIVED, RECORDED, impression_sessions
from pow_ml.events import Event, EventType, validate_payload

BASE = {"position": 0, "score": 0.5, "source": "rules", "model_version": "rules-1", "feature_snapshot": {}}


def _event(payload: dict[str, object], actor: str = "u-1") -> Event:
    return Event(
        id=str(uuid.uuid4()),
        type=EventType.MATCH_IMPRESSION,
        actor_id=actor,
        entity_id="c-1",
        model_version="rules-1",
        created_at=datetime(2026, 6, 1, tzinfo=UTC),
        payload=payload,
    )


def test_old_impression_without_session_is_still_readable() -> None:
    payload = validate_payload(_event(dict(BASE)))
    assert payload.model_dump()["session_id"] is None


def test_write_requires_session_and_surface() -> None:
    with pytest.raises(ValueError):
        validate_payload(_event(dict(BASE)), write=True)


def test_write_accepts_uuid_session_and_known_surface() -> None:
    payload = dict(BASE, session_id=str(uuid.uuid4()), surface="engineer_matches")
    assert validate_payload(_event(payload), write=True).model_dump()["surface"] == "engineer_matches"


@pytest.mark.parametrize(
    "extra",
    [
        {"session_id": "not-a-uuid", "surface": "engineer_matches"},
        {"session_id": str(uuid.uuid4()), "surface": "admin"},
    ],
)
def test_write_rejects_bad_session_or_surface(extra: dict[str, str]) -> None:
    with pytest.raises(ValueError):
        validate_payload(_event(dict(BASE, **extra)), write=True)


def _frame(rows: list[tuple[str, datetime, dict[str, object]]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"type": "match_impression", "actor_id": actor, "entity_id": "c", "created_at": when, "payload": payload}
            for actor, when, payload in rows
        ]
    )


def test_recorded_session_is_kept_and_marked_recorded() -> None:
    now = datetime(2026, 6, 1, tzinfo=UTC)
    out = impression_sessions(_frame([("u-1", now, dict(BASE, session_id="s-recorded", position=0))]))
    assert out["session_id"].tolist() == ["s-recorded"]
    assert out["session_source"].tolist() == [RECORDED]


def test_derived_sessions_split_on_gap_and_are_marked_derived() -> None:
    t0 = datetime(2026, 6, 1, 9, 0, tzinfo=UTC)
    rows = [
        ("u-1", t0, dict(BASE, position=0)),
        ("u-1", t0 + timedelta(minutes=1), dict(BASE, position=1)),
        ("u-1", t0 + timedelta(hours=2), dict(BASE, position=0)),
        ("u-2", t0, dict(BASE, position=0)),
    ]
    out = impression_sessions(_frame(rows))
    assert set(out["session_source"]) == {DERIVED}
    u1 = out[out["actor_id"] == "u-1"]
    assert u1["session_id"].nunique() == 2
    assert u1["session_id"].str.startswith("derived-u-1-").all()
    assert out[out["actor_id"] == "u-2"]["session_id"].tolist() == ["derived-u-2-0"]
