"""Session keys for match impressions. A recorded session_id is used when present; derivation only covers old events."""

import pandas as pd

DERIVED_GAP = pd.Timedelta(minutes=30)
RECORDED = "recorded"
DERIVED = "derived"


def impression_sessions(events: pd.DataFrame) -> pd.DataFrame:
    """Return one row per match_impression with session_id and session_source.

    Expects columns: type, actor_id, entity_id, created_at, payload (dict). Rows with a payload
    session_id keep it (session_source "recorded"). Other rows are grouped per actor into sessions
    split by gaps longer than DERIVED_GAP (session_source "derived", session_id prefixed "derived-").
    """
    impressions = events[events["type"] == "match_impression"].copy()
    payloads = impressions["payload"].map(lambda p: p or {})
    impressions["recorded_session"] = payloads.map(lambda p: p.get("session_id"))
    impressions["position"] = payloads.map(lambda p: p.get("position"))
    impressions["surface"] = payloads.map(lambda p: p.get("surface"))
    impressions["created_at"] = pd.to_datetime(impressions["created_at"], utc=True)

    recorded = impressions["recorded_session"].notna()
    impressions["session_id"] = impressions["recorded_session"]
    impressions["session_source"] = RECORDED

    fallback = impressions.loc[~recorded].sort_values(["actor_id", "created_at"], kind="mergesort")
    if not fallback.empty:
        gap = fallback.groupby("actor_id")["created_at"].diff() > DERIVED_GAP
        new_session = gap | fallback["actor_id"].ne(fallback["actor_id"].shift())
        counter = new_session.cumsum()
        first_index = counter.groupby(fallback["actor_id"]).transform("min")
        ordinal = counter - first_index
        impressions.loc[fallback.index, "session_id"] = [
            f"derived-{actor}-{n}" for actor, n in zip(fallback["actor_id"], ordinal, strict=True)
        ]
        impressions.loc[fallback.index, "session_source"] = DERIVED

    columns = ["actor_id", "entity_id", "created_at", "position", "surface", "session_id", "session_source"]
    return impressions[columns].sort_values(["session_id", "position"], kind="mergesort").reset_index(drop=True)
