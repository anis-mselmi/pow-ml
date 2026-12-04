import logging
from pathlib import Path

import pytest

from pow_ml import serve
from pow_ml.serve import ModelPredictor, load_all
from tests.factories import NOW, answer, challenge, engineer, skill


def _all_none() -> dict[str, str | None]:
    return {"skill": None, "embed": None, "rank": None, "score": None}


def test_no_revisions_means_every_component_uses_rules(tmp_path: Path) -> None:
    predictor = load_all(_all_none(), tmp_path)
    assert isinstance(predictor, ModelPredictor)
    for status in predictor.components.values():
        assert status.enabled is False
        assert status.source == "rules"
        assert status.reason == "no revision configured"


def test_score_is_gated_and_a_missing_rank_artifact_falls_back(tmp_path: Path) -> None:
    predictor = load_all({**_all_none(), "rank": "v1", "score": "v1"}, tmp_path)
    assert "release gate" in predictor.components["score"].reason
    assert predictor.components["rank"].source == "rules"
    assert predictor.components["rank"].enabled is False


def test_missing_local_artifact_with_no_token_is_skipped_with_reason(tmp_path: Path) -> None:
    predictor = load_all({**_all_none(), "skill": "v9"}, tmp_path, hub_token="")
    status = predictor.components["skill"]
    assert status.enabled is False
    assert "HF_TOKEN is not set" in status.reason


def test_hub_is_contacted_only_with_a_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    calls: list[tuple[str, str, str]] = []

    def fake_fetch(name: str, revision: str, token: str, destination: Path) -> Path:
        calls.append((name, revision, token))
        raise RuntimeError("network disabled in tests")

    monkeypatch.setattr(serve, "_fetch_from_hub", fake_fetch)
    load_all({**_all_none(), "skill": "v9"}, tmp_path, hub_token=None)
    assert calls == []
    predictor = load_all({**_all_none(), "skill": "v9"}, tmp_path, hub_token="secret-test-token")
    assert calls == [("skill", "v9", "secret-test-token")]
    assert "Hub fetch failed" in predictor.components["skill"].reason


def test_unknown_component_name_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown components"):
        load_all({"fine_tune": "v1"}, tmp_path)


def test_disabled_components_are_logged(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="pow_ml.serve"):
        load_all({**_all_none(), "rank": "v1"}, tmp_path)
    assert any("component rank disabled" in record.getMessage() for record in caplog.records)


def test_rules_path_answers_every_protocol_method(tmp_path: Path) -> None:
    predictor = load_all(_all_none(), tmp_path)
    eng = engineer("e-1", skills=[skill("Python", 4)], specialization="Backend", interests=["Backend"])
    chal = challenge("c-1", technologies=["Python"], category="Backend")
    ranked = predictor.rank(eng, [chal])
    assert ranked.source == "rules"
    assert ranked.items[0].features is not None
    assert predictor.rank_candidates(chal, [eng]).source == "rules"
    levels = predictor.skill_levels("e-1", [answer("e-1", "Python", 3, True)])
    assert levels.source == "rules"
    assert 0.0 < levels.levels["python"] < 1.0
    assert predictor.similarity(eng, chal) is None


def test_info_reports_each_component_and_the_feature_schema(tmp_path: Path) -> None:
    info = load_all(_all_none(), tmp_path).info()
    assert {"name", "version", "model_version", "feature_schema_version"} <= info.keys()
    for name in ("skill", "embed", "rank", "score"):
        assert info[f"{name}_source"] == "rules"
        assert info[f"{name}_reason"]


def test_rank_and_score_stay_rules_after_load(tmp_path: Path) -> None:
    predictor = load_all(_all_none(), tmp_path)
    eng = engineer("e-1", skills=[], specialization="Backend", interests=["Backend"])
    chal = challenge("c-1", technologies=["Python"], category="Backend", deadline=NOW.replace(year=2020))
    result = predictor.rank(eng, [chal])
    assert result.items[0].eligible is False
