from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("lightgbm")

from pow_ml.artifacts import ArtifactMetadata, write_metadata
from pow_ml.data.ranking import snapshot_rank_frame, synthetic_rank_frame
from pow_ml.data.splits import session_time_split
from pow_ml.data.synthetic import generate
from pow_ml.evaluate import average_precision, ranking_metrics
from pow_ml.features.rank import RANK_FEATURE_NAMES, rank_features, rules_score
from pow_ml.models.rank import RankModel, to_unit_score
from pow_ml.rules import RulesPredictor
from pow_ml.serve import load_all
from tests.factories import challenge, engineer, skill

pytestmark = pytest.mark.serve
ALL_NONE: dict[str, str | None] = {"skill": None, "embed": None, "rank": None, "score": None}


@pytest.fixture(scope="module")
def trained() -> tuple[RankModel, object]:
    frame = synthetic_rank_frame(generate(seed=3, n_engineers=80, n_challenges=40, impressions_per_engineer=12))
    split = session_time_split(frame.rows, "session_id", "shown_at")
    return RankModel(params={"n_estimators": 40}).fit(split.train, split.validation), split


def _write(model: RankModel, root: Path, revision: str, synthetic: bool) -> None:
    directory = root / "pow-rank" / revision
    model.save(directory)
    write_metadata(
        directory, ArtifactMetadata.new("pow-rank", f"pow-rank-test-{revision}", None, {}, synthetic=synthetic)
    )


def test_rules_score_from_features_reproduces_the_rules_predictor() -> None:
    eng = engineer("e-1", skills=[skill("Python", 4)], specialization="Backend", interests=["Backend"])
    chal = challenge("c-1", technologies=["Python", "Docker"], category="Backend")
    item = RulesPredictor().rank(eng, [chal]).items[0]
    assert item.features == rank_features(eng, chal)
    assert rules_score(item.features) == pytest.approx(item.score, abs=1e-4)


def test_snapshot_rows_use_logged_features_and_only_later_applications() -> None:
    import pandas as pd

    snapshot = {name: 0.5 for name in RANK_FEATURE_NAMES}
    shown = pd.Timestamp("2026-12-01T10:00:00Z")
    events = pd.DataFrame(
        [
            {
                "type": "match_impression",
                "actor_id": "1",
                "entity_id": "10",
                "created_at": shown,
                "payload": {"session_id": "s", "feature_snapshot": snapshot},
            },
            {
                "type": "match_impression",
                "actor_id": "1",
                "entity_id": "11",
                "created_at": shown,
                "payload": {"session_id": "s", "feature_snapshot": snapshot},
            },
            {
                "type": "match_impression",
                "actor_id": "1",
                "entity_id": "12",
                "created_at": shown,
                "payload": {"session_id": "s", "feature_snapshot": {"skill_coverage": 1.0}},
            },
        ]
    )
    applications = pd.DataFrame(
        [
            {
                "engineer_id": 1,
                "challenge_id": 10,
                "applied_at": shown + pd.Timedelta(minutes=5),
                "status": "completed",
            },
            {"engineer_id": 1, "challenge_id": 11, "applied_at": shown - pd.Timedelta(days=1), "status": "applied"},
        ]
    )
    frame = snapshot_rank_frame(events, applications)
    assert frame.dropped_old_schema == 1
    assert dict(zip(frame.rows["challenge_id"], frame.rows["label"], strict=True)) == {"10": 3, "11": 0}


def test_model_trains_saves_loads_and_scores(trained: tuple[RankModel, object], tmp_path: Path) -> None:
    model, split = trained
    model.save(tmp_path)
    loaded = RankModel.load(tmp_path)
    test = split.test  # type: ignore[attr-defined]
    assert np.allclose(model.predict(test), loaded.predict(test))
    metrics = ranking_metrics(test.assign(model=loaded.predict(test)), ["model"])
    assert metrics["model"]["ndcg"].size > 0
    assert 0.0 <= float(np.nanmean(metrics["model"]["ndcg"])) <= 1.0


def test_average_precision() -> None:
    assert average_precision(np.array([0, 1, 0, 1]), np.array([0.9, 0.8, 0.1, 0.7])) == pytest.approx(
        (1 / 2 + 2 / 3) / 2
    )
    assert np.isnan(average_precision(np.array([0, 0]), np.array([0.1, 0.2])))


def test_synthetic_rank_artifact_is_never_served(trained: tuple[RankModel, object], tmp_path: Path) -> None:
    _write(trained[0], tmp_path, "v1", synthetic=True)
    status = load_all({**ALL_NONE, "rank": "v1"}, tmp_path).components["rank"]
    assert status.enabled is False and "synthetic" in status.reason


def test_real_rank_artifact_reorders_eligible_items_and_keeps_rules_reasons(
    trained: tuple[RankModel, object], tmp_path: Path
) -> None:
    _write(trained[0], tmp_path, "v2", synthetic=False)
    predictor = load_all({**ALL_NONE, "rank": "v2"}, tmp_path)
    assert predictor.components["rank"].enabled is True
    eng = engineer("e-1", skills=[skill("Python", 4)], specialization="Backend", interests=["Backend"])
    items = [challenge(f"c-{i}", technologies=["Python"], category="Backend") for i in range(3)]
    closed = challenge("c-closed", technologies=["Python"], category="Backend", published=False)
    result = predictor.rank(eng, [*items, closed])
    assert result.source == "model" and result.model_version == "pow-rank-test-v2"
    assert result.items[-1].id == "c-closed" and result.items[-1].eligible is False
    assert all(item.reasons for item in result.items)
    eligible = [item for item in result.items if item.eligible]
    assert all(item.reasons[-1].startswith("Covers ") for item in eligible)
    assert predictor.rank_candidates(items[0], [eng]).source == "rules"


def test_rank_model_failure_falls_back_to_rules(trained: tuple[RankModel, object], tmp_path: Path) -> None:
    _write(trained[0], tmp_path, "v3", synthetic=False)
    predictor = load_all({**ALL_NONE, "rank": "v3"}, tmp_path)

    class Broken:
        def predict(self, _: object) -> np.ndarray:
            raise RuntimeError("boom")

    predictor._rank = Broken()  # type: ignore[assignment]
    eng = engineer("e-1", skills=[skill("Python", 4)], specialization="Backend", interests=["Backend"])
    assert predictor.rank(eng, [challenge("c-1", technologies=["Python"], category="Backend")]).source == "rules"


def test_unit_score_is_monotone() -> None:
    raw = np.array([-3.0, -0.5, 0.0, 2.0])
    unit = to_unit_score(raw)
    assert np.all(np.diff(unit) > 0) and unit.min() > 0 and unit.max() < 1
