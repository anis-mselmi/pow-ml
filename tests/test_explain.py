import numpy as np
import pytest

pytest.importorskip("lightgbm")

from pow_ml.data.ranking import synthetic_rank_frame
from pow_ml.data.splits import session_time_split
from pow_ml.data.synthetic import generate
from pow_ml.explain import NEGATIVE, POSITIVE, contributions, explain, reasons
from pow_ml.features.rank import RANK_FEATURE_NAMES, vector
from pow_ml.models.rank import RankModel

pytestmark = pytest.mark.serve


@pytest.fixture(scope="module")
def model_and_rows() -> tuple[RankModel, list[dict[str, float]]]:
    frame = synthetic_rank_frame(generate(seed=5, n_engineers=60, n_challenges=30, impressions_per_engineer=10))
    split = session_time_split(frame.rows, "session_id", "shown_at")
    model = RankModel(params={"n_estimators": 40}).fit(split.train, split.validation)
    rows = [
        dict(zip(RANK_FEATURE_NAMES, map(float, r), strict=True))
        for r in split.test[list(RANK_FEATURE_NAMES)].to_numpy()[:20]
    ]
    return model, rows


def test_every_feature_has_a_positive_and_a_negative_sentence() -> None:
    assert set(POSITIVE) == set(RANK_FEATURE_NAMES) == set(NEGATIVE)


def test_contributions_add_up_to_the_raw_score(model_and_rows: tuple[RankModel, list[dict[str, float]]]) -> None:
    model, rows = model_and_rows
    full = np.asarray(model.booster.predict(np.asarray([vector(r) for r in rows]), pred_contrib=True))
    assert np.allclose(full.sum(axis=1), model.predict(np.asarray([vector(r) for r in rows])))
    assert contributions(model, rows).shape == (len(rows), len(RANK_FEATURE_NAMES))


def test_reasons_are_fixed_sentences_ordered_by_strength() -> None:
    features = {name: 0.0 for name in RANK_FEATURE_NAMES} | {"matched_ratio": 0.5, "quiz_pass_rate": -1.0}
    contribution = np.zeros(len(RANK_FEATURE_NAMES))
    contribution[RANK_FEATURE_NAMES.index("matched_ratio")] = 0.4
    contribution[RANK_FEATURE_NAMES.index("quiz_pass_rate")] = -0.2
    contribution[RANK_FEATURE_NAMES.index("n_technologies")] = 1e-5
    assert reasons(features, contribution) == ["You have 50% of the listed technologies", "No quiz results yet"]


def test_explain_returns_at_most_k_sentences_per_row(model_and_rows: tuple[RankModel, list[dict[str, float]]]) -> None:
    model, rows = model_and_rows
    allowed = {t(v) for t in (*POSITIVE.values(), *NEGATIVE.values()) for v in (-1.0, 0.0, 0.5, 1.0, 3.0)}
    for sentences in explain(model, rows, k=2):
        assert len(sentences) <= 2
        assert all(
            s in allowed or s.startswith("You have ") or s.startswith("Strong measured level") for s in sentences
        )
