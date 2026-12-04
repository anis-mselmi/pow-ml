import numpy as np
import pandas as pd
import pytest

from pow_ml.data.synthetic import SyntheticDataset, generate
from pow_ml.models.embed import (
    EmbedModel,
    build_triplets,
    challenge_texts,
    profile_texts,
    recall_at_k,
)

DEMOGRAPHIC_WORDS = ("gender", "age", "location", "university", "photo", "bio", "name")


class KeywordEncoder:
    model_version = "keyword-test"

    def __init__(self, vocabulary: list[str]) -> None:
        self.vocabulary = vocabulary

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = np.array([[1.0 if word in text.lower() else 0.0 for word in self.vocabulary] for text in texts])
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return np.asarray(vectors / np.maximum(norms, 1e-9))


@pytest.fixture(scope="module")
def data() -> SyntheticDataset:
    return generate(seed=11, n_engineers=30, n_challenges=12, n_days=120, impressions_per_engineer=8)


def test_profile_and_challenge_texts_have_prefixes_and_no_demographics(data: SyntheticDataset) -> None:
    profiles = profile_texts(data.engineers, data.engineer_skills)
    challenges = challenge_texts(data.challenges)
    assert len(profiles) == len(data.engineers)
    assert len(challenges) == len(data.challenges)
    assert all(t.startswith("query: ") for t in profiles.values())
    assert all(t.startswith("passage: ") for t in challenges.values())
    for text in [*profiles.values(), *challenges.values()]:
        lowered = text.lower()
        for word in DEMOGRAPHIC_WORDS:
            assert f" {word} " not in f" {lowered} ", word


def test_triplets_use_shown_but_ignored_negatives(data: SyntheticDataset) -> None:
    profiles = profile_texts(data.engineers, data.engineer_skills)
    challenges = challenge_texts(data.challenges)
    triplets = build_triplets(data.impressions, profiles, challenges, seed=0)
    assert triplets
    for anchor, positive, negative in triplets:
        assert anchor in profiles.values()
        assert positive in challenges.values()
        assert negative in challenges.values()
        assert positive != negative


def test_triplets_empty_when_sessions_have_no_negatives() -> None:
    impressions = pd.DataFrame(
        [
            {"session_id": "s", "engineer_id": "e", "challenge_id": "c", "applied": True},
        ]
    )
    assert build_triplets(impressions, {"e": "q"}, {"c": "p"}, seed=0) == []


def test_recall_at_k_matches_hand_computed_value() -> None:
    impressions = pd.DataFrame(
        [
            {"session_id": "s1", "engineer_id": "e1", "challenge_id": "python", "applied": True},
            {"session_id": "s1", "engineer_id": "e1", "challenge_id": "java", "applied": False},
            {"session_id": "s2", "engineer_id": "e2", "challenge_id": "java", "applied": True},
            {"session_id": "s2", "engineer_id": "e2", "challenge_id": "python", "applied": False},
        ]
    )
    profiles = {"e1": "python", "e2": "java"}
    challenges = {"python": "python", "java": "java"}
    encoder = KeywordEncoder(["python", "java"])
    assert recall_at_k(encoder, impressions, profiles, challenges, k=1) == 1.0  # type: ignore[arg-type]
    assert recall_at_k(encoder, impressions, {"e1": "java", "e2": "python"}, challenges, k=1) == 0.0  # type: ignore[arg-type]


def test_recall_is_nan_without_positives() -> None:
    impressions = pd.DataFrame([{"session_id": "s", "engineer_id": "e", "challenge_id": "c", "applied": False}])
    result = recall_at_k(KeywordEncoder(["c"]), impressions, {"e": "c"}, {"c": "c"})  # type: ignore[arg-type]
    assert np.isnan(result)


@pytest.mark.serve
def test_base_model_returns_normalised_vectors() -> None:
    pytest.importorskip("sentence_transformers")
    model = EmbedModel()
    vectors = model.encode(["query: backend engineer", "passage: spring boot api"])
    assert vectors.shape == (2, model._model.get_sentence_embedding_dimension())
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)
    assert model.model_version == "pow-embed-base"


def test_paired_bootstrap_detects_a_clear_difference_and_zero_difference() -> None:
    from pow_ml.evaluate import paired_bootstrap_ci

    control = np.full(40, 0.4)
    better = control + 0.2
    low, high = paired_bootstrap_ci(better, control, seed=0)
    assert low > 0.0 and high >= low
    low0, high0 = paired_bootstrap_ci(control, control, seed=0)
    assert low0 == 0.0 == high0


def test_paired_bootstrap_rejects_mismatched_arrays() -> None:
    from pow_ml.evaluate import paired_bootstrap_ci

    with pytest.raises(ValueError):
        paired_bootstrap_ci(np.zeros(3), np.zeros(4))


@pytest.mark.serve
def test_fine_tune_smoke_runs_and_changes_embeddings() -> None:
    pytest.importorskip("sentence_transformers")
    model = EmbedModel()
    probe = ["query: backend engineer with spring boot"]
    before = model.encode(probe)
    triplets = [
        ("query: backend engineer", "passage: spring boot api", "passage: figma dashboard design"),
        ("query: frontend engineer", "passage: react auth flow", "passage: java batch job"),
    ]
    model.fit(triplets * 4, epochs=2, batch_size=2, learning_rate=1e-4, seed=0)
    after = model.encode(probe)
    assert after.shape == before.shape
    assert not np.allclose(before, after)
