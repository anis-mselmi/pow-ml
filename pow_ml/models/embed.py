"""pow-embed: multilingual sentence embeddings for profile and challenge text, fine-tunable with MNRL."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sentence_transformers import InputExample, SentenceTransformer
from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss
from torch.utils.data import DataLoader

from pow_ml.features.match import challenge_text, profile_text

MODEL_BASE = "intfloat/multilingual-e5-small"
BASE_VERSION = "pow-embed-base"


class _Triplets:
    def __init__(self, triplets: list[tuple[str, str, str]]) -> None:
        self._examples = [InputExample(texts=list(t)) for t in triplets]

    def __len__(self) -> int:
        return len(self._examples)

    def __getitem__(self, index: int) -> InputExample:
        return self._examples[index]


def profile_texts(engineers: pd.DataFrame, skills: pd.DataFrame) -> dict[str, str]:
    grouped: dict[str, list[tuple[str, int]]] = {}
    for row in skills.to_dict("records"):
        grouped.setdefault(str(row["engineer_id"]), []).append((str(row["skill"]), int(row["level"])))
    texts: dict[str, str] = {}
    for row in engineers.to_dict("records"):
        eid = str(row["id"])
        texts[eid] = profile_text(
            str(row["headline"]),
            str(row["specialization"]),
            grouped.get(eid, []),
            [str(i) for i in row["interests"]],
        )
    return texts


def challenge_texts(challenges: pd.DataFrame) -> dict[str, str]:
    texts: dict[str, str] = {}
    for row in challenges.to_dict("records"):
        texts[str(row["id"])] = challenge_text(
            str(row["title"]),
            str(row["summary"]),
            str(row["description"]),
            [str(t) for t in row["technologies"]],
        )
    return texts


def build_triplets(
    impressions: pd.DataFrame, profiles: dict[str, str], challenges: dict[str, str], seed: int
) -> list[tuple[str, str, str]]:
    """For each applied impression, pair it with a shown-but-ignored challenge from the same session (hard negative)."""
    rng = np.random.default_rng(seed)
    triplets: list[tuple[str, str, str]] = []
    for _, session in impressions.groupby("session_id"):
        rows: list[dict[Any, Any]] = session.to_dict("records")
        positives = [r for r in rows if bool(r["applied"])]
        negatives = [r for r in rows if not bool(r["applied"])]
        if not negatives:
            continue
        for row in positives:
            neg = negatives[int(rng.integers(0, len(negatives)))]
            triplets.append(
                (
                    profiles[str(row["engineer_id"])],
                    challenges[str(row["challenge_id"])],
                    challenges[str(neg["challenge_id"])],
                )
            )
    return triplets


def session_recalls(
    model: "EmbedModel", impressions: pd.DataFrame, profiles: dict[str, str], challenges: dict[str, str], k: int = 10
) -> np.ndarray:
    """Recall@k of applied challenges among the challenges shown in each session that has an applied one."""
    recalls: list[float] = []
    for _, session in impressions.groupby("session_id"):
        positives = {str(c) for c, applied in zip(session["challenge_id"], session["applied"], strict=True) if applied}
        if not positives:
            continue
        engineer = str(session["engineer_id"].iloc[0])
        candidates = [str(c) for c in session["challenge_id"]]
        q = model.encode([profiles[engineer]])[0]
        d = model.encode([challenges[c] for c in candidates])
        order = np.argsort(-(d @ q))[:k]
        top = {candidates[i] for i in order}
        recalls.append(len(top & positives) / len(positives))
    return np.asarray(recalls, dtype=np.float64)


def recall_at_k(
    model: "EmbedModel", impressions: pd.DataFrame, profiles: dict[str, str], challenges: dict[str, str], k: int = 10
) -> float:
    """Mean per-session recall@k; NaN when no session has an applied challenge."""
    values = session_recalls(model, impressions, profiles, challenges, k)
    return float(values.mean()) if values.size else float("nan")


class EmbedModel:
    def __init__(self, source: str = MODEL_BASE, model_version: str = BASE_VERSION) -> None:
        self.model_version = model_version
        self._model = SentenceTransformer(source, device="cpu")

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(
            texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        return np.asarray(vectors, dtype=np.float32)

    def fit(
        self,
        triplets: list[tuple[str, str, str]],
        epochs: int = 2,
        batch_size: int = 16,
        learning_rate: float = 2e-5,
        seed: int = 0,
    ) -> None:
        torch.manual_seed(seed)
        self._freeze_token_embeddings()
        dataset: Any = _Triplets(triplets)
        loader: DataLoader[InputExample] = DataLoader(
            dataset,
            shuffle=True,
            batch_size=batch_size,
            generator=torch.Generator().manual_seed(seed),
        )
        loss = MultipleNegativesRankingLoss(self._model)
        self._model.fit(
            train_objectives=[(loader, loss)],
            epochs=epochs,
            warmup_steps=max(1, len(loader) // 10),
            optimizer_params={"lr": learning_rate},
            show_progress_bar=False,
        )

    def _freeze_token_embeddings(self) -> None:
        auto_model: Any = self._model[0].auto_model
        embeddings = auto_model.embeddings.word_embeddings
        embeddings.requires_grad_(False)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self._model.save(str(directory))

    @classmethod
    def load(cls, directory: Path, model_version: str) -> "EmbedModel":
        return cls(source=str(directory), model_version=model_version)
