"""pow-score: one LightGBM regressor per rubric criterion, with 10% / 90% quantile models for a confidence.

The draft is advisory: reviewers see it labelled AI, may copy it into their rubric, and must confirm every score.
"""

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from pow_ml.features.submission import SUBMISSION_FEATURE_NAMES, Encoder, code_vectors
from pow_ml.schemas import RUBRIC_CRITERIA, RUBRIC_MAX

MODEL_VERSION_PREFIX = "pow-score"
CODE_DIMS = 32
MIN_DIFFS_FOR_CODE = 50
QUANTILES = (0.1, 0.9)
DEFAULT_PARAMS: dict[str, Any] = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_child_samples": 10,
    "subsample": 0.8,
    "subsample_freq": 1,
    "reg_lambda": 1.0,
}


def code_columns(dims: int) -> list[str]:
    return [f"code_{i}" for i in range(dims)]


class ScoreModel:
    def __init__(self, params: dict[str, Any] | None = None, seed: int = 0) -> None:
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.seed = seed
        self.code_dims = 0
        self._pca: PCA | None = None
        self._boosters: dict[str, dict[str, lgb.Booster]] = {}

    @property
    def columns(self) -> list[str]:
        return [*SUBMISSION_FEATURE_NAMES, *code_columns(self.code_dims)]

    def _with_code(self, frame: pd.DataFrame, diffs: list[str | None] | None, encoder: Encoder | None) -> pd.DataFrame:
        out = frame[list(SUBMISSION_FEATURE_NAMES)].copy()
        if self.code_dims == 0:
            return out
        if self._pca is None or encoder is None or diffs is None:
            raise RuntimeError("code features need the encoder, the diffs and a fitted PCA")
        raw = code_vectors(diffs, encoder, int(self._pca.n_features_in_))
        reduced = np.full((len(diffs), self.code_dims), np.nan)
        present = ~np.isnan(raw).any(axis=1)
        if present.any():
            reduced[present] = self._pca.transform(raw[present])
        for i, name in enumerate(code_columns(self.code_dims)):
            out[name] = reduced[:, i]
        return out

    def fit(
        self,
        train: pd.DataFrame,
        diffs: list[str | None] | None = None,
        encoder: Encoder | None = None,
    ) -> "ScoreModel":
        """train: SUBMISSION_FEATURE_NAMES columns plus one grade column per rubric criterion (0-100)."""
        available = [d for d in (diffs or []) if d]
        if encoder is not None and len(available) >= MIN_DIFFS_FOR_CODE:
            vectors = encoder([d[:200_000] for d in available])
            self._pca = PCA(n_components=min(CODE_DIMS, vectors.shape[0], vectors.shape[1]), random_state=self.seed)
            self._pca.fit(vectors)
            self.code_dims = int(self._pca.n_components_)
        x = self._with_code(train, diffs, encoder)
        for criterion in RUBRIC_CRITERIA:
            y = train[criterion].to_numpy(dtype=float)
            models: dict[str, lgb.Booster] = {}
            point = lgb.LGBMRegressor(objective="regression_l1", random_state=self.seed, verbose=-1, **self.params)
            models["point"] = point.fit(x, y).booster_
            for alpha in QUANTILES:
                q = lgb.LGBMRegressor(
                    objective="quantile", alpha=alpha, random_state=self.seed, verbose=-1, **self.params
                )
                models[f"q{int(alpha * 100)}"] = q.fit(x, y).booster_
            self._boosters[criterion] = models
        return self

    def predict(
        self,
        frame: pd.DataFrame,
        diffs: list[str | None] | None = None,
        encoder: Encoder | None = None,
    ) -> tuple[pd.DataFrame, np.ndarray]:
        """Drafts per criterion (clipped to 0-100) and a confidence per row in [0, 1] from the 80% interval width."""
        if not self._boosters:
            raise RuntimeError("model is not fitted")
        x = self._with_code(frame, diffs, encoder).to_numpy()
        drafts = pd.DataFrame(index=frame.index)
        widths = []
        for criterion, models in self._boosters.items():
            drafts[criterion] = np.clip(models["point"].predict(x), 0.0, RUBRIC_MAX)
            low, high = np.asarray(models["q10"].predict(x)), np.asarray(models["q90"].predict(x))
            widths.append(np.clip(np.abs(high - low), 0.0, RUBRIC_MAX))
        confidence = np.clip(1.0 - np.mean(widths, axis=0) / RUBRIC_MAX, 0.0, 1.0)
        return drafts, confidence

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        for criterion, models in self._boosters.items():
            for kind, booster in models.items():
                booster.save_model(str(directory / f"{criterion}.{kind}.txt"))
        if self._pca is not None:
            np.savez(directory / "pca.npz", components=self._pca.components_, mean=self._pca.mean_)
        (directory / "params.json").write_text(
            json.dumps(
                {"params": self.params, "seed": self.seed, "code_dims": self.code_dims, "features": self.columns},
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: Path) -> "ScoreModel":
        raw = json.loads((directory / "params.json").read_text(encoding="utf-8"))
        model = cls(params=raw["params"], seed=int(raw["seed"]))
        model.code_dims = int(raw["code_dims"])
        if raw["features"] != model.columns:
            raise ValueError("artifact feature list does not match SUBMISSION_FEATURE_NAMES")
        if model.code_dims:
            stored = np.load(directory / "pca.npz")
            pca = PCA(n_components=model.code_dims)
            pca.components_ = stored["components"]
            pca.mean_ = stored["mean"]
            pca.n_components_ = model.code_dims
            pca.n_features_in_ = stored["components"].shape[1]
            pca.whiten = False
            model._pca = pca
        for criterion in RUBRIC_CRITERIA:
            model._boosters[criterion] = {
                kind: lgb.Booster(model_file=str(directory / f"{criterion}.{kind}.txt"))
                for kind in ("point", "q10", "q90")
            }
        return model
