"""pow-rank: LightGBM LambdaMART over the ranking features, grouped by /matches session."""

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from pow_ml.features.rank import RANK_FEATURE_NAMES

MODEL_VERSION_PREFIX = "pow-rank"
DEFAULT_PARAMS: dict[str, Any] = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_child_samples": 20,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.9,
    "reg_lambda": 1.0,
}


def _ordered(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values(["session_id", "shown_at"], kind="mergesort").reset_index(drop=True)


def group_sizes(frame: pd.DataFrame) -> np.ndarray:
    """Rows per session, in the order of an ordered frame."""
    return frame.groupby("session_id", sort=False).size().to_numpy()


class RankModel:
    def __init__(self, params: dict[str, Any] | None = None, seed: int = 0) -> None:
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.seed = seed
        self._booster: lgb.Booster | None = None

    @property
    def fitted(self) -> bool:
        return self._booster is not None

    def fit(self, train: pd.DataFrame, validation: pd.DataFrame | None = None) -> "RankModel":
        ordered = _ordered(train)
        ranker = lgb.LGBMRanker(objective="lambdarank", random_state=self.seed, verbose=-1, **self.params)
        fit_args: dict[str, Any] = {}
        if validation is not None and not validation.empty:
            val = _ordered(validation)
            fit_args = {
                "eval_X": (val[list(RANK_FEATURE_NAMES)],),
                "eval_y": (val["label"],),
                "eval_group": [group_sizes(val)],
                "eval_at": [5],
                "callbacks": [lgb.early_stopping(30, verbose=False)],
            }
        ranker.fit(ordered[list(RANK_FEATURE_NAMES)], ordered["label"], group=group_sizes(ordered), **fit_args)
        self._booster = ranker.booster_
        return self

    def predict(self, features: np.ndarray | pd.DataFrame) -> np.ndarray:
        if self._booster is None:
            raise RuntimeError("model is not fitted")
        matrix = features[list(RANK_FEATURE_NAMES)].to_numpy() if isinstance(features, pd.DataFrame) else features
        return np.asarray(self._booster.predict(matrix, num_iteration=self._booster.best_iteration or None))

    @property
    def booster(self) -> lgb.Booster:
        if self._booster is None:
            raise RuntimeError("model is not fitted")
        return self._booster

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(directory / "model.txt"))
        (directory / "params.json").write_text(
            json.dumps({"params": self.params, "seed": self.seed, "features": list(RANK_FEATURE_NAMES)}, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: Path) -> "RankModel":
        raw = json.loads((directory / "params.json").read_text(encoding="utf-8"))
        if raw["features"] != list(RANK_FEATURE_NAMES):
            raise ValueError("artifact feature list does not match RANK_FEATURE_NAMES")
        model = cls(params=raw["params"], seed=int(raw["seed"]))
        model._booster = lgb.Booster(model_file=str(directory / "model.txt"))
        return model


def to_unit_score(raw: np.ndarray) -> np.ndarray:
    """Map ranker scores to [0, 1] with a logistic. Monotone, so the order is unchanged; not a probability."""
    return np.asarray(1.0 / (1.0 + np.exp(-raw)))
