"""pow-skill: 2PL item response model. Ability per (engineer, skill), discrimination and difficulty per question."""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss, roc_auc_score
from torch import nn
from torch.nn import functional as F

from pow_ml.features.common import normalise

PRIOR_CENTRE = 3.0
MODEL_VERSION_PREFIX = "pow-skill"


def prior_difficulty(declared: np.ndarray | pd.Series) -> np.ndarray:
    return np.asarray(declared, dtype=np.float64) - PRIOR_CENTRE


@dataclass(frozen=True)
class FitReport:
    epochs: int
    best_validation_loss: float


class SkillIRT:
    def __init__(self, seed: int = 0, l2_theta: float = 0.05, l2_delta: float = 0.5) -> None:
        self.seed = seed
        self.l2_theta = l2_theta
        self.l2_delta = l2_delta
        self.question_ids: list[str] = []
        self.question_index: dict[str, int] = {}
        self.question_prior: np.ndarray = np.zeros(0)
        self.discrimination_raw: np.ndarray = np.zeros(0)
        self.difficulty_delta: np.ndarray = np.zeros(0)

    @property
    def fitted(self) -> bool:
        return len(self.question_ids) > 0

    def fit(
        self,
        train: pd.DataFrame,
        validation: pd.DataFrame,
        max_epochs: int = 600,
        patience: int = 40,
        learning_rate: float = 0.05,
    ) -> FitReport:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self._build_vocab(train)
        engineers = sorted(train["engineer_id"].astype(str).unique())
        skills = sorted(train["skill"].map(normalise).unique())
        eng_idx = {e: i for i, e in enumerate(engineers)}
        skill_idx = {s: i for i, s in enumerate(skills)}

        tr = self._tensors(train, eng_idx, skill_idx)
        va = self._tensors(validation, eng_idx, skill_idx)

        theta = nn.Parameter(torch.zeros(len(engineers), len(skills), dtype=torch.float64))
        a_raw = nn.Parameter(torch.tensor(self.discrimination_raw, dtype=torch.float64))
        delta = nn.Parameter(torch.tensor(self.difficulty_delta, dtype=torch.float64))
        prior = torch.tensor(self.question_prior, dtype=torch.float64)
        optimiser = torch.optim.Adam([theta, a_raw, delta], lr=learning_rate)

        best = float("inf")
        best_state: tuple[np.ndarray, np.ndarray] | None = None
        since_best = 0
        epoch = 0
        for _ in range(max_epochs):
            epoch += 1
            optimiser.zero_grad()
            p = _prob(theta, a_raw, delta, prior, tr)
            loss = _bce(p, tr["y"]) + self.l2_theta * (theta**2).mean() + self.l2_delta * (delta**2).mean()
            loss.backward()
            optimiser.step()
            with torch.no_grad():
                val_loss = float(_bce(_prob(theta, a_raw, delta, prior, va), va["y"]))
            if val_loss < best - 1e-6:
                best = val_loss
                best_state = (a_raw.detach().numpy().copy(), delta.detach().numpy().copy())
                since_best = 0
            else:
                since_best += 1
                if since_best >= patience:
                    break
        if best_state is not None:
            self.discrimination_raw, self.difficulty_delta = best_state
        return FitReport(epochs=epoch, best_validation_loss=best)

    def infer(self, answers: pd.DataFrame) -> dict[str, dict[str, float]]:
        """Per-skill levels in [0, 1] (sigmoid of inferred ability) for each engineer present in answers."""
        return {
            e: {s: float(1.0 / (1.0 + np.exp(-t))) for s, t in skills.items()}
            for e, skills in self.infer_thetas(answers).items()
        }

    def infer_thetas(self, answers: pd.DataFrame) -> dict[str, dict[str, float]]:
        """Estimate abilities theta per (engineer, skill) with frozen item parameters."""
        if not self.fitted:
            raise RuntimeError("SkillIRT.infer called before fit or load")
        if answers.empty:
            return {}
        engineers = sorted(answers["engineer_id"].astype(str).unique())
        skills = sorted(answers["skill"].map(normalise).unique())
        eng_idx = {e: i for i, e in enumerate(engineers)}
        skill_idx = {s: i for i, s in enumerate(skills)}
        tensors = self._tensors(answers, eng_idx, skill_idx)
        theta = torch.zeros(len(engineers), len(skills), dtype=torch.float64, requires_grad=True)
        a_raw = torch.tensor(self.discrimination_raw, dtype=torch.float64)
        delta = torch.tensor(self.difficulty_delta, dtype=torch.float64)
        prior = torch.tensor(self.question_prior, dtype=torch.float64)
        optimiser = torch.optim.LBFGS([theta], lr=1.0, max_iter=200, line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            optimiser.zero_grad()
            p = _prob(theta, a_raw, delta, prior, tensors)
            loss = _bce(p, tensors["y"]) + self.l2_theta * (theta**2).mean()
            loss.backward()
            return loss

        optimiser.step(closure)
        thetas = theta.detach().numpy()
        out: dict[str, dict[str, float]] = {}
        for e, i in eng_idx.items():
            out[e] = {s: float(thetas[i, j]) for s, j in skill_idx.items()}
        return out

    def predict_proba(self, answers: pd.DataFrame, thetas: dict[str, dict[str, float]]) -> np.ndarray:
        """Model P(correct) per answer, using inferred abilities and the frozen item parameters."""
        if answers.empty:
            return np.zeros(0)
        engineers = sorted(answers["engineer_id"].astype(str).unique())
        skills = sorted(answers["skill"].map(normalise).unique())
        eng_idx = {e: i for i, e in enumerate(engineers)}
        skill_idx = {s: i for i, s in enumerate(skills)}
        tensors = self._tensors(answers, eng_idx, skill_idx)
        theta_matrix = torch.zeros(len(engineers), len(skills), dtype=torch.float64)
        for e, i in eng_idx.items():
            for s, j in skill_idx.items():
                theta_matrix[i, j] = thetas.get(e, {}).get(s, 0.0)
        a_raw = torch.tensor(self.discrimination_raw, dtype=torch.float64)
        delta = torch.tensor(self.difficulty_delta, dtype=torch.float64)
        prior = torch.tensor(self.question_prior, dtype=torch.float64)
        with torch.no_grad():
            return np.asarray(_prob(theta_matrix, a_raw, delta, prior, tensors).numpy())

    def evaluate(
        self, answers: pd.DataFrame, levels: dict[str, dict[str, float]], default: float = 0.5
    ) -> dict[str, float]:
        """Log-loss and AUC of P(correct) = level(engineer, skill) against held-out answers."""
        pred = np.array(
            [
                levels.get(str(e), {}).get(normalise(s), default)
                for e, s in zip(answers["engineer_id"], answers["skill"], strict=True)
            ]
        )
        y = answers["correct"].astype(int).to_numpy()
        pred = np.clip(pred, 1e-6, 1 - 1e-6)
        return {"log_loss": float(log_loss(y, pred, labels=[0, 1])), "auc": float(_safe_auc(y, pred))}

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.savez(
            directory / "model.npz",
            discrimination_raw=self.discrimination_raw,
            difficulty_delta=self.difficulty_delta,
            question_prior=self.question_prior,
            question_ids=np.array(self.question_ids, dtype=object),
        )

    @classmethod
    def load(cls, directory: Path) -> "SkillIRT":
        data = np.load(directory / "model.npz", allow_pickle=True)
        model = cls()
        model.question_ids = [str(q) for q in data["question_ids"]]
        model.question_index = {q: i for i, q in enumerate(model.question_ids)}
        model.question_prior = data["question_prior"]
        model.discrimination_raw = data["discrimination_raw"]
        model.difficulty_delta = data["difficulty_delta"]
        return model

    def _build_vocab(self, train: pd.DataFrame) -> None:
        declared = train.groupby("question_id")["difficulty"].first().sort_index()
        self.question_ids = [str(q) for q in declared.index]
        self.question_index = {q: i for i, q in enumerate(self.question_ids)}
        self.question_prior = prior_difficulty(declared.to_numpy())
        self.discrimination_raw = np.zeros(len(self.question_ids))
        self.difficulty_delta = np.zeros(len(self.question_ids))

    def _tensors(
        self, frame: pd.DataFrame, eng_idx: dict[str, int], skill_idx: dict[str, int]
    ) -> dict[str, torch.Tensor]:
        known_question = np.array([str(q) in self.question_index for q in frame["question_id"]])
        q_idx = np.array([self.question_index.get(str(q), 0) for q in frame["question_id"]], dtype=np.int64)
        unseen_prior = prior_difficulty(frame["difficulty"].to_numpy())
        known_prior = self.question_prior[q_idx] if self.fitted else unseen_prior
        return {
            "eng": torch.tensor([eng_idx[str(e)] for e in frame["engineer_id"]], dtype=torch.long),
            "skill": torch.tensor([skill_idx[normalise(s)] for s in frame["skill"]], dtype=torch.long),
            "q": torch.tensor(q_idx, dtype=torch.long),
            "known": torch.tensor(known_question),
            "unseen_prior": torch.tensor(unseen_prior, dtype=torch.float64),
            "known_prior": torch.tensor(known_prior, dtype=torch.float64),
            "y": torch.tensor(frame["correct"].astype(float).to_numpy(), dtype=torch.float64),
        }


def _prob(
    theta: torch.Tensor,
    a_raw: torch.Tensor,
    delta: torch.Tensor,
    prior: torch.Tensor,
    batch: dict[str, torch.Tensor],
) -> torch.Tensor:
    q = batch["q"]
    known = batch["known"]
    a_known = F.softplus(a_raw[q])
    a = torch.where(known, a_known, torch.full_like(a_known, math.log(2.0)))
    b_known = batch["known_prior"] + delta[q]
    b = torch.where(known, b_known, batch["unseen_prior"])
    t = theta[batch["eng"], batch["skill"]]
    return torch.sigmoid(a * (t - b))


def _bce(p: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    p = p.clamp(1e-6, 1 - 1e-6)
    return -(y * torch.log(p) + (1 - y) * torch.log(1 - p)).mean()


def _safe_auc(y: np.ndarray, pred: np.ndarray) -> float:
    if len(set(y.tolist())) < 2:
        return float("nan")
    return float(roc_auc_score(y, pred))
