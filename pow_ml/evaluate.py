"""Held-out evaluation. Every model is compared against the rules baseline on the same data."""

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, ndcg_score, roc_auc_score


def probability_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    clipped = np.clip(p, 1e-6, 1 - 1e-6)
    auc = float(roc_auc_score(y, clipped)) if len(set(y.tolist())) > 1 else float("nan")
    return {"log_loss": float(log_loss(y, clipped, labels=[0, 1])), "auc": auc}


def bootstrap_ci(
    statistic: Callable[[np.ndarray], float],
    n: int,
    samples: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap over row indices of length n."""
    rng = np.random.default_rng(seed)
    values = np.array([statistic(rng.integers(0, n, size=n)) for _ in range(samples)])
    return float(np.quantile(values, alpha / 2)), float(np.quantile(values, 1 - alpha / 2))


def ndcg_at_k(relevance: np.ndarray, scores: np.ndarray, k: int) -> float:
    if relevance.shape[0] < 2:
        return float("nan")
    return float(ndcg_score(relevance.reshape(1, -1), scores.reshape(1, -1), k=k))


def paired_bootstrap_ci(
    treatment: np.ndarray, control: np.ndarray, samples: int = 2000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float]:
    """95% percentile bootstrap CI of mean(treatment - control) over paired units."""
    if treatment.shape != control.shape or treatment.size == 0:
        raise ValueError("paired arrays must be non-empty and the same length")
    diff = treatment - control
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(samples, diff.size))
    means = diff[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def average_precision(relevance: np.ndarray, scores: np.ndarray) -> float:
    """AP with any positive label as relevant; nan for a session with no relevant item."""
    relevant = relevance > 0
    if not relevant.any():
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    hits = relevant[order]
    precision = np.cumsum(hits) / np.arange(1, hits.size + 1)
    return float(precision[hits].mean())


def ranking_metrics(frame: pd.DataFrame, score_columns: list[str], k: int = 5) -> dict[str, dict[str, np.ndarray]]:
    """Per-session NDCG@k and AP for each score column. Sessions without any positive label are skipped."""
    out: dict[str, dict[str, list[float]]] = {c: {"ndcg": [], "ap": []} for c in score_columns}
    for _, group in frame.groupby("session_id", sort=True):
        relevance = group["label"].to_numpy()
        if relevance.max() == 0 or len(group) < 2:
            continue
        for column in score_columns:
            scores = group[column].to_numpy()
            out[column]["ndcg"].append(ndcg_at_k(relevance, scores, k))
            out[column]["ap"].append(average_precision(relevance, scores))
    return {c: {m: np.asarray(v) for m, v in metrics.items()} for c, metrics in out.items()}
