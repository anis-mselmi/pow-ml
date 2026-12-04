"""pow-score features: the single definition used for training and serving a rubric draft.

Unknown evidence stays NaN (LightGBM treats it as missing); it is never replaced by zero. The engineer's identity and
any demographic attribute are not inputs: only the submitted work and the challenge it answers.
"""

import math
import re
from collections.abc import Callable

import numpy as np

from pow_ml.schemas import SubmissionIn

SUBMISSION_FEATURE_NAMES: tuple[str, ...] = (
    "lines_added",
    "lines_removed",
    "files_changed",
    "test_files_changed",
    "test_file_ratio",
    "tests_pass_ratio",
    "lint_warnings",
    "commits",
    "review_rounds",
    "has_figma",
    "has_diff",
    "explanation_log_chars",
    "explanation_lines",
    "explanation_has_list",
    "explanation_mentions_tests",
    "explanation_mentions_tradeoffs",
    "challenge_difficulty",
    "challenge_effort_hours",
    "challenge_n_technologies",
)

MAX_DIFF_CHARS = 200_000
LIST_LINE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+", re.MULTILINE)
TEST_WORDS = re.compile(r"\b(test|tests|tested|testing|coverage|pytest|jest|junit)\b", re.IGNORECASE)
TRADEOFF_WORDS = re.compile(r"\b(trade-?offs?|instead of|because|alternative|benchmark|measured)\b", re.IGNORECASE)

Encoder = Callable[[list[str]], np.ndarray]


def _num(value: int | None) -> float:
    return float(value) if value is not None else math.nan


def _ratio(part: int | None, whole: int | None) -> float:
    if part is None or whole is None or whole == 0:
        return math.nan
    return part / whole


def submission_features(submission: SubmissionIn) -> dict[str, float]:
    """The pow-score feature vector as an ordered dict (order is SUBMISSION_FEATURE_NAMES)."""
    e = submission.evidence
    text = submission.explanation or ""
    values = (
        _num(e.lines_added),
        _num(e.lines_removed),
        _num(e.files_changed),
        _num(e.test_files_changed),
        _ratio(e.test_files_changed, e.files_changed),
        _ratio(e.tests_passed, e.tests_total),
        _num(e.lint_warnings),
        _num(e.commits),
        _num(e.review_rounds),
        1.0 if e.has_figma else 0.0,
        1.0 if e.diff_text else 0.0,
        math.log1p(len(text)),
        float(text.count("\n") + 1 if text else 0),
        1.0 if LIST_LINE.search(text) else 0.0,
        1.0 if TEST_WORDS.search(text) else 0.0,
        1.0 if TRADEOFF_WORDS.search(text) else 0.0,
        float(submission.challenge.difficulty),
        float(submission.challenge.effort_hours),
        float(len(submission.challenge.technologies)),
    )
    return dict(zip(SUBMISSION_FEATURE_NAMES, values, strict=True))


def code_vectors(diffs: list[str | None], encoder: Encoder, dims: int) -> np.ndarray:
    """Code embeddings of the (truncated) diffs; rows without a diff are NaN. Encoded with a local model only."""
    out = np.full((len(diffs), dims), np.nan)
    present = [i for i, d in enumerate(diffs) if d]
    if present:
        vectors = encoder([str(diffs[i])[:MAX_DIFF_CHARS] for i in present])
        out[present] = vectors[:, :dims]
    return out
