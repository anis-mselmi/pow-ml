"""Train pow-score and compare its drafts with a per-challenge mean grade on a later period. Never publishes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pow_ml.artifacts import ArtifactMetadata, write_metadata
from pow_ml.data.extract import load_snapshot
from pow_ml.data.scoring import ScoreFrame, snapshot_score_frame, synthetic_score_frame
from pow_ml.data.splits import time_split
from pow_ml.data.synthetic import generate
from pow_ml.evaluate import paired_bootstrap_ci
from pow_ml.models.score import MODEL_VERSION_PREFIX, ScoreModel
from pow_ml.schemas import RUBRIC_CRITERIA

MODEL_NAME = "pow-score"


def load_frame(args: argparse.Namespace) -> tuple[ScoreFrame, str | None, bool]:
    if args.snapshot:
        manifest, t = load_snapshot(Path(args.snapshot))
        frame = snapshot_score_frame(
            t["submissions_submission"],
            t["submissions_evaluation"],
            t["challenges_challenge"],
            t["submissions_evidencecheck"],
        )
        return frame, manifest.snapshot_hash, manifest.is_synthetic
    return synthetic_score_frame(generate(seed=args.synthetic_seed, n_engineers=args.engineers)), None, True


def baseline(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Mean grade per challenge from the training period; the overall mean for challenges not seen in training."""
    per_challenge = train.groupby("challenge_id")[list(RUBRIC_CRITERIA)].mean()
    overall = train[list(RUBRIC_CRITERIA)].mean()
    rows = [per_challenge.loc[c] if c in per_challenge.index else overall for c in test["challenge_id"]]
    return pd.DataFrame(rows, index=test.index)[list(RUBRIC_CRITERIA)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic-seed", type=int)
    source.add_argument("--snapshot", type=str)
    parser.add_argument("--engineers", type=int, default=400)
    parser.add_argument("--code-embeddings", action="store_true", help="use local UniXcoder on submissions with a diff")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    frame, snapshot_hash, synthetic = load_frame(args)
    rows = frame.rows.assign(diff=frame.diffs)
    split = time_split(rows, "submitted_at")
    train = pd.concat([split.train, split.validation])
    encoder = None
    if args.code_embeddings:
        from pow_ml.models.code_embed import UniXcoderEncoder

        encoder = UniXcoderEncoder()
    model = ScoreModel(seed=args.seed).fit(train, list(train["diff"]), encoder)
    drafts, confidence = model.predict(split.test, list(split.test["diff"]), encoder)
    base = baseline(train, split.test)
    metrics: dict[str, float | str] = {
        "test_submissions": float(len(split.test)),
        "train_submissions": float(len(train)),
        "code_dims": float(model.code_dims),
        "mean_confidence": float(np.mean(confidence)) if len(confidence) else float("nan"),
    }
    model_err = np.zeros(len(split.test))
    base_err = np.zeros(len(split.test))
    for c in RUBRIC_CRITERIA:
        m = np.abs(drafts[c].to_numpy() - split.test[c].to_numpy())
        b = np.abs(base[c].to_numpy() - split.test[c].to_numpy())
        metrics[f"mae_{c}_model"] = float(m.mean())
        metrics[f"mae_{c}_baseline"] = float(b.mean())
        model_err += m / len(RUBRIC_CRITERIA)
        base_err += b / len(RUBRIC_CRITERIA)
    low, high = paired_bootstrap_ci(base_err, model_err, seed=args.seed)
    metrics.update(
        {
            "mae_model": float(model_err.mean()),
            "mae_baseline": float(base_err.mean()),
            "mae_reduction_ci_low": low,
            "mae_reduction_ci_high": high,
            "beats_baseline": "yes" if low > 0 else "no",
        }
    )
    version = f"{MODEL_VERSION_PREFIX}-{'synthetic' if synthetic else 'real'}-{args.seed}"
    model.save(args.out)
    write_metadata(args.out, ArtifactMetadata.new(MODEL_NAME, version, snapshot_hash, metrics, synthetic=synthetic))
    print(json.dumps({"model_version": version, "synthetic": synthetic, **metrics}, indent=2))
    if synthetic:
        print("SYNTHETIC data: these numbers say nothing about POW reviews. Do not publish this model.")


if __name__ == "__main__":
    main()
