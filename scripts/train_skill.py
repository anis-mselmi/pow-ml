"""Train and evaluate pow-skill against the rules baseline. Writes an artifact folder with metadata.json."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pow_ml import FEATURE_SCHEMA_VERSION
from pow_ml.artifacts import ArtifactMetadata, write_metadata
from pow_ml.data.extract import load_snapshot
from pow_ml.data.splits import time_split
from pow_ml.data.synthetic import generate
from pow_ml.evaluate import bootstrap_ci, probability_metrics
from pow_ml.models.skill_irt import MODEL_VERSION_PREFIX, SkillIRT
from pow_ml.rules import RulesPredictor
from pow_ml.schemas import QuizAnswerIn

MODEL_NAME = "pow-skill"


def rules_probabilities(train: pd.DataFrame, test: pd.DataFrame) -> pd.Series:
    predictor = RulesPredictor()
    levels: dict[str, dict[str, float]] = {}
    for eid, group in train.groupby("engineer_id"):
        answers = [
            QuizAnswerIn(
                engineer_id=str(r.engineer_id),
                question_id=str(r.question_id),
                skill=str(r.skill),
                difficulty=int(r.difficulty),
                correct=bool(r.correct),
                time_ms=0,
            )
            for r in group.itertuples()
        ]
        levels[str(eid)] = predictor.skill_levels(str(eid), answers).levels
    return pd.Series(
        [
            levels.get(str(e), {}).get(str(s).strip().casefold(), 0.5)
            for e, s in zip(test["engineer_id"], test["skill"], strict=True)
        ],
        index=test.index,
    )


def run(
    answers: pd.DataFrame, out_dir: Path, snapshot_hash: str | None, synthetic: bool, seed: int
) -> dict[str, object]:
    split = time_split(answers, "answered_at")
    model = SkillIRT(seed=seed)
    report = model.fit(split.train, split.validation)
    thetas = model.infer_thetas(split.train)
    y = split.test["correct"].astype(int).to_numpy()
    irt_p = model.predict_proba(split.test, thetas)
    rules_p = rules_probabilities(split.train, split.test).to_numpy()
    base_p = np.full(len(y), float(split.train["correct"].astype(float).mean()))
    irt = probability_metrics(y, irt_p)
    rules = probability_metrics(y, rules_p)
    base = probability_metrics(y, base_p)
    lo, hi = bootstrap_ci(
        lambda idx: probability_metrics(y[idx], irt_p[idx])["log_loss"],
        n=len(y),
        samples=200,
        seed=seed,
    )
    metrics: dict[str, float | str] = {
        "test_rows": float(len(y)),
        "irt_log_loss": irt["log_loss"],
        "irt_auc": irt["auc"],
        "rules_log_loss": rules["log_loss"],
        "rules_auc": rules["auc"],
        "base_rate_log_loss": base["log_loss"],
        "irt_log_loss_ci95_low": lo,
        "irt_log_loss_ci95_high": hi,
        "beats_rules": "yes" if irt["log_loss"] < rules["log_loss"] else "no",
        "epochs": float(report.epochs),
    }
    version = f"{MODEL_VERSION_PREFIX}-v{FEATURE_SCHEMA_VERSION}-{seed}"
    model.save(out_dir)
    write_metadata(
        out_dir,
        ArtifactMetadata.new(
            name=MODEL_NAME,
            model_version=version,
            training_snapshot_hash=snapshot_hash,
            metrics=metrics,
            synthetic=synthetic,
        ),
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--snapshot", type=Path, help="snapshot folder from extract_snapshot")
    source.add_argument("--synthetic-seed", type=int, help="generate synthetic data with this seed")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.snapshot is not None:
        manifest, frames = load_snapshot(args.snapshot)
        answers = frames["quiz_answers"]
        metrics = run(answers, args.out, manifest.snapshot_hash, manifest.is_synthetic, args.seed)
    else:
        dataset = generate(seed=args.synthetic_seed)
        answers = dataset.quiz_answers
        metrics = run(answers, args.out, snapshot_hash=None, synthetic=True, seed=args.seed)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
