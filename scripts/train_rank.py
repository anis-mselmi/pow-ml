"""Train pow-rank and evaluate it against the rules on a later period. Writes a local artifact; never publishes."""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pow_ml.artifacts import ArtifactMetadata, write_metadata
from pow_ml.data.extract import load_snapshot
from pow_ml.data.ranking import RankFrame, snapshot_rank_frame, synthetic_rank_frame
from pow_ml.data.splits import session_time_split
from pow_ml.data.synthetic import generate
from pow_ml.evaluate import paired_bootstrap_ci, ranking_metrics
from pow_ml.features.rank import RANK_FEATURE_NAMES, rules_score
from pow_ml.models.rank import MODEL_VERSION_PREFIX, RankModel

MODEL_NAME = "pow-rank"


def load_frame(args: argparse.Namespace) -> tuple[RankFrame, str | None, bool]:
    if args.snapshot:
        manifest, tables = load_snapshot(Path(args.snapshot))
        frame = snapshot_rank_frame(tables["events_event"], tables["challenges_application"])
        return frame, manifest.snapshot_hash, manifest.is_synthetic
    dataset = generate(seed=args.synthetic_seed, n_engineers=args.engineers, impressions_per_engineer=30)
    return synthetic_rank_frame(dataset), None, True


def tune(train: pd.DataFrame, validation: pd.DataFrame, trials: int, seed: int) -> dict[str, Any]:
    """Optuna search on the validation period (never on the test period)."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 7, 63),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
        model = RankModel(params=params, seed=seed).fit(train, validation)
        scored = validation.assign(model=model.predict(validation))
        return float(np.nanmean(ranking_metrics(scored, ["model"])["model"]["ndcg"]))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials)
    return dict(study.best_params)


def evaluate(model: RankModel, test: pd.DataFrame, seed: int) -> dict[str, float]:
    scored = test.assign(
        model=model.predict(test),
        rules=[
            rules_score(dict(zip(RANK_FEATURE_NAMES, row, strict=True)))
            for row in test[list(RANK_FEATURE_NAMES)].to_numpy()
        ],
    )
    metrics = ranking_metrics(scored, ["model", "rules"])
    model_ndcg, rules_ndcg = metrics["model"]["ndcg"], metrics["rules"]["ndcg"]
    model_ap, rules_ap = metrics["model"]["ap"], metrics["rules"]["ap"]
    low, high = paired_bootstrap_ci(model_ndcg, rules_ndcg, seed=seed)
    ap_low, ap_high = paired_bootstrap_ci(model_ap, rules_ap, seed=seed)
    return {
        "test_sessions": float(model_ndcg.size),
        "ndcg5_model": float(model_ndcg.mean()),
        "ndcg5_rules": float(rules_ndcg.mean()),
        "ndcg5_gain_ci_low": low,
        "ndcg5_gain_ci_high": high,
        "map_model": float(model_ap.mean()),
        "map_rules": float(rules_ap.mean()),
        "map_gain_ci_low": ap_low,
        "map_gain_ci_high": ap_high,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic-seed", type=int)
    source.add_argument("--snapshot", type=str, help="snapshot folder written by extract_snapshot.py")
    parser.add_argument("--engineers", type=int, default=400)
    parser.add_argument("--trials", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    frame, snapshot_hash, synthetic = load_frame(args)
    split = session_time_split(frame.rows, "session_id", "shown_at")
    params = tune(split.train, split.validation, args.trials, args.seed) if args.trials > 0 else {}
    model = RankModel(params=params, seed=args.seed).fit(split.train, split.validation)
    result = evaluate(model, split.test, args.seed)
    metrics: dict[str, float | str] = {
        **result,
        "train_rows": float(len(split.train)),
        "sessions": float(frame.sessions),
        "dropped_old_schema": float(frame.dropped_old_schema),
        "beats_rules": "yes" if result["ndcg5_gain_ci_low"] > 0 else "no",
    }
    version = f"{MODEL_VERSION_PREFIX}-{'synthetic' if synthetic else 'real'}-{args.seed}"
    model.save(args.out)
    write_metadata(args.out, ArtifactMetadata.new(MODEL_NAME, version, snapshot_hash, metrics, synthetic=synthetic))
    print(json.dumps({"model_version": version, "synthetic": synthetic, **metrics}, indent=2))
    if synthetic:
        print("SYNTHETIC data: these numbers say nothing about POW users. Do not publish this model.")


if __name__ == "__main__":
    main()
