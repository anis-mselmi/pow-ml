"""Fine-tune pow-embed; publish only if its recall@10 gain over the base has a 95% paired-bootstrap CI above zero."""

import argparse
import gc
import json
from pathlib import Path

from pow_ml import FEATURE_SCHEMA_VERSION
from pow_ml.artifacts import ArtifactMetadata, write_metadata
from pow_ml.data.splits import session_time_split
from pow_ml.data.synthetic import generate
from pow_ml.evaluate import paired_bootstrap_ci
from pow_ml.models.embed import (
    BASE_VERSION,
    MODEL_BASE,
    EmbedModel,
    build_triplets,
    challenge_texts,
    profile_texts,
    session_recalls,
)

MODEL_NAME = "pow-embed"


def run(seed: int, out_dir: Path, epochs: int, synthetic: bool = True) -> dict[str, object]:
    dataset = generate(seed=seed)
    split = session_time_split(dataset.impressions, "session_id", "shown_at")
    profiles = profile_texts(dataset.engineers, dataset.engineer_skills)
    challenges = challenge_texts(dataset.challenges)

    base = EmbedModel(MODEL_BASE, BASE_VERSION)
    base_session = session_recalls(base, split.test, profiles, challenges)
    base_recall = float(base_session.mean())
    del base
    gc.collect()

    triplets = build_triplets(split.train, profiles, challenges, seed=seed)
    if not triplets:
        raise ValueError("no training triplets: need applied impressions with a shown-but-ignored negative")

    tuned = EmbedModel(MODEL_BASE, BASE_VERSION)
    tuned.fit(triplets, epochs=epochs, seed=seed)
    tuned_session = session_recalls(tuned, split.test, profiles, challenges)
    tuned_recall = float(tuned_session.mean())
    diff_low, diff_high = paired_bootstrap_ci(tuned_session, base_session, seed=seed)

    publish = tuned_recall > base_recall and diff_low > 0.0
    version = f"pow-embed-ft-v{FEATURE_SCHEMA_VERSION}-{seed}" if publish else BASE_VERSION
    if publish:
        tuned.save(out_dir / "model")
        tuned.model_version = version
    metrics: dict[str, float | str] = {
        "test_sessions": float(split.test["session_id"].nunique()),
        "triplets": float(len(triplets)),
        "base_model": MODEL_BASE,
        "base_recall_at_10": base_recall,
        "tuned_recall_at_10": tuned_recall,
        "recall_diff_ci95_low": diff_low,
        "recall_diff_ci95_high": diff_high,
        "decision": "publish fine-tuned" if publish else "keep base",
    }
    write_metadata(
        out_dir,
        ArtifactMetadata.new(
            name=MODEL_NAME,
            model_version=version,
            training_snapshot_hash=None,
            metrics=metrics,
            synthetic=synthetic,
        ),
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    print(json.dumps(run(args.synthetic_seed, args.out, args.epochs), indent=2))


if __name__ == "__main__":
    main()
