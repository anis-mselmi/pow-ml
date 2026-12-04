"""Train pow-skill, pow-rank and pow-score on synthetic data into <out>/<model>/demo for a local demo.

The artifacts are flagged synthetic. They load only with `load_all(..., allow_synthetic=True)` and are never published.
"""

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPTS = {
    "pow-skill": "train_skill.py",
    "pow-rank": "train_rank.py",
    "pow-score": "train_score.py",
}
REVISION = "demo"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="model cache directory (the app's MODEL_CACHE_DIR)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    here = Path(__file__).parent
    for name, script in SCRIPTS.items():
        target = args.out / name / REVISION
        print(f"training {name} -> {target}", flush=True)
        subprocess.run(
            [sys.executable, str(here / script), "--synthetic-seed", str(args.seed), "--out", str(target)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
    print(
        f"done. Serve with MODEL_REVISIONS=skill={REVISION},rank={REVISION},score={REVISION} and allow_synthetic=True"
    )


if __name__ == "__main__":
    main()
