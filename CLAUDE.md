# pow-ml — Claude Code instructions
- One session works on both repos: ~/code/pow-ml (this repo, branch `main`) and ~/code/pow (the app, branch `main`). Both are read + write.
- This repo must stay public: the app's CI checks it out.
- Contract (`schemas.py`, `interface.py`, `events.py`) is owned here. Every change is a tagged release with "Contract changes" + migration notes in CHANGELOG.md; the app then bumps its pin deliberately.
- Features are computed only in `pow_ml/features/`. No external AI APIs; open-source weights run locally are fine. No demographic features.
- Gates: Gate A (build, synthetic only, code releases) opens when the app's Phase 7 is done. Gate B (train + publish) needs real pilot data via `pow_ml_reader`. A synthetic-trained model is never published.
- Every step ends with: ruff, mypy, pytest; update STATUS.md (+ CHANGELOG.md for releases); commit; push to origin main; tag releases; check CI in GitHub Actions.
- Machine: keep model/HF/pip caches and outputs on D:; `OPENBLAS_NUM_THREADS=1` for embedding work. Never print or commit secrets (`.env`).
- The full brief is in docs/BRIEF.md.
