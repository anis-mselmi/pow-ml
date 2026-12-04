# pow-ml — Status

**Current phase:** Gate A complete (2026-12-04). pow-rank, `explain.py` and pow-score are built and evaluated on synthetic data only. **Gate B is closed:** no real pilot data yet, so no model is trained on real data, served or published.
**Released version:** `v0.9.0` (local demo mode: `load_all(..., allow_synthetic=True)`, `scripts/build_demo_models.py`). History: `v0.8.3` fix release for `v0.8.2`, `v0.8.2` pow-score, `v0.8.1` pow-rank reasons, `v0.8.0` pow-rank and feature schema 2, `v0.7.1` Django table names in the extractor, `v0.7.0` match impression sessions.
**App pin:** `pow` pins `v0.9.0` (CI `ref` + `backend/uv.lock --locked`).
**Reader grants:** done. `pow_ml_reader` has SELECT (and one select policy each) on the eight snapshot tables, including `submissions_evaluation` and `submissions_evidencecheck` (app migration `submissions.0002_pow_ml_reader_grants`, applied on pow-dev). No write rights.
**Known defects in earlier tags:** `v0.3.0` (missing model file), `v0.3.1`, `v0.4.0` and `v0.8.2` (mypy fails in the core CI job; for `v0.8.2` only `transformers` was missing from the untyped-module list, code unchanged in `v0.8.3`), `v0.3.2` (`uv sync --locked` fails), `v0.4.1` (superseded by `v0.5.0`).
**Repo visibility:** this repo must stay **public**. The app's CI checks it out, and a private period made every app run fail.

## Contract (v0.7.0, feature schema 2)
- `RubricScores`: `correctness, code_quality, problem_solving, testing, documentation, communication`, 0–100.
- `MatchOut.features`: from `RulesPredictor`, the 13 ranking features in `RANK_FEATURE_NAMES` order (v0.8.0). The app logs them as `feature_snapshot` on every match impression.
- `SubmissionEvidence`: GitHub-derived counts optional (`int | None`).
- `match_impression` payload: `session_id` (UUID, one per request) and `surface` (`engineer_matches` | `recruiter_candidates`).
- `FEATURE_SCHEMA_VERSION = 2`. Impressions logged before the v0.8.0 pin carry only the four match features and are left out of pow-rank training.

## What works
- `RulesPredictor` (core deps only), passes the contract suite.
- Data layer (`[train]`): synthetic generator, read-only snapshot extract (8 tables), labels, splits.
- `pow-skill` 2PL IRT. Synthetic only.
- `pow-embed` base model with text builders. Fine-tuning exists but is not used: no shown gain on synthetic data.
- `pow-rank` (v0.8.0): LightGBM LambdaMART grouped by session, session time split, evaluation vs rules (NDCG@5, MAP, paired bootstrap CI).
- `explain.py` (v0.8.1): TreeSHAP contributions mapped to fixed sentences; used as match reasons when pow-rank serves.
- `pow-score` (v0.8.2): per-criterion LightGBM drafts with 10%/90% quantile confidence; optional local UniXcoder code embeddings.

## Measured (synthetic only, not POW users)
- pow-skill IRT: log-loss 0.522 vs rules 0.732 and base rate 0.689 (690 held-out answers).
- pow-embed: base recall@10 0.447; fine-tuned 0.481, paired 95% CI of the gain [−0.062, +0.115] (30 sessions). Keep base.
- pow-rank: NDCG@5 0.535 vs rules 0.549, CI of the gain [−0.050, +0.021]; MAP 0.556 vs 0.555. Does not beat rules.
- pow-score: mean MAE 10.64 vs per-challenge mean 10.22 (out of 100), CI of the reduction [−1.11, +0.21]. Does not beat the baseline.

## Scale run on pow-dev (SYNTHETIC pipeline result, not evidence, nothing published)
- Source: `pow-dev` seeded with `seed_synthetic` (all rows `is_synthetic=true`), read through `pow_ml_reader`.
- pow-skill on the 2026-12-04 snapshot: 9,000 held-out answers, IRT log-loss 0.623 (95% CI 0.613–0.630) vs rules 0.687. Artifact local only (`D:\pow-models\pow-skill-scale-2026-12-04`), flagged synthetic.
- pow-dev was reseeded with realistic sessions (app step A2): 376,006 impressions in 25,041 sessions. They predate the v0.8.0 pin, so they carry the four match features only.

## Contract requests (`pow/docs/CONTRACT_REQUESTS.md`)
- #1–#5 resolved (v0.5.0–v0.6.0), #6 informational, #7 closed in v0.7.1. None open.

## Gates (owner decision)
- **Gate A — build (complete).** Code, features, training scripts, evaluation and tests on synthetic data only; code releases `v0.8.x`. No model published.
- **Gate B — train and publish (closed).** Needs real, non-synthetic data through the read-only snapshot: pow-rank ≥ 300 labelled ranking outcomes, pow-score ≥ 200 graded submissions, pow-skill ≥ 1000 quiz answers. Publish only if the model beats rules (or the current model) on time-held-out evaluation.

## Serving
- `pow_ml.serve.load_all`: per-component loading and fallback for skill, embed, rank and score.
- Disabled with a logged reason: no revision, missing artifact (no `HF_TOKEN` to fetch), wrong model name, feature schema mismatch, synthetic artifact, or load failure. Any model error at request time falls back to rules.
- No model is served to real users: no real-data artifact exists. Synthetic artifacts are refused unless `allow_synthetic=True`, which the owner approved for the local Docker demo only (2026-12-04); then every result is labelled `+synthetic-demo`.

## Not done
- Phase 8: registry push and pull, `train_all.py`, `train.yml`. Phase 9: docs, model cards.
- No real pilot data. No Hugging Face push (no `HF_TOKEN`). Nothing published.

## CI
- Core job: `uv sync --locked --extra dev`, ruff, mypy, pytest (train-only tests skipped).
- Serve job: `uv sync --locked --extra dev --extra train`, full pytest incl. real-model tests, coverage gate 85%.
- `3ef7282` (code of `v0.8.3`): `CI` success, core and serve (run 47425543871).
- `v0.8.2` (`601058e`): `CI` failure in core (mypy, `transformers` stubs), serve success; `Release` success.
- `v0.8.1` (`a71c2ca`) and `v0.8.0` (`c744c0f`): `CI` and `Release` success.
- Earlier releases (`v0.5.0`–`v0.7.1`): `CI` and `Release` success, run ids in git history of this file.
