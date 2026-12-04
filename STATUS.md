# pow-ml — Status

**Current phase:** Phase 4 complete (`pow-embed`). Contract release v0.5.0 applied. Phase 5 (`pow-rank`) not started, per the owner.
**Released version:** `v0.5.0` — **the app (`pow`, branch `v2`) must pin `v0.5.0`.** It is currently pinned to `v0.3.0`, which is missing `pow_ml/models/skill_irt.py`. Earlier tags have known defects: `v0.3.0` (missing model file), `v0.3.1` and `v0.4.0` (mypy in the core CI job), `v0.3.2` (`uv sync --locked` fails), `v0.4.1` (superseded by `v0.5.0`).

## Contract (v0.5.0)
- `RubricScores`: `correctness, code_quality, problem_solving, testing, documentation, communication`, 0–100. `architecture` removed.
- `MatchOut.features` (optional), filled by `RulesPredictor` with the four match features.
- `SubmissionEvidence`: GitHub-derived counts optional (`int | None`).
- `availability_hours_per_week` kept.
- `FEATURE_SCHEMA_VERSION = 1` (no feature changes).

## What works
- `RulesPredictor` (core deps only), passes the contract suite.
- Data layer (`[train]`): synthetic generator, read-only snapshot extract, labels, splits.
- `pow-skill` 2PL IRT (`[train]`). Synthetic only.
- `pow-embed` base model with text builders (`[train]`). Fine-tuning exists but is gated: on synthetic data the gain was not shown to be above zero, so the base model is kept.

## Measured (synthetic only, not POW users)
- pow-skill IRT: log-loss 0.522 vs rules 0.732 and base rate 0.689 (690 held-out answers).
- pow-embed: base recall@10 0.447; fine-tuned 0.481, paired 95% CI of the gain [−0.062, +0.115] (30 sessions). Keep base.

## Contract requests (from `pow/docs/CONTRACT_REQUESTS.md`, branch `v2`)
- **#1 Feature snapshot on match impressions — resolved in v0.5.0** (`MatchOut.features`).
- **#2 Rubric criteria and scale — resolved in v0.5.0** (owner decision: follow the app; `problem_solving`, 0–100, `architecture` dropped).
- **#3 Availability hours — resolved** (owner decision: kept; the app adds the field).
- **#4 Optional GitHub-derived evidence counts — resolved in v0.5.0.**
- **#5 Model loader (`ModelPredictor`, `load_all`) — planned for Phase 7, still open.**
- **#6 Enum mappings — informational, no change.**
- Action for the app session: mark #1–#4 resolved in `pow/docs/CONTRACT_REQUESTS.md` and pin `v0.5.0`. This session cannot edit the app repo.

## Phase 5 (pow-rank) gates — owner decision
- **Gate A — build.** Unlocked when the app's Phase 7 is done (frontend on the server API, events flowing end to end). Then: build pow-rank code, features, training script, evaluation vs rules, and tests on **synthetic data only**. Release as a code release. **Do not publish any pow-rank model.**
- **Gate B — train and publish.** Unlocked only by real pilot data: at least 300 labelled ranking outcomes (applied / passed / accepted) from real, non-synthetic users, read through the read-only snapshot. Publish only if pow-rank beats `RulesPredictor` on time-held-out NDCG@5.
- **Current state:** app is at Phase 6 done; Phase 7 is next. **Gate A not reached. Phase 5 is idle.**

## Not done
- Phase 5 (`pow-rank`), Phase 6 (`pow-score`), Phase 7 (serving, `ModelPredictor`, `load_all`, `explain.py`), Phase 8 (registry, `train_all.py`, `train.yml`), Phase 9 (docs, model cards).
- No real POW data: no `DATABASE_URL`. The `events` table name is unconfirmed by the app.
- No Hugging Face push: no `HF_TOKEN`. Nothing published.

## CI
- Core job: `uv sync --locked --extra dev`, ruff, mypy, pytest (train-only tests skipped).
- Serve job: `uv sync --locked --extra dev --extra train`, full pytest incl. real-model tests, coverage gate 85%.
- GitHub Actions for `v0.5.0` (commit `a3aa077`), checked via the public API on 2026-12-04: `CI` success (jobs: `core` success, `serve` success); `Release` success. Run ids 47241534577 (CI) and 47241558574 (Release).
- Fresh clone of `v0.5.0`, run locally: core install 46 passed; full install 75 passed, coverage 96.5%; ruff, format and mypy clean.
