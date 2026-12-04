# pow-ml — Status

**Current phase:** Phase 4 complete (`pow-embed`). Contract release v0.5.0 applied. Phase 5 (`pow-rank`) not started, per the owner.
**Released version:** `v0.8.2` (pow-score code). `v0.8.1`: reasons for pow-rank. `v0.8.0`: pow-rank code, feature schema 2. Before: `v0.7.1` (extractor uses the app's Django table names by default; contract request #7 closed). `v0.7.0`: match impression sessions, pow-dev scale run.
**Gate A is open (2026-12-04).** pow-rank is built (v0.8.0): features (schema 2, logged point-in-time by the app through `MatchOut.features`), LambdaMART ranker, session time split, evaluation vs rules, serving path. On synthetic data it does not beat rules (NDCG@5 0.535 vs 0.549, CI includes zero). `explain.py` done (v0.8.1). pow-score built (v0.8.2): on synthetic data it does not beat a per-challenge mean (MAE 10.64 vs 10.22, CI includes zero). Gate A code is complete; the app still has to grant `pow_ml_reader` on `submissions_evaluation` and `submissions_evidencecheck`. No model is published. The app writes match impressions without `session_id` or `surface` until it adds them (migration notes in CHANGELOG). v0.6.0 added `pow_ml.serve.load_all`; pin `v0.7.0` once the app writes the new fields. Earlier tags have known defects: `v0.3.0` (missing model file), `v0.3.1` and `v0.4.0` (mypy in the core CI job), `v0.3.2` (`uv sync --locked` fails), `v0.4.1` (superseded by `v0.5.0`).
**Repo visibility:** this repo must stay **public**. The app's CI checks it out, and a private period made every app run fail.

## Contract (v0.7.0)
- `RubricScores`: `correctness, code_quality, problem_solving, testing, documentation, communication`, 0–100. `architecture` removed (v0.5.0).
- `MatchOut.features` (optional), filled by `RulesPredictor` with the four match features (v0.5.0).
- `SubmissionEvidence`: GitHub-derived counts optional (`int | None`) (v0.5.0).
- `availability_hours_per_week` kept (v0.5.0).
- `match_impression` payload: `session_id` (UUID, one per request) and `surface` (`engineer_matches` | `recruiter_candidates`). Required when writing, optional when reading old events (v0.7.0).
- `FEATURE_SCHEMA_VERSION = 1` (no feature changes).
- **Future note for the app, not acted on:** pow-score will need `SELECT` on `submissions_evaluation` and `submissions_evidencecheck` when its gate opens. Those tables are not granted to `pow_ml_reader` today.

## What works
- `RulesPredictor` (core deps only), passes the contract suite.
- Data layer (`[train]`): synthetic generator, read-only snapshot extract, labels, splits.
- `pow-skill` 2PL IRT (`[train]`). Synthetic only.
- `pow-embed` base model with text builders (`[train]`). Fine-tuning exists but is gated: on synthetic data the gain was not shown to be above zero, so the base model is kept.

## Measured (synthetic only, not POW users)
- pow-skill IRT: log-loss 0.522 vs rules 0.732 and base rate 0.689 (690 held-out answers).
- pow-embed: base recall@10 0.447; fine-tuned 0.481, paired 95% CI of the gain [−0.062, +0.115] (30 sessions). Keep base.

## Scale run on pow-dev (SYNTHETIC pipeline result, not evidence, nothing published)
- Source: `pow-dev` seeded with `seed_synthetic` defaults (all rows `is_synthetic=true`). Read-only role `pow_ml_reader`.
- Extract (`scripts/extract_snapshot.py --include-synthetic`, 2026-12-04): 186,974 events, 60,000 quiz answers, 13,779 applications, 2,000 engineer profiles, 1,264 submissions, 600 challenges. 43.7 s, 6.7 MB Parquet. Manifest `is_synthetic: true`, snapshot hash `752cdf59…949be`.
- Derived pow-skill answers (`scripts/derive_skill_answers.py`, from `quiz_answer` events): 60,000 rows, 1,452 engineers, hash `6ead1853…a075b`.
- pow-skill on that snapshot (`scripts/train_skill.py --snapshot`, CPU, 97 s): 9,000 held-out answers. IRT log-loss 0.623 (95% CI 0.613–0.630), AUC 0.711. Rules log-loss 0.687, AUC 0.583. Base rate 0.689. Beats rules: yes. Artifact written locally to `D:\pow-models\pow-skill-scale-2026-12-04`, flagged synthetic, not published.
- pow-embed on pow-dev: not run. Pre-v0.7.0 match impressions have no session key. Sessions for those rows can only be derived (actor and 30-minute gap), which is a proxy. The app will record `session_id` from v0.7.0 on.
- Gate B stays closed: these numbers come from synthetic data and say nothing about real outcomes.

## Contract requests (from `pow/docs/CONTRACT_REQUESTS.md`, branch `v2`)
- **#1 Feature snapshot on match impressions — resolved in v0.5.0** (`MatchOut.features`).
- **#2 Rubric criteria and scale — resolved in v0.5.0** (owner decision: follow the app; `problem_solving`, 0–100, `architecture` dropped).
- **#3 Availability hours — resolved** (owner decision: kept; the app adds the field).
- **#4 Optional GitHub-derived evidence counts — resolved in v0.5.0.**
- **#5 Model loader (`ModelPredictor`, `load_all`) — done in v0.6.0** (`pow_ml.serve`). Every component falls back to rules today because no real-data model exists.
- **#6 Enum mappings — informational, no change.**
- **#7 Extractor table names — closed in v0.7.1.** The extract reads `events_event`, `accounts_engineerprofile`, `challenges_challenge`, `challenges_application`, `submissions_submission`, `quizzes_quizanswer` by default; `--tables` overrides them.
- Action for the app session: mark #1–#5 resolved in `pow/docs/CONTRACT_REQUESTS.md`, and pin `v0.6.0` (migration notes in CHANGELOG). This session cannot edit the app repo.

## Phase 5 (pow-rank) gates — owner decision
- **Gate A — build.** Unlocked when the app's Phase 7 is done (frontend on the server API, events flowing end to end). Then: build pow-rank code, features, training script, evaluation vs rules, and tests on **synthetic data only**. Release as a code release. **Do not publish any pow-rank model.**
- **Gate B — train and publish.** Unlocked only by real pilot data: at least 300 labelled ranking outcomes (applied / passed / accepted) from real, non-synthetic users, read through the read-only snapshot. Publish only if pow-rank beats `RulesPredictor` on time-held-out NDCG@5.
- **Current state:** Gate A reached (app Phase 7 done, 2026-12-04). Phase 5 (pow-rank) starts on synthetic data. Gate B stays closed.

## Serving (v0.6.0)
- `pow_ml.serve.load_all`: per-component loading and fallback. Components: skill, embed, rank, score. Rank and score are always rules until their gates open.
- Disabled with a logged reason: no revision, missing artifact (no `HF_TOKEN` to fetch), wrong model name, feature schema mismatch, synthetic artifact, or load failure.
- No model is served today: no real-data artifact exists, and synthetic artifacts are refused by design.
- Not built yet: `explain.py` (SHAP reasons need pow-rank, Gate A) and the registry push/pull scripts (Phase 8). Hub download is implemented but not exercised against the network.

## Not done
- Phase 5 (`pow-rank`): code done in v0.8.0; training on real data waits for Gate B. Phase 6 (`pow-score`): code done in v0.8.2; training on real data waits for Gate B. Phase 8 (registry push and pull, `train_all.py`, `train.yml`), Phase 9 (docs, model cards).
- No real pilot data. pow-dev holds synthetic data only (`seed_synthetic` defaults).
- No Hugging Face push: no `HF_TOKEN`. Nothing published.

## CI
- Core job: `uv sync --locked --extra dev`, ruff, mypy, pytest (train-only tests skipped).
- Serve job: `uv sync --locked --extra dev --extra train`, full pytest incl. real-model tests, coverage gate 85%.
- GitHub Actions for `v0.7.0` (commit `c6a5c99`), checked via the public API: `CI` success (jobs: `core` success, `serve` success); `Release` success. Run ids 47339549533 (CI) and 47339556062 (Release).
- GitHub Actions for `v0.7.1` (commit `5bd2725`), checked via the public API: `CI` success (jobs: `core` success, `serve` success); `Release` success. Run ids 47362541961 (CI) and 47362556320 (Release).
- Local gate for `v0.7.0` on the D: core environment: ruff check and format clean, mypy clean (36 files), pytest 84 passed.
- GitHub Actions for `v0.5.0` (commit `a3aa077`), checked via the public API on 2026-12-04: `CI` success (jobs: `core` success, `serve` success); `Release` success. Run ids 47241534577 (CI) and 47241558574 (Release).
- GitHub Actions for `v0.6.0` (commit `2644fce`), checked via the public API: `CI` success (jobs: `core` success, `serve` success); `Release` success. Run ids 47252568754 (CI) and 47252575368 (Release).
- Fresh clone of `v0.6.0`, run locally: core install 77 passed; full install 114 passed, coverage 95.5%; ruff, format and mypy clean.
- Fresh clone of `v0.5.0`, run locally: core install 46 passed; full install 75 passed, coverage 96.5%; ruff, format and mypy clean.
