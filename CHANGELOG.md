# Changelog

All notable changes to `pow-ml` are recorded here. Contract changes are listed under "Contract changes" with migration notes.

## v0.1.0 — Contract and rules

### Contract changes
- Initial contract: `pow_ml.schemas` (input and output models, all `extra="forbid"`), `pow_ml.interface.PredictorProtocol`, `pow_ml.events` (12 event types, one Pydantic payload model each, common envelope).
- `FEATURE_SCHEMA_VERSION = 1` (match features: skill coverage, difficulty fit, interest fit, availability fit).
- Migration: none (first release). The `pow` app should treat every field as frozen for `v0.1.x`.

### Added
- `RulesPredictor`: deterministic weighted scoring (skills 0.55, difficulty 0.15, interests 0.15, availability 0.15), matched and missing skills, skill aliases, hard eligibility (unpublished or past deadline is `eligible=False` and ranked last). `score` returns no draft; `skill_levels` is a smoothed, difficulty-weighted accuracy.
- `features/match.py` as the single feature definition used by the rules and, later, by training and serving.
- Tests: schema validation, hypothesis property tests, golden tests for three seed cases, demographic-leak tests, event payload tests, and the contract suite `tests/contract/` (parametrised over every predictor).
- CI (`ci.yml`: core job and serve job, plus a grep for external AI APIs) and `release.yml` (tag `v*` builds sdist and wheel and attaches them to a GitHub Release).

### Deviations from the app's `matching.ts` (deliberate, for the contract)
- Levels: app `beginner..expert` maps to contract `2..5` (`1` is unused by the app); difficulty `beginner..expert` maps to `1..4`.
- Interests use the challenge's engineering field, sent as `ChallengeIn.category`, since the contract has no separate field.
- Availability uses weekly hours against effort hours (`1.0` if the effort fits, else `max(0.2, hours / effort)`), replacing the app's hiring/paid/open-source table. This is the only component that does not reproduce the app's numbers.
- Evidence level on skills is not used by the rules yet.

### Verification
- Golden tests reproduce the app's skills, difficulty and interests components for the three seed cases (Yasmine × React auth 82, Lucas × Spring API 94, Amina × ML inference 94), with each engineer's availability set so the effort fits.
- 43 tests, `ruff` and `mypy --strict` clean, coverage 99% (gate 85%).

## v0.2.0 — Data layer

### Added
- `data/synthetic.py`: deterministic generator (engineers, skills, challenges, quiz answers, impressions with session ids, submissions with rubric grades). Every row has `is_synthetic=True`. For pipeline tests only.
- `data/extract.py`: read-only snapshot of app tables to Parquet with a `manifest.json` (row counts, per-file sha256, snapshot hash, `is_synthetic`). On PostgreSQL the transaction is set read-only and verified. `load_snapshot` rejects checksum mismatches.
- `labels.py`: ranking grades 0 shown, 1 applied, 2 passed quiz, 3 accepted (`ranking_labels`); scorer labels from final rubric grades; skill labels from quiz answers.
- `data/splits.py`: `time_split` (earliest rows train, latest test) and `session_time_split` (whole sessions, no straddling). Never random.

### Contract changes
- None. The event table is read by the extractor using the contract envelope column names; the app's `events` table is not confirmed yet (see STATUS.md, open items).

### Tests
- 55 tests total; 12 new for this phase (determinism, synthetic flag, label hierarchy, split ordering, session integrity, checksum tamper detection, SQLite extraction).

## v0.9.0 — Local demo mode for synthetic models

### Contract changes
- None in `schemas.py`, `interface.py` or `events.py`. `pow_ml.serve` gains an optional keyword: `load_all(..., allow_synthetic=False)`.

### Migration notes for the app (`pow`)
- Default behaviour is unchanged: synthetic artifacts are refused.
- For a local demo only, pass `allow_synthetic=True`. Synthetic components then serve, `ComponentStatus.synthetic` is true, `info()` reports `<component>_synthetic: yes`, and every `model_version` they return ends in `+synthetic-demo`, so the app can label results. Never enable it in production (owner decision, 2026-12-04: local demo only; Gate B still governs real serving and publishing).

### Added
- `scripts/build_demo_models.py --out <MODEL_CACHE_DIR>`: trains pow-skill, pow-rank and pow-score on synthetic seed 0 into `<out>/<model>/demo` (about 40 s on CPU).

## v0.8.3 — Fix release for v0.8.2

### Contract changes
- None.

### Fixed
- Core CI job: mypy now treats `transformers` as untyped (the core job installs no serve extra). Code is the same as `v0.8.2`.

### Known defects
- `v0.8.2`: core CI job fails mypy (see above). Pin `v0.8.3` instead.

## v0.8.2 — pow-score (Gate A, synthetic only)

### Contract changes
- None. `ScoreResult` is unchanged; `ModelPredictor.score` can now return a draft with `source="model"` and a confidence, but only from a real (non-synthetic) artifact.

### Migration notes for the app (`pow`)
- The snapshot now reads `submissions_evaluation` and `submissions_evidencecheck`. The app must grant `pow_ml_reader` SELECT on both before Gate B extraction.

### Added
- `features/submission.py`: 19 pow-score features from the evidence counts, the explanation text and the challenge. Unknown evidence stays missing (NaN), never zero. No engineer identity or demographic input.
- `models/code_embed.py`: optional local code embeddings with `microsoft/unixcoder-base` (open weights, run locally), reduced with PCA to at most 32 dimensions; used only when at least 50 training submissions have a diff.
- `models/score.py`: one LightGBM regressor per rubric criterion (L1), plus 10% and 90% quantile models; confidence = 1 − mean 80% interval width / 100.
- `data/scoring.py`: training rows from the synthetic generator or a snapshot (latest evaluation per submission, reviewer steps 1–5 → 0–100); the snapshot path rebuilds `SubmissionIn` exactly as the app's adapter does.
- `scripts/train_score.py`: time split, test-period MAE per criterion for the model and a per-challenge mean baseline, paired bootstrap CI; writes a local artifact flagged `synthetic`.
- Serving: the release gate on `score` is removed; `load_all` still refuses synthetic artifacts, so nothing is served before Gate B. Any model error falls back to rules with a logged reason.

### Measured (synthetic only, not POW reviews)
- `scripts/train_score.py --synthetic-seed 0` (582 train, 103 test submissions): mean MAE model 10.64 vs baseline 10.22 points out of 100; 95% CI of the reduction [−1.11, +0.21]. pow-score does **not** beat the baseline on synthetic data.

## v0.8.1 — Reasons for pow-rank scores

### Contract changes
- None.

### Added
- `explain.py`: TreeSHAP contributions from LightGBM (`pred_contrib=True`, no extra library) mapped to fixed sentences, two per feature (positive and negative), strongest first, up to three per item. No free-form or generated text.
- Serving: when pow-rank serves, an eligible item's reasons are its explanation sentences followed by the factual coverage line from the rules ("Covers N of M required technologies"). Missing skills and eligibility still come from the rules.

### Tests
- Every feature has both sentences; contributions add up to the raw score; reasons are ordered and deduplicated; served items carry the explanation.

## v0.8.0 — pow-rank (Gate A, synthetic only)

### Contract changes
- `FEATURE_SCHEMA_VERSION = 2`. `MatchOut.features` from the rules now carries the full ranking feature vector (`pow_ml.features.rank.RANK_FEATURE_NAMES`, 13 values, in order): the four match features (`skill_coverage`, `difficulty_fit`, `interest_fit`, `availability_fit`, unchanged) plus `matched_ratio`, `max_tech_level`, `difficulty_gap`, `effort_over_availability`, `log_compensation`, `n_technologies`, `accepted_count`, `submitted_count`, `quiz_pass_rate` (−1 when unknown). No schema class changed; `match_impression.feature_snapshot` stays a `dict[str, float]`.
- Artifacts written with `feature_schema_version = 1` are refused by `load_all` (none exist outside local synthetic runs).

### Migration notes for the app (`pow`)
- No code change: the app already logs `item.features` as `feature_snapshot`. After pinning v0.8.0, new impressions carry the 13 ranking features, measured when the list is shown. Impressions logged before the pin have only the four match features; pow-rank training leaves them out and reports how many (`dropped_old_schema`).
- Pin `v0.8.0` (CI `ref` + `backend/uv.lock --locked`) as soon as possible, so real impressions become usable for Gate B.

### Added
- `features/rank.py`: the single ranking feature definition (no demographic inputs) and `rules_score` (the rules baseline recomputed from a logged vector). The rules weights moved to `features/match.py` (`RULES_WEIGHTS`).
- `data/ranking.py`: training rows from the synthetic generator, or from a snapshot (`events_event` impressions + `challenges_application`), with labels 0 shown … 3 accepted. Only applications made at or after the impression count.
- `models/rank.py`: `RankModel` (LightGBM `LGBMRanker`, lambdarank, grouped by session, early stopping on the validation period), save/load, and a monotone `[0, 1]` score map.
- `evaluate.py`: per-session NDCG@k and average precision (`ranking_metrics`).
- `scripts/train_rank.py`: session time split, optional Optuna tuning on the validation period, test-period NDCG@5 and MAP for model and rules with paired bootstrap CIs; writes a local artifact flagged `synthetic`.
- Serving: `ModelPredictor.rank` uses a loaded pow-rank model to reorder eligible items (rules keep eligibility, reasons and missing skills; ineligible items stay last); any model error falls back to rules with a logged reason. Recruiter candidate ranking stays on rules. Synthetic artifacts are still refused, so nothing is served before Gate B.

### Measured (synthetic only, not POW users)
- `scripts/train_rank.py --synthetic-seed 0` (400 engineers, 400 sessions, 60 test sessions, default parameters): NDCG@5 model 0.535 vs rules 0.549, paired 95% CI of the gain [−0.050, +0.021]; MAP model 0.556 vs rules 0.555, CI [−0.018, +0.020]. pow-rank does **not** beat rules on synthetic data. Expected: the generator's labels come from almost the same signal the rules score. Gate B decides on real data.

### Dependencies
- `lightgbm>=4.7` (uses the `eval_X`/`eval_y` API).

## v0.7.1 — Extractor uses the app's Django table names (contract request #7)

### Changed
- `SNAPSHOT_TABLES` defaults to the POW app's tables: `events_event`, `accounts_engineerprofile`, `challenges_challenge`, `challenges_application`, `submissions_submission`, `quizzes_quizanswer`. The old generic names (`events`, `engineers`, `quiz_answers`, `applications`) no longer exist in the app's database.
- `scripts/extract_snapshot.py` takes `--tables` (comma-separated) to override the default.
- Table names are quoted in the extract query.

### Contract changes
- None. Contract request #7 is closed on pow-ml's side. The app's read-only role `pow_ml_reader` reads these tables.

### Tests
- New test pins the default table names.

## v0.7.0 — Session keys for match impressions, pow-dev scale run

### Contract changes
- `match_impression` payload gains `session_id` (a UUID, one per `/matches` or `/candidates` request, shared by every impression in that list) and `surface` (`"engineer_matches"` or `"recruiter_candidates"`).
- Reading is lenient: `MatchImpressionPayload` accepts old events without either field (`session_id` and `surface` are `None`).
- Writing is strict: `validate_payload(event, write=True)` uses `MatchImpressionWritePayload`, which requires both fields and a UUID session id.
- `FEATURE_SCHEMA_VERSION = 1` (unchanged). No other payload changed.

### Migration notes for the app (`pow`)
- Before writing match impressions, add `session_id` (`uuid4()`, generated once per request) and `surface` to the payload in `backend/ai/services.py::_log_impressions`. Every impression in the same list must carry the same `session_id`.
- Events already in the database have no session. They can still be read, and pow-ml derives a session for them only as a clearly marked fallback (see below).
- Pin `v0.7.0` once the app writes the new fields. v0.6.0 keeps working unchanged.

### Added
- `pow_ml/data/sessions.py`: `impression_sessions` returns one row per impression with `session_id` and `session_source`. A recorded `session_id` is kept (`"recorded"`). For old events only, the fallback groups each actor's impressions into sessions split by gaps longer than 30 minutes, with ids starting `derived-` (`"derived"`). The fallback is a proxy and is not a recorded session.
- `scripts/extract_snapshot.py` (`--include-synthetic` required) and `scripts/derive_skill_answers.py`: pow-dev extract and the pow-skill answers view.

### Changed
- `extract_snapshot` requires `include_synthetic`. The manifest records the label; the old hard-coded `False` is gone. A real-only extract raises `NotImplementedError` until the extract can filter synthetic rows.

### Verification
- Tests for the write and read rules, UUID and surface validation, recorded sessions, and derived sessions split on the 30-minute gap.
- Extract tests: 13 passed in the D: environment before the version bump.

## v0.6.0 — Serving layer (contract request #5)

### Contract changes
- None. No schema, event or `PredictorProtocol` method changed. `FEATURE_SCHEMA_VERSION` stays 1.

### Added
- `pow_ml/serve.py`: `ModelPredictor` (implements `PredictorProtocol`) and `load_all(revisions, cache_dir, hub_token=None)`.
  - Components: `skill`, `embed`, `rank`, `score`. Each loads independently and falls back to `RulesPredictor` on its own.
  - A component is **disabled with a logged reason** when: its revision is `None`; the artifact is missing (no local folder and no `HF_TOKEN`); metadata is unreadable or names another model; `feature_schema_version` differs from the package; `synthetic` is true; or loading fails.
  - `rank` and `score` are always disabled ("served by rules until its release gate opens") until their gates open.
  - `embed` revision `pow-embed-base` loads the base multilingual-e5-small model (no training, no artifact).
  - `skill_levels` uses the pow-skill model when enabled and returns `source="model"`. On any model error it logs and returns the rules result. Model calls run under a lock.
  - `similarity(engineer, challenge)` returns the embedding cosine when `embed` is enabled, else `None`. This is an extra method, not part of the protocol.
  - `info()` reports, per component: `<name>_source`, `<name>_model_version`, `<name>_reason`.
- Artifact lookup: `cache_dir/<model-name>/<revision>/` (for example `cache/pow-skill/v1/`). Missing locally and `HF_TOKEN` set: fetch from `anis-mselmi/<model-name>` at that revision. Without a token the Hub is never contacted.
- Heavy dependencies (torch, sentence-transformers) are imported only when a component is loaded. The core install can import and serve (rules only).
- Tests: fallback and gating (core-safe), artifact checks with small local test models (`test_serve.py`, train extra), the real base embedding model (`-m serve`), a slow latency benchmark (rules path, 60 challenges, p95 well below 150 ms), and the contract suite now runs over three `ModelPredictor` configurations.

### Migration notes for the app (`pow`)
1. Import path: `from pow_ml.serve import load_all`. (The request said `pow_ml.serving`; the module is `serve` to match the brief.)
2. Call once at startup: `predictor = load_all({"skill": <rev or None>, "embed": <rev or None>, "rank": None, "score": None}, cache_dir=<path>)`. Use `hub_token=None` to read `HF_TOKEN` from the environment.
3. With today's artifacts, every component is disabled and the app gets rules, which matches its current behaviour. There is no model to serve yet, and none is published.
4. A model is only served when it has real-data provenance (`synthetic: false`). Synthetic artifacts are always refused, including the ones trained here.
5. Check `predictor.info()` for `<name>_source` and `<name>_reason` to show or log why a component fell back.
6. Pin `v0.6.0`.

### Measured
- No model metrics in this release. Every model component is disabled on today's artifacts.

## v0.5.0 — Contract release (owner decisions on app requests #1–#4)

### Contract changes
- **`RubricScores` now uses the app's criteria, on a 0–100 scale.** `architecture` is removed; `problem_solving` is added. Keys: `correctness, code_quality, problem_solving, testing, documentation, communication`. Each score is 0–100 (was 0–10). `RUBRIC_CRITERIA` follows the same order.
- **`MatchOut.features: dict[str, float] | None = None`** (new, optional). `RulesPredictor` fills it with `skill_coverage, difficulty_fit, interest_fit, availability_fit`, each in [0, 1]. `FEATURE_SCHEMA_VERSION` stays 1: no feature was added or changed.
- **`SubmissionEvidence`: GitHub-derived counts are optional** (`int | None`, default `None`): `lines_added, lines_removed, files_changed, test_files_changed, commits, review_rounds`. `has_figma` stays a required bool. Rules do not use evidence yet, so nothing else changes.
- `EngineerIn.availability_hours_per_week` is kept as is (owner decision #3).

### Migration notes for the app (`pow`)
1. **Rubric:** send exactly the six snake_case keys above, on 0–100. The app's rubric is already 0–100, so only the keys change: `codeQuality`→`code_quality`, `problemSolving`→`problem_solving`. Sending `architecture` is rejected (`extra="forbid"`); there is no equivalent to map it to, so the app must stop sending it.
2. **Evidence:** send `null` for any count that is not known (for example a Figma-only submission). Do not send `0` as a stand-in: a zero is a measured value, and a draft built on it would be misleading.
3. **Match impressions:** `match_impression.feature_snapshot` can now be filled from `MatchOut.features` returned by the rules predictor. Use `null` if the predictor did not return features.
4. **Pin:** `pow-ml` `v0.5.0`. The app's `v2` backend is pinned to `v0.3.0` and must move to `v0.5.0`. `v0.3.0`, `v0.3.1`, `v0.3.2`, `v0.4.0` each have a known defect (see below).

### Changed (not a contract change)
- Synthetic submission grades are generated on the 0–100 scale with the new criteria. They are still synthetic.

### Fixed
- `pow-embed` fine-tune no longer uses the deprecated `sentence_transformers.losses` import path.

### Tests
- 75 tests. New: rubric keys and 0–100 bounds, rejection of `architecture`, null evidence counts, feature vector on match items.

## v0.4.1 — Core mypy fix and fine-tune test

### Fixed
- `v0.4.0` fails mypy in the core CI job: `_Triplets` subclassed torch's `Dataset`, which is `Any` without torch installed. The dataset is now a plain class passed through an `Any` variable. Use `v0.4.1`; `v0.4.0` stays as published.
- Verified on a fresh clone of `v0.4.0`: full install 71 passed (coverage 95.4%); core install mypy failed (fixed here) and 43 passed.

### Tests
- New serve-marked test runs a real fine-tune (MNRL) and checks that the embeddings change. It needed more than one step: with a single step the warmup schedule keeps the learning rate near zero and the weights barely move.

## v0.4.0 — pow-embed (base model, fine-tuning gated)

### Added
- `features/match.py`: profile and challenge text builders with `query:` / `passage:` prefixes. Inputs are skills, interests, specialization, headline, title, summary, description and technologies only.
- `models/embed.py`: `EmbedModel` on `intfloat/multilingual-e5-small` (CPU), normalised embeddings, MultipleNegativesRankingLoss fine-tuning. Token embeddings are frozen during fine-tuning (memory on the training machine; the table is most of the parameters).
- Triplets: applied impression, with a shown-but-ignored challenge from the same session as the hard negative.
- `recall_at_k` and `session_recalls` (per-session recall@10 among challenges shown in the session).
- `evaluate.paired_bootstrap_ci`: 95% paired bootstrap CI of a difference over sessions.
- `scripts/train_embed.py`: trains, evaluates base and fine-tuned on the same held-out sessions, and writes the artifact with the decision.

### Publish gate (deviates from the brief's wording)
- The brief says publish only if better. The script publishes a fine-tune only if its recall@10 is higher **and** the 95% paired-bootstrap CI of the gain is above zero. A point estimate alone was not enough: the first synthetic run had a gain of +0.034 with a CI of [-0.062, +0.115] on 30 test sessions, so it did not show a real improvement.

### Measured (SYNTHETIC data, seed 0, 30 held-out sessions)
- Base recall@10: 0.447. Fine-tuned: 0.481. Gain CI95: [-0.062, +0.115].
- Decision: **keep base** (`pow-embed-base`). No fine-tuned model is published.
- These numbers come from our own generator and say nothing about POW users.

### Tests
- Real base model: encodes to normalised 384-d vectors (`-m serve`).
- Text builders carry the query/passage prefixes and no demographic words; triplet negatives are shown-but-ignored; recall matches a hand-computed value; the bootstrap detects a clear difference.
- `tests/conftest.py` skips `test_embed.py` when sentence-transformers is not installed (core job).
- 71 tests total.

### Dependencies
- `[serve]` now includes `datasets` and `accelerate`, required by the sentence-transformers trainer.

## v0.3.3 — Lockfile refresh

### Fixed
- `v0.3.2` bumped the package version without regenerating `uv.lock`, so `uv sync --locked` fails in CI (verified: exit 1, "lockfile records 0.3.1"). Lockfile regenerated. Use `v0.3.3`; `v0.3.1` and `v0.3.2` tags stay as published.

## v0.3.2 — Core mypy fix

### Fixed
- `v0.3.1` fails the CI core job: without torch installed, `SkillIRT.predict_proba` returned `Any` and mypy --strict rejected it. Fixed with `np.asarray`. The `v0.3.1` tag is kept as-is on origin; use `v0.3.2`.
- Verified on a fresh clone of origin: `uv sync --locked --extra dev --extra serve --extra train` then ruff, format, mypy and the full pytest (63 passed, coverage 96.5%). Also `uv sync --locked --extra dev`: mypy clean, pytest 43 passed with the train-only modules skipped.

## v0.3.1 — Packaging and CI fixes

### Fixed
- `.gitignore` had `models/`, which also ignored `pow_ml/models/`. `pow_ml/models/skill_irt.py` was never pushed, so **the `v0.3.0` tag on origin is incomplete and its tests cannot import `pow_ml.models`**. Use `v0.3.1`. The ignore rule is now `/models/` (repo-root artifacts only).
- The package `__version__` and `pyproject.toml` still said `0.1.0` in the `v0.2.0` and `v0.3.0` tags. From `v0.3.1` they match the tag, and a test now reads `pyproject.toml` to enforce it.
- `uv.lock` was stale after adding `pandas-stubs`; `uv sync --locked` would have failed in CI. Regenerated.
- CI core job (`--extra dev` only) no longer fails on train-only tests: `tests/conftest.py` skips the Phase 2 and Phase 3 modules when `sqlalchemy`, `pyarrow`, `torch` or `sklearn` are missing. The core job reports coverage without a gate.
- CI serve job installs `--extra dev --extra train` (train includes serve) and runs the full suite with the 85% coverage gate.

### Not changed
- No model or metric changes since `v0.3.0`.

## v0.3.0 — pow-skill (see v0.3.1: this tag is incomplete on origin) (2PL IRT)

### Added
- `models/skill_irt.py`: 2PL item response model in PyTorch. Ability per (engineer, skill), discrimination `a = softplus(·)` and difficulty `b` per question, L2 on abilities and item offsets, early stopping on validation log-loss. Cold-start questions use the declared difficulty as the prior for `b`.
- `SkillIRT.infer` estimates abilities for an engineer from answers with frozen item parameters, which is the serving path. `predict_proba` gives P(correct) per answer.
- `artifacts.py`: `ArtifactMetadata` (name, model version, package and feature schema versions, training snapshot hash, metrics, `synthetic` flag, created_at, git sha) with write and read.
- `evaluate.py`: probability metrics, percentile bootstrap, NDCG helper.
- `scripts/train_skill.py`: trains on a snapshot or synthetic data, compares against the rules baseline on the same held-out answers, writes the artifact.
- Synthetic generator now uses a shared question bank (156 questions with fixed declared difficulty), so item parameters can be fitted.

### Measured (SYNTHETIC data, seed 0, held-out by time, 690 answers)
- pow-skill (IRT): log-loss 0.522, AUC 0.831 (bootstrap 95% CI for log-loss 0.463 to 0.569).
- Rules skill accuracy: log-loss 0.732, AUC 0.670.
- Base rate: log-loss 0.689.
These numbers come from synthetic data generated by our own process. They show the pipeline works, not that the model works on POW users. The artifact is marked `synthetic: true`.

### Tests
- 63 tests total; 8 new for skill IRT (monotonic sanity, prior for unseen questions, beats base rate, save/load identity, synthetic flag in metadata).

## Unreleased

- Workspace setup: repository, `CLAUDE.md`, `docs/BRIEF.md`, `STATUS.md`, `CHANGELOG.md`.
