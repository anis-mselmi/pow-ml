# Claude Code prompt — `pow-ml` (POW's own AI)

You are building **`pow-ml`**, the AI repository for POW, a skills-verified engineering recruitment platform (engineers solve real company challenges → company reviewers grade them → verified certificates → recruitment pipeline).

This repo contains **POW's own models**, trained on POW data and self-hosted. **No Gemini, OpenAI, Anthropic or any external AI API — anywhere, including tests and fallbacks.** Open-source base weights (downloaded once, run locally) are allowed only where stated below.

The sibling app repo is `~/code/pow` (`../pow` from this repo). It will install this repo as a Python package and call it only through the interface defined here. You do not edit it; you may **read** it (especially `../pow/src/lib/matching.ts`, `../pow/server/src/ai/`, `../pow/src/data/`, `../pow/src/types/`) to port the current rules and understand the domain.

> **How to start this session:** `mkdir -p ~/code && cd ~/code && claude` — then paste this whole prompt.

## Workspace
- **Your repo (read + write):** `~/code/pow-ml` → `anis-mselmi/pow-ml` (branch `main`). Run all commands from inside it.
- **Sibling repo (READ ONLY):** `~/code/pow` → `anis-mselmi/pow`. Another Claude Code session works there at the same time. Never edit, commit or push in it.
- **Git:** push to `origin main` after each completed phase; tag releases (`v0.1.0`, …) and push tags.

## Step 0 — Workspace setup (do this first, verify every step, stop with a clear error if one fails)
1. Check `git --version`, `gh --version`, `gh auth status`. If `gh` is missing or not logged in, stop and give me the exact fix command.
2. If `gh repo view anis-mselmi/pow-ml` fails, create it: `gh repo create anis-mselmi/pow-ml --public --description "POW's own AI models: skill measurement, matching, ranking and review scoring" --clone=false`.
3. In `~/code`, clone what is missing (skip folders that are already valid git repos):
   - `~/code/pow-ml` ← `https://github.com/anis-mselmi/pow-ml`
   - `~/code/pow` ← `https://github.com/anis-mselmi/pow` (read-only reference; do not create branches in it)
4. Create `~/code/pow-ml/CLAUDE.md` (so future sessions reload these rules):
   ```
   # pow-ml — Claude Code instructions
   - Your repo (read + write): ~/code/pow-ml. Sibling ~/code/pow is READ ONLY (another session works there).
   - Coordinate only through: pow-ml/CHANGELOG.md, pow-ml/STATUS.md, pow/STATUS.md, pow/docs/CONTRACT_REQUESTS.md.
   - Every phase: start by reading ../pow/STATUS.md and ../pow/docs/CONTRACT_REQUESTS.md; end with ruff, mypy, pytest, update STATUS.md + CHANGELOG.md, commit, push to origin main.
   - No external AI APIs. Contract (schemas.py, interface.py, events.py) is owned here; every change is versioned under "Contract changes" in CHANGELOG.md.
   - The full brief is in docs/BRIEF.md.
   ```
5. Save this entire prompt as `~/code/pow-ml/docs/BRIEF.md`.
6. Create `STATUS.md` ("Phase 0 — setup done") and `CHANGELOG.md`, commit `chore: workspace setup`, push to `origin main`.
7. Print a short summary (paths, branch, last commit), then start Phase 1.

---

## Two-repo context (identical in both prompts — read carefully)

**The product goal.** POW is one product built from two repos. Its promise: *every verified review makes the AI better.* Engineers get challenges ranked by POW's own models, reviewers get AI draft scores they confirm or correct, recruiters get ranked candidates, and every one of those human actions is logged as training data that retrains the models. Neither repo succeeds alone.

| | `pow` (app) | `pow-ml` (AI) |
|---|---|---|
| Owns | Users, workflow, UI, database schema, event **logging**, deployment | Schemas, `PredictorProtocol`, event **definitions**, features, labels, models, training, model releases |
| Never does | Compute features, train models, redefine schemas | Write to the app database, change app code, call external AI APIs |
| Produces for the other | `events` data (via `export_events` Parquet or read-only DB role) | Versioned package (`v0.x.y`) + versioned models on HF Hub |

**Source of truth.** `pow_ml/schemas.py`, `pow_ml/interface.py` and `pow_ml/events.py` are the contract. Only the `pow-ml` repo changes them.

**Handoff protocol.**
1. Any contract change in `pow-ml` → bump the version, describe it in `CHANGELOG.md` under "Contract changes" with migration notes, bump `FEATURE_SCHEMA_VERSION` if features change.
2. The `pow` session reads `../pow-ml/CHANGELOG.md` and `../pow-ml/README.md` **at the start of every phase** and adapts to the latest released contract.
3. If the `pow` session needs something the contract lacks (a new field, event type or method), it does **not** work around it. It writes the request to `docs/CONTRACT_REQUESTS.md` in `pow` (what, why, example payload), continues with what exists, and reports it at the end of the phase. The `pow-ml` session reads `../pow/docs/CONTRACT_REQUESTS.md` at the start of every phase and handles open requests.
4. Model releases never require app code changes — only `MODEL_REVISIONS` / `AI_BACKEND` env values.

**Shared status file.** Each repo keeps `STATUS.md` at its root, updated at the end of every phase: current phase, released version, what works, what is blocked, open contract requests. Each session reads the other repo's `STATUS.md` before starting a phase.

**Rule of thumb when unsure:** keep the product goal and the human-decides principle; prefer an honest "blocked, here is why" over a workaround that breaks the contract.

---

## Non-negotiable rules

1. **Contract first.** Schemas + interface + `RulesPredictor` must be finished, tested and tagged `v0.1.0` before any model code.
2. **One feature definition.** Features are computed only in `pow_ml/features/`, used identically by training and serving. Never duplicate feature logic.
3. **Never crash the app.** Every predictor method must return a valid result. If a model is missing, incompatible or errors, that component falls back to rules and reports `source="rules"`.
4. **No fake results.** Never hard-code metrics, never claim a model beats rules unless `evaluate.py` measured it on held-out data. Synthetic data is only for pipeline tests and must be labelled as such everywhere.
5. **No demographic inputs.** Name, gender, age, location, university, photo and bio are never features. Add a test that fails if such fields reach a feature matrix.
6. **Deterministic and reproducible.** Fixed seeds, pinned dependencies, artifacts carry metadata (versions, data snapshot hash, metrics).
7. Code style: Python 3.12, full type hints, Pydantic v2, `ruff` + `mypy --strict` clean, **no inline comments**, short docstrings on public functions only.
8. Work in phases. After each phase: run `ruff`, `mypy`, `pytest`, then commit with a clear message. Stop and report if a phase cannot be completed honestly.

---

## Tooling

- `uv` for env and dependency management, `pyproject.toml` with extras:
  - core (no extras): `pydantic`, `numpy`, `pandas` — enough for schemas, interface, rules.
  - `[serve]`: `lightgbm`, `scikit-learn`, `torch` (CPU), `sentence-transformers`, `shap`, `huggingface_hub`.
  - `[train]`: `[serve]` + `polars`, `pyarrow`, `sqlalchemy`, `psycopg[binary]`, `optuna`, `matplotlib`, `jupyter`.
  - `[dev]`: `pytest`, `pytest-cov`, `ruff`, `mypy`, `hypothesis`.
- Package name `pow-ml`, import name `pow_ml`.

---

## Repository structure

```
pow-ml/
├─ pow_ml/
│  ├─ __init__.py            __version__, FEATURE_SCHEMA_VERSION = 1
│  ├─ schemas.py             Pydantic input/output models (the contract)
│  ├─ interface.py           PredictorProtocol
│  ├─ events.py              event types + payload schemas the app must log
│  ├─ rules.py               RulesPredictor (deterministic, core deps only)
│  ├─ features/
│  │  ├─ match.py            engineer×challenge features
│  │  ├─ submission.py       submission/code-evidence features
│  │  └─ common.py           normalisation, skill aliases (PostgreSQL covers SQL, Docker covers Docker Compose, …)
│  ├─ labels.py              events → training labels
│  ├─ models/
│  │  ├─ embed.py            pow-embed (sentence-transformer, fine-tunable)
│  │  ├─ skill_irt.py        pow-skill (2PL IRT, PyTorch)
│  │  ├─ rank.py             pow-rank (LightGBM LambdaMART)
│  │  └─ score.py            pow-score (LightGBM regressor per rubric criterion)
│  ├─ explain.py             SHAP contributions → plain-language reasons (templates only)
│  ├─ registry.py            save/load artifacts locally + push/pull to Hugging Face Hub
│  ├─ serve.py               ModelPredictor (implements PredictorProtocol, per-component fallback)
│  ├─ evaluate.py            NDCG@5, MAP, AUC, MAE, calibration; always compares vs RulesPredictor
│  └─ data/
│     ├─ extract.py          read events/tables from Postgres via read-only DATABASE_URL → Parquet snapshot
│     └─ synthetic.py        clearly-labelled synthetic generator for pipeline tests
├─ scripts/                  train_all.py, export_snapshot.py, push_models.py
├─ notebooks/                01_eda.ipynb (placeholder with instructions)
├─ model_cards/              pow-embed.md, pow-skill.md, pow-rank.md, pow-score.md
├─ tests/
├─ .github/workflows/        ci.yml, release.yml, train.yml
├─ README.md, CONTRIBUTING.md, CHANGELOG.md, LICENSE (MIT)
```

---

## Phase 1 — Contract (`v0.1.0`)

### `schemas.py`
Define (all `BaseModel`, `extra="forbid"`):

- `SkillIn`: `name: str`, `level: int` (1–5), `evidence: Literal["verified","record","self_declared"]`.
- `EngineerIn`: `id`, `headline`, `specialization`, `skills: list[SkillIn]`, `interests: list[str]`, `availability_hours_per_week: int`, `preferred_difficulty: int | None`, `history: EngineerHistory` (`accepted_count`, `submitted_count`, `quiz_pass_rate: float | None`).
- `ChallengeIn`: `id`, `title`, `summary`, `description`, `technologies: list[str]`, `category`, `difficulty: int` (1–5), `effort_hours: int`, `compensation_tnd: float | None`, `deadline: datetime | None`, `published: bool`.
- `QuizAnswerIn`: `engineer_id`, `question_id`, `skill`, `difficulty`, `correct: bool`, `time_ms: int`.
- `SubmissionIn`: `id`, `challenge: ChallengeIn`, `engineer_id`, `explanation: str`, `evidence: SubmissionEvidence` (`lines_added`, `lines_removed`, `files_changed`, `test_files_changed`, `tests_passed: int | None`, `tests_total: int | None`, `lint_warnings: int | None`, `commits`, `review_rounds`, `diff_text: str | None` capped at 200 KB, `has_figma: bool`).
- Outputs: `MatchOut` (`id`, `score: float` in [0,1], `eligible: bool`, `reasons: list[str]`, `missing_skills: list[str]`), `RankResult` (`items: list[MatchOut]`, `source: Literal["model","rules"]`, `model_version: str`), `RubricScores` (six criteria: `correctness, code_quality, testing, documentation, architecture, communication`, each 0–10), `ScoreResult` (`draft: RubricScores | None`, `confidence: float | None`, `source`, `model_version`), `SkillLevels` (`levels: dict[str, float]` in [0,1], `source`, `model_version`).

### `interface.py`
```python
class PredictorProtocol(Protocol):
    def rank(self, engineer: EngineerIn, challenges: list[ChallengeIn]) -> RankResult: ...
    def rank_candidates(self, challenge: ChallengeIn, engineers: list[EngineerIn]) -> RankResult: ...
    def score(self, submission: SubmissionIn) -> ScoreResult: ...
    def skill_levels(self, engineer_id: str, answers: list[QuizAnswerIn]) -> SkillLevels: ...
    def info(self) -> dict[str, str]: ...
```

### `events.py`
Event types the app logs (Pydantic payload model for each): `match_impression` (position, score, source, model_version, feature snapshot), `challenge_viewed`, `challenge_saved`, `applied`, `quiz_answer`, `quiz_completed`, `submission_created`, `draft_score_shown`, `evaluation_submitted` (final rubric, decision, draft, overridden flag), `certificate_issued`, `pipeline_stage_changed`, `hired`. Common envelope: `id, type, actor_id, entity_id, model_version | None, created_at, payload`.

### `rules.py` — `RulesPredictor`
- Port the current POW rule-based matching (read `../pow/src/lib/matching.ts`): skills 55%, difficulty 15%, interests 15%, availability 15%; matched/missing skills; aliases; hard eligibility (unpublished or past-deadline → `eligible=False`, ranked last).
- `rank_candidates` = same scoring from the challenge side.
- `score` returns `draft=None, source="rules"` (no automatic grading without a model).
- `skill_levels` = smoothed per-skill accuracy weighted by question difficulty.
- `reasons` built from computed facts only.
- Core deps only.

### Tests (Phase 1)
- Schema validation (bad inputs rejected), property tests with `hypothesis` (scores in [0,1], every input challenge returned exactly once, ineligible always last).
- Golden tests reproducing 3 known cases from the current app's seed data.
- Demographic-leak test.
- **Contract test suite** `tests/contract/` parametrised over all predictor implementations — every later predictor must pass it.

### CI
`ci.yml`: uv install, ruff, mypy, pytest (core-only job + full `[serve]` job). `release.yml`: on tag `v*` build sdist/wheel and attach to GitHub Release.

Tag **`v0.1.0`** and update `CHANGELOG.md`.

---

## Phase 2 — Data layer
- `data/extract.py`: read-only SQL against the app's `events` table and core tables → versioned Parquet snapshot under `data/snapshots/<date>/` (git-ignored) with a manifest (row counts, sha256).
- `labels.py`: ranking label = 0 shown, 1 applied, 2 passed quiz, 3 accepted; scorer labels = final rubric scores; skill labels = quiz answers.
- Time-based train/validation/test split helpers (never random for ranking).
- `data/synthetic.py`: generator with realistic distributions (engineers, challenges, quiz answers, outcomes, reviewer grades) — every row has `is_synthetic=True`, and training scripts refuse to publish a model trained on synthetic data unless `--allow-synthetic` is set, which stamps the model as `synthetic` in metadata.

## Phase 3 — `pow-skill` (IRT)
- 2PL IRT in PyTorch: ability θ per (engineer, skill), discrimination `a` (softplus) and difficulty `b` per question; L2 prior on θ; early stopping on held-out answers.
- Cold-start items use the question's declared difficulty as prior for `b`.
- Output normalised to [0,1] per skill; evaluate log-loss and AUC vs `RulesPredictor.skill_levels`.

## Phase 4 — `pow-embed`
- Base: `intfloat/multilingual-e5-small` (MIT; French/English/Arabic), loaded locally, CPU-friendly. Use `query:` / `passage:` prefixes.
- Text builders in `features/match.py` (profile → specialization, headline, skills with levels, interests; challenge → title, summary, description, technologies). Never include demographics.
- Fine-tuning with `MultipleNegativesRankingLoss` on (profile, challenge) positives from `applied`/`accepted` events, hard negatives from shown-but-ignored.
- Evaluate recall@10 vs the un-fine-tuned base; publish only if better.
- Phase-0 behaviour: if no fine-tuned version exists, `ModelPredictor` may use the base model (still self-hosted) and reports `model_version="pow-embed-base"`.

## Phase 5 — `pow-rank`
- Features (`features/match.py`): cosine(profile, challenge), top-3 skill relevance weighted by IRT θ and evidence, technology overlap with aliases, difficulty gap vs θ-implied level, interest fit, availability vs effort, compensation, engineer history stats. Feature list + order frozen per `FEATURE_SCHEMA_VERSION`.
- LightGBM `LGBMRanker` (lambdarank), grouped by engineer impression session, Optuna tuning with a time-based validation split.
- Evaluate NDCG@5 / MAP vs `RulesPredictor` on the test period; report confidence intervals via bootstrap.

## Phase 6 — `pow-score`
- Features (`features/submission.py`): diff stats, test ratio, lint warnings, commit/review counts, explanation length and structure, challenge difficulty/effort, plus a 32-d PCA reduction of a code embedding from `microsoft/unixcoder-base` (local) over the truncated diff.
- One LightGBM regressor per rubric criterion; prediction intervals via quantile models (`alpha=0.1/0.9`) → `confidence`.
- Evaluate MAE per criterion vs a "mean grade per challenge" baseline. The draft is **advisory only**; document this in the model card.

## Phase 7 — Serving
- `serve.py` `ModelPredictor`: `load_all(revisions: dict[str, str | None], cache_dir)` loads each component from the registry; checks `metadata.feature_schema_version == FEATURE_SCHEMA_VERSION`; any failure → that component disabled + warning, rules used for it.
- Thread-safe, models loaded once, batch inference, p95 latency target < 150 ms for ranking 60 challenges on CPU (add a benchmark test, skipped in CI if slow).
- `explain.py`: SHAP TreeExplainer on `pow-rank` → top 2–3 positive/negative contributions → sentences from templates (e.g. "Strong measured level in PostgreSQL", "Difficulty above your current level"). No free-form generation.
- Must pass the full contract test suite.

## Phase 8 — Registry & automation
- `registry.py`: artifacts saved as a folder (`model.*`, `metadata.json` with name, version, feature_schema_version, training snapshot hash, metrics, `synthetic` flag, created_at, git sha). Push/pull to private Hugging Face Hub repos `anis-mselmi/pow-embed`, `pow-skill`, `pow-rank`, `pow-score`, versioned by git tag (`v1`, `v2`, …). Token from `HF_TOKEN`.
- `scripts/train_all.py`: snapshot → train → evaluate vs current production revision and rules → write report `reports/<date>.md` → push only components that beat the current ones.
- `train.yml`: monthly `workflow_dispatch` + schedule; needs secrets `DATABASE_URL_READONLY`, `HF_TOKEN`; opens a PR updating `RECOMMENDED_REVISIONS.json` with the report attached.

## Phase 9 — Docs
- `README.md`: what the four models do, architecture diagram (mermaid), install extras, how the app integrates (code snippet using `PredictorProtocol`), how to train, how to release, cold-start plan.
- Model cards: intended use, data, metrics vs rules, limitations, fairness checks, "human decides" statement.
- `CHANGELOG.md` per release.

---

## Definition of done
- `v0.1.0` tagged with contract + rules; later phases each released as minor versions.
- All tests green in CI, coverage ≥ 85% on `schemas`, `rules`, `features`, `serve`.
- `ModelPredictor` and `RulesPredictor` both pass the contract suite.
- No external AI API calls anywhere (`grep` check in CI for `google.generativeai`, `openai`, `anthropic`, `gemini`).
- A final summary listing what is real, what is waiting for real data, and the exact next steps.

Start with Step 0, then Phase 1. Before writing Phase 1 code, read the referenced files in `../pow` and print a short plan of the schemas and rules you will port; then implement.
