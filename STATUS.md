# pow-ml — Status

**Current phase:** Phase 4 complete (`pow-embed`: base model; fine-tune not shown to help, so not published).
**Released version:** `v0.4.1` (use this; `v0.4.0` fails mypy in the core CI job. `v0.3.0` is missing `pow_ml/models/skill_irt.py`; `v0.3.1` fails mypy in the core CI job; `v0.3.2` fails `uv sync --locked`). The app's `v2` backend is pinned to `v0.3.0` and must be moved to `v0.3.3`.

## What works (committed)
- Contract: `pow_ml/schemas.py`, `pow_ml/interface.py`, `pow_ml/events.py`.
- `RulesPredictor` (core deps only), passes the contract suite in `tests/contract/`.
- Data layer (`[train]`): synthetic generator (every row `is_synthetic=True`), read-only snapshot extract with sha256 manifest, ranking/scorer/skill labels, time-based and session-safe splits.
- `pow-skill` 2PL IRT (`[train]`): trained and evaluated with `scripts/train_skill.py`. Results below are **synthetic data only**.
- Artifact metadata with a `synthetic` flag (`pow_ml/artifacts.py`).

## Measured (synthetic, seed 0, time-held-out, 690 answers)
- pow-skill IRT: log-loss 0.522, AUC 0.831 (95% bootstrap CI for log-loss 0.463–0.569).
- Rules skill accuracy: log-loss 0.732, AUC 0.670. Base rate: log-loss 0.689.
These show the pipeline works. They say nothing about POW users.

- `pow-embed`: base model `intfloat/multilingual-e5-small` with text builders. Fine-tuning exists and is gated: on synthetic data the gain was +0.034 recall@10, CI [-0.062, +0.115], so the base is kept.

## Not done
- Phases 5–9 (`pow-rank`, `pow-score`, serving, registry/automation, final docs).
- No real POW data: no `DATABASE_URL`, so the snapshot extract has only been tested against SQLite. The `events` table name is not confirmed by the app (see open items).
- No Hugging Face push: no `HF_TOKEN` in this environment. Nothing is published.

## Measured pow-embed (synthetic, 30 held-out sessions)
- Base recall@10 0.447; fine-tuned 0.481; paired gain CI95 [-0.062, +0.115]. Decision: keep base.

## CI
- Core job: `uv sync --locked --extra dev`, ruff, mypy, pytest (Phase 2–3 tests skipped via `tests/conftest.py`).
- Serve job: `uv sync --locked --extra dev --extra train`, full pytest with the 85% coverage gate.
- GitHub Actions, public run history: `3873073` (the `v0.3.3` commit) passed both `CI` jobs (core, serve) and both `Release` runs. `210069c` (v0.3.1) and `2b2cbe1` (v0.3.2) failed `CI`, as described above.
- Fresh clone of `v0.3.3`: `uv sync --locked --extra dev` gives 43 passed; `--extra dev --extra train` gives 63 passed, coverage 96.5%, mypy and ruff clean.

## Open items for the app session (`pow` repo)
- `pow/STATUS.md` says `pow-ml` does not exist. It does now: `anis-mselmi/pow-ml`, tags `v0.1.0`, `v0.2.0`, `v0.3.0`, `v0.3.1`. `pow` is read-only for this session, so that file is not updated here.
- Event storage: the extract expects an `events` table with `id, type, actor_id, entity_id, model_version, created_at, payload`. Not yet confirmed against the app's `v2` schema. Request this in `pow/docs/CONTRACT_REQUESTS.md` if the names differ.

## Contract requests (from `pow/docs/CONTRACT_REQUESTS.md` on branch `v2`, read on this release)
Status is open for all; none has been accepted or changed in the contract yet. Each needs an owner decision.
1. **Feature snapshot on impressions.** `MatchOut` has no feature values, but `match_impression` requires `feature_snapshot`. Proposal: add `MatchOut.features: dict[str, float] | None`, and the rules fill it. Needs a contract minor bump.
2. **Rubric mismatch (product decision).** App rubric is `problemSolving` (0–100); contract is `architecture` (0–10). Options: contract adds `problem_solving` and makes `architecture` optional, or the product changes its rubric. Not decided here.
3. **Availability hours (product decision).** App stores a category; contract needs `availability_hours_per_week`. Options: app adds hours to profiles (preferred by the app), or the contract accepts a category.
4. **Optional GitHub-derived evidence counts.** Proposal: make `lines_added`, `lines_removed`, `files_changed`, `commits`, `review_rounds` and `test_files_changed` `int | None`, as `tests_passed` already is. Needs a contract change and a rules/feature update.
5. **Model loader.** `ModelPredictor` and `load_all(revisions)` do not exist yet. Planned for Phase 7. Until then the app uses `RulesPredictor`.
6. **Enum mappings (informational).** The app maps decisions and levels itself; no contract change.
