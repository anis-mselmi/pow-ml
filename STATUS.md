# pow-ml — Status

**Current phase:** Phase 3 complete (`pow-skill`). Phase 4 (`pow-embed`) started and stopped at the owner's request; its WIP is not committed.
**Released version:** `v0.3.3` (use this. `v0.3.0` is missing `pow_ml/models/skill_irt.py`; `v0.3.1` fails mypy in the core CI job; `v0.3.2` fails `uv sync --locked`).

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

## Not done
- Phase 4 `pow-embed`: text builders, fine-tuning and training script exist only as uncommitted WIP outside the repo (saved in the session scratchpad). Not reviewed, not tested.
- Phases 5–9 (`pow-rank`, `pow-score`, serving, registry/automation, final docs).
- No real POW data: no `DATABASE_URL`, so the snapshot extract has only been tested against SQLite. The `events` table name is not confirmed by the app (see open items).
- No Hugging Face push: no `HF_TOKEN` in this environment. Nothing is published.

## CI
- Core job: `uv sync --locked --extra dev`, ruff, mypy, pytest (Phase 2–3 tests skipped via `tests/conftest.py`).
- Serve job: `uv sync --locked --extra dev --extra train`, full pytest with the 85% coverage gate.
- Status on GitHub Actions: see the release notes for the commit that was verified; unverified runs are called out there.

## Open items for the app session (`pow` repo)
- `pow/STATUS.md` says `pow-ml` does not exist. It does now: `anis-mselmi/pow-ml`, tags `v0.1.0`, `v0.2.0`, `v0.3.0`, `v0.3.1`. `pow` is read-only for this session, so that file is not updated here.
- Event storage: the extract expects an `events` table with `id, type, actor_id, entity_id, model_version, created_at, payload`. Not yet confirmed against the app's `v2` schema. Request this in `pow/docs/CONTRACT_REQUESTS.md` if the names differ.

## Contract requests
- None received.
