# pow-ml — Status

**Current phase:** Phase 1 — contract + rules, done
**Released version:** `v0.1.0` (tag created locally; see push status below)

## What works
- Contract: `pow_ml/schemas.py`, `pow_ml/interface.py`, `pow_ml/events.py`.
- `RulesPredictor` (core deps only), passes the contract suite in `tests/contract/`.
- Feature definition in `pow_ml/features/` (single source for rules and future models).
- Tests: 43 passing; `ruff`, `ruff format`, `mypy --strict` clean; coverage 99%.
- CI and release workflows written; `uv.lock` generated across all extras.

## Not verified here
- The `serve` CI job: `[serve]` resolves in `uv.lock` but was not installed locally (torch is large and C: has little free space). It has no serve code to test yet.
- GitHub Actions has not run (see push status).

## Blocked / open
- Push to `origin` status: see the commit report. The GitHub CLI (`gh`) is not installed, so the repo was created and used via plain `git`.
- No model code exists yet; every answer is `source="rules"`.

## Open contract requests
- None. `../pow/docs/CONTRACT_REQUESTS.md` does not exist yet.

## Next
- Phase 2: data layer (`data/extract.py`, `labels.py`, time-based splits, `data/synthetic.py`). Needs a read-only `DATABASE_URL` for real extraction; synthetic generation can start without it.
