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

## Unreleased

- Workspace setup: repository, `CLAUDE.md`, `docs/BRIEF.md`, `STATUS.md`, `CHANGELOG.md`.
