# Contributing to pow-ml

1. Read `docs/BRIEF.md` and `CLAUDE.md`. The contract (`schemas.py`, `interface.py`, `events.py`) is versioned: any change goes under "Contract changes" in `CHANGELOG.md` with migration notes.
2. Features are computed only in `pow_ml/features/` and shared by training and serving.
3. Bumping the version in `pyproject.toml` or `pow_ml/__init__.py` also needs `uv lock`, otherwise `uv sync --locked` fails in CI.
4. Before committing: `uv run ruff check .`, `uv run mypy`, `uv run pytest`.
5. No external AI API calls, ever. No inline comments; short docstrings on public functions only.
6. Never add demographic inputs (name, gender, age, location, university, photo, bio) as features.
