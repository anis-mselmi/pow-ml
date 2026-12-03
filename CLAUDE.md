# pow-ml — Claude Code instructions
- Your repo (read + write): ~/code/pow-ml. Sibling ~/code/pow is READ ONLY (another session works there).
- Coordinate only through: pow-ml/CHANGELOG.md, pow-ml/STATUS.md, pow/STATUS.md, pow/docs/CONTRACT_REQUESTS.md.
- Every phase: start by reading ../pow/STATUS.md and ../pow/docs/CONTRACT_REQUESTS.md; end with ruff, mypy, pytest, update STATUS.md + CHANGELOG.md, commit, push to origin main.
- No external AI APIs. Contract (schemas.py, interface.py, events.py) is owned here; every change is versioned under "Contract changes" in CHANGELOG.md.
- The full brief is in docs/BRIEF.md.
