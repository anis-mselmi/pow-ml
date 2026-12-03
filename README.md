# pow-ml

POW's own AI models: skill measurement, matching, ranking and review scoring.

**Status (v0.3.1):** contract, `RulesPredictor`, the data layer and `pow-skill` (2PL IRT) are implemented and tested. `pow-skill` is trained only on synthetic data so far, so its metrics do not describe POW users. `pow-embed`, `pow-rank`, `pow-score`, serving and the registry are not released. Until a `ModelPredictor` exists, `RulesPredictor` is the only predictor and reports `source="rules"`.

No external AI APIs are used anywhere in this package.

## Install

```bash
uv sync --extra dev                   # core + tests (no torch/sqlalchemy)
uv sync --extra dev --extra train     # + data layer and pow-skill (torch, sklearn, sqlalchemy)
```

## Use

```python
from pow_ml.interface import PredictorProtocol
from pow_ml.rules import RulesPredictor

predictor: PredictorProtocol = RulesPredictor()
result = predictor.rank(engineer, challenges)
```

## Development

```bash
uv run ruff check .
uv run mypy
uv run pytest
```

Train pow-skill on synthetic data (writes a `synthetic: true` artifact):

```bash
uv run python scripts/train_skill.py --synthetic-seed 0 --out ./artifacts/pow-skill
```

See `CONTRIBUTING.md`, `CHANGELOG.md` and `docs/BRIEF.md`.

## License

MIT, see `LICENSE`.
