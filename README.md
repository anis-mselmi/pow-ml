# pow-ml

POW's own AI models: skill measurement, matching, ranking and review scoring.

**Status (v0.4.1):** contract, `RulesPredictor`, the data layer, `pow-skill` (2PL IRT) and `pow-embed` (base model, text builders) are implemented and tested. `pow-skill` and `pow-embed` were evaluated only on synthetic data, so their metrics do not describe POW users; the fine-tuned embedding was not published because it did not show a gain. `pow-rank`, `pow-score`, serving and the registry are not released. Until a `ModelPredictor` exists, `RulesPredictor` is the only predictor and reports `source="rules"`.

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
