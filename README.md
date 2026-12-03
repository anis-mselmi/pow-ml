# pow-ml

POW's own AI models: skill measurement, matching, ranking and review scoring.

**Status:** Phase 1 (contract + rules). The contract (`pow_ml.schemas`, `pow_ml.interface`, `pow_ml.events`) and `RulesPredictor` are implemented. No learned models exist yet; `RulesPredictor` is the only predictor and reports `source="rules"` everywhere.

No external AI APIs are used anywhere in this package.

## Install

```bash
uv sync --extra dev          # core + tests
uv sync --extra serve        # + models (torch, lightgbm, ...), later phases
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

See `CONTRIBUTING.md`, `CHANGELOG.md` and `docs/BRIEF.md`.

## License

MIT, see `LICENSE`.
