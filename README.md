# pow-ml

POW's own AI models: skill measurement, matching, ranking and review scoring.

**Status (v0.8.0):** feature schema 2 (13 ranking features logged with each impression); contract v0.7.0 (rubric on the app's six criteria, 0–100; optional match features and GitHub-derived evidence counts; `session_id` and `surface` on match impressions). `RulesPredictor`, the data layer, `pow-skill` (2PL IRT) and `pow-embed` (base model) are implemented and tested. `pow-skill` and `pow-embed` were evaluated only on synthetic data, so their metrics do not describe POW users; the fine-tuned embedding was not published because it did not show a gain. `pow-rank` (LightGBM LambdaMART) is built and evaluated against the rules on synthetic data only, where it does not beat them; no ranking model is served or published until real pilot data passes Gate B. `pow-score` and the registry are not released.

## Data source

The snapshot extract reads the POW app's Django tables by default (`pow_ml.data.extract.SNAPSHOT_TABLES`):

- `events_event`
- `accounts_engineerprofile`
- `challenges_challenge`
- `challenges_application`
- `submissions_submission`
- `quizzes_quizanswer`

Pass `--tables` to `scripts/extract_snapshot.py` to use other names. The extract is read-only, and it requires `--include-synthetic` until real-only filtering exists.

No external AI APIs are used anywhere in this package.

## Install

```bash
uv sync --extra dev                   # core + tests (no torch/sqlalchemy)
uv sync --extra dev --extra train     # + data layer and pow-skill (torch, sklearn, sqlalchemy)
```

## Serving

```python
from pathlib import Path
from pow_ml.serve import load_all

predictor = load_all(
    {"skill": None, "embed": None, "rank": None, "score": None},
    cache_dir=Path("artifacts"),
)
print(predictor.info())
```

Each component loads on its own and falls back to rules with a logged reason. Synthetic artifacts are never served.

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

Train pow-rank on synthetic data (writes a `synthetic: true` artifact and compares against the rules):

```bash
uv run python scripts/train_rank.py --synthetic-seed 0 --out ./artifacts/pow-rank
```

Train pow-skill on synthetic data (writes a `synthetic: true` artifact):

```bash
uv run python scripts/train_skill.py --synthetic-seed 0 --out ./artifacts/pow-skill
```

See `CONTRIBUTING.md`, `CHANGELOG.md` and `docs/BRIEF.md`.

## License

MIT, see `LICENSE`.
