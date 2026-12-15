# failure-risk-pipeline

Turns the failure-risk notebook into a system: one command takes the readings, checks
them, trains, evaluates against today's handbook rule and the model in production,
and registers the result. Only a model that passes the quality gate goes live.

```
data -> validate -> time split -> train -> evaluate -> gate -> refit -> register
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q                                              # 29 tests: all pass when you are done
python -m failure_risk.pipeline --config config.yaml   # exit 0 = promoted, 1 = rejected, 2 = bad data
python -m failure_risk.predict --input data/incoming/batch_ok.csv --output scored.csv
```

Or `make ci` (lint, test, train) if you have make.

## Layout

| Path | What it does |
|---|---|
| `config.yaml` | Data path, features, model settings, threshold, gate rules |
| `src/failure_risk/data.py` | Schema and validation: bad data stops the run |
| `src/failure_risk/split.py` | Time-based split: the last week is held out |
| `src/failure_risk/train.py` | Model = median imputer + gradient boosting, one object |
| `src/failure_risk/evaluate.py` | Metrics, the handbook baseline, the quality gate |
| `src/failure_risk/registry.py` | Versions, model cards, promotion, rollback |
| `src/failure_risk/pipeline.py` | The steps in order, one command |
| `src/failure_risk/predict.py` | Batch scoring with the production model |
| `tests/` | Data, split, metrics and gate, registry, end to end, model behaviour |
| `.github/workflows/ci.yml` | Lint and test on every push; train only if tests pass |

## The gate

A candidate goes live only if all of these hold on the held-out week:

1. Recall at the 0.30 threshold is at least 0.55, and AUC at least 0.85.
2. At the **same alert rate** as the handbook rule (vibration 4.5 mm/s or more), it catches more failures than the rule.
3. At the **same alert rate** as the production model, its recall is at most 0.02 lower, and its AUC at most 0.01 lower. The production recipe is retrained on the same weeks for this comparison, because the live model has already seen the held-out week.

## Roll back

```python
from failure_risk import registry
registry.rollback("models", "v1")
```
