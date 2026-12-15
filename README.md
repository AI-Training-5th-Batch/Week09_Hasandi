# failure-risk-pipeline

**Week 9 – Production ML Pipelines & CI/CD**

Turns the failure-risk notebook into a reproducible system: one command takes the readings, validates them, trains a model, evaluates it against the handbook rule and the production model, and registers the result. Only a model that passes the quality gate goes live.

```text
data -> validate -> time split -> train -> evaluate -> gate -> refit -> register
```

## Run it

Create and activate the virtual environment on Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

Run the tests and code quality checks:

```bash
pytest -q
ruff check src tests
```

Run the training pipeline:

```bash
python -m failure_risk.pipeline --config config.yaml
```

Run batch scoring:

```bash
python -m failure_risk.predict --input data/incoming/batch_ok.csv --output scored.csv
```

Or `make ci` (lint, test, train) if make is available.

## Layout

| Path                           | What it does                                                               |
| ------------------------------ | -------------------------------------------------------------------------- |
| `config.yaml`                  | Data path, features, model settings, threshold and gate rules              |
| `config_experiment.yaml`       | Experimental configuration with reduced features                           |
| `src/failure_risk/data.py`     | Schema and validation: bad data stops the run                              |
| `src/failure_risk/split.py`    | Time-based split: the last week is held out                                |
| `src/failure_risk/train.py`    | Median imputer and gradient boosting model                                 |
| `src/failure_risk/evaluate.py` | Metrics, handbook baseline and quality gate                                |
| `src/failure_risk/registry.py` | Model versions, cards, promotion and rollback                              |
| `src/failure_risk/pipeline.py` | Executes the complete pipeline                                             |
| `src/failure_risk/predict.py`  | Batch scoring with the production model                                    |
| `tests/`                       | Data, split, metrics, gate, registry, end-to-end and model behaviour tests |
| `.github/workflows/ci.yml`     | Automated linting, testing, training and artifact uploading                |
| `pipeline_design_note.md`      | Design decisions, experimental results and limitations                     |

## The gate

A candidate goes live only if all applicable conditions hold on the held-out week:

1. Recall at the 0.30 threshold is at least 0.55, and AUC is at least 0.85.
2. At the same alert rate as the handbook rule (vibration 4.5 mm/s or more), it catches more failures than the rule.
3. At the same alert rate as the production model, its recall is at most 0.02 lower, and its AUC is at most 0.01 lower.

The production recipe is retrained on the same training weeks to ensure a fair comparison and prevent data leakage.

## Model results

The dataset contains 9,408 readings, with 8,064 training records and 1,344 validation records.

| Metric                        | Model v1 | Handbook rule |
| ----------------------------- | -------: | ------------: |
| Recall                        |   0.6154 |        0.8615 |
| Precision                     |   0.4706 |        0.3314 |
| AUC                           |   0.9513 |             — |
| Alert rate                    |    6.32% |        12.57% |
| Recall at handbook alert rate |   0.8769 |        0.8615 |

Model v1 passed the quality gate and was promoted to production.

## Quality gate experiment

```bash
python -m failure_risk.pipeline --config config_experiment.yaml
```

The experiment removes the temperature and vibration-trend features to reduce sensor costs.

| Metric                        | Champion v1 | Experiment v2 |
| ----------------------------- | ----------: | ------------: |
| Recall                        |      0.6154 |        0.7231 |
| Precision                     |      0.4706 |        0.4017 |
| AUC                           |      0.9513 |        0.9440 |
| Alert rate                    |       6.32% |         8.71% |
| Recall at champion alert rate |      0.6154 |        0.5538 |
| Gate decision                 |    Accepted |      Rejected |

The experimental model was rejected because its recall reduction at equal workload exceeded the permitted limit of 0.02.

Both versions were registered, while v1 remained in production.

## Batch scoring

| Dataset                    | Actual result                                            |
| -------------------------- | -------------------------------------------------------- |
| `batch_ok.csv`             | 48 records scored using v1, with 3 alerts                |
| `batch_fahrenheit.csv`     | Rejected: temperature values outside the permitted range |
| `batch_missing_column.csv` | Rejected: missing `throughput` column                    |

Both invalid datasets returned exit code 2.

## Exit codes

| Code | Meaning                            |
| ---- | ---------------------------------- |
| 0    | Successful execution               |
| 1    | Model rejected by the quality gate |
| 2    | Data validation failed             |

## Testing and CI/CD

- All 29 unit tests passed.
- All Ruff code quality checks passed.
- CI runs automatically on pushes and pull requests.
- Training executes only if the test job succeeds.
- Model artifacts are uploaded for traceability.

| CI build | Demonstration |
