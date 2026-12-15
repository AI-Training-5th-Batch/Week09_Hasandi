# Failure-Risk Pipeline: CI/CD Design Note

_Week 9 – Production ML Pipelines & CI/CD: From a Notebook to a System_

## What changed

The original model was implemented in `model_dev_FINAL_v3.ipynb`, with hard-coded paths, random data splitting, insufficient evaluation metrics, no fixed random seed and overwritten model artifacts.

The notebook was transformed into a modular, reproducible ML pipeline that can be executed using a single command:

`python -m failure_risk.pipeline --config config.yaml`

**Workflow:** Load → Validate → Time Split → Train → Evaluate → Gate → Refit → Register

## Design decisions

| Decision                             | Rationale                                                                                          |
| ------------------------------------ | -------------------------------------------------------------------------------------------------- |
| External YAML configuration          | Makes features, parameters, thresholds and gate rules configurable and version-controlled.         |
| Data validation                      | Prevents invalid or incomplete data from reaching training and inference.                          |
| Chronological data splitting         | Prevents future data leakage by holding out the final week.                                        |
| Imputation inside the model pipeline | Ensures consistent preprocessing during training and inference.                                    |
| Evaluation at equal alert rates      | Enables fair model comparison under the same maintenance workload.                                 |
| Retraining the champion's recipe     | Prevents unfair evaluation using a production model that has already seen the validation data.     |
| Refit after gate approval            | Uses all available data for production only after successful validation.                           |
| Model versioning and registration    | Preserves accepted and rejected models with metrics, data hashes and Git commits for traceability. |

## Results

The dataset contained 9,408 readings, with 8,064 training records and 1,344 validation records, including 65 failure cases.

| Metric                        | Model v1 | Handbook rule |
| ----------------------------- | -------: | ------------: |
| Recall                        |   0.6154 |        0.8615 |
| Precision                     |   0.4706 |        0.3314 |
| Alert rate                    |    6.32% |        12.57% |
| AUC                           |   0.9513 |             — |
| Recall at handbook alert rate |   0.8769 |        0.8615 |

At its configured threshold of 0.30, the model reduced the alert workload by approximately 49.7%. At equal workload, it achieved higher recall than the handbook rule. Model v1 passed the quality gate and was promoted to production.

## The gate at work

An experimental model, v2, was trained after removing the temperature and vibration-trend features to reduce sensor costs.

Although its recall increased to 0.7231 at its own threshold, its alert rate also increased to 8.71%. At the champion's alert rate, recall decreased to 0.5538 compared with 0.6154 for v1.

The recall reduction of 0.0616 exceeded the permitted limit of 0.02. Therefore, v2 was rejected and registered for traceability, while v1 remained in production.

## Batch scoring and data validation

| Dataset                    | Result                                                                           |
| -------------------------- | -------------------------------------------------------------------------------- |
| `batch_ok.csv`             | Successfully scored 48 records using v1 and generated 3 alerts.                  |
| `batch_fahrenheit.csv`     | Rejected temperature values outside the permitted range of 20–95°C. Exit code 2. |
| `batch_missing_column.csv` | Rejected due to the missing `throughput` column. Exit code 2.                    |

These results demonstrate that data validation protects both model training and production inference.

## CI/CD

GitHub Actions automatically performs Ruff linting and executes all 29 unit tests on pushes and pull requests. Training proceeds only when the test job succeeds. Model artifacts are uploaded for inspection and traceability.

| Build | Demonstration                              | Result  |
| ----- | ------------------------------------------ | ------- |
| #1    | Initial pipeline implementation            | Success |
| #2    | Intentional unit test failure              | Failure |
| #3    | Test recovery                              | Success |
| #4    | Experimental model rejection demonstration | Failure |
| #5    | Restored production workflow               | Success |

All 29 local unit tests passed, and Ruff reported no remaining code quality issues.

The registry also supports rollback through `registry.rollback("models", "v1")`, allowing an earlier model version to be restored without deleting model history.

## Limits and next steps

- The validation week contains only 65 failure cases. A single failure changes recall by approximately 1.54 percentage points.
- Rolling validation across multiple weeks would provide stronger evidence for model promotion.
- The local model registry should be migrated to shared storage or MLflow for consistent team-wide model management.
- Production monitoring should be introduced to detect data drift, performance degradation and changes in alert workload.
