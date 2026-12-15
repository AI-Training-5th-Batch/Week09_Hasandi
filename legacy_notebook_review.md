# Step 1 – Legacy Notebook Review

## Production-Related Problems and Proposed Solutions

| No. | Problem                              | Why it matters                        | Proposed solution                    |
| --- | ------------------------------------ | ------------------------------------- | ------------------------------------ |
| 1   | Hardcoded desktop path               | Cannot run on other computers         | `config.yaml`                        |
| 2   | No data validation                   | Invalid data can reach training       | `data.py`                            |
| 3   | Mean imputation before splitting     | Causes data leakage                   | Imputer fitted only on training data |
| 4   | Random train-test split              | Mixes future and historical readings  | `split.py`                           |
| 5   | Accuracy as the main metric          | Misleading for imbalanced data        | Recall, precision and AUC            |
| 6   | Inconsistent decision threshold      | Does not follow business requirements | Configurable threshold               |
| 7   | No random_state                      | Results are not reproducible          | Fixed random seed                    |
| 8   | No baseline comparison               | Cannot prove business improvement     | `evaluate.py`                        |
| 9   | Overwriting saved models             | No version history or rollback        | `registry.py`                        |
| 10  | Notebook cells executed out of order | Results cannot be reliably reproduced | `pipeline.py`                        |

## Conclusion

The legacy notebook is not suitable for production because
it lacks reproducibility, data validation, reliable evaluation,
and model version management. These issues will be addressed
through a structured and automated ML pipeline.
