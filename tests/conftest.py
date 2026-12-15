import os

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES = ["vibration", "vib_trend_7d", "temp_c", "pressure_bar", "throughput", "age_years"]


@pytest.fixture(scope="session")
def ref():
    return pd.read_csv(os.path.join(ROOT, "data", "reference.csv"), parse_dates=["timestamp"])


@pytest.fixture
def small(ref):
    """Three weeks, all machines: fast enough for an end-to-end run in CI."""
    return ref[ref.week >= -2].reset_index(drop=True)


@pytest.fixture
def config(tmp_path, small):
    path = tmp_path / "small.csv"
    small.to_csv(path, index=False)
    return {
        "data": {"path": str(path), "target": "label_fail_7d", "week_col": "week", "validation_weeks": 1},
        "features": FEATURES,
        "model": {"n_estimators": 50, "max_depth": 3, "learning_rate": 0.1, "random_state": 10},
        "threshold": 0.3,
        "gate": {"min_recall": 0.3, "min_auc": 0.7, "must_beat_baseline": False,
                 "max_recall_drop_vs_champion": 0.02, "max_auc_drop_vs_champion": 0.01},
        "registry_dir": str(tmp_path / "models"),
    }
