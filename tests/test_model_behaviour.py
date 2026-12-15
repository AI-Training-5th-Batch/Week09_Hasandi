"""Behaviour tests: things the model must do whatever its metrics say."""
import pytest

from failure_risk.train import fit

FEATURES = ["vibration", "vib_trend_7d", "temp_c", "pressure_bar", "throughput", "age_years"]
PARAMS = {"n_estimators": 50, "max_depth": 3, "learning_rate": 0.1, "random_state": 10}


@pytest.fixture(scope="module")
def model(ref):
    return fit(ref, FEATURES, "label_fail_7d", PARAMS)


def test_higher_vibration_never_lowers_risk_much(model, ref):
    row = ref[FEATURES].iloc[[0]].copy()
    scores = []
    for v in [2.5, 3.5, 4.5, 5.5]:
        row["vibration"] = v
        scores.append(model.predict_proba(row)[0, 1])
    assert scores[-1] > scores[0]
    assert all(b >= a - 0.02 for a, b in zip(scores, scores[1:], strict=False))


def test_missing_pressure_is_handled(model, ref):
    row = ref[FEATURES].iloc[[0]].copy()
    row["pressure_bar"] = float("nan")
    assert 0 <= model.predict_proba(row)[0, 1] <= 1
