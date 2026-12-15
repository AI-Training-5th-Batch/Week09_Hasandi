import numpy as np
import pytest

from failure_risk.data import DataValidationError, validate


def test_reference_data_is_valid(ref):
    validate(ref)


def test_missing_column_is_caught(ref):
    with pytest.raises(DataValidationError, match="missing columns"):
        validate(ref.drop(columns=["throughput"]))


def test_fahrenheit_temperatures_are_caught(ref):
    bad = ref.assign(temp_c=ref.temp_c * 9 / 5 + 32)
    with pytest.raises(DataValidationError, match="temp_c: values outside"):
        validate(bad)


def test_too_many_missing_pressure_values_are_caught(ref):
    bad = ref.copy()
    bad.loc[bad.sample(frac=0.05, random_state=0).index, "pressure_bar"] = np.nan
    with pytest.raises(DataValidationError, match="pressure_bar: 5.0% missing"):
        validate(bad)


def test_a_few_missing_pressure_values_are_allowed(ref):
    ok = ref.copy()
    ok.loc[ok.sample(frac=0.01, random_state=0).index, "pressure_bar"] = np.nan
    validate(ok)


def test_duplicate_rows_are_caught(ref):
    with pytest.raises(DataValidationError, match="duplicate"):
        validate(ref.iloc[list(range(10)) + [0]])


def test_all_problems_are_reported_at_once(ref):
    bad = ref.drop(columns=["throughput"]).assign(temp_c=ref.temp_c + 100)
    with pytest.raises(DataValidationError) as e:
        validate(bad)
    assert len(e.value.problems) == 2


def test_scoring_data_needs_no_label(ref):
    validate(ref.drop(columns=["label_fail_7d"]), require_target=False)
