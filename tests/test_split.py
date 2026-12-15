import pytest

from failure_risk.split import time_split


def test_validation_comes_strictly_after_training(ref):
    tr, va = time_split(ref, "week", 1)
    assert tr.week.max() < va.week.min()
    assert tr.timestamp.max() < va.timestamp.min()


def test_no_row_is_in_both_sets(ref):
    tr, va = time_split(ref, "week", 2)
    assert len(tr) + len(va) == len(ref)
    assert set(tr.index).isdisjoint(va.index)


def test_split_is_deterministic(ref):
    a, _ = time_split(ref, "week", 1)
    b, _ = time_split(ref, "week", 1)
    assert a.index.equals(b.index)


def test_too_little_data_fails_loudly(ref):
    with pytest.raises(ValueError):
        time_split(ref[ref.week == 0], "week", 1)

# # Temporary test to demonstrate CI failure
# def test_ci_failure_demo():
#     assert False, "Intentional CI failure demonstration"
