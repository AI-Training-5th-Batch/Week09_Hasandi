import numpy as np
import pandas as pd

from failure_risk.evaluate import gate, metrics, recall_at_alert_rate

RULES = {"min_recall": 0.5, "min_auc": 0.8, "must_beat_baseline": True,
         "max_recall_drop_vs_champion": 0.02, "max_auc_drop_vs_champion": 0.01}


def test_metrics_on_a_known_case():
    y = pd.Series([0, 0, 1, 1])
    m = metrics(y, np.array([0.1, 0.6, 0.4, 0.9]), threshold=0.5)
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["auc"] == 0.75


def test_recall_at_alert_rate_uses_the_top_scores():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    s = np.array([.9, .8, .7, .1, .1, .1, .1, .1, .1, .1])
    assert recall_at_alert_rate(y, s, 0.2) == 0.5     # top 2 alerts catch 1 of 2 failures
    assert recall_at_alert_rate(y, s, 0.3) == 1.0


def good():
    return {"recall": 0.7, "auc": 0.9, "recall_at_baseline_rate": 0.9, "recall_at_champion_rate": 0.7}


def test_a_good_candidate_passes():
    ok, reasons = gate(good(), {"recall": 0.8}, {"recall": 0.7, "auc": 0.9}, RULES)
    assert ok and reasons == []


def test_low_recall_fails():
    ok, reasons = gate({**good(), "recall": 0.4}, {"recall": 0.8}, None, RULES)
    assert not ok and "recall 0.400" in reasons[0]


def test_must_beat_the_handbook_rule_at_equal_workload():
    ok, reasons = gate(good(), {"recall": 0.95}, None, RULES)
    assert not ok and "handbook" in reasons[0]


def test_a_worse_candidate_than_the_champion_fails():
    ok, reasons = gate({**good(), "recall_at_champion_rate": 0.6}, {"recall": 0.8},
                       {"recall": 0.7, "auc": 0.9}, RULES)
    assert not ok and "below the champion" in reasons[0]


def test_every_failed_rule_is_listed():
    bad = {"recall": 0.1, "auc": 0.5, "recall_at_baseline_rate": 0.1, "recall_at_champion_rate": 0.1}
    ok, reasons = gate(bad, {"recall": 0.8}, {"recall": 0.7, "auc": 0.9}, RULES)
    assert not ok and len(reasons) == 5
