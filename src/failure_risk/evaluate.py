"""Metrics, the handbook baseline, and the quality gate."""
import numpy as np  # noqa: F401  (you will need it for TODO 4a)
from sklearn.metrics import precision_score, recall_score, roc_auc_score

INSPECT_LINE = 4.5   # handbook rule: inspect at or above 4.5 mm/s


def metrics(y_true, score, threshold):
    pred = score >= threshold
    return {
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "auc": round(float(roc_auc_score(y_true, score)), 4),
        "alert_rate": round(float(pred.mean()), 4),
        "positive_rate": round(float(y_true.mean()), 4),
        "n": len(y_true),
    }


def baseline_metrics(df, target):
    """What the plant does today without a model: alert when vibration >= 4.5 mm/s."""
    pred = (df["vibration"] >= INSPECT_LINE).astype(int)
    return {
        "precision": round(float(precision_score(df[target], pred, zero_division=0)), 4),
        "recall": round(float(recall_score(df[target], pred, zero_division=0)), 4),
        "alert_rate": round(float(pred.mean()), 4),
    }


def recall_at_alert_rate(y_true, score, alert_rate):

    # STEP 1: Calculate the number of permitted alerts
    k = round(alert_rate * len(score))

    # STEP 2: Handle cases where no alerts are permitted
    if k == 0:
        return 0.0

    # STEP 3: Select the readings with the highest risk scores
    top = np.argsort(-np.asarray(score))[:k]

    # STEP 4: Convert actual labels into a NumPy array
    y = np.asarray(y_true)

    # STEP 5: Calculate recall at the specified alert rate
    return round(float(y[top].sum() / max(1, y.sum())), 4)


def gate(candidate, baseline, champion, rules):
    """Return (passed, reasons). Every failed rule is listed."""

    # Store all reasons for rejecting the candidate
    reasons = []

   # RULE 1: Check minimum recall
    if candidate["recall"] < rules["min_recall"]:
        reasons.append(
           f"recall {candidate['recall']:.3f} is below "
           f"minimum {rules['min_recall']:.3f}"
    )

    # RULE 2: Check minimum AUC
    if candidate["auc"] < rules["min_auc"]:
        reasons.append(
            f"AUC {candidate['auc']} is below "
            f"minimum {rules['min_auc']}"
        )

    # RULE 3: Compare against the handbook rule
    # Both models must be compared at the same alert rate
    if rules["must_beat_baseline"]:
        if candidate["recall_at_baseline_rate"] <= baseline["recall"]:
            reasons.append(
                "candidate does not beat the handbook rule "
                "at equal workload"
            )

    # Compare against the existing production model
    if champion is not None:

        # RULE 4: Check recall degradation at equal alert rates
        recall_drop = round(
            champion["recall"] -
            candidate["recall_at_champion_rate"], 4
        )

        if recall_drop > rules["max_recall_drop_vs_champion"]:
            reasons.append(
                f"at the champion's alert rate, recall is "
                f"{recall_drop:.3f} below the champion "
                f"(limit {rules['max_recall_drop_vs_champion']})"
            )

        # RULE 5: Check AUC degradation
        auc_drop = round(
            champion["auc"] - candidate["auc"], 4
        )

        if auc_drop > rules["max_auc_drop_vs_champion"]:
            reasons.append(
                f"AUC is {auc_drop:.3f} below the champion "
                f"(limit {rules['max_auc_drop_vs_champion']})"
            )

    # Accept the candidate only if every applicable rule passes
    return len(reasons) == 0, reasons
