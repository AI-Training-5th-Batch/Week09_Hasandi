"""The whole pipeline, one command:

    python -m failure_risk.pipeline --config config.yaml

load -> validate -> split -> train -> evaluate -> gate -> refit -> register
Exit code 0 if the candidate was promoted, 1 if the gate rejected it, 2 if the data was bad.
"""
import argparse
import json
import logging
import sys

import yaml

from failure_risk import data, evaluate, registry, split, train  # noqa: F401  (you will need them for TODO 6)

log = logging.getLogger("pipeline")


def run(config):

    # STEP 1: Read settings from the configuration
    data_config = config["data"]
    data_path = data_config["path"]
    target = data_config["target"]
    features = config["features"]
    params = config["model"]
    threshold = config["threshold"]
    root = config["registry_dir"]

    # STEP 2: Load and validate the dataset
    log.info("Loading data from %s", data_path)
    df = data.load(data_path)

    log.info("Validating data")
    data.validate(df)

    # STEP 3: Split the dataset chronologically
    log.info("Splitting data by time")

    train_df, val_df = split.time_split(
        df,
        week_col=data_config["week_col"],
        validation_weeks=data_config["validation_weeks"]
    )

    log.info(
        "Training rows: %s, Validation rows: %s",
        len(train_df), len(val_df)
    )

    # STEP 4: Train the candidate model
    log.info("Training candidate model")

    model = train.fit(
        train_df, features, target, params
    )

    # STEP 5: Evaluate the candidate on unseen data
    log.info("Evaluating candidate model")

    y_true = val_df[target]

    score = model.predict_proba(
        val_df[features]
    )[:, 1]

    candidate = evaluate.metrics(
        y_true, score, threshold
    )

    # Evaluate the existing handbook rule
    baseline = evaluate.baseline_metrics(
        val_df, target
    )

    # Compare the candidate at the handbook's alert rate
    candidate["recall_at_baseline_rate"] = (
        evaluate.recall_at_alert_rate(
            y_true,
            score,
            baseline["alert_rate"]
        )
    )

    # STEP 6: Check whether a champion already exists
    champion = None
    champion_before = None

    idx = registry.load_index(root)

    if idx["production"] is not None:

        log.info("Retraining champion recipe")

        champion_before, _, champion_card = (
            registry.load_production(root)
        )

        champion_features = champion_card["features"]
        champion_params = champion_card["params"]
        champion_threshold = champion_card["threshold"]

        # Retrain using only the same training weeks
        champion_model = train.fit(
            train_df,
            champion_features,
            target,
            champion_params
        )

        # Evaluate champion on the same held-out week
        champion_score = champion_model.predict_proba(
            val_df[champion_features]
        )[:, 1]

        champion = evaluate.metrics(
            y_true,
            champion_score,
            champion_threshold
        )

        # Compare candidate and champion at equal workload
        candidate["recall_at_champion_rate"] = (
            evaluate.recall_at_alert_rate(
                y_true,
                score,
                champion["alert_rate"]
            )
        )

    # STEP 7: Apply the quality gate
    log.info("Applying quality gate")

    passed, reasons = evaluate.gate(
        candidate,
        baseline,
        champion,
        config["gate"]
    )

    # STEP 8: Refit on all data only if the gate passes
    if passed:
        log.info("Gate passed. Refitting on all data")

        model = train.fit(
            df, features, target, params
        )

    else:
        log.warning("Gate rejected the candidate")

    # STEP 9: Create the model card
    card = {
        "metrics": candidate,
        "baseline": baseline,
        "champion_before": champion_before,
        "gate_passed": passed,
        "gate_reasons": reasons,
        "params": params,
        "features": features,
        "threshold": threshold,
        "data_path": data_path,
        "data_hash": registry.file_hash(data_path),
        "rows": {
            "total": len(df),
            "train": len(train_df),
            "validation": len(val_df)
        },
        "code_version": registry.git_commit()
    }

    # STEP 10: Register the model
    log.info("Registering model")

    version = registry.register(
        root,
        model,
        card,
        promote=passed
    )

    log.info("Registered model version: %s", version)

    # STEP 11: Return the pipeline results
    return {
        "version": version,
        "promoted": passed,
        "reasons": reasons,
        "metrics": candidate,
        "baseline": baseline
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    with open(args.config) as f:
        config = yaml.safe_load(f)
    try:
        result = run(config)
    except data.DataValidationError as e:
        log.error(str(e))
        return 2
    print(json.dumps(result, indent=2))
    if not result["promoted"]:
        log.error("gate rejected the candidate: %s", "; ".join(result["reasons"]))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
