"""Batch scoring with the production model. This is what Week 10 monitors.

    python -m failure_risk.predict --input data/incoming/batch.csv --output scored.csv
"""
import argparse
import sys

import yaml

from failure_risk import data, registry


def score(df, config):
    data.validate(df, require_target=False)
    version, model, card = registry.load_production(config["registry_dir"])
    out = df.copy()
    out["score"] = model.predict_proba(df[card["features"]])[:, 1].round(4)   # the model's own features
    out["alert"] = (out["score"] >= card["threshold"]).astype(int)
    out["model_version"] = version
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    with open(a.config) as f:
        config = yaml.safe_load(f)
    try:
        out = score(data.load(a.input), config)
    except data.DataValidationError as e:
        print(e, file=sys.stderr)
        return 2
    out.to_csv(a.output, index=False)
    print(f"scored {len(out)} rows with {out.model_version.iloc[0]}: {int(out.alert.sum())} alerts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
