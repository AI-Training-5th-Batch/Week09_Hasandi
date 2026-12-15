"""End-to-end: the whole pipeline on three weeks of data, in seconds."""
import json
import os

from failure_risk import pipeline, predict


def test_first_run_promotes_and_writes_a_complete_card(config):
    out = pipeline.run(config)
    assert out["promoted"] and out["version"] == "v1"
    with open(os.path.join(config["registry_dir"], "v1", "card.json")) as f:
        card = json.load(f)
    for key in ["metrics", "baseline", "params", "features", "data_hash", "code_version", "gate_reasons"]:
        assert key in card


def test_runs_are_reproducible(config):
    a = pipeline.run(config)
    b = pipeline.run(config)
    assert a["metrics"] == {k: v for k, v in b["metrics"].items() if k != "recall_at_champion_rate"}


def test_a_worse_recipe_is_rejected_and_production_is_unchanged(config):
    pipeline.run(config)
    worse = {**config, "features": ["age_years"]}          # a model that knows almost nothing
    out = pipeline.run(worse)
    assert not out["promoted"]
    with open(os.path.join(config["registry_dir"], "registry.json")) as f:
        assert json.load(f)["production"] == "v1"


def test_scoring_uses_the_production_model(config, small):
    pipeline.run(config)
    batch = small.drop(columns=["label_fail_7d"]).head(16)
    out = predict.score(batch, config)
    assert out.model_version.eq("v1").all()
    assert out.score.between(0, 1).all()
