import pytest
from sklearn.dummy import DummyClassifier

from failure_risk import registry


def card(recall):
    return {"metrics": {"recall": recall, "auc": 0.9}, "features": ["vibration"], "threshold": 0.3, "params": {}}


def test_versions_increase_and_only_promoted_models_go_live(tmp_path):
    root = str(tmp_path)
    m = DummyClassifier()
    assert registry.register(root, m, card(0.6), promote=True) == "v1"
    assert registry.register(root, m, card(0.4), promote=False) == "v2"
    idx = registry.load_index(root)
    assert idx["production"] == "v1"
    assert [v["stage"] for v in idx["versions"]] == ["production", "rejected"]


def test_promotion_archives_the_old_champion(tmp_path):
    root = str(tmp_path)
    registry.register(root, DummyClassifier(), card(0.6), promote=True)
    registry.register(root, DummyClassifier(), card(0.7), promote=True)
    idx = registry.load_index(root)
    assert idx["production"] == "v2"
    assert idx["versions"][0]["stage"] == "archived"


def test_rollback_points_production_at_an_earlier_version(tmp_path):
    root = str(tmp_path)
    registry.register(root, DummyClassifier(), card(0.6), promote=True)
    registry.register(root, DummyClassifier(), card(0.7), promote=True)
    registry.rollback(root, "v1")
    assert registry.load_index(root)["production"] == "v1"
    with pytest.raises(ValueError):
        registry.rollback(root, "v9")


def test_loading_with_no_production_model_fails_clearly(tmp_path):
    with pytest.raises(FileNotFoundError, match="run the pipeline first"):
        registry.load_production(str(tmp_path))
