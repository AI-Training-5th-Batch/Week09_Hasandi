"""A minimal model registry on disk: every run is recorded, only gated models go live.

models/
  registry.json          index of all versions and which one is in production
  v1/model.joblib        the fitted model
  v1/card.json           metrics, params, data hash, code version, gate result
"""
import datetime as dt  # noqa: F401  (you will need it for TODO 5a)
import hashlib
import json
import os
import subprocess

import joblib


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _index_path(root):
    return os.path.join(root, "registry.json")


def load_index(root):
    p = _index_path(root)
    if not os.path.exists(p):
        return {"production": None, "versions": []}
    with open(p) as f:
        return json.load(f)


def _save_index(root, idx):
    os.makedirs(root, exist_ok=True)
    with open(_index_path(root), "w") as f:
        json.dump(idx, f, indent=2)


def register(root, model, card, promote):
    """Save a model and its card. Promote only if approved."""

    # STEP 1: Load the existing registry index
    idx = load_index(root)

    # STEP 2: Generate the next model version
    version = f"v{len(idx['versions']) + 1}"

    # STEP 3: Determine the model stage
    stage = "production" if promote else "rejected"

    # STEP 4: Create the model version folder
    folder = os.path.join(root, version)
    os.makedirs(folder, exist_ok=True)

    # STEP 5: Save the trained model
    joblib.dump(model, os.path.join(folder, "model.joblib"))

    # STEP 6: Add version, stage and UTC timestamp to the card
    card = dict(card)
    card["version"] = version
    card["stage"] = stage
    card["timestamp"] = dt.datetime.now(dt.timezone.utc).isoformat()

    # STEP 7: Save the model card
    with open(os.path.join(folder, "card.json"), "w") as f:
        json.dump(card, f, indent=2)

    # STEP 8: Promote the model if it passed the quality gate
    if promote:

        # Archive the previous production model
        for entry in idx["versions"]:
            if entry["version"] == idx["production"]:
                entry["stage"] = "archived"

        # Update the production pointer
        idx["production"] = version

    # STEP 9: Add the new model to the registry index
    idx["versions"].append({
        "version": version,
        "stage": stage,
        "metrics": card["metrics"],
    })

    # STEP 10: Save the updated registry
    _save_index(root, idx)

    return version


def load_production(root):
    """Return (version, model, card) for the model in production."""
    idx = load_index(root)
    if not idx["production"]:
        raise FileNotFoundError("no model in production yet: run the pipeline first")
    folder = os.path.join(root, idx["production"])
    with open(os.path.join(folder, "card.json")) as f:
        card = json.load(f)
    return idx["production"], joblib.load(os.path.join(folder, "model.joblib")), card


def rollback(root, version):
    """Point production at an earlier version. Nothing is deleted."""

    # STEP 1: Load the existing registry index
    idx = load_index(root)

    # STEP 2: Check whether the requested version exists
    versions = [entry["version"] for entry in idx["versions"]]

    if version not in versions:
        raise ValueError(f"unknown version: {version}")

    # STEP 3: Archive the current production model
    for entry in idx["versions"]:
        if entry["version"] == idx["production"]:
            entry["stage"] = "archived"

    # STEP 4: Mark the requested version as production
    for entry in idx["versions"]:
        if entry["version"] == version:
            entry["stage"] = "production"

    # STEP 5: Update the production pointer
    idx["production"] = version

    # STEP 6: Save the updated registry
    _save_index(root, idx)
