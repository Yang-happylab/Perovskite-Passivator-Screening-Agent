"""Bind dataset-dependent model operations to their original input snapshots."""

import hashlib
import json
from pathlib import Path

from ..paths import project_path, strength_stability_bridge_state_path


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_device_source(state):
    """Bind labels to the selected measurement file when supplied."""
    raw = state.get("device_data")
    recorded = state.get("device_data_sha256")
    if raw and recorded and _digest(project_path(raw)) != recorded:
        raise ValueError("Device measurements changed. Rebuild the bridge for this experiment.")


def current_context(cfg):
    csv_path = project_path(cfg.CSV_PATH)
    explicit = getattr(cfg, "TARGET_STATE_PATH", None)
    state_path = project_path(explicit) if explicit else strength_stability_bridge_state_path()
    state = json.loads(state_path.read_text(encoding="utf-8"))
    validate_device_source(state)
    target = project_path(state["target_asset"])
    csv_hash = _digest(csv_path)
    if state.get("training_data_sha256") != csv_hash:
        raise ValueError("Target state does not match the training CSV")
    return {
        "schema_version": "training_context_v1",
        "training_data_sha256": csv_hash,
        "target_state_sha256": _digest(state_path),
        "target_asset_sha256": _digest(target),
    }


def save_training_context(model_dir, cfg):
    path = Path(model_dir) / "training_context.json"
    with path.open("x", encoding="utf-8") as handle:
        json.dump(current_context(cfg), handle, indent=2)
        handle.write("\n")


def validate_training_context(model_dir, cfg):
    path = Path(model_dir) / "training_context.json"
    if not path.is_file():
        if getattr(cfg, "TARGET_STATE_PATH", None):
            raise ValueError("Explicit target state requires a model with training_context.json")
        return
    expected = json.loads(path.read_text(encoding="utf-8"))
    if expected != current_context(cfg):
        raise ValueError("Model input context differs; use its original --csv and --target-state")
