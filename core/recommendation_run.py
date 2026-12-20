"""Current recommendation-run manifest contract.

A run is complete only after prediction, recommendation, provenance, and plot
generation have finished and an atomic ``run_manifest.json`` has been written.
Viewers reject directories produced by an older identity, quantum, or BO model
contract instead of guessing from filenames.
"""

from __future__ import annotations

import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..generation.molecule_identity import IDENTITY_CONTRACT, IDENTITY_VERSION
from ..generation.quantum_cache import current_quantum_signature
from ..model_contracts import PREDICTIVE_MODEL_CONTRACT


RECOMMENDATION_RUN_SCHEMA = "recommendation_run_m2_q2_untested_quota_v6"
RECOMMENDATION_RUN_MANIFEST = "run_manifest.json"
DEFAULT_RECOMMENDATION_QUOTA_PER_LIBRARY = 20
PAIRED_POLICY = "commercial_virtual_paired_refit_v1"
PARETO_POLICY = "commercial_virtual_50_50_untested_quota_v2"
REQUIRED_RECOMMENDATION_FILES = (
    "candidate_predictions_raw.csv",
    "prediction_diversity_audit.json",
    "candidate_recommendations.csv",
    "candidate_recommendation_reserve.csv",
    "recommendation_selection_summary.json",
)


class RecommendationRunError(RuntimeError):
    """Raised when a recommendation output is absent or contract-incompatible."""


def _csv_row_count(path: Path) -> int:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        return sum(1 for _ in reader)


def write_completed_recommendation_run(
    run_dir: str | Path,
    *,
    model_dir: str | Path,
    model_manifest: dict[str, Any],
    candidate_rows: int,
    recommendation_rows: int,
) -> Path:
    """Atomically mark one fully generated recommendation run as complete."""

    directory = Path(run_dir).resolve()
    missing = [name for name in REQUIRED_RECOMMENDATION_FILES if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "Cannot complete recommendation run; missing files: " + ", ".join(missing)
        )
    observed_model_contract = str(model_manifest.get("model_contract", ""))
    if observed_model_contract != PREDICTIVE_MODEL_CONTRACT:
        raise RecommendationRunError(
            "Cannot complete recommendation run with an incompatible BO model: "
            f"{observed_model_contract or '<missing>'}"
        )
    feature_contract = str(model_manifest.get("feature_contract", "")).strip()
    from .pca_ensemble import SUPPORTED_FEATURE_CONTRACTS
    if feature_contract not in SUPPORTED_FEATURE_CONTRACTS:
        raise RecommendationRunError(
            "Cannot complete recommendation run with an incompatible feature_contract"
        )
    payload = {
        "schema_version": RECOMMENDATION_RUN_SCHEMA,
        "status": "complete",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "identity_version": IDENTITY_VERSION,
        "identity_contract": IDENTITY_CONTRACT,
        "quantum_signature": current_quantum_signature(),
        "model_contract": PREDICTIVE_MODEL_CONTRACT,
        "feature_contract": feature_contract,
        "model_dir": Path(model_dir).name,
        "candidate_rows": int(candidate_rows),
        "recommendation_rows": int(recommendation_rows),
        "required_files": list(REQUIRED_RECOMMENDATION_FILES),
    }
    destination = directory / RECOMMENDATION_RUN_MANIFEST
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, destination)
    return destination


def validate_recommendation_run(run_dir: str | Path) -> dict[str, Any]:
    """Return a run manifest after validating its contract and required files."""

    directory = Path(run_dir).resolve()
    manifest_path = directory / RECOMMENDATION_RUN_MANIFEST
    if not manifest_path.is_file():
        raise RecommendationRunError(f"Recommendation run manifest is missing: {manifest_path}")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RecommendationRunError(
            f"Recommendation run manifest is unreadable: {manifest_path}"
        ) from exc
    expected = {
        "schema_version": RECOMMENDATION_RUN_SCHEMA,
        "status": "complete",
        "identity_version": IDENTITY_VERSION,
        "identity_contract": IDENTITY_CONTRACT,
        "quantum_signature": current_quantum_signature(),
        "model_contract": PREDICTIVE_MODEL_CONTRACT,
    }
    mismatches = {
        key: {"expected": value, "observed": payload.get(key)}
        for key, value in expected.items()
        if payload.get(key) != value
    }
    if mismatches:
        raise RecommendationRunError(
            "Recommendation run contract mismatch: "
            + json.dumps(mismatches, ensure_ascii=False, sort_keys=True)
        )
    from .pca_ensemble import SUPPORTED_FEATURE_CONTRACTS
    if payload.get("feature_contract") not in SUPPORTED_FEATURE_CONTRACTS:
        raise RecommendationRunError(
            "Recommendation run manifest has an incompatible feature_contract"
        )
    missing = [name for name in REQUIRED_RECOMMENDATION_FILES if not (directory / name).is_file()]
    if missing:
        raise RecommendationRunError(
            "Recommendation run is incomplete; missing files: " + ", ".join(missing)
        )
    observed_counts = {
        "candidate_rows": _csv_row_count(directory / "candidate_predictions_raw.csv"),
        "recommendation_rows": _csv_row_count(directory / "candidate_recommendations.csv"),
    }
    for key, observed in observed_counts.items():
        try:
            recorded = int(payload.get(key, -1))
        except (TypeError, ValueError):
            recorded = -1
        if recorded != observed:
            raise RecommendationRunError(
                f"Recommendation run row-count mismatch for {key}: "
                f"manifest={recorded}, csv={observed}"
            )
    return payload
