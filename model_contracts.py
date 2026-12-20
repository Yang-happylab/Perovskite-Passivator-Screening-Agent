"""Current model-interface contracts shared by training and inference.

The raw quantum cache, Uni-Mol2 target model, and final BO predictor have
different artifacts, but they must agree on one molecular identity and one
quantum descriptor contract.  This module provides metadata-only preflight
checks.  It never loads model weights, trains a model, or starts quantum work.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .paths import NATIVE_QUANTUM, calibration_asset_path, output_version, predictive_model_root, project_path


DATA_CONTRACT_SCHEMA = "pool_bo_data_contract_v1"
PREDICTIVE_MODEL_CONTRACT = "bo_adaptive_pca_m2_q3_v1" if NATIVE_QUANTUM else "bo_adaptive_pca_m2_q2_v2"
UNIMOL2_MODEL_CONTRACT = "unimol2_xtb50_m2_q3_v1" if NATIVE_QUANTUM else "unimol2_xtb53_m2_q2_v1"
UNIMOL2_TARGET_SCHEMA = "quantum_v3" if NATIVE_QUANTUM else "quantum_v2"
UNIMOL2_TARGET_COUNT = 50 if NATIVE_QUANTUM else 53


class ModelContractError(RuntimeError):
    """Raised before a model artifact with an incompatible contract is loaded."""


@dataclass
class ModelContractReport:
    model: str
    requested: str
    status: str
    resolved_path: str = ""
    expected: dict[str, Any] = field(default_factory=dict)
    observed: dict[str, Any] = field(default_factory=dict)
    mismatches: dict[str, dict[str, Any]] = field(default_factory=dict)
    missing_files: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return self.status == "ready"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"ready": self.ready}

    def summary(self) -> str:
        if self.ready:
            return f"{self.model} model interface is ready: {self.resolved_path}"
        parts = [f"{self.model} model interface status={self.status}"]
        if self.resolved_path:
            parts.append(f"path={self.resolved_path}")
        if self.mismatches:
            parts.append(f"contract_mismatches={json.dumps(self.mismatches, sort_keys=True)}")
        if self.missing_files:
            parts.append(f"missing_files={self.missing_files}")
        if self.notes:
            parts.append("notes=" + "; ".join(self.notes))
        return "; ".join(parts)


def active_data_contract() -> dict[str, str]:
    """Return the sole active molecular and raw-quantum data contract."""
    from .generation.molecule_identity import IDENTITY_CONTRACT, IDENTITY_VERSION
    from .generation.quantum_cache import current_quantum_signature
    from .quantum.fragment_descriptors import FRAGMENT_DESCRIPTOR_SCHEMA

    return {
        "data_contract_schema": DATA_CONTRACT_SCHEMA,
        "identity_version": IDENTITY_VERSION,
        "identity_contract": IDENTITY_CONTRACT,
        "quantum_signature": current_quantum_signature(),
        "fragment_descriptor_schema": FRAGMENT_DESCRIPTOR_SCHEMA,
    }


def _calibration_paths(cfg: Any) -> tuple[tuple[str, Path], ...]:
    primary = getattr(cfg, "XTB_CALIBRATION_PATH", "") or str(
        calibration_asset_path("xtb_calibration.pkl")
    )
    primary_path = Path(primary)
    if not primary_path.is_absolute():
        primary_path = project_path(str(primary_path))
    return (
        ("primary", primary_path.resolve()),
        ("extended", calibration_asset_path("calibration_extended.pkl").resolve()),
    )


def active_calibration_signature(cfg: Any | None = None) -> str:
    """Hash the exact read-time DFT-correction assets used by BO features."""
    if cfg is None:
        from .config import Config
        cfg = Config()
    digest = hashlib.sha256()
    enabled = bool(getattr(cfg, "USE_XTB_CALIBRATION", False))
    digest.update(f"enabled={int(enabled)}".encode("ascii"))
    if enabled:
        for slot, path in _calibration_paths(cfg):
            digest.update(slot.encode("ascii"))
            if path.is_file():
                digest.update(b"present\0")
                digest.update(path.read_bytes())
            else:
                digest.update(b"missing\0")
    return "cal1_" + digest.hexdigest()[:24]


def expected_predictive_contract(cfg: Any | None = None) -> dict[str, Any]:
    if cfg is None:
        from .config import Config
        cfg = Config()
    from .core.pca_ensemble import ACTIVE_FEATURE_CONTRACT
    from .calibration.contracts import DFT_ATOM_MAPPING_CONTRACT

    return {
        "model_contract": PREDICTIVE_MODEL_CONTRACT,
        **active_data_contract(),
        "calibration_signature": active_calibration_signature(cfg),
        "calibration_atom_mapping_contract": DFT_ATOM_MAPPING_CONTRACT,
        "feature_contract": ACTIVE_FEATURE_CONTRACT,
        "targets": list(cfg.OBJ_COLS),
        "target_keys": list(cfg.TARGET_KEYS),
    }


def _manifest_mismatches(
    manifest: dict[str, Any],
    expected: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    return {
        key: {"observed": manifest.get(key), "expected": value}
        for key, value in expected.items()
        if manifest.get(key) != value
    }


def final_oof_gate_evidence(oof_path: str | Path, target_key: str, cfg: Any) -> dict[str, Any]:
    """Recompute the deployment gate from the exact saved OOF table, without weights."""
    import numpy as np
    import pandas as pd
    from scipy.stats import spearmanr
    from sklearn.metrics import r2_score

    path = Path(oof_path)
    thresholds = {
        "r2": float(getattr(cfg, "DEPLOYMENT_MIN_R2", 0.03)),
        "spearman": float(getattr(cfg, "DEPLOYMENT_MIN_SPEARMAN", 0.20)),
        "std_ratio": float(getattr(cfg, "DEPLOYMENT_MIN_STD_RATIO", 0.25)),
    }
    frame = pd.read_csv(path)
    metrics = {key: None for key in thresholds}
    failures = []
    if not {"target", "oof_prediction"}.issubset(frame.columns):
        failures.append("missing_oof_columns")
    else:
        y = pd.to_numeric(frame["target"], errors="coerce").to_numpy(dtype=float)
        pred = pd.to_numeric(frame["oof_prediction"], errors="coerce").to_numpy(dtype=float)
        if len(y) < 3 or not np.isfinite(y).all() or not np.isfinite(pred).all():
            failures.append("invalid_or_nonfinite_oof")
        elif np.ptp(y) <= 0 or np.ptp(pred) <= 0:
            failures.append("constant_oof_target_or_prediction")
        else:
            metrics = {"r2": float(r2_score(y, pred)),
                       "spearman": float(spearmanr(y, pred).statistic),
                       "std_ratio": float(np.std(pred, ddof=1) / np.std(y, ddof=1))}
            failures.extend(key for key, value in metrics.items()
                            if not np.isfinite(value) or value < thresholds[key])
    return {"schema": "final_outer_oof_gate_v1", "target_key": str(target_key),
            "status": "failed" if failures else "passed", "n_rows": len(frame),
            "source": "selected_model_oof.csv:oof_prediction",
            "oof_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "metrics": metrics, "thresholds": thresholds, "failed_checks": failures}


def validate_final_oof_gate(target_dir: str | Path, target_key: str, cfg: Any) -> dict[str, Any]:
    """Reject stale, altered or numerically failing evidence before model unpickling."""
    directory = Path(target_dir)
    saved = json.loads((directory / "final_oof_gate.json").read_text(encoding="utf-8"))
    actual = final_oof_gate_evidence(directory / "selected_model_oof.csv", target_key, cfg)
    if actual["status"] != "passed":
        raise ModelContractError(f"Final OOF gate failed for {target_key}: {actual['failed_checks']}")
    if not isinstance(saved, dict) or any(saved.get(key) != value for key, value in actual.items()):
        raise ModelContractError(f"Final OOF evidence differs from saved table for {target_key}")
    return actual


def inspect_predictive_model_dir(
    model_dir: str | Path,
    cfg: Any | None = None,
    *,
    requested: str | None = None,
) -> ModelContractReport:
    """Inspect one BO model directory without unpickling any artifact."""
    path = Path(model_dir).resolve()
    expected = expected_predictive_contract(cfg)
    report = ModelContractReport(
        model="predictive_bo",
        requested=requested or str(model_dir),
        status="missing",
        resolved_path=str(path),
        expected=expected,
    )
    if not path.is_dir():
        report.notes.append("model directory does not exist")
        return report

    manifest_path = path / "model_manifest.json"
    if not manifest_path.is_file():
        report.status = "incompatible"
        report.missing_files.append("model_manifest.json")
        return report
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        report.status = "incompatible"
        report.notes.append(f"model_manifest.json is unreadable: {error}")
        return report
    if not isinstance(manifest, dict):
        report.status = "incompatible"
        report.notes.append("model_manifest.json must contain one JSON object")
        return report

    from .core.pca_ensemble import SUPPORTED_FEATURE_CONTRACTS
    if manifest.get("feature_contract") in SUPPORTED_FEATURE_CONTRACTS:
        expected["feature_contract"] = manifest["feature_contract"]
    report.observed = {key: manifest.get(key) for key in expected}
    report.mismatches = _manifest_mismatches(manifest, expected)
    required = [
        "progress.json",
        "pca_preprocessor.pkl",
        "uncertainty/residual_floor.json",
        "uncertainty/ad_scorers.pkl",
        "uncertainty/ad_feature_spaces.json",
    ]
    for target_key in expected["target_keys"]:
        required.extend([
            f"{target_key}/model.pkl",
            f"{target_key}/selected_model_oof.csv",
            f"{target_key}/final_oof_gate.json",
        ])
    report.missing_files = [name for name in required if not (path / name).is_file()]
    if cfg is None:
        from .config import Config
        cfg = Config()
    for target_key in expected["target_keys"]:
        if all((path / target_key / name).is_file() for name in ("final_oof_gate.json", "selected_model_oof.csv")):
            try:
                validate_final_oof_gate(path / target_key, target_key, cfg)
            except (OSError, ValueError, TypeError, KeyError, ModelContractError) as error:
                report.notes.append(str(error))
    progress_path = path / "progress.json"
    if progress_path.is_file():
        try:
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            report.notes.append(f"progress.json is unreadable: {error}")
        else:
            if not (
                isinstance(progress, dict)
                and progress.get("status") == "complete"
                and progress.get("model_ready") is True
            ):
                report.notes.append(
                    "progress.json does not declare status=complete and model_ready=true"
                )
    report.status = "ready" if not report.mismatches and not report.missing_files else "incompatible"
    if report.notes:
        report.status = "incompatible"
    if report.status == "incompatible":
        report.notes.append("retrain the BO model under the current contract")
    return report


def inspect_predictive_model(
    requested: str | Path,
    cfg: Any | None = None,
) -> ModelContractReport:
    """Inspect an explicit BO directory or the explicit token ``latest``.

    Arbitrary missing paths and historical ``train_xxx`` placeholders are not
    aliases.  The ``latest`` token selects the newest current-contract model
    and skips incompatible historical directories.
    """
    requested_text = str(requested)
    if requested_text == "latest":
        candidates = sorted(
            (
                path for path in predictive_model_root().iterdir()
                if path.is_dir() and path.name.startswith("train_")
            ) if predictive_model_root().is_dir() else (),
            key=lambda path: (output_version(path), path.name),
            reverse=True,
        )
        rejected: list[str] = []
        for candidate in candidates:
            report = inspect_predictive_model_dir(
                candidate, cfg, requested=requested_text,
            )
            if report.ready:
                return report
            rejected.append(f"{candidate.name}:{report.status}")
        return ModelContractReport(
            model="predictive_bo",
            requested=requested_text,
            status="incompatible" if rejected else "missing",
            expected=expected_predictive_contract(cfg),
            notes=[
                "no current-contract predictive model is available",
                "candidates=" + (",".join(rejected) if rejected else "none"),
            ],
        )

    path = Path(requested_text)
    if not path.is_absolute():
        path = project_path(requested_text)
    return inspect_predictive_model_dir(path, cfg, requested=requested_text)


def resolve_predictive_model_dir(
    requested: str | Path,
    cfg: Any | None = None,
) -> tuple[Path, ModelContractReport]:
    report = inspect_predictive_model(requested, cfg)
    if not report.ready:
        raise ModelContractError(report.summary())
    return Path(report.resolved_path).resolve(), report
