# -*- coding: utf-8 -*-
"""
Read-only typed contracts for the Uni-Mol2 quantum-property predictor.

All dataclasses are lightweight, import-safe, and do not depend on
unimol_tools, PyTorch, xTB, or quantum pipelines.  Numeric fields
use Optional[float] and ndarray default factories so that incomplete
samples can be represented without placeholder sentinels.
"""

from __future__ import annotations

import hashlib, json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

import numpy as np

from ..model_contracts import UNIMOL2_TARGET_COUNT as _REQUIRED_TARGET_COUNT, UNIMOL2_TARGET_SCHEMA
_ACCEPTED_GEOMETRY = "xtb_reference_u1a2_v1"


def _full_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _target_hash(target_names: List[str]) -> str:
    return _full_sha256(
        json.dumps(target_names, sort_keys=True, ensure_ascii=False).encode()
    )


# ---- runtime preflight -------------------------------------------------

class UniMol2Status(str, Enum):
    """Availability state for the standalone Uni-Mol2 runtime."""

    NOT_CHECKED = "not_checked"
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    INCOMPATIBLE = "incompatible"
    CHECKPOINT_MISSING = "checkpoint_missing"


@dataclass
class UniMol2Availability:
    """Import-safe result of probing the package, GPU, and checkpoint."""

    status: UniMol2Status = UniMol2Status.NOT_CHECKED
    backend_id: str = "unimol2"
    package_version: str = ""
    package_installed: bool = False
    import_error: str = ""
    checkpoint_provenance_hash: str = ""
    checkpoint_path_placeholder: str = ""
    checkpoint_format_ok: bool = False
    geometry_pipeline_signature: str = ""
    cation_domain_signature: str = ""
    cation_domain_version: str = ""
    gpu_available: bool = False
    can_inference: bool = False
    can_train: bool = False
    can_finetune_cation: bool = False
    recommended_model_size: str = ""
    notes: str = ""

    def is_available(self) -> bool:
        return self.status == UniMol2Status.AVAILABLE and self.can_inference

    def available_message(self) -> str:
        if self.is_available():
            return (
                f"Uni-Mol2 {self.package_version} is ready "
                f"(backend={self.backend_id}, gpu={self.gpu_available})."
            )
        return self.unavailable_reason()

    def unavailable_reason(self) -> str:
        parts: List[str] = []
        if self.status == UniMol2Status.UNAVAILABLE:
            parts.append(f"Uni-Mol2 ({self.backend_id}) is not installed.")
            if self.import_error:
                parts.append(f"Import error: {self.import_error}")
        elif self.status == UniMol2Status.INCOMPATIBLE:
            parts.append(
                f"Uni-Mol2 ({self.backend_id} v{self.package_version}) is incompatible."
            )
        elif self.status == UniMol2Status.CHECKPOINT_MISSING:
            parts.append("Uni-Mol2 package is installed but no compatible checkpoint found.")
        elif self.status == UniMol2Status.NOT_CHECKED:
            parts.append("Uni-Mol2 preflight has not been run.")
        if not self.gpu_available and self.package_installed:
            parts.append("CUDA GPU not detected.")
        return " ".join(parts) if parts else "Uni-Mol2 status unknown."


# ---- target manifest ---------------------------------------------------

@dataclass
class TargetFieldMeta:
    """Provenance for one target descriptor field."""
    name: str = ""
    category: str = ""            # esp / volume / electronic / reactivity / etc.
    source: str = ""              # cache sub-dict: props / d3d / cal
    unit: str = ""
    n_finite: int = 0
    n_total: int = 0
    robust_scale: float = 1.0
    label_mode: str = "complete"  # complete / masked / sparse_masked


@dataclass
class TargetManifest:
    """Quantum prediction targets, units, label modes and data provenance."""
    schema_version: str = UNIMOL2_TARGET_SCHEMA
    data_contract_schema: str = ""
    identity_version: str = ""
    identity_contract: str = ""
    quantum_signature: str = ""
    fragment_descriptor_schema: str = ""
    signature: str = ""           # SHA-256 of sorted field-names + units
    target_names: List[str] = field(default_factory=list)
    n_targets: int = 0
    fields: List[TargetFieldMeta] = field(default_factory=list)
    excluded_reason: Dict[str, str] = field(default_factory=dict)
    is_provisional: bool = True

    @classmethod
    def build(
        cls,
        field_metas: List[TargetFieldMeta],
        excluded: Dict[str, str] = None,
        *,
        data_contract: Dict[str, str] | None = None,
    ) -> TargetManifest:
        import hashlib, json
        contract = dict(data_contract or {})
        fields = sorted(field_metas, key=lambda f: f.name)
        names = [f.name for f in fields]
        payload = json.dumps({
            "version": UNIMOL2_TARGET_SCHEMA,
            "data_contract": contract,
            "targets": names,
            "label_modes": {f.name: f.label_mode for f in fields},
            "units": {f.name: f.unit for f in fields},
        }, sort_keys=True, ensure_ascii=False)
        sig = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]
        return cls(
            schema_version=UNIMOL2_TARGET_SCHEMA,
            data_contract_schema=contract.get("data_contract_schema", ""),
            identity_version=contract.get("identity_version", ""),
            identity_contract=contract.get("identity_contract", ""),
            quantum_signature=contract.get("quantum_signature", ""),
            fragment_descriptor_schema=contract.get("fragment_descriptor_schema", ""),
            signature=sig,
            target_names=names,
            n_targets=len(names),
            fields=fields,
            excluded_reason=dict(excluded or {}),
            is_provisional=False,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "data_contract_schema": self.data_contract_schema,
            "identity_version": self.identity_version,
            "identity_contract": self.identity_contract,
            "quantum_signature": self.quantum_signature,
            "fragment_descriptor_schema": self.fragment_descriptor_schema,
            "signature": self.signature,
            "target_names": list(self.target_names),
            "n_targets": int(self.n_targets),
            "fields": [
                {
                    "name": item.name,
                    "category": item.category,
                    "source": item.source,
                    "unit": item.unit,
                    "n_finite": int(item.n_finite),
                    "n_total": int(item.n_total),
                    "robust_scale": float(item.robust_scale),
                    "label_mode": item.label_mode,
                }
                for item in self.fields
            ],
            "excluded_reason": dict(self.excluded_reason),
            "is_provisional": bool(self.is_provisional),
        }

    @classmethod
    def from_dict(
        cls,
        value: Dict[str, Any],
        *,
        require_current_contract: bool = True,
    ) -> TargetManifest:
        if not isinstance(value, dict):
            raise ValueError("target manifest must be one JSON object")
        from pool_bo.model_contracts import (
            UNIMOL2_TARGET_SCHEMA,
            active_data_contract,
        )

        if value.get("schema_version") != UNIMOL2_TARGET_SCHEMA:
            raise ValueError(
                "target manifest schema mismatch: "
                f"{value.get('schema_version')} != {UNIMOL2_TARGET_SCHEMA}"
            )
        fields_value = value.get("fields")
        if not isinstance(fields_value, list):
            raise ValueError("target manifest fields must be a list")
        fields = [TargetFieldMeta(**item) for item in fields_value]
        observed_contract = {
            key: value.get(key, "")
            for key in (
                "data_contract_schema",
                "identity_version",
                "identity_contract",
                "quantum_signature",
                "fragment_descriptor_schema",
            )
        }
        expected_contract = active_data_contract() if require_current_contract else observed_contract
        if require_current_contract and observed_contract != expected_contract:
            raise ValueError(
                "target manifest uses a retired data contract: "
                f"observed={observed_contract}, expected={expected_contract}"
            )
        manifest = cls.build(
            fields,
            value.get("excluded_reason", {}),
            data_contract=observed_contract,
        )
        checks = {
            "signature": manifest.signature,
            "target_names": manifest.target_names,
            "n_targets": manifest.n_targets,
            "is_provisional": False,
        }
        mismatches = {
            key: {"observed": value.get(key), "expected": expected}
            for key, expected in checks.items()
            if value.get(key) != expected
        }
        if mismatches:
            raise ValueError(f"target manifest integrity mismatch: {mismatches}")
        return manifest


# ---- target status -----------------------------------------------------

class TargetManifestStatus(str, Enum):
    PROVISIONAL = "provisional"   # not yet derived from real cache
    BUILT = "built"               # derived from current cache
    STALE = "stale"               # cache changed → signature mismatch


# ---- sample record -----------------------------------------------------

@dataclass
class ConformerRecord:
    coords: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    energy: Optional[float] = None
    mmff_optimized: bool = False
    seed: int = 0


@dataclass
class SampleRecord:
    """One fully resolved sample for the predictor dataset."""
    mol_id: str = ""
    canonical_smiles: str = ""
    head_type: int = 0
    charge: int = 1
    atom_symbols: List[str] = field(default_factory=list)
    conformer_records: List[ConformerRecord] = field(default_factory=list)
    scaffold_smiles: str = ""
    source: str = ""


# ---- sample dataset ----------------------------------------------------

@dataclass
class SampleDataset:
    """In-memory dataset of SampleRecords with optional target values.

    target_values: (n_samples, n_targets) float64, NaN-masked
    target_mask:   (n_samples, n_targets) bool, True = present
    sample_ids:    mol_id list in row order
    """
    samples: List[SampleRecord] = field(default_factory=list)
    target_names: List[str] = field(default_factory=list)
    target_values: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    target_mask: np.ndarray = field(default_factory=lambda: np.empty((0, 0), dtype=bool))
    sample_ids: List[str] = field(default_factory=list)


# ---- split manifest ----------------------------------------------------

@dataclass
class SplitManifest:
    """Immutable record of one reproducible train/validation/test split."""
    version: str = "u0.1.0"
    algorithm: str = "legacy_scaffold_shuffle_v1"
    representation_signature: str = ""
    embedding_fingerprint: str = ""
    split_seed: int = 42
    n_total: int = 0
    n_train: int = 0
    n_val: int = 0
    n_test: int = 0
    requested_ratios: Dict[str, float] = field(default_factory=dict)
    achieved_ratios: Dict[str, float] = field(default_factory=dict)
    pca_components: int = 0
    pca_explained_variance_ratio: List[float] = field(default_factory=list)
    requested_n_clusters: int = 0
    n_clusters: int = 0
    cluster_counts: Dict[str, int] = field(default_factory=dict)
    cluster_split_counts: Dict[str, Dict[str, int]] = field(default_factory=dict)
    test_scaffolds: List[str] = field(default_factory=list)
    train_mol_ids: List[str] = field(default_factory=list)
    val_mol_ids: List[str] = field(default_factory=list)
    test_mol_ids: List[str] = field(default_factory=list)
    train_indices: List[int] = field(default_factory=list)
    val_indices: List[int] = field(default_factory=list)
    test_indices: List[int] = field(default_factory=list)
    head_counts: Dict[str, int] = field(default_factory=dict)
    frozen: bool = False
    split_hash: str = ""


# ---- run manifest ------------------------------------------------------

@dataclass
class RunManifest:
    """Full provenance record for a training run."""
    run_id: str = ""
    created: str = ""             # ISO-8601
    target_manifest_signature: str = ""
    dataset_signature: str = ""   # SHA-256 of sorted mol_ids
    split_hash: str = ""
    backbone_id: str = "unimol2-84m"
    backbone_checkpoint_sha256: Optional[str] = None
    geometry_signature: str = ""  # ETKDG/MMFF contract
    config_snapshot: Dict[str, Any] = field(default_factory=dict)
    status: str = "pending"       # pending / running / completed / failed


# ---- checkpoint metadata -----------------------------------------------

@dataclass
class CheckpointMeta:
    """Metadata stored alongside a model checkpoint."""
    epoch: int = 0
    step: int = 0
    best_val_loss: float = float("inf")
    train_loss: float = float("inf")
    val_loss: float = float("inf")
    run_manifest_signature: str = ""
    rng_state: Optional[Any] = None


# ---- JSONL metric record -----------------------------------------------

@dataclass
class MetricRecord:
    """One row in the training-history JSONL file."""
    epoch: int = 0
    step: int = 0
    train_loss: float = float("nan")
    val_loss: float = float("nan")
    per_target_train_mae: Dict[str, float] = field(default_factory=dict)
    per_target_val_mae: Dict[str, float] = field(default_factory=dict)
    per_target_val_spearman: Dict[str, float] = field(default_factory=dict)
    learning_rate: float = float("nan")
    wall_time_s: float = 0.0
    timestamp: str = ""


# ---- evaluation result -------------------------------------------------

@dataclass
class EvaluationResult:
    """Per-sample prediction and aggregate metrics."""
    mol_ids: List[str] = field(default_factory=list)
    y_true: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    y_pred: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    target_names: List[str] = field(default_factory=list)
    per_target_mae: Dict[str, float] = field(default_factory=dict)
    per_target_spearman: Dict[str, float] = field(default_factory=dict)
    overall_mae: float = float("nan")
    overall_spearman: float = float("nan")
    timestamp: str = ""


# ---- dataset summary ----------------------------------------------------

@dataclass
class DatasetSummary:
    n_samples: int = 0
    n_eligible: int = 0
    n_excluded_charge: int = 0
    n_excluded_elements: int = 0
    n_excluded_parse: int = 0
    n_target_cols: int = 0
    target_names: List[str] = field(default_factory=list)
    target_coverage_fraction: float = 0.0
    head_counts: Dict[str, int] = field(default_factory=dict)


# ---- lineage -----------------------------------------------------------

class CompatibilityStatus(str, Enum):
    BACKWARD_COMPATIBLE = "backward_compatible"
    TARGET_EXTENDED = "target_extended"
    TARGET_CHANGED = "target_changed"
    GEOMETRY_CHANGED = "geometry_changed"
    INCOMPATIBLE = "incompatible"


class PromotionStatus(str, Enum):
    ROOT = "root"
    PENDING = "pending"
    HELD_OUT = "held_out"
    ACTIVE = "active"
    ROLLED_BACK = "rolled_back"
    REJECTED = "rejected"


@dataclass
class FrozenHoldout:
    holdout_mol_ids: List[str] = field(default_factory=list)
    holdout_signature: str = ""
    per_target_metrics: Dict[str, float] = field(default_factory=dict)
    holdout_gate_passed: bool = False


@dataclass
class LineageRecord:
    lineage_id: str = ""
    parent_lineage_id: Optional[str] = None
    bundle_checksum: str = ""
    checkpoint_sha256: str = ""
    target_manifest_signature: str = ""
    target_names: List[str] = field(default_factory=list)
    target_hash: str = ""
    n_targets: int = 0
    geometry_signature: str = ""
    split_identity_sig: str = ""
    normalizer_config_hash: str = ""
    head_config_hash: str = ""
    dataset_signature: str = ""
    run_dir: str = ""
    compatibility: CompatibilityStatus = CompatibilityStatus.BACKWARD_COMPATIBLE
    promotion_status: PromotionStatus = PromotionStatus.PENDING
    holdout: Optional[FrozenHoldout] = None
    metrics_summary: Dict[str, float] = field(default_factory=dict)
    retraining_reason: str = ""
    elapsed_seconds: float = 0.0
    created_at: str = ""
    verified_at: str = ""

    def to_dict(self) -> Dict:
        d = {
            "lineage_id": self.lineage_id,
            "parent_lineage_id": self.parent_lineage_id,
            "bundle_checksum": self.bundle_checksum,
            "checkpoint_sha256": self.checkpoint_sha256,
            "target_manifest_signature": self.target_manifest_signature,
            "target_names": self.target_names,
            "target_hash": self.target_hash,
            "n_targets": self.n_targets,
            "geometry_signature": self.geometry_signature,
            "split_identity_sig": self.split_identity_sig,
            "normalizer_config_hash": self.normalizer_config_hash,
            "head_config_hash": self.head_config_hash,
            "dataset_signature": self.dataset_signature,
            "run_dir": self.run_dir,
            "compatibility": self.compatibility.value,
            "promotion_status": self.promotion_status.value,
            "metrics_summary": self.metrics_summary,
            "retraining_reason": self.retraining_reason,
            "elapsed_seconds": self.elapsed_seconds,
            "created_at": self.created_at,
            "verified_at": self.verified_at,
        }
        if self.holdout is not None:
            d["holdout"] = {
                "holdout_mol_ids": self.holdout.holdout_mol_ids,
                "holdout_signature": self.holdout.holdout_signature,
                "per_target_metrics": self.holdout.per_target_metrics,
                "holdout_gate_passed": self.holdout.holdout_gate_passed,
            }
        return d

    @classmethod
    def from_dict(cls, d: Dict) -> LineageRecord:
        h = d.get("holdout")
        holdout = None
        if h:
            holdout = FrozenHoldout(
                holdout_mol_ids=h.get("holdout_mol_ids", []),
                holdout_signature=h.get("holdout_signature", ""),
                per_target_metrics=h.get("per_target_metrics", {}),
                holdout_gate_passed=h.get("holdout_gate_passed", False),
            )
        return cls(
            lineage_id=d.get("lineage_id", ""),
            parent_lineage_id=d.get("parent_lineage_id"),
            bundle_checksum=d.get("bundle_checksum", ""),
            checkpoint_sha256=d.get("checkpoint_sha256", ""),
            target_manifest_signature=d.get("target_manifest_signature", ""),
            target_names=d.get("target_names", []),
            target_hash=d.get("target_hash", ""),
            n_targets=d.get("n_targets", 0),
            geometry_signature=d.get("geometry_signature", ""),
            split_identity_sig=d.get("split_identity_sig", ""),
            normalizer_config_hash=d.get("normalizer_config_hash", ""),
            head_config_hash=d.get("head_config_hash", ""),
            dataset_signature=d.get("dataset_signature", ""),
            run_dir=d.get("run_dir", ""),
            compatibility=CompatibilityStatus(d.get("compatibility", "backward_compatible")),
            promotion_status=PromotionStatus(d.get("promotion_status", "pending")),
            holdout=holdout,
            metrics_summary=d.get("metrics_summary", {}),
            retraining_reason=d.get("retraining_reason", ""),
            elapsed_seconds=d.get("elapsed_seconds", 0.0),
            created_at=d.get("created_at", ""),
            verified_at=d.get("verified_at", ""),
        )

    def validate(self) -> None:
        if not self.lineage_id:
            raise ValueError("lineage_id is required")
        if len(self.checkpoint_sha256) != 64:
            raise ValueError(
                f"checkpoint_sha256 must be 64 chars, got {len(self.checkpoint_sha256)}"
            )
        if len(self.normalizer_config_hash) != 64:
            raise ValueError(
                f"normalizer_config_hash must be 64 chars, got {len(self.normalizer_config_hash)}"
            )
        if len(self.head_config_hash) != 64:
            raise ValueError(
                f"head_config_hash must be 64 chars, got {len(self.head_config_hash)}"
            )
        if len(self.target_hash) != 64:
            raise ValueError(
                f"target_hash must be 64 chars, got {len(self.target_hash)}"
            )
        if self.n_targets != _REQUIRED_TARGET_COUNT:
            raise ValueError(
                f"n_targets must be {_REQUIRED_TARGET_COUNT}, got {self.n_targets}"
            )
        if self.geometry_signature != _ACCEPTED_GEOMETRY:
            raise ValueError(
                f"geometry_signature must be {_ACCEPTED_GEOMETRY}, got {self.geometry_signature}"
            )
        if _target_hash(self.target_names) != self.target_hash:
            raise ValueError("target_hash does not match target_names")
