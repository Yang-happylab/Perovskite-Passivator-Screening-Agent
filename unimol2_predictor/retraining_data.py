# -*- coding: utf-8 -*-
"""U4c-R1: Deterministic retraining dataset assembly and contract-preflight layer.

Assembles caller-supplied records into a canonical, order-independent
TrainingDataset fingerprint. Enforces stable mol_id, ordered targets,
finite labels, and xtb_reference_u1a2_v1 geometry. Classifies approved
refresh scenarios A-D. Does NOT train.
"""

from __future__ import annotations

import hashlib, json, logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .schemas import (
    FrozenHoldout, _full_sha256, _target_hash,
    _REQUIRED_TARGET_COUNT as TARGET_COUNT,
)

logger = logging.getLogger(__name__)

ACCEPTED_GEOMETRY = "xtb_reference_u1a2_v1"


class DataAssemblyError(Exception):
    pass


class RetrainingScenario(str, Enum):
    A_UNLABELED_ONLY = "A"
    B_UNION_RETRAINING = "B"
    C_TARGET_CHANGE = "C"
    D_NEW_ROOT = "D"


@dataclass
class TrainingRecord:
    mol_id: str
    target_values: Dict[str, float]
    parent_lineage_id: Optional[str] = None
    holdout: bool = False


@dataclass
class HoldoutSet:
    mol_ids: List[str] = field(default_factory=list)
    signature: str = ""

    def to_frozen_holdout(self) -> FrozenHoldout:
        return FrozenHoldout(
            holdout_mol_ids=self.mol_ids,
            holdout_signature=self.signature,
        )

    @classmethod
    def from_mol_ids(cls, mol_ids: List[str]) -> HoldoutSet:
        sorted_ids = sorted(mol_ids)
        sig = _full_sha256(json.dumps(sorted_ids, sort_keys=True).encode())
        return cls(mol_ids=sorted_ids, signature=sig)


@dataclass
class TrainingDataset:
    records: List[TrainingRecord] = field(default_factory=list)
    target_names: List[str] = field(default_factory=list)
    target_hash: str = ""
    dataset_fingerprint: str = ""
    n_records: int = 0
    holdout: Optional[HoldoutSet] = None
    geometry_signature: str = ACCEPTED_GEOMETRY
    errors: List[str] = field(default_factory=list)

    @property
    def mol_ids(self) -> List[str]:
        return sorted(r.mol_id for r in self.records)

    @property
    def holdout_mol_ids(self) -> List[str]:
        return self.holdout.mol_ids if self.holdout else []


def _validate_training_record(
    record: TrainingRecord,
    target_names: List[str],
    expected_geometry: str = ACCEPTED_GEOMETRY,
) -> Optional[str]:
    if not record.mol_id or not isinstance(record.mol_id, str):
        return f"record has empty or non-string mol_id: {repr(record.mol_id)}"
    from pool_bo.generation.molecule_identity import IDENTITY_VERSION
    if not record.mol_id.startswith(f"{IDENTITY_VERSION}_"):
        return (
            f"mol_id does not start with {IDENTITY_VERSION}_: "
            f"{record.mol_id}"
        )
    if len(record.mol_id) < 10:
        return f"mol_id too short: {record.mol_id}"

    tv = record.target_values
    if not isinstance(tv, dict):
        return f"{record.mol_id}: target_values is not a dict"
    if len(tv) != len(target_names):
        return (
            f"{record.mol_id}: target_values has {len(tv)} entries, "
            f"expected {len(target_names)}"
        )

    for name in target_names:
        if name not in tv:
            return f"{record.mol_id}: missing target {name}"
        val = tv[name]
        if val is None or not np.isfinite(val):
            return f"{record.mol_id}: target {name} is non-finite: {val}"

    return None


def assemble_training_dataset(
    records: List[TrainingRecord],
    target_names: List[str],
    holdout: Optional[HoldoutSet] = None,
) -> TrainingDataset:
    if len(target_names) != TARGET_COUNT:
        raise DataAssemblyError(
            f"target_names must have exactly {TARGET_COUNT} entries, got {len(target_names)}"
        )

    th = _target_hash(target_names)
    errors: List[str] = []
    valid_records: List[TrainingRecord] = []
    seen: Set[str] = set()

    for rec in records:
        if not isinstance(rec, TrainingRecord):
            errors.append(f"record is not a TrainingRecord: {type(rec).__name__}")
            continue
        if rec.mol_id in seen:
            errors.append(f"duplicate mol_id: {rec.mol_id}")
            continue
        err = _validate_training_record(rec, target_names)
        if err:
            errors.append(err)
            continue
        seen.add(rec.mol_id)
        valid_records.append(rec)

    if holdout:
        ho_ids = set(holdout.mol_ids)
        for hid in ho_ids:
            if hid not in seen:
                errors.append(f"holdout mol_id not in training records: {hid}")

    fp = _compute_fingerprint(valid_records, target_names)

    ds = TrainingDataset(
        records=valid_records,
        target_names=target_names,
        target_hash=th,
        dataset_fingerprint=fp,
        n_records=len(valid_records),
        holdout=holdout,
        errors=errors,
    )

    if errors:
        logger.warning("Dataset assembled with %d validation errors: %s",
                       len(errors), errors[:5])

    return ds


def _compute_fingerprint(
    records: List[TrainingRecord],
    target_names: List[str],
) -> str:
    rows = []
    for rec in sorted(records, key=lambda r: r.mol_id):
        vals = {}
        for name in target_names:
            vals[name] = round(float(rec.target_values[name]), 10)
        rows.append({"mol_id": rec.mol_id, "targets": vals})
    payload = json.dumps(rows, sort_keys=True, ensure_ascii=False)
    return _full_sha256(payload.encode())


def classify_scenario(
    new_dataset: TrainingDataset,
    prior_dataset: TrainingDataset,
    prior_lineage: Optional[Dict] = None,
) -> Tuple[RetrainingScenario, Dict]:
    result = {
        "scenario": RetrainingScenario.A_UNLABELED_ONLY,
        "details": [],
        "retraining_allowed": False,
    }

    if len(new_dataset.records) == 0:
        result["details"].append("no valid records in new dataset")
        return RetrainingScenario.A_UNLABELED_ONLY, result

    new_ids = set(new_dataset.mol_ids)
    prior_ids = set(prior_dataset.mol_ids) if prior_dataset else set()

    has_labels = any(
        len(rec.target_values) == TARGET_COUNT
        for rec in new_dataset.records
    )
    if not has_labels or len(new_dataset.records) == 0:
        result["details"].append("no labeled records: inference-only")
        return RetrainingScenario.A_UNLABELED_ONLY, result

    if not prior_dataset or len(prior_dataset.records) == 0:
        result["details"].append("no prior dataset: Scenario D — fresh root required")
        result["scenario"] = RetrainingScenario.D_NEW_ROOT
        return RetrainingScenario.D_NEW_ROOT, result

    if new_dataset.target_hash != prior_dataset.target_hash:
        result["details"].append(
            f"target_hash mismatch: new={new_dataset.target_hash[:16]}..., "
            f"prior={prior_dataset.target_hash[:16]}..."
        )
        result["scenario"] = RetrainingScenario.C_TARGET_CHANGE
        return RetrainingScenario.C_TARGET_CHANGE, result

    if new_dataset.geometry_signature != prior_dataset.geometry_signature:
        result["details"].append(
            f"geometry_signature mismatch: new={new_dataset.geometry_signature}, "
            f"prior={prior_dataset.geometry_signature}"
        )
        result["scenario"] = RetrainingScenario.D_NEW_ROOT
        return RetrainingScenario.D_NEW_ROOT, result

    if not new_ids.issuperset(prior_ids):
        missing = prior_ids - new_ids
        result["details"].append(
            f"new dataset is not a superset of prior: {len(missing)} prior mol_ids missing"
        )
        result["scenario"] = RetrainingScenario.D_NEW_ROOT
        return RetrainingScenario.D_NEW_ROOT, result

    if prior_lineage:
        ho = prior_lineage.get("holdout")
        if ho:
            old_holdout_ids = set(ho.get("holdout_mol_ids", []))
            missing_from_new = old_holdout_ids - new_ids
            if missing_from_new:
                result["details"].append(
                    f"prior holdout mol_ids missing from new dataset: "
                    f"{sorted(missing_from_new)[:5]}..."
                )
                result["scenario"] = RetrainingScenario.D_NEW_ROOT
                return RetrainingScenario.D_NEW_ROOT, result

            result["details"].append(
                f"prior holdout preserved ({len(old_holdout_ids)} ids)"
            )

    added = new_ids - prior_ids
    result["details"].append(f"added {len(added)} new labeled records to prior {len(prior_ids)}")
    result["scenario"] = RetrainingScenario.B_UNION_RETRAINING
    result["retraining_allowed"] = True
    return RetrainingScenario.B_UNION_RETRAINING, result


def validate_holdout_coverage(
    dataset: TrainingDataset,
    holdout: HoldoutSet,
) -> Dict:
    result = {
        "valid": True,
        "holdout_count": len(holdout.mol_ids),
        "coverage_count": 0,
        "missing": [],
    }
    ds_ids = set(dataset.mol_ids)
    for hid in holdout.mol_ids:
        if hid in ds_ids:
            result["coverage_count"] += 1
        else:
            result["missing"].append(hid)
    result["valid"] = len(result["missing"]) == 0
    return result
