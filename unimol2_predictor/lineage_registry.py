# -*- coding: utf-8 -*-
"""Immutable external Uni-Mol2 lineage registry with atomic write-once records.

Writes records under data/state/unimol2/lineage/<lineage_id>.json.
Maintains an external active-pointer at data/state/unimol2/lineage/active_pointer.json.

For test isolation, call set_lineage_dir(tmp_path) before registry operations.
"""

import hashlib, json, logging, os, shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from pool_bo.paths import STATE_ROOT, next_output_name, project_path
from .schemas import (
    LineageRecord, CompatibilityStatus, PromotionStatus, FrozenHoldout,
    _full_sha256, _target_hash, _REQUIRED_TARGET_COUNT
)

logger = logging.getLogger(__name__)

from ..paths import quantum_state_path

_DEFAULT_LINEAGE_DIR = quantum_state_path("unimol2/lineage")
_lineage_dir: Optional[Path] = None
ACTIVE_POINTER: Path = lambda: get_lineage_dir() / "active_pointer.json"
REGISTRY_INDEX: Path = lambda: get_lineage_dir() / "registry_index.json"


class RegistryError(Exception):
    pass


def get_lineage_dir() -> Path:
    return _lineage_dir if _lineage_dir is not None else _DEFAULT_LINEAGE_DIR


def set_lineage_dir(path: Path) -> None:
    global _lineage_dir
    _lineage_dir = Path(path)
    _lineage_dir.mkdir(parents=True, exist_ok=True)


def reset_lineage_dir() -> None:
    global _lineage_dir
    _lineage_dir = None


def _ensure_lineage_dir() -> Path:
    d = get_lineage_dir()
    d.mkdir(parents=True, exist_ok=True)
    return d


def _read_record(path: Path) -> LineageRecord:
    try:
        d = json.loads(path.read_text())
    except Exception as e:
        raise RegistryError(f"Failed to parse lineage record {path}: {e}")
    return LineageRecord.from_dict(d)


def _validate_parent(parent_id: str) -> LineageRecord:
    parent_path = get_lineage_dir() / f"{parent_id}.json"
    if not parent_path.exists():
        raise RegistryError(f"Parent lineage not found: {parent_id}")
    parent = _read_record(parent_path)
    return parent


def register_lineage(record: LineageRecord) -> Path:
    _ensure_lineage_dir()
    record_path = get_lineage_dir() / f"{record.lineage_id}.json"
    if record_path.exists():
        raise RegistryError(
            f"Lineage record already exists: {record.lineage_id} — records are immutable"
        )

    if record.parent_lineage_id is not None:
        parent = _validate_parent(record.parent_lineage_id)
        if not record.compatibility:
            record.compatibility = CompatibilityStatus.BACKWARD_COMPATIBLE

    record.validate()
    now = datetime.now(timezone.utc).isoformat()
    if not record.created_at:
        record.created_at = now
    record.verified_at = now

    record_dict = record.to_dict()
    tmp = record_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record_dict, indent=2, ensure_ascii=False))
    os.replace(str(tmp), str(record_path))

    _update_index(record.lineage_id, record.promotion_status.value)
    logger.info("[LINEAGE] Registered: %s (parent=%s, compat=%s, status=%s)",
                record.lineage_id, record.parent_lineage_id,
                record.compatibility.value, record.promotion_status.value)
    return record_path


def register_root_lineage(
    run_dir: str,
    lineage_id: str = "u0_v1_baseline",
    dataset_signature: str = "",
    metrics_summary: Optional[Dict[str, float]] = None,
    retraining_reason: str = "Multitask training with a frozen 84M backbone",
) -> LineageRecord:
    _ensure_lineage_dir()
    record_path = get_lineage_dir() / f"{lineage_id}.json"
    if record_path.exists():
        raise RegistryError(f"Root lineage record already exists: {lineage_id} — immutable")

    from .inference_bundle import InferenceBundle, validate_persisted_bundle
    run_p = project_path(run_dir)
    bp = run_p / "inference_bundle.json"
    validate_persisted_bundle(str(bp), str(run_p))

    bundle = InferenceBundle(str(run_p))
    if not bundle.load():
        raise RegistryError("Bundle load failed")
    if len(bundle.target_names) != _REQUIRED_TARGET_COUNT:
        raise RegistryError(f"Bundle has {len(bundle.target_names)} targets, need {_REQUIRED_TARGET_COUNT}")

    import torch
    ckpt = torch.load(run_p / "best.pt", map_location="cpu")
    nm = ckpt.get("normalizer", {})
    normalizer_hash = _full_sha256(
        json.dumps({"mean": nm.get("mean", []), "std": nm.get("std", [])}, sort_keys=True).encode()
    )
    head_config = json.dumps({
        "hidden_dims": [512, 256], "dropout": 0.1,
        "input_dim": 768, "output_dim": _REQUIRED_TARGET_COUNT,
    }, sort_keys=True)
    head_hash = _full_sha256(head_config.encode())

    manifest_path = run_p / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        split_sig = manifest.get("split_signature", "")
        manifest_sig = manifest.get("target_manifest_signature", "")
        if metrics_summary is None:
            ms = {
                "best_val_loss": manifest.get("best_val_loss", 0),
                "overall_spearman": manifest.get("overall_spearman", 0),
                "best_epoch": manifest.get("best_epoch", 0),
                "epochs_run": manifest.get("epochs_run", 0),
            }
            if manifest.get("tier_summary"):
                ms["complete_mean_spearman"] = manifest["tier_summary"].get("complete", {}).get("mean_spearman", 0)
            metrics_summary = ms
    else:
        split_sig = ""
        manifest_sig = ""
        if metrics_summary is None:
            metrics_summary = {}

    record = LineageRecord(
        lineage_id=lineage_id,
        parent_lineage_id=None,
        bundle_checksum=bundle.bundle_checksum,
        checkpoint_sha256=bundle._checkpoint_sha256,
        target_manifest_signature=manifest_sig,
        target_names=bundle.target_names,
        target_hash=_target_hash(bundle.target_names),
        n_targets=len(bundle.target_names),
        geometry_signature="xtb_reference_u1a2_v1",
        split_identity_sig=split_sig,
        normalizer_config_hash=normalizer_hash,
        head_config_hash=head_hash,
        dataset_signature=dataset_signature,
        run_dir=run_dir,
        compatibility=CompatibilityStatus.BACKWARD_COMPATIBLE,
        promotion_status=PromotionStatus.ROOT,
        holdout=None,
        metrics_summary=metrics_summary or {},
        retraining_reason=retraining_reason,
    )
    record.validate()
    register_lineage(record)
    return record


def get_lineage(lineage_id: str) -> Optional[LineageRecord]:
    record_path = get_lineage_dir() / f"{lineage_id}.json"
    if not record_path.exists():
        return None
    return _read_record(record_path)


def get_active_lineage() -> Optional[LineageRecord]:
    ap = get_lineage_dir() / "active_pointer.json"
    if not ap.exists():
        return None
    try:
        d = json.loads(ap.read_text())
        lid = d.get("active_lineage_id")
        if not lid:
            return None
    except Exception:
        return None
    return get_lineage(lid)


def promote_lineage(lineage_id: str) -> Tuple[LineageRecord, Optional[str]]:
    record = get_lineage(lineage_id)
    if record is None:
        raise RegistryError(f"Lineage not found: {lineage_id}")
    if record.promotion_status == PromotionStatus.HELD_OUT:
        raise RegistryError(
            f"Cannot promote {lineage_id}: held-out gate failed"
        )
    if record.promotion_status == PromotionStatus.REJECTED:
        raise RegistryError(
            f"Cannot promote {lineage_id}: permanently rejected"
        )

    ap = get_lineage_dir() / "active_pointer.json"
    old_id = None
    if ap.exists():
        old = json.loads(ap.read_text())
        old_id = old.get("active_lineage_id")

    previous = old_id or ""
    new_pointer = {
        "active_lineage_id": lineage_id,
        "previous_active_lineage_id": previous,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "bundle_checksum": record.bundle_checksum,
        "checkpoint_sha256": record.checkpoint_sha256,
    }
    tmp = ap.with_suffix(".tmp")
    tmp.write_text(json.dumps(new_pointer, indent=2, ensure_ascii=False))
    os.replace(str(tmp), str(ap))

    logger.info("[LINEAGE] Active pointer updated: %s -> %s", previous, lineage_id)
    return record, old_id


def rollback_pointer(previous_lineage_id: str) -> None:
    if not get_lineage(previous_lineage_id):
        raise RegistryError(f"Rollback target not found: {previous_lineage_id}")
    prev_record = get_lineage(previous_lineage_id)
    ap = get_lineage_dir() / "active_pointer.json"
    new_pointer = {
        "active_lineage_id": previous_lineage_id,
        "previous_active_lineage_id": "",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "rollback": True,
        "bundle_checksum": prev_record.bundle_checksum,
        "checkpoint_sha256": prev_record.checkpoint_sha256,
    }
    tmp = ap.with_suffix(".tmp")
    tmp.write_text(json.dumps(new_pointer, indent=2, ensure_ascii=False))
    os.replace(str(tmp), str(ap))
    logger.info("[LINEAGE] Rollback to: %s", previous_lineage_id)


def list_lineages() -> List[LineageRecord]:
    records = []
    for p in sorted(get_lineage_dir().glob("*.json")):
        if p.name in ("active_pointer.json", "registry_index.json"):
            continue
        try:
            records.append(_read_record(p))
        except Exception:
            pass
    return records


def validate_registry() -> Dict[str, List[str]]:
    errors: Dict[str, List[str]] = {}
    for rec in list_lineages():
        errs = []
        try:
            rec.validate()
        except ValueError as e:
            errs.append(str(e))
        if rec.parent_lineage_id is not None:
            parent = get_lineage(rec.parent_lineage_id)
            if parent is None:
                errs.append(f"parent not found: {rec.parent_lineage_id}")
        if errs:
            errors[rec.lineage_id] = errs
    return errors


def quarantine_test_residue(
    allowlist: List[str],
    dry_run: bool = True,
) -> Dict:
    """Recoverably move exact test residue records to a quarantine directory.

    Only records starting with 'test_' are eligible. The active pointer target
    and root lineage are never movable.

    Returns: {moved: [filenames], skipped: [filenames], quarantine_dir: str,
              index_before: dict, index_after: dict}
    """
    ld = get_lineage_dir()
    ap_file = ld / "active_pointer.json"
    idx_file = ld / "registry_index.json"

    active_id = None
    if ap_file.exists():
        active_id = json.loads(ap_file.read_text()).get("active_lineage_id")

    idx_before = {}
    if idx_file.exists():
        idx_before = json.loads(idx_file.read_text())

    set_allowed = set(allowlist)
    errors = []
    for name in set_allowed:
        if not name.startswith("test_"):
            errors.append(f"Reject non-test_* ID: {name}")
        if name == active_id:
            errors.append(f"Reject active pointer target: {name}")
        if name == "u0_v1_baseline":
            errors.append(f"Reject root lineage: {name}")
    if errors:
        raise RegistryError("Allowlist validation failed:\n  " + "\n  ".join(errors))

    actual = set()
    for f in sorted(ld.glob("*.json")):
        if f.name in ("active_pointer.json", "registry_index.json"):
            continue
        if f.stem.startswith("test_"):
            actual.add(f.stem)

    to_move = set_allowed & actual
    missing = set_allowed - actual
    extra = actual - set_allowed

    moved_files = []
    quarantine_root = ld / "quarantine"
    quarantine_dir = quarantine_root / next_output_name(quarantine_root, "test_residue")

    if not dry_run:
        quarantine_dir.mkdir(parents=True, exist_ok=False)
        manifest = {
            "task_id": "unimol2_registry_isolation_v1",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "reason": "Quarantine of test records from the Uni-Mol2 lineage registry",
            "moved_files": [],
            "active_pointer_sha256_before": hashlib.sha256(
                ap_file.read_bytes() if ap_file.exists() else b""
            ).hexdigest(),
            "u0_v1_baseline_sha256_before": hashlib.sha256(
                (ld / "u0_v1_baseline.json").read_bytes()
            ).hexdigest() if (ld / "u0_v1_baseline.json").exists() else "",
        }
        for name in sorted(to_move):
            src = ld / f"{name}.json"
            dst = quarantine_dir / f"{name}.json"
            sha = hashlib.sha256(src.read_bytes()).hexdigest()
            shutil.move(str(src), str(dst))
            manifest["moved_files"].append({
                "name": f"{name}.json",
                "sha256": sha,
                "src": str(src),
                "dst": str(dst),
            })
            moved_files.append(name)

        (quarantine_dir / "quarantine_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False)
        )

        # Rewrite index
        new_idx = {k: v for k, v in idx_before.items() if k not in to_move}
        tmp_idx = idx_file.with_suffix(".tmp")
        tmp_idx.write_text(json.dumps(new_idx, indent=2, ensure_ascii=False))
        os.replace(str(tmp_idx), str(idx_file))
    else:
        # Just compute what would happen
        for name in sorted(to_move):
            moved_files.append(name)
        manifest = {"dry_run": True, "would_move": moved_files,
                     "would_remove_from_index": list(to_move & set(idx_before.keys()))}

    idx_after = {}
    if idx_file.exists() and not dry_run:
        idx_after = json.loads(idx_file.read_text())

    return {
        "dry_run": dry_run,
        "moved": moved_files,
        "skipped_in_allowlist_not_found": sorted(missing),
        "extra_test_files_not_in_allowlist": sorted(extra),
        "quarantine_dir": str(quarantine_dir),
        "index_before": idx_before,
        "index_after": idx_after,
        "active_pointer_unchanged": True,
        "root_record_unchanged": True,
    }


def _update_index(lineage_id: str, status: str) -> None:
    idx_file = get_lineage_dir() / "registry_index.json"
    index = {}
    if idx_file.exists():
        try:
            index = json.loads(idx_file.read_text())
        except Exception:
            pass
    index[lineage_id] = {
        "promotion_status": status,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    tmp = idx_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(index, indent=2, ensure_ascii=False))
    os.replace(str(tmp), str(idx_file))
