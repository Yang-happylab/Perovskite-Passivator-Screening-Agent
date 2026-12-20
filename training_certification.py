"""Versioned repair full-scan certification consumed by model training.

The repair registry is intentionally sparse: it records molecules needing an
action, not every legal molecule. A successful full scan therefore publishes
one immutable, complete identity snapshot when content changes or reuses an
existing semantically identical snapshot. MoLlama uses the structure-certified
slice; Uni-Mol2 additionally requires a verified current-signature raw quantum
record.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping

from rdkit import Chem
from rdkit.Chem import Descriptors

from pool_bo.config import Config
from pool_bo.generation.molecule_identity import (
    IDENTITY_CONTRACT,
    IDENTITY_VERSION,
    is_molecule_id,
)
from pool_bo.generation.quantum_cache import current_quantum_signature
from pool_bo.generation.structure_validator import validate_candidate_smiles
from pool_bo.paths import (
    next_output_name,
    output_version,
    CACHE_ROOT,
    OUTPUTS_ROOT,
    RELEASE_ROOT,
    training_state_dir,
    training_certification_latest_path,
    training_certification_root,
)
from pool_bo.quantum.property_quality import quantum_property_issue


TRAINING_CERTIFICATION_CONTRACT = "repair_training_certification_v1"
CERTIFIED_IDENTITIES_FILE = "certified_identities.csv"
CERTIFICATION_AUDIT_FILE = "certification_audit.csv"
MANIFEST_FILE = "manifest.json"
DEFAULT_UNREFERENCED_RETENTION = 2

_SEMANTIC_MANIFEST_FIELDS = (
    "contract",
    "identity_version",
    "identity_contract",
    "quantum_signature",
    "records_sha256",
    "audit_sha256",
    "target_plan_sha256",
    "pool_fingerprint",
    "certified_identity_fingerprint",
    "mollama_identity_fingerprint",
    "unimol2_identity_fingerprint",
)
_DIRECT_REFERENCE_KEYS = {
    "certification_scan_id",
    "training_certification_scan_id",
}

CERTIFIED_FIELDS = [
    "mol_id",
    "canonical_smiles",
    "head_type",
    "source",
    "library_membership",
    "source_mol_ids",
    "identity_status",
    "repair_action",
    "repair_tag",
    "quantum_status",
    "quantum_record_sha256",
    "mollama_eligible",
    "unimol2_eligible",
    "mollama_reason",
    "unimol2_reason",
]

AUDIT_FIELDS = [
    "source_mol_id",
    "target_mol_id",
    "target_smiles",
    "source",
    "library_membership",
    "role",
    "repair_action",
    "repair_tag",
    "identity_status",
    "quantum_status",
    "final_mollama_eligible",
    "final_unimol2_eligible",
    "reason",
]


class TrainingCertificationError(RuntimeError):
    """Raised when a training-certification snapshot is missing or stale."""


_PROCESS_VALIDATION_CONFIG: Config | None = None


def _initialize_validation_worker() -> None:
    global _PROCESS_VALIDATION_CONFIG
    _PROCESS_VALIDATION_CONFIG = Config()


def _validate_certification_target_process(target_smiles: str):
    cfg = _PROCESS_VALIDATION_CONFIG
    if cfg is None:
        cfg = Config()
    return validate_candidate_smiles(
        target_smiles,
        source="repair_full_scan_certification",
        cfg=cfg,
    )


@dataclass(frozen=True)
class TrainingCertificationSnapshot:
    scan_id: str
    root: Path
    manifest: dict
    records: tuple[dict, ...]
    manifest_sha256: str


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json_sha256(value) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("ascii")
    return _sha256_bytes(payload)


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _semantic_manifest_fingerprint(manifest: Mapping) -> str:
    """Return the stable training meaning of one certification snapshot.

    Scan timestamps and the registry's volatile ``updated_at`` values are not
    training inputs.  The two CSV checksums, target plan, source pool, active
    contracts, and the three eligible identity sets fully determine what the
    model consumers can observe.
    """
    payload = {
        field: manifest.get(field)
        for field in _SEMANTIC_MANIFEST_FIELDS
    }
    return _canonical_json_sha256(payload)


def _read_json_dict(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise TrainingCertificationError(
            f"JSON file is unreadable: {path}: {error}"
        ) from error
    if not isinstance(payload, dict):
        raise TrainingCertificationError(f"JSON object is required: {path}")
    return payload


def _load_latest_pointer(root: Path) -> dict | None:
    latest_path = root / "latest.json"
    if not latest_path.is_file():
        return None
    pointer = _read_json_dict(latest_path)
    if pointer.get("contract") != TRAINING_CERTIFICATION_CONTRACT:
        raise TrainingCertificationError(
            "training certification pointer contract mismatch"
        )
    scan_id = str(pointer.get("scan_id", ""))
    if Path(scan_id).name != scan_id or not scan_id.startswith("scan_"):
        raise TrainingCertificationError(
            f"invalid certification scan_id in latest pointer: {scan_id!r}"
        )
    return pointer


def _snapshot_manifests(root: Path) -> tuple[dict[str, dict], set[str]]:
    manifests: dict[str, dict] = {}
    protected_unreadable: set[str] = set()
    if not root.is_dir():
        return manifests, protected_unreadable
    for snapshot_root in sorted(root.iterdir(), key=lambda path: path.name):
        if (
            not snapshot_root.name.startswith("scan_")
            or not snapshot_root.is_dir()
            or snapshot_root.is_symlink()
        ):
            continue
        manifest_path = snapshot_root / MANIFEST_FILE
        try:
            manifest = _read_json_dict(manifest_path)
            if (
                manifest.get("contract") != TRAINING_CERTIFICATION_CONTRACT
                or str(manifest.get("scan_id", "")) != snapshot_root.name
            ):
                raise TrainingCertificationError(
                    f"snapshot manifest contract mismatch: {manifest_path}"
                )
            _verify_snapshot_files(snapshot_root, manifest)
        except TrainingCertificationError:
            protected_unreadable.add(snapshot_root.name)
            continue
        manifests[snapshot_root.name] = manifest
    return manifests, protected_unreadable


def _verify_snapshot_files(snapshot_root: Path, manifest: Mapping) -> None:
    for file_field, sha_field in (
        ("records_file", "records_sha256"),
        ("audit_file", "audit_sha256"),
    ):
        filename = str(manifest.get(file_field, ""))
        if Path(filename).name != filename or not filename:
            raise TrainingCertificationError(
                f"invalid {file_field} in {snapshot_root / MANIFEST_FILE}"
            )
        path = snapshot_root / filename
        if not path.is_file() or _sha256_file(path) != manifest.get(sha_field):
            raise TrainingCertificationError(
                f"snapshot file checksum mismatch: {path}"
            )


def _default_reference_roots() -> tuple[Path, ...]:
    return (
        training_state_dir(),
        OUTPUTS_ROOT / "models",
        CACHE_ROOT / "unimol2",
        RELEASE_ROOT,
    )


def _is_reference_manifest(path: Path) -> bool:
    name = path.name.lower()
    return (
        name == "inference_bundle.json"
        or name == "manifest.json"
        or name.endswith("_manifest.json")
        or "releases" in {part.lower() for part in path.parts}
    )


def _collect_reference_scan_ids(value, *, parent_key: str = "") -> set[str]:
    found: set[str] = set()
    if isinstance(value, Mapping):
        for key, child in value.items():
            normalized_key = str(key).strip().lower()
            if (
                normalized_key in _DIRECT_REFERENCE_KEYS
                and isinstance(child, str)
                and child.startswith("scan_")
            ):
                found.add(child)
            if (
                normalized_key == "scan_id"
                and parent_key in {
                    "training_certification",
                    "repair_training_certification",
                }
                and isinstance(child, str)
                and child.startswith("scan_")
            ):
                found.add(child)
            found.update(
                _collect_reference_scan_ids(
                    child,
                    parent_key=normalized_key,
                )
            )
    elif isinstance(value, list):
        for child in value:
            found.update(
                _collect_reference_scan_ids(child, parent_key=parent_key)
            )
    return found


def referenced_training_certification_scan_ids(
    reference_roots: Iterable[Path] | None = None,
) -> tuple[set[str], list[str]]:
    """Find certification IDs pinned by persistent model/cache manifests.

    Any unreadable candidate manifest makes automatic pruning fail safe: the
    caller receives the error list and must retain every snapshot.
    """
    roots = (
        tuple(_default_reference_roots())
        if reference_roots is None
        else tuple(reference_roots)
    )
    paths: set[Path] = set()
    for root in roots:
        root = Path(root)
        if root.is_file() and root.suffix.lower() == ".json":
            if _is_reference_manifest(root):
                paths.add(root)
            continue
        if not root.is_dir():
            continue
        for pattern in ("*manifest*.json", "inference_bundle.json", "releases/*.json"):
            paths.update(
                path for path in root.rglob(pattern)
                if path.is_file() and _is_reference_manifest(path)
            )

    references: set[str] = set()
    errors: list[str] = []
    for path in sorted(paths, key=lambda item: str(item)):
        try:
            payload = _read_json_dict(path)
        except TrainingCertificationError as error:
            errors.append(str(error))
            continue
        references.update(_collect_reference_scan_ids(payload))
    return references, errors


def _remove_snapshot_directory(root: Path, scan_id: str) -> None:
    resolved_root = root.resolve()
    candidate = root / scan_id
    if candidate.is_symlink():
        raise TrainingCertificationError(
            f"refusing to remove symlinked certification path: {candidate}"
        )
    target = candidate.resolve()
    if (
        target.parent != resolved_root
        or target.name != scan_id
        or not scan_id.startswith("scan_")
    ):
        raise TrainingCertificationError(
            f"refusing to remove unsafe certification path: {target}"
        )
    shutil.rmtree(target)


def prune_training_certification_snapshots(
    *,
    root: Path | None = None,
    latest_scan_id: str | None = None,
    reference_roots: Iterable[Path] | None = None,
    keep_unreferenced: int = DEFAULT_UNREFERENCED_RETENTION,
) -> dict:
    """Remove only old, unreferenced certification snapshots.

    The latest snapshot, every model/cache reference, unreadable snapshots,
    and the newest ``keep_unreferenced`` materially distinct snapshots are
    protected. Exact unreferenced duplicates of latest are removed first.
    """
    resolved_root = Path(root) if root is not None else training_certification_root()
    keep_unreferenced = max(0, int(keep_unreferenced))
    pointer = _load_latest_pointer(resolved_root)
    latest_scan_id = latest_scan_id or (
        str(pointer["scan_id"]) if pointer is not None else ""
    )
    manifests, protected_unreadable = _snapshot_manifests(resolved_root)
    references, reference_errors = referenced_training_certification_scan_ids(
        reference_roots
    )
    result = {
        "latest_scan_id": latest_scan_id,
        "referenced_scan_ids": sorted(references),
        "protected_unreadable": sorted(protected_unreadable),
        "removed_scan_ids": [],
        "retained_unreferenced_scan_ids": [],
        "reference_errors": reference_errors,
    }
    if reference_errors:
        result["status"] = "skipped_reference_audit_error"
        return result
    if latest_scan_id not in manifests:
        result["status"] = "skipped_missing_latest"
        return result

    protected = {latest_scan_id} | references | protected_unreadable
    protected_semantics = {
        _semantic_manifest_fingerprint(manifests[scan_id])
        for scan_id in protected
        if scan_id in manifests
    }
    candidates = [
        scan_id for scan_id in sorted(manifests, key=lambda name: (output_version(Path(name)), name), reverse=True)
        if scan_id not in protected
    ]
    retained_distinct: list[str] = []
    retained_semantics: set[str] = set()
    remove_ids: list[str] = []
    for scan_id in candidates:
        semantic = _semantic_manifest_fingerprint(manifests[scan_id])
        if semantic in protected_semantics or semantic in retained_semantics:
            remove_ids.append(scan_id)
            continue
        if len(retained_distinct) < keep_unreferenced:
            retained_distinct.append(scan_id)
            retained_semantics.add(semantic)
            continue
        remove_ids.append(scan_id)
    result["retained_unreferenced_scan_ids"] = sorted(retained_distinct)
    remove_ids.sort()
    for scan_id in remove_ids:
        try:
            _remove_snapshot_directory(resolved_root, scan_id)
        except (OSError, TrainingCertificationError) as error:
            result.setdefault("remove_errors", []).append(
                f"{scan_id}: {error}"
            )
            continue
        result["removed_scan_ids"].append(scan_id)
    result["status"] = (
        "partial_remove_error" if result.get("remove_errors") else "complete"
    )
    return result


def _write_csv(path: Path, rows: Iterable[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        raise TrainingCertificationError(f"certification file is missing: {path}")
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _bool_text(value: bool) -> str:
    return "true" if value else "false"


def _parse_bool(value, *, field: str, mol_id_value: str) -> bool:
    normalized = str(value).strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise TrainingCertificationError(
        f"invalid {field} for certified identity {mol_id_value}: {value!r}"
    )


def _split_values(value: str) -> set[str]:
    return {
        item.strip()
        for item in str(value or "").replace(",", "|").split("|")
        if item.strip()
    }


def _mollama_source_allowed(source: str, library_membership: str) -> bool:
    memberships = {item.lower() for item in _split_values(library_membership)}
    if memberships & {"experimental", "commercial"}:
        return True
    normalized = str(source or "").lower()
    return any(
        token in normalized
        for token in ("pubchem", "chemspider", "fragment")
    )


def _mollama_eligibility(
    canonical_smiles: str,
    source: str,
    library_membership: str,
    cfg: Config,
) -> tuple[bool, str]:
    if not _mollama_source_allowed(source, library_membership):
        return False, "source_not_allowed_for_mollama"
    mol = Chem.MolFromSmiles(canonical_smiles)
    if mol is None:
        return False, "rdkit_parse_failure"
    molecular_weight = float(Descriptors.MolWt(mol))
    if molecular_weight < float(cfg.MW_MIN) or molecular_weight > float(cfg.MW_MAX):
        return False, "molecular_weight_out_of_range"
    return True, "eligible"


def quantum_record_sha256(canonical_smiles: str, entry: Mapping) -> str:
    """Fingerprint exactly the raw record certified for Uni-Mol2 training.

    Callers reach this function only after the shared-cache identity and the
    certification target have been checked. Hash the exact certified string;
    re-running m2 resonance normalization here would duplicate the structure
    gate for every quantum row during both publication and consumption.
    """
    certified_smiles = str(canonical_smiles).strip()
    if not certified_smiles:
        raise TrainingCertificationError(
            "cannot fingerprint a quantum record with empty canonical SMILES"
        )
    status = "failed" if entry.get("status") == "failed" else "complete"
    payload = {
        "mol_id": str(entry.get("mol_id", "")),
        "canonical_smiles": certified_smiles,
        "head_type": int(entry.get("head_type", 0)),
        "status": status,
        "reason": str(entry.get("reason", "")) if status == "failed" else "",
        "props": entry.get("props", {}) if status == "complete" else {},
        "d3d": entry.get("d3d", {}) if status == "complete" else {},
        "molden_metadata": (
            entry.get("molden_metadata", {}) if status == "complete" else {}
        ),
    }
    return _canonical_json_sha256(payload)


def _cache_by_mol_id(cache: Mapping[str, Mapping]) -> dict[str, tuple[str, Mapping]]:
    """Project a cache export by its already enforced SQLite identity key.

    ``SharedQuantumCache`` derives and validates ``mol_id`` on every write.
    Re-running the comparatively expensive resonance canonicalizer for every
    row here would duplicate that write-boundary contract.  The parallel final
    structure gate below independently checks each certified target SMILES
    against the stored ID before publication.
    """
    result: dict[str, tuple[str, Mapping]] = {}
    for smiles, entry in cache.items():
        if not isinstance(entry, Mapping):
            continue
        canonical = str(smiles).strip()
        stored = str(entry.get("mol_id", "")).strip()
        if not canonical or not is_molecule_id(stored):
            raise TrainingCertificationError(
                "shared cache contains a missing SMILES or non-current mol_id "
                f"during certification: {stored!r}"
            )
        if stored in result:
            raise TrainingCertificationError(
                f"duplicate shared-cache mol_id during certification: {stored}"
            )
        result[stored] = (canonical, entry)
    return result


def _quantum_status(action: str, cache_record) -> tuple[str, str, str]:
    if action == "level1":
        return "repair_level1_pending", "", "repair_level1_pending"
    if action == "level2":
        return "repair_level2_pending", "", "repair_level2_pending"
    if cache_record is None:
        return "missing", "", "missing"
    smiles, entry = cache_record
    if entry.get("status") == "failed":
        return "failed", "", "failed"
    props = entry.get("props")
    if not isinstance(props, dict) or not props:
        return "incomplete", "", "incomplete"
    if not isinstance(entry.get("d3d"), dict) or not entry.get("d3d"):
        return "incomplete", "", "incomplete"
    issue = quantum_property_issue(props)
    if issue is not None:
        return "invalid_quantum_labels", "", issue
    return "complete_valid", quantum_record_sha256(smiles, entry), "eligible"


def _pool_fingerprint(pool_rows: list[dict]) -> str:
    payload = []
    for row in pool_rows:
        payload.append({
            "mol_id": str(row.get("mol_id", "")),
            "canonical_smiles": str(
                row.get("canonical_smiles") or row.get("smiles") or ""
            ),
            "head_type": str(row.get("head_type", row.get("head", ""))),
            "source": str(row.get("source", "")),
            "library_membership": str(row.get("library_membership", "")),
        })
    return _canonical_json_sha256(sorted(payload, key=lambda row: row["mol_id"]))


def _registry_fingerprint(registry_rows: Mapping[str, Mapping]) -> str:
    payload = {
        str(mol_id_value): dict(row)
        for mol_id_value, row in sorted(registry_rows.items())
    }
    return _canonical_json_sha256(payload)


def _source_counts(records: list[dict], eligible_field: str) -> dict[str, int]:
    counts = Counter()
    for record in records:
        if record[eligible_field] != "true":
            continue
        memberships = {
            item.lower() for item in _split_values(record["library_membership"])
        }
        source = record["source"].lower()
        if "experimental" in memberships:
            counts["experimental"] += 1
        if "commercial" in memberships:
            counts["commercial"] += 1
        if "pubchem" in source:
            counts["pubchem"] += 1
        if "chemspider" in source:
            counts["chemspider"] += 1
        if "fragment" in source:
            counts["fragment"] += 1
        if "mollama" in source:
            counts["mollama_generated_overlap"] += 1
        if "rgroup" in source:
            counts["rgroup_generated_overlap"] += 1
        if memberships == {"cache"}:
            counts["cache_only"] += 1
    return dict(sorted(counts.items()))


def publish_training_certification(
    *,
    registry_rows: Mapping[str, Mapping],
    pool_rows: Iterable[Mapping],
    cache: Mapping[str, Mapping],
    target_plan_path: Path,
    root: Path | None = None,
    scan_id: str | None = None,
    created_at: str | None = None,
    validation_workers: int = 1,
    reference_roots: Iterable[Path] | None = None,
    keep_unreferenced: int = DEFAULT_UNREFERENCED_RETENTION,
) -> dict:
    """Publish or reuse one semantic full-scan certification snapshot."""
    resolved_root = Path(root) if root is not None else training_certification_root()
    resolved_root.mkdir(parents=True, exist_ok=True)
    created_at = created_at or datetime.now(timezone.utc).isoformat()
    if scan_id is None:
        scan_id = next_output_name(resolved_root, "scan")
    if Path(scan_id).name != scan_id or not scan_id.startswith("scan_"):
        raise TrainingCertificationError(f"invalid certification scan_id: {scan_id!r}")
    final_root = resolved_root / scan_id
    if final_root.exists():
        raise FileExistsError(f"training certification already exists: {final_root}")

    pool_rows = [dict(row) for row in pool_rows]
    pool_by_id = {str(row.get("mol_id", "")): row for row in pool_rows}
    if "" in pool_by_id:
        raise TrainingCertificationError("full-scan pool contains a missing mol_id")
    plan_rows = _read_csv(Path(target_plan_path))
    cache_by_id = _cache_by_mol_id(cache)

    grouped: dict[str, list[dict]] = {}
    for row in plan_rows:
        target_id = str(row.get("target_mol_id", "")).strip()
        role = str(row.get("role", "")).strip()
        if not target_id or role in {"error", "unresolved"}:
            continue
        grouped.setdefault(target_id, []).append(dict(row))

    validation_workers = max(1, int(validation_workers))
    prepared_targets: list[tuple[str, list[dict], dict, str]] = []
    for target_id, members in sorted(grouped.items()):
        survivors = [row for row in members if row.get("role") == "survivor"]
        if len(survivors) != 1:
            raise TrainingCertificationError(
                f"target plan must have exactly one survivor for {target_id}"
            )
        survivor = survivors[0]
        target_smiles = str(survivor.get("target_smiles", "")).strip()
        if not target_smiles:
            raise TrainingCertificationError(
                f"target plan contains an empty target SMILES: {target_id}"
            )
        prepared_targets.append((target_id, members, survivor, target_smiles))

    cfg = Config()
    validation_started = time.perf_counter()
    target_smiles_values = [item[3] for item in prepared_targets]

    if validation_workers == 1:
        validations = [
            validate_candidate_smiles(
                smiles,
                source="repair_full_scan_certification",
                cfg=cfg,
            )
            for smiles in target_smiles_values
        ]
    else:
        chunksize = max(
            1,
            len(target_smiles_values) // (validation_workers * 8),
        )
        with ProcessPoolExecutor(
            max_workers=validation_workers,
            initializer=_initialize_validation_worker,
        ) as executor:
            validations = list(executor.map(
                _validate_certification_target_process,
                target_smiles_values,
                chunksize=chunksize,
            ))
    print(
        "Training certification structure gate: "
        f"molecules={len(prepared_targets)} workers={validation_workers} "
        f"elapsed={time.perf_counter() - validation_started:.1f}s"
    )

    certified_records: list[dict] = []
    certified_by_id: dict[str, dict] = {}
    for prepared, validation in zip(prepared_targets, validations, strict=True):
        target_id, members, survivor, target_smiles = prepared
        if (
            validation.status != "accepted"
            or validation.mol_id != target_id
            or validation.canonical_smiles != target_smiles
            or int(validation.head_type) not in (1, 2, 3, 4)
        ):
            raise TrainingCertificationError(
                "full scan produced a target that does not pass the final "
                f"structure gate: {target_id}: {validation.rule}: {validation.reason}"
            )

        source_ids = {
            str(row.get("member_mol_id", "")).strip()
            for row in members
            if str(row.get("member_mol_id", "")).strip()
        }
        pending_source_ids = list(sorted(source_ids | {target_id}))
        while pending_source_ids:
            source_id = pending_source_ids.pop()
            registry_row = registry_rows.get(source_id, {})
            for merged_id in _split_values(registry_row.get("merged_source_ids", "")):
                if merged_id not in source_ids:
                    source_ids.add(merged_id)
                    pending_source_ids.append(merged_id)
        sources: set[str] = set()
        memberships: set[str] = set()
        for source_id in sorted(source_ids | {target_id}):
            pool_row = pool_by_id.get(source_id, {})
            registry_row = registry_rows.get(source_id, {})
            sources.update(_split_values(
                pool_row.get("source")
                or registry_row.get("source")
                or ""
            ))
            memberships.update(_split_values(
                pool_row.get("library_membership")
                or registry_row.get("library_membership")
                or ""
            ))
        if not sources:
            sources.add(str(survivor.get("member_source", "")) or "Unknown")
        if not memberships:
            memberships.add("cache")
        source_text = "|".join(sorted(sources))
        membership_text = "|".join(sorted(memberships))
        action = str(survivor.get("member_action", "unchanged")) or "unchanged"
        repair_tag = str(survivor.get("member_tag", ""))
        identity_changed = str(survivor.get("identity_changed", "")).lower() == "true"
        identity_status = (
            "certified_repaired_target" if identity_changed else "certified"
        )
        quantum_status, quantum_sha, unimol2_reason = _quantum_status(
            action,
            cache_by_id.get(target_id),
        )
        mollama_eligible, mollama_reason = _mollama_eligibility(
            target_smiles,
            source_text,
            membership_text,
            cfg,
        )
        unimol2_eligible = quantum_status == "complete_valid"
        record = {
            "mol_id": target_id,
            "canonical_smiles": target_smiles,
            "head_type": str(int(validation.head_type)),
            "source": source_text,
            "library_membership": membership_text,
            "source_mol_ids": "|".join(sorted(source_ids)),
            "identity_status": identity_status,
            "repair_action": action,
            "repair_tag": repair_tag,
            "quantum_status": quantum_status,
            "quantum_record_sha256": quantum_sha,
            "mollama_eligible": _bool_text(mollama_eligible),
            "unimol2_eligible": _bool_text(unimol2_eligible),
            "mollama_reason": mollama_reason,
            "unimol2_reason": unimol2_reason,
        }
        certified_records.append(record)
        certified_by_id[target_id] = record

    audit_rows: list[dict] = []
    planned_source_ids: set[str] = set()
    for row in plan_rows:
        source_id = str(row.get("member_mol_id", "")).strip()
        target_id = str(row.get("target_mol_id", "")).strip()
        planned_source_ids.add(source_id)
        pool_row = pool_by_id.get(source_id, {})
        registry_row = registry_rows.get(source_id, {})
        final_record = certified_by_id.get(target_id)
        role = str(row.get("role", ""))
        reason = str(row.get("target_error", ""))
        if (
            not reason
            and final_record is not None
            and final_record["quantum_status"] == "invalid_quantum_labels"
        ):
            reason = final_record["unimol2_reason"]
        identity_status = (
            final_record["identity_status"]
            if final_record is not None
            else ("unresolved" if role == "unresolved" else "error")
        )
        audit_rows.append({
            "source_mol_id": source_id,
            "target_mol_id": target_id,
            "target_smiles": str(row.get("target_smiles", "")),
            "source": str(
                pool_row.get("source")
                or registry_row.get("source")
                or row.get("member_source", "")
            ),
            "library_membership": str(
                pool_row.get("library_membership")
                or registry_row.get("library_membership", "")
            ),
            "role": role,
            "repair_action": str(row.get("member_action", "")),
            "repair_tag": str(row.get("member_tag", "")),
            "identity_status": identity_status,
            "quantum_status": (
                final_record["quantum_status"] if final_record else "not_certified"
            ),
            "final_mollama_eligible": (
                final_record["mollama_eligible"] if final_record else "false"
            ),
            "final_unimol2_eligible": (
                final_record["unimol2_eligible"] if final_record else "false"
            ),
            "reason": reason,
        })

    for source_id, registry_row in sorted(registry_rows.items()):
        if source_id in planned_source_ids:
            continue
        target_status = str(registry_row.get("target_status", ""))
        action = str(registry_row.get("effective_tag", ""))
        if target_status not in {"excluded", "unresolved", "error", "duplicate"}:
            continue
        audit_rows.append({
            "source_mol_id": source_id,
            "target_mol_id": str(registry_row.get("target_mol_id", "")),
            "target_smiles": str(registry_row.get("target_smiles", "")),
            "source": str(registry_row.get("source", "")),
            "library_membership": str(registry_row.get("library_membership", "")),
            "role": target_status,
            "repair_action": "exclude" if target_status == "excluded" else "unresolved",
            "repair_tag": action,
            "identity_status": target_status,
            "quantum_status": "not_certified",
            "final_mollama_eligible": "false",
            "final_unimol2_eligible": "false",
            "reason": str(
                registry_row.get("target_error")
                or registry_row.get("failure_reason")
                or action
            ),
        })

    staging = Path(tempfile.mkdtemp(prefix=f".{scan_id}_", dir=resolved_root))
    try:
        records_path = staging / CERTIFIED_IDENTITIES_FILE
        audit_path = staging / CERTIFICATION_AUDIT_FILE
        _write_csv(records_path, certified_records, CERTIFIED_FIELDS)
        _write_csv(audit_path, audit_rows, AUDIT_FIELDS)
        quantum_counts = Counter(row["quantum_status"] for row in certified_records)
        manifest = {
            "contract": TRAINING_CERTIFICATION_CONTRACT,
            "scan_id": scan_id,
            "created_at": created_at,
            "identity_version": IDENTITY_VERSION,
            "identity_contract": IDENTITY_CONTRACT,
            "quantum_signature": current_quantum_signature(),
            "records_file": CERTIFIED_IDENTITIES_FILE,
            "records_sha256": _sha256_file(records_path),
            "audit_file": CERTIFICATION_AUDIT_FILE,
            "audit_sha256": _sha256_file(audit_path),
            "target_plan_sha256": _sha256_file(Path(target_plan_path)),
            "registry_fingerprint": _registry_fingerprint(registry_rows),
            "pool_fingerprint": _pool_fingerprint(pool_rows),
            "certified_identity_fingerprint": _canonical_json_sha256(
                [row["mol_id"] for row in certified_records]
            ),
            "mollama_identity_fingerprint": _canonical_json_sha256(
                [
                    row["mol_id"] for row in certified_records
                    if row["mollama_eligible"] == "true"
                ]
            ),
            "unimol2_identity_fingerprint": _canonical_json_sha256(
                [
                    row["mol_id"] for row in certified_records
                    if row["unimol2_eligible"] == "true"
                ]
            ),
            "counts": {
                "pool_rows": len(pool_rows),
                "target_plan_rows": len(plan_rows),
                "registry_rows": len(registry_rows),
                "certified_identities": len(certified_records),
                "audit_rows": len(audit_rows),
                "mollama_eligible": sum(
                    row["mollama_eligible"] == "true" for row in certified_records
                ),
                "unimol2_eligible": sum(
                    row["unimol2_eligible"] == "true" for row in certified_records
                ),
                "quantum_status": dict(sorted(quantum_counts.items())),
                "mollama_sources": _source_counts(
                    certified_records, "mollama_eligible"
                ),
                "unimol2_sources": _source_counts(
                    certified_records, "unimol2_eligible"
                ),
            },
        }
        manifest["semantic_fingerprint"] = _semantic_manifest_fingerprint(
            manifest
        )
        _atomic_json(staging / MANIFEST_FILE, manifest)

        existing_manifests, _ = _snapshot_manifests(resolved_root)
        candidate_semantic = manifest["semantic_fingerprint"]
        matching_ids = [
            existing_scan_id
            for existing_scan_id, existing_manifest in existing_manifests.items()
            if _semantic_manifest_fingerprint(existing_manifest)
            == candidate_semantic
        ]
        latest_pointer = _load_latest_pointer(resolved_root)
        latest_scan_id = (
            str(latest_pointer["scan_id"])
            if latest_pointer is not None else ""
        )
        matching_ids.sort(
            key=lambda value: (value == latest_scan_id, value),
            reverse=True,
        )
        reused_scan_id = ""
        reused_manifest: dict = {}
        for existing_scan_id in matching_ids:
            existing_root = resolved_root / existing_scan_id
            existing_manifest = existing_manifests[existing_scan_id]
            try:
                _verify_snapshot_files(existing_root, existing_manifest)
            except TrainingCertificationError:
                continue
            reused_scan_id = existing_scan_id
            reused_manifest = existing_manifest
            break

        latest_path = resolved_root / "latest.json"
        if reused_scan_id:
            reused_root = resolved_root / reused_scan_id
            reused_manifest_path = reused_root / MANIFEST_FILE
            reused_manifest_sha = _sha256_file(reused_manifest_path)
            pointer_updated_at = created_at
            if (
                latest_pointer is not None
                and latest_scan_id == reused_scan_id
            ):
                pointer_updated_at = str(
                    latest_pointer.get("updated_at")
                    or reused_manifest.get("created_at")
                    or created_at
                )
            _atomic_json(latest_path, {
                "contract": TRAINING_CERTIFICATION_CONTRACT,
                "scan_id": reused_scan_id,
                "manifest": f"{reused_scan_id}/{MANIFEST_FILE}",
                "manifest_sha256": reused_manifest_sha,
                "updated_at": pointer_updated_at,
                "last_verified_at": created_at,
            })
            shutil.rmtree(staging, ignore_errors=True)
            prune_result = prune_training_certification_snapshots(
                root=resolved_root,
                latest_scan_id=reused_scan_id,
                reference_roots=reference_roots,
                keep_unreferenced=keep_unreferenced,
            )
            return reused_manifest | {
                "manifest_sha256": reused_manifest_sha,
                "snapshot_dir": str(reused_root),
                "publication_status": "reused",
                "candidate_scan_id": scan_id,
                "last_verified_at": created_at,
                "prune_result": prune_result,
            }

        os.replace(staging, final_root)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    manifest_path = final_root / MANIFEST_FILE
    manifest_sha = _sha256_file(manifest_path)
    latest_path = resolved_root / "latest.json"
    _atomic_json(latest_path, {
        "contract": TRAINING_CERTIFICATION_CONTRACT,
        "scan_id": scan_id,
        "manifest": f"{scan_id}/{MANIFEST_FILE}",
        "manifest_sha256": manifest_sha,
        "updated_at": created_at,
        "last_verified_at": created_at,
    })
    prune_result = prune_training_certification_snapshots(
        root=resolved_root,
        latest_scan_id=scan_id,
        reference_roots=reference_roots,
        keep_unreferenced=keep_unreferenced,
    )
    return manifest | {
        "manifest_sha256": manifest_sha,
        "snapshot_dir": str(final_root),
        "publication_status": "published",
        "candidate_scan_id": scan_id,
        "last_verified_at": created_at,
        "prune_result": prune_result,
    }


def load_training_certification(
    *,
    root: Path | None = None,
    scan_id: str | None = None,
) -> TrainingCertificationSnapshot:
    resolved_root = Path(root) if root is not None else training_certification_root()
    if scan_id is None:
        latest_path = (
            resolved_root / "latest.json"
            if root is not None else training_certification_latest_path()
        )
        if not latest_path.is_file():
            raise TrainingCertificationError(
                "No repair full-scan training certification exists. Run "
                "python -m pool_bo.scripts.repair_dataset scan --full first."
            )
        try:
            latest = json.loads(latest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise TrainingCertificationError(
                f"training certification latest pointer is unreadable: {error}"
            ) from error
        if latest.get("contract") != TRAINING_CERTIFICATION_CONTRACT:
            raise TrainingCertificationError("training certification pointer contract mismatch")
        scan_id = str(latest.get("scan_id", ""))
        expected_manifest_sha = str(latest.get("manifest_sha256", ""))
    else:
        expected_manifest_sha = ""
    if Path(scan_id).name != scan_id or not scan_id.startswith("scan_"):
        raise TrainingCertificationError(f"invalid certification scan_id: {scan_id!r}")
    snapshot_root = resolved_root / scan_id
    manifest_path = snapshot_root / MANIFEST_FILE
    if not manifest_path.is_file():
        raise TrainingCertificationError(
            f"training certification manifest is missing: {manifest_path}"
        )
    observed_manifest_sha = _sha256_file(manifest_path)
    if expected_manifest_sha and observed_manifest_sha != expected_manifest_sha:
        raise TrainingCertificationError("training certification manifest checksum mismatch")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise TrainingCertificationError(
            f"training certification manifest is unreadable: {error}"
        ) from error
    expected_contract = {
        "contract": TRAINING_CERTIFICATION_CONTRACT,
        "scan_id": scan_id,
        "identity_version": IDENTITY_VERSION,
        "identity_contract": IDENTITY_CONTRACT,
    }
    mismatches = {
        key: {"observed": manifest.get(key), "expected": value}
        for key, value in expected_contract.items()
        if manifest.get(key) != value
    }
    if mismatches:
        raise TrainingCertificationError(
            f"training certification contract mismatch: {mismatches}"
        )
    records_path = snapshot_root / str(manifest.get("records_file", ""))
    audit_path = snapshot_root / str(manifest.get("audit_file", ""))
    if _sha256_file(records_path) != manifest.get("records_sha256"):
        raise TrainingCertificationError("certified identity checksum mismatch")
    if _sha256_file(audit_path) != manifest.get("audit_sha256"):
        raise TrainingCertificationError("certification audit checksum mismatch")
    records = _read_csv(records_path)
    seen: set[str] = set()
    normalized_records: list[dict] = []
    for row in records:
        mol_id_value = str(row.get("mol_id", "")).strip()
        smiles = str(row.get("canonical_smiles", "")).strip()
        if not is_molecule_id(mol_id_value) or not smiles:
            raise TrainingCertificationError(
                f"certified identity row is incomplete: {mol_id_value!r}"
            )
        if mol_id_value in seen:
            raise TrainingCertificationError(
                f"duplicate mol_id in training certification: {mol_id_value}"
            )
        seen.add(mol_id_value)
        normalized = dict(row)
        normalized["canonical_smiles"] = smiles
        normalized["head_type"] = int(row.get("head_type", 0))
        if normalized["head_type"] not in (1, 2, 3, 4):
            raise TrainingCertificationError(
                f"invalid certified head_type for {mol_id_value}"
            )
        normalized["mollama_eligible"] = _parse_bool(
            row.get("mollama_eligible"),
            field="mollama_eligible",
            mol_id_value=mol_id_value,
        )
        normalized["unimol2_eligible"] = _parse_bool(
            row.get("unimol2_eligible"),
            field="unimol2_eligible",
            mol_id_value=mol_id_value,
        )
        normalized_records.append(normalized)
    if len(normalized_records) != int(
        manifest.get("counts", {}).get("certified_identities", -1)
    ):
        raise TrainingCertificationError(
            "training certification count does not match its manifest"
        )
    return TrainingCertificationSnapshot(
        scan_id=scan_id,
        root=snapshot_root,
        manifest=manifest,
        records=tuple(normalized_records),
        manifest_sha256=observed_manifest_sha,
    )


def load_mollama_training_records(
    snapshot: TrainingCertificationSnapshot | None = None,
) -> tuple[list[dict], TrainingCertificationSnapshot]:
    snapshot = snapshot or load_training_certification()
    records = [dict(row) for row in snapshot.records if row["mollama_eligible"]]
    commercial = [
        row for row in records
        if "commercial" in {
            item.lower() for item in _split_values(row["library_membership"])
        }
    ]
    if not commercial:
        raise TrainingCertificationError(
            "latest full-scan certification has no MoLlama-eligible commercial "
            "identity; refresh/import the commercial library and scan --full"
        )
    return records, snapshot


def load_unimol2_training_record_map(
    snapshot: TrainingCertificationSnapshot | None = None,
) -> tuple[dict[str, dict], TrainingCertificationSnapshot]:
    snapshot = snapshot or load_training_certification()
    observed_signature = str(snapshot.manifest.get("quantum_signature", ""))
    expected_signature = current_quantum_signature()
    if observed_signature != expected_signature:
        raise TrainingCertificationError(
            "training certification quantum signature is stale: "
            f"{observed_signature} != {expected_signature}; run scan --full"
        )
    records = {
        str(row["mol_id"]): dict(row)
        for row in snapshot.records
        if row["unimol2_eligible"]
    }
    return records, snapshot
