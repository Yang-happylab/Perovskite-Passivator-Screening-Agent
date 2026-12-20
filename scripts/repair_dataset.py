#!/usr/bin/env python3
"""Unified two-level repair workflow for the shared virtual/commercial pool.

Commands:
    snapshot   Save the current CSV/cache as *_pre rollback files.
    scan       Merge deterministic audits, anomalies, and manual tags.
    plan_targets  Precompute repaired identities and duplicate leaders.
    status     Summarize registry states and effective actions.
    execute    Run level 1 (Multiwfn only) or level 2 (full recompute).
    finalize   Remove manually excluded molecules from active CSV/cache.
    verify     Re-scan and report unresolved active candidates.

All mutating commands are dry-run unless --execute is supplied.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from rdkit import Chem


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from pool_bo.config import Config
from pool_bo.generation.charge_normalization import (
    analyze_head_priority_proton_transfer,
    analyze_internal_proton_transfer,
    analyze_misprotonated_guanidinium,
    analyze_spurious_protonation,
    formal_net_charge,
    preview_zwitterion_protonation,
)
from pool_bo.generation.smiles_utils import (
    classify_cationic_head_type,
    is_mono_salt,
    strip_counterions,
)
from pool_bo.generation.molecule_identity import (
    canonical_identity_smiles,
    entry_molecule_id,
    is_molecule_id,
    molecule_id,
    structure_path,
    xtb_output_dir,
)
from pool_bo.generation.quantum_cache import SharedQuantumCache
from pool_bo.training_certification import publish_training_certification
from pool_bo.quantum.multiwfn_descriptors import (
    VOLPOL_DESCRIPTOR_KEYS,
    build_volpol_metadata,
)
from pool_bo.scripts import multiwfn_repair
from pool_bo.paths import (
    virtual_library_path,
    shared_quantum_cache_path,
    shared_quantum_structures_dir,
    shared_quantum_xtb_dir,
    integrity_path,
    repair_manual_curation_path,
    repair_registry_path,
    repair_snapshot_dir,
)
DATA = ROOT / "data"
INTEGRITY = integrity_path()
SNAPSHOTS = repair_snapshot_dir()
POOL_CSV = virtual_library_path()
POOL_CSV_PRE = SNAPSHOTS / "virtual_library_pre.csv"
CACHE = shared_quantum_cache_path()
CACHE_PRE = SNAPSHOTS / "shared_quantum_cache_pre.sqlite"
REGISTRY = repair_registry_path()
CURATION = repair_manual_curation_path()
CURATION_PRE = SNAPSHOTS / "repair_manual_curation_pre.csv"
ANOMALY = INTEGRITY / "anomaly_report.json"
AUDIT_CSV = INTEGRITY / "volpol_integrity_audit.csv"
EXCLUDED_CSV = INTEGRITY / "excluded_molecules.csv"
FAILURES_JSON = INTEGRITY / "repair_dataset_failures.json"
TARGET_PLAN_CSV = INTEGRITY / "repair_target_plan.csv"
TARGET_MERGE_CSV = INTEGRITY / "repair_target_merge_audit.csv"

DEFAULT_SCAN_WORKERS = min(12, max(1, os.cpu_count() or 1))
_PROCESS_SCAN_CONFIG: Config | None = None

TASKS = ("ESP", "ALIE", "VolPol", "ADCH", "Fukui")
TASK_PREFIXES = {
    "ESP": ("mwfn_ESP_",),
    "ALIE": ("mwfn_ALIE_",),
    "VolPol": ("mwfn_Vol_", "mwfn_Pol_"),
    "ADCH": ("mwfn_ADCH_",),
    "Fukui": ("mwfn_f_plus_", "mwfn_f_minus_", "mwfn_f_zero_", "mwfn_Dualf_"),
}
TASK_MIN_KEYS = {"ESP": 4, "ALIE": 3, "VolPol": 8, "ADCH": 2, "Fukui": 4}
FAILED_EXECUTION_STATUSES = {"failed", "failed_deferred"}
TERMINAL_EXECUTION_STATUSES = {
    "repaired",
    "merged_duplicate",
    "pending_exclusion",
    "excluded",
}
TERMINAL_TARGET_STATUSES = {"duplicate", "excluded"}
LEVEL1_ESCALATION_TAG = "full_recompute_after_level1_failure"
PERMANENT_MOLDEN_OCCUPATION_FAILURE_TAG = (
    "permanent_molden_occupation_failure"
)
EXCLUDE_MOLDEN_OCCUPATION_FAILURE_TAG = "exclude_molden_occupation_failure"
PERMANENT_MULTIWFN_DESCRIPTOR_FAILURE_TAG = (
    "permanent_multiwfn_descriptor_failure"
)
EXCLUDE_MULTIWFN_DESCRIPTOR_FAILURE_TAG = (
    "exclude_multiwfn_descriptor_failure"
)
PERMANENT_CONFORMER_FAILURE_TAG = "permanent_conformer_failure"

EXCLUDE_TAGS = {
    "quarantine_discard",
    "compute_charge0_separately",
    "exclude_conformer_failure",
    "exclude_invalid_structure",
    "exclude_isotope",
    EXCLUDE_MOLDEN_OCCUPATION_FAILURE_TAG,
    EXCLUDE_MULTIWFN_DESCRIPTOR_FAILURE_TAG,
    "exclude_radical",
    "exclude_charge",
    "exclude_smiles",
    "exclude_manual",
}
LEVEL1_TAGS = {"repair_multiwfn"}
LEVEL2_TAGS = {
    LEVEL1_ESCALATION_TAG,
    "recompute_full",
    "protonate_anion_then_recompute",
    "repair_smiles_then_recompute",
    "strip_counterions_then_recompute",
    "relocate_guanidinium_proton_then_recompute",
    "transfer_proton_to_higher_priority_head_then_recompute",
    "normalize_mixed_internal_salt_then_recompute",
    "remove_spurious_protonation_then_recompute",
    "transfer_internal_proton_then_recompute",
}
UNRESOLVED_TAGS = {"", "manual_review", "verify_radicals"}

REGISTRY_FIELDS = [
    "mol_id",
    "smiles",
    "source",
    "library_membership",
    "head_type",
    "detected_issues",
    "molden_status",
    "auto_tag",
    "manual_tag",
    "effective_tag",
    "tag_source",
    "tag_conflict",
    "needs_manual",
    "execution_status",
    "failure_reason",
    "failure_tag",
    "molden_etemp_k",
    "molden_occupation_mode",
    "molden_temperature_attempts",
    "corrected_smiles",
    "target_smiles",
    "target_mol_id",
    "target_status",
    "target_error",
    "duplicate_of_mol_id",
    "merged_source_ids",
    "previous_mol_id",
    "updated_at",
]


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def load_json(path: Path, default):
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def shared_cache() -> SharedQuantumCache:
    """Return the configured shared-cache handle (overridable in tests)."""
    return SharedQuantumCache(CACHE)


def atomic_json(path: Path, payload) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_cache() -> dict:
    cache = dict(shared_cache().entries())
    for entry in cache.values():
        metadata = entry.get("molden_metadata")
        if isinstance(metadata, dict) and isinstance(metadata.get("volpol_metadata"), dict):
            entry["volpol_metadata"] = dict(metadata["volpol_metadata"])
    return cache


def sorted_cache(cache: dict) -> dict:
    return dict(sorted(
        cache.items(),
        key=lambda item: entry_molecule_id(item[0], item[1])
        if isinstance(item[1], dict) else item[0],
    ))


def save_cache(cache: dict) -> None:
    shared_cache().replace_entries(sorted_cache(cache), remove_missing=True)


def _validate_registry_identity(mol_id: str, row: dict, *, context: str) -> None:
    if not is_molecule_id(mol_id):
        raise ValueError(f"{context} has a non-current mol_id: {mol_id!r}")
    stored = str(row.get("mol_id", mol_id)).strip()
    smiles = str(row.get("smiles", "")).strip()
    canonical = canonical_identity_smiles(smiles)
    if stored != mol_id or smiles != canonical or molecule_id(canonical) != mol_id:
        raise ValueError(f"{context} violates the current primary identity: {mol_id}")
    try:
        head_type = int(str(row.get("head_type", "")).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context} has no valid head_type: {mol_id}") from exc
    if head_type not in {1, 2, 3, 4}:
        raise ValueError(f"{context} has unsupported head_type={head_type}: {mol_id}")

    target_id = str(row.get("target_mol_id", "")).strip()
    target_smiles = str(row.get("target_smiles", "")).strip()
    if target_id:
        if not is_molecule_id(target_id) or not target_smiles:
            raise ValueError(f"{context} has an incomplete target identity: {mol_id}")
        target_canonical = canonical_identity_smiles(target_smiles)
        if target_smiles != target_canonical or molecule_id(target_canonical) != target_id:
            raise ValueError(f"{context} target identity is inconsistent: {mol_id}")
    for field in ("duplicate_of_mol_id", "previous_mol_id"):
        reference = str(row.get(field, "")).strip()
        if reference and not is_molecule_id(reference):
            raise ValueError(f"{context} has a non-current {field}: {reference!r}")
    merged = str(row.get("merged_source_ids", "")).strip()
    for reference in filter(None, merged.split("|")):
        if not is_molecule_id(reference):
            raise ValueError(
                f"{context} has a non-current merged_source_id: {reference!r}"
            )


def _validate_registry_rows(rows: dict[str, dict], *, context: str) -> None:
    """Validate every registry key/value identity before any durable write."""

    for mol_id in sorted(rows):
        _validate_registry_identity(mol_id, rows[mol_id], context=context)


def _rekey_registry_row(
    rows: dict[str, dict],
    *,
    old_mol_id: str,
    new_mol_id: str,
    row: dict,
) -> None:
    """Move one successfully retargeted row to its current primary key."""

    if rows.get(old_mol_id) is not row:
        raise ValueError(
            f"Repair registry source key does not reference the repaired row: "
            f"{old_mol_id}"
        )
    if old_mol_id == new_mol_id:
        return
    collision = rows.get(new_mol_id)
    if collision is not None and collision is not row:
        raise ValueError(
            f"Repair registry target key already exists: {new_mol_id}"
        )
    del rows[old_mol_id]
    rows[new_mol_id] = row


def load_registry() -> dict[str, dict]:
    if not REGISTRY.is_file():
        return {}
    with REGISTRY.open(encoding="utf-8", newline="") as handle:
        rows = {}
        for position, row in enumerate(csv.DictReader(handle), 2):
            mol_id = str(row.get("mol_id", "")).strip()
            _validate_registry_identity(
                mol_id, row, context=f"Repair registry row {position}"
            )
            if mol_id in rows:
                raise ValueError(f"Repair registry contains duplicate mol_id: {mol_id}")
            rows[mol_id] = row
        return rows


def save_registry(rows: dict[str, dict]) -> None:
    INTEGRITY.mkdir(parents=True, exist_ok=True)
    _validate_registry_rows(rows, context="Repair registry write")
    tmp = REGISTRY.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REGISTRY_FIELDS)
        writer.writeheader()
        for mol_id in sorted(rows):
            writer.writerow({field: rows[mol_id].get(field, "") for field in REGISTRY_FIELDS})
    os.replace(tmp, REGISTRY)


def is_terminal_row(row: dict) -> bool:
    return (
        str(row.get("execution_status", "") or "") in TERMINAL_EXECUTION_STATUSES
        or str(row.get("target_status", "") or "") in TERMINAL_TARGET_STATUSES
    )


def reopen_repaired_volpol_status(status: str, issues: set[str]) -> str:
    """Reopen a prior success when the current full audit still doubts VolPol."""
    if str(status) == "repaired" and "volpol_audit" in issues:
        return "pending"
    return str(status)


def is_unresolved_row(row: dict) -> bool:
    action = action_for_row(row)
    status = row.get("execution_status", "pending")
    target_status = row.get("target_status", "")
    if target_status == "duplicate":
        return False
    return (
        action == "unresolved"
        or bool(row.get("tag_conflict"))
        or target_status == "error"
        or status in FAILED_EXECUTION_STATUSES
        or (action in {"level1", "level2"} and status != "repaired")
    )


def load_manual_tags() -> dict[str, dict]:
    if not CURATION.is_file():
        return {}
    with CURATION.open(encoding="utf-8", newline="") as handle:
        rows: dict[str, dict] = {}
        for position, row in enumerate(csv.DictReader(handle), 2):
            mol_id = str(row.get("mol_id", "")).strip()
            if not is_molecule_id(mol_id):
                raise ValueError(
                    f"Repair curation row {position} has a non-current mol_id: {mol_id!r}"
                )
            if mol_id in rows:
                raise ValueError(f"Repair curation contains duplicate mol_id: {mol_id}")
            canonical_value = str(row.get("canonical_smiles", "")).strip()
            if canonical_value:
                canonical = canonical_identity_smiles(canonical_value)
                if canonical_value != canonical or molecule_id(canonical) != mol_id:
                    raise ValueError(
                        f"Repair curation row {position} identity does not match canonical SMILES"
                    )
            rows[mol_id] = row
        return rows


def load_pool_rows(
    *,
    validate_identity: bool = True,
) -> tuple[list[dict], list[str]]:
    with POOL_CSV.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fields = list(reader.fieldnames or [])
    required = {"mol_id", "canonical_smiles", "head_type"}
    missing = sorted(required - set(fields))
    if missing:
        raise ValueError(f"Virtual library is missing current identity columns: {missing}")
    seen: set[str] = set()
    for position, row in enumerate(rows, 2):
        smiles = str(row.get("canonical_smiles", "")).strip()
        stored = str(row.get("mol_id", "")).strip()
        if not smiles or not is_molecule_id(stored):
            raise ValueError(
                f"Virtual library row {position} violates the current identity contract"
            )
        if validate_identity:
            canonical = canonical_identity_smiles(smiles)
            expected = molecule_id(canonical)
            if smiles != canonical or stored != expected:
                raise ValueError(
                    f"Virtual library row {position} violates the current identity contract"
                )
        if stored in seen:
            raise ValueError(f"Virtual library contains duplicate mol_id: {stored}")
        seen.add(stored)
    return rows, fields


def load_repair_rows(*, validate_identity: bool = True) -> list[dict]:
    """Return one identity row per virtual/commercial/experimental molecule.

    The virtual CSV remains the only virtual list that repair may rewrite.  The
    commercial list is read only here; its own identity/provenance links are
    synchronized explicitly after a verified Level-2 repair or final exclusion.
    """
    virtual_rows, _ = load_pool_rows(validate_identity=validate_identity)
    by_id: dict[str, dict] = {}
    for row in virtual_rows:
        item = dict(row)
        item["library_membership"] = "virtual"
        by_id[str(item["mol_id"])] = item
    from pool_bo.generation.commercial_library import (
        load_recommendable_commercial_molecules,
        require_commercial_library,
    )
    require_commercial_library()
    for item in load_recommendable_commercial_molecules().to_dict("records"):
        mol_id = str(item["mol_id"])
        if mol_id in by_id:
            by_id[mol_id]["library_membership"] = "virtual|commercial"
            source = str(by_id[mol_id].get("source", "virtual"))
            if "Commercial" not in source.split("|"):
                by_id[mol_id]["source"] = f"{source}|Commercial"
            continue
        by_id[mol_id] = {
            "mol_id": mol_id,
            "canonical_smiles": item["canonical_smiles"],
            "head_type": str(item["head_type"]),
            "source": "Commercial",
            "library_membership": "commercial",
        }
    from pool_bo.generation.experimental_library import (
        load_experimental_identity_index,
    )
    for item in load_experimental_identity_index().to_dict("records"):
        mol_id = str(item["mol_id"])
        if mol_id in by_id:
            memberships = set(
                str(by_id[mol_id].get("library_membership", "")).split("|")
            )
            memberships.discard("")
            memberships.add("experimental")
            by_id[mol_id]["library_membership"] = "|".join(sorted(memberships))
            sources = set(str(by_id[mol_id].get("source", "")).split("|"))
            sources.discard("")
            sources.add("Experimental")
            by_id[mol_id]["source"] = "|".join(sorted(sources))
            continue
        by_id[mol_id] = {
            "mol_id": mol_id,
            "canonical_smiles": item["canonical_smiles"],
            "head_type": str(item["head_type"]),
            "source": "Experimental",
            "library_membership": "experimental",
        }
    return [by_id[mol_id] for mol_id in sorted(by_id)]


def extend_full_scan_rows_with_shared_cache(
    pool_rows: list[dict],
    cache: dict,
) -> list[dict]:
    """Cover every current-signature cache identity during a full scan.

    Normal repair scans remain list-focused.  A full scan is also the sole
    training-certification publisher, so retained cache-only identities must be
    structurally checked before they can enter a future Uni-Mol2 cohort.
    """
    result = [dict(row) for row in pool_rows]
    seen = {str(row.get("mol_id", "")) for row in result}
    for mol_id, (smiles, entry) in sorted(cache_by_mol_id(cache).items()):
        if mol_id in seen:
            continue
        result.append({
            "mol_id": mol_id,
            "canonical_smiles": smiles,
            "head_type": str(entry.get("head_type", "")),
            "source": "SharedCache",
            "library_membership": "cache",
        })
        seen.add(mol_id)
    return result


def save_pool_rows(rows: list[dict], fields: list[str]) -> None:
    tmp = POOL_CSV.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, POOL_CSV)


def cache_by_mol_id(cache: dict) -> dict[str, tuple[str, dict]]:
    """Project the SQLite export by its write-validated stable identity.

    Every shared-cache write already derives ``mol_id`` from canonical SMILES.
    Full scan later validates each candidate structure and the certification
    gate checks target SMILES against that ID, so repeating the expensive m2
    resonance canonicalizer for all 24K cache rows here is redundant.
    """
    result = {}
    for smiles, entry in cache.items():
        if not isinstance(entry, dict):
            continue
        stored = str(entry.get("mol_id", "")).strip()
        if not str(smiles).strip() or not is_molecule_id(stored):
            raise ValueError(
                f"Shared cache entry violates the current identity contract: {stored!r}"
            )
        if stored in result:
            raise ValueError(f"Shared cache projection contains duplicate mol_id: {stored}")
        result[stored] = (smiles, entry)
    return result


def issue_summary(issues: dict) -> str:
    parts = []
    for key in sorted(issues):
        value = issues[key]
        if isinstance(value, dict):
            detail = value.get("category") or value.get("status") or ",".join(sorted(value))
            parts.append(f"{key}:{detail}")
        else:
            parts.append(key)
    return ";".join(parts)


def ambiguous_anomaly(issues: dict) -> bool:
    return bool(set(issues) & {"charge", "radical", "smiles_issues"})


def explicit_radical_electrons(mol: Chem.Mol | None) -> int:
    """Return RDKit-explicit unpaired electrons, or zero for invalid input."""

    if mol is None:
        return 0
    return int(sum(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms()))


def explicit_isotope_atoms(mol: Chem.Mol | None) -> int:
    """Return the number of atoms with an explicit isotope mass label."""

    if mol is None:
        return 0
    return int(sum(bool(atom.GetIsotope()) for atom in mol.GetAtoms()))


def analyze_local_n_oxide_charge(mol: Chem.Mol | None) -> dict:
    """Detect structures whose formal charges are only local N/O resonance.

    The rule is intentionally narrow:
    - at least one negatively charged atom exists;
    - every negative atom is O(-1) directly bonded to N(+1);
    - every positive atom is one of those local N(+1) centers.

    A molecule with any independent cationic head or nonlocal anion is not
    classified here.
    """
    if mol is None:
        return {"status": "not_applicable", "reason": "invalid_molecule"}

    negative_atoms = [
        atom for atom in mol.GetAtoms() if atom.GetFormalCharge() < 0
    ]
    positive_atoms = [
        atom for atom in mol.GetAtoms() if atom.GetFormalCharge() > 0
    ]
    if not negative_atoms or not positive_atoms:
        return {"status": "not_applicable", "reason": "missing_charge_pair"}

    local_positive_indices = set()
    for atom in negative_atoms:
        if atom.GetAtomicNum() != 8 or atom.GetFormalCharge() != -1:
            return {
                "status": "not_applicable",
                "reason": "contains_nonlocal_or_nonoxygen_anion",
            }
        local_nitrogens = [
            neighbor for neighbor in atom.GetNeighbors()
            if neighbor.GetAtomicNum() == 7
            and neighbor.GetFormalCharge() == 1
        ]
        if not local_nitrogens:
            return {
                "status": "not_applicable",
                "reason": "contains_nonlocal_anion",
            }
        local_positive_indices.update(
            neighbor.GetIdx() for neighbor in local_nitrogens
        )

    positive_indices = {atom.GetIdx() for atom in positive_atoms}
    if positive_indices != local_positive_indices:
        return {
            "status": "not_applicable",
            "reason": "contains_independent_positive_center",
        }

    net_charge = formal_net_charge(mol)
    tag = (
        "compute_charge0_separately"
        if net_charge == 0 else "exclude_charge"
    )
    return {
        "status": "confirmed",
        "net_charge": net_charge,
        "tag": tag,
        "negative_atom_count": len(negative_atoms),
        "positive_atom_count": len(positive_atoms),
    }


def validate_molden(
    mol_id: str,
    smiles: str,
) -> tuple[bool, str]:
    molden = xtb_output_dir(shared_quantum_xtb_dir(), mol_id) / "molden.input"
    xyz = structure_path(shared_quantum_structures_dir(), mol_id)
    if not molden.is_file():
        return False, "missing_molden"
    if not xyz.is_file():
        return False, "missing_xyz"
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False, "invalid_smiles"
    expected = {atom.GetSymbol() for atom in Chem.AddHs(mol).GetAtoms()}
    sections = set()
    elements = set()
    in_atoms = False
    try:
        with molden.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                stripped = line.strip()
                lower = stripped.lower()
                if lower.startswith("[atoms]"):
                    sections.add("atoms")
                    in_atoms = True
                    continue
                if stripped.startswith("["):
                    in_atoms = False
                    if lower.startswith("[gto]"):
                        sections.add("gto")
                    elif lower.startswith("[mo]"):
                        sections.add("mo")
                        break
                elif in_atoms and stripped:
                    elements.add(stripped.split()[0])
    except OSError as exc:
        return False, f"molden_read_error:{exc}"
    missing_sections = {"atoms", "gto", "mo"} - sections
    if missing_sections:
        return False, "missing_sections:" + ",".join(sorted(missing_sections))
    if elements != expected:
        return False, (
            "element_mismatch:molden=" + ",".join(sorted(elements))
            + ":smiles=" + ",".join(sorted(expected))
        )
    return True, "valid"


def run_volpol_audit(workers: int) -> None:
    script = ROOT / "scripts" / "audit_volpol_integrity.py"
    completed = subprocess.run(
        [sys.executable, str(script), "--workers", str(workers)],
        cwd=str(WORKSPACE),
        check=False,
    )
    # The audit intentionally returns 1 when it finds repair candidates. Any
    # other nonzero code means the audit itself failed and scan must not reuse
    # a stale report silently.
    if completed.returncode not in (0, 1):
        raise RuntimeError(
            f"VolPol audit failed with exit code {completed.returncode}"
        )
    if not AUDIT_CSV.is_file():
        raise RuntimeError(f"VolPol audit did not write its required CSV: {AUDIT_CSV}")


def _parallel_map_ordered(
    function,
    items: list,
    workers: int,
    *,
    executor_type="thread",
) -> list:
    """Map independent scan work while preserving deterministic input order."""
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if workers == 1 or len(items) < 2:
        return [function(item) for item in items]
    if executor_type == "thread":
        executor_class = ThreadPoolExecutor
        kwargs = {"thread_name_prefix": "repair-scan"}
    elif executor_type == "process":
        executor_class = ProcessPoolExecutor
        kwargs = {"initializer": _initialize_process_scan_worker}
    else:
        raise ValueError(f"unsupported executor_type: {executor_type}")
    chunksize = max(1, len(items) // (workers * 8))
    with executor_class(max_workers=workers, **kwargs) as executor:
        return list(executor.map(function, items, chunksize=chunksize))


def _initialize_process_scan_worker() -> None:
    global _PROCESS_SCAN_CONFIG
    _PROCESS_SCAN_CONFIG = Config()


def _analyze_scan_structure(
    item: tuple[str, str],
    cfg: Config,
) -> tuple[str, dict]:
    mol_id, smiles = item
    mol = Chem.MolFromSmiles(smiles)
    return mol_id, {
        "smiles": smiles,
        "current_charge": (
            formal_net_charge(mol) if mol is not None else None
        ),
        "detected_head_type": (
            classify_cationic_head_type(
                smiles,
                cfg.HEAD_SMARTS,
                mol=mol,
            )
            if mol is not None else None
        ),
        "counterion_repair": analyze_unstripped_counterions(
            smiles,
            cfg.HEAD_SMARTS,
            cfg.MAX_N_PLUS,
        ),
        "explicit_radical_electrons": explicit_radical_electrons(mol),
        "explicit_isotope_atoms": explicit_isotope_atoms(mol),
        "local_n_oxide_charge": analyze_local_n_oxide_charge(mol),
        "guanidinium_repair": analyze_misprotonated_guanidinium(
            smiles,
            cfg.HEAD_SMARTS,
        ),
        "head_priority_repair": analyze_head_priority_proton_transfer(
            smiles,
            cfg.HEAD_SMARTS,
            cfg.CHEMSPIDER_SEARCH_SMARTS,
        ),
        "internal_transfer": analyze_internal_proton_transfer(
            smiles,
            cfg.HEAD_SMARTS,
        ),
    }


def _analyze_scan_structure_process(
    item: tuple[str, str],
) -> tuple[str, dict]:
    cfg = _PROCESS_SCAN_CONFIG
    if cfg is None:
        cfg = Config()
    return _analyze_scan_structure(item, cfg)


def _validate_molden_scan_item(
    item: tuple[str, str],
) -> tuple[str, tuple[bool, str]]:
    mol_id, smiles = item
    return mol_id, validate_molden(mol_id, smiles)


def effective_tag(
    manual_tag: str,
    auto_tag: str,
    confirmed_explicit_radical: bool = False,
    confirmed_explicit_isotope: bool = False,
    deterministic_charge_tag: str = "",
    deterministic_counterion_tag: str = "",
    deterministic_molden_failure_tag: str = "",
    deterministic_multiwfn_failure_tag: str = "",
    deterministic_conformer_failure_tag: str = "",
    has_corrected_smiles: bool = False,
) -> tuple[str, str]:
    if confirmed_explicit_isotope and manual_tag not in EXCLUDE_TAGS:
        return "exclude_isotope", "auto_confirmed_isotope"
    if (
        confirmed_explicit_radical
        and manual_tag not in EXCLUDE_TAGS
        and not (
            manual_tag == "repair_smiles_then_recompute"
            and has_corrected_smiles
        )
    ):
        return "exclude_radical", "auto_confirmed_radical"
    if (
        deterministic_charge_tag
        and not (
            manual_tag == "repair_smiles_then_recompute"
            and has_corrected_smiles
        )
    ):
        return (
            deterministic_charge_tag,
            "auto_confirmed_local_n_oxide_charge",
        )
    if (
        deterministic_counterion_tag
        and not (
            manual_tag == "repair_smiles_then_recompute"
            and has_corrected_smiles
        )
    ):
        return (
            deterministic_counterion_tag,
            "auto_confirmed_counterion_strip",
        )
    if (
        deterministic_molden_failure_tag
        and not (
            manual_tag == "repair_smiles_then_recompute"
            and has_corrected_smiles
        )
    ):
        return (
            deterministic_molden_failure_tag,
            "auto_confirmed_molden_occupation_failure",
        )
    if (
        deterministic_multiwfn_failure_tag
        and not (
            manual_tag == "repair_smiles_then_recompute"
            and has_corrected_smiles
        )
    ):
        return (
            deterministic_multiwfn_failure_tag,
            "auto_confirmed_multiwfn_descriptor_failure",
        )
    if (
        deterministic_conformer_failure_tag
        and not (
            manual_tag == "repair_smiles_then_recompute"
            and has_corrected_smiles
        )
    ):
        return (
            deterministic_conformer_failure_tag,
            "auto_confirmed_conformer_failure",
        )
    if manual_tag:
        return manual_tag, "manual"
    return auto_tag, "auto" if auto_tag else ""


def analyze_unstripped_counterions(
    smiles: str,
    head_smarts: dict,
    max_n_plus: int,
) -> dict:
    """Detect salts that still contain detached counterion fragments.

    Repair is deterministic only when standard counterion stripping produces
    exactly one valid +1 mono-salt cation.  Ambiguous multi-cation products or
    products that still fail the +1 mono-salt rule are left for normal review.
    """
    if "." not in str(smiles or ""):
        return {"status": "none"}
    stripped = strip_counterions(smiles)
    if not stripped or stripped == smiles:
        return {"status": "unresolved", "reason": "no removable head fragment"}
    if "." in stripped:
        return {
            "status": "ambiguous",
            "corrected_smiles": stripped,
            "reason": "multiple cation fragments after stripping",
        }
    mol = Chem.MolFromSmiles(stripped)
    if mol is None:
        return {
            "status": "unresolved",
            "corrected_smiles": stripped,
            "reason": "stripped SMILES is invalid",
        }
    corrected = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    if not is_mono_salt(corrected, head_smarts, max_n_plus):
        return {
            "status": "unresolved",
            "corrected_smiles": corrected,
            "reason": "stripped product is not a valid +1 mono-salt",
        }
    return {
        "status": "repairable",
        "corrected_smiles": corrected,
        "reason": "",
    }


def scan(
    full: bool = False,
    refresh_audit: bool = False,
    workers: int = DEFAULT_SCAN_WORKERS,
) -> dict[str, dict]:
    if workers < 1:
        raise ValueError("workers must be at least 1")
    scan_started = time.perf_counter()
    if full or refresh_audit or not AUDIT_CSV.is_file():
        audit_started = time.perf_counter()
        run_volpol_audit(workers)
        print(
            "Repair scan VolPol audit: "
            f"workers={workers} elapsed={time.perf_counter() - audit_started:.1f}s"
        )
    cfg = Config()
    old_registry = load_registry()
    manual = load_manual_tags()
    cache = load_cache()
    cache_by_id = cache_by_mol_id(cache)
    # A full scan immediately runs the structure analyzer over every managed
    # row and publishes only targets whose SMILES/ID pair passes the final
    # parallel certification gate. Repeating m2 resonance normalization while
    # loading the virtual CSV would add about one minute without adding a
    # distinct check. Other repair entry points retain strict load validation.
    pool_rows = load_repair_rows(validate_identity=not full)
    if full:
        pool_rows = extend_full_scan_rows_with_shared_cache(pool_rows, cache)
    pool_by_id = {str(row["mol_id"]): row for row in pool_rows}
    terminal_rows = {
        mol_id: dict(row) for mol_id, row in old_registry.items()
        if not full and is_terminal_row(row)
    }
    active_old_registry = {
        mol_id: row for mol_id, row in old_registry.items()
        if full or mol_id not in terminal_rows
    }

    candidates: dict[str, dict] = {}

    if AUDIT_CSV.is_file():
        with AUDIT_CSV.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("dataset") != "shared_quantum" or row.get("status") != "suspect":
                    continue
                mol_id = str(row.get("mol_id", "")).strip()
                if not is_molecule_id(mol_id):
                    raise ValueError(
                        "VolPol audit contains a missing or non-current mol_id"
                    )
                if not mol_id or not full and mol_id in terminal_rows:
                    continue
                candidates.setdefault(mol_id, {"issues": set(), "audit": []})
                candidates[mol_id]["issues"].add("volpol_audit")
                candidates[mol_id]["audit"].append(row.get("reason", ""))

    anomaly_data = load_json(ANOMALY, {})
    for item in anomaly_data.get("anomalies", []):
        if not isinstance(item, dict):
            continue
        mol_id = str(item.get("mol_id", "")).strip()
        if not mol_id:
            continue
        if not full and mol_id in terminal_rows:
            continue
        candidates.setdefault(mol_id, {"issues": set(), "audit": []})
        issues = item.get("issues", {})
        candidates[mol_id]["issues"].add("anomaly:" + issue_summary(issues))
        candidates[mol_id]["anomaly_issues"] = issues

    for mol_id, entry in cache_by_id.items():
        _, payload = entry
        if not full and mol_id in terminal_rows:
            continue
        if payload.get("status") == "failed":
            candidates.setdefault(mol_id, {"issues": set(), "audit": []})
            candidates[mol_id]["issues"].add("historical_failure")

    for mol_id in manual:
        if not full and mol_id in terminal_rows:
            continue
        candidates.setdefault(mol_id, {"issues": set(), "audit": []})
        candidates[mol_id]["issues"].add("manual_curation")

    for mol_id, old in active_old_registry.items():
        if (
            old.get("failure_tag") == PERMANENT_MOLDEN_OCCUPATION_FAILURE_TAG
            or is_permanent_molden_occupation_failure(
                old.get("failure_reason", "")
            )
        ):
            candidates.setdefault(mol_id, {"issues": set(), "audit": []})
            candidates[mol_id]["issues"].add("permanent_molden_occupation_failure")
        if (
            old.get("failure_tag") == PERMANENT_MULTIWFN_DESCRIPTOR_FAILURE_TAG
            or is_permanent_multiwfn_descriptor_failure(
                old.get("failure_reason", ""),
                old.get("smiles", ""),
                old.get("head_type", ""),
                old.get("detected_issues", ""),
            )
        ):
            candidates.setdefault(mol_id, {"issues": set(), "audit": []})
            candidates[mol_id]["issues"].add("permanent_multiwfn_descriptor_failure")
        if (
            old.get("failure_tag") == PERMANENT_CONFORMER_FAILURE_TAG
            or is_permanent_conformer_failure(old.get("failure_reason", ""))
        ):
            candidates.setdefault(mol_id, {"issues": set(), "audit": []})
            candidates[mol_id]["issues"].add("permanent_conformer_failure")

    pool_scan_items = []
    for mol_id in sorted(pool_by_id):
        if not full and mol_id in terminal_rows:
            continue
        pool_row = pool_by_id[mol_id]
        smiles = pool_row.get("canonical_smiles") or pool_row.get("smiles") or ""
        pool_scan_items.append((mol_id, smiles))

    structure_started = time.perf_counter()
    if workers == 1:
        pool_structure_rows = [
            _analyze_scan_structure(item, cfg) for item in pool_scan_items
        ]
    else:
        pool_structure_rows = _parallel_map_ordered(
            _analyze_scan_structure_process,
            pool_scan_items,
            workers,
            executor_type="process",
        )
    structure_by_id = dict(pool_structure_rows)
    print(
        "Repair scan structure analysis: "
        f"molecules={len(pool_scan_items)} workers={workers} "
        f"elapsed={time.perf_counter() - structure_started:.1f}s"
    )

    for mol_id, facts in pool_structure_rows:
        counterion_repair = facts["counterion_repair"]
        if counterion_repair.get("status") in {"repairable", "ambiguous"}:
            candidates.setdefault(mol_id, {"issues": set(), "audit": []})
            candidates[mol_id]["issues"].add(
                "unstripped_counterions:" + counterion_repair["status"]
            )
            candidates[mol_id]["counterion_repair"] = counterion_repair
        radical_electrons = facts["explicit_radical_electrons"]
        if radical_electrons > 0:
            candidates.setdefault(mol_id, {"issues": set(), "audit": []})
            candidates[mol_id]["issues"].add(
                f"confirmed_explicit_radical:{radical_electrons}"
            )
            candidates[mol_id]["explicit_radical_electrons"] = radical_electrons
        isotope_atoms = facts["explicit_isotope_atoms"]
        if isotope_atoms > 0:
            candidates.setdefault(mol_id, {"issues": set(), "audit": []})
            candidates[mol_id]["issues"].add(
                f"confirmed_explicit_isotope:{isotope_atoms}"
            )
            candidates[mol_id]["explicit_isotope_atoms"] = isotope_atoms
        local_n_oxide = facts["local_n_oxide_charge"]
        if local_n_oxide.get("status") == "confirmed":
            candidates.setdefault(mol_id, {"issues": set(), "audit": []})
            candidates[mol_id]["issues"].add(
                "confirmed_local_n_oxide_charge:"
                + str(local_n_oxide["net_charge"])
            )
            candidates[mol_id]["local_n_oxide_charge"] = local_n_oxide
        guanidinium = facts["guanidinium_repair"]
        if guanidinium.get("status") in {"repairable", "ambiguous"}:
            candidates.setdefault(mol_id, {"issues": set(), "audit": []})
            candidates[mol_id]["issues"].add(
                "misprotonated_guanidinium:" + guanidinium["status"]
            )
            candidates[mol_id]["guanidinium_repair"] = guanidinium
        priority_repair = facts["head_priority_repair"]
        if priority_repair.get("status") in {"repairable", "ambiguous"}:
            candidates.setdefault(mol_id, {"issues": set(), "audit": []})
            candidates[mol_id]["issues"].add(
                "head_proton_priority:" + priority_repair["status"]
            )
            candidates[mol_id]["head_priority_repair"] = priority_repair
        internal_repair = facts["internal_transfer"]
        if internal_repair.get("status") in {
            "repairable", "ambiguous", "permanent_multication"
        }:
            candidates.setdefault(mol_id, {"issues": set(), "audit": []})
            issue_prefix = (
                "mixed_internal_salt"
                if internal_repair.get("normalization_mode")
                == "mixed_charge_normalization"
                else "internal_proton_transfer"
            )
            candidates[mol_id]["issues"].add(
                issue_prefix + ":" + internal_repair["status"]
            )
            candidates[mol_id]["internal_transfer"] = internal_repair

    candidate_records = {}
    missing_structure_items = []
    molden_scan_items = []
    for candidate_id in sorted(candidates):
        cache_record = cache_by_id.get(candidate_id)
        pool_record = pool_by_id.get(candidate_id, {})
        if cache_record is None and not pool_record:
            continue
        smiles = cache_record[0] if cache_record else (
            pool_record.get("canonical_smiles") or pool_record.get("smiles") or ""
        )
        entry = cache_record[1] if cache_record else {}
        stable_id = entry_molecule_id(smiles, entry)
        candidate_records[candidate_id] = {
            "mol_id": stable_id,
            "smiles": smiles,
            "entry": entry,
            "pool_record": pool_record,
        }
        existing_facts = structure_by_id.get(stable_id)
        if existing_facts is None or existing_facts.get("smiles") != smiles:
            missing_structure_items.append((stable_id, smiles))
        molden_scan_items.append((stable_id, smiles))

    if missing_structure_items:
        if workers == 1:
            missing_structure_rows = [
                _analyze_scan_structure(item, cfg)
                for item in missing_structure_items
            ]
        else:
            missing_structure_rows = _parallel_map_ordered(
                _analyze_scan_structure_process,
                missing_structure_items,
                workers,
                executor_type="process",
            )
        structure_by_id.update(missing_structure_rows)

    molden_started = time.perf_counter()
    molden_rows = _parallel_map_ordered(
        _validate_molden_scan_item,
        molden_scan_items,
        workers,
        executor_type="thread",
    )
    molden_by_id = dict(molden_rows)
    print(
        "Repair scan Molden validation: "
        f"molecules={len(molden_scan_items)} workers={workers} "
        f"elapsed={time.perf_counter() - molden_started:.1f}s"
    )

    result = dict(terminal_rows)
    for candidate_id in sorted(candidate_records):
        record = candidate_records[candidate_id]
        mol_id = record["mol_id"]
        smiles = record["smiles"]
        entry = record["entry"]
        pool_record = record["pool_record"]
        stored_head_type = entry.get(
            "head_type",
            pool_record.get("head_type", pool_record.get("head", "")),
        )
        source = pool_record.get("source", "")
        valid_molden, molden_status = molden_by_id[mol_id]
        info = candidates[candidate_id]
        anomaly_issues = dict(info.get("anomaly_issues", {}))
        old = old_registry.get(mol_id, {})
        manual_row = manual.get(mol_id, {})
        manual_tag = manual_row.get("curation_class", "")
        facts = structure_by_id[mol_id]
        current_charge = facts["current_charge"]
        detected_head_type = facts["detected_head_type"]
        try:
            stored_head_int = int(stored_head_type)
        except (TypeError, ValueError):
            stored_head_int = 0
        head_type_mismatch = (
            detected_head_type is not None
            and int(detected_head_type) != stored_head_int
        )
        head_type = (
            int(detected_head_type)
            if detected_head_type is not None else stored_head_int
        )
        if head_type_mismatch:
            info["issues"].add(
                f"head_type_mismatch:{stored_head_int}->{head_type}"
            )
        if (
            "charge" in anomaly_issues
            and current_charge == 1
            and is_mono_salt(smiles, cfg.HEAD_SMARTS, cfg.MAX_N_PLUS)
        ):
            anomaly_issues.pop("charge", None)

        if valid_molden:
            auto_tag = "repair_multiwfn"
        else:
            auto_tag = "recompute_full"
        if head_type_mismatch:
            auto_tag = "recompute_full"

        corrected_smiles = old.get("corrected_smiles", "")
        overprotonation = None
        counterion_repair = info.get("counterion_repair")
        if counterion_repair is None:
            counterion_repair = facts["counterion_repair"]
        internal_transfer = info.get("internal_transfer")
        guanidinium_repair = info.get("guanidinium_repair")
        head_priority_repair = info.get("head_priority_repair")
        radical_electrons = int(info.get("explicit_radical_electrons", 0))
        isotope_atoms = int(info.get(
            "explicit_isotope_atoms",
            facts["explicit_isotope_atoms"],
        ))
        local_n_oxide = info.get("local_n_oxide_charge")
        if local_n_oxide is None:
            local_n_oxide = facts["local_n_oxide_charge"]
        transfer_status = ""
        if counterion_repair.get("status") == "repairable":
            corrected_smiles = counterion_repair["corrected_smiles"]
            auto_tag = "strip_counterions_then_recompute"
            needs_manual = False
        elif current_charge is not None and current_charge > 1:
            overprotonation = analyze_spurious_protonation(
                smiles,
                head_type,
                cfg.HEAD_SMARTS,
                cfg.CHEMSPIDER_SEARCH_SMARTS,
            )
            info["issues"].add(
                "overcharge_analysis:" + overprotonation.get("status", "unknown")
            )
            if overprotonation.get("corrected_smiles"):
                corrected_smiles = overprotonation["corrected_smiles"]
            status = overprotonation.get("status")
            if status == "repairable":
                auto_tag = "remove_spurious_protonation_then_recompute"
                needs_manual = False
            elif status in {"permanent_multication", "missing_cationic_head"}:
                auto_tag = "exclude_charge"
                corrected_smiles = ""
                needs_manual = False
            else:
                auto_tag = ""
                needs_manual = True
        elif current_charge is not None:
            if internal_transfer is None:
                internal_transfer = facts["internal_transfer"]
            transfer_status = internal_transfer.get("status")
            if transfer_status in {
                "repairable", "ambiguous", "permanent_multication"
            }:
                info["issues"].add(
                    "internal_proton_transfer:" + transfer_status
                )
            if internal_transfer.get("corrected_smiles"):
                corrected_smiles = internal_transfer["corrected_smiles"]
            if transfer_status == "repairable":
                if (
                    internal_transfer.get("normalization_mode")
                    == "mixed_charge_normalization"
                ):
                    auto_tag = "normalize_mixed_internal_salt_then_recompute"
                else:
                    auto_tag = "transfer_internal_proton_then_recompute"
                needs_manual = False
            elif transfer_status == "permanent_multication":
                auto_tag = "exclude_charge"
                corrected_smiles = ""
                needs_manual = False
            elif transfer_status == "ambiguous":
                auto_tag = ""
                needs_manual = True
            elif detected_head_type is None:
                auto_tag = "exclude_charge"
                needs_manual = False
            else:
                needs_manual = ambiguous_anomaly(anomaly_issues)
                if needs_manual and not manual_tag:
                    auto_tag = ""
        else:
            if detected_head_type is None:
                auto_tag = "exclude_charge"
                needs_manual = False
            else:
                needs_manual = ambiguous_anomaly(anomaly_issues)
            if needs_manual and not manual_tag:
                auto_tag = ""

        # A supported charge=+1 structure whose only SMILES warning is the
        # presence of an allowed B/Si element does not need chemical judgment
        # merely because the stored head mapping is stale. Recompute the full
        # head-dependent descriptor set deterministically.
        smiles_issue_keys = set(
            anomaly_issues.get("smiles_issues", {})
            if isinstance(anomaly_issues.get("smiles_issues", {}), dict)
            else {}
        )
        deterministic_head_recompute = (
            head_type_mismatch
            and detected_head_type is not None
            and current_charge == 1
            and "charge" not in anomaly_issues
            and "radical" not in anomaly_issues
            and smiles_issue_keys <= {"unusual_atoms"}
            and transfer_status not in {
                "repairable", "ambiguous", "permanent_multication"
            }
        )
        if deterministic_head_recompute:
            auto_tag = "recompute_full"
            needs_manual = False

        if guanidinium_repair is not None:
            guanidinium_status = guanidinium_repair.get("status")
            if guanidinium_status == "repairable":
                corrected_smiles = guanidinium_repair["corrected_smiles"]
                auto_tag = "relocate_guanidinium_proton_then_recompute"
                needs_manual = False
            elif guanidinium_status == "ambiguous":
                auto_tag = ""
                needs_manual = True

        if head_priority_repair is not None:
            priority_status = head_priority_repair.get("status")
            if priority_status == "repairable":
                corrected_smiles = head_priority_repair["corrected_smiles"]
                auto_tag = (
                    "transfer_proton_to_higher_priority_head_then_recompute"
                )
                needs_manual = False
            elif priority_status == "ambiguous":
                auto_tag = ""
                needs_manual = True

        if radical_electrons > 0:
            auto_tag = "exclude_radical"
            corrected_smiles = ""
            needs_manual = False

        if isotope_atoms > 0:
            auto_tag = "exclude_isotope"
            corrected_smiles = ""
            needs_manual = False

        deterministic_charge_tag = ""
        if local_n_oxide.get("status") == "confirmed":
            deterministic_charge_tag = local_n_oxide["tag"]
            auto_tag = deterministic_charge_tag
            if not (
                manual_tag == "repair_smiles_then_recompute"
                and corrected_smiles.strip()
            ):
                corrected_smiles = ""
            needs_manual = False

        deterministic_molden_failure_tag = ""
        if (
            old.get("failure_tag") == PERMANENT_MOLDEN_OCCUPATION_FAILURE_TAG
            or is_permanent_molden_occupation_failure(
                old.get("failure_reason", "")
            )
        ):
            deterministic_molden_failure_tag = (
                EXCLUDE_MOLDEN_OCCUPATION_FAILURE_TAG
            )
            auto_tag = deterministic_molden_failure_tag
            if not (
                manual_tag == "repair_smiles_then_recompute"
                and corrected_smiles.strip()
            ):
                corrected_smiles = ""
            needs_manual = False

        deterministic_multiwfn_failure_tag = ""
        if (
            old.get("failure_tag") == PERMANENT_MULTIWFN_DESCRIPTOR_FAILURE_TAG
            or is_permanent_multiwfn_descriptor_failure(
                old.get("failure_reason", ""),
                smiles,
                head_type,
                old.get("detected_issues", ""),
            )
        ):
            deterministic_multiwfn_failure_tag = (
                EXCLUDE_MULTIWFN_DESCRIPTOR_FAILURE_TAG
            )
            auto_tag = deterministic_multiwfn_failure_tag
            if not (
                manual_tag == "repair_smiles_then_recompute"
                and corrected_smiles.strip()
            ):
                corrected_smiles = ""
            needs_manual = False

        deterministic_conformer_failure_tag = ""
        if (
            old.get("failure_tag") == PERMANENT_CONFORMER_FAILURE_TAG
            or is_permanent_conformer_failure(old.get("failure_reason", ""))
        ):
            deterministic_conformer_failure_tag = "exclude_conformer_failure"
            auto_tag = deterministic_conformer_failure_tag
            if not (
                manual_tag == "repair_smiles_then_recompute"
                and corrected_smiles.strip()
            ):
                corrected_smiles = ""
            needs_manual = False

        tag, tag_source = effective_tag(
            manual_tag,
            auto_tag,
            confirmed_explicit_radical=radical_electrons > 0,
            confirmed_explicit_isotope=isotope_atoms > 0,
            deterministic_charge_tag=deterministic_charge_tag,
            deterministic_counterion_tag=(
                "strip_counterions_then_recompute"
                if counterion_repair.get("status") == "repairable" else ""
            ),
            deterministic_molden_failure_tag=deterministic_molden_failure_tag,
            deterministic_multiwfn_failure_tag=deterministic_multiwfn_failure_tag,
            deterministic_conformer_failure_tag=deterministic_conformer_failure_tag,
            has_corrected_smiles=bool(corrected_smiles.strip()),
        )
        conflict = ""
        if tag in LEVEL1_TAGS and not valid_molden:
            conflict = "level1_requires_valid_molden"
        if tag in LEVEL1_TAGS and head_type_mismatch:
            conflict = "level1_requires_stable_head_type"
        if tag == "accept_as_valid" and not valid_molden:
            conflict = "accept_conflicts_with_invalid_molden"
        if tag == "accept_as_valid" and (
            detected_head_type is None or head_type_mismatch
        ):
            conflict = "accept_conflicts_with_head_classification"
        if (
            tag == "remove_spurious_protonation_then_recompute"
            and (
                overprotonation is None
                or overprotonation.get("status") != "repairable"
            )
        ):
            conflict = "spurious_protonation_tag_requires_unique_priority_repair"
        if (
            tag == "strip_counterions_then_recompute"
            and counterion_repair.get("status") != "repairable"
        ):
            conflict = "strip_counterions_tag_requires_unique_cation"
        if (
            tag == "transfer_internal_proton_then_recompute"
            and (
                internal_transfer is None
                or internal_transfer.get("status") != "repairable"
                or internal_transfer.get("normalization_mode")
                != "internal_transfer"
            )
        ):
            conflict = "internal_proton_transfer_requires_unique_repair"
        if (
            tag == "normalize_mixed_internal_salt_then_recompute"
            and (
                internal_transfer is None
                or internal_transfer.get("status") != "repairable"
                or internal_transfer.get("normalization_mode")
                != "mixed_charge_normalization"
            )
        ):
            conflict = "mixed_internal_salt_tag_requires_unique_repair"
        if (
            tag == "relocate_guanidinium_proton_then_recompute"
            and (
                guanidinium_repair is None
                or guanidinium_repair.get("status") != "repairable"
            )
        ):
            conflict = "guanidinium_proton_tag_requires_unique_repair"
        if (
            tag == "transfer_proton_to_higher_priority_head_then_recompute"
            and (
                head_priority_repair is None
                or head_priority_repair.get("status") != "repairable"
            )
        ):
            conflict = "head_priority_tag_requires_unique_repair"

        execution_status = old.get("execution_status", "pending")
        if old.get("effective_tag") != tag and execution_status in {
            "repaired",
            "failed",
            "failed_deferred",
            "excluded",
        }:
            execution_status = "pending"
        reopened_status = reopen_repaired_volpol_status(
            execution_status,
            info["issues"],
        )
        reopened_for_volpol = reopened_status != execution_status
        if reopened_for_volpol:
            info["issues"].add("reopened_unverified_volpol_provenance")
            execution_status = reopened_status
        failure_tag = (
            old.get("failure_tag", "")
            if old.get("effective_tag") == tag and not reopened_for_volpol
            else ""
        )
        if (
            tag in LEVEL1_TAGS
            and execution_status in FAILED_EXECUTION_STATUSES
        ):
            failure_tag = LEVEL1_ESCALATION_TAG
            execution_status = "pending_level2"
        if (
            tag == EXCLUDE_MOLDEN_OCCUPATION_FAILURE_TAG
            and tag_source == "auto_confirmed_molden_occupation_failure"
        ):
            failure_tag = PERMANENT_MOLDEN_OCCUPATION_FAILURE_TAG
            if execution_status in FAILED_EXECUTION_STATUSES or not execution_status:
                execution_status = "pending_exclusion"
        if (
            tag == EXCLUDE_MULTIWFN_DESCRIPTOR_FAILURE_TAG
            and tag_source == "auto_confirmed_multiwfn_descriptor_failure"
        ):
            failure_tag = PERMANENT_MULTIWFN_DESCRIPTOR_FAILURE_TAG
            if execution_status in FAILED_EXECUTION_STATUSES or not execution_status:
                execution_status = "pending_exclusion"
        if (
            tag == "exclude_conformer_failure"
            and tag_source == "auto_confirmed_conformer_failure"
        ):
            failure_tag = PERMANENT_CONFORMER_FAILURE_TAG
            if execution_status in FAILED_EXECUTION_STATUSES or not execution_status:
                execution_status = "pending_exclusion"
        issues = sorted(info["issues"])
        issues.extend(value for value in info.get("audit", []) if value)
        result[mol_id] = {
            "mol_id": mol_id,
            "smiles": smiles,
            "source": source,
            "library_membership": pool_record.get("library_membership", "cache"),
            "head_type": head_type,
            "detected_issues": ";".join(issues),
            "molden_status": molden_status,
            "auto_tag": auto_tag,
            "manual_tag": manual_tag,
            "effective_tag": tag,
            "tag_source": tag_source,
            "tag_conflict": conflict,
            "needs_manual": str(bool(needs_manual and not manual_tag)).lower(),
            "execution_status": execution_status,
            "failure_reason": old.get("failure_reason", ""),
            "failure_tag": failure_tag,
            "molden_etemp_k": old.get("molden_etemp_k", ""),
            "molden_occupation_mode": old.get(
                "molden_occupation_mode", ""
            ),
            "molden_temperature_attempts": old.get(
                "molden_temperature_attempts", ""
            ),
            "corrected_smiles": corrected_smiles,
            # Active rows are cleared and replanned below. Terminal rows must
            # retain their already verified exclusion/merge coordination data
            # across a full scan.
            "target_smiles": old.get("target_smiles", ""),
            "target_mol_id": old.get("target_mol_id", ""),
            "target_status": old.get("target_status", ""),
            "target_error": old.get("target_error", ""),
            "duplicate_of_mol_id": old.get("duplicate_of_mol_id", ""),
            "merged_source_ids": old.get("merged_source_ids", ""),
            "previous_mol_id": old.get("previous_mol_id", ""),
            "updated_at": now(),
        }
    plan_targets(result, pool_rows=pool_rows, cache=cache, write_report=True)
    save_registry(result)
    if full:
        certification = publish_training_certification(
            registry_rows=result,
            pool_rows=pool_rows,
            cache=cache,
            target_plan_path=TARGET_PLAN_CSV,
            validation_workers=workers,
        )
        counts = certification["counts"]
        publication_status = str(
            certification.get("publication_status", "published")
        )
        publication_label = (
            "reused" if publication_status == "reused" else "published"
        )
        print(
            f"Training certification {publication_label}: "
            f"scan_id={certification['scan_id']} "
            f"certified={counts['certified_identities']} "
            f"mollama={counts['mollama_eligible']} "
            f"unimol2={counts['unimol2_eligible']}"
        )
        prune_result = certification.get("prune_result", {})
        removed_scan_ids = prune_result.get("removed_scan_ids", [])
        if removed_scan_ids:
            print(
                "Training certification retention: "
                f"removed={len(removed_scan_ids)} "
                f"scan_ids={','.join(removed_scan_ids)}"
            )
        if prune_result.get("status") not in {None, "complete"}:
            print(
                "Training certification retention skipped or incomplete: "
                f"status={prune_result.get('status')}"
            )
    print(
        "Repair scan complete: "
        f"rows={len(result)} workers={workers} "
        f"elapsed={time.perf_counter() - scan_started:.1f}s"
    )
    return result


def snapshot(execute: bool, force: bool) -> None:
    pairs = [(POOL_CSV, POOL_CSV_PRE)]
    from pool_bo.generation.commercial_library import require_commercial_library
    from pool_bo.paths import (
        commercial_catalog_records_path,
        commercial_molecules_path,
        commercial_qc_path,
    )
    require_commercial_library()
    pairs.extend([
        (commercial_molecules_path(), SNAPSHOTS / "commercial_molecules_pre.csv"),
        (commercial_catalog_records_path(), SNAPSHOTS / "commercial_catalog_records_pre.csv"),
    ])
    if commercial_qc_path().is_file():
        pairs.append((commercial_qc_path(), SNAPSHOTS / "commercial_qc_pre.csv"))
    if CURATION.is_file():
        pairs.append((CURATION, CURATION_PRE))
    for source, target in pairs:
        if target.exists() and not force:
            print(f"[PASS] snapshot exists: {target}")
            continue
        if not execute:
            print(f"[dry-run] copy {source} -> {target}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        print(f"[PASS] snapshot saved: {target}")
    if CACHE_PRE.exists() and not force:
        print(f"[PASS] snapshot exists: {CACHE_PRE}")
    elif not execute:
        print(f"[dry-run] SQLite backup {CACHE} -> {CACHE_PRE}")
    else:
        CACHE_PRE.parent.mkdir(parents=True, exist_ok=True)
        if CACHE_PRE.exists():
            CACHE_PRE.unlink()
        shared_cache().backup_to(CACHE_PRE)
        print(f"[PASS] snapshot saved: {CACHE_PRE}")


def action_for_tag(tag: str) -> str:
    if tag in LEVEL1_TAGS:
        return "level1"
    if tag in LEVEL2_TAGS:
        return "level2"
    if tag in EXCLUDE_TAGS:
        return "exclude"
    if tag == "accept_as_valid":
        return "accept"
    return "unresolved"


def action_for_row(row: dict) -> str:
    """Resolve execution action, including one-way Level 1 escalation."""
    base_action = action_for_tag(row.get("effective_tag", ""))
    if (
        base_action == "level1"
        and (
            row.get("execution_status") in FAILED_EXECUTION_STATUSES
            or row.get("failure_tag") in {
                "level1_failed_deferred",
                LEVEL1_ESCALATION_TAG,
            }
        )
    ):
        return "level2"
    return base_action


def is_permanent_exclusion_row(row: dict) -> bool:
    return (
        action_for_row(row) == "exclude"
        or row.get("target_status") == "excluded"
        or row.get("execution_status") in {"pending_exclusion", "excluded"}
    )


def status_label(row: dict) -> str:
    return (
        row.get("effective_tag")
        or row.get("failure_tag")
        or row.get("manual_tag")
        or row.get("auto_tag")
        or "unspecified"
    )


def primary_work_reason(row: dict) -> str:
    status = row.get("execution_status", "pending")
    action = action_for_row(row)
    if row.get("target_status") == "error" or row.get("target_error"):
        return "target_error"
    if row.get("tag_conflict"):
        return "tag_conflict"
    if status in FAILED_EXECUTION_STATUSES:
        return row.get("failure_tag") or "failed_deferred"
    if status == "pending_level2":
        return "pending_level2"
    if action == "level1":
        return "pending_level1"
    if action == "level2":
        return "pending_level2"
    if row.get("needs_manual") == "true" or action == "unresolved":
        return "manual_review"
    return "other_active_issue"


def print_verbose_status(rows: dict[int, dict]) -> None:
    actions = Counter()
    states = Counter()
    targets = Counter()
    terminal_states = Counter()
    manual_needed = 0
    conflicts = 0
    terminal = 0
    active = 0
    unresolved = 0
    for row in rows.values():
        actions[action_for_row(row)] += 1
        state = row.get("execution_status", "pending")
        states[state] += 1
        targets[row.get("target_status", "") or "unplanned"] += 1
        manual_needed += row.get("needs_manual") == "true"
        conflicts += bool(row.get("tag_conflict"))
        if is_terminal_row(row):
            terminal += 1
            terminal_states[state] += 1
        else:
            active += 1
            unresolved += bool(is_unresolved_row(row))
    print(f"Registry: {len(rows)}")
    print(f"Active: {active}")
    print(f"Terminal: {terminal}")
    print(f"Active unresolved: {unresolved}")
    print("Actions:")
    for key, count in sorted(actions.items()):
        print(f"  {key}: {count}")
    print("Execution:")
    for key, count in sorted(states.items()):
        print(f"  {key}: {count}")
    if terminal_states:
        print("Terminal breakdown:")
        for key, count in sorted(terminal_states.items()):
            print(f"  {key}: {count}")
    print("Targets:")
    for key, count in sorted(targets.items()):
        print(f"  {key}: {count}")
    print(f"Needs manual: {manual_needed}")
    print(f"Tag conflicts: {conflicts}")


def print_status(rows: dict[int, dict], verbose: bool = False) -> None:
    if verbose:
        print_verbose_status(rows)
        return

    permanent_exclusions = []
    needs_work = []
    completed_breakdown = Counter()
    exclusion_breakdown = Counter()
    work_breakdown = Counter()

    for row in rows.values():
        if is_permanent_exclusion_row(row):
            permanent_exclusions.append(row)
            exclusion_breakdown[status_label(row)] += 1
            continue
        if is_unresolved_row(row):
            needs_work.append(row)
            work_breakdown[primary_work_reason(row)] += 1
            continue
        status = row.get("execution_status") or "pending"
        target_status = row.get("target_status") or ""
        if status == "merged_duplicate" or target_status == "duplicate":
            completed_breakdown["merged_duplicate"] += 1
        elif status == "repaired":
            completed_breakdown["repaired"] += 1
        elif action_for_row(row) == "accept":
            completed_breakdown["accepted_valid"] += 1
        else:
            completed_breakdown["already_ok"] += 1

    completed_ok = len(rows) - len(permanent_exclusions) - len(needs_work)
    print(f"Registry: {len(rows)}")
    print("Summary:")
    print(f"  completed_ok: {completed_ok}")
    print(f"  needs_work: {len(needs_work)}")
    print(f"  permanent_exclusion: {len(permanent_exclusions)}")
    if completed_breakdown:
        print("Completed OK:")
        for key, count in sorted(completed_breakdown.items()):
            print(f"  {key}: {count}")
    if needs_work:
        print("Needs work:")
        for key, count in sorted(work_breakdown.items()):
            print(f"  {key}: {count}")
    if permanent_exclusions:
        print("Permanent exclusions:")
        for key, count in sorted(exclusion_breakdown.items()):
            print(f"  {key}: {count}")


def complete_task(task: str, props: dict) -> bool:
    prefixes = TASK_PREFIXES[task]
    keys = [key for key in props if key.startswith(prefixes)]
    return len(keys) >= TASK_MIN_KEYS[task] and all(
        isinstance(props[key], (int, float)) and math.isfinite(float(props[key]))
        for key in keys
    )


def level1_tasks_for_row(row: dict) -> tuple[str, ...]:
    """Use VolPol-only replay when that is the sole current descriptor doubt."""
    issues = str(row.get("detected_issues", "") or "")
    if (
        str(row.get("tag_source", "")) == "auto"
        and "volpol_audit" in issues
        and "missing_mwfn" not in issues
    ):
        return ("VolPol",)
    return TASKS


def write_failures(records: list[dict]) -> None:
    atomic_json(FAILURES_JSON, {"updated_at": now(), "failures": records})


def _persist_repair_checkpoint(
    *,
    cache: dict,
    rows: dict[str, dict],
    failures: list[dict],
    pool_rows: list[dict] | None = None,
    pool_fields: list[str] | None = None,
) -> None:
    """Validate coordinated state before writing any checkpoint component."""

    if (pool_rows is None) != (pool_fields is None):
        raise ValueError("Repair checkpoint pool rows and fields must be supplied together")
    _validate_registry_rows(rows, context="Repair checkpoint")
    save_cache(cache)
    if pool_rows is not None and pool_fields is not None:
        save_pool_rows(pool_rows, pool_fields)
    save_registry(rows)
    write_failures(failures)


def should_execute_status(status: str, retry_failed: bool = False) -> bool:
    normalized = str(status or "pending")
    if normalized in {"repaired", "merged_duplicate", "excluded"}:
        return False
    if normalized in FAILED_EXECUTION_STATUSES:
        return retry_failed
    return True


def compact_failure_reason(reason: str, limit: int = 1000) -> str:
    text = " ".join(str(reason or "unknown failure").split())
    return text if len(text) <= limit else text[:limit] + "..."


def failure_kind(reason: str) -> str:
    return "TIMEOUT" if "timeout" in str(reason or "").lower() else "ERROR"


def is_permanent_molden_occupation_failure(reason: str) -> bool:
    text = str(reason or "").lower()
    return (
        "molden_temperature_scan" in text
        and "no strict 0/2 molden occupations" in text
        and "through 0 k" in text
    )


def has_empty_tail_fragment(smiles: str, head_type) -> bool:
    try:
        head_int = int(head_type)
    except (TypeError, ValueError):
        return False
    if head_int <= 0:
        return False
    mol = Chem.MolFromSmiles(str(smiles or ""))
    if mol is None:
        return False
    try:
        from pool_bo.quantum.xtb_properties import _match_head_tail_indices
        mol_h = Chem.AddHs(mol)
        head_set, tail_set = _match_head_tail_indices(mol_h, head_int)
    except Exception:
        return False
    return bool(head_set) and not bool(tail_set)


def is_permanent_multiwfn_descriptor_failure(
    reason: str,
    smiles: str = "",
    head_type = "",
    detected_issues: str = "",
) -> bool:
    text = str(reason or "").lower()
    if "multiwfn:esp:exit code" in text:
        return True
    # Empty-tail VolPol is a valid topology under head_tail_fraction_v2.
    # Other incomplete descriptor parses remain retryable/deferred rather than
    # being converted into a permanent molecular exclusion.
    return False


def is_permanent_conformer_failure(reason: str) -> bool:
    return str(reason or "").strip().lower() == "no_conformers"


def mark_permanent_molden_occupation_failure(row: dict, reason: str) -> None:
    row["effective_tag"] = EXCLUDE_MOLDEN_OCCUPATION_FAILURE_TAG
    row["tag_source"] = "auto_confirmed_molden_occupation_failure"
    row["execution_status"] = "pending_exclusion"
    row["failure_reason"] = reason
    row["failure_tag"] = PERMANENT_MOLDEN_OCCUPATION_FAILURE_TAG
    row["target_status"] = "excluded"
    row["target_error"] = ""
    row["updated_at"] = now()


def mark_permanent_multiwfn_descriptor_failure(row: dict, reason: str) -> None:
    row["effective_tag"] = EXCLUDE_MULTIWFN_DESCRIPTOR_FAILURE_TAG
    row["tag_source"] = "auto_confirmed_multiwfn_descriptor_failure"
    row["execution_status"] = "pending_exclusion"
    row["failure_reason"] = reason
    row["failure_tag"] = PERMANENT_MULTIWFN_DESCRIPTOR_FAILURE_TAG
    row["target_status"] = "excluded"
    row["target_error"] = ""
    row["updated_at"] = now()


def mark_permanent_conformer_failure(row: dict, reason: str) -> None:
    row["effective_tag"] = "exclude_conformer_failure"
    row["tag_source"] = "auto_confirmed_conformer_failure"
    row["execution_status"] = "pending_exclusion"
    row["failure_reason"] = reason
    row["failure_tag"] = PERMANENT_CONFORMER_FAILURE_TAG
    row["target_status"] = "excluded"
    row["target_error"] = ""
    row["updated_at"] = now()


def execute_level1(
    rows: dict[str, dict],
    cache: dict,
    execute: bool,
    limit: int,
    flush_every: int,
    retry_failed: bool = False,
) -> None:
    deferred = [
        row for row in rows.values()
        if action_for_row(row) == "level1"
        and row.get("execution_status") in FAILED_EXECUTION_STATUSES
    ]
    if deferred and not retry_failed:
        print(
            f"Level 1 deferred failures skipped: {len(deferred)} "
            "(use --retry-failed to retry)"
        )
    selected = [
        row for row in rows.values()
        if action_for_row(row) == "level1"
        and row.get("target_status") != "duplicate"
        and not row.get("tag_conflict")
        and should_execute_status(
            row.get("execution_status", "pending"), retry_failed
        )
    ]
    selected.sort(key=lambda row: str(row["mol_id"]))
    if limit > 0:
        selected = selected[:limit]
    print(f"Level 1 selected: {len(selected)}")
    task_modes = Counter(
        "volpol_only"
        if level1_tasks_for_row(row) == ("VolPol",)
        else "all_multiwfn"
        for row in selected
    )
    print(
        f"Level 1 run config: checkpoint_every={flush_every} molecules "
        f"retry_failed={str(retry_failed).lower()} "
        "failure_policy=escalate_to_level2 "
        f"volpol_only={task_modes.get('volpol_only', 0)} "
        f"all_multiwfn={task_modes.get('all_multiwfn', 0)}"
    )
    if not execute:
        for row in selected[:20]:
            print(
                f"[dry-run] mol_id={row.get('mol_id', '')} "
                f"smiles={row['smiles'][:100]}"
            )
        return

    failures = []
    dirty = 0
    repaired_count = 0
    promoted_count = 0
    planned_promotions = 0
    for position, row in enumerate(selected, 1):
        smiles = row["smiles"]
        mol_id = row.get("mol_id") or molecule_id(smiles)
        head_type = int(row["head_type"])
        selected_tasks = level1_tasks_for_row(row)
        print(
            f"[{position}/{len(selected)}] mol_id={mol_id} "
            f"Multiwfn tasks={','.join(selected_tasks)}"
        )
        merged = {}
        reasons = []
        for task in selected_tasks:
            props, reason = multiwfn_repair.run_one_multiwfn_task(
                smiles, mol_id, head_type, task
            )
            if props and complete_task(task, props):
                merged.update(props)
            else:
                detail = reason
                if not detail and props:
                    detail = (
                        f"incomplete parsed result: keys={len(props)} "
                        f"required>={TASK_MIN_KEYS[task]}"
                    )
                reasons.append(f"{task}:{detail or 'incomplete result'}")
        if reasons:
            row["execution_status"] = "pending_level2"
            row["failure_reason"] = ";".join(reasons)
            row["failure_tag"] = LEVEL1_ESCALATION_TAG
            failures.append({"mol_id": mol_id, "level": 1, "reason": row["failure_reason"]})
            promoted_count += 1
            print(
                f"[ESCALATED][{failure_kind(row['failure_reason'])}] "
                f"mol_id={mol_id} "
                f"reason={compact_failure_reason(row['failure_reason'])}"
            )
        else:
            entry = cache.get(smiles, {})
            props_cache = entry.setdefault("props", {})
            d3d_cache = entry.setdefault("d3d", {})
            for container in (props_cache, d3d_cache):
                for key in list(container):
                    replace_key = (
                        key.startswith("mwfn_")
                        if selected_tasks == TASKS
                        else any(
                            key.startswith(TASK_PREFIXES[task])
                            for task in selected_tasks
                        )
                    )
                    if replace_key:
                        del container[key]
            props_cache.update(merged)
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise ValueError(f"invalid SMILES after Level 1: {mol_id}")
            elements = {
                atom.GetSymbol() for atom in Chem.AddHs(mol).GetAtoms()
            }
            entry["volpol_metadata"] = build_volpol_metadata(elements)
            row["execution_status"] = "repaired"
            row["failure_reason"] = ""
            row["failure_tag"] = ""
            row["molden_etemp_k"] = ""
            row["molden_occupation_mode"] = ""
            row["molden_temperature_attempts"] = ""
            repaired_count += 1
        row["updated_at"] = now()
        dirty += 1
        if dirty >= flush_every:
            if promoted_count > planned_promotions:
                plan_targets(rows, cache=cache, write_report=True)
                planned_promotions = promoted_count
            _persist_repair_checkpoint(
                cache=cache,
                rows=rows,
                failures=failures,
            )
            dirty = 0
            print(
                f"[CHECKPOINT] saved processed={position}/{len(selected)} "
                f"repaired={repaired_count} escalated={promoted_count} "
                f"interval={flush_every}"
            )
    if dirty:
        if promoted_count > planned_promotions:
            plan_targets(rows, cache=cache, write_report=True)
            planned_promotions = promoted_count
        _persist_repair_checkpoint(
            cache=cache,
            rows=rows,
            failures=failures,
        )
        print(
            f"[CHECKPOINT] final save processed={len(selected)}/{len(selected)} "
            f"repaired={repaired_count} escalated={promoted_count} "
            f"interval={flush_every}"
        )
    if promoted_count:
        print(
            f"[CHECKPOINT] promoted_to_level2={promoted_count} "
            "target plan refreshed"
        )
    print(
        f"[DONE] Level 1 processed={len(selected)} "
        f"repaired={repaired_count} escalated={promoted_count}"
    )


def level2_smiles(row: dict) -> tuple[str, str]:
    tag = row.get("effective_tag", "")
    smiles = row.get("smiles", "")
    if tag == "protonate_anion_then_recompute":
        preview = preview_zwitterion_protonation(smiles, target_charge=1)
        if preview.get("status") != "ok":
            return "", preview.get("reason", "protonation failed")
        return canonical_identity_smiles(preview.get("repaired_smiles", "")), ""
    if tag in {
        "repair_smiles_then_recompute",
        "strip_counterions_then_recompute",
        "relocate_guanidinium_proton_then_recompute",
        "transfer_proton_to_higher_priority_head_then_recompute",
        "normalize_mixed_internal_salt_then_recompute",
        "remove_spurious_protonation_then_recompute",
        "transfer_internal_proton_then_recompute",
    }:
        corrected = row.get("corrected_smiles", "").strip()
        if not corrected:
            return "", "corrected_smiles is required"
        return canonical_identity_smiles(corrected), ""
    return canonical_identity_smiles(smiles), ""


def _usable_cache_entry(entry: dict | None) -> bool:
    return bool(
        isinstance(entry, dict)
        and entry.get("status") != "failed"
        and isinstance(entry.get("props"), dict)
        and entry.get("props")
        and isinstance(entry.get("d3d"), dict)
        and entry.get("d3d")
    )


def _source_priority(source: str) -> int:
    normalized = str(source or "").strip().lower()
    if normalized == "pubchem":
        return 0
    if normalized == "chemspider":
        return 1
    if "fragment" in normalized:
        return 2
    if "mollama" in normalized:
        return 3
    return 4


def _write_csv_atomic(path: Path, rows: list[dict], fields: list[str]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def plan_targets(
    rows: dict[str, dict],
    pool_rows: list[dict] | None = None,
    cache: dict | None = None,
    write_report: bool = True,
) -> dict[str, int]:
    """Precompute final identities and select one survivor per target ID."""

    if pool_rows is None:
        pool_rows = load_repair_rows()
    if cache is None:
        cache = load_cache()
    pool_rows = [dict(row) for row in pool_rows]
    planned_ids = {str(row.get("mol_id", "")) for row in pool_rows}
    cache_records = cache_by_mol_id(cache)
    for row_id, registry_row in sorted(rows.items()):
        if (
            row_id in planned_ids
            or is_terminal_row(registry_row)
            or str(registry_row.get("library_membership", "")) != "cache"
        ):
            continue
        cache_record = cache_records.get(row_id)
        if cache_record is None:
            continue
        cache_smiles, cache_entry = cache_record
        pool_rows.append({
            "mol_id": row_id,
            "canonical_smiles": cache_smiles,
            "head_type": cache_entry.get(
                "head_type", registry_row.get("head_type", 0)
            ),
            "source": registry_row.get("source", "SharedCache"),
            "library_membership": "cache",
        })
        planned_ids.add(row_id)

    planning_fields = (
        "target_smiles",
        "target_mol_id",
        "target_status",
        "target_error",
        "duplicate_of_mol_id",
        "merged_source_ids",
    )
    for row in rows.values():
        if is_terminal_row(row):
            if (
                action_for_row(row) == "exclude"
                or row.get("execution_status") in {
                    "pending_exclusion",
                    "excluded",
                }
            ):
                row["target_smiles"] = ""
                row["target_mol_id"] = ""
                row["target_status"] = "excluded"
                row["target_error"] = ""
                row["duplicate_of_mol_id"] = ""
                row["merged_source_ids"] = ""
            continue
        for field in planning_fields:
            row[field] = ""

    members_by_target: dict[str, list[dict]] = {}
    report_rows: list[dict] = []
    errors = 0
    unresolved = 0
    for pool_row in pool_rows:
        row_id = str(pool_row["mol_id"])
        registry_row = rows.get(row_id)
        if registry_row and is_terminal_row(registry_row):
            terminal_target = str(registry_row.get("target_status", "") or "")
            terminal_status = str(registry_row.get("execution_status", "") or "")
            if terminal_target in {"duplicate", "excluded"} or terminal_status in {
                "merged_duplicate",
                "pending_exclusion",
                "excluded",
            }:
                continue
            registry_row = None
        raw_smiles = (
            pool_row.get("canonical_smiles")
            or pool_row.get("smiles")
            or ""
        )
        source = pool_row.get(
            "source",
            registry_row.get("source", "") if registry_row else "",
        )
        action = (
            action_for_row(registry_row)
            if registry_row else "unchanged"
        )
        if action == "exclude":
            if registry_row:
                registry_row["target_status"] = "excluded"
                if registry_row.get("execution_status") != "excluded":
                    registry_row["execution_status"] = "pending_exclusion"
            continue
        if action == "unresolved":
            if registry_row:
                registry_row["target_status"] = "unresolved"
                registry_row["target_error"] = "effective tag is unresolved"
            report_rows.append({
                "target_mol_id": "",
                "target_smiles": "",
                "member_mol_id": (
                    registry_row.get("mol_id", "") if registry_row else ""
                ),
                "member_source": source,
                "member_action": action,
                "member_tag": (
                    registry_row.get("effective_tag", "")
                    if registry_row else ""
                ),
                "role": "unresolved",
                "survivor_mol_id": "",
                "identity_changed": "",
                "target_error": "effective tag is unresolved",
            })
            unresolved += 1
            continue

        target_smiles = raw_smiles
        if action == "level2":
            if registry_row.get("execution_status") == "repaired":
                target_smiles = registry_row.get("smiles", raw_smiles)
                reason = ""
            else:
                target_smiles, reason = level2_smiles(registry_row)
            if not target_smiles:
                registry_row["target_status"] = "error"
                registry_row["target_error"] = reason or "target SMILES is empty"
                report_rows.append({
                    "target_mol_id": "",
                    "target_smiles": "",
                    "member_mol_id": registry_row.get("mol_id", ""),
                    "member_source": source,
                    "member_action": action,
                    "member_tag": registry_row.get("effective_tag", ""),
                    "role": "error",
                    "survivor_mol_id": "",
                    "identity_changed": "",
                    "target_error": registry_row["target_error"],
                })
                errors += 1
                continue
        try:
            raw_id = row_id
            if not is_molecule_id(raw_id):
                raise ValueError(f"non-current source mol_id: {raw_id!r}")
            if target_smiles == raw_smiles:
                target_id = raw_id
            else:
                target_smiles = canonical_identity_smiles(target_smiles)
                target_id = molecule_id(target_smiles)
        except ValueError as exc:
            if registry_row:
                registry_row["target_status"] = "error"
                registry_row["target_error"] = str(exc)
            report_rows.append({
                "target_mol_id": "",
                "target_smiles": "",
                "member_mol_id": (
                    registry_row.get("mol_id", "") if registry_row else ""
                ),
                "member_source": source,
                "member_action": action,
                "member_tag": (
                    registry_row.get("effective_tag", "")
                    if registry_row else ""
                ),
                "role": "error",
                "survivor_mol_id": "",
                "identity_changed": "",
                "target_error": str(exc),
            })
            errors += 1
            continue

        if registry_row:
            registry_row["target_smiles"] = target_smiles
            registry_row["target_mol_id"] = target_id
        member = {
            "row_id": row_id,
            "mol_id": (
                registry_row.get("mol_id")
                if registry_row else pool_row.get("mol_id")
            ) or raw_id,
            "source": source,
            "action": action,
            "tag": registry_row.get("effective_tag", "") if registry_row else "",
            "raw_mol_id": raw_id,
            "target_mol_id": target_id,
            "target_smiles": target_smiles,
            "changes_identity": raw_id != target_id,
            "registry_row": registry_row,
        }
        members_by_target.setdefault(target_id, []).append(member)

    duplicate_groups = 0
    duplicate_rows = 0
    ready_level2 = 0
    for target_id, members in sorted(members_by_target.items()):
        ranked = sorted(
            members,
            key=lambda member: (
                member["changes_identity"],
                {"unchanged": 0, "accept": 0, "level1": 1, "level2": 2}.get(
                    member["action"], 3
                ),
                _source_priority(member["source"]),
                member["mol_id"],
            ),
        )
        survivor = ranked[0]
        merged_ids = "|".join(
            sorted({str(member["mol_id"]) for member in members})
        )
        survivor_row = survivor["registry_row"]
        if survivor_row:
            survivor_row["merged_source_ids"] = merged_ids
            survivor_row["target_status"] = (
                "ready" if survivor["action"] == "level2" else "existing"
            )
            if survivor_row.get("execution_status") == "merged_duplicate":
                survivor_row["execution_status"] = "pending"
        if survivor["action"] == "level2":
            ready_level2 += 1

        if len(members) > 1:
            duplicate_groups += 1
            duplicate_rows += len(members) - 1
        for member in ranked:
            role = "survivor" if member is survivor else "duplicate"
            registry_row = member["registry_row"]
            if role == "duplicate" and registry_row:
                registry_row["target_status"] = "duplicate"
                registry_row["duplicate_of_mol_id"] = target_id
                registry_row["merged_source_ids"] = merged_ids
                registry_row["execution_status"] = "merged_duplicate"
                registry_row["failure_reason"] = ""
            report_rows.append({
                "target_mol_id": target_id,
                "target_smiles": member["target_smiles"],
                "member_mol_id": member["mol_id"],
                "member_source": member["source"],
                "member_action": member["action"],
                "member_tag": member["tag"],
                "role": role,
                "survivor_mol_id": survivor["mol_id"],
                "identity_changed": str(member["changes_identity"]).lower(),
                "target_error": "",
            })

    if write_report:
        fields = [
            "target_mol_id",
            "target_smiles",
            "member_mol_id",
            "member_source",
            "member_action",
            "member_tag",
            "role",
            "survivor_mol_id",
            "identity_changed",
            "target_error",
        ]
        _write_csv_atomic(TARGET_PLAN_CSV, report_rows, fields)

    summary = {
        "targets": len(members_by_target),
        "ready_level2": ready_level2,
        "duplicate_groups": duplicate_groups,
        "duplicate_rows": duplicate_rows,
        "errors": errors,
        "unresolved": unresolved,
    }
    print(
        "Target plan: "
        + " ".join(f"{key}={value}" for key, value in summary.items())
    )
    return summary


def execute_level2(
    rows: dict[str, dict],
    cache: dict,
    execute: bool,
    limit: int,
    flush_every: int,
    retry_failed: bool = False,
) -> None:
    level2_rows = [
        row for row in rows.values()
        if action_for_row(row) == "level2" and not is_terminal_row(row)
    ]
    unplanned = [row for row in level2_rows if not row.get("target_status")]
    target_errors = [
        row for row in level2_rows if row.get("target_status") == "error"
    ]
    if unplanned:
        print(
            f"[FAIL] unplanned Level 2 rows: {len(unplanned)}; "
            "run scan or plan_targets first"
        )
        return
    if target_errors:
        print(
            f"[WARNING] skipping Level 2 target errors: "
            f"{len(target_errors)}"
        )
        for row in target_errors[:20]:
            print(
                f"  mol_id={row.get('mol_id', '')} tag={row['effective_tag']} "
                f"reason={row.get('target_error', '')}"
            )
    deferred = [
        row for row in level2_rows
        if row.get("execution_status") in FAILED_EXECUTION_STATUSES
    ]
    if deferred and not retry_failed:
        print(
            f"Level 2 deferred failures skipped: {len(deferred)} "
            "(use --retry-failed to retry)"
        )
    selected = [
        row for row in level2_rows
        if row.get("target_status") == "ready"
        and not row.get("tag_conflict")
        and should_execute_status(
            row.get("execution_status", "pending"), retry_failed
        )
    ]
    selected.sort(key=lambda row: str(row["mol_id"]))
    if limit > 0:
        selected = selected[:limit]
    print(f"Level 2 selected: {len(selected)}")
    print(
        f"Level 2 run config: checkpoint_every={flush_every} molecules "
        f"retry_failed={str(retry_failed).lower()} "
        "failure_policy=defer"
    )
    commercial_repairs = [
        (
            str(row.get("mol_id") or molecule_id(row["smiles"])),
            str(row.get("target_mol_id", "")),
        )
        for row in selected
        if "commercial" in str(row.get("library_membership", "")).split("|")
    ]
    if commercial_repairs:
        from pool_bo.generation.commercial_library import (
            preflight_commercial_identity_repairs,
        )
        commercial_preflight = preflight_commercial_identity_repairs(
            commercial_repairs
        )
        print(
            "Commercial Level 2 preflight: "
            f"planned={commercial_preflight['planned']} "
            f"same_identity={commercial_preflight['same_identity']} "
            f"retarget={commercial_preflight['retarget']} "
            f"resumed={commercial_preflight['resumed']}"
        )
    if not execute:
        for row in selected[:20]:
            print(
                f"[dry-run] mol_id={row.get('mol_id', '')} "
                f"tag={row['effective_tag']}"
            )
        return

    from pool_bo.generation.compute_pool_xtb import calculate_raw_quantum
    from pool_bo.generation.shared_quantum_calculation_service import (
        SharedQuantumCalculationService,
    )

    pool_rows, pool_fields = load_pool_rows()
    pool_by_id = {str(row["mol_id"]): row for row in pool_rows}
    repair_quantum_service = SharedQuantumCalculationService(shared_cache())
    failures = []
    dirty = 0
    repaired_count = 0
    deferred_count = 0
    permanent_count = 0

    def checkpoint(processed: int) -> None:
        nonlocal dirty
        dirty += 1
        if dirty >= flush_every:
            _persist_repair_checkpoint(
                cache=cache,
                pool_rows=pool_rows,
                pool_fields=pool_fields,
                rows=rows,
                failures=failures,
            )
            dirty = 0
            print(
                f"[CHECKPOINT] saved processed={processed}/{len(selected)} "
                f"repaired={repaired_count} deferred={deferred_count} "
                f"permanent={permanent_count} "
                f"interval={flush_every}"
            )

    for position, row in enumerate(selected, 1):
        old_mol_id = row.get("mol_id") or molecule_id(row["smiles"])
        mol_id = old_mol_id
        new_smiles = canonical_identity_smiles(
            row.get("target_smiles", "").strip()
        )
        reason = row.get("target_error", "")
        if not new_smiles:
            row["execution_status"] = "failed_deferred"
            row["failure_reason"] = reason or "planned target SMILES is empty"
            row["failure_tag"] = "level2_failed_deferred"
            failures.append({
                "mol_id": old_mol_id,
                "level": 2,
                "reason": row["failure_reason"],
            })
            deferred_count += 1
            print(
                f"[DEFERRED][{failure_kind(row['failure_reason'])}] "
                f"mol_id={old_mol_id} "
                f"reason={compact_failure_reason(row['failure_reason'])}"
            )
            row["updated_at"] = now()
            checkpoint(position)
            continue
        original_head_type = int(row["head_type"])
        detected = classify_cationic_head_type(new_smiles, Config().HEAD_SMARTS)
        allow_head_change = (
            row.get("effective_tag") in {
                "relocate_guanidinium_proton_then_recompute",
                "transfer_proton_to_higher_priority_head_then_recompute",
                "strip_counterions_then_recompute",
                "normalize_mixed_internal_salt_then_recompute",
                "remove_spurious_protonation_then_recompute",
                "transfer_internal_proton_then_recompute",
            }
        )
        if detected is None or (
            int(detected) != original_head_type and not allow_head_change
        ):
            reason = (
                f"head mismatch: expected={original_head_type} "
                f"detected={detected}"
            )
            row["execution_status"] = "failed_deferred"
            row["failure_reason"] = reason
            row["failure_tag"] = "level2_failed_deferred"
            failures.append({"mol_id": old_mol_id, "level": 2, "reason": reason})
            deferred_count += 1
            print(
                f"[DEFERRED][{failure_kind(reason)}] "
                f"mol_id={old_mol_id} "
                f"reason={compact_failure_reason(reason)}"
            )
            row["updated_at"] = now()
            checkpoint(position)
            continue
        head_type = int(detected)
        new_mol_id = molecule_id(new_smiles)
        if row.get("target_mol_id") != new_mol_id:
            reason = (
                f"target identity drift: planned={row.get('target_mol_id', '')} "
                f"actual={new_mol_id}"
            )
            row["execution_status"] = "failed_deferred"
            row["failure_reason"] = reason
            row["failure_tag"] = "level2_failed_deferred"
            failures.append({"mol_id": old_mol_id, "level": 2, "reason": reason})
            deferred_count += 1
            print(
                f"[DEFERRED][{failure_kind(reason)}] "
                f"mol_id={old_mol_id} "
                f"reason={compact_failure_reason(reason)}"
            )
            row["updated_at"] = now()
            checkpoint(position)
            continue
        print(
            f"[{position}/{len(selected)}] mol_id={new_mol_id} full recompute"
        )
        existing_target = cache.get(new_smiles)
        reuse_target = (
            new_smiles != row["smiles"]
            and _usable_cache_entry(existing_target)
            and entry_molecule_id(new_smiles, existing_target) == new_mol_id
        )
        if reuse_target:
            props = dict(existing_target.get("props", {}))
            d3d = dict(existing_target.get("d3d", {}))
            computation_metadata = {
                "molden": dict(existing_target.get("molden_metadata", {}))
            }
            print(f"  reusing existing target cache for mol_id={new_mol_id}")
        else:
            try:
                candidate, props, d3d, computation_metadata = (
                    repair_quantum_service.run_repair_calculation(
                        canonical_smiles=new_smiles,
                        head_type=head_type,
                        mol_id=new_mol_id,
                        calculator=calculate_raw_quantum,
                    )
                )
                new_smiles = candidate.canonical_smiles
                new_mol_id = str(candidate.mol_id)
            except Exception as exc:
                props, d3d = {}, {}
                computation_metadata = {}
                reason = str(exc)
        if not props or not d3d or props.get("status") == "failed":
            reason = reason or props.get("reason", "full recompute failed")
            permanent_molden_failure = is_permanent_molden_occupation_failure(
                reason
            )
            permanent_multiwfn_failure = (
                is_permanent_multiwfn_descriptor_failure(
                    reason,
                    new_smiles,
                    head_type,
                    row.get("detected_issues", ""),
                )
            )
            permanent_conformer_failure = is_permanent_conformer_failure(reason)
            if permanent_molden_failure:
                mark_permanent_molden_occupation_failure(row, reason)
            elif permanent_multiwfn_failure:
                mark_permanent_multiwfn_descriptor_failure(row, reason)
            elif permanent_conformer_failure:
                mark_permanent_conformer_failure(row, reason)
            else:
                row["execution_status"] = "failed_deferred"
                row["failure_reason"] = reason
                row["failure_tag"] = "level2_failed_deferred"
            molden_metadata = computation_metadata.get("molden", {})
            row["molden_etemp_k"] = molden_metadata.get(
                "electronic_temperature_k", ""
            )
            row["molden_occupation_mode"] = molden_metadata.get(
                "occupation_mode", ""
            )
            row["molden_temperature_attempts"] = json.dumps(
                molden_metadata.get("attempts", []),
                ensure_ascii=False,
                separators=(",", ":"),
            )
            failures.append({"mol_id": old_mol_id, "level": 2, "reason": reason})
            if (
                permanent_molden_failure
                or permanent_multiwfn_failure
                or permanent_conformer_failure
            ):
                permanent_count += 1
            else:
                deferred_count += 1
            if permanent_molden_failure:
                print(
                    f"[PERMANENT][{failure_kind(reason)}] "
                    f"mol_id={new_mol_id} "
                    f"tag={EXCLUDE_MOLDEN_OCCUPATION_FAILURE_TAG} "
                    f"reason={compact_failure_reason(reason)}"
                )
            elif permanent_multiwfn_failure:
                print(
                    f"[PERMANENT][{failure_kind(reason)}] "
                    f"mol_id={new_mol_id} "
                    f"tag={EXCLUDE_MULTIWFN_DESCRIPTOR_FAILURE_TAG} "
                    f"reason={compact_failure_reason(reason)}"
                )
            elif permanent_conformer_failure:
                print(
                    f"[PERMANENT][{failure_kind(reason)}] "
                    f"mol_id={new_mol_id} "
                    "tag=exclude_conformer_failure "
                    f"reason={compact_failure_reason(reason)}"
                )
            else:
                print(
                    f"[DEFERRED][{failure_kind(reason)}] "
                    f"mol_id={new_mol_id} "
                    f"reason={compact_failure_reason(reason)}"
                )
        else:
            old_smiles = row["smiles"]
            cache.pop(old_smiles, None)
            new_mol = Chem.MolFromSmiles(new_smiles)
            if new_mol is None:
                raise ValueError(f"invalid SMILES after Level 2: {new_mol_id}")
            new_elements = {
                atom.GetSymbol() for atom in Chem.AddHs(new_mol).GetAtoms()
            }
            cache[new_smiles] = {
                "mol_id": new_mol_id,
                "head_type": head_type,
                "props": props,
                "d3d": d3d,
                "volpol_metadata": build_volpol_metadata(new_elements),
                "molden_metadata": computation_metadata.get("molden", {}),
            }
            pool_row = pool_by_id.get(mol_id)
            if pool_row is not None:
                for key in ("canonical_smiles", "smiles"):
                    if key in pool_row:
                        pool_row[key] = new_smiles
                if "head_type" in pool_row:
                    pool_row["head_type"] = str(head_type)
                pool_row["mol_id"] = new_mol_id
            if "commercial" in str(row.get("library_membership", "")).split("|"):
                from pool_bo.generation.commercial_library import repair_commercial_identity
                if not repair_commercial_identity(
                    old_mol_id,
                    canonical_smiles=new_smiles,
                    head_type=head_type,
                ):
                    raise RuntimeError(
                        f"Commercial repair provenance is missing mol_id={old_mol_id}"
                    )
            row["smiles"] = new_smiles
            row["mol_id"] = new_mol_id
            if old_mol_id != new_mol_id:
                row["previous_mol_id"] = old_mol_id
            row["head_type"] = str(head_type)
            row["execution_status"] = "repaired"
            row["failure_reason"] = ""
            row["failure_tag"] = ""
            molden_metadata = computation_metadata.get("molden", {})
            row["molden_etemp_k"] = molden_metadata.get(
                "electronic_temperature_k", ""
            )
            row["molden_occupation_mode"] = molden_metadata.get(
                "occupation_mode", ""
            )
            row["molden_temperature_attempts"] = json.dumps(
                molden_metadata.get("attempts", []),
                ensure_ascii=False,
                separators=(",", ":"),
            )
            repaired_count += 1
            _rekey_registry_row(
                rows,
                old_mol_id=old_mol_id,
                new_mol_id=new_mol_id,
                row=row,
            )
        row["updated_at"] = now()
        checkpoint(position)
    if dirty:
        _persist_repair_checkpoint(
            cache=cache,
            pool_rows=pool_rows,
            pool_fields=pool_fields,
            rows=rows,
            failures=failures,
        )
        print(
            f"[CHECKPOINT] final save processed={len(selected)}/{len(selected)} "
            f"repaired={repaired_count} deferred={deferred_count} "
            f"permanent={permanent_count} "
            f"interval={flush_every}"
        )
    print(
        f"[DONE] Level 2 processed={len(selected)} "
        f"repaired={repaired_count} deferred={deferred_count} "
        f"permanent={permanent_count}"
    )


def _merge_survivor_provenance(
    survivor: dict | None,
    *,
    duplicate: dict,
    duplicate_pool: dict | None,
    duplicate_mol_id: str,
) -> None:
    """Attach one finalized duplicate's lineage to a virtual survivor row."""
    if survivor is None:
        return
    merged_ids = {
        value for value in survivor.get("merged_mol_ids", "").split("|")
        if value
    }
    merged_ids.update(
        value for value in duplicate.get("merged_source_ids", "").split("|")
        if value
    )
    merged_ids.update({str(survivor.get("mol_id", "")), duplicate_mol_id})
    if duplicate_pool is not None:
        merged_ids.add(str(duplicate_pool.get("mol_id", "")))

    merged_sources = {
        value for value in survivor.get("merged_sources", "").split("|")
        if value
    }
    merged_sources.update(
        value for value in str(survivor.get("source", "")).split("|")
        if value
    )
    merged_sources.update(
        value for value in str(duplicate.get("source", "")).split("|")
        if value
    )
    if duplicate_pool is not None:
        merged_sources.update(
            value for value in str(duplicate_pool.get("source", "")).split("|")
            if value
        )
    survivor["merged_mol_ids"] = "|".join(
        sorted(value for value in merged_ids if value)
    )
    survivor["merged_sources"] = "|".join(
        sorted(value for value in merged_sources if value)
    )


def finalize(rows: dict[str, dict], execute: bool) -> bool:
    """Finalize exclusions and duplicate merges after a read-only preflight."""
    unresolved = []
    for row in rows.values():
        if is_unresolved_row(row):
            unresolved.append(row)
    if unresolved:
        print(f"[FAIL] unresolved registry rows: {len(unresolved)}")
        return False
    excluded = {
        str(row["mol_id"]): row for row in rows.values()
        if action_for_row(row) == "exclude"
    }
    duplicates = {
        str(row["mol_id"]): row for row in rows.values()
        if row.get("target_status") == "duplicate"
    }
    print(f"Finalize exclusions: {len(excluded)}")
    print(f"Finalize merged duplicates: {len(duplicates)}")
    cache = load_cache()
    cache_by_id = cache_by_mol_id(cache)
    pool_rows, fields = load_pool_rows()
    pool_by_id = {str(row["mol_id"]): row for row in pool_rows}
    for field in ("merged_mol_ids", "merged_sources"):
        if field not in fields:
            fields.append(field)

    commercial_exclusions = {
        mol_id for mol_id, row in excluded.items()
        if "commercial" in str(row.get("library_membership", "")).split("|")
    }

    duplicate_plans: list[dict] = []
    provenance_errors: list[str] = []
    commercial_repairs: list[tuple[str, str]] = []
    for mol_id, duplicate in sorted(duplicates.items()):
        survivor_id = str(duplicate.get("duplicate_of_mol_id", "")).strip()
        survivor = pool_by_id.get(survivor_id)
        duplicate_pool = pool_by_id.get(mol_id)
        memberships = {
            value for value in str(
                duplicate.get("library_membership", "")
            ).split("|")
            if value
        }
        commercial_member = "commercial" in memberships
        cache_only = memberships == {"cache"}
        if not survivor_id or survivor_id == mol_id:
            provenance_errors.append(
                f"mol_id={mol_id} has invalid survivor_mol_id={survivor_id!r}"
            )
            continue
        if survivor is None or duplicate_pool is None:
            if commercial_member:
                pass
            elif cache_only:
                if survivor is None and survivor_id not in cache_by_id:
                    provenance_errors.append(
                        "cache-only duplicate survivor is missing from both "
                        f"virtual library and shared cache: mol_id={mol_id} "
                        f"survivor_mol_id={survivor_id}"
                    )
                    continue
            else:
                provenance_errors.append(
                    "duplicate provenance row missing: "
                    f"mol_id={mol_id} survivor_mol_id={survivor_id} "
                    f"membership={'|'.join(sorted(memberships)) or 'unknown'}"
                )
                continue

        target_smiles = ""
        target_head = 0
        if commercial_member:
            survivor_registry = rows.get(survivor_id, {})
            target_smiles = str(
                survivor_registry.get("smiles")
                or duplicate.get("target_smiles", "")
            ).strip()
            try:
                target_head = int(
                    survivor_registry.get("head_type")
                    or duplicate.get("head_type", 0)
                )
            except (TypeError, ValueError):
                target_head = 0
            if not target_smiles or target_head not in {1, 2, 3, 4}:
                provenance_errors.append(
                    f"commercial duplicate target identity is incomplete: mol_id={mol_id}"
                )
                continue
            commercial_repairs.append((mol_id, survivor_id))
        duplicate_plans.append({
            "mol_id": mol_id,
            "duplicate": duplicate,
            "survivor_id": survivor_id,
            "survivor": survivor,
            "duplicate_pool": duplicate_pool,
            "commercial_member": commercial_member,
            "target_smiles": target_smiles,
            "target_head": target_head,
        })

    removed_ids = set(excluded) | set(duplicates)
    final_pool_rows = [
        row for row in pool_rows if str(row["mol_id"]) not in removed_ids
    ]
    try:
        final_ids = [
            molecule_id(row.get("canonical_smiles") or row.get("smiles") or "")
            for row in final_pool_rows
        ]
    except Exception as error:
        provenance_errors.append(f"final virtual identity validation failed: {error}")
        final_ids = []
    if final_ids and len(final_ids) != len(set(final_ids)):
        provenance_errors.append(
            "final virtual library would still contain duplicate target identities"
        )

    commercial_preflight_pairs = list(commercial_repairs)
    commercial_preflight_pairs.extend(
        (mol_id, mol_id) for mol_id in sorted(commercial_exclusions)
    )
    if commercial_preflight_pairs:
        try:
            from pool_bo.generation.commercial_library import (
                preflight_commercial_identity_repairs,
            )
            preflight_commercial_identity_repairs(commercial_preflight_pairs)
        except (FileNotFoundError, ValueError) as error:
            provenance_errors.append(str(error))

    if provenance_errors:
        print(
            f"[FAIL] finalize provenance preflight failed: "
            f"{len(provenance_errors)}"
        )
        for error in provenance_errors[:20]:
            print(f"  {error}")
        return False

    print(
        "Finalize provenance preflight: "
        f"duplicates={len(duplicate_plans)} "
        f"cache_only={sum(str(plan['duplicate'].get('library_membership', '')) == 'cache' for plan in duplicate_plans)} "
        f"commercial={len(commercial_repairs)}"
    )
    if not execute:
        print("[dry-run] no files changed")
        return True

    for mol_id in excluded:
        record = cache_by_id.get(mol_id)
        if record:
            cache.pop(record[0], None)
        excluded[mol_id]["execution_status"] = "excluded"
        excluded[mol_id]["updated_at"] = now()

    merge_audit = []
    for plan in duplicate_plans:
        mol_id = plan["mol_id"]
        duplicate = plan["duplicate"]
        survivor_id = plan["survivor_id"]
        survivor = plan["survivor"]
        duplicate_pool = plan["duplicate_pool"]
        _merge_survivor_provenance(
            survivor,
            duplicate=duplicate,
            duplicate_pool=duplicate_pool,
            duplicate_mol_id=mol_id,
        )
        record = cache_by_id.get(mol_id)
        if record:
            cache.pop(record[0], None)
        duplicate["execution_status"] = "merged_duplicate"
        duplicate["updated_at"] = now()
        merge_audit.append({
            "target_mol_id": duplicate.get("target_mol_id", ""),
            "target_smiles": duplicate.get("target_smiles", ""),
            "survivor_mol_id": survivor_id,
            "removed_mol_id": mol_id,
            "removed_source": (
                duplicate_pool.get("source", "")
                if duplicate_pool is not None
                else duplicate.get("source", "")
            ),
            "effective_tag": duplicate.get("effective_tag", ""),
            "updated_at": now(),
        })

    _validate_registry_rows(rows, context="Finalize registry")
    cache_by_mol_id(cache)

    if commercial_exclusions:
        from pool_bo.generation.commercial_library import exclude_commercial_molecules
        changed = exclude_commercial_molecules(commercial_exclusions)
        print(f"Commercial products marked unavailable after quantum exclusion: {changed}")
    if commercial_repairs:
        from pool_bo.generation.commercial_library import repair_commercial_identity
        for plan in duplicate_plans:
            if not plan["commercial_member"]:
                continue
            if not repair_commercial_identity(
                plan["mol_id"],
                canonical_smiles=plan["target_smiles"],
                head_type=plan["target_head"],
            ):
                raise RuntimeError(
                    "Commercial duplicate provenance changed after successful "
                    f"preflight: mol_id={plan['mol_id']}"
                )

    save_cache(cache)
    save_pool_rows(final_pool_rows, fields)
    with EXCLUDED_CSV.open("w", encoding="utf-8", newline="") as handle:
        out_fields = [
            "mol_id", "smiles", "effective_tag",
            "detected_issues", "failure_reason", "updated_at",
        ]
        writer = csv.DictWriter(handle, fieldnames=out_fields)
        writer.writeheader()
        for mol_id in sorted(excluded):
            writer.writerow({key: excluded[mol_id].get(key, "") for key in out_fields})
    merge_fields = [
        "target_mol_id",
        "target_smiles",
        "survivor_mol_id",
        "removed_mol_id",
        "removed_source",
        "effective_tag",
        "updated_at",
    ]
    _write_csv_atomic(TARGET_MERGE_CSV, merge_audit, merge_fields)
    save_registry(rows)
    print("[PASS] finalized corrected and target-deduplicated pool")
    return True


def verify() -> int:
    rows = scan()
    unresolved = []
    for row in rows.values():
        if is_unresolved_row(row):
            unresolved.append(row)
    print_status(rows)
    if unresolved:
        print(f"[FAIL] unresolved: {len(unresolved)}")
        return 1
    print("[PASS] registry has no unresolved rows")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    snap = sub.add_parser("snapshot")
    snap.add_argument("--execute", action="store_true")
    snap.add_argument("--force", action="store_true")
    scan_parser = sub.add_parser("scan")
    scan_parser.add_argument(
        "--full",
        action="store_true",
        help="rescan all registry rows, including terminal rows",
    )
    scan_parser.add_argument(
        "--refresh-audit",
        action="store_true",
        help="rerun the VolPol audit before active scan",
    )
    scan_parser.add_argument(
        "--verbose",
        action="store_true",
        help="show detailed action/execution/target counters",
    )
    sub.add_parser("plan_targets")
    status_parser = sub.add_parser("status")
    status_parser.add_argument(
        "--verbose",
        action="store_true",
        help="show detailed action/execution/target counters",
    )
    run = sub.add_parser("execute")
    run.add_argument("--level", type=int, choices=(1, 2), required=True)
    run.add_argument("--execute", action="store_true")
    run.add_argument("--limit", type=int, default=0)
    run.add_argument("--flush-every", type=int, default=25)
    run.add_argument(
        "--retry-failed",
        action="store_true",
        help="explicitly retry rows deferred after an earlier failure",
    )
    final = sub.add_parser("finalize")
    final.add_argument("--execute", action="store_true")
    sub.add_parser("verify")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    INTEGRITY.mkdir(parents=True, exist_ok=True)
    if args.command == "snapshot":
        snapshot(args.execute, args.force)
        return 0
    if args.command == "scan":
        rows = scan(
            full=args.full,
            refresh_audit=args.refresh_audit,
        )
        print_status(rows, verbose=args.verbose)
        return 0
    if args.command == "status":
        print_status(load_registry(), verbose=args.verbose)
        return 0
    if args.command == "plan_targets":
        rows = load_registry()
        plan_targets(rows, write_report=True)
        save_registry(rows)
        print_status(rows)
        return 0
    if args.command == "execute":
        if args.flush_every < 1:
            raise SystemExit("--flush-every must be at least 1")
        rows = load_registry()
        cache = load_cache()
        if args.level == 1:
            execute_level1(
                rows,
                cache,
                args.execute,
                args.limit,
                args.flush_every,
                args.retry_failed,
            )
        else:
            execute_level2(
                rows,
                cache,
                args.execute,
                args.limit,
                args.flush_every,
                args.retry_failed,
            )
        return 0
    if args.command == "finalize":
        return 0 if finalize(load_registry(), args.execute) else 1
    if args.command == "verify":
        return verify()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
