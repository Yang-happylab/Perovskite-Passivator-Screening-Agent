"""Source-free Uni-Mol2 cohort access through the shared quantum cache."""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Iterable, Mapping

from pool_bo.generation.molecule_identity import is_molecule_id
from pool_bo.generation.quantum_cache import SharedQuantumCache
from pool_bo.model_contracts import active_data_contract
from pool_bo.quantum.property_quality import quantum_property_issue
from pool_bo.training_certification import (
    TrainingCertificationError,
    TrainingCertificationSnapshot,
    load_unimol2_training_record_map,
    quantum_record_sha256,
)


logger = logging.getLogger(__name__)


def load_certified_shared_quantum_rows(
    snapshot: TrainingCertificationSnapshot | None = None,
    *,
    include_properties: bool = False,
) -> tuple[list[dict], TrainingCertificationSnapshot]:
    """Return the exact current-cache intersection certified for Uni-Mol2."""
    certified, snapshot = load_unimol2_training_record_map(snapshot)
    current_entries: dict[str, tuple[str, dict]] = {}
    for canonical_smiles, entry in SharedQuantumCache().entries():
        mol_id = str(entry.get("mol_id", ""))
        if not is_molecule_id(mol_id):
            raise ValueError(f"shared cache contains a non-current mol_id: {mol_id!r}")
        current_entries[mol_id] = (str(canonical_smiles), entry)

    rows: list[dict] = []
    for mol_id in sorted(certified):
        certification = certified[mol_id]
        current = current_entries.get(mol_id)
        if current is None:
            raise TrainingCertificationError(
                f"certified Uni-Mol2 quantum row is missing from the cache: {mol_id}; "
                "run repair scan --full"
            )
        canonical_smiles, entry = current
        if entry.get("status") == "failed":
            raise TrainingCertificationError(
                f"certified Uni-Mol2 quantum row is now failed: {mol_id}; "
                "run repair scan --full"
            )
        if canonical_smiles != certification["canonical_smiles"]:
            raise TrainingCertificationError(
                f"certified Uni-Mol2 SMILES changed in the shared cache: {mol_id}"
            )
        head_type = int(entry.get("head_type", 0))
        if head_type != int(certification["head_type"]):
            raise TrainingCertificationError(
                f"certified Uni-Mol2 head_type changed in the shared cache: {mol_id}"
            )
        props = entry.get("props")
        if not isinstance(props, dict) or not props:
            raise TrainingCertificationError(
                f"certified Uni-Mol2 quantum properties are missing: {mol_id}; "
                "run repair scan --full"
            )
        issue = quantum_property_issue(props)
        if issue is not None:
            raise TrainingCertificationError(
                f"invalid certified Uni-Mol2 quantum labels for {mol_id}: {issue}; "
                "repair the quantum record and run repair scan --full"
            )
        observed_sha = quantum_record_sha256(canonical_smiles, entry)
        if observed_sha != certification["quantum_record_sha256"]:
            raise TrainingCertificationError(
                f"certified Uni-Mol2 quantum record changed: {mol_id}; "
                "run repair scan --full"
            )
        row = {
            "mol_id": mol_id,
            "canonical_smiles": canonical_smiles,
            "head_type": head_type,
            "source": "shared_quantum",
        }
        if include_properties:
            row["props"] = props
        rows.append(row)

    logger.info(
        "Uni-Mol2 training certification: scan=%s eligible=%d ignored_unscanned=%d",
        snapshot.scan_id,
        len(rows),
        len(set(current_entries) - set(certified)),
    )
    return rows, snapshot


def load_validated_unimol2_training_snapshot(
    cache_manifest: Mapping[str, object],
) -> tuple[dict[str, dict], TrainingCertificationSnapshot]:
    """Bind one embedding cache to the current certification and SQLite rows.

    This is the single training-time identity gate. It reuses the published
    certification fingerprints instead of introducing a second database hash
    or another user-facing workflow step.
    """
    expected, snapshot = current_unimol2_training_binding()
    rows, snapshot = load_certified_shared_quantum_rows(
        snapshot,
        include_properties=True,
    )
    mismatches = {
        key: {"observed": cache_manifest.get(key), "expected": value}
        for key, value in expected.items()
        if cache_manifest.get(key) != value
    }
    if mismatches:
        raise TrainingCertificationError(
            "embedding cache is not bound to the current certified quantum "
            f"snapshot: {mismatches}; rebuild the embedding cache"
        )
    return {str(row["mol_id"]): row for row in rows}, snapshot


def current_unimol2_training_binding(
    snapshot: TrainingCertificationSnapshot | None = None,
) -> tuple[dict[str, object], TrainingCertificationSnapshot]:
    """Return the lightweight current certification binding for cache discovery.

    This intentionally does not open the shared quantum SQLite database.  The
    selected cache still passes ``load_validated_unimol2_training_snapshot``
    before training, which performs the full one-time row fingerprint check.
    """
    certified, snapshot = load_unimol2_training_record_map(snapshot)
    expected: dict[str, object] = {
        **active_data_contract(),
        "training_certification_contract": snapshot.manifest["contract"],
        "training_certification_scan_id": snapshot.scan_id,
        "training_certification_manifest_sha256": snapshot.manifest_sha256,
        "training_certification_records_sha256": snapshot.manifest[
            "records_sha256"
        ],
        "identity_fingerprint": shared_quantum_identity_fingerprint(
            {"mol_id": mol_id} for mol_id in certified
        ),
        "n_candidates": len(certified),
        "n_completed": len(certified),
    }
    return expected, snapshot


def load_shared_quantum_rows() -> list[dict]:
    """Return every full-scan-certified quantum identity exactly once.

    Vendor, CAS, price, and list membership are intentionally unavailable at
    this boundary.  Virtual, commercial, experimental, and retained historical
    identities therefore use the same Uni-Mol2 data path and deduplicate only
    by the current ``mol_id``.
    """
    rows, _ = load_certified_shared_quantum_rows()
    return rows


def load_shared_quantum_row_map(mol_ids: Iterable[str]) -> dict[str, dict]:
    requested = {str(value) for value in mol_ids if str(value)}
    entries = SharedQuantumCache().entries_by_mol_ids(requested)
    result: dict[str, dict] = {}
    for mol_id, entry in entries.items():
        if entry.get("status") == "failed":
            continue
        canonical_smiles = str(entry.get("canonical_smiles", ""))
        if not canonical_smiles:
            raise ValueError(f"shared cache row has no canonical_smiles: {mol_id}")
        result[mol_id] = {
            "mol_id": mol_id,
            "canonical_smiles": canonical_smiles,
            "head_type": int(entry["head_type"]),
            "source": "shared_quantum",
        }
    return result


def shared_quantum_identity_fingerprint(rows: Iterable[dict]) -> str:
    identities = sorted(str(row["mol_id"]) for row in rows)
    payload = json.dumps(identities, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()
