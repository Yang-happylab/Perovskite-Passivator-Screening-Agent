#!/usr/bin/env python3
"""Audit VolPol reference ordering and shared-cache completeness.

This script is read-only with respect to the sole raw-quantum cache. Every
entry must carry complete present-elements-only-v1 metadata matching its
actual molecular elements. Missing or unsupported provenance is suspect.

It writes one detailed report and shared-cache repair lists under
``data/integrity/``. Experimental, virtual, and commercial membership never
creates a second quantum dataset.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rdkit import Chem


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from pool_bo.generation.molecule_identity import (
    entry_molecule_id,
    xtb_output_dir,
)
from pool_bo.generation.quantum_cache import SharedQuantumCache
from pool_bo.paths import shared_quantum_xtb_dir
from pool_bo.quantum.multiwfn_descriptors import (
    VOLPOL_DESCRIPTOR_KEYS,
    VOLPOL_REFERENCE_MODE,
)
WORKSPACE = ROOT.parent
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))


EXPECTED_KEYS = set(VOLPOL_DESCRIPTOR_KEYS)
DEFAULT_AUDIT_WORKERS = min(12, max(1, os.cpu_count() or 1))

INTEGRITY_DIR = ROOT / "data" / "integrity"


def actual_element_order(smiles: str) -> list[str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("invalid SMILES")
    periodic_table = Chem.GetPeriodicTable()
    elements = {atom.GetSymbol() for atom in Chem.AddHs(mol).GetAtoms()}
    return sorted(elements, key=periodic_table.GetAtomicNumber)


def volpol_keys(entry: dict) -> set[str]:
    keys = set()
    for name in ("props", "d3d"):
        container = entry.get(name, {})
        if not isinstance(container, dict):
            continue
        keys.update(
            key for key in container
            if key.startswith(("mwfn_Vol_", "mwfn_Pol_"))
        )
    return keys


def volpol_metadata(entry: dict) -> dict:
    metadata = entry.get("volpol_metadata", {})
    if not isinstance(metadata, dict):
        metadata = {}
    if not metadata:
        calculation_metadata = entry.get("molden_metadata", {})
        if isinstance(calculation_metadata, dict):
            nested = calculation_metadata.get("volpol_metadata", {})
            if isinstance(nested, dict):
                metadata = nested
    return dict(metadata) if isinstance(metadata, dict) else {}


def metadata_mode(entry: dict) -> str:
    return str(volpol_metadata(entry).get("reference_mode", ""))


def audit_entry(
    record_id: str,
    smiles: str,
    entry: dict,
    dataset: str,
    additional_reasons: list[str] | None = None,
) -> dict:
    reasons = list(additional_reasons or [])
    try:
        actual = actual_element_order(smiles)
    except ValueError:
        actual = []
        reasons.append("invalid_smiles")

    metadata = volpol_metadata(entry)
    mode = str(metadata.get("reference_mode", ""))
    provenance = mode or "missing"
    if mode == VOLPOL_REFERENCE_MODE:
        recorded_elements = metadata.get("reference_elements")
        if not isinstance(recorded_elements, list) or not all(
            isinstance(value, str) for value in recorded_elements
        ):
            recorded_elements = []
            reasons.append("incomplete_present_elements_metadata")
        recorded_elements = list(recorded_elements)
        if actual and recorded_elements != actual:
            reasons.append("reference_order_mismatch")
    elif mode:
        recorded_elements = []
        reasons.append("unsupported_reference_mode:" + mode)
    else:
        recorded_elements = []
        reasons.append("missing_volpol_metadata")

    keys = volpol_keys(entry)
    missing_keys = sorted(EXPECTED_KEYS - keys)
    extra_keys = sorted(keys - EXPECTED_KEYS)
    if missing_keys:
        reasons.append("missing_keys:" + ",".join(missing_keys))
    if extra_keys:
        reasons.append("unexpected_keys:" + ",".join(extra_keys))

    status = "safe" if not reasons else "suspect"
    return {
        "dataset": dataset,
        "mol_id": record_id,
        "status": status,
        "provenance": provenance,
        "actual_element_order": ",".join(actual),
        "recorded_reference_elements": ",".join(recorded_elements),
        "volpol_key_count": len(keys),
        "reason": ";".join(reasons),
        "smiles": smiles,
    }


def write_id_list(path: Path, values: list[str]) -> None:
    path.write_text(
        "".join(f"{value}\n" for value in sorted(set(map(str, values)))),
        encoding="utf-8",
    )


def _positive_worker_count(value: str) -> int:
    try:
        workers = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("workers must be an integer") from exc
    if workers < 1:
        raise argparse.ArgumentTypeError("workers must be at least 1")
    return workers


def _parallel_audit_map(function, items: list, workers: int) -> list[dict]:
    """Evaluate independent audit rows in order; all writes stay in main."""
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if workers == 1 or len(items) < 2:
        return [function(item) for item in items]
    chunksize = max(1, len(items) // (workers * 8))
    with ProcessPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(function, items, chunksize=chunksize))


def _audit_shared_item(item: tuple) -> dict:
    stable_id, smiles, entry = item
    molden_path = (
        xtb_output_dir(shared_quantum_xtb_dir(), stable_id)
        / "molden.input"
    )
    additional_reasons = [] if molden_path.is_file() else ["missing_molden_input"]
    return audit_entry(
        stable_id,
        smiles,
        entry,
        "shared_quantum",
        additional_reasons=additional_reasons,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=INTEGRITY_DIR,
    )
    parser.add_argument(
        "--workers",
        type=_positive_worker_count,
        default=DEFAULT_AUDIT_WORKERS,
        help=(
            "bounded process workers "
            f"(default: {DEFAULT_AUDIT_WORKERS}; use 1 for serial parity)"
        ),
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    audit_started = time.perf_counter()

    shared_cache = dict(SharedQuantumCache().entries())
    shared_items = []
    for smiles, entry in shared_cache.items():
        if not isinstance(entry, dict):
            continue
        stable_id = entry_molecule_id(smiles, entry)
        shared_items.append((stable_id, smiles, entry))
    shared_items.sort(key=lambda item: item[0])
    rows = _parallel_audit_map(
        _audit_shared_item,
        shared_items,
        args.workers,
    )

    detail_path = args.output_dir / "volpol_integrity_audit.csv"
    fields = [
        "dataset",
        "mol_id",
        "status",
        "provenance",
        "actual_element_order",
        "recorded_reference_elements",
        "volpol_key_count",
        "reason",
        "smiles",
    ]
    with detail_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted(
            rows,
            key=lambda row: (row["dataset"], row["mol_id"]),
        ))

    shared_repair = [
        str(row["mol_id"]) for row in rows
        if row["dataset"] == "shared_quantum" and row["status"] == "suspect"
    ]
    shared_full_recompute = [
        str(row["mol_id"]) for row in rows
        if row["dataset"] == "shared_quantum"
        and row["status"] == "suspect"
        and "missing_molden_input" in row["reason"]
    ]
    shared_local_volpol = sorted(set(shared_repair) - set(shared_full_recompute))
    shared_list_path = args.output_dir / "repair_volpol_reference_order.txt"
    shared_local_path = args.output_dir / "repair_volpol_local_only.txt"
    shared_full_path = args.output_dir / "repair_volpol_full_recompute.txt"
    write_id_list(shared_list_path, shared_repair)
    write_id_list(shared_local_path, shared_local_volpol)
    write_id_list(shared_full_path, shared_full_recompute)

    status_counts = Counter((row["dataset"], row["status"]) for row in rows)
    provenance_counts = Counter(
        (row["dataset"], row["provenance"], row["status"]) for row in rows
    )
    reason_counts = Counter(
        (row["dataset"], row["reason"]) for row in rows
        if row["status"] == "suspect"
    )
    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "assumptions": {
            "required_reference_mode": VOLPOL_REFERENCE_MODE,
        },
        "status_counts": {
            f"{dataset}:{status}": count
            for (dataset, status), count in sorted(status_counts.items())
        },
        "provenance_counts": {
            f"{dataset}:{provenance}:{status}": count
            for (dataset, provenance, status), count in sorted(provenance_counts.items())
        },
        "reason_counts": {
            f"{dataset}:{reason}": count
            for (dataset, reason), count in reason_counts.most_common()
        },
        "outputs": {
            "detail_csv": str(detail_path),
            "shared_repair_list": str(shared_list_path),
            "shared_local_volpol_list": str(shared_local_path),
            "shared_full_recompute_list": str(shared_full_path),
        },
    }
    summary_path = args.output_dir / "volpol_integrity_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Shared cache safe: {status_counts.get(('shared_quantum', 'safe'), 0)}")
    print(f"Shared cache suspect: {status_counts.get(('shared_quantum', 'suspect'), 0)}")
    print(f"Detail: {detail_path}")
    print(f"Shared repair list: {shared_list_path}")
    print(f"Shared local VolPol list: {shared_local_path} ({len(shared_local_volpol)})")
    print(f"Shared full recompute list: {shared_full_path} ({len(shared_full_recompute)})")
    print(f"Summary: {summary_path}")
    print(
        "VolPol audit complete: "
        f"rows={len(rows)} workers={args.workers} "
        f"elapsed={time.perf_counter() - audit_started:.1f}s"
    )
    return 1 if shared_repair else 0


if __name__ == "__main__":
    raise SystemExit(main())
