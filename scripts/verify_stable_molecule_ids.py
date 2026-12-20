#!/usr/bin/env python3
"""Verify stable molecule IDs across all managed lists, cache, and artifacts.

This script is read-only and never invokes quantum calculation code.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from pool_bo.generation.molecule_identity import (
    canonical_identity_smiles,
    molecule_id,
    structure_path,
    xtb_output_dir,
)
from pool_bo.generation.commercial_library import load_commercial_molecules
from pool_bo.generation.experimental_library import load_experimental_identity_index
from pool_bo.generation.quantum_cache import SharedQuantumCache
from pool_bo.paths import (
    shared_quantum_structures_dir,
    shared_quantum_xtb_dir,
    virtual_library_path,
)


POOL = virtual_library_path()
XTB_DIR = shared_quantum_xtb_dir()
STRUCT_DIR = shared_quantum_structures_dir()


def _read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only verification of stable molecule IDs across managed lists and artifacts."
    )
    parser.parse_args(argv)
    errors = []
    warnings = []
    virtual_rows = _read_csv(POOL)
    try:
        commercial_rows = load_commercial_molecules().to_dict("records")
        experimental_rows = load_experimental_identity_index().to_dict("records")
    except Exception as exc:
        print(f"[FAIL] managed identity list cannot be loaded: {exc}")
        return 1
    cache = dict(SharedQuantumCache().entries())

    def validate_library(label: str, rows: list[dict]) -> list[str]:
        identities = []
        for position, row in enumerate(rows):
            smiles = row.get("canonical_smiles") or row.get("smiles") or ""
            try:
                canonical = canonical_identity_smiles(smiles)
                expected = molecule_id(canonical)
            except Exception as exc:
                errors.append(f"{label} row {position}: invalid identity: {exc}")
                continue
            if str(smiles) != canonical:
                errors.append(f"{label} row {position}: canonical_smiles mismatch")
            stored = str(row.get("mol_id", ""))
            if stored != expected:
                errors.append(f"{label} row {position}: mol_id mismatch")
            identities.append(expected)
        duplicates = [identity for identity, count in Counter(identities).items() if count > 1]
        if duplicates:
            errors.append(f"{label} duplicate mol_id: {len(duplicates)}")
        return identities

    virtual_ids = validate_library("virtual library", virtual_rows)
    commercial_ids = validate_library("commercial library", commercial_rows)
    experimental_ids = validate_library("experimental index", experimental_rows)

    cache_ids = []
    missing_xtb = []
    missing_xyz = []
    for smiles, entry in cache.items():
        if not isinstance(entry, dict):
            errors.append(f"cache {smiles[:80]}: non-object entry")
            continue
        canonical = canonical_identity_smiles(smiles)
        expected = molecule_id(canonical)
        if str(smiles) != canonical:
            errors.append(f"cache {expected}: canonical_smiles mismatch")
        stored = str(entry.get("mol_id", ""))
        if stored != expected or entry.get("mol_id") != expected:
            errors.append(f"cache {expected}: mol_id mismatch")
        cache_ids.append(expected)
        if entry.get("status") != "failed":
            if not xtb_output_dir(XTB_DIR, expected).is_dir():
                missing_xtb.append(expected)
            if not structure_path(STRUCT_DIR, expected).is_file():
                missing_xyz.append(expected)

    duplicate_cache_ids = [
        identity for identity, count in Counter(cache_ids).items() if count > 1
    ]
    if duplicate_cache_ids:
        errors.append(f"cache duplicate mol_id: {len(duplicate_cache_ids)}")

    virtual_set = set(virtual_ids)
    commercial_set = set(commercial_ids)
    experimental_set = set(experimental_ids)
    active_set = virtual_set | commercial_set | experimental_set
    cache_set = set(cache_ids)
    missing_virtual_cache = virtual_set - cache_set
    missing_commercial_cache = commercial_set - cache_set
    missing_experimental_cache = experimental_set - cache_set
    cache_not_active = cache_set - active_set
    if missing_virtual_cache:
        warnings.append(f"virtual library without cache: {len(missing_virtual_cache)}")
    if missing_commercial_cache:
        warnings.append(f"commercial library without cache: {len(missing_commercial_cache)}")
    if missing_experimental_cache:
        warnings.append(f"experimental index without cache: {len(missing_experimental_cache)}")
    if cache_not_active:
        warnings.append(f"cache outside active library union: {len(cache_not_active)}")
    if missing_xtb:
        warnings.append(f"cache without stable xTB directory: {len(missing_xtb)}")
    if missing_xyz:
        warnings.append(f"cache without stable XYZ: {len(missing_xyz)}")

    print(f"Virtual library rows: {len(virtual_rows)}")
    print(f"Commercial library rows: {len(commercial_rows)}")
    print(f"Experimental index rows: {len(experimental_rows)}")
    print(f"Virtual-commercial overlap: {len(virtual_set & commercial_set)}")
    print(f"Experimental-commercial overlap: {len(experimental_set & commercial_set)}")
    print(f"Experimental-virtual overlap: {len(experimental_set & virtual_set)}")
    print(f"Cache entries: {len(cache)}")
    print(f"Stable xTB paths missing: {len(missing_xtb)}")
    print(f"Stable XYZ paths missing: {len(missing_xyz)}")
    for warning in warnings:
        print(f"[WARN] {warning}")
    for error in errors[:50]:
        print(f"[FAIL] {error}")
    if len(errors) > 50:
        print(f"[FAIL] additional errors: {len(errors) - 50}")
    if errors:
        return 1
    print("[PASS] stable molecule identity is consistent")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
