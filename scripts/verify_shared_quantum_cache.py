# -*- coding: utf-8 -*-
"""Read-only descriptor-coverage report for shared_quantum_cache.sqlite.

Usage:
    python -m pool_bo.scripts.verify_shared_quantum_cache
"""

import argparse
from pathlib import Path

from pool_bo.generation.quantum_cache import SharedQuantumCache
from pool_bo.paths import shared_quantum_cache_path
from pool_bo.quantum.fragment_descriptors import VOLPOL_DESCRIPTOR_KEYS
CACHE_PATH = shared_quantum_cache_path()

# Expected Multiwfn key prefixes per sub-task (pattern-based)
MWFN_PATTERNS = {
    "ESP":   ["mwfn_ESP_"],
    "ALIE":  ["mwfn_ALIE_"],
    "VolPol":["mwfn_Vol_", "mwfn_Pol_"],
    "ADCH":  ["mwfn_ADCH_"],
    "Fukui": ["mwfn_f_plus_", "mwfn_f_minus_", "mwfn_f_zero_", "mwfn_Dualf_"],
}

# Expected xTB key prefixes (should always be present)
XTB_PATTERNS = ["xtb_Energy", "xtb_HOMO", "xtb_Gap"]


def check_entry(smiles, entry):
    props = entry.get("props", {})
    d3d = entry.get("d3d", {})
    all_keys = set(props.keys()) | set(d3d.keys())

    missing_tasks = []
    for task, prefixes in MWFN_PATTERNS.items():
        if task == "VolPol":
            found = VOLPOL_DESCRIPTOR_KEYS <= all_keys
        else:
            found = any(
                any(k.startswith(p) for p in prefixes)
                for k in all_keys
            )
        if not found:
            missing_tasks.append(task)

    has_xtb = all(any(k.startswith(p) for k in all_keys) for p in XTB_PATTERNS)
    has_any_mwfn = any(k.startswith("mwfn_") for k in all_keys)

    return {
        "mol_id": entry.get("mol_id", ""),
        "smiles": smiles[:60],
        "head": entry.get("head_type", 0),
        "missing_tasks": missing_tasks,
        "has_xtb": has_xtb,
        "has_any_mwfn": has_any_mwfn,
        "total_keys": len(all_keys),
        "tombstone": entry.get("status") == "failed",
        "failure_reason": entry.get("reason", ""),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only descriptor-coverage verification for shared_quantum_cache.sqlite."
    )
    parser.parse_args(argv)
    if not Path(CACHE_PATH).is_file():
        print(f"[FAIL] Cache not found at {CACHE_PATH}")
        return 1

    print(f"Loading {CACHE_PATH} ...")
    items = list(SharedQuantumCache().entries())

    results = []
    for smiles, entry in items:
        if not isinstance(entry, dict):
            continue
        results.append(check_entry(smiles, entry))

    tombstones = [result for result in results if result["tombstone"]]
    active = [result for result in results if not result["tombstone"]]
    n_total = len(active)
    n_complete = sum(1 for r in active if not r["missing_tasks"] and r["has_xtb"])
    n_partial = sum(1 for r in active if r["missing_tasks"] and r["has_any_mwfn"])
    n_no_mwfn = sum(1 for r in active if not r["has_any_mwfn"])
    n_no_xtb = sum(1 for r in active if not r["has_xtb"])

    print(f"\n{'='*60}")
    print(f"Data Integrity Report for shared_quantum_cache.sqlite")
    print(f"{'='*60}")
    print(f"Complete-status entries: {n_total}")
    print(f"Failed tombstones:       {len(tombstones)}")
    print(f"Complete (all 5 MWFN):  {n_complete} ({n_complete/max(n_total,1)*100:.1f}%)")
    print(f"Partial (some MWFN):    {n_partial} ({n_partial/max(n_total,1)*100:.1f}%)")
    print(f"No MWFN data at all:    {n_no_mwfn} ({n_no_mwfn/max(n_total,1)*100:.1f}%)")
    print(f"Missing xTB data:       {n_no_xtb} ({n_no_xtb/max(n_total,1)*100:.1f}%)")

    # Breakdown by missing task
    print(f"\nMissing task breakdown:")
    task_counts = {t: 0 for t in MWFN_PATTERNS}
    for r in active:
        for t in r["missing_tasks"]:
            task_counts[t] += 1
    for task in MWFN_PATTERNS:
        cnt = task_counts[task]
        pct = cnt / max(n_total, 1) * 100
        bar = "#" * int(pct / 2) if cnt > 0 else ""
        print(f"  {task:<8s}: {cnt:>5d} / {n_total} ({pct:5.1f}%)  {bar}")

    # Show sample incomplete entries
    incomplete = [r for r in active if r["missing_tasks"] or not r["has_xtb"]]
    if incomplete:
        print(f"\nIncomplete entries ({len(incomplete)}):")
        print(f"{'Mol ID':<27}  {'Smiles':<40}  {'Missing tasks':<30}  {'Keys':>6}")
        print("-" * 90)
        for r in incomplete[:30]:
            print(f"{r['mol_id']:<27}  {r['smiles']:<40}  {','.join(r['missing_tasks']):<30}  {r['total_keys']:>6}")
        if len(incomplete) > 30:
            print(f"  ... and {len(incomplete)-30} more")

    print(f"\n{'-'*60}")
    if n_complete == n_total and not tombstones:
        print("[PASS] All complete-status entries have the required descriptors and no tombstones exist.")
    else:
        print("[WARN] Shared cache contains incomplete results or failed tombstones.")
        if n_partial > 0:
            print(f"  {n_partial} complete-status entries have partial Multiwfn data.")
        if n_no_mwfn > 0:
            print(f"  {n_no_mwfn} complete-status entries have no Multiwfn data.")
        if n_no_xtb > 0:
            print(f"  {n_no_xtb} complete-status entries have no xTB data.")
        if tombstones:
            print(f"  {len(tombstones)} failed tombstones can be retried through the normal target commands.")
            print("  Tombstones: use compute_pool_xtb --virtual --retry-failed and/or --commercial --retry-failed.")
        if incomplete:
            print("  Complete-status but incomplete rows: use repair_dataset scan --full, then Level 1 or Level 2.")

    print(f"{'-'*60}")
    return 0 if n_complete == n_total and not tombstones else 1

if __name__ == "__main__":
    raise SystemExit(main())
