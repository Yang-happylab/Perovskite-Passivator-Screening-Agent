# -*- coding: utf-8 -*-
"""
Comprehensive anomaly detection for the sole shared raw-quantum cache.

Checks:
  1. Charge anomalies (zwitterions, dications, radicals)
  2. Missing xTB core properties
  3. Missing Multiwfn subtasks (ESP, ALIE, VolPol, ADCH, Fukui)
  4. SMILES-level issues (bad nitro, [N-] anion, dummy atoms, unusual atoms)
  5. Head-type mismatch
  6. Low key count / corruption

Output:
  - Console summary with counts and samples
  - data/integrity/anomaly_report.json - mol_id-keyed structured report
  - data/integrity/repair_*.txt - categorized mol_id lists for batch repair

The current report is derived from the shared SQLite cache and can be
regenerated at any time. No row-number identity input is accepted.

Usage:
    python -m pool_bo.scripts.anomaly_report
"""

import argparse
import json
import logging
import time

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("anomaly_report")

from rdkit import Chem
from rdkit import RDLogger
RDLogger.logger().setLevel(RDLogger.ERROR)
from rdkit.Chem import Descriptors as _Desc
from pool_bo.config import Config
from pool_bo.generation.smiles_utils import classify_head_type
from pool_bo.generation.molecule_identity import (
    canonical_identity_smiles,
    is_molecule_id,
    molecule_id,
)
from pool_bo.generation.quantum_cache import SharedQuantumCache
from pool_bo.paths import integrity_path

_CFG = Config()

OUTPUT_JSON = integrity_path("anomaly_report.json")

# Multiwfn subtask patterns
MWFN_PATTERNS = {
    "ESP":    ["mwfn_ESP_"],
    "ALIE":   ["mwfn_ALIE_"],
    "VolPol": ["mwfn_Vol_", "mwfn_Pol_"],
    "ADCH":   ["mwfn_ADCH_"],
    "Fukui":  ["mwfn_f_plus_", "mwfn_f_minus_", "mwfn_f_zero_", "mwfn_Dualf_"],
}
XTB_CORE = ["xtb_Energy", "xtb_HOMO", "xtb_Gap"]
SUPPORTED_ATOMIC_NUMBERS = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53}


def _classify_charge(mol):
    """Return (net_charge, category_string)."""
    charges = [a.GetFormalCharge() for a in mol.GetAtoms()]
    net = sum(charges)
    pos = sum(1 for c in charges if c > 0)
    neg = sum(1 for c in charges if c < 0)
    positive_centers = sum(
        1
        for atom in mol.GetAtoms()
        if atom.GetFormalCharge() > 0
        and not any(nbr.GetFormalCharge() < 0 for nbr in atom.GetNeighbors())
    )

    if net == 1 and positive_centers == 1:
        return net, "ok"
    if positive_centers > 1:
        return net, f"multiple_positive_centers({positive_centers},net={net:+d})"
    if pos > 0 and neg > 0:
        return net, "zwitterion"
    if net >= 2:
        return net, f"dication(+{net})"
    if net == 0:
        return net, "neutral"
    if net < 0:
        return net, f"anion({net})"
    return net, "unknown"


def _total_electron_count(mol) -> int:
    """Total electron count from atomic numbers and formal charge."""
    mol_h = Chem.AddHs(mol)
    net_charge = sum(a.GetFormalCharge() for a in mol_h.GetAtoms())
    return int(sum(a.GetAtomicNum() for a in mol_h.GetAtoms()) - net_charge)


def _explicit_radical_electrons(mol) -> int:
    return int(sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms()))


def _check_one(smi, entry, source="shared_quantum"):
    """Check a single molecule entry. Returns anomaly dict or None if clean."""
    issues = {}
    if not isinstance(entry, dict):
        raise ValueError("Shared-cache anomaly input must be an object")
    stable_id = str(entry.get("mol_id", "")).strip()
    canonical = canonical_identity_smiles(smi)
    expected = molecule_id(canonical)
    if not is_molecule_id(stable_id) or stable_id != expected or smi != canonical:
        raise ValueError(
            f"Shared-cache anomaly input violates the current identity contract: {stable_id!r}"
        )
    head_type = entry.get("head_type", 0)
    props = entry.get("props", {})
    d3d = entry.get("d3d", {})
    all_keys = set(props.keys()) | set(d3d.keys())

    # SMILES-level structural checks (string-based, before mol creation)
    smiles_issues = {}

    # Bad nitro: N with two single-bonded [O-] but no charge on N; use [N+](=O)[O-].
    if "N([O-])[O-]" in smi:
        smiles_issues["bad_nitro"] = "N([O-])[O-] should be [N+](=O)[O-]"

    # Dummy atoms (incomplete synthesis)
    if "[*]" in smi or "[*:" in smi:
        smiles_issues["dummy_atom"] = "[*] or [*:] present"

    # Sulfonamide anion: S(=O)(=O)[N-] should be S(=O)(=O)NH (neutral).
    if "[N-]S" in smi or "S(=O)(=O)[N-]" in smi:
        smiles_issues["sulfonamide_anion"] = "[N-] sulfonamide, should be neutral NH"

    # Structural check
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        smiles_issues["invalid_smiles"] = "Cannot parse by RDKit"
        return {"smiles": smi, "mol_id": stable_id, "source": source,
                "issues": {"smiles_issues": smiles_issues}}

    # Elements supported by xTB and the maintained Multiwfn atom references.
    unusual = set()
    for a in mol.GetAtoms():
        if a.GetAtomicNum() not in SUPPORTED_ATOMIC_NUMBERS:
            unusual.add(a.GetSymbol())
    if unusual:
        smiles_issues["unusual_atoms"] = sorted(unusual)

    if smiles_issues:
        issues["smiles_issues"] = smiles_issues

    net_charge, chg_cat = _classify_charge(mol)
    if chg_cat != "ok":
        issues["charge"] = {"net": net_charge, "category": chg_cat}
        pos_atom_types = set()
        neg_atom_types = set()
        for a in mol.GetAtoms():
            c = a.GetFormalCharge()
            if c > 0:
                pos_atom_types.add(a.GetSymbol())
            elif c < 0:
                neg_atom_types.add(a.GetSymbol())
        issues["charge"]["positive_atom_types"] = sorted(pos_atom_types)
        issues["charge"]["negative_atom_types"] = sorted(neg_atom_types)

    detected_head = classify_head_type(smi, _CFG.HEAD_SMARTS, mol=mol)
    try:
        stored_head = int(head_type)
    except (TypeError, ValueError):
        stored_head = 0
    if detected_head is None or int(detected_head) != stored_head:
        issues["head_type_mismatch"] = {
            "stored": stored_head,
            "detected": detected_head,
        }

    # Radical/open-shell suspicion check (only for charge==1).
    # Odd total electron count is a strong electronic-state warning, but not
    # the same as an RDKit-explicit radical annotation. Multiwfn repair
    # cross-checks this against xTB logs before quarantine.
    if net_charge == 1:
        electrons = _total_electron_count(mol)
        explicit_rad = _explicit_radical_electrons(mol)
        if explicit_rad > 0 or electrons % 2 == 1:
            status = "confirmed_explicit_radical" if explicit_rad > 0 else "suspected_odd_electrons"
            issues["radical"] = {
                "status": status,
                "electrons": electrons,
                "total_electrons": electrons,
                "odd": bool(electrons % 2),
                "explicit_radical_electrons": explicit_rad,
            }

    # Completeness check
    missing_xtb = [k for k in XTB_CORE if not any(ak.startswith(k) for ak in all_keys)]
    if missing_xtb:
        issues["missing_xtb"] = missing_xtb

    missing_mwfn = []
    for task, prefixes in MWFN_PATTERNS.items():
        found = any(any(k.startswith(p) for p in prefixes) for k in all_keys)
        if not found:
            missing_mwfn.append(task)
    if missing_mwfn:
        # Distinguish between expected radical/Fukui gaps and unexpected gaps.
        is_radical = issues.get("radical", {}).get("odd", False)
        is_bad_charge = "charge" in issues
        expected_missing = []
        unexpected_missing = []
        for task in missing_mwfn:
            if task == "Fukui" and (is_radical or is_bad_charge):
                expected_missing.append(task)
            else:
                unexpected_missing.append(task)
        if expected_missing:
            issues["missing_mwfn_expected"] = expected_missing
        if unexpected_missing:
            issues["missing_mwfn_unexpected"] = unexpected_missing

    # Corruption check
    if len(all_keys) < 30:
        issues["low_key_count"] = len(all_keys)

    return {"smiles": smi, "mol_id": stable_id, "head_type": head_type, "source": source,
            "net_charge": net_charge, "issues": issues} if issues else None


def _load_shared_cache():
    return dict(SharedQuantumCache().entries())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Scan the shared quantum cache and write an anomaly report plus repair lists."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="scan and print findings without writing the report or repair lists",
    )
    args = parser.parse_args(argv)
    t0 = time.time()
    anomalies = []

    # Shared cache
    logger.info("Loading shared_quantum_cache.sqlite ...")
    shared_cache = _load_shared_cache()
    for smi, entry in shared_cache.items():
        if not isinstance(entry, dict):
            continue
        result = _check_one(smi, entry)
        if result:
            anomalies.append(result)
    logger.info(
        "Shared cache: %d entries, %d anomalies",
        len(shared_cache),
        len(anomalies),
    )

    # Categorize
    cats = {
        "charge_bad": [],
        "radical": [],
        "missing_mwfn_unexpected": [],
        "missing_mwfn_expected": [],
        "missing_xtb": [],
        "low_key_count": [],
        "smiles_issues": [],
        "head_type_mismatch": [],
    }

    for a in anomalies:
        issues = a.get("issues", {})
        if "charge" in issues:
            cats["charge_bad"].append(a)
        if "radical" in issues:
            cats["radical"].append(a)
        if "missing_mwfn_unexpected" in issues:
            cats["missing_mwfn_unexpected"].append(a)
        if "missing_mwfn_expected" in issues:
            cats["missing_mwfn_expected"].append(a)
        if "missing_xtb" in issues:
            cats["missing_xtb"].append(a)
        if "low_key_count" in issues:
            cats["low_key_count"].append(a)
        if "smiles_issues" in issues:
            cats["smiles_issues"].append(a)
        if "head_type_mismatch" in issues:
            cats["head_type_mismatch"].append(a)

    # Print report
    print()
    print("=" * 70)
    print("ANOMALY REPORT - shared_quantum_cache.sqlite")
    print("=" * 70)
    print(f"Total shared-cache entries: {len(shared_cache)}")
    print(f"Total anomalies found:   {len(anomalies)}")
    print("-" * 70)

    for label, items in [
        ("Charge != +1", cats["charge_bad"]),
        ("Radical cation (odd electrons)", cats["radical"]),
        ("SMILES issues", cats["smiles_issues"]),
        ("Head type mismatch", cats["head_type_mismatch"]),
        ("Missing Multiwfn (unexpected)", cats["missing_mwfn_unexpected"]),
        ("Missing Multiwfn (expected)", cats["missing_mwfn_expected"]),
        ("Missing xTB data", cats["missing_xtb"]),
        ("Low key count (<30)", cats["low_key_count"]),
    ]:
        print(f"  {label:<35s}: {len(items):>5d}")
    print("-" * 70)

    # Charge breakdown
    if cats["charge_bad"]:
        chg_cats = {}
        for a in cats["charge_bad"]:
            cat = a["issues"]["charge"]["category"]
            chg_cats[cat] = chg_cats.get(cat, 0) + 1
        print("\nCharge anomaly breakdown:")
        for cat, cnt in sorted(chg_cats.items(), key=lambda x: -x[1]):
            print(f"  {cat:<20s}: {cnt:>4d}")

    # Multiwfn task breakdown
    for label, key in [("Unexpected missing", "missing_mwfn_unexpected"),
                         ("Expected missing", "missing_mwfn_expected")]:
        if cats[key]:
            task_counts = {}
            for a in cats[key]:
                for task in a["issues"][key]:
                    task_counts[task] = task_counts.get(task, 0) + 1
            print(f"\n{label} Multiwfn tasks:")
            for task in MWFN_PATTERNS:
                cnt = task_counts.get(task, 0)
                if cnt:
                    print(f"  {task:<8s}: {cnt:>4d}")

    # Fixability assessment
    fixable_zw = [a for a in cats["charge_bad"]
                  if a["issues"]["charge"]["category"] == "zwitterion"]
    fixable_mwfn = [a for a in cats["missing_mwfn_unexpected"]
                    if "Fukui" not in [a["issues"].get("charge", {}).get("category")]]

    print(f"\nFixability:")
    print(f"  Zwitterions (protonate to +1): {len(fixable_zw)}")
    print(f"  Unexpected MWFN missing:       {len(cats['missing_mwfn_unexpected'])}")
    print(f"  Hard failures (dication etc):   "
          f"{len(cats['charge_bad']) - len(fixable_zw)}")

    # Samples
    for label, items, limit in [
        ("Charge != +1", cats["charge_bad"], 10),
        ("Radical cation", cats["radical"], 5),
        ("SMILES issues", cats["smiles_issues"], 10),
        ("Missing MWFN (unexpected)", cats["missing_mwfn_unexpected"], 5),
    ]:
        if items:
            print(f"\nSample {label}:")
            for a in items[:limit]:
                i = a.get("issues", {})
                chg = a.get("net_charge", "?")
                mol_id = a.get("mol_id", "?")
                smi = a.get("smiles", "")[:70]
                detail = ""
                if "charge" in i:
                    detail = f" [{i['charge']['category']}]"
                if "radical" in i:
                    detail += f" [odd electrons={i['radical']['electrons']}]"
                if "missing_mwfn_unexpected" in i:
                    detail += f" [missing={'+'.join(i['missing_mwfn_unexpected'])}]"
                if "smiles_issues" in i:
                    detail += f" [{' + '.join(str(v) for v in i['smiles_issues'].values())}]"
                print(f"  mol_id={mol_id} chg={chg:>2d}{detail}  {smi}")
            if len(items) > limit:
                print(f"  ... and {len(items)-limit} more")

    if args.dry_run:
        print("[PASS] dry_run=true; report and repair lists were not written")
        return 0

    # Save JSON report
    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "shared_cache_entries": len(shared_cache),
        "total_anomalies": len(anomalies),
        "counts": {k: len(v) for k, v in cats.items()},
        "anomalies": anomalies,
    }
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT_JSON.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
        f.write("\n")
    temporary.replace(OUTPUT_JSON)
    logger.info("Full report saved: %s", OUTPUT_JSON)

    # Save repair lists
    repair_groups = {
        "zwitterion": fixable_zw,
        "charge_bad_hard": [a for a in cats["charge_bad"] if a not in fixable_zw],
        "radical": cats["radical"],
        "smiles_issues": cats["smiles_issues"],
        "head_type_mismatch": cats["head_type_mismatch"],
        "missing_mwfn_unexpected": cats["missing_mwfn_unexpected"],
        "missing_xtb": cats["missing_xtb"],
        "low_key_count": cats["low_key_count"],
    }
    for name, items in repair_groups.items():
        mol_ids = sorted({str(a.get("mol_id", "")) for a in items if a.get("mol_id")})
        path = integrity_path(f"repair_{name}.txt")
        path.write_text(
            "".join(f"{stable_id}\n" for stable_id in mol_ids),
            encoding="utf-8",
        )
        logger.info("  repair_%s.txt: %d mol_ids", name, len(mol_ids))

    print(f"\n{'-'*70}")
    print(f"Full JSON report:  {OUTPUT_JSON}")
    print(f"Repair lists:      data/integrity/repair_*.txt")
    print(f"Elapsed: {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
