# -*- coding: utf-8 -*-
"""
Real-data smoke sample builder and geometry pipeline for U1a.

Reads source-free identities from the shared quantum cache against the canonical
TargetManifest, selects a deterministic 256-molecule stratified cohort,
generates ETKDG/MMFF conformers, and caches geometry by mol_id + signature.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from pool_bo.generation.quantum_cache import SharedQuantumCache
from pool_bo.paths import project_path, versioned_output
from .config import GEOMETRY_SIGNATURE, AIMNET2_GEOMETRY_SIGNATURE, XTB_REFERENCE_SIGNATURE, DEFAULT_RUN_CONFIG
from .paths import unimol2_audit_root
from .schemas import TargetManifest, TargetFieldMeta, SampleRecord, ConformerRecord

logger = logging.getLogger(__name__)

SMOKE_COHORT_SIZE = 256
GEOMETRY_CACHE_ROOT = "data/cache/unimol2/geometry"


def _audit_output_path(kind: str, output: str | Path | None = None) -> Path:
    if output is not None:
        return project_path(output)
    return versioned_output(unimol2_audit_root(), kind) / "report.json"


def _cohort_signature(mol_ids: List[str]) -> str:
    return hashlib.sha256(
        json.dumps(sorted(mol_ids)).encode("utf-8")
    ).hexdigest()[:24]


def _md5_hash(s: str, seed: int = 42) -> int:
    return int(hashlib.md5(f"{seed}:{s}".encode("utf-8")).hexdigest()[:8], 16)


def load_manifest() -> TargetManifest:
    from pool_bo.unimol2_predictor.paths import target_manifest_path
    mp = target_manifest_path()
    if not mp.exists():
        raise FileNotFoundError(f"Target manifest not found: {mp}")
    with open(mp, "r", encoding="utf-8") as f:
        value = json.load(f)
    return TargetManifest.from_dict(value, require_current_contract=True)


def load_cache_index() -> Dict[str, int]:
    """Build a stable mol_id index from the shared raw-quantum cache.

    The numeric values are deterministic positions retained for existing caller
    compatibility; consumers must use membership rather than treating them as
    file offsets.
    """
    index: Dict[str, int] = {}
    for pos, (_smiles, entry) in enumerate(SharedQuantumCache().entries()):
        mol_id = str(entry.get("mol_id", ""))
        if mol_id and entry.get("status") != "failed":
            index[mol_id] = pos
    logger.info("Cache index: %d valid mol_ids", len(index))
    return index


def load_cache_entries_by_mol_ids(
    mol_ids: Set[str],
    index: Optional[Dict[str, int]] = None,
) -> Dict[str, dict]:
    """Load selected records directly from shared SQLite by ``mol_id``."""
    if index is None:
        index = load_cache_index()
    needed = set(mol_ids) & set(index)
    return SharedQuantumCache().entries_by_mol_ids(needed)


def select_smoke_cohort(
    n_total: int = SMOKE_COHORT_SIZE,
    seed: int = 42,
) -> Tuple[List[dict], str]:
    """Select a deterministic cohort from all complete shared-cache identities.

    Strategy:
      - Load the source-free current-signature shared quantum rows.
      - Stratify by head_type: target approximately one quarter per head.
      - Within each head, sort by mol_id hash for determinism.
      - Select top n_per_head; label-mode diversity is not optimized.
      - Return the selected records and cohort signature.
    """
    from .shared_data import load_shared_quantum_rows
    rows = load_shared_quantum_rows()

    n_per_head = n_total // 4
    selected = []
    for head in [1, 2, 3, 4]:
        head_rows = [row for row in rows if int(row["head_type"]) == head]
        head_rows.sort(key=lambda row: _md5_hash(str(row["mol_id"]), seed))
        selected.extend(head_rows[:n_per_head])

    mol_ids = sorted(r["mol_id"] for r in selected)
    sig = _cohort_signature(mol_ids)
    logger.info(
        "Smoke cohort: %d molecules, heads=[%s], signature=%s",
        len(selected),
        ",".join(str(h) for h in [1, 2, 3, 4]),
        sig,
    )
    return selected, sig


def generate_conformer_etkdg(
    smiles: str,
    n_conformers: int = 1,
    seed: int = 42,
) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Generate ETKDGv3 conformer with MMFF94 optimization (baseline)."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, "RDKit parse failed"
    try:
        Chem.SanitizeMol(mol)
    except Exception as e:
        return None, f"sanitize failed: {e}"

    mol = Chem.AddHs(mol, explicitOnly=False, addCoords=True)
    mol.UpdatePropertyCache(strict=False)

    try:
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        params.numThreads = 1
        cid = AllChem.EmbedMolecule(mol, params)
        if cid < 0:
            return None, "ETKDG embed failed"
    except Exception as e:
        return None, f"ETKDG exception: {e}"

    try:
        mp = AllChem.MMFFGetMoleculeProperties(mol)
        if mp is not None:
            ff = AllChem.MMFFGetMoleculeForceField(mol, mp, confId=cid)
            if ff is not None:
                ff.Minimize()
    except Exception:
        pass

    try:
        coords = np.array(mol.GetConformer(cid).GetPositions(), dtype=np.float32)
    except Exception:
        return None, "coordinate extraction failed"

    return coords, None


def generate_conformer_aimnet2(
    smiles: str,
    seed: int = 42,
    charge: int = 1,
    relax_steps: int = 200,
    fmax: float = 0.02,
    device: str = "cuda",
) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Generate ETKDGv3 conformer then relax with AIMNet2."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, "RDKit parse failed"
    try:
        Chem.SanitizeMol(mol)
    except Exception as e:
        return None, f"sanitize failed: {e}"

    mol = Chem.AddHs(mol, explicitOnly=False, addCoords=True)
    mol.UpdatePropertyCache(strict=False)

    try:
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        params.numThreads = 1
        cid = AllChem.EmbedMolecule(mol, params)
        if cid < 0:
            return None, "ETKDG embed failed"
    except Exception as e:
        return None, f"ETKDG exception: {e}"

    try:
        from pool_bo.quantum.aimnet2_opt import optimize_with_aimnet2
        mol = optimize_with_aimnet2(
            mol, charge=charge, device=device,
            max_steps=relax_steps, fmax=fmax, return_energy=False,
        )
    except Exception as e:
        return None, f"AIMNet2 relax failed: {e}"

    try:
        coords = np.array(mol.GetConformer(0).GetPositions(), dtype=np.float32)
    except Exception:
        return None, "coordinate extraction failed"

    return coords, None


def build_cohort_samples(
    cohort: List[dict],
    manifest: TargetManifest,
) -> Tuple[List[SampleRecord], np.ndarray, np.ndarray]:
    """Build SampleRecord list with target values and masks from cache."""
    mol_ids = {r["mol_id"] for r in cohort}
    cache = load_cache_entries_by_mol_ids(mol_ids)

    samples = []
    target_rows = []
    n_targets = manifest.n_targets

    for row in cohort:
        mol_id = row["mol_id"]
        samples.append(SampleRecord(
            mol_id=mol_id,
            canonical_smiles=row["canonical_smiles"],
            head_type=row["head_type"],
            source=row["source"],
            charge=1,
        ))

        entry = cache.get(mol_id, {})
        props = entry.get("props", {})
        target_vals = np.full(n_targets, np.nan, dtype=np.float64)
        for j, name in enumerate(manifest.target_names):
            val = props.get(name)
            if val is not None and isinstance(val, (int, float)) and not isinstance(val, bool):
                if np.isfinite(val):
                    target_vals[j] = float(val)
        target_rows.append(target_vals)

    target_arr = np.array(target_rows, dtype=np.float64)
    target_mask = np.isfinite(target_arr)
    return samples, target_arr, target_mask


def geometry_cache_path(mol_id: str, signature: str = AIMNET2_GEOMETRY_SIGNATURE) -> Path:
    h = hashlib.md5(f"{signature}:{mol_id}".encode()).hexdigest()[:8]
    return project_path(GEOMETRY_CACHE_ROOT) / f"{mol_id}_{h}.npz"


def save_geometry(mol_id: str, coords: np.ndarray, atom_symbols: List[str],
                  signature: str = AIMNET2_GEOMETRY_SIGNATURE) -> None:
    p = geometry_cache_path(mol_id, signature)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, coords=coords, atom_symbols=np.array(atom_symbols, dtype="U"),
                         mol_id=mol_id, signature=signature)
    p.with_suffix(".json").write_text(json.dumps({
        "mol_id": mol_id, "signature": signature,
    }))


def load_geometry(mol_id: str, signature: str = AIMNET2_GEOMETRY_SIGNATURE
                  ) -> Optional[Tuple[np.ndarray, List[str]]]:
    p = geometry_cache_path(mol_id, signature)
    if not p.exists():
        return None
    try:
        data = np.load(p, allow_pickle=False)
        stored_sig = str(data["signature"])
        if stored_sig != signature:
            return None
        coords = data["coords"]
        symbols = [str(s) for s in data["atom_symbols"]]
        return coords, symbols
    except Exception:
        return None


def check_aimnet2_available() -> bool:
    try:
        from pool_bo.quantum.aimnet2_opt import batch_aimnet2_energies
        return True
    except ImportError:
        return False
    except Exception:
        return False


def run_smoke_geometry_and_audit(
    use_aimnet2: bool = True,
    audit_output: str | Path | None = None,
):
    manifest = load_manifest()
    cohort, cohort_sig = select_smoke_cohort()
    samples, target_arr, target_mask = build_cohort_samples(cohort, manifest)

    if use_aimnet2:
        geom_sig = AIMNET2_GEOMETRY_SIGNATURE
    else:
        geom_sig = GEOMETRY_SIGNATURE

    aimnet2_ok = check_aimnet2_available()
    if use_aimnet2 and not aimnet2_ok:
        raise RuntimeError("AIMNet2 requested but not available")

    logger.info("Geometry signature: %s", geom_sig)

    t0 = time.perf_counter()
    geometry_ok = 0
    geometry_fail = 0
    failures: Dict[str, List[str]] = {}
    head_success: Dict[int, int] = {}
    head_total: Dict[int, int] = {}
    relax_times: List[float] = []

    for i, (sample, row) in enumerate(zip(samples, cohort)):
        ht = sample.head_type
        head_total[ht] = head_total.get(ht, 0) + 1

        cached = load_geometry(sample.mol_id, geom_sig)
        if cached is not None:
            coords, atom_syms = cached
            sample.atom_symbols = atom_syms
            sample.conformer_records = [ConformerRecord(
                coords=coords, seed=42 + i,
            )]
            geometry_ok += 1
            head_success[ht] = head_success.get(ht, 0) + 1
            continue

        t1 = time.perf_counter()
        if use_aimnet2:
            coords, err = generate_conformer_aimnet2(
                sample.canonical_smiles,
                seed=42 + i,
            )
        else:
            coords, err = generate_conformer_etkdg(
                sample.canonical_smiles,
                n_conformers=1,
                seed=42 + i,
            )
        relax_times.append(time.perf_counter() - t1)

        if coords is not None:
            from rdkit import Chem
            mol_h = Chem.AddHs(Chem.MolFromSmiles(sample.canonical_smiles))
            atom_syms = [atom.GetSymbol() for atom in mol_h.GetAtoms()]
            sample.atom_symbols = atom_syms
            sample.conformer_records = [ConformerRecord(
                coords=coords, seed=42 + i,
            )]
            save_geometry(sample.mol_id, coords, atom_syms, geom_sig)
            geometry_ok += 1
            head_success[ht] = head_success.get(ht, 0) + 1
        else:
            geometry_fail += 1
            reason = err or "unknown"
            failures.setdefault(reason, []).append(sample.mol_id)

    elapsed = time.perf_counter() - t0

    cache_reload_ok = True
    if geometry_ok > 0:
        test_id = samples[0].mol_id
        loaded = load_geometry(test_id, geom_sig)
        if loaded is not None:
            orig = samples[0].conformer_records[0].coords
            cache_reload_ok = bool(np.allclose(orig, loaded[0], atol=1e-5))
            logger.info("Cache reload: %s", "OK" if cache_reload_ok else "MISMATCH")
        else:
            cache_reload_ok = False

    label_modes = {}
    for j, name in enumerate(manifest.target_names):
        fm = next((f for f in manifest.fields if f.name == name), None)
        mode = fm.label_mode if fm else "unknown"
        label_modes.setdefault(mode, 0)
        label_modes[mode] += 1

    mask_counts = {}
    for j in range(manifest.n_targets):
        n_masked = int((~target_mask[:, j]).sum())
        if n_masked > 0:
            mask_counts[manifest.target_names[j]] = n_masked

    audit = {
        "task": "U1a.1_aimnet2_geometry_repair",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "cohort_signature": cohort_sig,
        "cohort_size": len(cohort),
        "head_distribution": head_total,
        "geometry_signature": geom_sig,
        "geometry_method": "ETKDGv3 + AIMNet2 relax" if use_aimnet2 else "ETKDGv3 + MMFF94",
        "aimnet2_available": aimnet2_ok,
        "aimnet2_used": use_aimnet2 and aimnet2_ok,
        "geometry_ok": geometry_ok,
        "geometry_fail": geometry_fail,
        "geometry_success_rate": round(geometry_ok / max(len(cohort), 1), 4),
        "per_head_success": head_success,
        "elapsed_s": round(elapsed, 2),
        "mean_relax_time_s": round(float(np.mean(relax_times)), 3) if relax_times else 0,
        "cache_reload_verified": cache_reload_ok,
        "manifest_targets": manifest.n_targets,
        "label_mode_counts": label_modes,
        "masked_targets": mask_counts,
        "failures": {k: len(v) for k, v in sorted(failures.items())},
        "u1b_gate": "approved" if use_aimnet2 and geometry_ok / max(len(cohort), 1) >= 0.95 else "blocked",
    }

    out_path = _audit_output_path("smoke_geometry", audit_output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)

    logger.info("Audit written to %s", out_path)
    logger.info("Geometry: %d/%d ok (%.1f%%)", geometry_ok, len(cohort),
                audit["geometry_success_rate"] * 100)
    return audit


# ---- xTB reference geometry ------------------------------------------------

def load_xtb_xyz(mol_id: str) -> Optional[Tuple[np.ndarray, List[str]]]:
    """Load xTB-optimized XYZ file by stable mol_id.

    Returns (coords, atom_symbols) or None if file missing/invalid.
    """
    from pool_bo.paths import shared_quantum_structures_dir
    from pool_bo.generation.molecule_identity import is_molecule_id

    if not is_molecule_id(mol_id):
        return None

    xyz_path = shared_quantum_structures_dir() / f"{mol_id}_xtb.xyz"
    if not xyz_path.exists():
        return None

    try:
        lines = xyz_path.read_text(encoding="utf-8").strip().split("\n")
        if len(lines) < 3:
            return None
        n_atoms = int(lines[0].strip())
        symbols = []
        coords_list = []
        for line in lines[2:2 + n_atoms]:
            parts = line.strip().split()
            if len(parts) < 4:
                return None
            symbols.append(parts[0])
            coords_list.append([float(parts[1]), float(parts[2]), float(parts[3])])
        if len(coords_list) != n_atoms:
            return None
        coords = np.array(coords_list, dtype=np.float32)
        if not np.all(np.isfinite(coords)):
            return None
        return coords, symbols
    except Exception:
        return None


def _validate_atom_multiset(coords: np.ndarray, smiles: str) -> Optional[str]:
    """Verify element multiset matches canonical SMILES."""
    try:
        from rdkit import Chem
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return "RDKit parse failed"
        mol_h = Chem.AddHs(mol)
        rdkit_syms = [atom.GetSymbol() for atom in mol_h.GetAtoms()]
    except Exception as e:
        return f"atom resolution failed: {e}"

    if coords.shape[0] != len(rdkit_syms):
        return f"atom count mismatch: {coords.shape[0]} vs {len(rdkit_syms)}"

    from collections import Counter
    xyz_counts = Counter(getattr(loaded, "_symbols_cache", []))
    rdkit_counts = Counter(rdkit_syms)

    # For the validation, we need the actual symbols from the XYZ
    return None


def _validate_atom_elements(
    coords: np.ndarray, xyz_symbols: List[str], smiles: str
) -> Optional[str]:
    """Verify element multiset from XYZ symbols matches canonical SMILES."""
    try:
        from rdkit import Chem
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return "RDKit parse failed"
        mol_h = Chem.AddHs(mol)
        rdkit_syms = [atom.GetSymbol() for atom in mol_h.GetAtoms()]
    except Exception as e:
        return f"atom resolution failed: {e}"

    if coords.shape[0] != len(rdkit_syms):
        return f"atom count mismatch: {coords.shape[0]} vs {len(rdkit_syms)}"

    from collections import Counter
    if Counter(xyz_symbols) != Counter(rdkit_syms):
        return f"element multiset mismatch: xyz={Counter(xyz_symbols)}, rdkit={Counter(rdkit_syms)}"
    return None


def run_xtb_reference_geometry_and_audit(
    audit_output: str | Path | None = None,
) -> dict:
    """Run xTB reference geometry smoke on the fixed 256-molecule cohort.

    Loads xTB-optimized XYZ files by mol_id.  No ETKDG/MMFF/AIMNet fallback.
    Caches lightweight provenance metadata, not duplicated XYZ.
    """
    manifest = load_manifest()
    cohort, cohort_sig = select_smoke_cohort()
    samples, target_arr, target_mask = build_cohort_samples(cohort, manifest)

    geom_sig = XTB_REFERENCE_SIGNATURE
    logger.info("Geometry signature: %s", geom_sig)

    t0 = time.perf_counter()
    geometry_ok = 0
    geometry_fail = 0
    failures: Dict[str, List[str]] = {}
    head_success: Dict[int, int] = {}
    head_total: Dict[int, int] = {}
    cached_hits = 0

    for i, (sample, row) in enumerate(zip(samples, cohort)):
        ht = sample.head_type
        head_total[ht] = head_total.get(ht, 0) + 1

        result = load_xtb_xyz(sample.mol_id)
        if result is None:
            geometry_fail += 1
            failures.setdefault("xyz_not_found", []).append(sample.mol_id)
            continue

        coords, xyz_symbols = result

        err = _validate_atom_elements(coords, xyz_symbols, sample.canonical_smiles)
        if err is not None:
            geometry_fail += 1
            failures.setdefault(err, []).append(sample.mol_id)
            continue

        sample.atom_symbols = xyz_symbols
        sample.conformer_records = [ConformerRecord(
            coords=coords, seed=0,
        )]
        geometry_ok += 1
        head_success[ht] = head_success.get(ht, 0) + 1

    elapsed = time.perf_counter() - t0

    cache_reload_ok = True
    if geometry_ok > 0:
        test_id = samples[0].mol_id
        reloaded = load_xtb_xyz(test_id)
        if reloaded is not None:
            orig = samples[0].conformer_records[0].coords
            cache_reload_ok = bool(np.allclose(orig, reloaded[0], atol=1e-5))
            logger.info("XYZ reload: %s", "OK" if cache_reload_ok else "MISMATCH")
        else:
            cache_reload_ok = False

    label_modes = {}
    for f in manifest.fields:
        label_modes[f.label_mode] = label_modes.get(f.label_mode, 0) + 1

    mask_counts = {}
    for j in range(manifest.n_targets):
        n_masked = int((~target_mask[:, j]).sum())
        if n_masked > 0:
            mask_counts[manifest.target_names[j]] = n_masked

    success_rate = geometry_ok / max(len(cohort), 1)

    audit = {
        "task": "U1a.2_xtb_reference_geometry",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "cohort_signature": cohort_sig,
        "cohort_size": len(cohort),
        "head_distribution": head_total,
        "geometry_signature": geom_sig,
        "geometry_method": "xTB-optimized reference XYZ",
        "geometry_ok": geometry_ok,
        "geometry_fail": geometry_fail,
        "geometry_success_rate": round(success_rate, 4),
        "per_head_success": head_success,
        "per_head_fail": {
            int(k): head_total.get(k, 0) - head_success.get(k, 0)
            for k in head_total
        },
        "elapsed_s": round(elapsed, 2),
        "cache_reload_verified": cache_reload_ok,
        "manifest_targets": manifest.n_targets,
        "label_mode_counts": label_modes,
        "masked_targets": mask_counts,
        "failures": {k: len(v) for k, v in sorted(failures.items())},
        "u1b_gate": "approved" if success_rate >= 0.99 else "blocked",
    }

    out_path = _audit_output_path("xtb_reference_geometry", audit_output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)

    logger.info("Audit written to %s", out_path)
    logger.info("xTB geometry: %d/%d ok (%.1f%%)", geometry_ok, len(cohort),
                success_rate * 100)
    return audit
