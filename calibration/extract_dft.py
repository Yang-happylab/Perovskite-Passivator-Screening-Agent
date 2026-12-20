# -*- coding: utf-8 -*-
"""
Extract mol_id-keyed DFT properties from Gaussian output.

Parses job.log for electronic properties and final_structure.xyz for
geometry, then computes 3D descriptors from DFT-optimized coordinates.

Usage:
    python -m pool_bo.calibration.extract_dft

Output:
    data/state/calibration/dft_properties.csv
    data/state/calibration/dft_3d_descriptors.csv

Requires: RDKit, aimnet2calc, numpy, pandas.
"""

import argparse
import logging
import os
import re
from collections.abc import Iterable

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors
from ..paths import (
    dft_3d_descriptors_path,
    dft_properties_path,
    dft_root,
    runtime_log_dir,
)
from .dft_library import DftIdentityRecord, load_dft_records

logger = logging.getLogger(__name__)

# Auto-detect DFT directory (Windows drive → WSL /mnt/ mapping)
DFT_DIR = str(dft_root())
OUTPUT_CSV = str(dft_properties_path())
OUTPUT_3D_CSV = str(dft_3d_descriptors_path())

HA_TO_EV = 27.211386245988


def parse_gaussian_log(log_path: str, *, single_point_only: bool = False) -> dict:
    """Extract HOMO, LUMO, Gap, SCF energy, dipole from Gaussian log.

    Use single_point_only for the second link of an optimization/single-point job.
    Returns dict with keys: homo_ev, lumo_ev, gap_ev, scf_energy_ha,
    dipole_debye, dipole_x, dipole_y, dipole_z.
    Returns empty dict on failure.
    """
    try:
        with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
    except Exception:
        return {}

    if single_point_only:
        _, marker, content = content.partition("Normal termination of Gaussian")
        if not marker or "Normal termination of Gaussian" not in content:
            return {}

    result = {}

    # ── HOMO / LUMO from the LAST population analysis ──
    homo_val = None
    lumo_val = None
    occ_blocks = [b for b in re.finditer(
        r"Alpha  occ\. eigenvalues -- (.*)", content)]
    virt_blocks = [b for b in re.finditer(
        r"Alpha virt\. eigenvalues -- (.*)", content)]

    if occ_blocks and virt_blocks:
        all_occ = []
        for m in occ_blocks:
            all_occ.extend([float(x) for x in re.findall(r"-?\d+\.\d+", m.group(1))])
        all_virt = []
        for m in virt_blocks:
            all_virt.extend([float(x) for x in re.findall(r"-?\d+\.\d+", m.group(1))])
        if all_occ:
            homo_val = max(all_occ)  # highest occupied (closest to 0)
        if all_virt:
            lumo_val = min(all_virt)  # lowest virtual

    if homo_val is not None:
        result["homo_ev"] = homo_val * HA_TO_EV
        result["homo_ha"] = homo_val
    if lumo_val is not None:
        result["lumo_ev"] = lumo_val * HA_TO_EV
        result["lumo_ha"] = lumo_val
    if homo_val is not None and lumo_val is not None:
        result["gap_ev"] = (lumo_val - homo_val) * HA_TO_EV

    # ── SCF energy (last line) ──
    scf_lines = re.findall(r"SCF Done:\s+E\(R\w+\)\s+=\s+([-\d\.]+)", content)
    if scf_lines:
        result["scf_energy_ha"] = float(scf_lines[-1])

    # ── Dipole moment ──
    dipole_block = re.findall(
        r"Dipole moment.*?:\s*\n\s*X=\s*([-\d\.]+)\s+Y=\s*([-\d\.]+)\s+Z=\s*([-\d\.]+)\s+Tot=\s*([-\d\.]+)",
        content)
    if dipole_block:
        x, y, z, tot = dipole_block[-1]
        result["dipole_debye"] = float(tot)
        result["dipole_x"] = float(x)
        result["dipole_y"] = float(y)
        result["dipole_z"] = float(z)
    else:
        # Alternative format: single line "Dipole=X,Y,Z"
        dipole2 = re.findall(
            r"Dipole=([-\d\.]+),([-\d\.]+),([-\d\.]+)",
            content)
        if dipole2:
            x, y, z = dipole2[-1]
            tot = np.sqrt(float(x)**2 + float(y)**2 + float(z)**2)
            result["dipole_debye"] = float(tot)
            result["dipole_x"] = float(x)
            result["dipole_y"] = float(y)
            result["dipole_z"] = float(z)

    return result


def read_xyz(xyz_path: str):
    """Read xyz file, return (atomic_numbers, positions)."""
    with open(xyz_path, "r") as f:
        lines = f.readlines()
    n_atoms = int(lines[0].strip())
    numbers = []
    positions = []
    atomic_num_map = {
        "H": 1, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9,
        "Si": 14, "P": 15, "S": 16, "Cl": 17, "Br": 35, "I": 53,
    }
    for line in lines[2:2 + n_atoms]:
        parts = line.strip().split()
        symbol = parts[0]
        x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
        numbers.append(atomic_num_map.get(symbol, 0))
        positions.append([x, y, z])
    return np.array(numbers, dtype=int), np.array(positions, dtype=float)


def xyz_to_rdkit_mol(numbers, positions):
    """Build RDKit molecule from atomic numbers and positions."""
    mol = Chem.RWMol()
    conf = Chem.Conformer(len(numbers))
    for i, (num, pos) in enumerate(zip(numbers, positions)):
        atom = Chem.Atom(int(num))
        mol.AddAtom(atom)
        conf.SetAtomPosition(i, pos.tolist())
    mol = mol.GetMol()
    mol.AddConformer(conf)
    return mol


def compute_3d_descriptors_from_mol(mol) -> dict:
    """Compute all 3D descriptors from an RDKit mol with a conformer.

    Mirrors the 3D sections in feature_extraction.py:compute_rdkit_supplementary().
    Returns a dict of descriptor_name → value.
    """
    d = {}
    if mol.GetNumConformers() == 0:
        return d

    try:
        d["PMI1"] = float(rdMolDescriptors.CalcPMI1(mol))
        d["PMI2"] = float(rdMolDescriptors.CalcPMI2(mol))
        d["PMI3"] = float(rdMolDescriptors.CalcPMI3(mol))
    except Exception:
        pass

    # Normalized PMI ratios
    pmi1 = d.get("PMI1", 0.0)
    pmi2 = d.get("PMI2", 0.0)
    pmi3 = d.get("PMI3", 0.0)
    if isinstance(pmi2, (int, float)) and pmi2 > 0:
        d["NPR1"] = pmi1 / max(pmi2, 1e-10)
    if isinstance(pmi3, (int, float)) and pmi3 > 0:
        d["NPR2"] = pmi2 / max(pmi3, 1e-10)
    d["PMI_ratio12"] = pmi1 / max(pmi2, 1e-10) if pmi2 > 0 else 0.0
    d["PMI_ratio13"] = pmi1 / max(pmi3, 1e-10) if pmi3 > 0 else 0.0
    d["PMI_ratio23"] = pmi2 / max(pmi3, 1e-10) if pmi3 > 0 else 0.0
    if (pmi1 + pmi2 + pmi3) > 1e-10:
        d["PMI_spherocity"] = 3.0 * min(pmi1, pmi2, pmi3) / (pmi1 + pmi2 + pmi3)

    try:
        d["MolVolume"] = float(AllChem.ComputeMolVolume(mol))
    except Exception:
        pass

    # Asphericity, Eccentricity, RadiusOfGyration, InertialShapeFactor
    try:
        d["Asphericity"] = float(rdMolDescriptors.CalcAsphericity(mol))
    except Exception:
        pass
    try:
        d["Eccentricity"] = float(rdMolDescriptors.CalcEccentricity(mol))
    except Exception:
        pass
    try:
        d["RadiusOfGyration"] = float(rdMolDescriptors.CalcRadiusOfGyration(mol))
    except Exception:
        pass
    try:
        d["InertialShapeFactor"] = float(rdMolDescriptors.CalcInertialShapeFactor(mol))
    except Exception:
        pass

    # 3D distance descriptors
    conf = mol.GetConformer()
    coords = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())])
    n = len(coords)
    if n >= 2:
        pair_dists = []
        for i in range(n):
            for j in range(i + 1, n):
                d_ij = np.linalg.norm(coords[i] - coords[j])
                pair_dists.append(d_ij)
        d["max_pair_dist"] = float(np.max(pair_dists))

    # Donor-acceptor distances (N, O atoms)
    donor_acceptor = {"N": 7, "O": 8}
    da_indices = [i for i in range(mol.GetNumAtoms())
                  if mol.GetAtomWithIdx(i).GetAtomicNum() in donor_acceptor]
    if len(da_indices) >= 2:
        da_dists = []
        for a in da_indices:
            for b in da_indices:
                if a < b:
                    da_dists.append(np.linalg.norm(coords[a] - coords[b]))
        d["donor_acceptor_dist_mean"] = float(np.mean(da_dists))
        d["donor_acceptor_dist_std"] = float(np.std(da_dists))
        d["donor_acceptor_dist_min"] = float(np.min(da_dists))

    # N+ ... Cl- distance
    nplus_indices = [i for i in range(mol.GetNumAtoms())
                     if mol.GetAtomWithIdx(i).GetAtomicNum() == 7
                     and mol.GetAtomWithIdx(i).GetFormalCharge() == 1]
    cl_indices = [i for i in range(mol.GetNumAtoms())
                  if mol.GetAtomWithIdx(i).GetAtomicNum() == 17]
    if nplus_indices and cl_indices:
        n_cl_dists = []
        for ni in nplus_indices:
            for ci in cl_indices:
                n_cl_dists.append(np.linalg.norm(coords[ni] - coords[ci]))
        d["Nplus_Cl_dist"] = float(np.min(n_cl_dists))

    return d


def extract_records(
    records: Iterable[DftIdentityRecord],
    *,
    strict: bool = False,
) -> pd.DataFrame:
    """Extract DFT properties for an explicit mol_id-keyed record set."""

    rows = []
    missing: list[str] = []
    ordered = sorted(records, key=lambda item: item.mol_id)
    for position, record in enumerate(ordered, 1):
        folder_path = str(record.directory)
        log_path = os.path.join(folder_path, "job.log")
        xyz_path = os.path.join(folder_path, "final_structure.xyz")

        if not os.path.exists(log_path) or not os.path.exists(xyz_path):
            missing.append(record.mol_id)
            continue

        row = {
            "mol_id": record.mol_id,
            "canonical_smiles": record.canonical_smiles,
            "head_type": record.head_type,
        }

        # Electronic properties
        elec = parse_gaussian_log(log_path)
        row.update(elec)

        # 3D descriptors from DFT geometry
        numbers, positions = read_xyz(xyz_path)
        mol = xyz_to_rdkit_mol(numbers, positions)
        d3d = compute_3d_descriptors_from_mol(mol)
        row.update(d3d)

        rows.append(row)
        if position % 25 == 0 or position == len(ordered):
            logger.info(
                "DFT extraction progress: %d/%d current=%s",
                position,
                len(ordered),
                record.mol_id,
            )

    if strict and missing:
        raise FileNotFoundError(
            "DFT job.log or final_structure.xyz is missing for: "
            + ", ".join(missing[:20])
        )

    df = pd.DataFrame(rows)
    return df


def extract_all(*, strict: bool = False) -> pd.DataFrame:
    """Extract every registered DFT result under the current identity contract."""

    return extract_records(load_dft_records(), strict=strict)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract mol_id-keyed DFT properties and derived 3D descriptors."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="report registered DFT inputs and output paths without writing files",
    )
    args = parser.parse_args(argv)
    if args.dry_run:
        records = load_dft_records()
        print(f"[PASS] registered_dft_records={len(records)}")
        print(f"[PASS] properties_output={OUTPUT_CSV}")
        print(f"[PASS] descriptors_output={OUTPUT_3D_CSV}")
        return 0

    from datetime import datetime
    log_dir = str(runtime_log_dir())
    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, f"extract_dft_{ts}.log")

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    import sys
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    logging.info(f"DFT directory: {DFT_DIR}")
    logging.info(f"Output: {OUTPUT_CSV}")
    logging.info(f"Log: {log_path}")

    df = extract_all(strict=True)
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    logging.info(f"Saved {len(df)} molecules to {OUTPUT_CSV}")
    logging.info(f"Columns ({len(df.columns)}): {list(df.columns)}")

    # Also save 3D descriptors only for calibration
    identity_cols = ["mol_id", "canonical_smiles", "head_type"]
    d3d_cols = identity_cols + [c for c in df.columns if c not in (
        *identity_cols, "homo_ev", "homo_ha", "lumo_ev", "lumo_ha",
        "gap_ev", "scf_energy_ha", "dipole_debye",
        "dipole_x", "dipole_y", "dipole_z")]
    df_3d = df[d3d_cols].copy()
    df_3d.to_csv(OUTPUT_3D_CSV, index=False, encoding="utf-8-sig")
    logging.info(f"3D descriptors saved to {OUTPUT_3D_CSV}")

    # Quick stats
    for col in ["homo_ev", "lumo_ev", "gap_ev", "dipole_debye", "scf_energy_ha"]:
        if col in df.columns:
            vals = df[col].dropna()
            if len(vals) > 0:
                logging.info(f"  {col}: {float(vals.mean()):.4f} ± {float(vals.std()):.4f} (n={len(vals)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
