# -*- coding: utf-8 -*-
"""
xTB GFN2 geometry optimization + electronic properties.

Optimizes conformers with xTB (replacing AIMNet2 for final structure),
extracts HOMO/LUMO/Gap/Dipole/Energy from the optimized geometry,
and computes 3D descriptors from the xTB-optimized coordinates.

AIMNet2 is used only for rough conformer pre-relaxation (conformer_search.py);
xTB handles the final geometry refinement and all property calculation.

The native xTB executable reads XYZ coordinates in angstroms for both
screening and optimization. Solvent calculations use ALPB throughout.

Usage:
    from pool_bo.quantum.xtb_properties import compute_xtb_opt, xtb_pick_best
    mol_opt, props, d3d = xtb_pick_best(mols, charge=1)
"""

import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors

from ..paths import xtb_candidates
from .xtb_parsing import (
    NH_WBO_FIELDS, parse_charges_from_file, parse_orbital_eigenvalues_from_stdout,
    parse_wbo_from_file, parse_xtb_scalars_from_stdout, require_xtb_run,
)

logger = logging.getLogger(__name__)

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

_HEAD_SMARTS_FOR_MAPPING = {
    1: "[NH3+]",
    2: "[NH2+]=CN",
    3: "NC(=[NH2+])N",
    4: "N~C(~N)~N~C(~N)~N",
}
# Fallback SMARTS for head 4 when the primary pattern doesn't match
_HEAD4_ALT_SMARTS = [
    "[NH0+]=CNC(=N)N",
    "N=C(N)NC(=[NH2+])N",
    "NC(=[NH2+])NC(=N)N",
]
# HEAD_SMARTS for classification is sourced from config (single source of
# truth).  Imported lazily to avoid a circular import at module load time
# (config imports nothing from quantum, but be defensive).
def _load_head_smarts() -> dict:
    try:
        from ..config import Config
        return dict(Config().HEAD_SMARTS)
    except Exception:
        # Fallback mirrors config defaults; keeps module usable standalone
        return {
            1: (
                "[$([N+;X4;!$([N+]-[!#6]);$([N+]-[#6])]),"
                "$([N+;H0;D3](=[#6])([#6])[#6]),"
                "$([NH2+;D1]=[#6])]"
            ),
            2: "[N+;!H0;!a]~[C](~[N])",
            3: "NC(=[NH2+])N",
            4: "N~C(~N)~N~C(~N)~N",
        }


HEAD_SMARTS = _load_head_smarts()

_XTB_BINARY = None

# Locate xtb binary (conda env / system PATH / explicit)
_xtb_candidate = shutil.which("xtb")
if not _xtb_candidate:
    # Try conda env bin
    _conda_prefix = os.environ.get("CONDA_PREFIX", "")
    if _conda_prefix:
        _cand = os.path.join(_conda_prefix, "bin", "xtb")
        if os.path.isfile(_cand):
            _xtb_candidate = _cand
if not _xtb_candidate:
    for _path in xtb_candidates():
        _p = str(_path)
        if os.path.isfile(_p):
            _xtb_candidate = _p
            break
if _xtb_candidate:
    _XTB_BINARY = _xtb_candidate


def _centred_geometry(mol: Chem.Mol) -> Chem.Mol:
    """Set the origin at the unweighted centroid of all explicit atoms (angstroms)."""
    positions = np.asarray(mol.GetConformer().GetPositions(), dtype=float)
    if not positions.size or not np.isfinite(positions).all():
        raise ValueError("Expected finite Cartesian coordinates")
    return _xtb_positions_to_rdkit(mol, positions - positions.mean(axis=0))


def _xtb_positions_to_rdkit(mol: Chem.Mol, positions: np.ndarray) -> Chem.Mol:
    """Update RDKit conformer positions from xTB-optimized coordinates."""
    mol_new = Chem.RWMol(mol)
    conf = mol_new.GetConformer()
    for i in range(mol_new.GetNumAtoms()):
        conf.SetAtomPosition(i, positions[i].tolist())
    return mol_new.GetMol()


def _gfn(method: str) -> str:
    if method.lower() not in ("gfn1", "gfn2"):
        raise ValueError(f"Unsupported xTB method {method!r}")
    return method[-1]


def _write_xyz(mol: Chem.Mol, path: str, *, coordinate_format: str = "12.6f"):
    """Write RDKit mol with conformer to xyz file."""
    conf = mol.GetConformer()
    atoms = list(mol.GetAtoms())
    lines = [str(len(atoms)), ""]
    for atom in atoms:
        p = conf.GetAtomPosition(atom.GetIdx())
        lines.append(
            f"{atom.GetSymbol():<3} {p.x:{coordinate_format}} "
            f"{p.y:{coordinate_format}} {p.z:{coordinate_format}}"
        )
    with open(path, "w", encoding="ascii") as f:
        f.write("\n".join(lines))


def _read_xyz(path: str):
    """Read xyz file, return (atomic_numbers, positions)."""
    with open(path, "r", encoding="ascii") as f:
        lines = f.readlines()
    n_atoms = int(lines[0].strip())
    numbers = []
    positions = []
    periodic_table = Chem.GetPeriodicTable()
    for line in lines[2:2 + n_atoms]:
        parts = line.strip().split()
        symbol = parts[0].capitalize()
        x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
        numbers.append(periodic_table.GetAtomicNumber(symbol))
        positions.append([x, y, z])
    return np.array(numbers, dtype=np.int32), np.array(positions, dtype=np.float64)


def _compute_3d_descriptors(mol: Chem.Mol) -> dict:
    """Compute 3D shape/size/distance descriptors from an RDKit mol with conformer."""
    d = {}
    if mol.GetNumConformers() == 0:
        return d

    try:
        d["SUP_PMI1"] = float(rdMolDescriptors.CalcPMI1(mol))
        d["SUP_PMI2"] = float(rdMolDescriptors.CalcPMI2(mol))
        d["SUP_PMI3"] = float(rdMolDescriptors.CalcPMI3(mol))
    except Exception as _e:
        logger.debug("3D descriptor computation failed: %s", _e)
    pmi1 = d.get("SUP_PMI1", 0.0)
    pmi2 = d.get("SUP_PMI2", 0.0)
    pmi3 = d.get("SUP_PMI3", 0.0)
    d["SUP_NPR1"] = pmi1 / max(pmi2, 1e-10)
    d["SUP_NPR2"] = pmi2 / max(pmi3, 1e-10)
    d["SUP_PMI_ratio12"] = pmi1 / max(pmi2, 1e-10)
    d["SUP_PMI_ratio13"] = pmi1 / max(pmi3, 1e-10)
    d["SUP_PMI_ratio23"] = pmi2 / max(pmi3, 1e-10)
    if (pmi1 + pmi2 + pmi3) > 1e-10:
        d["SUP_PMI_spherocity"] = 3.0 * min(pmi1, pmi2, pmi3) / (pmi1 + pmi2 + pmi3)

    try:
        d["SUP_MolVolume"] = float(AllChem.ComputeMolVolume(mol))
    except Exception as _e:
        logger.debug("3D descriptor computation failed: %s", _e)
    try:
        d["SUP_Asphericity"] = float(rdMolDescriptors.CalcAsphericity(mol))
    except Exception as _e:
        logger.debug("3D descriptor computation failed: %s", _e)
    try:
        d["SUP_Eccentricity"] = float(rdMolDescriptors.CalcEccentricity(mol))
    except Exception as _e:
        logger.debug("3D descriptor computation failed: %s", _e)
    try:
        d["SUP_RadiusOfGyration"] = float(rdMolDescriptors.CalcRadiusOfGyration(mol))
    except Exception as _e:
        logger.debug("3D descriptor computation failed: %s", _e)
    try:
        d["SUP_InertialShapeFactor"] = float(rdMolDescriptors.CalcInertialShapeFactor(mol))
    except Exception as _e:
        logger.debug("3D descriptor computation failed: %s", _e)

    conf = mol.GetConformer()
    coords = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())])
    n = len(coords)

    if n >= 2:
        pair_dists = [np.linalg.norm(coords[i] - coords[j]) for i in range(n) for j in range(i + 1, n)]
        d["SUP_3D_max_pair_dist"] = float(np.max(pair_dists))

    da = [i for i in range(mol.GetNumAtoms()) if mol.GetAtomWithIdx(i).GetAtomicNum() in (7, 8)]
    if len(da) >= 2:
        da_dists = [np.linalg.norm(coords[a] - coords[b]) for a in da for b in da if a < b]
        d["SUP_3D_donor_acceptor_dist_mean"] = float(np.mean(da_dists))
        d["SUP_3D_donor_acceptor_dist_std"] = float(np.std(da_dists))
        d["SUP_3D_donor_acceptor_dist_min"] = float(np.min(da_dists))

    nplus = [i for i in range(mol.GetNumAtoms()) if mol.GetAtomWithIdx(i).GetAtomicNum() == 7
             and mol.GetAtomWithIdx(i).GetFormalCharge() == 1]
    cl = [i for i in range(mol.GetNumAtoms()) if mol.GetAtomWithIdx(i).GetAtomicNum() == 17]
    if nplus and cl:
        ncl = [np.linalg.norm(coords[ni] - coords[ci]) for ni in nplus for ci in cl]
        d["SUP_3D_Nplus_Cl_dist"] = float(np.min(ncl))

    return d


def _parse_xtb_stdout(stdout: str) -> dict:
    props = parse_orbital_eigenvalues_from_stdout(stdout)
    props.update(parse_xtb_scalars_from_stdout(stdout))
    return props


def _match_head_tail_indices(mol_h: Chem.Mol, head_type: int) -> tuple:
    """Identify which atom indices (including H) belong to head vs tail.

    Matches the head-group SMARTS on the H-explicit molecule, then includes
    any H atoms directly bonded to matched heavy atoms as head. All other
    atoms (including H) are tail.

    Args:
        mol_h: RDKit Mol with explicit H atoms.
        head_type: 1-4.

    Returns:
        (head_indices_set, tail_indices_set)
    """
    smarts = _HEAD_SMARTS_FOR_MAPPING.get(head_type)
    if smarts is None:
        return set(), set(range(mol_h.GetNumAtoms()))

    pat = Chem.MolFromSmarts(smarts)
    matches = []
    if pat is not None:
        matches = mol_h.GetSubstructMatches(pat, uniquify=True)
        matches = [
            match for match in matches
            if any(mol_h.GetAtomWithIdx(idx).GetFormalCharge() > 0 for idx in match)
        ]

    # If primary SMARTS didn't match, try alternatives (head 4 only)
    if not matches and head_type == 4:
        for alt_smarts in _HEAD4_ALT_SMARTS:
            alt_pat = Chem.MolFromSmarts(alt_smarts)
            if alt_pat is not None:
                matches = mol_h.GetSubstructMatches(alt_pat, uniquify=True)
                matches = [
                    match for match in matches
                    if any(
                        mol_h.GetAtomWithIdx(idx).GetFormalCharge() > 0
                        for idx in match
                    )
                ]
                if matches:
                    break

    # Pool classification uses Config.HEAD_SMARTS, which intentionally accepts
    # more resonance and substitution forms than the fragment-oriented mapping
    # patterns above. A molecule may therefore have a valid stored head_type
    # while failing the stricter mapping SMARTS (for example quaternary
    # ammonium or amidinium without an adjacent neutral N). Fall back to the
    # same pattern that assigned head_type so classification and atom mapping
    # cannot disagree.
    if not matches:
        fallback_smarts = HEAD_SMARTS.get(head_type)
        fallback_pat = Chem.MolFromSmarts(fallback_smarts) if fallback_smarts else None
        if fallback_pat is not None:
            # Config patterns use heavy-atom degree constraints. Match them on
            # the H-suppressed copy and map indices back into the calculation.
            indexed = Chem.Mol(mol_h)
            for atom in indexed.GetAtoms():
                atom.SetIntProp("_source_index", atom.GetIdx())
            mol_no_h = Chem.RemoveHs(indexed)
            matches = mol_no_h.GetSubstructMatches(fallback_pat, uniquify=True)
            matches = [
                tuple(mol_no_h.GetAtomWithIdx(idx).GetIntProp("_source_index") for idx in match)
                for match in matches
                if any(
                    mol_no_h.GetAtomWithIdx(idx).GetFormalCharge() > 0
                    for idx in match
                )
            ]

    if not matches:
        return set(), set(range(mol_h.GetNumAtoms()))

    match = set(matches[0])

    # Extend to include H atoms directly bonded to matched atoms
    head_set = set(match)
    for idx in match:
        atom = mol_h.GetAtomWithIdx(idx)
        for nb in atom.GetNeighbors():
            if nb.GetAtomicNum() == 1:
                head_set.add(nb.GetIdx())

    tail_set = set(range(mol_h.GetNumAtoms())) - head_set
    return head_set, tail_set


def _detect_head_type_from_mol(mol_h: Chem.Mol) -> int:
    """Detect the highest-priority cationic head from an explicit-H molecule."""
    from ..generation.smiles_utils import classify_head_type

    mol_no_h = Chem.RemoveHs(mol_h)
    return int(classify_head_type("", HEAD_SMARTS, mol=mol_no_h) or 0)


def compute_xtb_opt(
    mol: Chem.Mol,
    charge: int = 1,
    method: str = "gfn2",
    solvent: str = "dmf",
    max_cycles: int = 500,
    opt_level: str = "vtight",
    save_dir: str = "",
    keep_files: bool = False,
    skip_sp: bool = False,
) -> tuple:
    """xTB geometry optimization on a single conformer via xtb binary.

    Args:
        mol: RDKit molecule with one conformer.
        charge: Total molecular charge.
        method: "gfn2" or "gfn1".
        solvent: Solvent model "dmf" or "none".
        max_cycles: Max optimization cycles.
        opt_level: "vtight", "tight", "normal", etc.
        save_dir: If non-empty, copy xtb output files here.
        keep_files: If True, skip tmpdir cleanup and return (stdout, tmpdir).
                    Caller is responsible for cleanup and copying to save_dir.
        skip_sp: Defer the centered single point until the caller selects the
                 winner after all candidates are evaluated.

    Returns:
        (mol_opt, props_dict, d3d_dict) normally.
        (mol_opt, props_dict, d3d_dict, (stdout, tmpdir)) if keep_files=True.
        (None, {}, {}) on failure.
    """
    if _XTB_BINARY is None:
        logger.debug("xTB binary not found")
        return (None, {}, {}, None) if keep_files else (None, {}, {})

    try:
        from ..config import Config
        ncores = Config().XTB_N_CORES

        tmpdir = tempfile.mkdtemp(prefix="xtb_opt_")
        xyz_in = os.path.join(tmpdir, "mol.xyz")

        _write_xyz(mol, xyz_in, coordinate_format=".17g")

        gfn = _gfn(method)
        cmd = [_XTB_BINARY, xyz_in, "--gfn", gfn, "--opt", opt_level, "--chrg", str(charge),
                "--parallel", str(ncores)]
        if max_cycles:
            cmd += ["--iterations", str(max_cycles)]
        if solvent and solvent.lower() != "none":
            cmd += ["--alpb", solvent.lower()]

        env = os.environ.copy()
        env.setdefault("OMP_NUM_THREADS", str(ncores))
        result = subprocess.run(
            cmd,
            cwd=tmpdir,
            capture_output=True,
            text=True,
            timeout=600,
            env=env,
        )

        xyz_opt = os.path.join(tmpdir, "xtbopt.xyz")
        if result.returncode or not os.path.exists(xyz_opt):
            shutil.rmtree(tmpdir, ignore_errors=True)
            return (None, {}, {}, None) if keep_files else (None, {}, {})

        require_xtb_run(result.stdout, solvent, optimized=True)
        props = _parse_xtb_stdout(result.stdout)
        # Optimization can move the centroid. Only measure the ionic dipole
        # after recentering the final geometry.
        props.pop("xtb_Dipole", None)
        numbers_opt, positions_opt = _read_xyz(xyz_opt)
        expected_numbers = [atom.GetAtomicNum() for atom in mol.GetAtoms()]
        if not np.array_equal(numbers_opt, expected_numbers) or not np.isfinite(positions_opt).all():
            raise ValueError("xTB optimized XYZ has a mismatched atom order or nonfinite position")
        mol_opt = _xtb_positions_to_rdkit(mol, positions_opt)

        if not skip_sp:
            _complete_optimized_properties(
                props, mol_opt, tmpdir, charge=charge, method=method, solvent=solvent,
                head_type=_detect_head_type_from_mol(mol_opt),
            )
        d3d = _compute_3d_descriptors(mol_opt)
        if save_dir:
            _save_calculation(result.stdout, tmpdir, save_dir)

        if keep_files:
            return mol_opt, props, d3d, (result.stdout, tmpdir)

        shutil.rmtree(tmpdir, ignore_errors=True)
        return mol_opt, props, d3d

    except Exception as e:
        logger.warning("xTB optimization failed: %s", e)
        try:
            shutil.rmtree(tmpdir, ignore_errors=True)
        except Exception:
            pass
        return (None, {}, {}, None) if keep_files else (None, {}, {})


def _native_population(mol, directory, *, charge, head_type, include_nh=True):
    """Read the charges and sparse bond orders in the actual calculation order."""
    atoms = [a.GetSymbol() for a in mol.GetAtoms()]
    charges = np.asarray(parse_charges_from_file(os.path.join(directory, "charges")), dtype=float)
    if (not atoms or len(charges) != len(atoms) or not np.isfinite(charges).all()
            or abs(float(charges.sum()) - charge) >= 1e-4):
        raise ValueError("xTB atomic charges do not match the requested molecule")
    values = {"xtb_Charge_max": float(charges.max()), "xtb_Charge_min": float(charges.min())}
    if head_type > 0:
        head, tail = _match_head_tail_indices(mol, head_type)
        if not head or head & tail or head | tail != set(range(len(atoms))):
            raise ValueError("Incomplete xTB fragment mapping")
        values["xtb_Charge_head_sum"] = float(charges[sorted(head)].sum())
        if tail:
            values["xtb_Charge_tail_sum"] = float(charges[sorted(tail)].sum())
    bonds = parse_wbo_from_file(os.path.join(directory, "wbo"), atoms)
    values.update({k: v for k, v in bonds.items() if include_nh or k not in NH_WBO_FIELDS})
    return values


def _run_native_sp(mol, directory, *, charge, method, solvent):
    if not _XTB_BINARY:
        raise FileNotFoundError("Native xTB executable required")
    xyz = os.path.join(directory, "centered.xyz")
    _write_xyz(_centred_geometry(mol), xyz, coordinate_format=".17g")
    cmd = [_XTB_BINARY, "centered.xyz", "--gfn", _gfn(method), "--chrg", str(charge),
           "--sp", "--parallel", "1"]
    if solvent and solvent.lower() != "none":
        cmd.extend(["--alpb", solvent.lower()])
    proc = subprocess.run(
        cmd, cwd=directory, capture_output=True, text=True, timeout=180,
        env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"),
    )
    if proc.returncode:
        raise RuntimeError(f"xTB single point exited with {proc.returncode}: {proc.stderr[-240:]}")
    require_xtb_run(proc.stdout, solvent)
    return proc.stdout


def compute_xtb_sp(
    mol: Chem.Mol, charge: int = 1, method: str = "gfn2", solvent: str = "dmf",
    head_type: int = 0, *, include_nh: bool = True,
) -> dict:
    """Native single point using XYZ in angstroms and the requested ALPB solvent."""
    with tempfile.TemporaryDirectory(prefix="xtb_sp_") as directory:
        stdout = _run_native_sp(mol, directory, charge=charge, method=method, solvent=solvent)
        props = _parse_xtb_stdout(stdout)
        props.update(_native_population(
            mol, directory, charge=charge, head_type=head_type, include_nh=include_nh,
        ))
        return props


def _screen_energy(mol, *, charge, method, solvent):
    with tempfile.TemporaryDirectory(prefix="xtb_screen_") as directory:
        stdout = _run_native_sp(mol, directory, charge=charge, method=method, solvent=solvent)
        return parse_xtb_scalars_from_stdout(stdout)["xtb_Energy"]


def _complete_optimized_properties(props, mol, directory, *, charge, method, solvent, head_type):
    """Use a single winning optimization and an origin-defined dipole measurement."""
    population = _native_population(mol, directory, charge=charge, head_type=head_type)
    props.update(population)
    _fill_optimized_nh_wbo(props, mol, directory, charge=charge, method=method, solvent=solvent)
    with tempfile.TemporaryDirectory(prefix="centroid_", dir=directory) as sp:
        stdout = _run_native_sp(mol, sp, charge=charge, method=method, solvent=solvent)
        centered = _parse_xtb_stdout(stdout)
        if "xtb_Dipole" not in centered:
            raise ValueError("Missing full xTB dipole magnitude in Debye")
        props["xtb_Dipole"] = centered["xtb_Dipole"]
        with open(os.path.join(directory, "centered_sp.log"), "w", encoding="utf-8") as handle:
            handle.write(stdout)
        shutil.copyfile(os.path.join(sp, "centered.xyz"), os.path.join(directory, "centered.xyz"))


def _save_calculation(stdout, directory, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "xtbopt.log"), "w", encoding="utf-8") as handle:
        handle.write(stdout)
    for name in ("xtbtopo.mol", "charges", "wbo", "centered_sp.log", "centered.xyz"):
        src = os.path.join(directory, name)
        if os.path.isfile(src):
            shutil.copy2(src, save_dir)


def _finish_winner(mol, props, d3d, artifacts, *, charge, method, solvent, head_type, save_dir):
    if mol is None or artifacts is None:
        return None, {}, {}
    stdout, directory = artifacts
    try:
        _complete_optimized_properties(
            props, mol, directory, charge=charge, method=method, solvent=solvent,
            head_type=head_type or _detect_head_type_from_mol(mol),
        )
        if save_dir:
            _save_calculation(stdout, directory, save_dir)
        return mol, props, d3d
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def _fixed_geometry_wbo(
    geometry: str | Chem.Mol, atom_symbols: list[str], *, charge: int, method: str, solvent: str,
) -> dict[str, float]:
    """Run native xTB on the supplied fixed geometry and parse its sparse WBOs."""
    if _XTB_BINARY is None:
        return {}
    try:
        with tempfile.TemporaryDirectory(prefix="xtb_wbo_sp_") as tmpdir:
            xyz_name = "optimized.xyz"
            xyz_path = os.path.join(tmpdir, xyz_name)
            if isinstance(geometry, Chem.Mol):
                if not np.isfinite(geometry.GetConformer().GetPositions()).all():
                    return {}
                _write_xyz(geometry, xyz_path, coordinate_format=".17g")
            else:
                shutil.copyfile(geometry, xyz_path)
            gfn = _gfn(method)
            cmd = [
                _XTB_BINARY, xyz_name, "--gfn", gfn, "--sp", "--chrg", str(charge),
                "--wbo", "--parallel", "1",
            ]
            if solvent and solvent.lower() != "none":
                cmd.extend(["--alpb", solvent.lower()])
            completed = subprocess.run(cmd, cwd=tmpdir, capture_output=True, text=True, timeout=120)
            if completed.returncode != 0:
                logger.debug("xTB WBO fallback failed with exit code %s", completed.returncode)
                return {}
            require_xtb_run(completed.stdout, solvent)
            return parse_wbo_from_file(os.path.join(tmpdir, "wbo"), atom_symbols)
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        logger.debug("xTB WBO fallback failed: %s", error)
        return {}


def _fill_optimized_nh_wbo(
    props: dict, mol: Chem.Mol, artifact_dir: str, *, charge: int, method: str, solvent: str,
) -> None:
    """Fill missing N-H labels from the winning geometry's native xTB WBOs."""
    if all(key in props for key in NH_WBO_FIELDS):
        return
    atom_symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
    if not {"N", "H"}.issubset(atom_symbols):
        return
    wbo = parse_wbo_from_file(os.path.join(artifact_dir, "wbo"), atom_symbols)
    if not wbo:
        wbo = _fixed_geometry_wbo(
            os.path.join(artifact_dir, "xtbopt.xyz"), atom_symbols,
            charge=charge, method=method, solvent=solvent,
        )
    # Keep each aggregate pair tied to one source, including partial input records.
    for kind in ("CN", "NH"):
        keys = [f"xtb_WBO_{kind}_{stat}" for stat in ("sum", "avg")]
        if not any(key in props for key in keys) and all(key in wbo for key in keys):
            props.update({key: wbo[key] for key in keys})


def compute_xtb_molden(
    mol: Chem.Mol,
    charge: int = 1,
    method: str = "gfn2",
    solvent: str = "dmf",
    save_dir: str = "",
    electronic_temperature: float | None = None,
) -> str:
    """Run xTB single-point with --molden flag to produce molden.input.

    Args:
        mol: RDKit molecule with one conformer (already optimized).
        charge: Total molecular charge.
        method: "gfn2" or "gfn1".
        solvent: Solvent model.
        save_dir: Directory to copy molden.input into.
        electronic_temperature: xTB electronic temperature in kelvin. None
            keeps the xTB default.

    Returns:
        Path to molden.input file, or empty string on failure.
    """
    if _XTB_BINARY is None:
        logger.debug("xTB binary not found for molden generation")
        return ""

    try:
        tmpdir = tempfile.mkdtemp(prefix="xtb_molden_")
        xyz_in = os.path.join(tmpdir, "opt.xyz")
        _write_xyz(mol, xyz_in, coordinate_format=".17g")

        gfn = _gfn(method)
        cmd = [_XTB_BINARY, xyz_in, "--gfn", gfn, "--chrg", str(charge), "--molden",
               "--parallel", "1"]
        if solvent and solvent.lower() != "none":
            cmd += ["--alpb", solvent.lower()]
        if electronic_temperature is not None:
            cmd += ["--etemp", f"{float(electronic_temperature):g}"]

        completed = subprocess.run(
            cmd, cwd=tmpdir, capture_output=True, text=True, timeout=120
        )
        if completed.returncode != 0:
            logger.debug(
                "xTB molden generation failed at etemp=%s K: exit code %s: %s",
                electronic_temperature,
                completed.returncode,
                (completed.stderr or completed.stdout or "").strip()[-1000:],
            )
            shutil.rmtree(tmpdir, ignore_errors=True)
            return ""

        require_xtb_run(completed.stdout, solvent)
        molden_src = os.path.join(tmpdir, "molden.input")
        if not os.path.isfile(molden_src):
            shutil.rmtree(tmpdir, ignore_errors=True)
            return ""

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            dst = os.path.join(save_dir, "molden.input")
            shutil.copy2(molden_src, dst)
            shutil.rmtree(tmpdir, ignore_errors=True)
            return dst

        return molden_src  # caller responsible for cleanup
    except Exception as e:
        logger.debug("compute_xtb_molden failed: %s", e)
        return ""


def inspect_molden_occupations(molden_path: str) -> dict:
    """Classify serialized Molden orbital occupations.

    Multiwfn's CDFT Fukui analysis requires a closed-shell
    single-determinant wavefunction. Therefore accepted occupation values
    must be written as exact 0 or 2 values, not merely close to them.
    """
    occupations = []
    try:
        with open(molden_path, "r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                match = re.match(
                    r"^\s*Occup\s*=\s*"
                    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?)",
                    line,
                    flags=re.IGNORECASE,
                )
                if match:
                    occupations.append(float(match.group(1)))
    except OSError as exc:
        return {
            "mode": "unreadable",
            "strict_closed_shell": False,
            "reason": str(exc),
            "occupation_count": 0,
            "noninteger_count": 0,
            "noninteger_examples": [],
        }

    noninteger = [value for value in occupations if value not in (0.0, 2.0)]
    if not occupations:
        mode = "missing_occupations"
    elif noninteger:
        mode = "noninteger"
    else:
        mode = "strict_0_2"
    return {
        "mode": mode,
        "strict_closed_shell": mode == "strict_0_2",
        "reason": "",
        "occupation_count": len(occupations),
        "noninteger_count": len(noninteger),
        "noninteger_examples": noninteger[:8],
    }


def compute_xtb_molden_temperature_scan(
    mol: Chem.Mol,
    charge: int = 1,
    method: str = "gfn2",
    solvent: str = "dmf",
    save_dir: str = "",
    start_temperature: int = 300,
    minimum_temperature: int = 0,
    temperature_step: int = 20,
) -> tuple[str, dict]:
    """Generate a strict closed-shell Molden file using a bounded scan.

    Geometry and the main xTB properties are not recomputed by this helper.
    It only runs xTB single points on the supplied optimized geometry.
    Temperatures are tried from 300 K downward in 20 K increments by
    default. A molecule that still has noninteger occupations at 0 K is
    rejected for final manual review.
    """
    if temperature_step <= 0:
        raise ValueError("temperature_step must be positive")
    if start_temperature < minimum_temperature:
        raise ValueError("start_temperature must be >= minimum_temperature")

    attempts = []
    for temperature in range(
        int(start_temperature),
        int(minimum_temperature) - 1,
        -int(temperature_step),
    ):
        candidate = compute_xtb_molden(
            mol,
            charge=charge,
            method=method,
            solvent=solvent,
            save_dir="",
            electronic_temperature=temperature,
        )
        if not candidate:
            attempts.append({
                "temperature_k": temperature,
                "mode": "xtb_failed",
                "noninteger_count": "",
                "noninteger_examples": [],
            })
            continue

        candidate_dir = os.path.dirname(candidate)
        audit = inspect_molden_occupations(candidate)
        attempts.append({
            "temperature_k": temperature,
            "mode": audit["mode"],
            "noninteger_count": audit["noninteger_count"],
            "noninteger_examples": audit["noninteger_examples"],
        })
        if audit["strict_closed_shell"]:
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
                destination = os.path.join(save_dir, "molden.input")
                temporary_destination = destination + ".tmp"
                shutil.copy2(candidate, temporary_destination)
                os.replace(temporary_destination, destination)
                shutil.rmtree(candidate_dir, ignore_errors=True)
                candidate = destination
            metadata = {
                "status": "accepted",
                "electronic_temperature_k": temperature,
                "occupation_mode": audit["mode"],
                "temperature_drop_k": int(start_temperature) - temperature,
                "attempts": attempts,
            }
            return candidate, metadata
        shutil.rmtree(candidate_dir, ignore_errors=True)

    return "", {
        "status": "failed",
        "electronic_temperature_k": "",
        "occupation_mode": attempts[-1]["mode"] if attempts else "not_run",
        "temperature_drop_k": "",
        "attempts": attempts,
        "reason": (
            f"no strict 0/2 Molden occupations from {start_temperature} K "
            f"through {minimum_temperature} K in {temperature_step} K steps"
        ),
    }


def xtb_pick_best(
    mols: list,
    charge: int = 1,
    method: str = "gfn2",
    solvent: str = "dmf",
    save_dir: str = "",
) -> tuple:
    """xTB-optimize each conformer, return best (lowest energy).

    Args:
        mols: List of RDKit Mol objects (each with one conformer).
        charge: Total molecular charge.
        method: "gfn2" or "gfn1".
        solvent: Solvent model.
        save_dir: If non-empty, copy xtb output files of best conformer here.

    Returns:
        (mol_opt, props, d3d) from the lowest-energy conformer.
        Returns (None, {}, {}) if all fail.
    """
    best_energy = float("inf")
    best_mol = None
    best_props = {}
    best_d3d = {}
    best_artifacts = None

    for mol in mols:
        mol_opt, props, d3d, artifacts = compute_xtb_opt(
            mol, charge=charge, method=method, solvent=solvent,
            keep_files=True, skip_sp=True)
        if mol_opt is None or not props:
            if artifacts:
                shutil.rmtree(artifacts[1], ignore_errors=True)
            continue
        e = props.get("xtb_Energy", float("inf"))
        if np.isfinite(e) and e < best_energy:
            best_energy = e
            # Clean up previous best's tmpdir
            if best_artifacts:
                shutil.rmtree(best_artifacts[1], ignore_errors=True)
            best_mol = mol_opt
            best_props = props
            best_d3d = d3d
            best_artifacts = artifacts
        else:
            shutil.rmtree(artifacts[1], ignore_errors=True)

    return _finish_winner(
        best_mol, best_props, best_d3d, best_artifacts, charge=charge, method=method,
        solvent=solvent, head_type=0, save_dir=save_dir,
    )


def xtb_full_pipeline(
    smiles: str,
    charge: int = 1,
    n_conf: int = 500,
    n_screen: int = 5,
    aimnet2_keep_ratio: float = 0.5,
    rmsd_dedup: float = 0.3,
    tfd_threshold: float = 0.1,
    method: str = "gfn2",
    solvent: str = "dmf",
    head_type: int = 0,
    save_dir: str = "",
) -> tuple:
    """AIMNet2 pre-screen → xTB-SP → sort → full optimization on top-K.
 
    1. Generate ~500 ETKDG conformers, AIMNet2 quick relax
    2. Sort by AIMNet2 energy, keep lowest keep_ratio fraction (50%)
    3. xTB single-point on surviving conformers
    4. Sort by xTB total energy, keep top n_screen
    5. xTB full geometry optimization on top n_screen (vtight)
    6. Return best (lowest xTB energy) → (mol_opt, props, d3d)

    If head_type > 0, also runs extended xTB SP (22 properties).
 
    Args:
        smiles: Canonical SMILES.
        charge: Total molecular charge.
        n_conf: ETKDG initial conformers (default 500).
        n_screen: Number to full-optimize after SP screening (default 5).
        aimnet2_keep_ratio: Fraction of conformers kept after AIMNet2 energy filter.
        method: "gfn2" or "gfn1".
        solvent: Solvent model.
        head_type: Head group classification (1-4). If >0, runs extended SP.

    Returns:
        (mol_opt, props, d3d) from lowest-energy xTB conformer.
        Returns (None, {}, {}) on failure.
    """
    mols = generate_relaxed_conformers(smiles, charge=charge, n_conf=n_conf,
                                        aimnet2_keep_ratio=aimnet2_keep_ratio,
                                        rmsd_dedup=rmsd_dedup,
                                        tfd_threshold=tfd_threshold,
                                        n_screen=n_screen)
    if not mols:
        return None, {}, {}

    return optimize_from_conformers(mols, charge=charge, method=method,
                                    solvent=solvent, n_screen=n_screen,
                                    head_type=head_type, save_dir=save_dir)


def generate_relaxed_conformers(
    smiles: str,
    charge: int = 1,
    n_conf: int = 500,
    aimnet2_keep_ratio: float = 1.0,
    rmsd_dedup: float = 0.3,
    tfd_threshold: float = 0.1,
    n_screen: int = 8,
    head_type: int = 0,
) -> list:
    """Phase 1 (GPU): ETKDG → AIMNet2 pre-screen → enumerate from top-K → re-AIMNet2 → cluster.

    Uses AIMNet2 batch inference (single GPU forward pass) to evaluate
    all conformer energies simultaneously, avoiding per-conformer L-BFGS.

    C-N rotamer / head torsion enumeration is run only from the top-K
    lowest-AIMNet2 conformers, fixing a long-standing bug where the
    enumeration results were built on mol_h but then never included in
    the all_mols list passed to AIMNet2 and clustering.

    Returns list of RDKit Mol objects (surviving conformers).
    """
    from rdkit.Chem import AllChem, Descriptors

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    mol = Chem.RemoveHs(mol)

    try:
        from ..config import Config
        cfg = Config()
        seeds = list(getattr(cfg, "CONFORMER_SEEDS", [42, 142, 242, 342]))
        etkdg_threads = int(getattr(cfg, "CONFORMER_ETKDG_NUM_THREADS", 0))
        etkdg_timeout = int(getattr(cfg, "CONFORMER_ETKDG_TIMEOUT_PER_SEED", 0))
    except Exception:
        seeds = [42, 142, 242, 342]
        etkdg_threads = 0
        etk_timeout = 0
        etkdg_timeout = 0

    t_stage = time.time()
    per_seed = max(1, n_conf // len(seeds))
    mol_h = Chem.AddHs(mol)
    mol_h.RemoveAllConformers()

    n_heavy = mol.GetNumHeavyAtoms()
    n_atoms_h = mol_h.GetNumAtoms()
    try:
        mw = Descriptors.MolWt(mol)
        n_rot = Descriptors.NumRotatableBonds(mol)
    except Exception:
        mw = float("nan")
        n_rot = -1
    logger.info(
        "Conformer stage start: heavy=%d atomsH=%d MW=%.1f rot=%d head=%d n_conf=%d seeds=%d per_seed=%d",
        n_heavy, n_atoms_h, mw, n_rot, head_type, n_conf, len(seeds), per_seed)

    # ── ETKDG multi-seed ──
    all_cids = []
    for seed in seeds:
        t_seed = time.time()
        try:
            seed_mol = Chem.Mol(mol_h)
            seed_mol.RemoveAllConformers()

            params = AllChem.ETKDGv3()
            params.randomSeed = int(seed)
            params.pruneRmsThresh = 0.0
            if hasattr(params, "numThreads"):
                params.numThreads = int(etkdg_threads)
            if etkdg_timeout > 0 and hasattr(params, "timeout"):
                params.timeout = int(etkdg_timeout)

            logger.info(
                "  ETKDG seed=%d start: target=%d threads=%s timeout=%ss",
                seed, per_seed, etkdg_threads, etkdg_timeout if hasattr(params, "timeout") else "n/a")
            try:
                cids = list(AllChem.EmbedMultipleConfs(seed_mol, per_seed, params))
            except TypeError:
                cids = list(AllChem.EmbedMultipleConfs(
                    seed_mol, numConfs=per_seed, randomSeed=int(seed),
                    pruneRmsThresh=0.0, numThreads=int(etkdg_threads)))

            added = 0
            for cid in cids:
                mol_h.AddConformer(Chem.Conformer(seed_mol.GetConformer(cid)), assignId=True)
                added += 1
            all_cids.extend(range(len(all_cids), len(all_cids) + added))
            logger.info(
                "  ETKDG seed=%d done: added=%d total=%d elapsed=%.1fs",
                seed, added, mol_h.GetNumConformers(), time.time() - t_seed)
        except Exception as e:
            logger.warning("  ETKDG seed=%d failed after %.1fs: %s", seed, time.time() - t_seed, e)
    if not all_cids:
        for seed in seeds:
            try:
                logger.info("  ETKDG fallback single-conformer seed=%d", seed)
                params = AllChem.ETKDGv3()
                params.randomSeed = int(seed)
                if hasattr(params, "numThreads"):
                    params.numThreads = int(etkdg_threads)
                if etkdg_timeout > 0 and hasattr(params, "timeout"):
                    params.timeout = int(etkdg_timeout)
                AllChem.EmbedMolecule(mol_h, params)
                if mol_h.GetNumConformers() > 0:
                    break
            except Exception:
                pass
    if mol_h.GetNumConformers() == 0:
        try:
            logger.info("  ETKDG random-coordinates fallback")
            AllChem.EmbedMolecule(mol_h, useRandomCoords=True, randomSeed=42)
        except Exception:
            return []

    n_confs = mol_h.GetNumConformers()
    if n_confs == 0:
        return []
    logger.info("Conformer stage ETKDG done: %d conformers in %.1fs", n_confs, time.time() - t_stage)

    # ── Detect head type if not provided ──
    if head_type <= 0:
        from .conformer_search import _detect_head_type
        head_type = _detect_head_type(mol, smiles)

    # ── Build single-conformer mols, run AIMNet2 pre-screen ──
    t_aim = time.time()
    all_mols = []
    for cid in range(n_confs):
        m = Chem.Mol(mol_h)
        m.RemoveAllConformers()
        m.AddConformer(mol_h.GetConformer(cid), assignId=True)
        all_mols.append(m)

    from .aimnet2_opt import batch_aimnet2_energies
    logger.info("Conformer stage AIMNet2 start: %d conformers", len(all_mols))
    energies = batch_aimnet2_energies(all_mols, charge=charge)
    finite = np.isfinite(energies)
    if not finite.any():
        logger.warning("Conformer stage AIMNet2 returned no finite energies; using first conformers")
        return [m for m in all_mols[:3]]
    logger.info("Conformer stage AIMNet2 done: finite=%d/%d elapsed=%.1fs",
                int(finite.sum()), len(energies), time.time() - t_aim)

    ranked = sorted(zip(energies, all_mols),
                    key=lambda x: x[0] if np.isfinite(x[0]) else float('inf'))

    # ── Enumerate C-N rotamers + head torsions from top-K only ──
    if head_type > 0:
        from .conformer_search import _enumerate_head_torsions, _enumerate_cn_rotamers

        # Read K from config (module-level import would cause circular import)
        _enum_k = 100  # default, overridden by Config if loaded
        _keep_mult = 5   # default
        try:
            from ..config import Config
            cfg = Config()
            _enum_k = cfg.CN_ROTAMER_ENUMERATE_FROM_TOP
            _keep_mult = cfg.CN_ROTAMER_ENUMERATED_KEEP_MULT
        except Exception:
            pass

        top_k = min(_enum_k, len(ranked))
        n_before = top_k
        t_enum = time.time()
        logger.info("Conformer stage enumeration start: top_k=%d head=%d", top_k, head_type)

        # Build mol_h with only top-K conformers
        enum_mol_h = Chem.Mol(mol_h)
        enum_mol_h.RemoveAllConformers()
        for i in range(top_k):
            _, m = ranked[i]
            enum_mol_h.AddConformer(m.GetConformer(), assignId=True)

        # Enumerate head torsions (head 3/4 only)
        enum_mol_h = _enumerate_head_torsions(enum_mol_h, head_type)
        # Enumerate C-N rotamers from the same top-K set
        enum_mol_h = _enumerate_cn_rotamers(enum_mol_h, angles=(180, 90))

        n_after = enum_mol_h.GetNumConformers()
        if n_after > n_before:
            logger.info("Conformer enumeration: %d → %d (from top-%d, head %d, +CN rotamers)",
                        n_before, n_after, top_k, head_type)

            # Extract newly enumerated conformers (those beyond the original top-K)
            new_mols = []
            for cid in range(top_k, n_after):
                m = Chem.Mol(mol_h)
                m.RemoveAllConformers()
                m.AddConformer(enum_mol_h.GetConformer(cid), assignId=True)
                new_mols.append(m)

            # Run AIMNet2 on new conformers, keep top n_screen×5 for merging
            new_energies = batch_aimnet2_energies(new_mols, charge=charge)
            new_ranked = sorted(
                zip(new_energies, new_mols),
                key=lambda x: x[0] if np.isfinite(x[0]) else float('inf'))
            # Keep only top n_screen × _keep_mult enumerated to limit clustering cost
            new_top = min(n_screen * _keep_mult, len(new_ranked))
            new_kept = [(e, m) for e, m in new_ranked[:new_top] if np.isfinite(e)]

            # Merge: original top-K + best enumerated
            merged_ranked = list(ranked[:top_k]) + new_kept
            merged_ranked.sort(key=lambda x: x[0] if np.isfinite(x[0]) else float('inf'))
            ranked = merged_ranked
            logger.info("Conformers: %d ETKDG → top-%d + %d/%d enumerated → %d merged",
                        n_confs, top_k, len(new_kept), len(new_ranked), len(ranked))
        logger.info("Conformer stage enumeration done: elapsed=%.1fs", time.time() - t_enum)

    # ── Keep top survivors for clustering ──
    keep_n = max(n_screen * 10, int(len(ranked) * aimnet2_keep_ratio))
    survivors = [(e, m) for e, m in ranked[:keep_n] if np.isfinite(e)]

    del all_mols

    if not survivors:
        return [m for _, m in ranked[:3]]

    # ── TFD+RMSD clustering on survivors ──
    if rmsd_dedup > 0 and len(survivors) > 1:
        from .conformer_search import _cluster_tfd_rmsd
        t_cluster = time.time()
        logger.info("Conformer stage clustering start: survivors=%d", len(survivors))
        clustered = _cluster_tfd_rmsd(
            [(m, e) for e, m in survivors],
            tfd_threshold=tfd_threshold, rmsd_threshold=rmsd_dedup)
        logger.info("Conformer stage clustering done: %d → %d elapsed=%.1fs",
                    len(survivors), len(clustered), time.time() - t_cluster)
        return [m for m, _ in clustered[:max(n_screen, len(clustered))]]

    logger.info("Conformer stage done without clustering: returning %d conformers",
                min(max(n_screen, len(survivors)), len(survivors)))
    return [m for _, m in survivors[:max(n_screen, len(survivors))]]


def optimize_from_conformers(
    mols: list,
    charge: int = 1,
    method: str = "gfn2",
    solvent: str = "dmf",
    n_screen: int = 5,
    head_type: int = 0,
    save_dir: str = "",
) -> tuple:
    """Phase 2 (CPU): xTB SP → opt → extended SP → save stdout → return best.

    Evaluates pre-relaxed conformers (from Phase 1) with xTB:
      1. xTB SP on each conformer → sort by energy → keep top n_screen
      2. xTB vtight optimization on top-K → pick lowest energy
      3. Native populations and a centroid-referenced full dipole
      4. Save xtbopt.log to save_dir if provided

    Args:
        mols: List of RDKit Mol objects (from generate_relaxed_conformers).
        charge: Total molecular charge.
        method: "gfn2" or "gfn1".
        solvent: Solvent model.
        n_screen: Number to full-optimize after SP screening.
        head_type: 1-4. If >0, extended SP is computed.
        save_dir: If non-empty, xtbopt.log is saved here.

    Returns:
        (mol_opt, props, d3d) from lowest-energy conformer.
        Returns (None, {}, {}) on failure.
    """
    if not mols:
        return None, {}, {}

    from ..config import Config
    # Each single-point process uses one thread and a private working directory.
    # Keep input order to make ties deterministic.
    def screen(mol):
        try:
            return _screen_energy(mol, charge=charge, method=method, solvent=solvent)
        except (RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
            logger.warning("Conformer excluded from energy screening: %s", exc)
            return None

    workers = min(len(mols), max(1, int(Config().XTB_PARALLEL_WORKERS)))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        energies = list(executor.map(screen, mols))
    sp_results = [(energy, mol) for energy, mol in zip(energies, mols)
                  if energy is not None and np.isfinite(energy)]
    if not sp_results:
        return None, {}, {}
    sp_results.sort(key=lambda x: x[0])
    top_n = min(n_screen, len(sp_results))

    # 并行 xTB 优化: ThreadPoolExecutor 管理并发子进程
    try:
        from ..config import Config
        n_workers = Config().XTB_PARALLEL_WORKERS
    except Exception:
        n_workers = 1
    n_workers = max(1, min(n_workers, top_n))

    best_energy = float("inf")
    best_mol = None
    best_props = {}
    best_d3d = {}
    best_artifacts = None

    def _opt_one_candidate(mol):
        return compute_xtb_opt(mol, charge=charge, method=method, solvent=solvent,
                               keep_files=True, skip_sp=True)

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        # Merge in screening order to break exact energy ties reproducibly.
        for mol_opt, _props, _d3d, artifacts in ex.map(
            _opt_one_candidate, [mol for _, mol in sp_results[:top_n]]
        ):
            if mol_opt is None or not _props:
                if artifacts:
                    shutil.rmtree(artifacts[1], ignore_errors=True)
                continue
            e = _props.get("xtb_Energy", float("inf"))
            if np.isfinite(e) and e < best_energy:
                best_energy = e
                if best_artifacts:
                    shutil.rmtree(best_artifacts[1], ignore_errors=True)
                best_mol = mol_opt
                best_props = _props
                best_d3d = _d3d
                best_artifacts = artifacts
            else:
                shutil.rmtree(artifacts[1], ignore_errors=True)

    if best_mol is None:
        return None, {}, {}

    return _finish_winner(
        best_mol, best_props, best_d3d, best_artifacts, charge=charge, method=method,
        solvent=solvent, head_type=head_type, save_dir=save_dir,
    )
