"""Stable-ID-only helper for one Multiwfn descriptor task."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))

from pool_bo.generation.molecule_identity import structure_path, xtb_output_dir
from pool_bo.paths import shared_quantum_structures_dir, shared_quantum_xtb_dir


def resolve_existing_multiwfn_partition(
    smiles: str,
    head_type: int,
    xyz_path: str | Path,
    molden_path: str | Path,
):
    """Resolve canonical head/tail labels in the existing Molden atom order."""

    from pool_bo.quantum.atom_mapping import (
        read_molden_atom_symbols,
        read_xyz_geometry,
        resolve_geometry_head_tail_mapping,
    )

    xyz_symbols, xyz_positions = read_xyz_geometry(xyz_path)
    molden_symbols = read_molden_atom_symbols(molden_path)
    if xyz_symbols != molden_symbols:
        mismatch = next(
            (
                index
                for index, (xyz_symbol, molden_symbol) in enumerate(
                    zip(xyz_symbols, molden_symbols)
                )
                if xyz_symbol != molden_symbol
            ),
            min(len(xyz_symbols), len(molden_symbols)),
        )
        raise ValueError(
            "xyz_molden_atom_order_mismatch:"
            f"xyz_atoms={len(xyz_symbols)}:"
            f"molden_atoms={len(molden_symbols)}:"
            f"first_mismatch={mismatch + 1}"
        )
    mapping = resolve_geometry_head_tail_mapping(
        smiles,
        int(head_type),
        xyz_symbols,
        xyz_positions,
        charge=1,
    )
    return mapping, set(xyz_symbols)


def run_one_multiwfn_task(
    smiles: str,
    mol_id: str,
    head_type: int,
    task_name: str,
) -> tuple[dict, str | None]:
    from pool_bo.quantum.multiwfn_descriptors import (
        _wsl_to_win_path,
        get_last_multiwfn_error,
        run_multiwfn_adch,
        run_multiwfn_alie,
        run_multiwfn_atom_vol_pol,
        run_multiwfn_esp,
        run_multiwfn_fukui,
    )
    molden_path = xtb_output_dir(shared_quantum_xtb_dir(), mol_id) / "molden.input"
    xyz_path = structure_path(shared_quantum_structures_dir(), mol_id)
    if not molden_path.is_file():
        return {}, f"molden.input not found: {molden_path}"
    if not xyz_path.is_file():
        return {}, f"XYZ not found: {xyz_path}"

    try:
        mapping, elements = resolve_existing_multiwfn_partition(
            smiles,
            head_type,
            xyz_path,
            molden_path,
        )
        head_set = set(mapping.head_indices)
        tail_set = set(mapping.tail_indices)
        molden_win = _wsl_to_win_path(str(molden_path))

        def finish(result: dict) -> tuple[dict, str | None]:
            return result, None if result else get_last_multiwfn_error() or f"{task_name} returned no properties"

        if task_name == "ESP":
            return finish(run_multiwfn_esp(molden_win))
        if task_name == "ALIE":
            return finish(run_multiwfn_alie(molden_win))
        if task_name == "ADCH":
            return finish(run_multiwfn_adch(molden_win, head_set, tail_set))
        if task_name == "Fukui":
            return finish(run_multiwfn_fukui(molden_win, head_set, tail_set))
        if task_name == "VolPol":
            atom_refs = Path.home() / ".cache" / "pool_bo"
            if not atom_refs.is_dir():
                atom_refs = ROOT / "quantum" / "atom_refs"
            return finish(run_multiwfn_atom_vol_pol(molden_win, head_set, tail_set, str(atom_refs), elements=elements))
        return {}, f"unknown Multiwfn task: {task_name}"
    except Exception as exc:
        return {}, str(exc)
