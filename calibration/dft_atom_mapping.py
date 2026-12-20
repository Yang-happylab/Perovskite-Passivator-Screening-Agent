"""Map registered molecular heads onto Gaussian fchk atom order.

Multiwfn per-atom rows follow the fchk atom order.  Canonical SMILES atom
indices therefore cannot be used directly.  This module resolves the mapping
with two independent pieces of evidence: element/connectivity isomorphisms and
RDKit bond-order/formal-charge inference on the fchk geometry.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from rdkit import Chem

from ..quantum.atom_mapping import (
    heavy_atom_indices,
    infer_bond_order_molecule,
    infer_connectivity_molecule,
    read_xyz_geometry,
    reference_to_geometry_matches,
    topology_mapped_rmsd,
)
from ..quantum.multiwfn_descriptors import VOLPOL_ELEMENT_ORDER
from ..quantum.xtb_properties import _match_head_tail_indices
from .contracts import DFT_ATOM_MAPPING_CONTRACT
from .dft_library import DftIdentityRecord


BOHR_TO_ANGSTROM = 0.529177210903
DEFAULT_ENERGY_TOLERANCE_HA = 1.0e-5
DEFAULT_GEOMETRY_RMSD_TOLERANCE_ANGSTROM = 0.02
FCHK_FILENAME = "p_def2tzvp.fchk"
JOB_LOG_FILENAME = "job.log"
XYZ_FILENAME = "final_structure.xyz"

_FLOAT_TOKEN = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[DEde][-+]?\d+)?")
_SCF_DONE = re.compile(
    r"SCF Done:\s+E\([^)]*\)\s*=\s*([-+\d.DEde]+)"
)


@dataclass(frozen=True)
class FchkGeometry:
    symbols: tuple[str, ...]
    positions_angstrom: np.ndarray
    charge: int
    multiplicity: int
    scf_energy_ha: float

    @property
    def atom_count(self) -> int:
        return len(self.symbols)


@dataclass(frozen=True)
class DftAtomMapping:
    mol_id: str
    head_indices: tuple[int, ...]
    tail_indices: tuple[int, ...]
    method: str
    bond_status: str
    graph_match_count: int
    graph_partition_count: int
    direct_smiles_index_match: bool
    reference_element_sequence_match: bool
    fchk_energy_ha: float
    job_energy_ha: float
    energy_delta_ha: float
    fchk_xyz_rmsd_angstrom: float
    atom_count: int

    def audit_row(self, record: DftIdentityRecord) -> dict:
        return {
            "mol_id": self.mol_id,
            "canonical_smiles": record.canonical_smiles,
            "head_type": int(record.head_type),
            "atom_mapping_contract": DFT_ATOM_MAPPING_CONTRACT,
            "status": "mapped",
            "reason": "",
            "method": self.method,
            "bond_status": self.bond_status,
            "graph_match_count": self.graph_match_count,
            "graph_partition_count": self.graph_partition_count,
            "atom_count": self.atom_count,
            "head_atom_count": len(self.head_indices),
            "tail_atom_count": len(self.tail_indices),
            "head_indices_1based": ",".join(str(index + 1) for index in self.head_indices),
            "direct_smiles_index_match": self.direct_smiles_index_match,
            "reference_element_sequence_match": self.reference_element_sequence_match,
            "fchk_energy_ha": self.fchk_energy_ha,
            "job_energy_ha": self.job_energy_ha,
            "energy_delta_ha": self.energy_delta_ha,
            "fchk_xyz_rmsd_angstrom": self.fchk_xyz_rmsd_angstrom,
        }


def _parse_float(value: str) -> float:
    return float(value.replace("D", "E").replace("d", "e"))


def _array_header(line: str, label: str, kind: str) -> int | None:
    match = re.match(
        rf"^{re.escape(label)}\s+{kind}\s+N=\s*(\d+)\s*$",
        line.rstrip(),
    )
    return int(match.group(1)) if match else None


@lru_cache(maxsize=512)
def _read_fchk_geometry_cached(
    resolved_path: str,
    mtime_ns: int,
    size: int,
) -> FchkGeometry:
    del mtime_ns, size
    atom_count: int | None = None
    charge: int | None = None
    multiplicity: int | None = None
    energy: float | None = None
    atomic_numbers: list[int] = []
    coordinates: list[float] = []
    active: tuple[str, int] | None = None

    with open(resolved_path, "r", encoding="ascii", errors="replace") as handle:
        for line in handle:
            if active is not None:
                name, expected = active
                tokens = _FLOAT_TOKEN.findall(line)
                if name == "atomic_numbers":
                    atomic_numbers.extend(int(_parse_float(token)) for token in tokens)
                    if len(atomic_numbers) >= expected:
                        atomic_numbers = atomic_numbers[:expected]
                        active = None
                else:
                    coordinates.extend(_parse_float(token) for token in tokens)
                    if len(coordinates) >= expected:
                        coordinates = coordinates[:expected]
                        active = None
                continue

            match = re.match(r"^Number of atoms\s+I\s+(-?\d+)\s*$", line.rstrip())
            if match:
                atom_count = int(match.group(1))
                continue
            match = re.match(r"^Charge\s+I\s+(-?\d+)\s*$", line.rstrip())
            if match:
                charge = int(match.group(1))
                continue
            match = re.match(r"^Multiplicity\s+I\s+(-?\d+)\s*$", line.rstrip())
            if match:
                multiplicity = int(match.group(1))
                continue
            match = re.match(r"^SCF Energy\s+R\s+([-+\d.DEde]+)\s*$", line.rstrip())
            if match:
                energy = _parse_float(match.group(1))
                if (
                    atom_count is not None
                    and charge is not None
                    and multiplicity is not None
                    and atomic_numbers
                    and coordinates
                ):
                    break
                continue
            expected = _array_header(line, "Atomic numbers", "I")
            if expected is not None:
                active = ("atomic_numbers", expected)
                continue
            expected = _array_header(line, "Current cartesian coordinates", "R")
            if expected is not None:
                active = ("coordinates", expected)

    missing = [
        name
        for name, value in (
            ("Number of atoms", atom_count),
            ("Charge", charge),
            ("Multiplicity", multiplicity),
            ("Atomic numbers", atomic_numbers or None),
            ("Current cartesian coordinates", coordinates or None),
            ("SCF Energy", energy),
        )
        if value is None
    ]
    if missing:
        raise ValueError(
            f"fchk is missing required fields ({', '.join(missing)}): {resolved_path}"
        )
    assert atom_count is not None and charge is not None and multiplicity is not None
    assert energy is not None
    if atom_count < 1 or len(atomic_numbers) != atom_count:
        raise ValueError(f"fchk atomic-number count is inconsistent: {resolved_path}")
    if len(coordinates) != atom_count * 3:
        raise ValueError(f"fchk coordinate count is inconsistent: {resolved_path}")
    if charge != 1 or multiplicity != 1:
        raise ValueError(
            f"fchk must be a +1 singlet: charge={charge}, multiplicity={multiplicity}"
        )

    periodic_table = Chem.GetPeriodicTable()
    symbols: list[str] = []
    for atomic_number in atomic_numbers:
        if atomic_number < 1 or atomic_number > 118:
            raise ValueError(f"fchk contains invalid atomic number: {atomic_number}")
        symbols.append(periodic_table.GetElementSymbol(int(atomic_number)))
    unsupported = sorted(set(symbols) - set(VOLPOL_ELEMENT_ORDER))
    if unsupported:
        raise ValueError(
            "fchk contains elements outside the DFT/xTB VolPol contract: "
            + ", ".join(unsupported)
        )
    positions = np.asarray(coordinates, dtype=float).reshape(atom_count, 3)
    positions *= BOHR_TO_ANGSTROM
    if not np.isfinite(positions).all() or not np.isfinite(energy):
        raise ValueError(f"fchk contains non-finite values: {resolved_path}")
    return FchkGeometry(tuple(symbols), positions, charge, multiplicity, float(energy))


def read_fchk_geometry(path: str | Path) -> FchkGeometry:
    source = Path(path).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"DFT fchk is missing: {source}")
    stat = source.stat()
    return _read_fchk_geometry_cached(str(source), stat.st_mtime_ns, stat.st_size)


def read_last_gaussian_scf_energy(path: str | Path) -> float:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Gaussian log is missing: {source}")
    energy: float | None = None
    with source.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            match = _SCF_DONE.search(line)
            if match:
                energy = _parse_float(match.group(1))
    if energy is None or not np.isfinite(energy):
        raise ValueError(f"Gaussian log contains no finite SCF Done energy: {source}")
    return float(energy)


def _head_partition_from_mapping(
    reference_head_heavy: set[int],
    mapping: tuple[int, ...],
    observed_heavy: list[int],
    observed_connectivity: Chem.Mol,
) -> frozenset[int]:
    mapped_heavy = {
        observed_heavy[mapping[reference_index]]
        for reference_index in reference_head_heavy
    }
    head = set(mapped_heavy)
    for atom_index in mapped_heavy:
        for neighbor in observed_connectivity.GetAtomWithIdx(atom_index).GetNeighbors():
            if neighbor.GetAtomicNum() == 1:
                head.add(neighbor.GetIdx())
    return frozenset(head)


def resolve_dft_atom_mapping(
    record: DftIdentityRecord,
    *,
    energy_tolerance_ha: float = DEFAULT_ENERGY_TOLERANCE_HA,
    geometry_rmsd_tolerance_angstrom: float = DEFAULT_GEOMETRY_RMSD_TOLERANCE_ANGSTROM,
) -> DftAtomMapping:
    """Resolve one registered head/tail partition in fchk atom order."""

    fchk = read_fchk_geometry(record.directory / FCHK_FILENAME)
    job_energy = read_last_gaussian_scf_energy(record.directory / JOB_LOG_FILENAME)
    energy_delta = abs(fchk.scf_energy_ha - job_energy)
    if energy_delta > energy_tolerance_ha:
        raise ValueError(
            f"fchk_job_energy_mismatch:{energy_delta:.9g}Ha>"
            f"{energy_tolerance_ha:.9g}Ha"
        )

    xyz_symbols, xyz_positions = read_xyz_geometry(record.directory / XYZ_FILENAME)
    if Counter(fchk.symbols) != Counter(xyz_symbols):
        raise ValueError("fchk_xyz_atom_composition_mismatch")
    fchk_xyz_rmsd, _xyz_matches = topology_mapped_rmsd(
        record.canonical_smiles,
        list(fchk.symbols),
        fchk.positions_angstrom,
        xyz_symbols,
        xyz_positions,
    )
    if fchk_xyz_rmsd > geometry_rmsd_tolerance_angstrom:
        raise ValueError(
            f"fchk_xyz_geometry_mismatch:{fchk_xyz_rmsd:.9g}angstrom>"
            f"{geometry_rmsd_tolerance_angstrom:.9g}angstrom"
        )

    reference = Chem.MolFromSmiles(record.canonical_smiles)
    if reference is None:
        raise ValueError("registered_canonical_smiles_parse_failed")
    reference_h = Chem.AddHs(reference)
    reference_head, _reference_tail = _match_head_tail_indices(
        reference_h, record.head_type
    )
    if not reference_head:
        raise ValueError("canonical_head_mapping_failed")
    reference_symbols = [atom.GetSymbol() for atom in reference_h.GetAtoms()]
    if Counter(reference_symbols) != Counter(fchk.symbols):
        raise ValueError("canonical_fchk_atom_composition_mismatch")

    reference_heavy = [
        atom.GetIdx() for atom in reference_h.GetAtoms() if atom.GetAtomicNum() > 1
    ]
    head_heavy_positions = {
        position
        for position, atom_index in enumerate(reference_heavy)
        if atom_index in reference_head
    }
    if not head_heavy_positions:
        raise ValueError("canonical_head_contains_no_heavy_atoms")

    fchk_symbols = list(fchk.symbols)
    observed_heavy = heavy_atom_indices(fchk_symbols)
    graph_matches = reference_to_geometry_matches(
        record.canonical_smiles,
        fchk_symbols,
        fchk.positions_angstrom,
    )
    if not graph_matches:
        raise ValueError("fchk_connectivity_mapping_failed")
    observed_connectivity = infer_connectivity_molecule(
        fchk_symbols, fchk.positions_angstrom
    )
    graph_partitions = {
        _head_partition_from_mapping(
            head_heavy_positions,
            mapping,
            observed_heavy,
            observed_connectivity,
        )
        for mapping in graph_matches
    }
    if not graph_partitions:
        raise ValueError("fchk_head_partition_mapping_failed")

    bond_status = "success"
    bond_partition: frozenset[int] | None = None
    try:
        bond_molecule = infer_bond_order_molecule(
            fchk_symbols,
            fchk.positions_angstrom,
            charge=fchk.charge,
        )
        bond_head, _bond_tail = _match_head_tail_indices(
            bond_molecule, record.head_type
        )
        if not bond_head:
            raise ValueError("head SMARTS did not match")
        bond_partition = frozenset(bond_head)
    except Exception as exc:
        bond_status = f"failed:{type(exc).__name__}:{exc}"

    if bond_partition is not None:
        if bond_partition not in graph_partitions:
            raise ValueError("bond_order_and_connectivity_head_partitions_disagree")
        if len(graph_partitions) == 1:
            method = "dual_agreement"
        else:
            method = "bond_resolved_ambiguity"
        resolved_head = bond_partition
    elif len(graph_partitions) == 1:
        method = "unique_graph_fallback"
        resolved_head = next(iter(graph_partitions))
    else:
        raise ValueError(
            f"ambiguous_connectivity_without_bond_resolution:{len(graph_partitions)}"
        )

    expected_head_elements = Counter(reference_symbols[index] for index in reference_head)
    observed_head_elements = Counter(fchk_symbols[index] for index in resolved_head)
    if expected_head_elements != observed_head_elements:
        raise ValueError(
            "mapped_head_element_signature_mismatch:"
            f"{dict(observed_head_elements)}!={dict(expected_head_elements)}"
        )
    resolved_tail = frozenset(range(fchk.atom_count)) - resolved_head
    if resolved_head & resolved_tail or len(resolved_head) + len(resolved_tail) != fchk.atom_count:
        raise ValueError("mapped_head_tail_partition_is_incomplete")

    return DftAtomMapping(
        mol_id=record.mol_id,
        head_indices=tuple(sorted(resolved_head)),
        tail_indices=tuple(sorted(resolved_tail)),
        method=method,
        bond_status=bond_status,
        graph_match_count=len(graph_matches),
        graph_partition_count=len(graph_partitions),
        direct_smiles_index_match=set(reference_head) == set(resolved_head),
        reference_element_sequence_match=reference_symbols == fchk_symbols,
        fchk_energy_ha=fchk.scf_energy_ha,
        job_energy_ha=job_energy,
        energy_delta_ha=energy_delta,
        fchk_xyz_rmsd_angstrom=fchk_xyz_rmsd,
        atom_count=fchk.atom_count,
    )


def audit_dft_atom_mappings(
    records: list[DftIdentityRecord],
) -> tuple[dict[str, DftAtomMapping], list[dict]]:
    """Resolve all mappings and retain a row for every success or failure."""

    mappings: dict[str, DftAtomMapping] = {}
    rows: list[dict] = []
    for record in records:
        try:
            mapping = resolve_dft_atom_mapping(record)
        except Exception as exc:
            rows.append({
                "mol_id": record.mol_id,
                "canonical_smiles": record.canonical_smiles,
                "head_type": int(record.head_type),
                "atom_mapping_contract": DFT_ATOM_MAPPING_CONTRACT,
                "status": "error",
                "reason": f"{type(exc).__name__}: {exc}",
            })
            continue
        mappings[record.mol_id] = mapping
        rows.append(mapping.audit_row(record))
    return mappings, rows
