"""Shared geometry/topology helpers for atom-order-independent comparisons.

Geometry files are allowed to use any atom order.  These helpers infer the
observed connectivity from coordinates and map it back to the registered
canonical SMILES.  They do not assign molecular identity or mutate a cache.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdDetermineBonds


DEFAULT_MAX_GRAPH_MATCHES = 16384


@dataclass(frozen=True)
class GeometryHeadTailMapping:
    """One canonical head/tail partition expressed in geometry-file order."""

    head_indices: tuple[int, ...]
    tail_indices: tuple[int, ...]
    method: str
    bond_status: str
    graph_match_count: int
    graph_partition_count: int
    direct_reference_order: bool
    reference_element_sequence_match: bool
    atom_count: int


def read_xyz_geometry(path: str | Path) -> tuple[list[str], np.ndarray]:
    """Read one XYZ file and return symbols plus finite angstrom coordinates."""

    source = Path(path)
    lines = source.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 2:
        raise ValueError(f"XYZ is incomplete: {source}")
    try:
        atom_count = int(lines[0].strip())
    except ValueError as exc:
        raise ValueError(f"XYZ atom count is invalid: {source}") from exc
    if atom_count < 1 or len(lines) < atom_count + 2:
        raise ValueError(f"XYZ atom count is invalid: {source}")

    symbols: list[str] = []
    positions: list[list[float]] = []
    periodic_table = Chem.GetPeriodicTable()
    for line in lines[2:2 + atom_count]:
        fields = line.strip().split()
        if len(fields) < 4:
            raise ValueError(f"XYZ atom line is incomplete: {source}")
        symbol = fields[0]
        if periodic_table.GetAtomicNumber(symbol) < 1:
            raise ValueError(f"XYZ contains an unsupported element {symbol}: {source}")
        symbols.append(symbol)
        positions.append([float(fields[1]), float(fields[2]), float(fields[3])])

    coordinates = np.asarray(positions, dtype=float)
    if coordinates.shape != (atom_count, 3) or not np.isfinite(coordinates).all():
        raise ValueError(f"XYZ contains invalid coordinates: {source}")
    return symbols, coordinates


def read_molden_atom_symbols(path: str | Path) -> list[str]:
    """Read the atom sequence from a Molden ``[Atoms]`` section."""

    source = Path(path)
    lines = source.read_text(encoding="utf-8", errors="replace").splitlines()
    in_atoms = False
    found_atoms = False
    symbols: list[str] = []
    periodic_table = Chem.GetPeriodicTable()
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("["):
            if in_atoms:
                break
            if stripped.lower().startswith("[atoms]"):
                in_atoms = True
                found_atoms = True
            continue
        if not in_atoms or not stripped:
            continue
        fields = stripped.split()
        if len(fields) < 3:
            raise ValueError(f"Molden atom line is incomplete: {source}")
        try:
            ordinal = int(fields[1])
            atomic_number = int(fields[2])
        except ValueError as exc:
            raise ValueError(f"Molden atom identity is invalid: {source}") from exc
        if ordinal != len(symbols) + 1:
            raise ValueError(f"Molden atom numbering is not sequential: {source}")
        if atomic_number < 1 or atomic_number > 118:
            raise ValueError(f"Molden atomic number is invalid: {source}")
        symbols.append(periodic_table.GetElementSymbol(atomic_number))
    if not found_atoms or not symbols:
        raise ValueError(f"Molden [Atoms] section is missing or empty: {source}")
    return symbols


def geometry_molecule(
    symbols: list[str],
    positions: np.ndarray,
) -> Chem.Mol:
    """Build an unbonded explicit-atom RDKit molecule from one geometry."""

    coordinates = np.asarray(positions, dtype=float)
    if len(symbols) < 1 or coordinates.shape != (len(symbols), 3):
        raise ValueError("Geometry symbols and coordinates have inconsistent shapes")
    if not np.isfinite(coordinates).all():
        raise ValueError("Geometry contains non-finite coordinates")

    editable = Chem.RWMol()
    conformer = Chem.Conformer(len(symbols))
    periodic_table = Chem.GetPeriodicTable()
    for index, (symbol, point) in enumerate(zip(symbols, coordinates)):
        atomic_number = periodic_table.GetAtomicNumber(str(symbol))
        if atomic_number < 1:
            raise ValueError(f"Unsupported geometry element: {symbol}")
        editable.AddAtom(Chem.Atom(int(atomic_number)))
        conformer.SetAtomPosition(index, tuple(map(float, point)))
    molecule = editable.GetMol()
    molecule.AddConformer(conformer)
    return molecule


def infer_connectivity_molecule(
    symbols: list[str],
    positions: np.ndarray,
) -> Chem.Mol:
    """Infer connectivity while leaving all observed atoms in file order."""

    molecule = geometry_molecule(symbols, positions)
    with rdBase.BlockLogs():
        rdDetermineBonds.DetermineConnectivity(molecule)
    return molecule


def infer_bond_order_molecule(
    symbols: list[str],
    positions: np.ndarray,
    *,
    charge: int,
) -> Chem.Mol:
    """Infer connectivity, bond orders, and formal charges in file order."""

    molecule = geometry_molecule(symbols, positions)
    with rdBase.BlockLogs():
        rdDetermineBonds.DetermineBonds(molecule, charge=int(charge))
        Chem.SanitizeMol(molecule)
    return molecule


def heavy_atom_indices(symbols: list[str]) -> list[int]:
    return [index for index, symbol in enumerate(symbols) if symbol != "H"]


def plain_connectivity_graph(
    symbols: list[str],
    positions: np.ndarray,
) -> Chem.Mol:
    """Return an element/connectivity-only heavy-atom graph."""

    molecule = infer_connectivity_molecule(symbols, positions)
    heavy_indices = [
        atom.GetIdx() for atom in molecule.GetAtoms() if atom.GetAtomicNum() > 1
    ]
    old_to_new = {old: new for new, old in enumerate(heavy_indices)}
    graph = Chem.RWMol()
    for old_index in heavy_indices:
        graph.AddAtom(Chem.Atom(molecule.GetAtomWithIdx(old_index).GetAtomicNum()))
    for bond in molecule.GetBonds():
        first = bond.GetBeginAtomIdx()
        second = bond.GetEndAtomIdx()
        if first in old_to_new and second in old_to_new:
            graph.AddBond(old_to_new[first], old_to_new[second], Chem.BondType.SINGLE)
    return graph.GetMol()


def reference_connectivity_graph(canonical_smiles: str) -> Chem.Mol:
    """Return the canonical SMILES heavy graph with bond orders suppressed."""

    molecule = Chem.MolFromSmiles(canonical_smiles)
    if molecule is None:
        raise ValueError("Cannot parse registered canonical SMILES")
    molecule = Chem.RemoveHs(molecule)
    graph = Chem.RWMol()
    for atom in molecule.GetAtoms():
        graph.AddAtom(Chem.Atom(atom.GetAtomicNum()))
    for bond in molecule.GetBonds():
        graph.AddBond(
            bond.GetBeginAtomIdx(),
            bond.GetEndAtomIdx(),
            Chem.BondType.SINGLE,
        )
    return graph.GetMol()


def reference_to_geometry_matches(
    canonical_smiles: str,
    symbols: list[str],
    positions: np.ndarray,
    *,
    max_matches: int = DEFAULT_MAX_GRAPH_MATCHES,
) -> list[tuple[int, ...]]:
    """Map reference heavy indices to observed compact heavy-graph indices."""

    if max_matches < 1:
        raise ValueError("max_matches must be positive")
    reference = reference_connectivity_graph(canonical_smiles)
    observed = plain_connectivity_graph(symbols, positions)
    if observed.GetNumAtoms() != reference.GetNumAtoms():
        return []
    matches = list(
        observed.GetSubstructMatches(
            reference,
            uniquify=False,
            maxMatches=max_matches,
            useChirality=False,
        )
    )
    if len(matches) >= max_matches:
        raise ValueError(
            f"connectivity_mapping_match_limit_reached:{max_matches}"
        )
    return matches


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


def resolve_geometry_head_tail_mapping(
    canonical_smiles: str,
    head_type: int,
    symbols: list[str],
    positions: np.ndarray,
    *,
    charge: int = 1,
    max_matches: int = DEFAULT_MAX_GRAPH_MATCHES,
) -> GeometryHeadTailMapping:
    """Map a canonical head/tail partition into arbitrary geometry atom order.

    Connectivity is the primary mapping evidence. RDKit bond-order and formal
    charge inference resolves cases where connectivity alone permits several
    different head partitions. A unique connectivity partition is accepted as
    a bounded fallback if bond-order inference fails.
    """

    from .xtb_properties import _match_head_tail_indices

    observed_symbols = [str(symbol) for symbol in symbols]
    coordinates = np.asarray(positions, dtype=float)
    if coordinates.shape != (len(observed_symbols), 3):
        raise ValueError("geometry_atom_coordinate_count_mismatch")
    if not np.isfinite(coordinates).all():
        raise ValueError("geometry_contains_non_finite_coordinates")

    reference = Chem.MolFromSmiles(str(canonical_smiles))
    if reference is None:
        raise ValueError("canonical_smiles_parse_failed")
    reference_h = Chem.AddHs(reference)
    reference_head, _reference_tail = _match_head_tail_indices(
        reference_h, int(head_type)
    )
    if not reference_head:
        raise ValueError("canonical_head_mapping_failed")

    reference_symbols = [atom.GetSymbol() for atom in reference_h.GetAtoms()]
    if Counter(reference_symbols) != Counter(observed_symbols):
        raise ValueError("canonical_geometry_atom_composition_mismatch")
    reference_heavy = [
        atom.GetIdx() for atom in reference_h.GetAtoms()
        if atom.GetAtomicNum() > 1
    ]
    head_heavy_positions = {
        position
        for position, atom_index in enumerate(reference_heavy)
        if atom_index in reference_head
    }
    if not head_heavy_positions:
        raise ValueError("canonical_head_contains_no_heavy_atoms")

    observed_heavy = heavy_atom_indices(observed_symbols)
    graph_matches = reference_to_geometry_matches(
        canonical_smiles,
        observed_symbols,
        coordinates,
        max_matches=max_matches,
    )
    if not graph_matches:
        raise ValueError("geometry_connectivity_mapping_failed")
    observed_connectivity = infer_connectivity_molecule(
        observed_symbols, coordinates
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
        raise ValueError("geometry_head_partition_mapping_failed")

    bond_status = "success"
    bond_partition: frozenset[int] | None = None
    try:
        bond_molecule = infer_bond_order_molecule(
            observed_symbols,
            coordinates,
            charge=int(charge),
        )
        bond_head, _bond_tail = _match_head_tail_indices(
            bond_molecule, int(head_type)
        )
        if not bond_head:
            raise ValueError("head SMARTS did not match")
        bond_partition = frozenset(bond_head)
    except Exception as exc:
        bond_status = f"failed:{type(exc).__name__}:{exc}"

    if bond_partition is not None:
        if bond_partition not in graph_partitions:
            raise ValueError(
                "bond_order_and_connectivity_head_partitions_disagree"
            )
        method = (
            "dual_agreement"
            if len(graph_partitions) == 1
            else "bond_resolved_ambiguity"
        )
        resolved_head = bond_partition
    elif len(graph_partitions) == 1:
        method = "unique_graph_fallback"
        resolved_head = next(iter(graph_partitions))
    else:
        raise ValueError(
            "ambiguous_connectivity_without_bond_resolution:"
            f"{len(graph_partitions)}"
        )

    expected_head_elements = Counter(
        reference_symbols[index] for index in reference_head
    )
    observed_head_elements = Counter(
        observed_symbols[index] for index in resolved_head
    )
    if expected_head_elements != observed_head_elements:
        raise ValueError(
            "mapped_head_element_signature_mismatch:"
            f"{dict(observed_head_elements)}!={dict(expected_head_elements)}"
        )
    resolved_tail = frozenset(range(len(observed_symbols))) - resolved_head
    if (
        resolved_head & resolved_tail
        or len(resolved_head) + len(resolved_tail) != len(observed_symbols)
    ):
        raise ValueError("mapped_head_tail_partition_is_incomplete")

    return GeometryHeadTailMapping(
        head_indices=tuple(sorted(resolved_head)),
        tail_indices=tuple(sorted(resolved_tail)),
        method=method,
        bond_status=bond_status,
        graph_match_count=len(graph_matches),
        graph_partition_count=len(graph_partitions),
        direct_reference_order=(
            reference_symbols == observed_symbols
            and set(reference_head) == set(resolved_head)
        ),
        reference_element_sequence_match=(
            reference_symbols == observed_symbols
        ),
        atom_count=len(observed_symbols),
    )


def compute_kabsch_rmsd(
    positions_a: np.ndarray,
    positions_b: np.ndarray,
) -> float:
    """Return Kabsch-aligned RMSD for two equally ordered point arrays."""

    first = np.asarray(positions_a, dtype=float)
    second = np.asarray(positions_b, dtype=float)
    if first.shape != second.shape or first.ndim != 2 or first.shape[1] != 3:
        raise ValueError("RMSD inputs have inconsistent shapes")
    if len(first) < 2:
        return float("nan")
    first_centered = first - first.mean(axis=0)
    second_centered = second - second.mean(axis=0)
    left, _singular, right = np.linalg.svd(second_centered.T @ first_centered)
    rotation = left @ right
    if np.linalg.det(rotation) < 0:
        left[:, -1] *= -1
        rotation = left @ right
    aligned = second_centered @ rotation
    return float(
        np.sqrt(np.mean(np.sum((first_centered - aligned) ** 2, axis=1)))
    )


def topology_mapped_rmsd(
    canonical_smiles: str,
    symbols_a: list[str],
    positions_a: np.ndarray,
    symbols_b: list[str],
    positions_b: np.ndarray,
) -> tuple[float, int]:
    """Return minimum heavy-atom RMSD over connectivity isomorphisms."""

    heavy_a = heavy_atom_indices(symbols_a)
    heavy_b = heavy_atom_indices(symbols_b)
    if sorted(symbols_a[index] for index in heavy_a) != sorted(
        symbols_b[index] for index in heavy_b
    ):
        raise ValueError("atom_composition_mismatch")
    matches_a = reference_to_geometry_matches(
        canonical_smiles, symbols_a, positions_a
    )
    matches_b = reference_to_geometry_matches(
        canonical_smiles, symbols_b, positions_b
    )
    if not matches_a or not matches_b:
        raise ValueError("connectivity_mapping_failed")

    coordinates_a = np.asarray(positions_a, dtype=float)[heavy_a]
    coordinates_b = np.asarray(positions_b, dtype=float)[heavy_b]
    reference_a = coordinates_a[list(matches_a[0])]
    best = min(
        compute_kabsch_rmsd(reference_a, coordinates_b[list(mapping)])
        for mapping in matches_b
    )
    if not np.isfinite(best):
        raise ValueError("connectivity_mapping_failed")
    return float(best), len(matches_b)
