"""Stable computational identity and shared-artifact path helpers.

The CSV row number is presentation order only.  Every active source first
passes through the same counterion-free computational-SMILES normalizer.  The
``m2`` contract normalizes explicit head hydrogens and local proton/resonance
spellings inside amidinium, guanidinium, and biguanidinium heads.  It never
moves a proton to or from an unrelated functional group.  The resulting
canonical isomeric SMILES is both the calculation input and the sole source of
``mol_id``.
"""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from pathlib import Path

from rdkit import Chem, rdBase


IDENTITY_VERSION = "m2"
IDENTITY_CONTRACT = "m2_local_cation_head_resonance_v2"
_ID_RE = re.compile(r"^m[1-9][0-9]*_[0-9a-f]{24}$")


def _bond_is_double(mol: Chem.Mol, first: int, second: int) -> bool:
    bond = mol.GetBondBetweenAtoms(first, second)
    return bool(bond and bond.GetBondType() == Chem.BondType.DOUBLE)


def _standard_inchi_key(mol: Chem.Mol) -> str:
    with rdBase.BlockLogs():
        return str(Chem.MolToInchiKey(mol) or "")


def _collapse_explicit_head_hydrogens(
    mol: Chem.Mol,
    head_atom_indices: set[int],
) -> Chem.Mol:
    """Convert explicit H atoms on the cation head to atom H counts."""
    editable = Chem.RWMol(mol)
    remove: list[int] = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 1 or atom.GetDegree() != 1:
            continue
        neighbor = atom.GetNeighbors()[0]
        if neighbor.GetIdx() not in head_atom_indices:
            continue
        target = editable.GetAtomWithIdx(neighbor.GetIdx())
        target.SetNumExplicitHs(target.GetNumExplicitHs() + 1)
        target.SetNoImplicit(True)
        target.UpdatePropertyCache(strict=False)
        remove.append(atom.GetIdx())
        for bond in neighbor.GetBonds():
            editable_bond = editable.GetBondWithIdx(bond.GetIdx())
            editable_bond.SetStereo(Chem.BondStereo.STEREONONE)
            editable_bond.SetBondDir(Chem.BondDir.NONE)
    for atom_index in sorted(remove, reverse=True):
        editable.RemoveAtom(atom_index)
    if remove:
        with rdBase.BlockLogs():
            Chem.SanitizeMol(editable)
    return editable.GetMol()


def _move_local_head_proton(
    mol: Chem.Mol,
    donor_index: int,
    acceptor_index: int,
) -> Chem.Mol:
    editable = Chem.RWMol(mol)
    donor = editable.GetAtomWithIdx(donor_index)
    acceptor = editable.GetAtomWithIdx(acceptor_index)
    donor_h = int(donor.GetTotalNumHs())
    acceptor_h = int(acceptor.GetTotalNumHs())
    if donor.GetFormalCharge() != 1 or donor_h < 1:
        raise ValueError("Local head proton donor is not reversible")
    if acceptor.GetFormalCharge() != 0:
        raise ValueError("Local head proton acceptor is not neutral")
    donor.SetFormalCharge(0)
    donor.SetNumExplicitHs(donor_h - 1)
    donor.SetNoImplicit(True)
    donor.UpdatePropertyCache(strict=False)
    acceptor.SetFormalCharge(1)
    acceptor.SetNumExplicitHs(acceptor_h + 1)
    acceptor.SetNoImplicit(True)
    acceptor.UpdatePropertyCache(strict=False)
    with rdBase.BlockLogs():
        Chem.SanitizeMol(editable)
    return editable.GetMol()


def _move_local_head_resonance(
    mol: Chem.Mol,
    center_index: int,
    donor_index: int,
    acceptor_index: int,
) -> Chem.Mol:
    """Move one local C=N+ resonance bond without moving any proton."""
    editable = Chem.RWMol(mol)
    donor = editable.GetAtomWithIdx(donor_index)
    acceptor = editable.GetAtomWithIdx(acceptor_index)
    donor_bond = editable.GetBondBetweenAtoms(center_index, donor_index)
    acceptor_bond = editable.GetBondBetweenAtoms(center_index, acceptor_index)
    if (
        donor.GetAtomicNum() != 7
        or acceptor.GetAtomicNum() != 7
        or donor.GetFormalCharge() != 1
        or acceptor.GetFormalCharge() != 0
        or donor_bond is None
        or acceptor_bond is None
        or donor_bond.GetBondType() != Chem.BondType.DOUBLE
        or acceptor_bond.GetBondType() != Chem.BondType.SINGLE
    ):
        raise ValueError("Local head resonance move is not reversible")

    donor_h = int(donor.GetTotalNumHs())
    acceptor_h = int(acceptor.GetTotalNumHs())
    donor.SetFormalCharge(0)
    donor.SetNumExplicitHs(donor_h)
    donor.SetNoImplicit(True)
    acceptor.SetFormalCharge(1)
    acceptor.SetNumExplicitHs(acceptor_h)
    acceptor.SetNoImplicit(True)
    donor_bond.SetBondType(Chem.BondType.SINGLE)
    acceptor_bond.SetBondType(Chem.BondType.DOUBLE)
    for bond in (donor_bond, acceptor_bond):
        bond.SetStereo(Chem.BondStereo.STEREONONE)
        bond.SetBondDir(Chem.BondDir.NONE)
    donor.UpdatePropertyCache(strict=False)
    acceptor.UpdatePropertyCache(strict=False)
    with rdBase.BlockLogs():
        Chem.SanitizeMol(editable)
    return editable.GetMol()


def _move_local_neutral_head_tautomer(
    mol: Chem.Mol,
    center_index: int,
    donor_index: int,
    acceptor_index: int,
) -> Chem.Mol:
    """Move one proton/bond pair inside a neutral head-local amidine center."""
    editable = Chem.RWMol(mol)
    donor = editable.GetAtomWithIdx(donor_index)
    acceptor = editable.GetAtomWithIdx(acceptor_index)
    donor_bond = editable.GetBondBetweenAtoms(center_index, donor_index)
    acceptor_bond = editable.GetBondBetweenAtoms(center_index, acceptor_index)
    donor_h = int(donor.GetTotalNumHs())
    acceptor_h = int(acceptor.GetTotalNumHs())
    if (
        donor.GetAtomicNum() != 7
        or acceptor.GetAtomicNum() != 7
        or donor.GetFormalCharge() != 0
        or acceptor.GetFormalCharge() != 0
        or donor_h < 1
        or donor_bond is None
        or acceptor_bond is None
        or donor_bond.GetBondType() != Chem.BondType.SINGLE
        or acceptor_bond.GetBondType() != Chem.BondType.DOUBLE
    ):
        raise ValueError("Local neutral head tautomer move is not reversible")

    donor.SetNumExplicitHs(donor_h - 1)
    donor.SetNoImplicit(True)
    acceptor.SetNumExplicitHs(acceptor_h + 1)
    acceptor.SetNoImplicit(True)
    donor_bond.SetBondType(Chem.BondType.DOUBLE)
    acceptor_bond.SetBondType(Chem.BondType.SINGLE)
    for bond in (donor_bond, acceptor_bond):
        bond.SetStereo(Chem.BondStereo.STEREONONE)
        bond.SetBondDir(Chem.BondDir.NONE)
    donor.UpdatePropertyCache(strict=False)
    acceptor.UpdatePropertyCache(strict=False)
    with rdBase.BlockLogs():
        Chem.SanitizeMol(editable)
    return editable.GetMol()


def _normalize_positive_single_amidine(mol: Chem.Mol) -> Chem.Mol:
    """Move a proton from C-[NH3+] to the same center's neutral imine N."""
    local_head_atoms: set[int] = set()
    for donor in mol.GetAtoms():
        if donor.GetAtomicNum() != 7 or donor.GetFormalCharge() != 1:
            continue
        heavy_neighbors = [n for n in donor.GetNeighbors() if n.GetAtomicNum() > 1]
        if len(heavy_neighbors) != 1 or heavy_neighbors[0].GetAtomicNum() != 6:
            continue
        center = heavy_neighbors[0]
        nitrogen_neighbors = [
            neighbor for neighbor in center.GetNeighbors()
            if neighbor.GetAtomicNum() == 7
        ]
        if len(nitrogen_neighbors) >= 2 and any(
            neighbor.GetFormalCharge() == 0
            and _bond_is_double(mol, center.GetIdx(), neighbor.GetIdx())
            for neighbor in nitrogen_neighbors
        ):
            local_head_atoms.update({
                donor.GetIdx(), center.GetIdx(),
                *(neighbor.GetIdx() for neighbor in nitrogen_neighbors),
            })
    if local_head_atoms:
        collapsed = _collapse_explicit_head_hydrogens(mol, local_head_atoms)
        if collapsed.GetNumAtoms() != mol.GetNumAtoms():
            return _normalize_positive_single_amidine(collapsed)

    original_key = _standard_inchi_key(mol)
    candidates: list[Chem.Mol] = []
    for donor in mol.GetAtoms():
        if (
            donor.GetAtomicNum() != 7
            or donor.GetFormalCharge() != 1
            or donor.GetTotalNumHs() < 1
        ):
            continue
        heavy_neighbors = [n for n in donor.GetNeighbors() if n.GetAtomicNum() > 1]
        if len(heavy_neighbors) != 1 or heavy_neighbors[0].GetAtomicNum() != 6:
            continue
        center = heavy_neighbors[0]
        donor_bond = mol.GetBondBetweenAtoms(donor.GetIdx(), center.GetIdx())
        if donor_bond is None or donor_bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        nitrogen_neighbors = [
            neighbor for neighbor in center.GetNeighbors()
            if neighbor.GetAtomicNum() == 7
        ]
        if len(nitrogen_neighbors) < 2:
            continue
        for acceptor in nitrogen_neighbors:
            if (
                acceptor.GetFormalCharge() == 0
                and _bond_is_double(mol, center.GetIdx(), acceptor.GetIdx())
            ):
                try:
                    candidate = _move_local_head_proton(
                        mol, donor.GetIdx(), acceptor.GetIdx()
                    )
                    if original_key and _standard_inchi_key(candidate) == original_key:
                        candidates.append(candidate)
                except Exception:
                    pass
    if not candidates:
        return mol
    return min(
        candidates,
        key=lambda candidate: Chem.MolToSmiles(
            candidate, canonical=True, isomericSmiles=True
        ),
    )


def _normalize_local_cation_head(mol: Chem.Mol, head_type: int, cfg) -> Chem.Mol:
    from .smiles_utils import (
        classify_cationic_head_type,
        get_cationic_head_matches,
    )

    matches = get_cationic_head_matches(mol, cfg.HEAD_SMARTS, head_type)
    head_atoms = {index for match in matches for index in match}
    if not head_atoms:
        return mol
    mol = _collapse_explicit_head_hydrogens(mol, head_atoms)
    matches = get_cationic_head_matches(mol, cfg.HEAD_SMARTS, head_type)
    head_atoms = {index for match in matches for index in match}
    if not head_atoms:
        raise ValueError("Head normalization lost the supported cationic head")

    original_key = _standard_inchi_key(mol)
    from .charge_normalization import formal_net_charge

    def candidate_smiles(candidate: Chem.Mol) -> str:
        return Chem.MolToSmiles(
            candidate, canonical=True, isomericSmiles=True
        )

    def is_valid_candidate(candidate: Chem.Mol) -> bool:
        if original_key and _standard_inchi_key(candidate) != original_key:
            return False
        smiles_value = candidate_smiles(candidate)
        return (
            formal_net_charge(candidate) == 1
            and classify_cationic_head_type(
                smiles_value, cfg.HEAD_SMARTS, mol=candidate
            ) == head_type
        )

    # A one-step move is insufficient for biguanidinium: the positive double
    # bond may have to pass through the bridging nitrogen before both terminal
    # resonance forms can be compared. Enumerate the small local closure and
    # choose one deterministic representation below.
    first_smiles = candidate_smiles(mol)
    candidates: dict[str, Chem.Mol] = {first_smiles: mol}
    queue = [mol]
    while queue:
        current = queue.pop(0)
        current_matches = get_cationic_head_matches(
            current, cfg.HEAD_SMARTS, head_type
        )
        current_head = {
            index for match in current_matches for index in match
        }
        generated: list[Chem.Mol] = []
        for center_index in sorted(current_head):
            center = current.GetAtomWithIdx(center_index)
            if center.GetAtomicNum() != 6:
                continue
            nitrogen_neighbors = [
                neighbor.GetIdx()
                for neighbor in center.GetNeighbors()
                if neighbor.GetIdx() in current_head
                and neighbor.GetAtomicNum() == 7
            ]
            for donor_index in nitrogen_neighbors:
                donor = current.GetAtomWithIdx(donor_index)
                donor_bond = current.GetBondBetweenAtoms(
                    center_index, donor_index
                )
                if donor.GetFormalCharge() != 1 or donor_bond is None:
                    continue
                for acceptor_index in nitrogen_neighbors:
                    if acceptor_index == donor_index:
                        continue
                    acceptor = current.GetAtomWithIdx(acceptor_index)
                    acceptor_bond = current.GetBondBetweenAtoms(
                        center_index, acceptor_index
                    )
                    if acceptor.GetFormalCharge() != 0 or acceptor_bond is None:
                        continue
                    try:
                        if (
                            donor_bond.GetBondType() == Chem.BondType.SINGLE
                            and acceptor_bond.GetBondType() == Chem.BondType.DOUBLE
                        ):
                            generated.append(
                                _move_local_head_proton(
                                    current, donor_index, acceptor_index
                                )
                            )
                        elif (
                            donor_bond.GetBondType() == Chem.BondType.DOUBLE
                            and acceptor_bond.GetBondType() == Chem.BondType.SINGLE
                        ):
                            generated.append(
                                _move_local_head_resonance(
                                    current,
                                    center_index,
                                    donor_index,
                                    acceptor_index,
                                )
                            )
                    except Exception:
                        continue
            neutral_single = [
                index
                for index in nitrogen_neighbors
                if current.GetAtomWithIdx(index).GetFormalCharge() == 0
                and current.GetAtomWithIdx(index).GetTotalNumHs() > 0
                and current.GetBondBetweenAtoms(
                    center_index, index
                ).GetBondType() == Chem.BondType.SINGLE
            ]
            neutral_double = [
                index
                for index in nitrogen_neighbors
                if current.GetAtomWithIdx(index).GetFormalCharge() == 0
                and current.GetBondBetweenAtoms(
                    center_index, index
                ).GetBondType() == Chem.BondType.DOUBLE
            ]
            for donor_index in neutral_single:
                for acceptor_index in neutral_double:
                    try:
                        generated.append(
                            _move_local_neutral_head_tautomer(
                                current,
                                center_index,
                                donor_index,
                                acceptor_index,
                            )
                        )
                    except Exception:
                        continue
        for candidate in generated:
            if not is_valid_candidate(candidate):
                continue
            smiles_value = candidate_smiles(candidate)
            if smiles_value in candidates:
                continue
            candidates[smiles_value] = candidate
            queue.append(candidate)
            if len(candidates) > 64:
                raise ValueError("Local head resonance enumeration exceeded 64 forms")

    def candidate_key(candidate: Chem.Mol) -> tuple:
        candidate_matches = get_cationic_head_matches(
            candidate, cfg.HEAD_SMARTS, head_type
        )
        candidate_head = {
            index for match in candidate_matches for index in match
        }
        positive_n = [
            candidate.GetAtomWithIdx(index)
            for index in candidate_head
            if candidate.GetAtomWithIdx(index).GetAtomicNum() == 7
            and candidate.GetAtomWithIdx(index).GetFormalCharge() == 1
        ]
        double_positive = sum(
            any(
                neighbor.GetIdx() in candidate_head
                and neighbor.GetAtomicNum() == 6
                and _bond_is_double(candidate, atom.GetIdx(), neighbor.GetIdx())
                for neighbor in atom.GetNeighbors()
            )
            for atom in positive_n
        )
        heavy_degree = sum(
            sum(neighbor.GetAtomicNum() > 1 for neighbor in atom.GetNeighbors())
            for atom in positive_n
        )
        neutral_double_heavy_degree = sum(
            sum(neighbor.GetAtomicNum() > 1 for neighbor in atom.GetNeighbors())
            for index in candidate_head
            for atom in [candidate.GetAtomWithIdx(index)]
            if atom.GetAtomicNum() == 7
            and atom.GetFormalCharge() == 0
            and any(
                neighbor.GetIdx() in candidate_head
                and neighbor.GetAtomicNum() == 6
                and _bond_is_double(candidate, atom.GetIdx(), neighbor.GetIdx())
                for neighbor in atom.GetNeighbors()
            )
        )
        smiles_value = Chem.MolToSmiles(
            candidate, canonical=True, isomericSmiles=True
        )
        return (
            -double_positive,
            heavy_degree,
            neutral_double_heavy_degree,
            smiles_value,
        )

    return min(candidates.values(), key=candidate_key)


@lru_cache(maxsize=100_000)
def canonical_identity_smiles(smiles: str) -> str:
    """Return the only canonical SMILES accepted by active project state.

    Detached salts are removed by the ingestion validator before this function
    is called.  Neutral precursors, head1 cations, and unsupported structures
    are only RDKit-canonicalized; they are not silently protonated here.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("SMILES is empty")
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles[:120]}")
    mol = _normalize_positive_single_amidine(mol)
    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)

    # Lazy imports avoid making the low-level identity module part of the
    # configuration import cycle.
    from ..config import Config
    from .charge_normalization import formal_net_charge
    from .smiles_utils import classify_cationic_head_type

    cfg = Config()
    head_type = classify_cationic_head_type(canonical, cfg.HEAD_SMARTS, mol=mol)
    # Permanent ammonium, iminium, and aromatic-N head1 structures are already
    # representation-stable in RDKit.  Only heads 2-4 enter the narrow local
    # proton/resonance normalizer.
    if formal_net_charge(mol) != 1 or head_type not in (2, 3, 4):
        return canonical

    standardized = _normalize_local_cation_head(mol, int(head_type), cfg)
    standardized_smiles = Chem.MolToSmiles(standardized, canonical=True, isomericSmiles=True)
    standardized_head = classify_cationic_head_type(
        standardized_smiles, cfg.HEAD_SMARTS, mol=standardized
    )
    if formal_net_charge(standardized) != 1 or standardized_head != head_type:
        raise ValueError(
            "Local head normalization changed the supported cationic head "
            f"({head_type} -> {standardized_head})"
        )
    return standardized_smiles


def molecule_id(smiles: str, version: str = IDENTITY_VERSION) -> str:
    """Return a deterministic ID for an exact canonical molecular structure."""
    canonical = canonical_identity_smiles(smiles)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]
    return f"{version}_{digest}"


def is_molecule_id(value: object) -> bool:
    return (
        isinstance(value, str)
        and _ID_RE.fullmatch(value) is not None
        and value.startswith(f"{IDENTITY_VERSION}_")
    )


def entry_molecule_id(smiles: str, entry: dict | None = None) -> str:
    """Return a valid stored identity or derive it from the record SMILES.

    Integrity tools also inspect metadata-only records that may not repeat the
    primary-key field in their payload. The canonical SMILES remains the source
    of truth; normal shared-cache rows already contain the same stable ID.
    """
    stored = entry.get("mol_id") if isinstance(entry, dict) else None
    return str(stored) if is_molecule_id(stored) else molecule_id(smiles)


def xtb_output_dir(root: str | Path, mol_id: str) -> Path:
    if not is_molecule_id(mol_id):
        raise ValueError(f"Invalid mol_id: {mol_id!r}")
    return Path(root) / mol_id


def structure_path(root: str | Path, mol_id: str) -> Path:
    if not is_molecule_id(mol_id):
        raise ValueError(f"Invalid mol_id: {mol_id!r}")
    return Path(root) / f"{mol_id}_xtb.xyz"
