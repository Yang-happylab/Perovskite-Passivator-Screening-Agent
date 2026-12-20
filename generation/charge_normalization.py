"""Charge-state validation and conservative reversal of added protonation.

The library is computed as a charge=+1 pool.  Some historical download paths
changed a matched neutral atom to formal charge +1 even when the molecule
already contained a permanent cation.  The helpers here detect that specific
transformation without modifying the heavy-atom graph.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

from rdkit import Chem, rdBase

from .smiles_utils import (
    classify_cationic_head_type,
    get_cationic_head_matches,
    is_mono_salt,
    parse_smiles_quiet,
)


def formal_net_charge(mol: Chem.Mol) -> int:
    return int(sum(atom.GetFormalCharge() for atom in mol.GetAtoms()))


def has_preexisting_cationic_center(mol: Chem.Mol) -> bool:
    """Return True for positive centers other than local resonance pairs.

    A positive atom directly bonded to a negative atom is treated as a local
    charge-separated representation, such as a nitro group.  Permanent
    ammonium, pyridinium and sulfonium centers are retained as cationic.
    """

    for atom in mol.GetAtoms():
        if atom.GetFormalCharge() <= 0:
            continue
        if any(neighbor.GetFormalCharge() < 0 for neighbor in atom.GetNeighbors()):
            continue
        return True
    return False


def is_charge_one_candidate(mol: Chem.Mol) -> bool:
    return formal_net_charge(mol) == 1


def _reverse_one_formal_protonation(mol: Chem.Mol, atom_indices: tuple[int, ...]) -> Chem.Mol:
    """Invert the historical SetFormalCharge(+1) transformation."""

    editable = Chem.RWMol(mol)
    for atom_idx in atom_indices:
        atom = editable.GetAtomWithIdx(atom_idx)
        atom.SetFormalCharge(atom.GetFormalCharge() - 1)
        if atom.GetNumExplicitHs() > 0:
            atom.SetNumExplicitHs(atom.GetNumExplicitHs() - 1)
        atom.SetNoImplicit(False)
        atom.UpdatePropertyCache(strict=False)
    with rdBase.BlockLogs():
        Chem.SanitizeMol(editable)
    return editable.GetMol()


def _is_local_resonance_positive(atom: Chem.Atom) -> bool:
    return any(neighbor.GetFormalCharge() < 0 for neighbor in atom.GetNeighbors())


def _reversible_positive_atoms(mol: Chem.Mol) -> list[int]:
    """Return positive atoms that can lose one explicit/implicit proton."""

    result = []
    for atom in mol.GetAtoms():
        if atom.GetFormalCharge() <= 0 or atom.GetTotalNumHs() <= 0:
            continue
        if _is_local_resonance_positive(atom):
            continue
        try:
            _reverse_one_formal_protonation(mol, (atom.GetIdx(),))
        except Exception:
            continue
        result.append(atom.GetIdx())
    return result


def _positive_center_atoms(mol: Chem.Mol) -> set[int]:
    return {
        atom.GetIdx()
        for atom in mol.GetAtoms()
        if atom.GetFormalCharge() > 0 and not _is_local_resonance_positive(atom)
    }


def _is_local_resonance_negative(atom: Chem.Atom) -> bool:
    return any(neighbor.GetFormalCharge() > 0 for neighbor in atom.GetNeighbors())


def _bond_is_double(mol: Chem.Mol, first: int, second: int) -> bool:
    bond = mol.GetBondBetweenAtoms(first, second)
    return bool(bond and bond.GetBondType() == Chem.BondType.DOUBLE)


def _positive_center_preserve_priority(mol: Chem.Mol, atom_idx: int) -> int:
    """Higher score means this reversible protonated center should be kept."""

    atom = mol.GetAtomWithIdx(atom_idx)
    if atom.GetAtomicNum() == 7:
        if any(
            neighbor.GetAtomicNum() == 6
            and _bond_is_double(mol, atom_idx, neighbor.GetIdx())
            for neighbor in atom.GetNeighbors()
        ):
            return 40
        if atom.GetIsAromatic():
            return 10
    return 20


def _supported_anion_rule(mol: Chem.Mol, atom: Chem.Atom) -> str:
    """Return a conservative protonation rule for a nonlocal anion site."""
    if atom.GetFormalCharge() != -1 or _is_local_resonance_negative(atom):
        return ""
    neighbors = list(atom.GetNeighbors())
    if atom.GetAtomicNum() == 7:
        for neighbor in neighbors:
            if neighbor.GetAtomicNum() != 16:
                continue
            double_oxygens = sum(
                other.GetAtomicNum() == 8
                and _bond_is_double(mol, neighbor.GetIdx(), other.GetIdx())
                for other in neighbor.GetNeighbors()
            )
            if double_oxygens >= 2:
                return "sulfonamide_N_minus"
        return ""
    if atom.GetAtomicNum() != 8:
        return ""
    if any(neighbor.GetAtomicNum() in {5, 14} for neighbor in neighbors):
        return ""
    for neighbor in neighbors:
        if neighbor.GetAtomicNum() == 6 and any(
            other.GetAtomicNum() == 8
            and other.GetFormalCharge() == 0
            and _bond_is_double(mol, neighbor.GetIdx(), other.GetIdx())
            for other in neighbor.GetNeighbors()
        ):
            return "carboxylate_O_minus"
    for neighbor in neighbors:
        if neighbor.GetAtomicNum() == 16:
            return "sulfonate_or_sulfate_O_minus"
        if neighbor.GetAtomicNum() == 15:
            return "phosphate_or_phosphonate_O_minus"
        if neighbor.GetAtomicNum() == 6:
            return "phenoxide_or_alkoxide_O_minus"
    return ""


def _protonate_anion_atoms(
    mol: Chem.Mol,
    atom_indices: tuple[int, ...],
) -> Chem.Mol:
    editable = Chem.RWMol(mol)
    for atom_idx in atom_indices:
        atom = editable.GetAtomWithIdx(atom_idx)
        atom.SetFormalCharge(atom.GetFormalCharge() + 1)
        atom.SetNumExplicitHs(atom.GetNumExplicitHs() + 1)
        atom.SetNoImplicit(True)
        atom.UpdatePropertyCache(strict=False)
    with rdBase.BlockLogs():
        Chem.SanitizeMol(editable)
    return editable.GetMol()


def preview_zwitterion_protonation(
    smiles: str,
    target_charge: int = 1,
) -> dict:
    """Conservatively protonate supported nonlocal anions to one target charge.

    This preview is used only by the maintained ingestion validator. It accepts
    a unique operation: every formal negative atom must be a supported
    carboxylate/phenoxide-like O-, aromatic [n-], imine [N-], or the existing
    supported sulfonamide N- case. Local N-oxide O- is deliberately excluded.
    """

    mol = parse_smiles_quiet(smiles)
    if mol is None:
        return {"status": "error", "reason": "invalid SMILES"}
    original_charge = formal_net_charge(mol)
    rules: list[tuple[int, str]] = []
    for atom in mol.GetAtoms():
        if atom.GetFormalCharge() != -1:
            continue
        rule = _supported_anion_rule(mol, atom)
        if not rule and atom.GetAtomicNum() == 7:
            if atom.GetIsAromatic():
                rule = "aromatic_N_minus"
            elif any(
                neighbor.GetAtomicNum() == 6
                and _bond_is_double(mol, atom.GetIdx(), neighbor.GetIdx())
                for neighbor in atom.GetNeighbors()
            ):
                rule = "imine_N_minus"
        if not rule:
            return {
                "status": "error",
                "original_charge": original_charge,
                "reason": f"unsupported anion atom at index {atom.GetIdx()}",
            }
        rules.append((atom.GetIdx(), rule))
    if not rules:
        return {
            "status": "error",
            "original_charge": original_charge,
            "reason": "no supported anion site can be protonated",
        }
    if original_charge + len(rules) != target_charge:
        return {
            "status": "error",
            "original_charge": original_charge,
            "reason": "supported anion count does not reach target charge",
        }
    try:
        repaired = _protonate_anion_atoms(mol, tuple(index for index, _ in rules))
    except Exception as exc:
        return {
            "status": "error",
            "original_charge": original_charge,
            "reason": f"anion protonation failed: {exc}",
        }
    repaired_charge = formal_net_charge(repaired)
    if repaired_charge != target_charge:
        return {
            "status": "error",
            "original_charge": original_charge,
            "repaired_charge": repaired_charge,
            "reason": "repaired charge does not match target",
        }
    return {
        "status": "ok",
        "original_charge": original_charge,
        "repaired_charge": repaired_charge,
        "n_sites_changed": len(rules),
        "matched_rule": ",".join(rule for _, rule in rules),
        "repaired_smiles": Chem.MolToSmiles(repaired, isomericSmiles=True),
    }


def _relocate_one_guanidinium_proton(
    mol: Chem.Mol,
    donor_idx: int,
    acceptor_idx: int,
) -> Chem.Mol:
    """Move one proton from a terminal ammonium N to the imine N."""

    editable = Chem.RWMol(mol)
    donor = editable.GetAtomWithIdx(donor_idx)
    acceptor = editable.GetAtomWithIdx(acceptor_idx)
    donor_h = int(donor.GetTotalNumHs())
    acceptor_h = int(acceptor.GetTotalNumHs())
    if donor.GetFormalCharge() != 1 or donor_h < 1:
        raise ValueError("guanidinium proton donor is not reversible")
    if acceptor.GetFormalCharge() != 0:
        raise ValueError("guanidinium imine acceptor is already charged")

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


def _add_one_formal_proton(mol: Chem.Mol, atom_idx: int) -> Chem.Mol:
    """Add one explicit proton and one positive formal charge to an atom."""

    editable = Chem.RWMol(mol)
    atom = editable.GetAtomWithIdx(atom_idx)
    if atom.GetFormalCharge() != 0:
        raise ValueError("proton acceptor must be neutral")
    target_h = int(atom.GetTotalNumHs()) + 1
    atom.SetFormalCharge(1)
    atom.SetNumExplicitHs(target_h)
    atom.SetNoImplicit(True)
    atom.UpdatePropertyCache(strict=False)
    with rdBase.BlockLogs():
        Chem.SanitizeMol(editable)
    return editable.GetMol()


def analyze_head_priority_proton_transfer(
    smiles: str,
    head_smarts: dict[int, str],
    neutral_smarts: dict[int, str],
) -> dict[str, Any]:
    """Move a proton from a lower-priority head to a unique higher head.

    Reversible-head priority is head4 > head3 > head2 > head1. The current
    positive center must be reversibly protonated. After deprotonation, only
    matches of the highest neutral head present are considered. The acceptor
    is the neutral nitrogen already double-bonded to the head carbon.
    """

    mol = parse_smiles_quiet(smiles)
    if mol is None:
        return {"status": "invalid_smiles", "reason": "RDKit cannot parse SMILES"}
    net_charge = formal_net_charge(mol)
    if net_charge != 1:
        return {
            "status": "not_applicable",
            "net_charge": net_charge,
            "reason": "head-priority transfer requires net charge +1",
        }
    current_head = classify_cationic_head_type(smiles, head_smarts, mol=mol)
    if current_head is None or current_head >= 4:
        return {
            "status": "not_applicable",
            "net_charge": net_charge,
            "current_head_type": current_head,
            "reason": "no higher-priority head can replace the current head",
        }

    positive_centers = _positive_center_atoms(mol)
    reversible_atoms = set(_reversible_positive_atoms(mol))
    current_positive = {
        idx
        for match in get_cationic_head_matches(mol, head_smarts, current_head)
        for idx in match
        if idx in positive_centers
    }
    donors = sorted(current_positive & reversible_atoms)
    if not donors:
        return {
            "status": "not_applicable",
            "net_charge": net_charge,
            "current_head_type": current_head,
            "reason": "current positive head is not reversibly protonated",
        }

    candidates: dict[str, dict[str, Any]] = {}
    highest_target = 0
    for donor_idx in donors:
        try:
            neutral = _reverse_one_formal_protonation(mol, (donor_idx,))
        except Exception:
            continue
        if formal_net_charge(neutral) != 0:
            continue

        target_matches: list[tuple[int, tuple[int, ...]]] = []
        for target_head in range(4, current_head, -1):
            pattern = Chem.MolFromSmarts(neutral_smarts.get(target_head, ""))
            if pattern is None:
                continue
            matches = neutral.GetSubstructMatches(pattern, uniquify=True)
            if matches:
                target_matches = [
                    (target_head, tuple(match)) for match in matches
                ]
                highest_target = max(highest_target, target_head)
                break
        for target_head, match in target_matches:
            match_set = set(match)
            acceptors = set()
            for atom_idx in match:
                atom = neutral.GetAtomWithIdx(atom_idx)
                if (
                    atom.GetAtomicNum() != 7
                    or atom.GetFormalCharge() != 0
                    or atom.GetIsAromatic()
                ):
                    continue
                for neighbor in atom.GetNeighbors():
                    if (
                        neighbor.GetIdx() in match_set
                        and neighbor.GetAtomicNum() == 6
                        and _bond_is_double(
                            neutral, atom.GetIdx(), neighbor.GetIdx()
                        )
                    ):
                        acceptors.add(atom.GetIdx())
            for acceptor_idx in sorted(acceptors):
                try:
                    repaired = _add_one_formal_proton(neutral, acceptor_idx)
                except Exception:
                    continue
                repaired_smiles = Chem.MolToSmiles(repaired, canonical=True)
                repaired_head = classify_cationic_head_type(
                    repaired_smiles, head_smarts, mol=repaired
                )
                if (
                    formal_net_charge(repaired) != 1
                    or repaired_head != target_head
                    or repaired_head <= current_head
                    or not is_mono_salt(
                        repaired_smiles, head_smarts, max_n_plus=1
                    )
                ):
                    continue
                candidates[repaired_smiles] = {
                    "corrected_smiles": repaired_smiles,
                    "corrected_head_type": repaired_head,
                    "original_head_type": current_head,
                    "deprotonated_atom_index": donor_idx,
                    "protonated_atom_index": acceptor_idx,
                }

    candidate_rows = [
        row
        for key, row in sorted(candidates.items())
        if row["corrected_head_type"] == highest_target
    ]
    common = {
        "net_charge": net_charge,
        "current_head_type": current_head,
        "target_head_type": highest_target or None,
        "candidates": candidate_rows,
    }
    if not candidate_rows:
        return {
            **common,
            "status": "not_applicable",
            "reason": "no supported higher-priority neutral head was found",
        }
    if len(candidate_rows) > 1:
        return {
            **common,
            "status": "ambiguous",
            "reason": (
                f"{len(candidate_rows)} higher-priority proton-transfer "
                "products are possible"
            ),
        }
    return {
        **common,
        **candidate_rows[0],
        "status": "repairable",
        "reason": (
            f"unique proton transfer raises head priority from "
            f"{current_head} to {candidate_rows[0]['corrected_head_type']}"
        ),
    }


def analyze_misprotonated_guanidinium(
    smiles: str,
    head_smarts: dict[int, str],
) -> dict[str, Any]:
    """Detect and repair ``N=C(N)[NH3+]``-type guanidinium tautomers.

    The accepted malformed center is deliberately narrow: a carbon bonded to
    exactly three nitrogens, with one neutral imine N and one terminal,
    single-bonded [NH3+]. One proton is moved from [NH3+] to the imine N
    without changing the heavy-atom graph or net charge.
    """

    mol = parse_smiles_quiet(smiles)
    if mol is None:
        return {"status": "invalid_smiles", "reason": "RDKit cannot parse SMILES"}
    net_charge = formal_net_charge(mol)
    if net_charge != 1:
        return {
            "status": "not_applicable",
            "net_charge": net_charge,
            "reason": "guanidinium proton relocation requires net charge +1",
        }

    sites: list[tuple[int, int, int]] = []
    for center in mol.GetAtoms():
        if (
            center.GetAtomicNum() != 6
            or center.GetFormalCharge() != 0
            or center.GetDegree() != 3
        ):
            continue
        neighbors = list(center.GetNeighbors())
        if any(atom.GetAtomicNum() != 7 for atom in neighbors):
            continue
        has_heavy_substituent = any(
            any(
                other.GetIdx() != center.GetIdx()
                and other.GetAtomicNum() > 1
                for other in atom.GetNeighbors()
            )
            for atom in neighbors
        )
        if not has_heavy_substituent:
            continue

        double_neutral = []
        terminal_ammonium = []
        neutral_single = []
        for atom in neighbors:
            bond = mol.GetBondBetweenAtoms(center.GetIdx(), atom.GetIdx())
            if bond is None:
                continue
            if (
                bond.GetBondType() == Chem.BondType.DOUBLE
                and atom.GetFormalCharge() == 0
                and not atom.GetIsAromatic()
            ):
                double_neutral.append(atom.GetIdx())
            elif (
                bond.GetBondType() == Chem.BondType.SINGLE
                and atom.GetFormalCharge() == 1
                and atom.GetDegree() == 1
                and atom.GetTotalNumHs() == 3
            ):
                terminal_ammonium.append(atom.GetIdx())
            elif (
                bond.GetBondType() == Chem.BondType.SINGLE
                and atom.GetFormalCharge() == 0
            ):
                neutral_single.append(atom.GetIdx())
        if (
            len(double_neutral) == 1
            and len(terminal_ammonium) == 1
            and len(neutral_single) == 1
        ):
            sites.append(
                (
                    center.GetIdx(),
                    terminal_ammonium[0],
                    double_neutral[0],
                )
            )

    if not sites:
        return {
            "status": "not_applicable",
            "net_charge": net_charge,
            "reason": (
                "no substituted N=C(N)[NH3+] guanidinium center was found"
            ),
        }

    candidates: dict[str, dict[str, Any]] = {}
    for center_idx, donor_idx, acceptor_idx in sites:
        try:
            repaired = _relocate_one_guanidinium_proton(
                mol, donor_idx, acceptor_idx
            )
        except Exception:
            continue
        repaired_smiles = Chem.MolToSmiles(repaired, canonical=True)
        repaired_head = classify_cationic_head_type(
            repaired_smiles, head_smarts, mol=repaired
        )
        if (
            formal_net_charge(repaired) != 1
            or repaired_head not in {3, 4}
            or not is_mono_salt(repaired_smiles, head_smarts, max_n_plus=1)
        ):
            continue
        candidates[repaired_smiles] = {
            "corrected_smiles": repaired_smiles,
            "corrected_head_type": repaired_head,
            "center_atom_index": center_idx,
            "deprotonated_atom_index": donor_idx,
            "protonated_atom_index": acceptor_idx,
        }

    candidate_rows = [candidates[key] for key in sorted(candidates)]
    if len(candidate_rows) != 1:
        return {
            "status": "ambiguous",
            "net_charge": net_charge,
            "candidate_count": len(candidate_rows),
            "candidates": candidate_rows,
            "reason": (
                "guanidinium proton relocation did not produce exactly one "
                "supported mono-cation"
            ),
        }
    return {
        **candidate_rows[0],
        "status": "repairable",
        "net_charge": net_charge,
        "reason": (
            "unique N=C(N)[NH3+] center was normalized by moving one proton "
            "to the double-bonded nitrogen"
        ),
    }


def analyze_internal_proton_transfer(
    smiles: str,
    head_smarts: dict[int, str],
) -> dict[str, Any]:
    """Normalize supported internal salts to one preferred head1 cation.

    A permanent head1 is always retained. If every positive center is
    reversible and the net charge is already +1, exactly one supported head1
    may instead be retained according to the existing preservation priority
    (iminium > aliphatic ammonium > aromatic [nH+]). Every other reversible
    positive center is deprotonated and every supported nonlocal -1 site is
    protonated. Equal donor/anion counts describe a direct internal transfer;
    unequal counts are a broader mixed-salt proton-state normalization.
    """
    mol = parse_smiles_quiet(smiles)
    if mol is None:
        return {"status": "invalid_smiles", "reason": "RDKit cannot parse SMILES"}
    net_charge = formal_net_charge(mol)

    positive_centers = _positive_center_atoms(mol)
    reversible_atoms = set(_reversible_positive_atoms(mol))
    permanent_atoms = positive_centers - reversible_atoms
    head1_positive = {
        idx
        for match in get_cationic_head_matches(mol, head_smarts, 1)
        for idx in match
        if idx in positive_centers
    }
    if len(permanent_atoms) > 1:
        return {
            "status": "permanent_multication",
            "net_charge": net_charge,
            "permanent_positive_indices": sorted(permanent_atoms),
            "reason": "more than one irreversible positive center is present",
        }
    if permanent_atoms and not permanent_atoms <= head1_positive:
        return {
            "status": "not_applicable",
            "net_charge": net_charge,
            "permanent_positive_indices": sorted(permanent_atoms),
            "reason": "the irreversible positive center is not a supported head1",
        }
    if not reversible_atoms:
        return {
            "status": "not_applicable",
            "net_charge": net_charge,
            "reason": "no reversible protonated positive center is present",
        }

    negative_atoms = {
        atom.GetIdx()
        for atom in mol.GetAtoms()
        if atom.GetFormalCharge() < 0 and not _is_local_resonance_negative(atom)
    }
    anion_rules = {
        idx: _supported_anion_rule(mol, mol.GetAtomWithIdx(idx))
        for idx in negative_atoms
    }
    supported_anions = {idx for idx, rule in anion_rules.items() if rule}
    if supported_anions != negative_atoms:
        return {
            "status": "ambiguous",
            "net_charge": net_charge,
            "reversible_atom_indices": sorted(reversible_atoms),
            "anion_atom_indices": sorted(negative_atoms),
            "reason": "one or more nonlocal anion sites are not safe to protonate",
        }
    if not supported_anions:
        return {
            "status": "not_applicable",
            "net_charge": net_charge,
            "reversible_atom_indices": sorted(reversible_atoms),
            "anion_atom_indices": sorted(supported_anions),
            "reason": "no supported nonlocal anion site is present",
        }
    edit_plans: list[dict[str, Any]] = []
    normalization_mode = ""
    if permanent_atoms:
        predicted_charge = (
            net_charge - len(reversible_atoms) + len(supported_anions)
        )
        if predicted_charge != 1:
            return {
                "status": "ambiguous",
                "net_charge": net_charge,
                "predicted_charge": predicted_charge,
                "reversible_atom_indices": sorted(reversible_atoms),
                "anion_atom_indices": sorted(supported_anions),
                "reason": (
                    "normalizing all reversible donors and supported anions "
                    "does not produce formal net charge +1"
                ),
            }
        edit_plans.append({
            "deprotonated": tuple(sorted(reversible_atoms)),
            "preserved": tuple(sorted(permanent_atoms)),
            "preserved_priority": None,
        })
        normalization_mode = (
            "internal_transfer"
            if len(reversible_atoms) == len(supported_anions)
            else "mixed_charge_normalization"
        )
    else:
        if (
            net_charge != 1
            or len(reversible_atoms) < 2
            or len(reversible_atoms) != len(supported_anions) + 1
        ):
            return {
                "status": "not_applicable",
                "net_charge": net_charge,
                "reversible_atom_indices": sorted(reversible_atoms),
                "anion_atom_indices": sorted(supported_anions),
                "reason": (
                    "without a permanent cation, a charge=+1 internal salt "
                    "must leave exactly one reversible positive center"
                ),
            }
        preservable = sorted(reversible_atoms & head1_positive)
        if not preservable:
            return {
                "status": "not_applicable",
                "net_charge": net_charge,
                "reversible_atom_indices": sorted(reversible_atoms),
                "reason": "no reversible supported head1 center can be retained",
            }
        priorities = {
            idx: _positive_center_preserve_priority(mol, idx)
            for idx in preservable
        }
        best_priority = max(priorities.values())
        for preserved_idx in preservable:
            if priorities[preserved_idx] != best_priority:
                continue
            edit_plans.append({
                "deprotonated": tuple(sorted(
                    reversible_atoms - {preserved_idx}
                )),
                "preserved": (preserved_idx,),
                "preserved_priority": best_priority,
            })
        normalization_mode = "internal_transfer"

    candidates: dict[str, dict[str, Any]] = {}
    failures: list[str] = []
    for plan in edit_plans:
        try:
            repaired = _reverse_one_formal_protonation(
                mol, plan["deprotonated"]
            )
            repaired = _protonate_anion_atoms(
                repaired, tuple(sorted(supported_anions))
            )
        except Exception as exc:
            failures.append(f"{type(exc).__name__}:{exc}")
            continue
        repaired_smiles = Chem.MolToSmiles(repaired, canonical=True)
        repaired_head = classify_cationic_head_type(
            repaired_smiles, head_smarts, mol=repaired
        )
        if (
            formal_net_charge(repaired) != 1
            or repaired_head != 1
            or not is_mono_salt(repaired_smiles, head_smarts, max_n_plus=1)
        ):
            failures.append("candidate_is_not_a_supported_head1_mono_cation")
            continue
        candidates[repaired_smiles] = {
            "corrected_smiles": repaired_smiles,
            "corrected_head_type": 1,
            "preserved_positive_indices": list(plan["preserved"]),
            "preserved_positive_priority": plan["preserved_priority"],
            "deprotonated_atom_indices": list(plan["deprotonated"]),
        }

    candidate_rows = [candidates[key] for key in sorted(candidates)]
    common = {
        "net_charge": net_charge,
        "normalization_mode": normalization_mode,
        "permanent_positive_indices": sorted(permanent_atoms),
        "reversible_atom_indices": sorted(reversible_atoms),
        "protonated_atom_indices": sorted(supported_anions),
        "anion_rules": [anion_rules[idx] for idx in sorted(supported_anions)],
        "candidates": candidate_rows,
    }
    if not candidate_rows:
        return {
            **common,
            "status": "ambiguous",
            "failures": failures,
            "reason": "no priority-preserving transfer produced a mono-cation",
        }
    if len(candidate_rows) > 1:
        return {
            **common,
            "status": "ambiguous",
            "reason": (
                f"{len(candidate_rows)} equally preferred internal-transfer "
                "products are possible"
            ),
        }
    candidate = candidate_rows[0]
    return {
        **common,
        **candidate,
        "status": "repairable",
        "reason": (
            "unique priority-preserving proton-state normalization leaves "
            "one supported head1 cation"
        ),
    }


def analyze_spurious_protonation(
    smiles: str,
    expected_head_type: int | str,
    head_smarts: dict[int, str],
    neutral_smarts: dict[int, str],
) -> dict[str, Any]:
    """Resolve excess protonation while preserving irreversible positive centers.

    Status values:
      - not_overcharged: net charge is already <= +1
      - repairable: one unique inverse edit gives charge +1 and a valid head
      - ambiguous: multiple inverse structures are possible
      - permanent_multication: permanent positive centers prevent charge +1
      - unsupported_after_reversal: inverse edits lose the selected head
      - invalid_smiles / missing_cationic_head

    Irreversible positive centers take precedence over all protonated heads.
    With no irreversible center, priority is head4 > head3 > head2 > head1.
    Therefore amidinium/guanidinium protons are removed when needed to retain
    one permanent quaternary, iminium, or aromatic N+ center.
    """

    mol = parse_smiles_quiet(smiles)
    if mol is None:
        return {"status": "invalid_smiles", "reason": "RDKit cannot parse SMILES"}

    net_charge = formal_net_charge(mol)
    if net_charge <= 1:
        return {
            "status": "not_overcharged",
            "net_charge": net_charge,
            "reason": "net charge is not above +1",
        }

    try:
        expected = int(expected_head_type)
    except (TypeError, ValueError):
        expected = 0
    selected_head = classify_cationic_head_type(smiles, head_smarts, mol=mol)
    if selected_head is None:
        return {
            "status": "missing_cationic_head",
            "net_charge": net_charge,
            "expected_head_type": expected,
            "reason": "no supported cationic head is present",
        }

    positive_centers = _positive_center_atoms(mol)
    reversible_atoms = set(_reversible_positive_atoms(mol))
    permanent_atoms = positive_centers - reversible_atoms
    selected_matches = get_cationic_head_matches(mol, head_smarts, selected_head)
    selected_positive = {
        idx
        for match in selected_matches
        for idx in match
        if idx in positive_centers
    }

    # Permanent centers can never be removed and always outrank protonated
    # heads. More than one permanent center cannot be normalized to charge +1.
    if len(permanent_atoms) > 1:
        return {
            "status": "permanent_multication",
            "net_charge": net_charge,
            "expected_head_type": expected,
            "selected_head_type": selected_head,
            "positive_center_indices": sorted(positive_centers),
            "permanent_positive_indices": sorted(permanent_atoms),
            "reversible_atom_indices": sorted(reversible_atoms),
            "reason": "more than one irreversible positive center is present",
        }
    if permanent_atoms:
        preserve_choices: list[set[int]] = [set()]
    else:
        reversible_selected = sorted(selected_positive & reversible_atoms)
        if reversible_selected:
            priorities = {
                idx: _positive_center_preserve_priority(mol, idx)
                for idx in reversible_selected
            }
            best_priority = max(priorities.values())
            preserve_choices = [
                {idx} for idx in reversible_selected
                if priorities[idx] == best_priority
            ]
        else:
            preserve_choices = []
    if not preserve_choices:
        return {
            "status": "permanent_multication",
            "net_charge": net_charge,
            "expected_head_type": expected,
            "selected_head_type": selected_head,
            "positive_center_indices": sorted(positive_centers),
            "reason": "selected head has no preservable positive center",
        }

    edits_needed = net_charge - 1
    candidates: dict[str, dict[str, Any]] = {}
    for preserve in preserve_choices:
        removable = sorted(reversible_atoms - preserve)
        for atom_indices in combinations(removable, edits_needed):
            try:
                repaired = _reverse_one_formal_protonation(mol, atom_indices)
            except Exception:
                continue
            if formal_net_charge(repaired) != 1:
                continue
            repaired_smiles = Chem.MolToSmiles(repaired, canonical=True)
            repaired_head = classify_cationic_head_type(
                repaired_smiles, head_smarts, mol=repaired
            )
            if not permanent_atoms and repaired_head != selected_head:
                continue
            if not is_mono_salt(repaired_smiles, head_smarts, max_n_plus=1):
                continue
            candidates[repaired_smiles] = {
                "corrected_smiles": repaired_smiles,
                "corrected_head_type": repaired_head,
                "reversed_atom_indices": list(atom_indices),
                "preserved_positive_indices": sorted(permanent_atoms | preserve),
            }

    candidate_rows = [candidates[key] for key in sorted(candidates)]
    common = {
        "net_charge": net_charge,
        "expected_head_type": expected,
        "selected_head_type": selected_head,
        "positive_center_indices": sorted(positive_centers),
        "permanent_positive_indices": sorted(permanent_atoms),
        "reversible_atom_indices": sorted(reversible_atoms),
        "candidates": candidate_rows,
    }
    if not candidate_rows:
        return {
            **common,
            "status": "permanent_multication",
            "reason": (
                "charge=+1 cannot be reached while preserving irreversible "
                "positive centers and the applicable reversible-head priority"
            ),
        }
    if len(candidate_rows) > 1:
        return {
            **common,
            "status": "ambiguous",
            "reason": f"{len(candidate_rows)} charge=+1 inverse structures are possible",
        }

    candidate = candidate_rows[0]
    return {
        **common,
        **candidate,
        "status": "repairable",
        "reason": (
            "unique charge=+1 structure preserves "
            + (
                "the irreversible positive center"
                if permanent_atoms
                else f"priority head {selected_head}"
            )
        ),
    }
