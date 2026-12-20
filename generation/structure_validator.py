"""Centralised pre-computation molecule validation and normalization.

This module validates raw candidate SMILES before they enter conformer
generation and quantum computation.  It applies deterministic charge/head
rules and rejects structures that cannot become valid +1 mono-salt cations.

Future integration target: PubChem / ChemSpider / library rebuild pipelines.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from rdkit import Chem

from .charge_normalization import (
    analyze_spurious_protonation,
    formal_net_charge,
    preview_zwitterion_protonation,
)
from .molecule_identity import canonical_identity_smiles, molecule_id
from .smiles_utils import (
    classify_cationic_head_type,
    is_mono_salt,
    is_organic,
    parse_smiles_quiet,
    strip_counterions,
    validate_detached_counterions,
)

if TYPE_CHECKING:
    from ..config import Config


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass
class StructureValidationResult:
    status: str = ""
    raw_smiles: str = ""
    canonical_smiles: str = ""
    corrected_smiles: str = ""
    mol_id: str = ""
    head_type: int = 0
    rule: str = ""
    reason: str = ""

    def _as_dict(self) -> dict:
        return {
            "status": self.status,
            "raw_smiles": self.raw_smiles,
            "canonical_smiles": self.canonical_smiles,
            "corrected_smiles": self.corrected_smiles,
            "mol_id": self.mol_id,
            "head_type": self.head_type,
            "rule": self.rule,
            "reason": self.reason,
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _count_radical_electrons(smiles: str) -> int:
    # Invalid generated candidates are expected during library construction.
    # Record them through the structured validation audit rather than emitting
    # one opaque RDKit stderr line per rejected input.
    mol = parse_smiles_quiet(smiles)
    if mol is None:
        return -1
    return sum(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms())


def _count_isotope_atoms(mol: Chem.Mol | None) -> int:
    """Return atoms carrying an explicit isotope mass label."""

    if mol is None:
        return 0
    return sum(bool(atom.GetIsotope()) for atom in mol.GetAtoms())


def _nplus_heteroatom_head_reason(smiles: str) -> str | None:
    """Return a reason if the N+ centre is bonded to a heteroatom, not carbon.

    This catches structures like [NH3+]OCC(=O)O where the N+ is directly
    attached to oxygen and therefore does not match any supported head SMARTS.
    """
    mol = parse_smiles_quiet(smiles)
    if mol is None:
        return None
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 7 or atom.GetFormalCharge() != 1:
            continue
        neighbours = [n for n in atom.GetNeighbors() if n.GetAtomicNum() > 1]
        if not neighbours:
            continue
        if any(n.GetAtomicNum() != 6 for n in neighbours):
            het = sorted({n.GetSymbol() for n in neighbours if n.GetAtomicNum() != 6})
            het_str = ",".join(het)
            return (
                f"N+ is directly bonded to non-carbon heteroatom(s) [{het_str}]; "
                "not a valid cationic head type"
            )
        if all(n.GetAtomicNum() == 6 for n in neighbours):
            continue
    return None


def _try_accept(smiles: str, cfg: Config) -> StructureValidationResult | None:
    if not is_mono_salt(smiles, cfg.HEAD_SMARTS):
        return None
    head_type = classify_cationic_head_type(smiles, cfg.HEAD_SMARTS)
    if head_type is None:
        return None
    return StructureValidationResult(
        status="accepted",
        raw_smiles="",
        canonical_smiles=smiles,
        corrected_smiles="",
        mol_id=molecule_id(smiles),
        head_type=head_type,
        rule="valid_mono_salt",
        reason=f"Valid head{head_type} mono-salt cation",
    )


def _try_zwitterion_protonation(
    smiles: str, cfg: Config
) -> StructureValidationResult | None:
    zw = preview_zwitterion_protonation(smiles, target_charge=1)
    if zw.get("status") != "ok":
        return None
    repaired = zw.get("repaired_smiles", "")
    if (not repaired) or repaired == smiles:
        return None
    if not parse_smiles_quiet(repaired):
        return None
    repaired_canon = canonical_identity_smiles(repaired)
    if repaired_canon == smiles:
        return None
    accepted = _try_accept(repaired_canon, cfg)
    if accepted is None:
        if not is_mono_salt(repaired_canon, cfg.HEAD_SMARTS):
            reason = _nplus_heteroatom_head_reason(repaired_canon)
            if reason is not None:
                return StructureValidationResult(
                    status="rejected",
                    raw_smiles=smiles,
                    canonical_smiles=smiles,
                    corrected_smiles=repaired_canon,
                    mol_id="",
                    head_type=0,
                    rule="invalid_nplus_heteroatom_head",
                    reason=reason,
                )
        return None
    accepted.corrected_smiles = accepted.canonical_smiles
    accepted.canonical_smiles = smiles
    accepted.raw_smiles = smiles
    accepted.rule = zw.get("matched_rule", "zwitterion_protonation")
    accepted.reason = (
        f"Protonated {zw.get('n_sites_changed', 0)} anion site(s) "
        f"({zw.get('matched_rule', '')}); now valid head{accepted.head_type} "
        "mono-salt"
    )
    accepted.status = "repaired"
    return accepted


def _try_spurious_protonation_removal(
    smiles: str, cfg: Config
) -> StructureValidationResult | None:
    mol = parse_smiles_quiet(smiles)
    if mol is None:
        return None
    if formal_net_charge(mol) <= 1:
        return None
    head_type_pre = classify_cationic_head_type(smiles, cfg.HEAD_SMARTS)
    result = analyze_spurious_protonation(
        smiles,
        expected_head_type=head_type_pre or 0,
        head_smarts=cfg.HEAD_SMARTS,
        neutral_smarts={},
    )
    if result.get("status") != "repairable":
        return None
    corrected = result.get("corrected_smiles", "")
    if not corrected:
        return None
    corrected_canon = canonical_identity_smiles(corrected)
    accepted = _try_accept(corrected_canon, cfg)
    if accepted is None:
        return None
    accepted.corrected_smiles = accepted.canonical_smiles
    accepted.canonical_smiles = smiles
    accepted.raw_smiles = smiles
    accepted.rule = "remove_spurious_protonation"
    accepted.reason = (
        "Removed excess protonation from over-charged structure; "
        f"now valid head{accepted.head_type} mono-salt"
    )
    accepted.status = "repaired"
    return accepted


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def validate_candidate_smiles(
    smiles: str,
    source: str = "",
    cfg: Config | None = None,
) -> StructureValidationResult:
    if cfg is None:
        from ..config import Config as _Config
        cfg = _Config()

    # 1. RDKit parse
    mol = parse_smiles_quiet(smiles)
    if mol is None:
        return StructureValidationResult(
            status="rejected",
            raw_smiles=smiles,
            canonical_smiles="",
            corrected_smiles="",
            mol_id="",
            head_type=0,
            rule="rdkit_parse_failure",
            reason="RDKit cannot parse SMILES",
        )

    # 2. Canonicalise
    canonical = canonical_identity_smiles(smiles)
    original_canonical = canonical
    stripped_counterions = False

    # 3. Explicit isotopes are outside the ordinary purchasable +1 library.
    isotope_atoms = _count_isotope_atoms(mol)
    if isotope_atoms > 0:
        return StructureValidationResult(
            status="rejected",
            raw_smiles=smiles,
            canonical_smiles=canonical,
            corrected_smiles="",
            mol_id="",
            head_type=0,
            rule="explicit_isotope",
            reason=f"Contains {isotope_atoms} explicit isotope atom(s)",
        )

    # 4. Explicit radical
    if _count_radical_electrons(canonical) > 0:
        return StructureValidationResult(
            status="rejected",
            raw_smiles=smiles,
            canonical_smiles=canonical,
            corrected_smiles="",
            mol_id="",
            head_type=0,
            rule="explicit_radical",
            reason="Contains explicit radical electrons",
        )

    # 5. Strip detached *anionic* counterions before final organic/head
    # validation.  A disconnected metal, solvent, or neutral co-former must
    # not be silently erased by the salt normalizer.
    detached_fragments_valid, detached_reason = validate_detached_counterions(canonical)
    if not detached_fragments_valid:
        return StructureValidationResult(
            status="rejected",
            raw_smiles=smiles,
            canonical_smiles=canonical,
            corrected_smiles="",
            mol_id="",
            head_type=0,
            rule="invalid_detached_fragment",
            reason=detached_reason,
        )

    stripped = strip_counterions(canonical)
    if stripped != canonical:
        stripped_mol = parse_smiles_quiet(stripped)
        if stripped_mol is None:
            return StructureValidationResult(
                status="rejected",
                raw_smiles=smiles,
                canonical_smiles=canonical,
                corrected_smiles="",
                mol_id="",
                head_type=0,
                rule="strip_counterions_failed",
                reason="Counterion stripping produced invalid SMILES",
            )
        stripped_canon = canonical_identity_smiles(stripped)
        if not is_organic(stripped_canon):
            return StructureValidationResult(
                status="rejected",
                raw_smiles=smiles,
                canonical_smiles=canonical,
                corrected_smiles=stripped_canon,
                mol_id="",
                head_type=0,
                rule="strip_counterions_not_organic",
                reason="Counterion stripping exposed non-organic atoms",
            )
        if _count_radical_electrons(stripped_canon) > 0:
            return StructureValidationResult(
                status="rejected",
                raw_smiles=smiles,
                canonical_smiles=canonical,
                corrected_smiles=stripped_canon,
                mol_id="",
                head_type=0,
                rule="strip_counterions_radical",
                reason="Counterion stripping exposed explicit radical electrons",
            )
        canonical = stripped_canon
        stripped_counterions = True

    # 6. Organic filter after counterion stripping.
    if not is_organic(canonical):
        return StructureValidationResult(
            status="rejected",
            raw_smiles=smiles,
            canonical_smiles=canonical,
            corrected_smiles="",
            mol_id="",
            head_type=0,
            rule="not_organic",
            reason="Contains non-organic atoms",
        )

    # 7. Quick-accept: already a valid mono-salt as-is
    accept = _try_accept(canonical, cfg)
    if accept is not None:
        accept.raw_smiles = smiles
        if stripped_counterions:
            accept.status = "repaired"
            accept.canonical_smiles = original_canonical
            accept.corrected_smiles = canonical
            accept.rule = "strip_counterions"
            accept.reason = "Detached counterion fragments stripped; now valid mono-salt"
        return accept

    # 8. Repair attempt: zwitterion / internal-salt protonation
    repaired = _try_zwitterion_protonation(canonical, cfg)
    if repaired is not None:
        repaired.raw_smiles = smiles
        return repaired

    # 9. Repair attempt: over-protonated structure
    repaired = _try_spurious_protonation_removal(canonical, cfg)
    if repaired is not None:
        repaired.raw_smiles = smiles
        return repaired

    # 10. Invalid N+-heteroatom head (reject with clear reason)
    het_reason = _nplus_heteroatom_head_reason(canonical)
    if het_reason is not None:
        return StructureValidationResult(
            status="rejected",
            raw_smiles=smiles,
            canonical_smiles=canonical,
            corrected_smiles="",
            mol_id="",
            head_type=0,
            rule="invalid_nplus_heteroatom_head",
            reason=het_reason,
        )

    # 11. Fallback reject
    return StructureValidationResult(
        status="rejected",
        raw_smiles=smiles,
        canonical_smiles=canonical,
        corrected_smiles="",
        mol_id="",
        head_type=0,
        rule="not_valid_mono_salt",
        reason="Not a valid +1 mono-salt cation",
    )
