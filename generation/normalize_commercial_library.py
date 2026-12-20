#!/usr/bin/env python3
"""Commercial Phase 1 form-aware identity normalization.

This project-managed script preserves supplier records and produces a counterion-free
computational identity only after an explicit, one-equivalent supplier salt
form has been evidenced.  Hydrates and solvates are excluded as products.
It imports shared identity and structural validation code but does not modify
the virtual library or run any quantum calculation.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rdkit import Chem, rdBase

from ..config import Config
from ..paths import commercial_state_dir
from .molecule_identity import canonical_identity_smiles, molecule_id
from .structure_validator import validate_candidate_smiles


OUT = commercial_state_dir()
PROVENANCE_DIR = OUT / "provenance"
RESOLUTION_DIR = OUT / "resolution"
INPUT = PROVENANCE_DIR / "supplier_records.csv"
PUBCHEM_CACHE = RESOLUTION_DIR / "cas_resolution_cache.jsonl"
CACTUS_CACHE = RESOLUTION_DIR / "cactus_resolution_cache.jsonl"
CATALOG_OUT = OUT / "commercial_catalog_records.csv"
MOLECULES_OUT = OUT / "commercial_molecules.csv"
QC_OUT = OUT / "commercial_qc.csv"
SUMMARY_OUT = OUT / "phase1_validation.json"

# These name patterns deliberately identify the physical commercial form, not
# arbitrary substrings in the molecular parent name (for example ethanolamine).
HYDRATE_RE = re.compile(
    r"\b(?:mono|di|tri|tetra|penta|hexa|hemi|sesqui)?hydrate\b|"
    r"水合物|一水合|二水合|三水合|四水合|五水合|六水合|半水合",
    re.IGNORECASE,
)
SOLVATE_RE = re.compile(
    r"\b(?:solvate|methanol\s+solvate|ethanol\s+solvate|"
    r"isopropanol\s+solvate|acetone\s+solvate|acetonitrile\s+solvate|"
    r"dmso\s+solvate|dioxane\s+solvate)\b|溶剂化",
    re.IGNORECASE,
)
HCL_RE = re.compile(r"\b(?:hydrochloride|hcl)\b|盐酸盐|氯化氢盐", re.IGNORECASE)
HBR_RE = re.compile(r"\b(?:hydrobromide|hbr)\b|氢溴酸盐|溴化氢盐", re.IGNORECASE)
HI_HF_RE = re.compile(r"\b(?:hydroiodide|hydrofluoride|hi|hf)\b|氢碘酸盐|氢氟酸盐", re.IGNORECASE)
# These names describe potential non-halide acid-salt forms.  Name evidence
# alone is deliberately insufficient because amino esters and sulfate/phosphate
# esters can contain the same words as a physically separate counterion.
ACID_SALT_RE = re.compile(
    r"\b(?:sulfate|phosphate|mesylate|tosylate|besylate|citrate|oxalate|"
    r"tartrate|succinate|lactate|formate|benzoate|acetate|maleate|fumarate)\b|"
    r"硫酸盐|磷酸盐|甲磺酸盐|对甲苯磺酸盐|柠檬酸盐|草酸盐|酒石酸盐|"
    r"琥珀酸盐|乳酸盐|甲酸盐|苯甲酸盐|乙酸盐|醋酸盐|马来酸盐|富马酸盐",
    re.IGNORECASE,
)
ISOTOPE_NAME_RE = re.compile(
    r"-(?:d|D)[1-9]\b|deuter|tritium|(?:carbon|nitrogen|oxygen)[ -]?(?:13|14|15|18)|"
    r"氘|氚|碳-?13|氮-?15|氧-?18",
    re.IGNORECASE,
)
POLYMER_NAME_RE = re.compile(r"\bpoly(?:\(|-|[a-z])|polymer|聚合物", re.IGNORECASE)

# Exact standalone components only.  They are never searched inside the parent
# graph, so a hydroxyl, nitrile, DMSO substituent, etc. is not misclassified.
SOLVENT_COMPONENTS = {
    "O": "water",
    "CO": "methanol",
    "CCO": "ethanol",
    "CC(C)O": "isopropanol",
    "CC(C)=O": "acetone",
    "CC#N": "acetonitrile",
    "CS(C)=O": "dmso",
    "c1ccccc1": "benzene",
    "O1CCOCC1": "dioxane",
}
HALIDE_ATOMIC_NUMBERS = {9, 17, 35, 53}
METAL_ATOMIC_NUMBERS = {
    3, 4, 11, 12, 13, 19, 20, 22, 23, 24, 25, 26, 27, 28, 29, 30,
    37, 38, 39, 40, 47, 48, 55, 56, 57, 80,
}
CARBOXYLIC_ACID_PATTERN = Chem.MolFromSmarts("[CX3](=[OX1])[O;H1,-1]")
# Neutral source representations of several common counterions.  Charged
# counterions are detected independently from formal charge, so this list only
# covers neutral/zero-charge encodings that would otherwise be indistinguishable
# from a co-former.  It is intentionally structural, not name-based.
NEUTRAL_COUNTERION_PATTERNS = tuple(
    Chem.MolFromSmarts(smarts)
    for smarts in (
        "S-C#N",             # thiocyanate
        "O-C#N",             # cyanate
        "N=N=N",             # hydrazoic acid / azide neutral form
        "[N](=O)(O)O",       # nitric acid / nitrate neutral form
        "[Cl](=O)(=O)(=O)O", # perchloric acid / perchlorate neutral form
        "B(F)(F)(F)F",       # tetrafluoroborate neutral form
        "P(F)(F)(F)(F)(F)F", # hexafluorophosphate neutral form
    )
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_smiles(smiles: str) -> Chem.Mol | None:
    """Parse supplier/API text without flooding a normal QC run with RDKit logs."""
    with rdBase.BlockLogs():
        return Chem.MolFromSmiles(smiles)


def load_jsonl_last(path: Path) -> dict[str, dict[str, Any]]:
    items: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            cas = str(row.get("source_cas", "")).strip()
            if cas:
                items[cas] = row
    return items


def cas_ok(value: object) -> bool:
    text = str(value or "").strip()
    if not re.fullmatch(r"\d{2,7}-\d{2}-\d", text):
        return False
    digits = text.replace("-", "")
    return sum((idx + 1) * int(ch) for idx, ch in enumerate(reversed(digits[:-1]))) % 10 == int(digits[-1])


def name_text(row: dict[str, str]) -> str:
    return " ".join(
        str(row.get(key, "") or "")
        for key in ("source_name_en", "source_name_cn")
    ).strip()


def direct_components(smiles: str) -> tuple[list[Chem.Mol], list[str], int]:
    """Return RDKit fragments, standalone solvent labels, and halide count."""
    mol = parse_smiles(smiles)
    if mol is None:
        return [], [], 0
    frags = list(Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True))
    solvents: list[str] = []
    halides = 0
    for frag in frags:
        canon = Chem.MolToSmiles(frag, canonical=True, isomericSmiles=True)
        if canon in SOLVENT_COMPONENTS:
            solvents.append(SOLVENT_COMPONENTS[canon])
        if frag.GetNumAtoms() == 1 and frag.GetAtomWithIdx(0).GetAtomicNum() in HALIDE_ATOMIC_NUMBERS:
            halides += 1
    return frags, sorted(set(solvents)), halides


def has_disconnected_acid_counterion(smiles: str, frags: list[Chem.Mol]) -> bool:
    """Recognize a separate sulfate/phosphate/organic-acid counterion only."""
    if "." not in smiles:
        return False
    if frags:
        for frag in frags:
            if _has_dissociable_oxoacid_site(frag):
                return True
            if CARBOXYLIC_ACID_PATTERN is not None and frag.HasSubstructMatch(CARBOXYLIC_ACID_PATTERN):
                return True
        return False
    # Some Leyan strings append a non-SMILES stoichiometry marker such as
    # ``.[1/2]``.  The real acid component before that marker is still usable
    # as form evidence, while the malformed raw string itself remains QC-only.
    return bool(re.search(r"(?:^|\.)(?:O=S|S\(=O\)|.*P\(=O\)|.*C\(=O\)O)", smiles))


def _has_dissociable_oxoacid_site(frag: Chem.Mol) -> bool:
    """Recognize sulfate/phosphate-like acid or anion, not neutral SO3."""
    for atom in frag.GetAtoms():
        if atom.GetAtomicNum() not in {15, 16}:
            continue
        for neighbor in atom.GetNeighbors():
            if neighbor.GetAtomicNum() != 8:
                continue
            if neighbor.GetFormalCharge() < 0 or neighbor.GetTotalNumHs() > 0:
                return True
    return False


def _fragment_has_supported_cation_product(frag: Chem.Mol, cfg: Config) -> bool:
    """True only if one protonation gives a shared-validator +1 cation."""
    if sum(atom.GetFormalCharge() for atom in frag.GetAtoms()) != 0:
        return False
    for atom_idx in protonation_targets(frag, cfg):
        product = _add_proton(frag, atom_idx)
        if product is None:
            continue
        product_smiles = Chem.MolToSmiles(product, canonical=True, isomericSmiles=True)
        with rdBase.BlockLogs():
            checked = validate_candidate_smiles(product_smiles, source="commercial_form_v5", cfg=cfg)
        if checked.mol_id:
            return True
    return False


def _fragment_is_counterion(frag: Chem.Mol) -> bool:
    """Recognize a non-head counterion without trusting its textual name."""
    if sum(atom.GetFormalCharge() for atom in frag.GetAtoms()) < 0:
        return True
    if frag.GetNumAtoms() == 1 and frag.GetAtomWithIdx(0).GetAtomicNum() in HALIDE_ATOMIC_NUMBERS:
        return True
    if _has_dissociable_oxoacid_site(frag):
        return True
    if CARBOXYLIC_ACID_PATTERN is not None and frag.HasSubstructMatch(CARBOXYLIC_ACID_PATTERN):
        return True
    return any(pattern is not None and frag.HasSubstructMatch(pattern) for pattern in NEUTRAL_COUNTERION_PATTERNS)


def has_generic_counterion_evidence(smiles: str, cfg: Config) -> bool:
    """Find one neutral cation precursor plus only detached counterions.

    This handles salt SMILES such as ``N#CS.N=C(N)N`` (guanidine thiocyanate)
    even when the supplier encodes both components as neutral fragments.
    """
    mol = parse_smiles(smiles)
    if mol is None:
        return False
    frags = list(Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True))
    if len(frags) < 2:
        return False
    cation_indices = [
        index for index, frag in enumerate(frags)
        if _fragment_has_supported_cation_product(frag, cfg)
    ]
    if not cation_indices:
        return False
    cation_identities = {
        Chem.MolToSmiles(frags[index], canonical=True, isomericSmiles=True)
        for index in cation_indices
    }
    if len(cation_identities) != 1:
        return False
    return all(
        index in cation_indices or _fragment_is_counterion(frag)
        for index, frag in enumerate(frags)
    )


def classify_form(row: dict[str, str], candidate_smiles: list[str], cfg: Config) -> dict[str, str]:
    """Classify supplier form before any parent protonation attempt."""
    label = name_text(row)
    lower = label.lower()
    all_solvents: set[str] = set()
    max_halides = 0
    has_isotope = False
    has_metal = False
    has_acid_counterion = False
    has_generic_counterion = False
    for source_index, smiles in enumerate(candidate_smiles):
        if not smiles:
            continue
        frags, solvents, halides = direct_components(smiles)
        all_solvents.update(solvents)
        max_halides = max(max_halides, halides)
        has_isotope = has_isotope or any(
            atom.GetIsotope() for frag in frags for atom in frag.GetAtoms()
        )
        has_metal = has_metal or any(
            atom.GetAtomicNum() in METAL_ATOMIC_NUMBERS
            for frag in frags for atom in frag.GetAtoms()
        )
        has_acid_counterion = has_acid_counterion or has_disconnected_acid_counterion(smiles, frags)
        # Supplier structure is the physical-form authority for the generic
        # counterion path.  PubChem can expose a salt registry form for a CAS
        # whose vendor product is actually an unsalted neutral parent.
        if source_index == 2:
            has_generic_counterion = has_generic_counterion or has_generic_counterion_evidence(smiles, cfg)
    if POLYMER_NAME_RE.search(label):
        return {
            "form_status": "excluded",
            "form_rule": "polymer_product_excluded",
            "form_evidence": "supplier_name_polymer",
            "form_detail": label,
        }
    if ISOTOPE_NAME_RE.search(label) or has_isotope:
        return {
            "form_status": "excluded",
            "form_rule": "isotopic_product_excluded",
            "form_evidence": "supplier_name_isotope" if ISOTOPE_NAME_RE.search(label) else "source_smiles_isotope",
            "form_detail": label if ISOTOPE_NAME_RE.search(label) else "explicit isotope atom in source SMILES",
        }
    if HYDRATE_RE.search(lower) or "water" in all_solvents:
        return {
            "form_status": "excluded",
            "form_rule": "hydrate_or_solvate_excluded",
            "form_evidence": "name_hydrate" if HYDRATE_RE.search(lower) else "source_component_water",
            "form_detail": label if HYDRATE_RE.search(lower) else "standalone water component",
        }
    if SOLVATE_RE.search(lower) or all_solvents:
        return {
            "form_status": "excluded",
            "form_rule": "hydrate_or_solvate_excluded",
            "form_evidence": "name_solvate" if SOLVATE_RE.search(lower) else "source_component_solvent",
            "form_detail": label if SOLVATE_RE.search(lower) else "|".join(sorted(all_solvents)),
        }
    if has_metal:
        return {
            "form_status": "qc_required",
            "form_rule": "metal_counterion_not_acid_salt",
            "form_evidence": "source_smiles_metal",
            "form_detail": "metal-containing supplier/API structure",
        }
    if HCL_RE.search(lower):
        return {
            "form_status": "acid_salt_evidence",
            "form_rule": "acid_salt_hydrochloride",
            "form_evidence": "supplier_name",
            "form_detail": "hydrochloride",
        }
    if HBR_RE.search(lower):
        return {
            "form_status": "acid_salt_evidence",
            "form_rule": "acid_salt_hydrobromide",
            "form_evidence": "supplier_name",
            "form_detail": "hydrobromide",
        }
    if HI_HF_RE.search(lower):
        return {
            "form_status": "acid_salt_evidence",
            "form_rule": "acid_salt_hydroiodide_or_hydrofluoride",
            "form_evidence": "supplier_name",
            "form_detail": "hydroiodide_or_hydrofluoride",
        }
    if ACID_SALT_RE.search(lower) and has_acid_counterion:
        return {
            "form_status": "acid_salt_evidence",
            "form_rule": "acid_salt_nonhalide",
            "form_evidence": "supplier_name_and_disconnected_acid_component",
            "form_detail": "named_inorganic_or_organic_acid_salt_with_counterion_component",
        }
    if has_generic_counterion:
        return {
            "form_status": "acid_salt_evidence",
            "form_rule": "structural_counterion_evidence",
            "form_evidence": "one_neutral_cation_precursor_plus_detached_counterion_fragments",
            "form_detail": "counterion identity established from disconnected source fragments",
        }
    return {
        "form_status": "unknown_or_nonhalide",
        "form_rule": "no_acid_salt_evidence",
        "form_evidence": "",
        "form_detail": "",
    }


def parent_fragment_smiles(smiles: str) -> tuple[str, str]:
    """Pick one organic parent fragment only when it is uniquely largest."""
    mol = parse_smiles(smiles)
    if mol is None:
        return "", "rdkit_parse_failure"
    frags = list(Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True))
    organic: list[Chem.Mol] = []
    for frag in frags:
        if any(atom.GetAtomicNum() == 6 for atom in frag.GetAtoms()):
            organic.append(frag)
    if not organic:
        return "", "no_organic_parent_fragment"
    ranked = sorted(
        organic,
        key=lambda frag: (frag.GetNumHeavyAtoms(), sum(atom.GetAtomicNum() == 6 for atom in frag.GetAtoms())),
        reverse=True,
    )
    if len(ranked) > 1:
        first = (ranked[0].GetNumHeavyAtoms(), sum(atom.GetAtomicNum() == 6 for atom in ranked[0].GetAtoms()))
        second = (ranked[1].GetNumHeavyAtoms(), sum(atom.GetAtomicNum() == 6 for atom in ranked[1].GetAtoms()))
        if first == second:
            return "", "multiple_equal_organic_fragments"
    return Chem.MolToSmiles(ranked[0], canonical=True, isomericSmiles=True), ""


def cation_precursor_fragment_smiles(smiles: str, cfg: Config) -> tuple[str, str]:
    """Choose the one disconnected neutral fragment that can become +1."""
    mol = parse_smiles(smiles)
    if mol is None:
        return "", "rdkit_parse_failure"
    frags = list(Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True))
    candidates = [
        frag for frag in frags if _fragment_has_supported_cation_product(frag, cfg)
    ]
    if not candidates:
        return "", "no_supported_cation_precursor_fragment"
    identities = {
        Chem.MolToSmiles(frag, canonical=True, isomericSmiles=True)
        for frag in candidates
    }
    if len(identities) != 1:
        return "", "multiple_distinct_supported_cation_precursor_fragments"
    return Chem.MolToSmiles(candidates[0], canonical=True, isomericSmiles=True), ""


def _add_proton(mol: Chem.Mol, atom_idx: int) -> Chem.Mol | None:
    editable = Chem.RWMol(mol)
    atom = editable.GetAtomWithIdx(atom_idx)
    if atom.GetFormalCharge() != 0:
        return None
    atom.SetFormalCharge(1)
    atom.SetNumExplicitHs(int(atom.GetTotalNumHs()) + 1)
    atom.SetNoImplicit(True)
    atom.UpdatePropertyCache(strict=False)
    try:
        with rdBase.BlockLogs():
            Chem.SanitizeMol(editable)
    except Exception:
        return None
    return editable.GetMol()


def protonation_targets(mol: Chem.Mol, cfg: Config) -> list[int]:
    """Return deterministic neutral protonation targets for the supported heads."""
    # For amidine/guanidine/biguanidine, use the same deterministic first atom
    # convention as the virtual-source normalizer.  Protonating terminal N can
    # create a different SMILES resonance spelling for the same salt and would
    # otherwise spuriously produce two commercial mol_ids.
    for head in (4, 3, 2):
        pat = Chem.MolFromSmarts(cfg.CHEMSPIDER_SEARCH_SMARTS[head])
        if pat is None:
            continue
        matches = mol.GetSubstructMatches(pat, uniquify=True)
        if matches:
            imine_targets: set[int] = set()
            for match in matches:
                for atom_idx in match:
                    atom = mol.GetAtomWithIdx(atom_idx)
                    if atom.GetAtomicNum() != 7 or atom.GetFormalCharge() != 0:
                        continue
                    if any(
                        neighbor.GetAtomicNum() == 6
                        and mol.GetBondBetweenAtoms(atom_idx, neighbor.GetIdx()).GetBondType() == Chem.BondType.DOUBLE
                        for neighbor in atom.GetNeighbors()
                    ):
                        imine_targets.add(atom_idx)
            if imine_targets:
                return sorted(imine_targets)
            return sorted({match[0] for match in matches})
    candidates: set[int] = set()
    pat = Chem.MolFromSmarts(cfg.CHEMSPIDER_SEARCH_SMARTS[1])
    if pat is not None:
        for match in mol.GetSubstructMatches(pat, uniquify=True):
            candidates.add(match[0])
    # Extend the virtual-source patterns only for a documented 1:1 acid salt:
    # tertiary aliphatic amines and neutral aromatic N are common salt parents.
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 7 or atom.GetFormalCharge() != 0:
            continue
        if atom.GetIsAromatic():
            if atom.GetSymbol() == "N" or atom.GetIsAromatic():
                candidates.add(atom.GetIdx())
            continue
        if atom.GetDegree() > 3:
            continue
        neighbours = list(atom.GetNeighbors())
        if any(
            nbr.GetAtomicNum() == 6
            and mol.GetBondBetweenAtoms(atom.GetIdx(), nbr.GetIdx()).GetBondType() == Chem.BondType.SINGLE
            and any(
                other.GetAtomicNum() == 8
                and mol.GetBondBetweenAtoms(nbr.GetIdx(), other.GetIdx()).GetBondType() == Chem.BondType.DOUBLE
                for other in nbr.GetNeighbors()
            )
            for nbr in neighbours
        ):
            continue  # amide-like N
        if any(nbr.GetAtomicNum() in {15, 16} for nbr in neighbours):
            continue  # phosphoramidate/sulfonamide-like N
        candidates.add(atom.GetIdx())
    return sorted(candidates)


def normalize_one(smiles: str, form: dict[str, str], cfg: Config) -> dict[str, str]:
    """Validate a supplied form, or protonate a neutral parent with evidence."""
    if not smiles:
        return {"status": "unavailable", "reason": "no_structure", "normalized_smiles": "", "mol_id": "", "head_type": ""}
    raw = str(smiles).strip()
    with rdBase.BlockLogs():
        direct = validate_candidate_smiles(raw, source="commercial_form_v2", cfg=cfg)
    if direct.mol_id:
        identity = direct.corrected_smiles or direct.canonical_smiles
        return {
            "status": "accepted",
            "reason": f"direct_{direct.rule}",
            "normalized_smiles": identity,
            "mol_id": direct.mol_id,
            "head_type": str(direct.head_type),
        }
    if form["form_status"] != "acid_salt_evidence":
        return {
            "status": "qc_required",
            "reason": "neutral_parent_without_acid_salt_evidence",
            "normalized_smiles": "",
            "mol_id": "",
            "head_type": "",
        }
    if form["form_rule"] == "structural_counterion_evidence":
        parent, parent_problem = cation_precursor_fragment_smiles(raw, cfg)
    else:
        parent, parent_problem = parent_fragment_smiles(raw)
    if parent_problem:
        return {"status": "qc_required", "reason": parent_problem, "normalized_smiles": "", "mol_id": "", "head_type": ""}
    parent_mol = parse_smiles(parent)
    if parent_mol is None or sum(atom.GetFormalCharge() for atom in parent_mol.GetAtoms()) != 0:
        return {"status": "qc_required", "reason": "parent_not_neutral", "normalized_smiles": "", "mol_id": "", "head_type": ""}
    outcomes: dict[str, tuple[str, str]] = {}
    for atom_idx in protonation_targets(parent_mol, cfg):
        product = _add_proton(parent_mol, atom_idx)
        if product is None:
            continue
        product_smiles = Chem.MolToSmiles(product, canonical=True, isomericSmiles=True)
        with rdBase.BlockLogs():
            checked = validate_candidate_smiles(product_smiles, source="commercial_form_v2", cfg=cfg)
        if checked.mol_id:
            identity = checked.corrected_smiles or checked.canonical_smiles
            outcomes[checked.mol_id] = (identity, str(checked.head_type))
    if len(outcomes) != 1:
        return {
            "status": "qc_required",
            "reason": "no_supported_protonation_product" if not outcomes else f"ambiguous_protonation_products:{len(outcomes)}",
            "normalized_smiles": "",
            "mol_id": "",
            "head_type": "",
        }
    mid, (identity, head) = next(iter(outcomes.items()))
    if molecule_id(identity) != mid or canonical_identity_smiles(identity) != identity:
        raise RuntimeError("identity derivation mismatch")
    return {
        "status": "accepted",
            "reason": "documented_acid_salt_protonation",
        "normalized_smiles": identity,
        "mol_id": mid,
        "head_type": head,
    }


def source_candidates(row: dict[str, str], pubchem: dict[str, dict[str, Any]], cactus: dict[str, dict[str, Any]]) -> dict[str, str]:
    cas = str(row.get("source_cas", "")).strip()
    p = pubchem.get(cas, {})
    c = cactus.get(cas, {})
    supplier_raw = str(row.get("supplier_smiles", "") or "")
    # Leyan appends standalone bracket tokens to express salt stoichiometry
    # (for example sulfate ``.[1/2]`` or a supplier-defined ``.[x]``).  They
    # are not atoms or fragments and must not invalidate the actual salt graph.
    supplier_structure = re.sub(
        r"(?:\.\[(?:\d+/\d+|[xXnN])\])+$", "", supplier_raw.strip()
    )
    return {
        "pubchem_cas": str(p.get("api_smiles", "") or "") if p.get("status") == "ok" else "",
        "cactus_cas_fallback": str(c.get("cactus_smiles", "") or "") if c.get("status") == "ok" else "",
        "supplier_smiles": supplier_structure,
        "supplier_smiles_raw": supplier_raw,
        "pubchem_status": str(p.get("status", "missing")),
        "pubchem_cid": str(p.get("cid", "") or ""),
        "cactus_status": str(c.get("status", "not_required")),
    }


def choose_normalized(results: dict[str, dict[str, str]]) -> tuple[dict[str, str], str]:
    valid = {key: val for key, val in results.items() if val["status"] == "accepted" and val["mol_id"]}
    if not valid:
        return {"status": "qc_required", "reason": "no_normalized_structure", "normalized_smiles": "", "mol_id": "", "head_type": ""}, ""
    ids = {val["mol_id"] for val in valid.values()}
    if len(ids) != 1:
        return {"status": "qc_required", "reason": "normalized_structure_conflict", "normalized_smiles": "", "mol_id": "", "head_type": ""}, ""
    for preferred in ("pubchem_cas", "cactus_cas_fallback", "supplier_smiles"):
        if preferred in valid:
            return valid[preferred], preferred
    raise AssertionError("unreachable")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row}) if rows else ["record_id"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Normalize supplier records into managed commercial identity and QC tables."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="report configured inputs and outputs without reading rows or writing tables",
    )
    args = parser.parse_args(argv)
    if args.dry_run:
        for label, path in (
            ("supplier_records", INPUT),
            ("pubchem_cache", PUBCHEM_CACHE),
            ("cactus_cache", CACTUS_CACHE),
            ("catalog_output", CATALOG_OUT),
            ("molecules_output", MOLECULES_OUT),
            ("qc_output", QC_OUT),
            ("summary_output", SUMMARY_OUT),
        ):
            print(f"[PASS] {label}={path} exists={path.exists()}")
        return 0

    cfg = Config()
    rows = read_csv(INPUT)
    pubchem = load_jsonl_last(PUBCHEM_CACHE)
    cactus = load_jsonl_last(CACTUS_CACHE)
    catalog: list[dict[str, Any]] = []
    for index, raw in enumerate(rows, start=1):
        item: dict[str, Any] = dict(raw)
        candidates = source_candidates(raw, pubchem, cactus)
        form = classify_form(raw, [candidates[key] for key in ("pubchem_cas", "cactus_cas_fallback", "supplier_smiles")], cfg)
        item.update({
            "cas_valid": cas_ok(raw.get("source_cas", "")),
            "pubchem_status": candidates["pubchem_status"],
            "pubchem_cid": candidates["pubchem_cid"],
            "pubchem_salt_smiles": candidates["pubchem_cas"],
            "cactus_status": candidates["cactus_status"],
            "cactus_smiles": candidates["cactus_cas_fallback"],
            "supplier_smiles_for_normalization": candidates["supplier_smiles"],
            **form,
        })
        if form["form_status"] in {"excluded", "qc_required"}:
            item.update({
                "eligibility_status": "excluded" if form["form_status"] == "excluded" else "qc_required",
                "structure_source": "",
                "structure_match_status": "not_attempted_form_excluded" if form["form_status"] == "excluded" else "not_attempted_form_qc",
                "normalized_smiles": "",
                "mol_id": "",
                "head_type": "",
                "normalization_rule": form["form_rule"],
                "normalization_reason": form["form_detail"],
            })
            catalog.append(item)
            continue
        results = {
            key: normalize_one(candidates[key], form, cfg)
            for key in ("pubchem_cas", "cactus_cas_fallback", "supplier_smiles")
        }
        chosen, source = choose_normalized(results)
        result_ids = {value["mol_id"] for value in results.values() if value["mol_id"]}
        n_valid_sources = sum(1 for value in results.values() if value["mol_id"])
        match = "normalized_match" if len(result_ids) == 1 and n_valid_sources > 1 else (
            "normalized_single_source" if len(result_ids) == 1 else chosen["reason"]
        )
        item.update({
            "eligibility_status": "eligible" if chosen["status"] == "accepted" else "qc_required",
            "structure_source": source,
            "structure_match_status": match,
            "normalized_smiles": chosen["normalized_smiles"],
            "mol_id": chosen["mol_id"],
            "head_type": chosen["head_type"],
            "normalization_rule": chosen["reason"],
            "normalization_reason": chosen["reason"],
        })
        for key, value in results.items():
            item[f"{key}_normalization_status"] = value["status"]
            item[f"{key}_normalization_reason"] = value["reason"]
            item[f"{key}_normalized_smiles"] = value["normalized_smiles"]
            item[f"{key}_mol_id"] = value["mol_id"]
        catalog.append(item)
        if index % 1000 == 0:
            print(f"processed={index}", flush=True)

    eligible = [row for row in catalog if row["eligibility_status"] == "eligible"]
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in eligible:
        groups.setdefault(str(row["mol_id"]), []).append(row)
    molecules: list[dict[str, Any]] = []
    for mid, group in sorted(groups.items()):
        first = group[0]
        molecules.append({
            "mol_id": mid,
            "canonical_smiles": first["normalized_smiles"],
            "head_type": first["head_type"],
            "supplier_record_count": len(group),
            "vendor_count": len({str(x["vendor"]) for x in group}),
            "source_cas_count": len({str(x["source_cas"]) for x in group if x.get("source_cas")}),
            "vendors": "|".join(sorted({str(x["vendor"]) for x in group})),
            "source_cas_list": "|".join(sorted({str(x["source_cas"]) for x in group if x.get("source_cas")})),
            "structure_sources": "|".join(sorted({str(x["structure_source"]) for x in group if x.get("structure_source")})),
            "normalization_rules": "|".join(sorted({str(x["normalization_rule"]) for x in group})),
        })
    qc = [row for row in catalog if row["eligibility_status"] != "eligible"]
    write_csv(CATALOG_OUT, catalog)
    write_csv(MOLECULES_OUT, molecules)
    write_csv(QC_OUT, qc)
    summary = {
        "phase": "commercial_phase1_form_normalization_v13",
        "records": len(catalog),
        "valid_unique_cas": len({row["source_cas"] for row in catalog if row["cas_valid"]}),
        "eligible_records": len(eligible),
        "unique_commercial_molecules": len(molecules),
        "qc_or_excluded_records": len(qc),
        "form_rule_counts": dict(sorted(Counter(row["form_rule"] for row in catalog).items())),
        "eligibility_counts": dict(sorted(Counter(row["eligibility_status"] for row in catalog).items())),
        "head_counts": dict(sorted(Counter(str(row["head_type"]) for row in eligible).items())),
        "normalization_rule_counts": dict(sorted(Counter(row["normalization_rule"] for row in catalog).items())),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "no_quantum_calculation": True,
    }
    with SUMMARY_OUT.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
