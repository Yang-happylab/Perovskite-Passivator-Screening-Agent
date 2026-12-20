# -*- coding: utf-8 -*-
"""
SMILES utilities: normalization, head type classification, validation.
"""

import logging
from typing import Dict, List, Optional

from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors

logger = logging.getLogger(__name__)

# Classification order: most specific -> least specific
# Biguanidinium (4) > Guanidinium (3) > Amidinium (2) > Ammonium (1)
_HEAD_CHECK_ORDER = [4, 3, 2, 1]

# ── Compiled-SMARTS cache ──────────────────────────────────────────────────
# SMARTS strings (from config) are compiled to Mol patterns on first use and
# cached here so repeated classification does not recompile.  Keyed by the
# raw SMARTS string so different configs coexist safely.
_SMARTS_PATTERN_CACHE: Dict[str, object] = {}


def parse_smiles_quiet(smiles: str) -> Optional[Chem.Mol]:
    """Parse one SMILES without emitting expected rejection diagnostics.

    Invalid generated/source candidates are represented in structured audits;
    RDKit's repeated valence messages add no identity or repair information to
    the terminal log.
    """
    with rdBase.BlockLogs():
        return Chem.MolFromSmiles(smiles)


def _get_smarts_pattern(smarts: str):
    """Return a cached compiled SMARTS pattern (Mol), or None if invalid.

    Caching avoids repeated Chem.MolFromSmarts calls during heavy loops
    (pool construction classifies thousands of molecules).
    """
    if not smarts:
        return None
    pat = _SMARTS_PATTERN_CACHE.get(smarts)
    if pat is None:
        pat = Chem.MolFromSmarts(smarts)
        # Cache the result (including None-on-parse-failure) so we don't retry
        _SMARTS_PATTERN_CACHE[smarts] = pat
    return pat


def normalize_smiles(smiles: str) -> Optional[str]:
    """Normalize SMILES: remove explicit H, canonicalize."""
    try:
        mol = parse_smiles_quiet(smiles)
        if mol is None:
            return None
        mol = Chem.RemoveHs(mol)
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return None


def classify_head_type(smiles: str, head_smarts: Dict[int, str],
                       mol: Optional[Chem.Mol] = None) -> Optional[int]:
    """Classify the highest-priority cationic head type.

    Checks in order 4->3->2->1 and requires the matched head itself to contain
    a positive atom.  A neutral biguanide/guanidine/amidine elsewhere in a
    quaternary-ammonium molecule therefore does not override head 1.

    Args:
        smiles: canonical SMILES (ignored if ``mol`` is provided).
        head_smarts: {head_id: smarts_string} mapping (typically cfg.HEAD_SMARTS).
        mol: optional pre-parsed RDKit Mol (avoids re-parsing in tight loops).
    """
    try:
        if mol is None:
            mol = parse_smiles_quiet(smiles)
            if mol is None:
                return None
        mol = Chem.RemoveHs(mol)
        for head_id in _HEAD_CHECK_ORDER:
            if get_cationic_head_matches(mol, head_smarts, head_id):
                return head_id
        return None
    except Exception:
        return None


def classify_cationic_head_type(
    smiles: str,
    head_smarts: Dict[int, str],
    mol: Optional[Chem.Mol] = None,
) -> Optional[int]:
    """Explicit current interface for classifying a positively charged head."""
    return classify_head_type(smiles, head_smarts, mol=mol)


def get_cationic_head_matches(
    mol: Chem.Mol,
    head_smarts: Dict[int, str],
    head_type: int,
) -> list[tuple[int, ...]]:
    """Return matches whose own atoms contain at least one positive center."""

    pat = _get_smarts_pattern(head_smarts.get(head_type, ""))
    if pat is None:
        return []
    return [
        match
        for match in mol.GetSubstructMatches(pat, uniquify=True)
        if any(mol.GetAtomWithIdx(idx).GetFormalCharge() > 0 for idx in match)
    ]


def validate_molecule(smiles: str, mw_min: float = 50, mw_max: float = 600) -> bool:
    """Check if molecule is valid and within MW range."""
    try:
        mol = parse_smiles_quiet(smiles)
        if mol is None:
            return False
        mol = Chem.RemoveHs(mol)
        mw = Descriptors.MolWt(mol)
        if mw < mw_min or mw > mw_max:
            return False
        return True
    except Exception:
        return False


def count_head_groups(smiles: str, head_smarts: Dict[int, str]) -> int:
    """Count non-resonance positive centers.

    Local charge-separated representations such as nitro N+ directly bonded
    to O- are not counted as an additional cationic center.
    """
    try:
        mol = parse_smiles_quiet(smiles)
        if mol is None:
            return -1
        count = 0
        for atom in mol.GetAtoms():
            if atom.GetFormalCharge() <= 0:
                continue
            if any(neighbor.GetFormalCharge() < 0 for neighbor in atom.GetNeighbors()):
                continue
            count += 1
        return count
    except Exception:
        return -1




def is_mono_salt(smiles: str, head_smarts: Dict[int, str], max_n_plus: int = 1) -> bool:
    """True only for a supported cation with formal net charge exactly +1.

    Counting N+ atoms alone is insufficient because a molecule can contain
    other positive centers or charge-separated functional groups.  The
    downstream AIMNet2/xTB/Multiwfn workflow is fixed to charge=+1, so genuine
    dications and accidentally over-protonated structures must be rejected.
    """
    mol = parse_smiles_quiet(smiles)
    if mol is None:
        return False
    net_charge = sum(atom.GetFormalCharge() for atom in mol.GetAtoms())
    if net_charge != 1 or len(Chem.GetMolFrags(mol)) != 1:
        return False
    head_type = classify_head_type(smiles, head_smarts, mol=mol)
    if head_type is None:
        return False
    n_plus = count_head_groups(smiles, head_smarts)
    return 1 <= n_plus <= max_n_plus


def strip_counterions(smiles: str) -> str:
    """Remove counterions from salt SMILES, keeping only the organic cation.

    Uses RDKit fragmentation + head-type SMARTS classification.  Only
    fragments matching a known head type (ammonium/amidinium/guanidinium/
    biguanidinium) are kept — counterions like nitrate, sulfate, etc.
    are discarded even if they contain N+.

    e.g. 'C[NH3+].[Cl-]' -> 'C[NH3+]'
    """
    if '.' not in smiles:
        return smiles
    valid, _ = validate_detached_counterions(smiles)
    if not valid:
        return smiles
    _init_head_pats()
    mol = parse_smiles_quiet(smiles)
    if mol is None:
        return smiles
    frags = Chem.GetMolFrags(mol, asMols=True)
    cation_frags = []
    for frag in frags:
        if Chem.GetFormalCharge(frag) != 1:
            continue
        match_mol = Chem.RemoveHs(frag)
        for hid in [4, 3, 2, 1]:
            pat = _head_pats_cache.get(hid)
            matches = match_mol.GetSubstructMatches(pat) if pat is not None else ()
            if any(
                any(
                    match_mol.GetAtomWithIdx(idx).GetFormalCharge() > 0
                    for idx in match
                )
                for match in matches
            ):
                cation_frags.append(Chem.MolToSmiles(frag, canonical=True))
                break
    return '.'.join(cation_frags) if cation_frags else smiles


def validate_detached_counterions(smiles: str) -> tuple[bool, str]:
    """Check that removable salt fragments are genuine anionic counterions.

    ``strip_counterions`` deliberately keeps only recognised cation heads.
    Callers that accept user or supplier input must first use this guard so a
    detached metal cation, neutral solvent, or neutral organic co-former is
    not silently discarded as though it were a counterion.
    """
    if "." not in smiles:
        return True, ""
    mol = parse_smiles_quiet(smiles)
    if mol is None:
        return False, "Cannot parse disconnected salt fragments"

    _init_head_pats()
    cation_count = 0
    for fragment in Chem.GetMolFrags(mol, asMols=True):
        charge = Chem.GetFormalCharge(fragment)
        if charge == 0:
            return False, "Detached fragment is not an anionic counterion (formal charge +0)"
        match_mol = Chem.RemoveHs(fragment)
        has_supported_head = False
        for head_id in [4, 3, 2, 1]:
            pattern = _head_pats_cache.get(head_id)
            matches = match_mol.GetSubstructMatches(pattern) if pattern is not None else ()
            if any(
                any(match_mol.GetAtomWithIdx(idx).GetFormalCharge() > 0 for idx in match)
                for match in matches
            ):
                has_supported_head = True
                break
        if charge == 1 and has_supported_head:
            cation_count += 1
            continue

        atom_numbers = {atom.GetAtomicNum() for atom in fragment.GetAtoms()}
        unsupported = sorted(atom_numbers - _ALLOWED_ATOMS)
        if unsupported:
            return False, (
                "Detached fragment contains non-organic element(s): "
                + ", ".join(str(number) for number in unsupported)
            )
        if charge >= 0:
            return False, (
                "Detached fragment is not an anionic counterion "
                f"(formal charge {charge:+d})"
            )
    if cation_count != 1:
        return False, "Expected exactly one supported +1 cation fragment"
    return True, ""


def make_chloride_salt_smiles(cation_smiles: str) -> str:
    """Append chloride counterion to a cation SMILES.

    e.g. 'C[NH3+]' -> 'C[NH3+].[Cl-]'
    """
    return f"{cation_smiles}.[Cl-]"


# ── Organic atom filter ─────────────────────────────────────────────────────

_ALLOWED_ATOMS = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53}
# H, B, C, N, O, F, Si, P, S, Cl, Br, I


def classify_head_from_mol(mol: Chem.Mol, head_smarts: Dict[int, str],
                            only_heads: Optional[List[int]] = None) -> int:
    """Fast head classification from a pre-parsed Mol (no re-parsing).

    Returns head_id (1-4) or 0 if none match.

    Args:
        mol: pre-parsed RDKit Mol (will NOT be mutated).
        head_smarts: {head_id: smarts_string} mapping.
        only_heads: optional subset of head ids to check (default: all, 4→1).
    """
    try:
        mol = Chem.RemoveHs(mol)
        order = only_heads if only_heads else _HEAD_CHECK_ORDER
        for head_id in order:
            if get_cationic_head_matches(mol, head_smarts, head_id):
                return head_id
        return 0
    except Exception:
        return 0


def is_organic(smiles: str) -> bool:
    """True if molecule contains only allowed organic atoms (no metals, etc.).

    Allowed: H, B, C, N, O, F, Si, P, S, Cl, Br, I.
    Rejected: metals (Na, K, Li, Mg, Ca, Zn, Fe, Cu, Pd, Pt...),
              other heteroatoms (Se, Te, As, Sb, Sn...).
    """
    mol = parse_smiles_quiet(smiles)
    if mol is None:
        return False
    return all(a.GetAtomicNum() in _ALLOWED_ATOMS for a in mol.GetAtoms())


# ── Lazy-loaded head SMARTS patterns (used by strip_counterions) ──
_head_pats_cache: dict = {}


def _init_head_pats():
    """Compile HEAD_SMARTS patterns once (deferred to avoid circular import)."""
    if _head_pats_cache:
        return
    from ..config import Config
    for h, s in Config().HEAD_SMARTS.items():
        p = Chem.MolFromSmarts(s)
        if p is not None:
            _head_pats_cache[h] = p
