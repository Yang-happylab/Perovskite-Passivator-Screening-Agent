# -*- coding: utf-8 -*-
"""
R-group transplant: MoLlama head1 R-groups → head2/3/4 template assembly.

Extracts R-group substituents from MoLlama-generated ammonium molecules,
then attaches them to amidine/guanidine/biguanidine templates.  Requires
no new model training — reuses MoLlama's 960M chemical intuition through
the R-groups it generates.

Usage:
    python -m pool_bo.generation.rgroup_transplant           # generate (skip if cached)
    python -m pool_bo.generation.rgroup_transplant --force   # force re-generate
"""

import json
import logging
import os
import random
from typing import Dict

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

from .smiles_utils import (
    make_chloride_salt_smiles,
    classify_head_from_mol,
    is_mono_salt,
    is_organic,
    _get_smarts_pattern,
)
from .molecule_identity import molecule_id
from .generation_quota import current_generation_quota
from ..paths import source_cache_path

logger = logging.getLogger(__name__)

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_SCRIPT_DIR)
_MOLLAMA_CACHE = str(source_cache_path("mollama_generated.json"))
_RGROUP_CACHE = str(source_cache_path("rgroup_generated.json"))

_ALLOWED_ATOMS = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53}
_EXCLUDED_R_SMILES = {'[*]', '[H][*]', '[*][H]'}


def _normalize_r_star(smiles):
    """Normalise dummy atom to bracketed [*] form.

    RDKit canonical SMILES represents dummy atoms as bare *.
    We normalise to [*] so that downstream string-based operations
    (replace, count, MW estimation) work consistently.
    """
    if smiles == '*':
        return '[*]'
    result = []
    i = 0
    n = len(smiles)
    while i < n:
        if smiles[i] == '[':
            j = smiles.index(']', i)
            result.append(smiles[i:j+1])
            i = j + 1
        elif smiles[i] == '*':
            result.append('[*]')
            i += 1
        else:
            result.append(smiles[i])
            i += 1
    return ''.join(result)


def extract_r_group_head1(cation_smiles):
    """Extract R-group from R-[NH3+] ammonium.

    Uses RDKit FragmentOnBonds to cut the N+–C bond.  The fragment
    NOT containing N+ is the R-group, automatically capped with [*]
    (dummy atom) at the cut site.

    Returns list of R-group SMILES strings.
    """
    mol = Chem.MolFromSmiles(cation_smiles)
    if mol is None:
        return []

    n_pattern = Chem.MolFromSmarts('[N+;X4]')
    matches = mol.GetSubstructMatches(n_pattern)
    if not matches:
        return []

    r_groups = []
    for match in matches:
        n_idx = match[0]
        n_atom = mol.GetAtomWithIdx(n_idx)
        for neighbor in n_atom.GetNeighbors():
            if neighbor.GetAtomicNum() == 6:
                bond = mol.GetBondBetweenAtoms(n_idx, neighbor.GetIdx())
                bond_idx = bond.GetIdx()

                frag_mol = Chem.FragmentOnBonds(mol, [bond_idx],
                                                  addDummies=True)
                frags = Chem.GetMolFrags(frag_mol, asMols=True)
                for frag in frags:
                    if any(a.GetFormalCharge() == 1
                           for a in frag.GetAtoms()):
                        continue
                    for a in frag.GetAtoms():
                        a.SetIsotope(0)
                        a.SetAtomMapNum(0)
                    r_smi = Chem.MolToSmiles(frag, canonical=True)
                    r_smi = _normalize_r_star(r_smi)
                    if r_smi not in _EXCLUDED_R_SMILES:
                        r_groups.append(r_smi)
    return r_groups


def filter_r_group(r_smiles, max_mw=300.0):
    """Validate a single R-group SMILES.

    Requirements:
      - Exactly one '*' (attachment point)
      - MW (counting '*' as H) < max_mw
      - No N+ (not a head fragment)
      - Only organic atoms (C/H/N/O/F/S/P/Cl/Br)
      - At least one non-*, non-H heavy atom
    """
    r_smiles = _normalize_r_star(r_smiles)
    if r_smiles.count('[*]') != 1:
        return False

    mol = Chem.MolFromSmiles(r_smiles)
    if mol is None:
        return False

    r_no_star = r_smiles.replace('[*]', '[H]')
    mol2 = Chem.MolFromSmiles(r_no_star)
    if mol2 is None:
        return False
    mw = Descriptors.MolWt(mol2)
    if mw < 1.0 or mw > max_mw:
        return False

    if any(a.GetFormalCharge() == 1 for a in mol.GetAtoms()):
        return False

    if not all(a.GetAtomicNum() in _ALLOWED_ATOMS
               or a.GetAtomicNum() == 0   # dummy atom *
               for a in mol.GetAtoms()):
        return False

    heavy = sum(1 for a in mol.GetAtoms()
                if a.GetSymbol() != '*' and a.GetAtomicNum() != 1)
    if heavy < 1:
        return False

    reactive_smarts = ['C(=O)Cl', 'C(=O)OC(=O)', 'S(=O)(=O)Cl']
    for p in reactive_smarts:
        pat = Chem.MolFromSmarts(p)
        if pat is not None and mol.HasSubstructMatch(pat):
            return False

    return True


def _assemble_single_site(template, r_groups, head_id, cfg, seen, target_n):
    """Assemble molecules from a single-[*] template.

    Substitutes each R-group into the template, validates, and collects
    valid molecules up to target_n.
    """
    results = []
    for r_raw in r_groups:
        if len(results) >= target_n:
            break

        r_clean = r_raw.replace('[*]', '')
        product = template.replace('[*]', r_clean)

        mol = Chem.MolFromSmiles(product)
        if mol is None:
            continue

        try:
            Chem.SanitizeMol(mol)
        except Exception:
            continue

        mol = Chem.RemoveHs(mol)
        canonical = Chem.MolToSmiles(mol, canonical=True)
        if canonical in seen:
            continue

        mw = Descriptors.MolWt(mol)
        if mw < cfg.MW_MIN or mw > cfg.MW_MAX:
            continue

        detected = _classify_head_fast(canonical)
        if detected != head_id:
            continue

        if _count_n_plus(mol) != 1:
            continue
        if not is_mono_salt(canonical, cfg.HEAD_SMARTS, cfg.MAX_N_PLUS):
            continue

        if not all(a.GetAtomicNum() in _ALLOWED_ATOMS
                   for a in mol.GetAtoms()):
            continue

        seen.add(canonical)
        results.append({
            "mol_id": molecule_id(canonical),
            "smiles": canonical,
            "canonical_smiles": canonical,
            "source": "rgroup_transplant",
            "head": head_id,
            "head_type": head_id,
            "MW": mw,
            "salt_smiles": make_chloride_salt_smiles(canonical),
        })

    return results


def _assemble_dual_site(template, r_groups, head_id, cfg, seen, target_n,
                        max_pairs):
    """Assemble molecules from a double-[*] template.

    For each R1×R2 pair: checks MW pre-filter, substitutes both
    attachment points, validates, and collects up to target_n.
    Random sampling caps the number of pairs tried.
    """
    from rdkit import Chem as Chem2

    r_mw = {}
    for r in r_groups:
        m = Chem2.MolFromSmiles(r.replace('[*]', '[H]'))
        r_mw[r] = Descriptors.MolWt(m) if m else 300.0

    core_smi = template.replace('[*]', '[H]').replace('[*]', '[H]')
    core_mol = Chem2.MolFromSmiles(core_smi)
    core_mw = Descriptors.MolWt(core_mol) if core_mol else 0.0

    pairs = []
    for r1 in r_groups:
        for r2 in r_groups:
            est_mw = core_mw + r_mw.get(r1, 0) + r_mw.get(r2, 0)
            if est_mw <= cfg.MW_MAX + 50:
                pairs.append((r1, r2))

    if len(pairs) > max_pairs:
        pairs = random.sample(pairs, max_pairs)

    results = []
    for r1, r2 in pairs:
        if len(results) >= target_n:
            break

        product = template
        product = product.replace('[*]', r1.replace('[*]', ''), 1)
        product = product.replace('[*]', r2.replace('[*]', ''), 1)

        mol = Chem.MolFromSmiles(product)
        if mol is None:
            continue

        try:
            Chem.SanitizeMol(mol)
        except Exception:
            continue

        mol = Chem.RemoveHs(mol)
        canonical = Chem.MolToSmiles(mol, canonical=True)
        if canonical in seen:
            continue

        mw = Descriptors.MolWt(mol)
        if mw < cfg.MW_MIN or mw > cfg.MW_MAX:
            continue

        detected = _classify_head_fast(canonical)
        if detected != head_id:
            continue

        if _count_n_plus(mol) != 1:
            continue
        if not is_mono_salt(canonical, cfg.HEAD_SMARTS, cfg.MAX_N_PLUS):
            continue

        if not all(a.GetAtomicNum() in _ALLOWED_ATOMS
                   for a in mol.GetAtoms()):
            continue

        seen.add(canonical)
        results.append({
            "mol_id": molecule_id(canonical),
            "smiles": canonical,
            "canonical_smiles": canonical,
            "source": "rgroup_transplant",
            "head": head_id,
            "head_type": head_id,
            "MW": mw,
            "salt_smiles": make_chloride_salt_smiles(canonical),
        })

    return results


# ── Pre-compiled SMARTS for fast inline classification ────
# Head SMARTS sourced from config (single source of truth).  Initialised by
# run_rgroup_transplant() via _init_head_smarts(); until then falls back to a
# safe default so module import never fails.
_HEAD_SMARTS_DICT: Dict[int, str] = {
    2: "[NH2+]=C",
    3: "NC(=[NH2+])N",
    4: "N~C(~N)~N~C(~N)~N",
}


def _init_head_smarts(cfg) -> None:
    """Populate _HEAD_SMARTS_DICT from cfg.HEAD_SMARTS (called once per run)."""
    global _HEAD_SMARTS_DICT
    if cfg is not None and getattr(cfg, "HEAD_SMARTS", None):
        # Only keep the heads we classify here (2/3/4); head1 is never assembled
        _HEAD_SMARTS_DICT = {h: cfg.HEAD_SMARTS[h] for h in (2, 3, 4) if h in cfg.HEAD_SMARTS}


def _classify_head_fast(canonical_smiles):
    """Fast head-type classification (2/3/4) via cached compiled SMARTS.

    Checks 4→3→2 (skips 1 because this module only assembles head2/3/4).
    """
    mol = Chem.MolFromSmiles(canonical_smiles)
    if mol is None:
        return 0
    return classify_head_from_mol(mol, _HEAD_SMARTS_DICT, only_heads=[4, 3, 2])


def _count_n_plus(mol):
    """Count [N+] atoms in an RDKit Mol (already parsed)."""
    pat = _get_smarts_pattern("[N+]")
    if pat is None:
        return 0
    matches = mol.GetSubstructMatches(pat)
    return len(matches) if matches else 0


def assemble_for_head(r_groups, head_id, cfg, seen=None, target_n=None):
    """Assemble head2/3/4 molecules from R-groups + templates.

    Iterates over HEAD_CORE_TEMPLATES and HEAD_CORE_TEMPLATES_EXTRA for
    the given head_id.  Single-[*] templates try every R-group; dual-[*]
    templates sample R1×R2 pairs capped at max_pairs.
    """
    core = cfg.HEAD_CORE_TEMPLATES.get(head_id, "")
    templates = [core] if core and '[*]' in core else []
    for extra in cfg.HEAD_CORE_TEMPLATES_EXTRA.get(head_id, []):
        if extra and '[*]' in extra and extra not in templates:
            templates.append(extra)

    if not templates:
        logger.warning("No templates for head %d", head_id)
        return []

    if target_n is None:
        target_n = current_generation_quota(cfg).per_head
    max_pairs = getattr(cfg, "RGROUP_MAX_PAIR_SAMPLES", 20000)

    all_results = []
    seen = set() if seen is None else seen

    for template in templates:
        n_sites = template.count("[*]")

        if n_sites == 1:
            head_results = _assemble_single_site(
                template, r_groups, head_id, cfg, seen,
                target_n - len(all_results))
            all_results.extend(head_results)

        elif n_sites == 2:
            head_results = _assemble_dual_site(
                template, r_groups, head_id, cfg, seen,
                target_n - len(all_results), max_pairs)
            all_results.extend(head_results)

        if len(all_results) >= target_n:
            break

    return all_results[:target_n]


def _load_mollama_cache():
    """Load MoLlama generated molecules from JSON cache."""
    if not os.path.isfile(_MOLLAMA_CACHE):
        return []

    with open(_MOLLAMA_CACHE, "r", encoding="utf-8") as f:
        records = json.load(f)
    return records


def _validated_existing_record(rec, cfg):
    smi = rec.get("canonical_smiles", rec.get("smiles", ""))
    if not isinstance(smi, str) or not smi.strip():
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    if not is_organic(canonical):
        return None
    mw = Descriptors.MolWt(mol)
    if mw < cfg.MW_MIN or mw > cfg.MW_MAX:
        return None
    head = classify_head_from_mol(
        mol, cfg.HEAD_SMARTS, only_heads=[4, 3, 2])
    if head not in (2, 3, 4):
        return None
    if not is_mono_salt(canonical, cfg.HEAD_SMARTS, cfg.MAX_N_PLUS):
        return None
    retained = dict(rec)
    retained.update({
        "mol_id": molecule_id(canonical),
        "smiles": canonical,
        "canonical_smiles": canonical,
        "source": "rgroup_transplant",
        "head": int(head),
        "head_type": int(head),
        "MW": mw,
        "salt_smiles": make_chloride_salt_smiles(canonical),
    })
    retained.setdefault("generation_version", "retained_current_validation")
    return retained


def run_rgroup_transplant(cfg=None, force=False):
    """Main entry point: extract R-groups + assemble head2/3/4.

    Idempotent — skips if rgroup_generated.json exists and is fresh
    (unless --force).
    """
    if cfg is None:
        from ..config import Config
        cfg = Config()

    # Sync head SMARTS from config (single source of truth)
    _init_head_smarts(cfg)

    quota_plan = current_generation_quota(cfg)
    target_per_head = quota_plan.per_head
    logger.info(
        "Generation quota: target_total=%d existing=%d deficit=%d per_head=%d",
        quota_plan.target_total,
        quota_plan.existing_count,
        quota_plan.deficit,
        target_per_head,
    )
    if target_per_head == 0:
        logger.info("Generation quota already satisfied; preserving R-group cache")
        return False

    os.makedirs(os.path.dirname(_RGROUP_CACHE), exist_ok=True)

    mollama_records = _load_mollama_cache()
    if not mollama_records:
        logger.error("MoLlama cache not found or empty at %s — "
                     "run generate_library first", _MOLLAMA_CACHE)
        return False

    logger.info("Loaded %d MoLlama molecules", len(mollama_records))

    all_r_groups = []
    n_head1 = 0
    for rec in mollama_records:
        smi = rec.get("canonical_smiles", rec.get("smiles", ""))
        head = int(rec.get("head", rec.get("head_type", 0)))
        if head == 1:
            n_head1 += 1
            rgs = extract_r_group_head1(smi)
            all_r_groups.extend(rgs)

    logger.info("MoLlama head1 molecules: %d", n_head1)
    logger.info("Extracted %d raw R-groups", len(all_r_groups))

    max_mw = getattr(cfg, "RGROUP_MAX_MW", 300.0)
    all_r_groups = list(dict.fromkeys(all_r_groups))
    all_r_groups = [r for r in all_r_groups if filter_r_group(r, max_mw)]
    logger.info("After filtering: %d unique R-groups (MW < %.0f)",
                len(all_r_groups), max_mw)

    if len(all_r_groups) < 10:
        logger.error("Too few valid R-groups (%d) — nothing to assemble",
                     len(all_r_groups))
        return False

    retained_by_head = {2: [], 3: [], 4: []}
    seen = set()
    rejected = 0
    if not force and os.path.isfile(_RGROUP_CACHE):
        try:
            with open(_RGROUP_CACHE, "r", encoding="utf-8") as handle:
                old_records = json.load(handle)
            for record in old_records:
                retained = _validated_existing_record(record, cfg)
                if retained is None:
                    rejected += 1
                    continue
                canonical = retained["canonical_smiles"]
                head = int(retained["head_type"])
                if canonical not in seen:
                    retained_by_head[head].append(retained)
                    seen.add(canonical)
            logger.info(
                "Incremental R-group: retained=%d rejected=%d",
                sum(len(rows) for rows in retained_by_head.values()),
                rejected,
            )
        except Exception as exc:
            logger.warning("Failed to load old R-group cache: %s", exc)

    all_results = []
    for head_id in [2, 3, 4]:
        retained = retained_by_head[head_id]
        target = len(retained) + target_per_head
        missing = max(0, target - len(retained))
        generated = assemble_for_head(
            all_r_groups, head_id, cfg, seen=seen, target_n=missing
        ) if missing else []
        for record in generated:
            record["generation_version"] = getattr(
                cfg, "MOLLAMA_MODEL_VERSION", "production")
        all_results.extend(retained)
        all_results.extend(generated)
        logger.info(
            "  Head %d: retained=%d generated=%d target=%d",
            head_id, len(retained), len(generated), target,
        )

    df = pd.DataFrame(all_results) if all_results else pd.DataFrame()
    if len(df) > 0 and "canonical_smiles" in df.columns:
        df = df.drop_duplicates(subset=["canonical_smiles"])

    logger.info("R-group transplant: %d total molecules (before dedup %d)",
                len(df), len(all_results))

    with open(_RGROUP_CACHE, "w", encoding="utf-8") as f:
        json.dump(df.to_dict(orient="records"), f, ensure_ascii=False)

    logger.info("Saved %d molecules → %s", len(df), _RGROUP_CACHE)
    for h in [2, 3, 4]:
        n = (df["head"] == h).sum() if len(df) > 0 else 0
        logger.info("  Head %d: %d", h, n)

    return True


def main():
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(message)s")

    import argparse
    parser = argparse.ArgumentParser(
        description="R-group transplant from MoLlama head1")
    parser.add_argument("--force", action="store_true",
                        help="Force re-generate from scratch")
    args = parser.parse_args()

    run_rgroup_transplant(force=args.force)


if __name__ == "__main__":
    main()
