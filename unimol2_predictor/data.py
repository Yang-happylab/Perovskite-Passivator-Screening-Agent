# -*- coding: utf-8 -*-
"""
Mol-ID-aligned dataset interface for the Uni-Mol2 predictor.

Loads virtual-library rows and shared quantum records, aligns entries by mol_id
against a supplied TargetManifest, builds target values with NaN masks,
and enforces eligibility rules.

The caller supplies source rows and shared-cache entries. This module does not
scan the cache or generate conformers.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .config import UNIMOL2_ATOMIC_NUMBERS
from .schemas import SampleRecord, SampleDataset, TargetManifest, DatasetSummary

logger = logging.getLogger(__name__)

# Elements allowed by Uni-Mol2 84M: H, B, C, N, O, F, P, S, Cl, Br, I
_ALLOWED_ATOMIC = set(UNIMOL2_ATOMIC_NUMBERS)
_WANTED_CHARGE = 1


def _check_eligibility(
    smiles: str,
    mol_id: str,
) -> Tuple[bool, Optional[str]]:
    """Return (eligible, reason) for a single SMILES string."""
    if not smiles or not isinstance(smiles, str):
        return False, "parse: empty SMILES"

    try:
        from rdkit import Chem
        mol = Chem.MolFromSmiles(smiles.strip())
        if mol is None:
            return False, "parse: RDKit parse failed"

        Chem.SanitizeMol(mol)

        total_charge = Chem.GetFormalCharge(mol)
        if total_charge != _WANTED_CHARGE:
            return False, f"charge: {total_charge} != {_WANTED_CHARGE}"

        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() not in _ALLOWED_ATOMIC:
                return False, f"elements: atomic number {atom.GetAtomicNum()} not allowed"

        n_radicals = sum(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms())
        if n_radicals > 0:
            return False, f"radical: {n_radicals} unpaired electrons"

        frags = Chem.GetMolFrags(mol, asMols=False)
        if len(frags) > 1:
            return False, f"connectivity: {len(frags)} disconnected fragments"

        return True, None

    except ImportError:
        return True, None
    except Exception as e:
        return False, f"parse: {e}"


def _lookup_cache(
    mol_id: str,
    cache_by_mol_id: Dict[str, dict],
) -> Optional[dict]:
    return cache_by_mol_id.get(mol_id)


def align_dataset(
    pool_rows: List[Dict],
    cache_by_mol_id: Dict[str, dict],
    manifest: TargetManifest,
    mol_id_key: str = "mol_id",
    smiles_key: str = "canonical_smiles",
    head_key: str = "head_type",
    source_key: str = "source",
) -> Tuple[SampleDataset, DatasetSummary]:
    """Align source-free identity rows and cache entries against a TargetManifest.

    Args:
        pool_rows: list of source-free dicts from the current shared quantum
                   cache (must have mol_id, canonical_smiles, head_type)
        cache_by_mol_id: dict mapping mol_id -> shared-cache entry dict
        manifest: a non-provisional TargetManifest with target_names populated
        mol_id_key: column name for mol_id in pool_rows
        smiles_key: column name for SMILES
        head_key: column name for head_type
        source_key: column name for source provenance

    Returns:
        (SampleDataset, DatasetSummary)
    """
    if manifest.is_provisional:
        raise ValueError("Cannot align dataset against a provisional TargetManifest")

    target_names = manifest.target_names
    n_targets = len(target_names)

    samples: List[SampleRecord] = []
    target_rows: List[np.ndarray] = []
    n_excluded_charge = 0
    n_excluded_elements = 0
    n_excluded_parse = 0
    head_counts: Dict[str, int] = {}

    for row in pool_rows:
        mol_id = str(row.get(mol_id_key, ""))
        smiles = str(row.get(smiles_key, ""))
        head_type = int(row.get(head_key, 0) or 0)
        source = str(row.get(source_key, ""))

        eligible, reason = _check_eligibility(smiles, mol_id)
        if not eligible:
            if reason and "charge" in reason:
                n_excluded_charge += 1
            elif reason and "elements" in reason:
                n_excluded_elements += 1
            else:
                n_excluded_parse += 1
            continue

        cache_entry = _lookup_cache(mol_id, cache_by_mol_id)
        target_vals = np.full(n_targets, np.nan, dtype=np.float64)

        if cache_entry is not None:
            props = cache_entry.get("props", {})
            d3d = cache_entry.get("d3d", {})
            cal = cache_entry.get("cal", {})
            for j, name in enumerate(target_names):
                val = None
                for sec in (props, d3d, cal):
                    if name in sec:
                        candidate = sec[name]
                        if isinstance(candidate, (int, float)) and not isinstance(candidate, bool):
                            if np.isfinite(candidate):
                                val = float(candidate)
                                break
                if val is not None:
                    target_vals[j] = val

        samples.append(SampleRecord(
            mol_id=mol_id,
            canonical_smiles=smiles,
            head_type=head_type,
            charge=_WANTED_CHARGE,
            source=source,
        ))
        target_rows.append(target_vals)
        hk = str(head_type)
        head_counts[f"head{hk}"] = head_counts.get(f"head{hk}", 0) + 1

    n_eligible = len(samples)
    if n_eligible == 0:
        raise ValueError("No eligible samples after filtering")

    target_arr = np.array(target_rows, dtype=np.float64)
    target_mask = np.isfinite(target_arr)
    coverage = float(np.mean(target_mask)) if target_mask.size > 0 else 0.0

    summary = DatasetSummary(
        n_samples=len(pool_rows),
        n_eligible=n_eligible,
        n_excluded_charge=n_excluded_charge,
        n_excluded_elements=n_excluded_elements,
        n_excluded_parse=n_excluded_parse,
        n_target_cols=n_targets,
        target_names=target_names,
        target_coverage_fraction=coverage,
        head_counts=head_counts,
    )

    logger.info(
        "Dataset aligned: %d/%d eligible, targets=%d, coverage=%.1f%%",
        n_eligible, len(pool_rows), n_targets, coverage * 100,
    )

    return SampleDataset(
        samples=samples,
        target_names=target_names,
        target_values=target_arr,
        target_mask=target_mask,
        sample_ids=[s.mol_id for s in samples],
    ), summary
