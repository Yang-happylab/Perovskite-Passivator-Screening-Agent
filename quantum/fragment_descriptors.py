"""One head/tail descriptor contract for every raw quantum result.

An empty tail is a real molecular topology, not missing computation.  Additive
tail descriptors and empty-set extrema therefore use the explicit project
representation value 0 together with ``fragment_tail_present=0``.  Bounded
head/total fractions are used for both ordinary and empty-tail molecules.
"""

from __future__ import annotations

import math
from collections.abc import Mapping


FRAGMENT_DESCRIPTOR_SCHEMA = "head_tail_fraction_v2"
LEGACY_RATIO_KEYS = frozenset({"mwfn_Vol_ratio", "mwfn_Pol_ratio"})
VOLPOL_DESCRIPTOR_KEYS = frozenset({
    "mwfn_Vol_head",
    "mwfn_Vol_tail",
    "mwfn_Vol_head_fraction",
    "mwfn_Vol_total",
    "mwfn_Pol_head",
    "mwfn_Pol_tail",
    "mwfn_Pol_head_fraction",
    "mwfn_Pol_total",
})
EMPTY_TAIL_ZERO_KEYS = frozenset({
    "xtb_Charge_tail_sum",
    "mwfn_ADCH_tail_sum",
    "mwfn_ADCH_tail_min",
    "mwfn_f_plus_tail_max",
    "mwfn_Dualf_tail_max",
})


def _finite(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def normalize_fragment_descriptors(
    values: Mapping[str, object] | None,
    *,
    head_atom_count: int,
    tail_atom_count: int,
    strict: bool = True,
) -> dict:
    """Return raw properties under the active head/tail schema.

    ``head_atom_count`` and ``tail_atom_count`` include explicit hydrogens and
    must come from the same deterministic partition used by xTB/Multiwfn.
    """
    head_atom_count = int(head_atom_count)
    tail_atom_count = int(tail_atom_count)
    if head_atom_count < 1 or tail_atom_count < 0:
        raise ValueError("Invalid head/tail atom counts")

    result = dict(values or {})
    for key in LEGACY_RATIO_KEYS:
        result.pop(key, None)

    empty_tail = tail_atom_count == 0
    for stem in ("Vol", "Pol"):
        head_key = f"mwfn_{stem}_head"
        tail_key = f"mwfn_{stem}_tail"
        total_key = f"mwfn_{stem}_total"
        fraction_key = f"mwfn_{stem}_head_fraction"
        head = result.get(head_key)
        tail = result.get(tail_key)
        total = result.get(total_key)

        if empty_tail:
            if _finite(head) and _finite(total):
                tolerance = max(1e-6, 1e-6 * max(abs(float(head)), abs(float(total))))
                if strict and abs(float(head) - float(total)) > tolerance:
                    raise ValueError(
                        f"Empty-tail {stem} partition is inconsistent: "
                        f"head={head}, total={total}"
                    )
            if _finite(total):
                result[head_key] = float(total)
            elif _finite(head):
                result[total_key] = float(head)
            result[tail_key] = 0.0

        head = result.get(head_key)
        total = result.get(total_key)
        if _finite(head) and _finite(total) and abs(float(total)) > 1e-12:
            fraction = float(head) / float(total)
            if strict and not (-1e-8 <= fraction <= 1.0 + 1e-8):
                raise ValueError(
                    f"Invalid {stem} head fraction: head={head}, total={total}"
                )
            result[fraction_key] = min(1.0, max(0.0, fraction))

    if empty_tail:
        for key in EMPTY_TAIL_ZERO_KEYS:
            result[key] = 0.0

    result["fragment_head_atom_count"] = head_atom_count
    result["fragment_tail_atom_count"] = tail_atom_count
    result["fragment_tail_present"] = int(not empty_tail)
    return result


def fragment_partition_for_smiles(smiles: str, head_type: int) -> tuple[set[int], set[int]]:
    """Return the canonical explicit-H partition for one computational SMILES."""
    from rdkit import Chem

    from .xtb_properties import _match_head_tail_indices

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES for fragment partition: {smiles[:120]}")
    mol_h = Chem.AddHs(mol)
    head_set, tail_set = _match_head_tail_indices(mol_h, int(head_type))
    if not head_set:
        raise ValueError("Supported cation has no deterministic head partition")
    return head_set, tail_set


def normalize_fragment_descriptors_for_smiles(
    values: Mapping[str, object] | None,
    *,
    smiles: str,
    head_type: int,
    strict: bool = True,
) -> dict:
    head_set, tail_set = fragment_partition_for_smiles(smiles, head_type)
    return normalize_fragment_descriptors(
        values,
        head_atom_count=len(head_set),
        tail_atom_count=len(tail_set),
        strict=strict,
    )
