"""Shared generated-library quota planning."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
import pandas as pd

from ..paths import virtual_library_path
from .molecule_identity import molecule_id


@dataclass(frozen=True)
class GenerationQuotaPlan:
    """Quota derived from all current valid stable identities."""

    target_total: int
    existing_count: int
    deficit: int
    per_head: int

    @property
    def planned_generated_total(self) -> int:
        return self.per_head * 4


def plan_generation_quota(target_total: int, existing_count: int) -> GenerationQuotaPlan:
    """Split the remaining total-library deficit equally over four heads."""
    if target_total < 0:
        raise ValueError("target_total must be non-negative")
    if existing_count < 0:
        raise ValueError("existing_count must be non-negative")

    deficit = max(0, target_total - existing_count)
    return GenerationQuotaPlan(
        target_total=target_total,
        existing_count=existing_count,
        deficit=deficit,
        per_head=ceil(deficit / 4),
    )


def _existing_pool_ids(cfg) -> set[str]:
    """Return current final-pool identities, excluding experimental molecules."""
    from .build_library import _load_experimental_molecule_ids

    path = virtual_library_path()
    if not path.is_file():
        return set()
    pool = pd.read_csv(path, encoding="utf-8-sig")
    if "canonical_smiles" not in pool.columns:
        return set()
    experimental_ids = _load_experimental_molecule_ids(cfg)
    identities: set[str] = set()
    for smiles in pool["canonical_smiles"].dropna().astype(str):
        try:
            identity = molecule_id(smiles)
        except ValueError:
            continue
        if identity not in experimental_ids:
            identities.add(identity)
    return identities


def current_generation_quota(cfg) -> GenerationQuotaPlan:
    """Derive a quota from valid current sources plus retained pool survivors.

    Existing valid MoLlama and R-group records are pool survivors and must
    count toward the target.  They are not reclassified as expendable merely
    because their original source cache predates the current generator.
    """
    from .build_library import build_virtual_library

    base_library = build_virtual_library(
        cfg,
        include_generated=True,
        include_model_generated=False,
        # Do not reconcile an old final pool into the current source baseline.
        existing_df=pd.DataFrame(),
    )
    source_ids = set(base_library["mol_id"].tolist())
    existing_ids = source_ids | _existing_pool_ids(cfg)
    return plan_generation_quota(int(cfg.POOL_TARGET_TOTAL), len(existing_ids))
