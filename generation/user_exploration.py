"""Private user-exploration records and explicitly confirmed enrichment.

The user-exploration index is not a molecular library. It never participates
in pool construction, training certification, model fitting, releases, or
recommendations. It stores a minimal identity and last-prediction view. Formal
enrichment first calculates into the reusable quantum sandbox and only then,
after explicit confirmation, promotes one complete result to the calculation cache.
"""

from __future__ import annotations

import datetime as dt
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from ..paths import user_exploration_index_path
from .molecule_identity import is_molecule_id
from .quantum_sandbox import QuantumSandbox
from .quantum_cache import is_prediction_ready
from .shared_quantum_calculation_service import QuantumCandidate, SharedQuantumCalculationService


EXPLORATION_SCHEMA = "user_exploration_index_v1"
DEFAULT_EXPLORATION_SANDBOX_ID = "user_exploration"


@dataclass(frozen=True)
class ExplorationIdentity:
    mol_id: str
    canonical_smiles: str
    head_type: int


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


class UserExplorationStore:
    """Small private index for explicit workstation exploration choices."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or user_exploration_index_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS explored_molecules (
                    mol_id TEXT PRIMARY KEY,
                    canonical_smiles TEXT NOT NULL,
                    head_type INTEGER NOT NULL CHECK(head_type IN (1, 2, 3, 4)),
                    first_seen_at TEXT NOT NULL,
                    last_seen_at TEXT NOT NULL,
                    origin TEXT NOT NULL,
                    last_route TEXT,
                    screening_only INTEGER,
                    strength REAL,
                    stability_auc REAL,
                    prediction_at TEXT
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_explored_last_seen "
                "ON explored_molecules(last_seen_at DESC)"
            )

    @staticmethod
    def identity_from_validation(validation: Any) -> ExplorationIdentity:
        canonical = str(
            getattr(validation, "corrected_smiles", None)
            or getattr(validation, "canonical_smiles", "")
        ).strip()
        mol_id = str(getattr(validation, "mol_id", "")).strip()
        head_type = int(getattr(validation, "head_type", 0))
        if not canonical or not is_molecule_id(mol_id) or head_type not in (1, 2, 3, 4):
            raise ValueError("A validated current +1 cation identity is required")
        return ExplorationIdentity(mol_id, canonical, head_type)

    @staticmethod
    def identity_from_result(result: dict[str, Any]) -> ExplorationIdentity:
        info = result.get("input", {}) if isinstance(result, dict) else {}
        if not isinstance(info, dict):
            raise ValueError("Prediction result lacks input identity")
        canonical = str(
            info.get("canonical_cation_smiles") or info.get("canonical_smiles") or ""
        ).strip()
        mol_id = str(info.get("mol_id") or "").strip()
        head_type = int(info.get("head_type") or 0)
        if not canonical or not is_molecule_id(mol_id) or head_type not in (1, 2, 3, 4):
            raise ValueError("Prediction result lacks a validated current identity")
        return ExplorationIdentity(mol_id, canonical, head_type)

    def record_identity(self, identity: ExplorationIdentity, *, origin: str) -> None:
        now = _utc_now()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO explored_molecules (
                    mol_id, canonical_smiles, head_type, first_seen_at,
                    last_seen_at, origin
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(mol_id) DO UPDATE SET
                    canonical_smiles=excluded.canonical_smiles,
                    head_type=excluded.head_type,
                    last_seen_at=excluded.last_seen_at,
                    origin=excluded.origin
                """,
                (identity.mol_id, identity.canonical_smiles, identity.head_type, now, now, origin),
            )

    def record_prediction(self, result: dict[str, Any], *, origin: str) -> ExplorationIdentity:
        identity = self.identity_from_result(result)
        predictions = result.get("predictions", {})
        if not isinstance(predictions, dict):
            predictions = {}
        strength = predictions.get("Strength", {})
        stability = predictions.get("Stability_AUC", {})
        strength_mean = strength.get("mean") if isinstance(strength, dict) else None
        stability_mean = stability.get("mean") if isinstance(stability, dict) else None
        now = _utc_now()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO explored_molecules (
                    mol_id, canonical_smiles, head_type, first_seen_at,
                    last_seen_at, origin, last_route, screening_only, strength,
                    stability_auc, prediction_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(mol_id) DO UPDATE SET
                    canonical_smiles=excluded.canonical_smiles,
                    head_type=excluded.head_type,
                    last_seen_at=excluded.last_seen_at,
                    origin=excluded.origin,
                    last_route=excluded.last_route,
                    screening_only=excluded.screening_only,
                    strength=excluded.strength,
                    stability_auc=excluded.stability_auc,
                    prediction_at=excluded.prediction_at
                """,
                (
                    identity.mol_id, identity.canonical_smiles, identity.head_type,
                    now, now, origin, str(result.get("route") or "unknown"),
                    int(bool(result.get("screening_only"))), strength_mean,
                    stability_mean, now,
                ),
            )
        return identity

    def list_records(self, *, limit: int = 250) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT mol_id, canonical_smiles, head_type, origin, last_route,
                       screening_only, strength, stability_auc, prediction_at,
                       last_seen_at
                FROM explored_molecules
                ORDER BY last_seen_at DESC, mol_id ASC LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_record(self, mol_id: str) -> bool:
        """Remove only the private exploration index row, never scientific assets."""
        if not is_molecule_id(mol_id):
            raise ValueError("Invalid exploration identity")
        with self._connect() as connection:
            cursor = connection.execute("DELETE FROM explored_molecules WHERE mol_id = ?", (mol_id,))
            return cursor.rowcount > 0

    def get_record(self, mol_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM explored_molecules WHERE mol_id = ?", (str(mol_id),)
            ).fetchone()
        return dict(row) if row is not None else None


def _quantum_candidate(identity: ExplorationIdentity) -> QuantumCandidate:
    return QuantumCandidate(
        canonical_smiles=identity.canonical_smiles,
        head_type=identity.head_type,
        mol_id=identity.mol_id,
    ).normalized()


def _exploration_sandbox(sandbox_id: str = DEFAULT_EXPLORATION_SANDBOX_ID) -> QuantumSandbox:
    sandbox = QuantumSandbox(sandbox_id)
    sandbox.create()
    return sandbox


def formal_enrichment_plan(
    identity: ExplorationIdentity,
    *,
    sandbox_id: str = DEFAULT_EXPLORATION_SANDBOX_ID,
) -> dict[str, Any]:
    """Return a read-only cache plan through the reusable exploration sandbox."""
    sandbox = _exploration_sandbox(sandbox_id)
    plan = sandbox.plan([_quantum_candidate(identity)])
    return {
        "schema": EXPLORATION_SCHEMA,
        "mol_id": identity.mol_id,
        "sandbox_id": sandbox.paths.sandbox_id,
        "valid_cached": int(plan["valid_cached"]),
        "tombstoned": int(plan["tombstoned"]),
        "to_calculate": int(plan["to_calculate"]),
        "requires_quantum_write": bool(plan["to_calculate"]),
        "formal_cache_write": False,
    }


def enrich_user_exploration(
    identity: ExplorationIdentity,
    *,
    confirmed: bool = False,
    service: SharedQuantumCalculationService | None = None,
    calculator: Any = None,
    sandbox_id: str = DEFAULT_EXPLORATION_SANDBOX_ID,
    promote: bool = True,
    stage_callback=None,
) -> dict[str, Any]:
    """Calculate in a reusable sandbox and optionally promote to the calculation cache.

    ``service`` is retained only as a compatibility guard.  Injecting a
    service would make it possible to bypass the sandbox's write boundary, so
    callers must use the sandbox-owned service instead.
    """
    if not confirmed:
        raise PermissionError("Formal enrichment requires an explicit local user confirmation")
    if service is not None:
        raise ValueError(
            "service injection is not supported for formal enrichment; use the reusable sandbox"
        )
    sandbox = _exploration_sandbox(sandbox_id)
    candidate = _quantum_candidate(identity)
    stats = sandbox.calculate([candidate], calculator=calculator, limit=1, stage_callback=stage_callback)
    result = {
        "schema": EXPLORATION_SCHEMA,
        "mol_id": identity.mol_id,
        "sandbox_id": sandbox.paths.sandbox_id,
        "processed": int(stats.processed),
        "cached": int(stats.cached),
        "computed": int(stats.computed),
        "stored": int(stats.stored),
        "failed": int(stats.failed),
        "tombstoned": int(stats.tombstoned),
        "formal_cache_write": False,
    }
    if stats.failed or stats.tombstoned:
        return result
    formal_entry = sandbox.formal_cache.lookup(identity.canonical_smiles)
    if formal_entry is not None and is_prediction_ready(formal_entry):
        result['promotion'] = {'status': 'already_formal', 'formal_cache_write': False}
        return result
    promotion = sandbox.promote(candidate, execute=promote)
    result["promotion"] = promotion
    result["formal_cache_write"] = bool(promotion.get("formal_cache_write"))
    return result


def _intact_primary_ammonium_r_group(smiles):
    """Exploration-only gate: one terminal NH3+ and the entire remaining tail."""
    from rdkit import Chem
    from .rgroup_transplant import extract_r_group_head1, filter_r_group
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        return None
    heads = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 7 and a.GetFormalCharge() == 1]
    if len(heads) != 1:
        return None
    head = heads[0]
    neighbors = [a for a in head.GetNeighbors() if a.GetAtomicNum() > 1]
    if head.IsInRing() or head.GetTotalNumHs(includeNeighbors=True) != 3 or len(neighbors) != 1 or neighbors[0].GetAtomicNum() != 6:
        return None
    groups = extract_r_group_head1(smiles)
    if len(groups) != 1 or not filter_r_group(groups[0]):
        return None
    tail = Chem.MolFromSmiles(groups[0])
    if tail is None or sum(a.GetAtomicNum() > 1 for a in tail.GetAtoms()) != mol.GetNumHeavyAtoms() - 1:
        return None
    return groups[0]


def generate_random_exploration_candidates(
    *, cfg: Any = None, version: str | None = None
) -> list[dict[str, Any]]:
    """Generate one ammonium and its 2/3/4-head variants without cache writes."""
    from .generate_library import generate_one_mollama_ammonium
    from .rgroup_transplant import assemble_for_head, extract_r_group_head1, filter_r_group, _init_head_smarts

    if cfg is None:
        from ..config import Config
        cfg = Config()
    _init_head_smarts(cfg)
    for attempt in range(5):
        head1 = generate_one_mollama_ammonium(cfg=cfg, version=version)
        group = _intact_primary_ammonium_r_group(head1["canonical_smiles"])
        if group is None:
            continue
        candidates = [dict(head1, origin="random_mollama", exploration_r_group=group)]
        seen = {str(head1["canonical_smiles"])}
        for head_type in (2, 3, 4):
            records = assemble_for_head([group], head_type, cfg, seen=seen, target_n=1)
            if not records:
                break
            candidates.append(dict(records[0], origin="random_mollama_rgroup", exploration_r_group=group))
        if len(candidates) == 4:
            return candidates
    raise RuntimeError("No transferable R-NH3+ four-head family after 5 samples; try random exploration again. No small-fragment fallback was used.")
