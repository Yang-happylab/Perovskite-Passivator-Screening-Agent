# -*- coding: utf-8 -*-
"""Experimental-source identity index for the unified molecular namespace.

The measured training table remains an immutable input.  This module writes
only a small source/identity index; no measured targets or quantum properties
are copied into it.  Repair and cache coverage use this index to recognize
experimental molecules; raw quantum records remain in the shared cache.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
from pathlib import Path
from typing import Callable

import pandas as pd

from ..config import Config
from ..paths import experimental_identity_index_path, training_data_path
from .molecule_identity import canonical_identity_smiles, molecule_id
from .shared_quantum_calculation_service import SharedQuantumCalculationService
from .smiles_utils import classify_cationic_head_type, is_mono_salt, validate_detached_counterions


INDEX_COLUMNS = (
    "experimental_id",
    "mol_id",
    "canonical_smiles",
    "head_type",
    "training_data_sha256",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_training_table(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except (UnicodeDecodeError, pd.errors.ParserError):
        return pd.read_excel(path, engine="openpyxl")


def build_experimental_identity_index(
    frame: pd.DataFrame | None = None,
    *,
    source_path: str | Path | None = None,
    cfg: Config | None = None,
) -> pd.DataFrame:
    """Build one source-row mapping under the current ``mol_id`` contract."""
    cfg = cfg or Config()
    path = Path(source_path) if source_path is not None else training_data_path()
    frame = (_read_training_table(path) if frame is None else frame).reset_index(drop=True)
    required = [cfg.ID_COL, cfg.SMILES_COL, cfg.HEAD_COL]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Training data is missing identity columns: {missing}")

    source_hash = _sha256(path)
    rows: list[dict] = []
    errors: list[str] = []
    bad_ids = frame[cfg.ID_COL].isna() | frame[cfg.ID_COL].duplicated(keep=False)
    for row_index, row in frame.iterrows():
        if bad_ids.loc[row_index] or not str(row[cfg.ID_COL]).strip():
            errors.append(f"row={row_index} missing or duplicate experimental ID")
            continue
        raw_smiles = str(row[cfg.SMILES_COL])
        try:
            ok, reason = validate_detached_counterions(raw_smiles)
            if not ok:
                raise ValueError(reason)
            canonical = canonical_identity_smiles(raw_smiles)
        except Exception as exc:
            errors.append(f"row={row_index} invalid SMILES: {exc}")
            continue
        detected = classify_cationic_head_type(canonical, cfg.HEAD_SMARTS)
        if detected is None or not is_mono_salt(
            canonical, cfg.HEAD_SMARTS, cfg.MAX_N_PLUS
        ):
            errors.append(f"row={row_index} is not a supported +1 cation")
            continue
        rows.append({
            "experimental_id": row[cfg.ID_COL],
            "mol_id": molecule_id(canonical),
            "canonical_smiles": canonical,
            "head_type": int(detected),
            "training_data_sha256": source_hash,
        })
    if errors and rows:
        for error in errors:
            logging.getLogger(__name__).warning("Experimental row excluded: %s", error)
    elif errors:
        raise ValueError(
            "Experimental identity normalization failed: " + "; ".join(errors[:10])
        )
    result = pd.DataFrame(rows, columns=INDEX_COLUMNS)
    if result["experimental_id"].isna().any() or result["experimental_id"].duplicated().any():
        raise ValueError("Experimental IDs must be non-empty and unique")
    return result.sort_values("experimental_id", kind="stable", key=lambda x: x.astype(str)
                              if x.dtype == object else x).reset_index(drop=True)


def write_experimental_identity_index(frame: pd.DataFrame) -> Path:
    path = experimental_identity_index_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.loc[:, list(INDEX_COLUMNS)].to_csv(temporary, index=False, encoding="utf-8")
    os.replace(temporary, path)
    return path


def sync_experimental_identity_index(*, execute: bool = False) -> dict:
    frame = build_experimental_identity_index()
    result = {
        "execute": bool(execute),
        "source_rows": int(len(frame)),
        "unique_mol_ids": int(frame["mol_id"].nunique()),
        "destination": str(experimental_identity_index_path()),
    }
    if execute:
        write_experimental_identity_index(frame)
    return result


def experimental_quantum_candidates(frame: pd.DataFrame | None = None) -> list[dict]:
    """Return source-free shared-quantum requests for current experiments."""

    identities = build_experimental_identity_index() if frame is None else frame.copy()
    required = {"mol_id", "canonical_smiles", "head_type"}
    if not required <= set(identities.columns):
        raise ValueError("Experimental identity frame lacks shared-quantum columns")
    return [
        {
            "mol_id": str(row.mol_id),
            "canonical_smiles": str(row.canonical_smiles),
            "head_type": int(row.head_type),
        }
        for row in identities.loc[:, ["mol_id", "canonical_smiles", "head_type"]]
        .drop_duplicates("mol_id")
        .itertuples(index=False)
    ]


def ensure_experimental_quantum(
    *,
    identity_frame: pd.DataFrame | None = None,
    execute: bool = False,
    force: bool = False,
    retry_failed: bool = False,
    limit: int = 0,
    service: SharedQuantumCalculationService | None = None,
    calculator: Callable | None = None,
) -> dict:
    """Plan or populate shared raw quantum results for experimental identities.

    Descriptor extraction remains read-only. This explicit single-writer entry
    performs the cache-miss calculation through the same service used by the
    virtual library, commercial library, DFT calibration, and repair workflow.
    """

    identities = (
        build_experimental_identity_index()
        if identity_frame is None
        else identity_frame.copy()
    )
    candidates = experimental_quantum_candidates(identities)
    service = service or SharedQuantumCalculationService()
    plan = service.plan(
        candidates,
        force=force,
        retry_failed=retry_failed,
    )
    result = {
        "execute": bool(execute),
        "experimental_rows": int(len(identities)),
        "unique_mol_ids": int(len(candidates)),
        "valid_cached": int(plan.valid_cached),
        "tombstoned": int(plan.tombstoned),
        "to_calculate": int(plan.to_calculate),
        "destination": str(experimental_identity_index_path()),
    }
    if not execute:
        return result
    write_experimental_identity_index(identities)
    if calculator is None:
        from .compute_pool_xtb import calculate_raw_quantum

        calculator = calculate_raw_quantum
    stats = service.calculate(
        candidates,
        calculator=calculator,
        force=force,
        retry_failed=retry_failed,
        limit=max(0, int(limit)),
    )
    result.update({
        "processed": int(stats.processed),
        "cached": int(stats.cached),
        "computed": int(stats.computed),
        "failed": int(stats.failed),
        "stored": int(stats.stored),
    })
    return result


def load_experimental_identity_index(*, refresh_if_stale: bool = True) -> pd.DataFrame:
    path = experimental_identity_index_path()
    source_hash = _sha256(training_data_path())
    if path.is_file():
        frame = pd.read_csv(path, encoding="utf-8-sig")
        if set(INDEX_COLUMNS) <= set(frame.columns):
            hashes = set(frame["training_data_sha256"].dropna().astype(str))
            if hashes == {source_hash}:
                return frame.loc[:, list(INDEX_COLUMNS)].copy()
    if not refresh_if_stale:
        raise RuntimeError(
            "Experimental identity index is missing or stale. Run "
            "python -m pool_bo.generation.experimental_library --execute"
        )
    frame = build_experimental_identity_index()
    write_experimental_identity_index(frame)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the source-only experimental mol_id index"
    )
    parser.add_argument("--execute", action="store_true", help="Write the managed index")
    parser.add_argument(
        "--ensure-quantum",
        action="store_true",
        help="Plan shared-cache coverage, or calculate cache misses with --execute",
    )
    parser.add_argument("--force", action="store_true", help="Recompute selected identities")
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Retry selected failed tombstones",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum new calculations; 0 means all selected cache misses",
    )
    args = parser.parse_args()
    if (args.force or args.retry_failed or args.limit) and not args.ensure_quantum:
        parser.error("--force, --retry-failed, and --limit require --ensure-quantum")
    if args.limit < 0:
        parser.error("--limit must be at least 0")
    result = (
        ensure_experimental_quantum(
            execute=args.execute,
            force=args.force,
            retry_failed=args.retry_failed,
            limit=args.limit,
        )
        if args.ensure_quantum
        else sync_experimental_identity_index(execute=args.execute)
    )
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
