"""Strict source-independent identity registry for raw DFT calculations.

Each active DFT calculation lives under ``outputs/quantum/dft/<mol_id>/`` and
contains ``identity.json``. Each directory is named by the molecular identifier.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from ..config import Config
from ..generation.molecule_identity import (
    IDENTITY_CONTRACT,
    IDENTITY_VERSION,
    canonical_identity_smiles,
    is_molecule_id,
    molecule_id,
)
from ..generation.smiles_utils import classify_cationic_head_type, is_mono_salt
from ..paths import dft_root


IDENTITY_FILENAME = "identity.json"
IDENTITY_SCHEMA_VERSION = 1
AUDIT_COLUMNS = (
    "directory",
    "mol_id",
    "canonical_smiles",
    "head_type",
    "status",
    "reason",
)


@dataclass(frozen=True)
class DftIdentityRecord:
    """One source-free molecular identity with a DFT calculation directory."""

    mol_id: str
    canonical_smiles: str
    head_type: int
    directory: Path

    def quantum_candidate(self) -> dict:
        return {
            "mol_id": self.mol_id,
            "canonical_smiles": self.canonical_smiles,
            "head_type": self.head_type,
        }


def normalize_dft_identity(
    smiles: str,
    *,
    head_type: int | None = None,
    cfg: Config | None = None,
) -> tuple[str, str, int]:
    """Return ``(mol_id, canonical_smiles, head_type)`` for a legal +1 cation."""

    cfg = cfg or Config()
    canonical = canonical_identity_smiles(smiles)
    detected = classify_cationic_head_type(canonical, cfg.HEAD_SMARTS)
    if detected is None or not is_mono_salt(
        canonical,
        cfg.HEAD_SMARTS,
        cfg.MAX_N_PLUS,
    ):
        raise ValueError("DFT identity is not a supported counterion-free +1 cation")
    detected = int(detected)
    if head_type is not None and int(head_type) != detected:
        raise ValueError(
            f"DFT identity head_type mismatch: supplied={head_type}, detected={detected}"
        )
    return molecule_id(canonical), canonical, detected


def _identity_payload(record: DftIdentityRecord) -> dict:
    return {
        "schema_version": IDENTITY_SCHEMA_VERSION,
        "mol_id": record.mol_id,
        "canonical_smiles": record.canonical_smiles,
        "head_type": int(record.head_type),
        "identity_version": IDENTITY_VERSION,
        "identity_contract": IDENTITY_CONTRACT,
    }


def write_identity_file(record: DftIdentityRecord) -> Path:
    """Atomically write bounded source-free DFT identity metadata."""

    directory = record.directory.resolve()
    root = dft_root().resolve()
    if directory.parent != root or directory.name != record.mol_id:
        raise ValueError(f"DFT identity directory is outside the mol_id contract: {directory}")
    expected, canonical, head_type = normalize_dft_identity(
        record.canonical_smiles,
        head_type=record.head_type,
    )
    if expected != record.mol_id or canonical != record.canonical_smiles:
        raise ValueError("DFT identity metadata is not canonical")
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / IDENTITY_FILENAME
    temporary = destination.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(_identity_payload(record), handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary, destination)
    return destination


def read_identity_file(directory: str | Path) -> DftIdentityRecord:
    """Read and strictly validate one active DFT identity file."""

    directory = Path(directory).resolve()
    path = directory / IDENTITY_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"DFT identity metadata is missing: {path}")
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if int(payload.get("schema_version", -1)) != IDENTITY_SCHEMA_VERSION:
        raise ValueError(f"Unsupported DFT identity schema in {path}")
    if payload.get("identity_version") != IDENTITY_VERSION:
        raise ValueError(f"Stale DFT identity version in {path}")
    if payload.get("identity_contract") != IDENTITY_CONTRACT:
        raise ValueError(f"Stale DFT identity contract in {path}")
    expected, canonical, head_type = normalize_dft_identity(
        str(payload.get("canonical_smiles", "")),
        head_type=int(payload.get("head_type", 0)),
    )
    stored = str(payload.get("mol_id", ""))
    if stored != expected or directory.name != expected:
        raise ValueError(
            f"DFT identity does not match its directory: stored={stored}, "
            f"expected={expected}, directory={directory.name}"
        )
    return DftIdentityRecord(expected, canonical, head_type, directory)


def audit_dft_library(*, root: str | Path | None = None) -> pd.DataFrame:
    """Read-only audit that rejects every non-current DFT directory."""

    root_path = (Path(root) if root is not None else dft_root()).resolve()
    if not root_path.is_dir():
        return pd.DataFrame(columns=AUDIT_COLUMNS)
    rows: list[dict] = []
    for directory in sorted(
        (path for path in root_path.iterdir() if path.is_dir()),
        key=lambda path: path.name,
    ):
        row = {
            "directory": directory.name,
            "mol_id": "",
            "canonical_smiles": "",
            "head_type": 0,
            "status": "error",
            "reason": "",
        }
        try:
            if not is_molecule_id(directory.name):
                raise ValueError("DFT directory name is not a current mol_id")
            record = read_identity_file(directory)
            row.update({
                "mol_id": record.mol_id,
                "canonical_smiles": record.canonical_smiles,
                "head_type": record.head_type,
                "status": "current",
            })
        except Exception as exc:
            row["reason"] = str(exc)
        rows.append(row)
    frame = pd.DataFrame(rows, columns=AUDIT_COLUMNS)
    current = frame["status"].eq("current")
    duplicated = frame.loc[current, "mol_id"].duplicated(keep=False)
    if duplicated.any():
        indices = frame.loc[current].index[duplicated]
        frame.loc[indices, "status"] = "error"
        frame.loc[indices, "reason"] = "Duplicate active DFT mol_id"
    return frame


def load_dft_records(
    *,
    root: str | Path | None = None,
    required_mol_ids: Iterable[str] | None = None,
) -> list[DftIdentityRecord]:
    """Load the DFT corpus and validate its directory names."""

    root_path = (Path(root) if root is not None else dft_root()).resolve()
    if not root_path.is_dir():
        raise FileNotFoundError(f"DFT root is missing: {root_path}")
    audit = audit_dft_library(root=root_path)
    failures = audit.loc[audit["status"].eq("error")]
    if not failures.empty:
        details = "; ".join(
            f"{row.directory}: {row.reason}"
            for row in failures.head(20).itertuples(index=False)
        )
        raise RuntimeError(f"DFT identity audit failed: {details}")
    records = {
        row.mol_id: read_identity_file(root_path / row.directory)
        for row in audit.itertuples(index=False)
    }
    required = {str(value) for value in (required_mol_ids or [])}
    missing = sorted(required - set(records))
    if missing:
        raise FileNotFoundError(
            "Required DFT identities are missing: " + ", ".join(missing[:20])
        )
    selected = records if not required else {key: records[key] for key in required}
    return [selected[key] for key in sorted(selected)]


def prepare_dft_identity(
    smiles: str,
    *,
    head_type: int | None = None,
    execute: bool = False,
) -> DftIdentityRecord:
    """Plan or create an empty mol_id-keyed directory for a manual DFT job."""

    stable_id, canonical, detected = normalize_dft_identity(
        smiles,
        head_type=head_type,
    )
    record = DftIdentityRecord(
        stable_id,
        canonical,
        detected,
        (dft_root() / stable_id).resolve(),
    )
    if execute:
        if record.directory.exists():
            identity_path = record.directory / IDENTITY_FILENAME
            if identity_path.is_file():
                existing = read_identity_file(record.directory)
                if existing != record:
                    raise ValueError(
                        f"Existing DFT directory has conflicting identity: {record.directory}"
                    )
            else:
                write_identity_file(record)
        else:
            write_identity_file(record)
    return record


def _print_audit(frame: pd.DataFrame) -> None:
    current = int(frame["status"].eq("current").sum()) if not frame.empty else 0
    errors = int(frame["status"].eq("error").sum()) if not frame.empty else 0
    print(f"DFT directories: {len(frame)}")
    print(f"current: {current}")
    print(f"errors: {errors}")
    for row in frame.loc[frame["status"].eq("error")].head(20).itertuples(index=False):
        print(f"[FAIL] {row.directory}: {row.reason}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("audit", help="Read-only strict DFT mol_id audit")
    prepare = subparsers.add_parser("prepare", help="Prepare one manual mol_id DFT directory")
    prepare.add_argument("--smiles", required=True)
    prepare.add_argument("--head-type", type=int, choices=(1, 2, 3, 4))
    prepare.add_argument(
        "--execute",
        action="store_true",
        help="Create the directory and source-free identity metadata",
    )
    args = parser.parse_args(argv)

    if args.command == "audit":
        frame = audit_dft_library()
        _print_audit(frame)
        return 1 if frame["status"].eq("error").any() else 0
    record = prepare_dft_identity(
        args.smiles,
        head_type=args.head_type,
        execute=args.execute,
    )
    payload = _identity_payload(record)
    payload["directory"] = str(record.directory)
    payload["execute"] = bool(args.execute)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
