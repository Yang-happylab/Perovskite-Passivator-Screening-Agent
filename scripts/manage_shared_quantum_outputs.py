"""Maintain shared quantum artifacts against the active SQLite identity set."""

from __future__ import annotations

import argparse
import csv
import shutil
from dataclasses import dataclass
from pathlib import Path

from pool_bo.paths import (
    integrity_path,
    shared_quantum_structures_dir,
    shared_quantum_xtb_dir,
)
from pool_bo.generation.quantum_cache import SharedQuantumCache


@dataclass(frozen=True)
class OrphanCandidate:
    kind: str
    source: Path
    target: Path
    identifier: str


def _referenced_ids() -> set[str]:
    return SharedQuantumCache().referenced_mol_ids()


def _is_referenced(identifier: str, mol_ids: set[str]) -> bool:
    return identifier in mol_ids


def collect_orphans(
    structures_root: Path,
    xtb_root: Path,
    referenced_ids: set[str] | None = None,
) -> list[OrphanCandidate]:
    """Return output paths not referenced by a current cache mol_id."""
    mol_ids = _referenced_ids() if referenced_ids is None else set(referenced_ids)
    candidates: list[OrphanCandidate] = []

    structures_bak = structures_root.with_name(f"{structures_root.name}_bak")
    for source in sorted(structures_root.glob("*_xtb.xyz")):
        identifier = source.name[:-len("_xtb.xyz")]
        if not _is_referenced(identifier, mol_ids):
            candidates.append(OrphanCandidate(
                "structures_shared",
                source,
                structures_bak / source.name,
                identifier,
            ))

    xtb_bak = xtb_root.with_name(f"{xtb_root.name}_bak")
    for source in sorted(xtb_root.iterdir()):
        identifier = source.name
        if not _is_referenced(identifier, mol_ids):
            candidates.append(OrphanCandidate(
                "xtb_shared",
                source,
                xtb_bak / source.name,
                identifier,
            ))
    return candidates


def stage_orphans(candidates: list[OrphanCandidate], execute: bool) -> list[dict]:
    """Move orphan candidates to sibling bak directories when explicitly enabled."""
    rows: list[dict] = []
    for candidate in candidates:
        row = {
            "kind": candidate.kind,
            "identifier": candidate.identifier,
            "source_path": str(candidate.source),
            "staged_path": str(candidate.target),
            "action": "staged" if execute else "would_stage",
        }
        if execute:
            candidate.target.parent.mkdir(parents=True, exist_ok=True)
            if candidate.target.exists():
                raise RuntimeError(f"Staging target already exists: {candidate.target}")
            shutil.move(str(candidate.source), str(candidate.target))
        rows.append(row)
    return rows


def _write_manifest(rows: list[dict]) -> Path:
    path = integrity_path("shared_quantum_output_orphan_manifest.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["kind", "identifier", "source_path", "staged_path", "action"],
        )
        writer.writeheader()
        writer.writerows(rows)
    return path


def _purge_targets() -> list[Path]:
    return [
        shared_quantum_structures_dir().with_name(
            f"{shared_quantum_structures_dir().name}_bak"
        ),
        shared_quantum_xtb_dir().with_name(
            f"{shared_quantum_xtb_dir().name}_bak"
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage or purge shared quantum outputs not referenced by shared_quantum_cache.sqlite",
    )
    parser.add_argument("command", choices=["report", "stage", "purge"])
    parser.add_argument("--execute", action="store_true", help="Apply move or delete operations")
    args = parser.parse_args()

    if args.command == "purge":
        targets = [path for path in _purge_targets() if path.exists()]
        print(f"Purge targets: {len(targets)}")
        for path in targets:
            print(path)
        if args.execute:
            for path in targets:
                shutil.rmtree(path)
            print(f"[DONE] Purged: {len(targets)}")
        else:
            print("[DRY-RUN] Re-run with --execute to delete staged outputs")
        return

    structures_root = shared_quantum_structures_dir()
    xtb_root = shared_quantum_xtb_dir()
    candidates = collect_orphans(structures_root, xtb_root)
    structure_count = sum(row.kind == "structures_shared" for row in candidates)
    xtb_count = sum(row.kind == "xtb_shared" for row in candidates)
    print(f"Orphans: structures_shared={structure_count} xtb_shared={xtb_count}")

    if args.command == "report":
        return

    rows = stage_orphans(candidates, execute=args.execute)
    manifest = _write_manifest(rows)
    print(f"Manifest: {manifest}")
    if args.execute:
        print(f"[DONE] Staged: {len(rows)}")
    else:
        print("[DRY-RUN] Re-run with --execute to stage outputs")


if __name__ == "__main__":
    main()
