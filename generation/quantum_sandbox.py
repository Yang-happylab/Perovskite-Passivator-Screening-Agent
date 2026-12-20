"""Reusable isolated xTB/Multiwfn workspaces.

The sandbox is deliberately separate from the formal shared quantum cache.
Calculations write only to a fixed sandbox directory and can be inspected and
reused across sessions. A separately confirmed promotion copies one validated
raw result into the calculation cache and installs its associated artifacts.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any, Iterable, Mapping

from ..paths import (
    quantum_sandbox_root,
    calculation_structures_dir,
    calculation_xtb_dir,
)
from .molecule_identity import (
    canonical_identity_smiles,
    molecule_id,
    structure_path,
    xtb_output_dir,
)
from .quantum_cache import (
    SharedQuantumCache,
    calculation_signature,
    is_prediction_ready,
)
from .shared_quantum_calculation_service import (
    QuantumCandidate,
    QuantumCalculationStats,
    SharedQuantumCalculationService,
)


SANDBOX_SCHEMA = "quantum_calculation_sandbox_v1"
_SANDBOX_ID_MAX_LENGTH = 64


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_sandbox_id(value: str) -> str:
    text = str(value or "").strip()
    if not text or len(text) > _SANDBOX_ID_MAX_LENGTH:
        raise ValueError("sandbox_id must be 1-64 characters")
    if text in {".", ".."} or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-" for char in text):
        raise ValueError("sandbox_id contains an invalid character")
    return text


@dataclass(frozen=True)
class QuantumSandboxPaths:
    """Fixed paths belonging to one reusable sandbox identity."""

    sandbox_id: str
    root: Path
    cache_path: Path
    xtb_dir: Path
    structures_dir: Path
    manifest_path: Path
    promotion_dir: Path

    @classmethod
    def for_id(
        cls,
        sandbox_id: str,
        *,
        root: str | Path | None = None,
    ) -> "QuantumSandboxPaths":
        normalized = _validate_sandbox_id(sandbox_id)
        base = Path(root).resolve() if root is not None else quantum_sandbox_root()
        root = base / normalized
        return cls(
            sandbox_id=normalized,
            root=root,
            cache_path=root / "shared_quantum_cache.sqlite",
            xtb_dir=root / "xtb",
            structures_dir=root / "structures",
            manifest_path=root / "manifest.json",
            promotion_dir=root / "promotions",
        )


class _OverlayQuantumCache:
    """Read sandbox first, then formal cache; write sandbox only."""

    def __init__(self, sandbox: SharedQuantumCache, formal: SharedQuantumCache):
        self.sandbox = sandbox
        self.formal = formal

    def lookup(self, smiles: str, *, signature: str | None = None) -> dict | None:
        entry = self.sandbox.lookup(smiles, signature=signature)
        formal_entry = self.formal.lookup(smiles, signature=signature)
        if entry is None:
            return formal_entry
        # Prefer a complete formal record over an incomplete sandbox entry.
        if formal_entry is not None and is_prediction_ready(formal_entry) and not is_prediction_ready(entry):
            return formal_entry
        return entry

    def store(
        self,
        smiles: str,
        *,
        head_type: int,
        mol_id: str | None,
        props: dict,
        d3d: dict,
        molden_metadata: dict | None = None,
        signature: str | None = None,
    ) -> None:
        self.sandbox.store(
            smiles,
            head_type=head_type,
            mol_id=mol_id,
            props=props,
            d3d=d3d,
            molden_metadata=molden_metadata,
            signature=signature,
        )


def _atomic_json_write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(dict(payload), handle, indent=2, ensure_ascii=False, sort_keys=True)
            handle.write("\n")
        os.replace(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _file_summary(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"path": str(path), "exists": False}
    if path.is_file():
        return {"path": str(path), "exists": True, "bytes": int(path.stat().st_size)}
    files = [item for item in path.rglob("*") if item.is_file()]
    return {
        "path": str(path),
        "exists": True,
        "files": int(len(files)),
        "bytes": int(sum(item.stat().st_size for item in files)),
    }


def _copy_tree_checked(source: Path, destination: Path) -> None:
    if not source.is_dir():
        raise FileNotFoundError(f"Sandbox xTB artifact directory is missing: {source}")
    if destination.exists():
        raise FileExistsError(f"Formal xTB artifact directory already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, destination)


def _copy_file_checked(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(f"Sandbox optimized XYZ is missing: {source}")
    if destination.exists():
        raise FileExistsError(f"Formal optimized XYZ already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    shutil.copy2(source, temporary)
    os.replace(temporary, destination)


def _validated_candidate(
    smiles: str,
    head_type: int | None = None,
) -> QuantumCandidate:
    from .structure_validator import validate_candidate_smiles

    validation = validate_candidate_smiles(smiles, source="quantum_sandbox")
    if validation.status not in {"accepted", "repaired"}:
        raise ValueError(validation.reason or validation.rule or "Structure validation failed")
    canonical = validation.corrected_smiles or validation.canonical_smiles
    observed_head = int(validation.head_type)
    if head_type is not None and int(head_type) > 0 and int(head_type) != observed_head:
        raise ValueError(
            f"head_type does not match validated structure: {head_type} != {observed_head}"
        )
    return QuantumCandidate(
        canonical_smiles=canonical,
        head_type=observed_head,
        mol_id=validation.mol_id,
    ).normalized()


class QuantumSandbox:
    """A reusable sandbox with formal-cache read-through and explicit promotion."""

    def __init__(
        self,
        sandbox_id: str,
        *,
        formal_cache: SharedQuantumCache | None = None,
        root: str | Path | None = None,
        formal_xtb_dir: str | Path | None = None,
        formal_structures_dir: str | Path | None = None,
    ) -> None:
        self.paths = QuantumSandboxPaths.for_id(sandbox_id, root=root)
        self.sandbox_cache = SharedQuantumCache(self.paths.cache_path, native=True)
        self.formal_cache = formal_cache or SharedQuantumCache()
        self.formal_xtb_dir = Path(formal_xtb_dir).resolve() if formal_xtb_dir is not None else calculation_xtb_dir()
        self.formal_structures_dir = (
            Path(formal_structures_dir).resolve()
            if formal_structures_dir is not None
            else calculation_structures_dir()
        )
        self.overlay_cache = _OverlayQuantumCache(self.sandbox_cache, self.formal_cache)
        self.service = SharedQuantumCalculationService(self.overlay_cache)

    @property
    def manifest(self) -> dict[str, Any] | None:
        if not self.paths.manifest_path.is_file():
            return None
        payload = json.loads(self.paths.manifest_path.read_text(encoding="utf-8"))
        if payload.get("schema") != SANDBOX_SCHEMA:
            raise ValueError(f"Unsupported sandbox schema: {payload.get('schema')!r}")
        return payload

    def create(self) -> dict[str, Any]:
        existing = self.manifest
        if existing is not None:
            return existing
        self.paths.root.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": SANDBOX_SCHEMA,
            "sandbox_id": self.paths.sandbox_id,
            "created_at": _utc_now(),
            "updated_at": _utc_now(),
            "quantum_signature": calculation_signature(),
            "cache_scope": "sandbox_only_until_explicit_promotion",
            "formal_cache_read_through": True,
            "formal_cache_not_written_by_calculate": True,
        }
        _atomic_json_write(self.paths.manifest_path, payload)
        return payload

    def require_created(self) -> dict[str, Any]:
        manifest = self.manifest
        if manifest is None:
            raise FileNotFoundError(
                f"Sandbox does not exist: {self.paths.sandbox_id}; run create first"
            )
        if manifest.get("quantum_signature") != calculation_signature():
            raise ValueError(
                "Sandbox quantum signature is stale; create a new sandbox for the current protocol"
            )
        return manifest

    def plan(
        self,
        rows: Iterable[Mapping | QuantumCandidate],
        *,
        force: bool = False,
        retry_failed: bool = False,
    ) -> dict[str, Any]:
        self.require_created()
        plan = self.service.plan(rows, force=force, retry_failed=retry_failed)
        return {
            "schema": SANDBOX_SCHEMA,
            "sandbox_id": self.paths.sandbox_id,
            "requested": int(plan.requested),
            "unique": int(plan.unique),
            "valid_cached": int(plan.valid_cached),
            "tombstoned": int(plan.tombstoned),
            "to_calculate": int(plan.to_calculate),
            "formal_cache_write": False,
        }

    def calculate(
        self,
        rows: Iterable[Mapping | QuantumCandidate],
        *,
        calculator: Any = None,
        force: bool = False,
        retry_failed: bool = False,
        limit: int = 1,
        stage_callback=None,
    ) -> QuantumCalculationStats:
        self.require_created()
        candidates = self.service.normalize_candidates(rows)
        # The calculator writes raw xTB outputs and the optimized XYZ directly
        # under these roots. Create only sandbox-owned directories up front;
        # formal output roots are never passed to the calculation call.
        self.paths.xtb_dir.mkdir(parents=True, exist_ok=True)
        self.paths.structures_dir.mkdir(parents=True, exist_ok=True)
        if calculator is None:
            from .compute_pool_xtb import calculate_raw_quantum

            calculator = partial(
                calculate_raw_quantum,
                xtb_pool_dir=str(self.paths.xtb_dir),
                struct_pool_dir=str(self.paths.structures_dir),
                stage_callback=stage_callback,
            )
        stats = self.service.calculate(
            candidates,
            calculator=calculator,
            force=force,
            retry_failed=retry_failed,
            limit=limit,
        )
        manifest = dict(self.require_created())
        manifest["updated_at"] = _utc_now()
        manifest["last_calculation"] = {
            "requested": int(stats.requested),
            "unique": int(stats.unique),
            "processed": int(stats.processed),
            "cached": int(stats.cached),
            "computed": int(stats.computed),
            "failed": int(stats.failed),
            "tombstoned": int(stats.tombstoned),
            "stored": int(stats.stored),
        }
        _atomic_json_write(self.paths.manifest_path, manifest)
        return stats

    def inspect(self) -> dict[str, Any]:
        manifest = self.require_created()
        records = []
        for canonical, entry in self.sandbox_cache.entries():
            records.append({
                "canonical_smiles": canonical,
                "mol_id": entry.get("mol_id"),
                "head_type": entry.get("head_type"),
                "status": entry.get("status", "complete"),
                "prediction_ready": is_prediction_ready(entry),
                "quantum_signature": entry.get("quantum_signature"),
            })
        return {
            "schema": SANDBOX_SCHEMA,
            "sandbox_id": self.paths.sandbox_id,
            "manifest": manifest,
            "records": records,
            "artifacts": {
                "cache": _file_summary(self.paths.cache_path),
                "xtb": _file_summary(self.paths.xtb_dir),
                "structures": _file_summary(self.paths.structures_dir),
                "promotions": _file_summary(self.paths.promotion_dir),
            },
        }

    def promote(
        self,
        candidate: QuantumCandidate,
        *,
        execute: bool = False,
    ) -> dict[str, Any]:
        """Preflight or promote one complete sandbox record into the calculation cache."""
        self.require_created()
        normalized = candidate.normalized()
        sandbox_entry = self.sandbox_cache.lookup(normalized.canonical_smiles)
        if sandbox_entry is None:
            raise ValueError(f"No sandbox result exists for {normalized.mol_id}")
        if not is_prediction_ready(sandbox_entry):
            raise ValueError(f"Sandbox result is not complete or prediction-ready: {normalized.mol_id}")
        if str(sandbox_entry.get("mol_id")) != str(normalized.mol_id):
            raise ValueError("Sandbox result mol_id does not match the requested identity")
        if int(sandbox_entry.get("head_type", 0)) != int(normalized.head_type):
            raise ValueError("Sandbox result head_type does not match the requested identity")
        formal_entry = self.formal_cache.lookup(normalized.canonical_smiles)
        if formal_entry is not None:
            if is_prediction_ready(formal_entry):
                return {
                    "schema": SANDBOX_SCHEMA,
                    "sandbox_id": self.paths.sandbox_id,
                    "mol_id": normalized.mol_id,
                    "status": "already_formal",
                    "executed": False,
                    "formal_cache_write": False,
                }
            raise ValueError(
                f"Formal cache already contains a non-complete record for {normalized.mol_id}; "
                "repair it explicitly before promotion"
            )

        source_xtb = xtb_output_dir(self.paths.xtb_dir, str(normalized.mol_id))
        source_xyz = structure_path(self.paths.structures_dir, str(normalized.mol_id))
        target_xtb = xtb_output_dir(str(self.formal_xtb_dir), str(normalized.mol_id))
        target_xyz = structure_path(str(self.formal_structures_dir), str(normalized.mol_id))
        preflight = {
            "schema": SANDBOX_SCHEMA,
            "sandbox_id": self.paths.sandbox_id,
            "mol_id": normalized.mol_id,
            "status": "ready_to_promote",
            "executed": False,
            "formal_cache_write": False,
            "sandbox_artifacts": {
                "xtb": _file_summary(source_xtb),
                "structure": _file_summary(source_xyz),
            },
            "formal_targets": {
                "xtb": str(target_xtb),
                "structure": str(target_xyz),
            },
        }
        if not source_xtb.is_dir() or not source_xyz.is_file():
            raise ValueError("Sandbox result is missing the required xTB directory or XYZ artifact")
        if target_xtb.exists() or target_xyz.exists():
            raise ValueError("Formal quantum artifact path already exists; promotion refuses overwrite")
        if not execute:
            return preflight

        self.paths.promotion_dir.mkdir(parents=True, exist_ok=True)
        snapshot_path = self.paths.promotion_dir / f"formal_cache_before_{_utc_now().replace(':', '').replace('+', '_')}.sqlite"
        destination_cache = self.formal_cache.calculations or self.formal_cache
        if destination_cache.path.is_file():
            destination_cache.backup_to(snapshot_path)

        target_xtb.parent.mkdir(parents=True, exist_ok=True)
        target_xyz.parent.mkdir(parents=True, exist_ok=True)
        stage_root = Path(tempfile.mkdtemp(
            prefix=f".sandbox_promote_{normalized.mol_id}_",
            dir=str(target_xtb.parent),
        ))
        staged_xtb = stage_root / "xtb" / str(normalized.mol_id)
        staged_xyz = stage_root / "structures" / target_xyz.name
        installed_xtb = False
        installed_xyz = False
        try:
            _copy_tree_checked(source_xtb, staged_xtb)
            staged_xyz.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_xyz, staged_xyz)
            os.rename(staged_xtb, target_xtb)
            installed_xtb = True
            os.replace(staged_xyz, target_xyz)
            installed_xyz = True
            self.formal_cache.store(
                normalized.canonical_smiles,
                head_type=normalized.head_type,
                mol_id=normalized.mol_id,
                props=dict(sandbox_entry.get("props", {})),
                d3d=dict(sandbox_entry.get("d3d", {})),
                molden_metadata=dict(sandbox_entry.get("molden_metadata", {})),
                signature=calculation_signature(),
            )
        except Exception:
            if installed_xyz:
                target_xyz.unlink(missing_ok=True)
            if installed_xtb:
                shutil.rmtree(target_xtb, ignore_errors=True)
            raise
        finally:
            shutil.rmtree(stage_root, ignore_errors=True)

        result = dict(preflight)
        result.update({
            "status": "promoted",
            "executed": True,
            "formal_cache_write": True,
            "snapshot": str(snapshot_path) if snapshot_path.exists() else None,
        })
        manifest = dict(self.require_created())
        promotion_history = list(manifest.get("promotions", []))
        promotion_history.append({
            "mol_id": normalized.mol_id,
            "status": "promoted",
            "promoted_at": _utc_now(),
            "snapshot": result["snapshot"],
        })
        manifest["promotions"] = promotion_history[-100:]
        manifest["updated_at"] = _utc_now()
        _atomic_json_write(self.paths.manifest_path, manifest)
        return result


def _candidate_from_args(args: argparse.Namespace) -> QuantumCandidate:
    return _validated_candidate(args.smiles, args.head_type)


def _print_json(payload: Mapping[str, Any]) -> None:
    print(json.dumps(dict(payload), indent=2, ensure_ascii=False, sort_keys=True))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reusable isolated xTB/Multiwfn sandbox with explicit formal promotion"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    create_parser = subparsers.add_parser("create", help="create or reopen a reusable sandbox")
    create_parser.add_argument("--sandbox-id", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--sandbox-id", required=True)
    common.add_argument("--smiles", required=True)
    common.add_argument("--head-type", type=int, default=0)

    plan_parser = subparsers.add_parser("plan", parents=[common], help="read-only cache plan")
    plan_parser.add_argument("--force", action="store_true")
    plan_parser.add_argument("--retry-failed", action="store_true")

    calculate_parser = subparsers.add_parser("calculate", parents=[common], help="calculate into sandbox only")
    calculate_parser.add_argument("--execute", action="store_true", required=True)
    calculate_parser.add_argument("--force", action="store_true")
    calculate_parser.add_argument("--retry-failed", action="store_true")

    inspect_parser = subparsers.add_parser("inspect", help="inspect sandbox records and artifacts")
    inspect_parser.add_argument("--sandbox-id", required=True)

    promote_parser = subparsers.add_parser("promote", parents=[common], help="preflight or promote one result")
    promote_parser.add_argument("--execute", action="store_true")

    args = parser.parse_args(argv)
    try:
        sandbox = QuantumSandbox(args.sandbox_id)
        if args.command == "create":
            _print_json(sandbox.create())
        elif args.command == "inspect":
            _print_json(sandbox.inspect())
        elif args.command == "plan":
            candidate = _candidate_from_args(args)
            _print_json(sandbox.plan([candidate], force=args.force, retry_failed=args.retry_failed))
        elif args.command == "calculate":
            candidate = _candidate_from_args(args)
            stats = sandbox.calculate(
                [candidate], force=args.force, retry_failed=args.retry_failed, limit=1
            )
            _print_json({"schema": SANDBOX_SCHEMA, "sandbox_id": args.sandbox_id, **asdict(stats), "formal_cache_write": False})
        elif args.command == "promote":
            candidate = _candidate_from_args(args)
            _print_json(sandbox.promote(candidate, execute=args.execute))
        else:
            parser.error("unknown command")
    except Exception as exc:
        print(f"[FAIL] {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
