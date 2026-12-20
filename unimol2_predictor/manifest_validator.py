# -*- coding: utf-8 -*-
"""Validate saved Uni-Mol2 inference chunks and their manifest."""

import argparse, hashlib, json, logging, os, sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

logger = logging.getLogger(__name__)

CONTRACT_VERSION = "u3b_r3_v1"
from pool_bo.model_contracts import UNIMOL2_TARGET_COUNT as REQUIRED_TARGET_COUNT


class ValidationError(Exception):
    pass


def _full_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except Exception as e:
        raise ValidationError(f"failed to parse {path}: {e}")


def validate_chunk(chunk_path: Path, expected: dict) -> Tuple[int, str]:
    raw = chunk_path.read_bytes()
    sha = _full_sha256(raw)
    if "hash" in expected and sha != expected["hash"]:
        raise ValidationError(
            f"chunk {chunk_path.name}: SHA256 mismatch"
        )

    try:
        chunk = json.loads(raw)
    except (json.JSONDecodeError, ValueError) as e:
        raise ValidationError(f"chunk {chunk_path.name}: JSON parse failed: {e}")

    if not isinstance(chunk, dict):
        raise ValidationError(
            f"chunk {chunk_path.name}: top-level is not a dict (got {type(chunk).__name__})"
        )

    for key, val in chunk.items():
        if not isinstance(val, dict):
            raise ValidationError(
                f"chunk {chunk_path.name}: record for '{key}' is not a dict (got {type(val).__name__})"
            )

        mol_id = val.get("mol_id")
        if mol_id != key:
            raise ValidationError(
                f"chunk {chunk_path.name}: mol_id mismatch: key={key}, record.mol_id={mol_id}"
            )

        target_vals = val.get("targets")
        if not isinstance(target_vals, dict):
            raise ValidationError(
                f"chunk {chunk_path.name}/{key}: missing or non-dict 'targets'"
            )
        if len(target_vals) != REQUIRED_TARGET_COUNT:
            raise ValidationError(
                f"chunk {chunk_path.name}/{key}: targets has {len(target_vals)} entries"
            )

        expected_names = expected.get("target_names")
        if expected_names:
            missing = set(expected_names) - set(target_vals.keys())
            extra = set(target_vals.keys()) - set(expected_names)
            if missing or extra:
                raise ValidationError(
                    f"chunk {chunk_path.name}/{key}: target name mismatch"
                )

        finite_count = 0
        for tname, tval in target_vals.items():
            if tval is not None and np.isfinite(tval):
                finite_count += 1
            elif tval is not None:
                raise ValidationError(
                    f"chunk {chunk_path.name}/{key}: target '{tname}' non-finite: {tval}"
                )

        if finite_count != REQUIRED_TARGET_COUNT:
            raise ValidationError(
                f"chunk {chunk_path.name}/{key}: {finite_count}/{REQUIRED_TARGET_COUNT} finite"
            )

        bc = val.get("bundle_checksum")
        expected_bc = expected.get("bundle_checksum")
        if expected_bc and bc != expected_bc:
            raise ValidationError(
                f"chunk {chunk_path.name}/{key}: bundle_checksum mismatch: {bc} != {expected_bc}"
            )

        if "n_finite" in val and finite_count != REQUIRED_TARGET_COUNT:
            raise ValidationError(
                f"chunk {chunk_path.name}/{key}: marker-only record with n_finite={val.get('n_finite')} but <{REQUIRED_TARGET_COUNT} finite values"
            )

    return len(chunk), sha


def validate_and_write_manifest(
    state_dir: str,
    run_dir: str,
    bundle_checksum: str,
    checkpoint_sha256: str,
    geometry_signature: str,
    input_signature: str = "",
    task_id: str = "",
):
    from .smoke_builder import load_xtb_xyz, load_cache_index
    from .shared_data import load_shared_quantum_rows

    sd = Path(state_dir)
    if not sd.exists():
        raise ValidationError(f"state_dir not found: {sd}")

    chunk_files = sorted(sd.glob("chunk_*.json"))
    if not chunk_files:
        raise ValidationError(f"no chunk_*.json files in {sd}")

    from .inference_bundle import InferenceBundle
    bundle = InferenceBundle(run_dir)
    if not bundle.load():
        raise ValidationError("bundle load failed")
    target_names = bundle.target_names
    assert len(target_names) == REQUIRED_TARGET_COUNT

    target_hash = _full_sha256(
        json.dumps(target_names, sort_keys=True, ensure_ascii=False).encode()
    )

    expected = {
        "target_names": target_names,
        "bundle_checksum": bundle_checksum,
        "checkpoint_sha256": checkpoint_sha256,
        "geometry_signature": geometry_signature,
    }

    logger.info("Validating %d chunks against %d targets", len(chunk_files), REQUIRED_TARGET_COUNT)

    chunk_sha_map: Dict[str, str] = {}
    chunk_count_map: Dict[str, int] = {}
    all_mol_ids: List[str] = []

    for cf in chunk_files:
        expected["hash"] = _full_sha256(cf.read_bytes())
        n_records, sha = validate_chunk(cf, expected)
        chunk_sha_map[cf.name] = sha
        chunk_count_map[cf.name] = n_records
        all_mol_ids.extend(sorted(json.loads(cf.read_text()).keys()))
        logger.info("  %s: %d records [PASS]", cf.name, n_records)

    if not input_signature:
        ci = load_cache_index()
        eligible = sorted(
            row["mol_id"] for row in load_shared_quantum_rows()
            if row["mol_id"] in ci
        )
        input_signature = _full_sha256(json.dumps(eligible, sort_keys=True).encode())

    all_mol_ids = sorted(all_mol_ids)

    manifest = {
        "contract_version": CONTRACT_VERSION,
        "task_id": task_id or "unimol2_fullpool_contract_v1",
        "bundle_checksum": bundle_checksum,
        "checkpoint_sha256": checkpoint_sha256,
        "geometry_signature": geometry_signature,
        "input_signature": input_signature,
        "target_names": target_names,
        "target_hash": target_hash,
        "n_candidates": len(all_mol_ids),
        "n_completed": len(all_mol_ids),
        "n_excluded": 0,
        "exclusion_reasons": {},
        "chunk_relative_paths": sorted(chunk_sha_map.keys()),
        "chunk_sha256": chunk_sha_map,
        "chunk_record_counts": chunk_count_map,
        "completed_mol_ids": all_mol_ids,
        "execution_mode": "sequential_3d_api",
        "actual_model_call_size": 1,
        "verified_at": datetime.now(timezone.utc).isoformat(),
    }

    manifest_path = sd / "active_manifest.json"
    tmp = sd / ".active_manifest_tmp.json"
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    os.replace(str(tmp), str(manifest_path))

    logger.info("Active manifest written: %s (%d chunks, %d mol_ids) [PASS]",
                manifest_path, len(chunk_files), len(all_mol_ids))
    return manifest


def validate_existing_manifest(manifest_path: str) -> dict:
    mp = Path(manifest_path)
    if not mp.exists():
        raise ValidationError(f"manifest not found: {mp}")

    m = _read_json(mp)

    cv = m.get("contract_version")
    if cv != CONTRACT_VERSION:
        raise ValidationError(
            f"contract_version: got {cv}, expected {CONTRACT_VERSION}"
        )

    required = [
        "task_id", "bundle_checksum", "checkpoint_sha256",
        "geometry_signature", "input_signature", "target_names",
        "target_hash", "n_candidates", "n_completed", "n_excluded",
        "chunk_relative_paths", "chunk_sha256", "chunk_record_counts",
        "completed_mol_ids", "execution_mode", "verified_at",
    ]
    missing = [k for k in required if k not in m]
    if missing:
        raise ValidationError(f"missing required manifest keys: {missing}")

    if not m["chunk_sha256"]:
        raise ValidationError("chunk_sha256 is empty -- marker-only state rejected")

    target_hash = _full_sha256(
        json.dumps(m["target_names"], sort_keys=True, ensure_ascii=False).encode()
    )
    if target_hash != m["target_hash"]:
        raise ValidationError("target_hash mismatch in manifest")

    sd = mp.parent
    expected = {
        "target_names": m["target_names"],
        "bundle_checksum": m["bundle_checksum"],
        "geometry_signature": m["geometry_signature"],
    }

    all_ids = []
    for cname in m["chunk_relative_paths"]:
        cp = sd / cname
        if not cp.exists():
            raise ValidationError(f"chunk missing: {cp}")
        expected["hash"] = m["chunk_sha256"].get(cname)
        n, _ = validate_chunk(cp, expected)
        if n != m["chunk_record_counts"].get(cname):
            raise ValidationError(
                f"chunk {cname}: record count mismatch"
            )
        all_ids.extend(sorted(json.loads(cp.read_text()).keys()))

    all_ids = sorted(all_ids)
    if len(all_ids) != m["n_completed"]:
        raise ValidationError(f"n_completed mismatch: manifest={m['n_completed']}, actual={len(all_ids)}")

    if all_ids != sorted(m["completed_mol_ids"]):
        raise ValidationError("completed_mol_ids mismatch with chunk records")

    logger.info("Manifest validation PASS: %d chunks, %d mol_ids",
                len(m["chunk_relative_paths"]), m["n_completed"])
    return m


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Validate saved Uni-Mol2 inference chunks and their manifest")
    p.add_argument("--state-dir", required=True)
    p.add_argument("--run-dir", default=None, help="Explicit bundle run directory")
    p.add_argument("--version", default=None, help="Uni-Mol2 release version (default: latest verified)")
    p.add_argument("--bundle-checksum", default="25feab7f4de64043")
    p.add_argument("--checkpoint-sha256",
                   default="7a665c70f4d9877932245a329a7a4e4baa01ce1813abce34eee3d533333268e4")
    p.add_argument("--geometry-signature", default="xtb_reference_u1a2_v1")
    p.add_argument("--input-signature", default="")
    p.add_argument("--task-id", default="unimol2_fullpool_contract_v1")
    p.add_argument("--validate-only", action="store_true")
    args = p.parse_args()
    if args.run_dir and args.version:
        p.error("use either --run-dir or --version, not both")

    if args.validate_only:
        mp = Path(args.state_dir) / "active_manifest.json"
        validate_existing_manifest(str(mp))
        print("[PASS] validate_only")
    else:
        if args.run_dir is None:
            from .inference_bundle import resolve_bundle_run
            args.run_dir = str(resolve_bundle_run(args.version))
        validate_and_write_manifest(
            state_dir=args.state_dir,
            run_dir=args.run_dir,
            bundle_checksum=args.bundle_checksum,
            checkpoint_sha256=args.checkpoint_sha256,
            geometry_signature=args.geometry_signature,
            input_signature=args.input_signature,
            task_id=args.task_id,
        )
        print("[PASS]")
