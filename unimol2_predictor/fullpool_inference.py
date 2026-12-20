# -*- coding: utf-8 -*-
"""Recoverable chunked full-pool inference with strict resume validation.

Resume never trusts `completed_mol_ids` or `completed_chunks` alone.
Every referenced chunk must exist, SHA256 must match, each record must have
the specified finite named values, and signatures must match.
"""

import argparse, hashlib, json, logging, os, sys, time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from pool_bo.paths import project_path, quantum_state_path, runtime_log_dir
from .config import XTB_REFERENCE_SIGNATURE
from .inference_bundle import InferenceBundle, resolve_bundle_run, validate_persisted_bundle
from .smoke_builder import load_xtb_xyz, load_cache_index
from .shared_data import load_shared_quantum_rows

logger = logging.getLogger(__name__)

from ..model_contracts import UNIMOL2_TARGET_COUNT as _TARGET_COUNT
_CONTRACT_VERSION = "u3b_r3_v1"


def _full_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _compute_target_hash(target_names: List[str]) -> str:
    return _full_sha256(
        json.dumps(target_names, sort_keys=True, ensure_ascii=False).encode()
    )


def _validate_resumed_chunk(
    chunk_path: Path,
    target_names: List[str],
    bundle_checksum: str,
    expected_sha256: Optional[str] = None,
) -> Tuple[int, Set[str], str]:
    raw = chunk_path.read_bytes()
    sha = _full_sha256(raw)
    if expected_sha256 and sha != expected_sha256:
        raise RuntimeError(
            f"Chunk SHA256 mismatch on resume: {chunk_path.name}"
        )

    chunk = json.loads(raw)
    mol_ids = set()
    expected_targets = set(target_names)
    for key, val in chunk.items():
        if not isinstance(val, dict):
            raise RuntimeError(f"{chunk_path.name}: record for {key} is not a dict")

        mol_id = val.get("mol_id")
        if mol_id != key:
            raise RuntimeError(f"{chunk_path.name}: mol_id mismatch {key} != {mol_id}")

        targets = val.get("targets")
        if not isinstance(targets, dict) or len(targets) != _TARGET_COUNT:
            raise RuntimeError(
                f"{chunk_path.name}/{key}: targets has {len(targets) if isinstance(targets, dict) else 'N/A'} entries, need {_TARGET_COUNT}"
            )

        if set(targets) != expected_targets:
            raise RuntimeError(f"{chunk_path.name}/{key}: target name mismatch")

        finite = 0
        for tname, tval in targets.items():
            if tval is not None and np.isfinite(tval):
                finite += 1
            elif tval is not None:
                raise RuntimeError(f"{chunk_path.name}/{key}: target {tname} non-finite: {tval}")

        if finite != _TARGET_COUNT:
            raise RuntimeError(
                f"{chunk_path.name}/{key}: {finite}/{_TARGET_COUNT} finite values"
            )

        if val.get("bundle_checksum") != bundle_checksum:
            raise RuntimeError(
                f"{chunk_path.name}/{key}: bundle_checksum mismatch"
            )

        mol_ids.add(mol_id)

    return len(chunk), mol_ids, sha


def run_inference(
    run_dir: Optional[str],
    heartbeat_path: str,
    state_dir: str = str(quantum_state_path("unimol2")),
    chunk_size: int = 500,
    resume: bool = True,
    version: Optional[str] = None,
):
    if run_dir and version:
        raise ValueError("use either run_dir or version, not both")
    if not run_dir:
        run_dir = str(resolve_bundle_run(version))
    t0 = time.perf_counter()
    bp = Path(run_dir) / "inference_bundle.json"
    validate_persisted_bundle(str(bp), run_dir)

    bundle = InferenceBundle(run_dir)
    if not bundle.load():
        raise RuntimeError("Bundle load failed")
    target_names = bundle.target_names
    assert len(target_names) == _TARGET_COUNT
    target_hash = _compute_target_hash(target_names)

    ci = load_cache_index()
    rows = [row for row in load_shared_quantum_rows() if row["mol_id"] in ci]

    candidates = []
    n_missing_xyz = 0
    for row in rows:
        mid = str(row["mol_id"])
        if load_xtb_xyz(mid) is None:
            n_missing_xyz += 1
            continue
        candidates.append(mid)

    base = project_path(state_dir) / "u3b_r2"
    base.mkdir(parents=True, exist_ok=True)

    active = base / "active_manifest.json"
    completed: Set[str] = set()
    chunks_done: Set[str] = set()
    chunk_hashes: Dict[str, str] = {}
    chunk_counts: Dict[str, int] = {}
    n_fail = 0
    failures: Dict[str, List[str]] = {}

    if resume and active.exists():
        prev_m = json.loads(active.read_text())
        cv = prev_m.get("contract_version")
        if cv and cv != _CONTRACT_VERSION:
            raise RuntimeError(
                f"contract_version mismatch: manifest={cv}, expected={_CONTRACT_VERSION}"
            )

        prev_target_hash = prev_m.get("target_hash", "")
        if prev_target_hash and prev_target_hash != target_hash:
            raise RuntimeError("target hash mismatch with active manifest")

        prev_bc = prev_m.get("bundle_checksum", "")
        if prev_bc and prev_bc != bundle.bundle_checksum:
            raise RuntimeError("bundle_checksum mismatch with active manifest")

        prev_geo = prev_m.get("geometry_signature", "")
        if prev_geo and prev_geo != XTB_REFERENCE_SIGNATURE:
            raise RuntimeError("geometry_signature mismatch with active manifest")

        # Strict resume: validate every referenced chunk
        prev_chunks = prev_m.get("completed_chunks") or prev_m.get("chunk_relative_paths") or []
        prev_hashes = prev_m.get("chunk_sha256") or prev_m.get("chunk_hashes") or {}

        for cname in prev_chunks:
            cp = base / cname
            if not cp.exists():
                logger.warning("Chunk %s from manifest not found; will recompute", cname)
                continue

            expected_sha = prev_hashes.get(cname) if prev_hashes else None
            try:
                n_rec, mol_ids, sha = _validate_resumed_chunk(
                    cp, target_names, bundle.bundle_checksum, expected_sha
                )
                chunk_hashes[cname] = sha
                chunk_counts[cname] = n_rec
                chunks_done.add(cname)
                completed.update(mol_ids)
                logger.info("Resume validated chunk %s: %d records [PASS]", cname, n_rec)
            except RuntimeError as e:
                logger.error("Resume chunk %s validation failed: %s", cname, e)
        logger.info("Resume: %d validated chunks, %d completed mol_ids",
                    len(chunks_done), len(completed))

    remaining = [m for m in candidates if m not in completed]
    n_total = len(remaining)

    def _hb(phase, done, total, elapsed, **kw):
        p = Path(heartbeat_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        d = {}
        if p.exists():
            try:
                d = json.loads(p.read_text())
            except Exception:
                pass
        d.update({"phase": phase, "completed": done, "total": total,
                   "elapsed_s": round(elapsed, 1),
                   "timestamp": datetime.now(timezone.utc).isoformat(),
                   "pid": os.getpid(), **kw})
        p.write_text(json.dumps(d))

    _hb("inference", len(completed), len(candidates), time.perf_counter() - t0)

    chunk_idx = len(chunks_done)
    n_ok = len(completed)

    for start in range(0, max(n_total, 0), chunk_size):
        cid = f"chunk_{chunk_idx:04d}"
        if cid in chunks_done:
            chunk_idx += 1
            continue

        chunk_ids = remaining[start:start + chunk_size]
        atoms_list = []
        coords_list = []
        valid_ids = []
        for mid in chunk_ids:
            xyz = load_xtb_xyz(mid)
            if xyz is None:
                continue
            c, s = xyz
            atoms_list.append(s)
            coords_list.append(c.astype(np.float64))
            valid_ids.append(mid)

        if not valid_ids:
            chunk_idx += 1
            continue

        try:
            results = bundle.predict_batch_xyz(atoms_list, coords_list)
            records = {}
            for mid, r in zip(valid_ids, results):
                vals = {}
                for name in target_names:
                    v = r["predictions"].get(name, {})
                    vals[name] = v.get("value") if v and v.get("finite") else None
                records[mid] = {
                    "mol_id": mid,
                    "targets": vals,
                    "bundle_checksum": r["provenance"]["bundle_checksum"],
                    "n_finite": sum(1 for vv in vals.values() if vv is not None and np.isfinite(vv)),
                }
                completed.add(mid)

            cp = base / f"{cid}.json"
            tmp = base / f".{cid}_tmp.json"
            tmp.write_text(json.dumps(records, sort_keys=False, ensure_ascii=False))
            os.replace(str(tmp), str(cp))
            chunk_hashes[cid] = _full_sha256(cp.read_bytes())
            chunk_counts[cid] = len(valid_ids)
            chunks_done.add(cid)
            n_ok += len(valid_ids)
        except Exception as e:
            for mid in valid_ids:
                failures.setdefault(str(e)[:120], []).append(mid)
            n_fail += len(valid_ids)

        active.write_text(json.dumps({
            "contract_version": _CONTRACT_VERSION,
            "task_id": "unimol2_fullpool_contract_v1",
            "bundle_checksum": bundle.bundle_checksum,
            "checkpoint_sha256": bundle._checkpoint_sha256,
            "geometry_signature": XTB_REFERENCE_SIGNATURE,
            "target_names": target_names,
            "target_hash": target_hash,
            "n_candidates": len(candidates),
            "n_completed": len(completed),
            "n_failed": n_fail,
            "n_missing_xyz": n_missing_xyz,
            "chunk_size": chunk_size,
            "completed_mol_ids": sorted(completed),
            "chunk_relative_paths": sorted(chunks_done),
            "chunk_sha256": chunk_hashes,
            "chunk_record_counts": chunk_counts,
            "execution_mode": "sequential_3d_api",
            "actual_model_call_size": 1,
            "verified_at": datetime.now(timezone.utc).isoformat(),
        }, indent=2, ensure_ascii=False))

        _hb("inference", len(completed), len(candidates), time.perf_counter() - t0,
            n_ok=len(completed), n_fail=n_fail)

        if start % (chunk_size * 10) == 0 or start + chunk_size >= max(n_total, 0):
            logger.info("Chunk %d: %d ok, %d fail", chunk_idx, n_ok, n_fail)

        chunk_idx += 1

    elapsed = time.perf_counter() - t0
    _hb("done", len(completed), len(candidates), elapsed)

    summary = json.loads(active.read_text())
    summary["elapsed_s"] = round(elapsed, 1)

    logger.info("Complete: %d predictions in %.0fs", len(completed), elapsed)
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default=None, help="Explicit bundle run directory")
    p.add_argument("--version", default=None, help="Uni-Mol2 release version (default: latest verified)")
    p.add_argument(
        "--heartbeat-path",
        default=str(runtime_log_dir() / "unimol2_fullpool_inference_heartbeat.json"),
    )
    p.add_argument("--state-dir", default=str(quantum_state_path("unimol2")))
    p.add_argument("--chunk-size", type=int, default=500)
    p.add_argument("--no-resume", action="store_true")
    args = p.parse_args()
    run_inference(args.run_dir, args.heartbeat_path, args.state_dir,
                  args.chunk_size, resume=not args.no_resume, version=args.version)
