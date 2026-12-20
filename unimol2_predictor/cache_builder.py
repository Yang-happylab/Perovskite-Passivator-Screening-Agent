# -*- coding: utf-8 -*-
"""U2d: Full-corpus 3D embedding cache builder with shard-based resume."""

import hashlib, json, logging, os, sys, time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, TextIO

import numpy as np
import torch
from tqdm import tqdm

from .config import EMBEDDING_DIM, XTB_REFERENCE_SIGNATURE
from .real_backend import UniMol2RealBackend
from .paths import unimol2_audit_root
from .smoke_builder import load_xtb_xyz, load_manifest
from .shared_data import (
    load_certified_shared_quantum_rows,
    shared_quantum_identity_fingerprint,
)
from pool_bo.model_contracts import active_data_contract
from pool_bo.paths import project_path, versioned_output
from pool_bo.training_certification import TRAINING_CERTIFICATION_CONTRACT

logger = logging.getLogger(__name__)

SHARD_SIZE = 500
PROGRESS_LOG_INTERVAL = 500
EMBEDDING_CACHE_CONTRACT = "unimol2_embedding_cache_v3_certified"


class EmbeddingCacheContractError(RuntimeError):
    pass


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temp.replace(path)


def validate_embedding_cache(cache_signature: str) -> dict:
    """Validate a completed embedding cache without loading Uni-Mol2."""
    from pool_bo.generation.molecule_identity import is_molecule_id

    base = project_path("data/cache/unimol2") / str(cache_signature)
    manifest_path = base / "cache_manifest.json"
    index_path = base / "index.json"
    if not base.is_dir():
        raise EmbeddingCacheContractError(f"embedding cache not found: {base}")
    if not manifest_path.is_file():
        raise EmbeddingCacheContractError(
            f"embedding cache has no cache_manifest.json: {base}"
        )
    try:
        cache_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise EmbeddingCacheContractError(
            f"embedding cache manifest is unreadable: {error}"
        ) from error
    current = active_data_contract()
    expected = {
        "cache_contract": EMBEDDING_CACHE_CONTRACT,
        "cache_signature": str(cache_signature),
        **current,
        "geometry_signature": XTB_REFERENCE_SIGNATURE,
        "execution_mode": "sequential_3d_api",
        "actual_model_call_size": 1,
        "embedding_dim": EMBEDDING_DIM,
        "dtype": "float32",
        "training_certification_contract": TRAINING_CERTIFICATION_CONTRACT,
    }
    mismatches = {
        key: {"observed": cache_manifest.get(key), "expected": value}
        for key, value in expected.items()
        if cache_manifest.get(key) != value
    }
    if mismatches:
        raise EmbeddingCacheContractError(
            f"embedding cache contract mismatch: {mismatches}"
        )
    status = cache_manifest.get("status")
    if status is not None and status != "complete":
        raise EmbeddingCacheContractError(
            f"embedding cache status is not complete: {status!r}"
        )
    if not index_path.is_file():
        raise EmbeddingCacheContractError(f"embedding cache index is missing: {index_path}")
    index_bytes = index_path.read_bytes()
    if hashlib.sha256(index_bytes).hexdigest() != cache_manifest.get("index_sha256"):
        raise EmbeddingCacheContractError("embedding cache index checksum mismatch")
    try:
        index = json.loads(index_bytes.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise EmbeddingCacheContractError(f"embedding cache index is unreadable: {error}") from error
    if not isinstance(index, dict):
        raise EmbeddingCacheContractError("embedding cache index must be one JSON object")
    try:
        n_completed = int(cache_manifest.get("n_completed", -1))
        n_candidates = int(cache_manifest.get("n_candidates", -1))
        failure_counts = {
            key: int(cache_manifest.get(key, -1))
            for key in (
                "n_failed",
                "n_excluded_missing_xyz",
                "n_excluded_parse",
            )
        }
    except (TypeError, ValueError) as error:
        raise EmbeddingCacheContractError(
            f"embedding cache manifest has invalid completion counts: {error}"
        ) from error
    if n_completed != len(index):
        raise EmbeddingCacheContractError(
            "embedding cache n_completed does not match index size"
        )
    if n_candidates <= 0 or len(index) != n_candidates:
        raise EmbeddingCacheContractError(
            "embedding cache is incomplete: "
            f"n_candidates={n_candidates}, n_completed={len(index)}"
        )
    nonzero_failures = {
        key: value for key, value in failure_counts.items() if value != 0
    }
    if nonzero_failures:
        raise EmbeddingCacheContractError(
            f"embedding cache contains failed or excluded rows: {nonzero_failures}"
        )
    observed_identity_fingerprint = shared_quantum_identity_fingerprint(
        {"mol_id": mol_id} for mol_id in index
    )
    if observed_identity_fingerprint != cache_manifest.get("identity_fingerprint"):
        raise EmbeddingCacheContractError(
            "embedding cache identity fingerprint does not match its index"
        )
    shard_locations: dict[str, list[int]] = {}
    for mol_id, location in index.items():
        if not is_molecule_id(mol_id):
            raise EmbeddingCacheContractError(
                f"embedding cache contains a non-current mol_id: {mol_id}"
            )
        if not isinstance(location, dict):
            raise EmbeddingCacheContractError(f"invalid index location for {mol_id}")
        shard = int(location.get("shard", -1))
        offset = int(location.get("offset", -1))
        if shard < 0 or offset < 0:
            raise EmbeddingCacheContractError(f"invalid index location for {mol_id}")
        shard_locations.setdefault(f"shard_{shard:04d}.npy", []).append(offset)
    missing_shards = sorted(
        name for name in shard_locations if not (base / name).is_file()
    )
    if missing_shards:
        raise EmbeddingCacheContractError(
            f"embedding cache shards are missing: {missing_shards[:5]}"
        )
    for name, offsets in sorted(shard_locations.items()):
        try:
            shard = np.load(base / name, mmap_mode="r", allow_pickle=False)
        except (OSError, ValueError) as error:
            raise EmbeddingCacheContractError(
                f"embedding cache shard is unreadable: {name}: {error}"
            ) from error
        if shard.ndim != 2 or shard.shape[1] != EMBEDDING_DIM:
            raise EmbeddingCacheContractError(
                f"embedding cache shard has invalid shape: {name}: {shard.shape}"
            )
        if shard.dtype != np.dtype("float32"):
            raise EmbeddingCacheContractError(
                f"embedding cache shard has invalid dtype: {name}: {shard.dtype}"
            )
        if len(offsets) != len(set(offsets)) or set(offsets) != set(range(shard.shape[0])):
            raise EmbeddingCacheContractError(
                f"embedding cache index does not cover {name} exactly once"
            )
    for key in (
        "checkpoint_sha256",
        "identity_fingerprint",
        "training_certification_scan_id",
        "training_certification_manifest_sha256",
        "training_certification_records_sha256",
    ):
        if not isinstance(cache_manifest.get(key), str) or not cache_manifest[key]:
            raise EmbeddingCacheContractError(
                f"embedding cache manifest has no {key}"
            )
    return cache_manifest


def _hb(heartbeat_path: str | Path, phase: str, completed: int, total: int,
        elapsed: float, **kw):
    p = project_path(heartbeat_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    d = {}
    if p.exists():
        try:
            d = json.loads(p.read_text())
        except Exception:
            pass
    d.update({"phase": phase, "completed": completed, "total": total,
               "elapsed_s": round(elapsed, 1),
               "timestamp": datetime.now(timezone.utc).isoformat(),
               "pid": os.getpid(), **kw})
    p.write_text(json.dumps(d))


class _CacheBuildProgress:
    """TTY progress bar plus bounded non-interactive progress logging."""

    def __init__(
        self,
        *,
        total: int,
        resume_count: int,
        show_progress: bool | None,
        stream: TextIO | None = None,
        log_interval: int = PROGRESS_LOG_INTERVAL,
    ) -> None:
        self.total = int(total)
        self.resume_count = int(resume_count)
        self.stream = stream if stream is not None else sys.stderr
        self.log_interval = max(1, int(log_interval))
        self.new_processed = 0
        self._started = time.perf_counter()
        self._last_summary_new_processed = -1
        self._show_bar = (
            bool(getattr(self.stream, "isatty", lambda: False)())
            if show_progress is None
            else bool(show_progress)
        )
        self._bar = None
        if self._show_bar:
            self._bar = tqdm(
                total=self.total,
                initial=self.resume_count,
                desc="Uni-Mol2 cache",
                unit="mol",
                ascii=True,
                dynamic_ncols=True,
                mininterval=0.5,
                file=self.stream,
            )

    def advance(
        self,
        *,
        new_ok: int,
        failed: int,
        missing_xyz: int,
        parse_failed: int,
    ) -> None:
        self.new_processed += 1
        if self._bar is not None:
            self._bar.set_postfix_str(
                "ok={} fail={} xyz={} parse={}".format(
                    self.resume_count + int(new_ok),
                    int(failed),
                    int(missing_xyz),
                    int(parse_failed),
                ),
                refresh=False,
            )
            self._bar.update(1)
        if self.new_processed % self.log_interval == 0:
            self._emit_summary(
                new_ok=new_ok,
                failed=failed,
                missing_xyz=missing_xyz,
                parse_failed=parse_failed,
            )

    def finish(
        self,
        *,
        new_ok: int,
        failed: int,
        missing_xyz: int,
        parse_failed: int,
    ) -> None:
        if self._last_summary_new_processed != self.new_processed:
            self._emit_summary(
                new_ok=new_ok,
                failed=failed,
                missing_xyz=missing_xyz,
                parse_failed=parse_failed,
            )
        self.close()

    def close(self) -> None:
        if self._bar is not None:
            self._bar.close()
            self._bar = None

    def _emit_summary(
        self,
        *,
        new_ok: int,
        failed: int,
        missing_xyz: int,
        parse_failed: int,
    ) -> None:
        elapsed = time.perf_counter() - self._started
        line = (
            "[PROGRESS] processed={} total={} ok={} resume={} new={} "
            "failed={} missing_xyz={} parse={} elapsed_s={:.1f} "
            "rate_mol_s={:.2f}"
        ).format(
            self.resume_count + self.new_processed,
            self.total,
            self.resume_count + int(new_ok),
            self.resume_count,
            int(new_ok),
            int(failed),
            int(missing_xyz),
            int(parse_failed),
            elapsed,
            self.new_processed / max(elapsed, 0.001),
        )
        if self._bar is not None:
            tqdm.write(line, file=self.stream)
        else:
            logger.info(line)
        self._last_summary_new_processed = self.new_processed


def build_embedding_cache(
    cache_dir: str,
    heartbeat_path: str | Path | None = None,
    max_molecules: int = 0,
    audit_dir: str | Path | None = None,
    show_progress: bool | None = None,
) -> Dict:
    t0 = time.perf_counter()
    if audit_dir is not None:
        resolved_audit_dir = project_path(audit_dir)
    elif heartbeat_path is not None:
        resolved_audit_dir = project_path(heartbeat_path).parent
    else:
        resolved_audit_dir = versioned_output(unimol2_audit_root(), "cache_build")
    resolved_heartbeat = (
        project_path(heartbeat_path)
        if heartbeat_path is not None
        else resolved_audit_dir / "progress.json"
    )
    _hb(resolved_heartbeat, "init", 0, 0, 0)

    manifest = load_manifest()
    rows, certification = load_certified_shared_quantum_rows(include_properties=True)
    rows_by_id = {str(row["mol_id"]): row for row in rows}

    backend = UniMol2RealBackend()
    if not backend.load():
        raise RuntimeError("Uni-Mol2 84M not available")

    ordered_mol_ids = sorted(rows_by_id)
    if max_molecules > 0:
        ordered_mol_ids = ordered_mol_ids[:max_molecules]

    data_contract = active_data_contract()
    identity_fingerprint = shared_quantum_identity_fingerprint(
        rows_by_id[mol_id] for mol_id in ordered_mol_ids
    )
    cache_sig_input = json.dumps({
        "cache_contract": EMBEDDING_CACHE_CONTRACT,
        "backend_checkpoint_sha256": backend.checkpoint_sha256,
        "geometry_signature": XTB_REFERENCE_SIGNATURE,
        "execution_mode": "sequential_3d_api",
        **data_contract,
        "identity_fingerprint": identity_fingerprint,
        "training_certification_contract": certification.manifest["contract"],
        "training_certification_scan_id": certification.scan_id,
        "training_certification_manifest_sha256": certification.manifest_sha256,
        "training_certification_records_sha256": certification.manifest[
            "records_sha256"
        ],
    }, sort_keys=True)
    cache_sig = hashlib.sha256(cache_sig_input.encode()).hexdigest()[:16]

    base = project_path(cache_dir) / cache_sig
    base.mkdir(parents=True, exist_ok=True)
    index_path = base / "index.json"

    # Load existing index for resume
    index: Dict[str, dict] = {}
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        logger.info("Resume: %d embeddings already cached", len(index))

    n_total = len(ordered_mol_ids)
    resume_count = sum(mol_id in index for mol_id in ordered_mol_ids)
    n_excluded_missing_xyz = 0
    n_excluded_parse = 0
    n_completed = 0
    n_skipped = 0
    n_failed = 0
    failures: Dict[str, List[str]] = {}
    head_counts: Dict[str, int] = {}

    embeddings_list = []
    embedding_ids: list[str] = []
    current_shard = 1 + max(
        (int(value["shard"]) for value in index.values()),
        default=-1,
    )

    _hb(
        resolved_heartbeat,
        "building",
        resume_count,
        n_total,
        time.perf_counter() - t0,
        processed=resume_count,
        durable_cached=len(index),
        n_bypass_cache=0,
    )

    from collections import Counter
    from rdkit import Chem

    progress = _CacheBuildProgress(
        total=n_total,
        resume_count=resume_count,
        show_progress=show_progress,
    )
    n_attempted = 0
    loop_completed = False
    try:
        for mol_id in ordered_mol_ids:
            row = rows_by_id[mol_id]
            ht = str(row["head_type"])
            head_counts[ht] = head_counts.get(ht, 0) + 1

            if mol_id in index:
                n_skipped += 1
                continue

            try:
                xyz = load_xtb_xyz(mol_id)
                if xyz is None:
                    n_excluded_missing_xyz += 1
                    continue

                coords, symbols = xyz
                smiles = str(row["canonical_smiles"])
                mol = Chem.MolFromSmiles(smiles)
                if mol is None:
                    n_excluded_parse += 1
                    continue
                mol_h = Chem.AddHs(mol)
                rdkit_syms = [a.GetSymbol() for a in mol_h.GetAtoms()]
                if (
                    len(symbols) != len(rdkit_syms)
                    or Counter(symbols) != Counter(rdkit_syms)
                ):
                    n_excluded_parse += 1
                    continue

                try:
                    emb = backend.compute_embeddings_3d(
                        [symbols],
                        [coords.astype(np.float64)],
                    )
                    if not np.all(np.isfinite(emb)):
                        failures.setdefault(
                            "non_finite_embedding", []
                        ).append(mol_id)
                        n_failed += 1
                        continue
                    embeddings_list.append(emb[0])
                    embedding_ids.append(mol_id)
                    n_completed += 1
                except Exception as error:
                    failures.setdefault(str(error)[:120], []).append(mol_id)
                    n_failed += 1
                    continue

                # Write shard when it reaches SHARD_SIZE.
                if len(embeddings_list) >= SHARD_SIZE:
                    shard_data = np.stack(embeddings_list, axis=0).astype(np.float32)
                    shard_path = base / f"shard_{current_shard:04d}.npy"
                    import tempfile
                    fd, tmp = tempfile.mkstemp(
                        dir=str(base),
                        prefix=".shard_tmp_",
                        suffix=".npy",
                    )
                    os.close(fd)
                    np.save(tmp, shard_data)
                    os.replace(tmp, str(shard_path))
                    for j, embedded_mol_id in enumerate(embedding_ids):
                        index[embedded_mol_id] = {
                            "shard": current_shard,
                            "offset": j,
                        }
                    current_shard += 1
                    embeddings_list = []
                    embedding_ids = []
            finally:
                n_attempted += 1
                progress.advance(
                    new_ok=n_completed,
                    failed=n_failed,
                    missing_xyz=n_excluded_missing_xyz,
                    parse_failed=n_excluded_parse,
                )
                if n_attempted % 200 == 0:
                    _atomic_json(index_path, index)
                    _hb(
                        resolved_heartbeat,
                        "building",
                        resume_count + n_completed,
                        n_total,
                        time.perf_counter() - t0,
                        processed=resume_count + n_attempted,
                        durable_cached=len(index),
                        n_skipped=n_skipped,
                        n_failed=n_failed,
                        n_excluded_xyz=n_excluded_missing_xyz,
                        n_excluded_parse=n_excluded_parse,
                        peak_vram_mb=round(
                            torch.cuda.max_memory_allocated() / 1e6,
                            1,
                        ),
                    )
        loop_completed = True
    finally:
        if not loop_completed:
            progress.close()

    cache_index_persisted = False
    try:
        # Write final partial shard before reporting final progress.
        if embeddings_list:
            shard_data = np.stack(embeddings_list, axis=0).astype(np.float32)
            shard_path = base / f"shard_{current_shard:04d}.npy"
            import tempfile
            fd, tmp = tempfile.mkstemp(
                dir=str(base),
                prefix=".shard_tmp_",
                suffix=".npy",
            )
            os.close(fd)
            np.save(tmp, shard_data)
            os.replace(tmp, str(shard_path))
            for j, embedded_mol_id in enumerate(embedding_ids):
                index[embedded_mol_id] = {
                    "shard": current_shard,
                    "offset": j,
                }
            current_shard += 1

        _atomic_json(index_path, index)
        cache_index_persisted = True
    finally:
        if not cache_index_persisted:
            progress.close()

    progress.finish(
        new_ok=n_completed,
        failed=n_failed,
        missing_xyz=n_excluded_missing_xyz,
        parse_failed=n_excluded_parse,
    )
    elapsed = time.perf_counter() - t0

    # Audit labels from the same certified snapshot used to build this cache.
    target_mask = np.zeros((len(ordered_mol_ids), manifest.n_targets), dtype=bool)
    for i, mid in enumerate(ordered_mol_ids):
        props = rows_by_id[mid]["props"]
        for j, name in enumerate(manifest.target_names):
            v = props.get(name)
            if v is not None and isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v):
                target_mask[i, j] = True
    coverage = float(target_mask.mean())
    build_status = (
        "complete"
        if (
            len(index) == n_total
            and n_failed == 0
            and n_excluded_missing_xyz == 0
            and n_excluded_parse == 0
        )
        else "incomplete"
    )

    cache_manifest = {
        "task": "u2d_full_embedding_cache",
        "status": build_status,
        "cache_contract": EMBEDDING_CACHE_CONTRACT,
        **data_contract,
        "cache_signature": cache_sig,
        "cache_dir": str(base),
        "audit_dir": str(resolved_audit_dir),
        "n_candidates": n_total,
        "n_completed": len(index),
        "n_new": n_completed,
        "n_skipped_resume": n_skipped,
        "n_excluded_missing_xyz": n_excluded_missing_xyz,
        "n_excluded_parse": n_excluded_parse,
        "n_failed": n_failed,
        "head_counts": head_counts,
        "target_coverage": round(coverage, 4),
        "n_shards": current_shard,
        "shard_size": SHARD_SIZE,
        "embedding_dim": EMBEDDING_DIM,
        "dtype": "float32",
        "execution_mode": "sequential_3d_api",
        "actual_model_call_size": 1,
        "geometry_signature": XTB_REFERENCE_SIGNATURE,
        "checkpoint_sha256": backend.checkpoint_sha256,
        "target_manifest_signature_at_build": manifest.signature,
        "identity_fingerprint": identity_fingerprint,
        "training_certification_contract": certification.manifest["contract"],
        "training_certification_scan_id": certification.scan_id,
        "training_certification_manifest_sha256": certification.manifest_sha256,
        "training_certification_records_sha256": certification.manifest[
            "records_sha256"
        ],
        "index_sha256": hashlib.sha256(index_path.read_bytes()).hexdigest(),
        "elapsed_s": round(elapsed, 1),
        "throughput_samples_per_s": round(n_completed / max(elapsed, 0.01), 1),
        "peak_vram_allocated_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1),
        "peak_vram_reserved_mb": round(torch.cuda.max_memory_reserved() / 1e6, 1),
        "failure_reasons": {k: len(v) for k, v in sorted(failures.items())},
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    out = resolved_audit_dir
    out.mkdir(parents=True, exist_ok=True)
    _atomic_json(base / "cache_manifest.json", cache_manifest)
    _atomic_json(out / "cache_manifest.json", cache_manifest)

    _hb(
        resolved_heartbeat,
        "done" if build_status == "complete" else "incomplete",
        len(index),
        n_total,
        elapsed,
        processed=n_total,
        durable_cached=len(index),
        n_new=n_completed,
        n_skipped=n_skipped,
        n_failed=n_failed,
        n_excluded_xyz=n_excluded_missing_xyz,
        n_excluded_parse=n_excluded_parse,
    )
    if build_status == "complete":
        logger.info(
            "Cache built: %d embeddings in %d shards, %d skipped, %.1fs",
            n_completed,
            current_shard,
            n_skipped,
            elapsed,
        )
    else:
        logger.error(
            "Cache incomplete: cached=%d/%d failed=%d missing_xyz=%d parse=%d",
            len(index),
            n_total,
            n_failed,
            n_excluded_missing_xyz,
            n_excluded_parse,
        )
    return cache_manifest


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--cache-dir", default="data/cache/unimol2")
    p.add_argument(
        "--heartbeat-path",
        default=None,
        help="Progress JSON path. Default: progress.json in a versioned Uni-Mol2 audit directory.",
    )
    p.add_argument(
        "--audit-dir",
        default=None,
        help="Audit directory for cache_manifest.json. Defaults beside --heartbeat-path or to a versioned directory.",
    )
    p.add_argument("--max-molecules", type=int, default=0)
    p.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable the interactive progress bar; periodic progress logs remain enabled.",
    )
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    result = build_embedding_cache(
        args.cache_dir,
        args.heartbeat_path,
        args.max_molecules,
        audit_dir=args.audit_dir,
        show_progress=False if args.no_progress else None,
    )
    print(json.dumps({
        "status": result["status"],
        "cache_signature": result["cache_signature"],
        "n_candidates": result["n_candidates"],
        "n_completed": result["n_completed"],
        "n_failed": result["n_failed"],
        "n_excluded_missing_xyz": result["n_excluded_missing_xyz"],
        "n_excluded_parse": result["n_excluded_parse"],
        "cache_manifest": str(Path(result["audit_dir"]) / "cache_manifest.json"),
    }, sort_keys=True))
    if result["status"] != "complete":
        raise SystemExit(1)
