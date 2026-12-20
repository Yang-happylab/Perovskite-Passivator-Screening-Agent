# -*- coding: utf-8 -*-
"""
Deterministic quantum schema probe CLI.

Reads shared_quantum_cache.sqlite through discover_targets and atomically writes
a compact JSON report.  This is the Worker-verifiable pre-training gate:
it proves that the real cache can supply a quantum target schema before
any Uni-Mol2 production training is attempted.

Usage:
  python -m pool_bo.unimol2_predictor.schema_probe \
      --cache data/state/shared_quantum_cache.sqlite

  python -m pool_bo.unimol2_predictor.schema_probe \
      --cache data/state/shared_quantum_cache.sqlite \
      --output /dev/null \
      --require-fields
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

from pool_bo.paths import project_path, shared_quantum_cache_path, versioned_output
from .target_discovery import discover_targets
from .config import MIN_COVERAGE_FRACTION
from .paths import unimol2_audit_root
from .paths import target_manifest_path
from pool_bo.model_contracts import UNIMOL2_TARGET_COUNT

logger = logging.getLogger(__name__)


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Uni-Mol2 deterministic quantum schema probe",
    )
    p.add_argument("--cache", type=str, default=str(shared_quantum_cache_path()),
                   help="Shared raw-quantum SQLite path (project-relative or absolute)")
    p.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON report path. Default: report.json in a versioned Uni-Mol2 audit directory.",
    )
    p.add_argument("--require-fields", action="store_true",
                   help="Exit non-zero if zero quantum fields are accepted")
    p.add_argument("--all-fields", action="store_true",
                   help="Retain all numeric quantum fields with tiered label modes")
    p.add_argument(
        "--write-target-manifest",
        action="store_true",
        help=(
            "Atomically replace the canonical current-contract target_manifest.json. "
            "This implies --all-fields and requires the configured target count."
        ),
    )
    p.add_argument("--min-coverage", type=float, default=MIN_COVERAGE_FRACTION,
                   help=f"Minimum per-field coverage fraction (default: {MIN_COVERAGE_FRACTION})")
    return p


def _cache_identity(cache_path: str) -> Dict:
    p = Path(cache_path).resolve()
    info = {
        "path": str(p),
        "exists": p.exists(),
    }
    if p.exists():
        info["byte_size"] = p.stat().st_size
        sha = hashlib.sha256()
        with open(p, "rb") as f:
            while True:
                chunk = f.read(1 << 20)
                if not chunk:
                    break
                sha.update(chunk)
        info["sha256"] = sha.hexdigest()
    return info


def _atomic_write(path: str, content: str) -> None:
    dest = Path(path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(dest.parent), prefix=".schema_probe_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp, str(dest))
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _build_report(manifest, cache_path: str, elapsed_s: float) -> Dict:
    accepted = []
    for f in manifest.fields:
        accepted.append({
            "name": f.name,
            "category": f.category,
            "source": f.source,
            "n_finite": f.n_finite,
            "n_total": f.n_total,
            "coverage": round(f.n_finite / max(f.n_total, 1), 6),
            "robust_scale": round(f.robust_scale, 6),
            "label_mode": f.label_mode,
        })

    cats: Dict[str, List[str]] = {}
    for f in manifest.fields:
        cats.setdefault(f.category, []).append(f.name)
    category_counts = {k: len(v) for k, v in sorted(cats.items())}

    cov_values = [a["coverage"] for a in accepted]
    coverage_summary = {}
    if cov_values:
        s = sorted(cov_values)
        coverage_summary = {
            "min": round(s[0], 6),
            "median": round(s[len(s) // 2], 6),
            "max": round(s[-1], 6),
        }

    tier_counts = {"complete": 0, "masked": 0, "sparse_masked": 0}
    for f in manifest.fields:
        tier_counts[f.label_mode] = tier_counts.get(f.label_mode, 0) + 1

    return {
        "schema_version": manifest.schema_version,
        "data_contract_schema": manifest.data_contract_schema,
        "identity_version": manifest.identity_version,
        "identity_contract": manifest.identity_contract,
        "quantum_signature": manifest.quantum_signature,
        "fragment_descriptor_schema": manifest.fragment_descriptor_schema,
        "manifest_signature": manifest.signature,
        "cache_identity": _cache_identity(cache_path),
        "is_provisional": manifest.is_provisional,
        "n_accepted": manifest.n_targets,
        "n_excluded": len(manifest.excluded_reason),
        "accepted_fields": accepted,
        "excluded_reason": dict(manifest.excluded_reason),
        "category_counts": category_counts,
        "coverage_summary": coverage_summary,
        "tier_counts": tier_counts,
        "min_coverage_fraction": MIN_COVERAGE_FRACTION,
        "elapsed_s": round(elapsed_s, 2),
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    import time
    t0 = time.perf_counter()

    cache_path = str(project_path(args.cache))
    if not Path(cache_path).exists():
        logger.error("Cache file not found: %s", cache_path)
        return 1

    output_path = (project_path(args.output) if args.output
                   else versioned_output(unimol2_audit_root(), "schema_probe") / "report.json")
    logger.info("Streaming cache: %s", cache_path)
    try:
        manifest = discover_targets(
            cache_path,
            min_coverage_fraction=args.min_coverage,
            all_fields=args.all_fields or args.write_target_manifest,
        )
    except (RuntimeError, ValueError) as e:
        logger.error("Streaming failed: %s", e)
        report = {
            "status": "streaming_blocked",
            "error": str(e),
            "cache_identity": _cache_identity(cache_path),
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        _atomic_write(str(output_path), json.dumps(report, indent=2, ensure_ascii=False))
        return 1

    elapsed = time.perf_counter() - t0
    report = _build_report(manifest, cache_path, elapsed)

    if manifest.n_targets == 0:
        report["status"] = "no_accepted_fields"
        logger.warning("Zero quantum fields accepted")
        _atomic_write(str(output_path), json.dumps(report, indent=2, ensure_ascii=False))
        if args.require_fields:
            return 2
        return 0

    report["status"] = "ok"
    logger.info(
        "Schema probe complete: %d accepted, %d excluded, elapsed=%.1fs",
        manifest.n_targets, len(manifest.excluded_reason), elapsed,
    )

    _atomic_write(str(output_path), json.dumps(report, indent=2, ensure_ascii=False))
    logger.info("Report written to %s", output_path)
    if args.write_target_manifest:
        if manifest.n_targets != UNIMOL2_TARGET_COUNT:
            logger.error(
                "Refusing target manifest write: found %d targets, expected %d",
                manifest.n_targets,
                UNIMOL2_TARGET_COUNT,
            )
            return 3
        manifest_path = target_manifest_path()
        _atomic_write(
            str(manifest_path),
            json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False) + "\n",
        )
        logger.info("Current target manifest written to %s", manifest_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
