# -*- coding: utf-8 -*-
"""
Target-field discovery from the shared raw-quantum SQLite cache.

Iterates cache entries without materializing the full JSON dict.
Discovers valid finite numeric quantum fields (xTB / Multiwfn / calibrated),
collects coverage statistics, and builds a signed TargetManifest.

RDKit and Mordred fields (SUP_*, Mordred_*) are explicitly excluded.
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np

from pool_bo.generation.quantum_cache import SharedQuantumCache
from .config import (
    MIN_COVERAGE_FRACTION,
    QUANTUM_SECTION_PREFIXES,
    NON_QUANTUM_PREFIXES,
    FIELD_CATEGORY_MAP,
)
from .schemas import TargetFieldMeta, TargetManifest

logger = logging.getLogger(__name__)


def _is_finite_numeric(val) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, (int, float)):
        return np.isfinite(val)
    return False


def _target_unit(name: str) -> str:
    from ..paths import NATIVE_QUANTUM
    return "D" if NATIVE_QUANTUM and name == "xtb_Dipole" else ""


def _is_quantum_field(name: str) -> bool:
    from ..paths import NATIVE_QUANTUM
    if NATIVE_QUANTUM and name in {"xtb_Dipole_x", "xtb_Dipole_y", "xtb_Dipole_z"}:
        return False
    for prefix in NON_QUANTUM_PREFIXES:
        if name.startswith(prefix):
            return False
    for prefix in QUANTUM_SECTION_PREFIXES:
        if name.startswith(prefix):
            return True
    return False


def _field_category(name: str) -> str:
    for prefix, cat in sorted(FIELD_CATEGORY_MAP.items(), key=lambda x: -len(x[0])):
        if name.startswith(prefix):
            return cat
    return "other"


def _robust_scale(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if len(finite) < 2:
        return 1.0
    q75, q25 = np.percentile(finite, [75, 25])
    return max(0.75 * (q75 - q25), 1e-12)


def _iter_cache_entries(path: str) -> Iterator[Dict]:
    """Yield shared-cache entries, with JSON fixture support for unit tests.

    Production callers pass ``shared_quantum_cache.sqlite``. JSON is retained
    only so deterministic isolated fixtures do not need SQLite setup; it is
    not an active project cache path.
    """
    import os
    from pathlib import Path
    if Path(path).suffix.lower() in {".sqlite", ".db"}:
        for smiles, entry in SharedQuantumCache(path).entries():
            yield {"smiles": smiles, "entry": entry}
        return
    file_size = os.path.getsize(path)

    try:
        import ijson
        with open(path, "rb") as f:
            parser = ijson.kvitems(f, "", use_float=True)
            for smiles, entry in parser:
                yield {"smiles": smiles, "entry": entry}
    except ImportError:
        if file_size < 16 * 1024 * 1024:
            with open(path, "r", encoding="utf-8") as f:
                cache = json.load(f)
            for smiles, entry in cache.items():
                yield {"smiles": smiles, "entry": entry}
        else:
            raise RuntimeError(
                "streaming cache reader requires ijson; install with 'pip install ijson' "
                "or generate a target manifest externally"
            )


def _label_mode(coverage: float) -> str:
    if coverage >= 1.0:
        return "complete"
    if coverage >= 0.5:
        return "masked"
    return "sparse_masked"


def discover_targets(
    cache_path: str,
    min_coverage_fraction: float = MIN_COVERAGE_FRACTION,
    all_fields: bool = False,
    progress_callback: Optional[Callable[[int], None]] = None,
) -> TargetManifest:
    """Discover valid quantum target fields from one raw-quantum source.

    Args:
        cache_path: shared SQLite path in production; JSON is fixture-only
        min_coverage_fraction: keep only fields present in >= this fraction of entries
        all_fields: when True, retain ALL numeric quantum fields regardless of
                    coverage, assigning label_mode (complete/masked/sparse_masked).
        progress_callback: optional callable(n_processed) for long scans

    Returns:
        TargetManifest with is_provisional=False and deterministic signature.
    """
    from pool_bo.model_contracts import active_data_contract

    data_contract = active_data_contract()
    field_values: Dict[str, List[float]] = {}
    field_sources: Dict[str, str] = {}
    field_units: Dict[str, str] = {}
    n_total = 0

    for item in _iter_cache_entries(cache_path):
        entry = item.get("entry", item)
        if not isinstance(entry, dict):
            continue
        if entry.get("status") == "failed":
            continue
        n_total += 1

        seen_in_entry: set = set()
        for section in ("props", "d3d", "cal"):
            sec_data = entry.get(section)
            if not isinstance(sec_data, dict):
                continue
            for key, val in sec_data.items():
                if key in seen_in_entry:
                    continue
                if not _is_quantum_field(key):
                    continue
                if not _is_finite_numeric(val):
                    continue
                seen_in_entry.add(key)
                if key not in field_values:
                    field_values[key] = []
                    field_sources[key] = section
                    field_units[key] = _target_unit(key)
                field_values[key].append(float(val))

        if progress_callback and n_total % 1000 == 0:
            progress_callback(n_total)

    if n_total == 0:
        logger.warning("No valid cache entries found in %s", cache_path)
        return TargetManifest.build([], {}, data_contract=data_contract)

    min_count = int(n_total * min_coverage_fraction)
    excluded: Dict[str, str] = {}
    field_metas: List[TargetFieldMeta] = []

    for name in sorted(field_values):
        vals = np.array(field_values[name], dtype=np.float64)
        n_finite = int(np.sum(np.isfinite(vals)))
        coverage = n_finite / n_total if n_total else 0.0
        rs = float(_robust_scale(vals))
        if all_fields:
            field_metas.append(TargetFieldMeta(
                name=name,
                category=_field_category(name),
                source=field_sources.get(name, "props"),
                unit=field_units.get(name, ""),
                n_finite=n_finite,
                n_total=n_total,
                robust_scale=rs,
                label_mode=_label_mode(coverage),
            ))
        elif n_finite >= min_count:
            field_metas.append(TargetFieldMeta(
                name=name,
                category=_field_category(name),
                source=field_sources.get(name, "props"),
                unit=field_units.get(name, ""),
                n_finite=n_finite,
                n_total=n_total,
                robust_scale=rs,
            ))
        else:
            excluded[name] = f"coverage {n_finite}/{n_total} < {min_coverage_fraction:.0%}"

    logger.info(
        "Target discovery: %d fields accepted, %d excluded (n_total=%d, min_coverage=%.0f%%)",
        len(field_metas), len(excluded), n_total, min_coverage_fraction * 100,
    )

    return TargetManifest.build(
        field_metas,
        excluded,
        data_contract=data_contract,
    )


def discover_targets_from_dicts(
    entries: List[Dict],
    min_coverage_fraction: float = MIN_COVERAGE_FRACTION,
    all_fields: bool = False,
) -> TargetManifest:
    """Discover target fields from a list of pre-loaded entry dicts.

    For testing and small in-memory use without file I/O.
    """
    field_values: Dict[str, List[float]] = {}
    field_sources: Dict[str, str] = {}
    n_total = 0

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        if entry.get("status") == "failed":
            continue
        n_total += 1
        seen: set = set()
        for section in ("props", "d3d", "cal"):
            sec_data = entry.get(section)
            if not isinstance(sec_data, dict):
                continue
            for key, val in sec_data.items():
                if key in seen:
                    continue
                if not _is_quantum_field(key):
                    continue
                if not _is_finite_numeric(val):
                    continue
                seen.add(key)
                if key not in field_values:
                    field_values[key] = []
                    field_sources[key] = section
                field_values[key].append(float(val))

    if n_total == 0:
        return TargetManifest.build([], {})

    min_count = int(n_total * min_coverage_fraction)
    excluded: Dict[str, str] = {}
    field_metas: List[TargetFieldMeta] = []

    for name in sorted(field_values):
        vals = np.array(field_values[name], dtype=np.float64)
        n_finite = int(np.sum(np.isfinite(vals)))
        coverage = n_finite / n_total if n_total else 0.0
        rs = float(_robust_scale(vals))
        if all_fields:
            field_metas.append(TargetFieldMeta(
                name=name,
                category=_field_category(name),
                source=field_sources.get(name, "props"),
                unit=_target_unit(name),
                n_finite=n_finite,
                n_total=n_total,
                robust_scale=rs,
                label_mode=_label_mode(coverage),
            ))
        elif n_finite >= min_count:
            field_metas.append(TargetFieldMeta(
                name=name,
                category=_field_category(name),
                source=field_sources.get(name, "props"),
                unit=_target_unit(name),
                n_finite=n_finite,
                n_total=n_total,
                robust_scale=rs,
            ))
        else:
            excluded[name] = f"coverage {n_finite}/{n_total} < {min_coverage_fraction:.0%}"

    return TargetManifest.build(field_metas, excluded)
