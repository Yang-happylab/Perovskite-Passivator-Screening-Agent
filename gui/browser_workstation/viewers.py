"""Bounded browser adapters for the maintained molecule viewer contracts.

HTTP authentication, origin checks and job exclusion belong to the caller.
No client-supplied filename is accepted here. Only repair tagging writes data.
"""
from __future__ import annotations

import threading
import copy
import math
from collections import Counter
from typing import Any

from pool_bo.paths import (
    commercial_molecules_path, device_data_path, prediction_output_root, repair_manual_curation_path,
    repair_registry_path, virtual_library_path,
    training_data_path,
)
from pool_bo.core.recommendation_run import DEFAULT_RECOMMENDATION_QUOTA_PER_LIBRARY

_TAG_LOCK = threading.Lock()
_LIBRARY_CACHE = {}
_LIBRARY_LOCK = threading.Lock()


def _cached_library(path, label, progress):
    from pool_bo.scripts import virtual_library_viewer as library
    if not path.is_file():
        progress("read_validate")
        return library._load_library_records(path, label=label)
    def signature():
        stat = path.stat()
        return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    key = str(path.resolve())
    with _LIBRARY_LOCK:
        before = signature()
        entry = _LIBRARY_CACHE.get(key)
        if entry and entry[0] == before:
            progress('reuse')
            return copy.deepcopy(entry[1])
        _LIBRARY_CACHE.pop(key, None)
        progress('read_validate')
        rows = library._load_library_records(path, label=label)
        if signature() != before:
            raise ValueError('Library changed during validation; refresh again')
        _LIBRARY_CACHE[key] = (before, rows)
        return copy.deepcopy(rows)
KINDS = frozenset({"virtual", "commercial", "experimental", "recommendation", "repair", "dft_xtb"})
FILTERS = frozenset({"query", "head", "source", "candidate_list", "recommendation_library",
                     "recommendation_tier", "recommendation_mode", "ad_risk"})
FIELDS = frozenset({
    "mol_id", "canonical_smiles", "smiles", "head_type", "head", "source",
    "manual_tag", "effective_tag", "suggested_tag", "execution_status", "needs_manual",
    "reason", "failure_reason", "issue", "issues", "status", "risk_level", "ad_risk_level",
    "viewer_candidate_list", "recommendation_library", "candidate_origin",
    "is_experimental", "experimental_ids", "counts_toward_untested_quota", "experiment_status",
    "recommendation_tier", "recommendation_mode", "recommendation_quadrant",
    "selection_policy_tier", "selection_rank", "pareto_rank", "Strength",
    "Stability_AUC", "Strength_mean", "Stability_AUC_mean", "Strength_std",
    "Stability_AUC_std", "pred_strength", "pred_stability", "mu_strength",
    "mu_stability", "sigma_strength", "sigma_stability", "acquisition_score",
    "selected_for_recommendation", "selected_for_reserve", "supplier", "cas",
    "product_code", "name", "rmsd", "atom_mapping", "xyz_xtb", "xyz_dft",
    "vendors", "supplier_record_count", "selection_rank_within_tier",
    "reserve_rank_within_tier", "recommendation_score", "pred_strength_mean",
    "pred_stability_mean", "safe_strength", "safe_stability", "selection_risk_score",
    "selection_pareto_rank_within_tier", "selection_candidate_rank_within_tier",
    "paired_refits", "valid_refits", "joint_improvement_count",
    "joint_improvement_frequency", "mean_joint_gain",
    "ad_distance", "pred_strength_sigma", "pred_stability_sigma", "selection_reason",
    "recommendation_note", "explanation_summary",
    "experimental_id", "batch", "has_device_data", "device_replicates",
    "PLQY", "Aged-PLQY", "Aged-REF", "XRD_ratio",
})


def _bounded_int(value: Any, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise ValueError(f"Invalid {name}")
    return value


def molecule_svg(smiles: str) -> str:
    """Render an identity without accepting file paths or HTML."""
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    drawer = rdMolDraw2D.MolDraw2DSVG(420, 260)
    drawer.drawOptions().padding = 0.12
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def _public_row(row: dict) -> dict:
    result = {key: value for key, value in row.items() if key in FIELDS}
    # Alignment errors can contain server-side paths; retain the error category only.
    if str(result.get("reason", "")).startswith("structure_read_or_alignment_failure:"):
        result["reason"] = "structure_read_or_alignment_failure"
    return result


def _filter_options(rows: list[dict]) -> dict[str, list[str]]:
    """Stable full-view facets, independent of search/filter/page selection."""
    fields = {
        "source": ("source",), "head": ("head_type", "head"),
        "candidate_list": ("viewer_candidate_list",),
        "recommendation_library": ("recommendation_library", "candidate_origin"),
        "recommendation_tier": ("recommendation_tier",),
        "recommendation_mode": ("recommendation_mode",), "ad_risk": ("ad_risk_level",),
    }
    result = {}
    for name, keys in fields.items():
        values = set()
        for row in rows:
            value = row.get(keys[0], row.get(keys[-1], ""))
            text = str(value) if value is not None else ""
            if text:
                values.add(text)
        result[name] = sorted(values)
    return result


def _experimental_rows() -> tuple[list[dict], bool]:
    """Read current experiment identities and source measurements without writing an index."""
    import pandas as pd
    from pool_bo.generation.experimental_library import build_experimental_identity_index

    source = training_data_path()
    before = source.stat()
    frame = pd.read_csv(source, encoding="utf-8-sig", dtype={"ID": str})
    identities = build_experimental_identity_index(frame, source_path=source)
    source_rows = frame.to_dict("records")
    identity_by_id = {str(row["experimental_id"]): row for row in identities.to_dict("records")}
    if len(identity_by_id) != len(source_rows):
        raise ValueError("Experimental source has duplicate IDs")

    device_available = device_data_path().is_file()
    device_counts = Counter()
    if device_available:
        device_path = device_data_path()
        device_before = device_path.stat()
        device_frame = pd.read_csv(device_path, encoding="utf-8-sig", usecols=["ID"], dtype={"ID": str})
        device_counts.update(str(value).strip() for value in device_frame["ID"].dropna() if str(value).strip().upper() != "REF")
        device_after = device_path.stat()
        if (device_before.st_size, device_before.st_mtime_ns) != (device_after.st_size, device_after.st_mtime_ns):
            raise ValueError("Device data changed while loading the viewer")

    rows = []
    for source_row in source_rows:
        experiment_id = str(source_row["ID"])
        identity = identity_by_id[experiment_id]
        row = {
            "mol_id": str(identity["mol_id"]),
            "canonical_smiles": str(identity["canonical_smiles"]),
            "head_type": str(identity["head_type"]),
            "experimental_id": experiment_id,
            "batch": str(source_row["batch"]) if pd.notna(source_row.get("batch")) else "",
            "has_device_data": device_counts[experiment_id] > 0 if device_available else None,
            "device_replicates": device_counts[experiment_id] if device_available else None,
        }
        for key in ("PLQY", "Aged-PLQY", "Aged-REF", "XRD_ratio"):
            value = source_row.get(key)
            if pd.notna(value):
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(number):
                    row[key] = number
        rows.append(row)
    after = source.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("Training data changed while loading the viewer")
    return rows, device_available


def dispatch(kind: str, payload: dict | None = None, progress=None) -> dict:
    """List a fixed viewer or save one explicitly confirmed repair tag."""
    from pool_bo.scripts import virtual_library_viewer as library
    progress = progress or (lambda phase: None)
    progress('read_validate')
    if kind not in KINDS:
        raise ValueError("Unknown viewer")
    if payload is None:
        payload = {}
    if not isinstance(payload, dict):
        raise ValueError("Viewer payload must be an object")
    operation = payload.get("op", "list")
    if operation == "tag":
        if kind != "repair" or set(payload) != {"op", "mol_id", "tag", "confirmed"}:
            raise ValueError("Invalid tag request")
        if payload["confirmed"] is not True or payload["tag"] not in library.TAG_OPTIONS:
            raise ValueError("Local confirmation and a supported tag are required")
        if not isinstance(payload["mol_id"], str):
            raise ValueError("Invalid molecule identity")
        with _TAG_LOCK:
            records = library._load_repair_records(
                repair_registry_path(), repair_manual_curation_path(), True, 0)
            record = next((r for r in records if r["mol_id"] == payload["mol_id"]), None)
            if record is None:
                raise ValueError("Molecule is not in the current repair registry")
            library._save_tag(repair_manual_curation_path(), record, payload["tag"])
        return {"saved": True, "mol_id": payload["mol_id"], "tag": payload["tag"],
                "notice": "Tag saved only; no repair calculation has been executed."}
    allowed = FILTERS | {"op", "offset", "limit", "show_all", "mol_id", "rmsd_categories"}
    if operation != "list" or set(payload) - allowed:
        raise ValueError("Unsupported viewer operation or arguments")
    offset = _bounded_int(payload.get("offset", 0), "offset", 0, 10_000_000)
    limit = _bounded_int(payload.get("limit", 24), "limit", 1, 100)
    filters = {key: value for key, value in payload.items() if key in FILTERS}
    if any(not isinstance(v, str) or len(v) > 500 for v in filters.values()):
        raise ValueError("Invalid viewer filter")
    if "show_all" in payload and not isinstance(payload["show_all"], bool):
        raise ValueError("show_all must be boolean")
    categories = payload.get("rmsd_categories")
    if categories is not None and (kind != "dft_xtb" or not isinstance(categories, list)
            or any(not isinstance(c, str) or c not in {"excellent", "good", "deviation", "poor", "unavailable"} for c in categories)):
        raise ValueError("Invalid RMSD categories")
    identity = payload.get("mol_id")
    if identity is not None:
        from pool_bo.generation.molecule_identity import is_molecule_id
        if not isinstance(identity, str) or not is_molecule_id(identity):
            raise ValueError("Invalid molecule identity")
    extra = {}
    if kind == "virtual":
        rows = _cached_library(virtual_library_path(), "Virtual library", progress)
    elif kind == "commercial":
        rows = _cached_library(commercial_molecules_path(), "Commercial library", progress)
    elif kind == "experimental":
        rows, device_available = _experimental_rows()
        extra = {"device_status_available": device_available}
    elif kind == "recommendation":
        run = library._latest_recommendation_run(prediction_output_root())
        rows, summary = library._load_recommendation_view_data(run, 0)
        summary_fields = {"policy", "quota_per_library", "quota_per_tier", "selected_total", "untested_selected_total", "experimental_selected_total", "reserve_total"}
        quadrant_fields = {"quadrant", "library", "mode", "tier", "quota", "qualified", "selected", "experimental_selected", "reserve", "shortfall"}
        safe_summary = {key: value for key, value in summary.items() if key in summary_fields}
        if summary["policy"] == library.PAIRED_POLICY:
            safe_summary["paired_refits"] = {"refits": summary["paired_refits"]["refits"]}
        safe_summary["quadrants"] = [
            {key: value for key, value in row.items() if key in quadrant_fields}
            for row in summary["quadrants"]]
        extra = {"run_id": run.name, "summary": safe_summary,
                 "default_quota_per_mode": DEFAULT_RECOMMENDATION_QUOTA_PER_LIBRARY // 2}
    elif kind == "repair":
        rows = library._load_repair_records(
            repair_registry_path(), repair_manual_curation_path(), payload.get("show_all", False), 0)
        extra = {"tag_options": list(library.TAG_OPTIONS)}
    else:
        from pool_bo.scripts.dft_xtb_structure_viewer import load_comparisons
        pairs, audit = load_comparisons({identity} if identity else None)
        by_id = {row["mol_id"]: row for row in pairs}
        rows = [{**row, **by_id.get(row["mol_id"], {})} for row in audit]
        if categories is not None:
            def category(row):
                if row.get("status") != "ready":
                    return "unavailable"
                rmsd = float(row["rmsd"])
                return "excellent" if rmsd < 0.5 else "good" if rmsd < 1.0 else "deviation" if rmsd < 2.0 else "poor"
            rows = [row for row in rows if category(row) in categories]
    progress('prepare')
    filter_options = _filter_options(rows)
    if kind == "experimental" and filters.get("query"):
        query = filters["query"].strip().lower()
        rows = [row for row in rows if query in row["experimental_id"].lower()
                or query in row["mol_id"].lower() or query in row["canonical_smiles"].lower()]
        filters["query"] = ""
    rows = library.filter_records(rows, **filters)
    if kind == "recommendation":
        rows.sort(key=library._recommendation_sort_key)
    if identity:
        rows = [row for row in rows if row["mol_id"] == identity]
    return {"kind": kind, "total": len(rows), "offset": offset, "limit": limit,
            "filter_options": filter_options,
            "rows": [_public_row(row) for row in rows[offset:offset + limit]], **extra}
