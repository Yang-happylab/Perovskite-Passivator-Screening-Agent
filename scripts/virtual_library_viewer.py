#!/usr/bin/env python3
"""Shared GUI implementation for the three molecule viewers.

Each public module has one data contract and one responsibility:

* ``virtual_library_viewer`` reads only the active virtual identity list;
* ``commercial_library_viewer`` reads only the managed commercial molecule list;
* ``recommendation_viewer`` reads one complete current recommendation run;
* ``repair_registry_viewer`` edits only the current repair registry curation.

The public command lines do not expose compatibility switches between modes.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from html import escape
from io import BytesIO
from pathlib import Path
from typing import Iterable

import numpy as np
from rdkit import Chem
from rdkit.Chem import Draw

from pool_bo.core.recommendation_run import (
    PAIRED_POLICY,
    PARETO_POLICY,
    RecommendationRunError,
    validate_recommendation_run,
)
from pool_bo.generation.molecule_identity import (
    canonical_identity_smiles,
    is_molecule_id,
    molecule_id,
)
from pool_bo.paths import (
    output_version,
    commercial_molecules_path,
    prediction_output_root,
    project_path,
    repair_manual_curation_path,
    repair_registry_path,
    virtual_library_path,
)


TAG_OPTIONS = (
    "",
    "accept_as_valid",
    "repair_multiwfn",
    "recompute_full",
    "protonate_anion_then_recompute",
    "repair_smiles_then_recompute",
    "strip_counterions_then_recompute",
    "remove_spurious_protonation_then_recompute",
    "transfer_internal_proton_then_recompute",
    "relocate_guanidinium_proton_then_recompute",
    "transfer_proton_to_higher_priority_head_then_recompute",
    "normalize_mixed_internal_salt_then_recompute",
    "quarantine_discard",
    "compute_charge0_separately",
    "exclude_conformer_failure",
    "exclude_invalid_structure",
    "exclude_isotope",
    "exclude_molden_occupation_failure",
    "exclude_multiwfn_descriptor_failure",
    "exclude_charge",
    "exclude_radical",
    "exclude_smiles",
    "exclude_manual",
    "manual_review",
)
TERMINAL_REPAIR_STATUSES = {"repaired", "merged_duplicate", "pending_exclusion", "excluded"}
RECOMMENDATION_POLICY = PAIRED_POLICY
RECOMMENDATION_MODES = (
    "low_risk_steady",
    "high_risk_high_return",
)
RECOMMENDATION_MODE_LABELS = {
    "low_risk_steady": "Steady",
    "high_risk_high_return": "Exploratory",
}
RECOMMENDATION_LIST_LABELS = {
    "selected": "Selected untested recommendations",
    "experimental": "Already tested recommendations (outside quota)",
    "reserve": "Reserve candidates",
}
EXPECTED_RECOMMENDATION_QUADRANTS = (
    ("commercial", "low_risk_steady"),
    ("commercial", "high_risk_high_return"),
    ("virtual", "low_risk_steady"),
    ("virtual", "high_risk_high_return"),
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _required_csv(path: Path, label: str) -> list[dict[str, str]]:
    rows = _read_csv(path)
    if not rows:
        raise FileNotFoundError(f"{label} is missing or empty: {path}")
    return rows


def _resolve_cli_path(value: Path | str) -> Path:
    candidate = Path(value)
    return candidate.resolve() if candidate.is_absolute() else project_path(candidate)


def _validate_identity_row(
    row: dict[str, str],
    *,
    label: str,
    smiles_field: str,
) -> dict[str, str]:
    """Return a normalized copy after enforcing the current m2 identity."""

    stable_id = str(row.get("mol_id", "")).strip()
    if not is_molecule_id(stable_id):
        raise ValueError(f"{label} has a missing or non-current mol_id: {stable_id!r}")
    raw_smiles = str(row.get(smiles_field, "")).strip()
    if not raw_smiles:
        raise ValueError(f"{label} {stable_id} has no {smiles_field}")
    try:
        canonical = canonical_identity_smiles(raw_smiles)
    except Exception as exc:
        raise ValueError(f"{label} {stable_id} has invalid {smiles_field}") from exc
    expected = molecule_id(canonical)
    if raw_smiles != canonical:
        raise ValueError(f"{label} {stable_id} does not store canonical m2 SMILES")
    if stable_id != expected:
        raise ValueError(
            f"{label} mol_id does not match its m2 identity: {stable_id} != {expected}"
        )
    try:
        head_type = int(str(row.get("head_type", "")).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} {stable_id} has no valid head_type") from exc
    if head_type not in {1, 2, 3, 4}:
        raise ValueError(f"{label} {stable_id} has unsupported head_type={head_type}")
    normalized = dict(row)
    normalized[smiles_field] = canonical
    normalized["canonical_smiles"] = canonical
    normalized["head_type"] = str(head_type)
    return normalized


def _reject_duplicate_ids(rows: list[dict[str, str]], *, label: str) -> None:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for row in rows:
        stable_id = str(row["mol_id"])
        if stable_id in seen:
            duplicates.add(stable_id)
        seen.add(stable_id)
    if duplicates:
        raise ValueError(
            f"{label} contains duplicate mol_id values: "
            + ", ".join(sorted(duplicates)[:20])
        )


def _load_saved_tags(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for row in _read_csv(path):
        stable_id = str(row.get("mol_id", "")).strip()
        tag = str(row.get("curation_class", "")).strip()
        if not stable_id and not tag:
            continue
        if not is_molecule_id(stable_id):
            raise ValueError(f"Manual curation has a non-current mol_id: {stable_id!r}")
        if stable_id in result:
            raise ValueError(f"Manual curation contains duplicate mol_id: {stable_id}")
        saved_smiles = str(row.get("canonical_smiles", "")).strip()
        if saved_smiles:
            canonical = canonical_identity_smiles(saved_smiles)
            if saved_smiles != canonical or molecule_id(canonical) != stable_id:
                raise ValueError(
                    f"Manual curation identity does not match canonical SMILES: {stable_id}"
                )
        if tag:
            result[stable_id] = tag
    return result


def _load_library_records(pool_path: Path, *, label: str) -> list[dict[str, str]]:
    kind = {commercial_molecules_path(): "commercial", virtual_library_path(): "virtual"}.get(pool_path)
    if kind and not pool_path.is_file():
        from pool_bo.generation.commercial_library import certified_library_tables
        tables, _ = certified_library_tables()
        source_rows = tables[kind].to_dict("records")
    else:
        source_rows = _required_csv(pool_path, f"{label} CSV")
    rows = [
        _validate_identity_row(
            dict(row), label=label, smiles_field="canonical_smiles"
        )
        for row in source_rows
    ]
    _reject_duplicate_ids(rows, label=label)
    return rows


def _load_repair_records(
    registry_path: Path,
    curation_path: Path,
    show_all: bool,
    limit: int,
) -> list[dict[str, str]]:
    """Load the self-contained shared repair registry by current identity."""

    saved_tags = _load_saved_tags(curation_path)
    rows: list[dict[str, str]] = []
    registry_rows = [
        _validate_identity_row(
            dict(row), label="Repair registry", smiles_field="smiles"
        )
        for row in _required_csv(registry_path, "Repair registry")
    ]
    _reject_duplicate_ids(registry_rows, label="Repair registry")
    for registry in registry_rows:
        mol_id = str(registry.get("mol_id", ""))
        status = str(registry.get("execution_status", ""))
        if not show_all and status in TERMINAL_REPAIR_STATUSES:
            continue
        manual = saved_tags.get(mol_id, str(registry.get("manual_tag", "")).strip())
        needs_manual = str(registry.get("needs_manual", "")).lower() == "true"
        unresolved = str(registry.get("effective_tag", "")) in {"", "manual_review"}
        failed = status in {"failed", "failed_deferred"}
        if not show_all and not (needs_manual or unresolved or failed or manual):
            continue
        row = dict(registry)
        row["manual_tag"] = manual
        rows.append(row)
    rows.sort(key=lambda row: (
        bool(str(row.get("manual_tag", "")).strip()),
        str(row.get("mol_id", "")),
    ))
    return rows[:limit] if limit > 0 else rows


def _latest_recommendation_run(root: Path) -> Path:
    """Return the newest complete run satisfying every current contract."""

    candidates = sorted(
        (path for path in root.glob("run_*") if path.is_dir()),
        key=lambda path: (output_version(path), path.stat().st_mtime),
        reverse=True,
    )
    rejected: list[str] = []
    for candidate in candidates:
        try:
            validate_recommendation_run(candidate)
            return candidate
        except RecommendationRunError as exc:
            rejected.append(f"{candidate.name}: {exc}")
    detail = f"; newest rejection: {rejected[0]}" if rejected else ""
    raise FileNotFoundError(
        f"No current complete recommendation run found under {root}{detail}"
    )


def _recommendation_csv(run_value: str) -> Path:
    root = prediction_output_root().resolve()
    if run_value == "latest":
        return _latest_recommendation_run(root) / "candidate_recommendations.csv"
    path = _resolve_cli_path(run_value)
    run_dir = path.parent if path.name == "candidate_recommendations.csv" else path
    validate_recommendation_run(run_dir)
    return run_dir / "candidate_recommendations.csv"


def _load_recommendation_records(
    recommendation_path: Path,
    limit: int,
    *,
    candidate_list: str = "selected",
) -> list[dict[str, str]]:
    """Load one current-policy selected or reserve recommendation CSV."""

    if candidate_list not in RECOMMENDATION_LIST_LABELS:
        raise ValueError(f"Unknown recommendation candidate list: {candidate_list!r}")
    if not recommendation_path.is_file():
        raise FileNotFoundError(f"Recommendation CSV is missing: {recommendation_path}")
    raw_rows = _read_csv(recommendation_path)
    if candidate_list == "selected" and not raw_rows:
        raise FileNotFoundError(
            f"Selected recommendation CSV is empty: {recommendation_path}"
        )
    rows = [
        _validate_identity_row(
            dict(row), label="Recommendation", smiles_field="canonical_smiles"
        )
        for row in raw_rows
    ]
    _reject_duplicate_ids(rows, label="Recommendation CSV")
    for row in rows:
        library = str(
            row.get("recommendation_library", row.get("candidate_origin", ""))
        ).strip().lower()
        if library not in {"virtual", "commercial"}:
            raise ValueError(
                f"Recommendation {row['mol_id']} has invalid library: {library!r}"
            )
        mode = str(row.get("recommendation_mode", "")).strip()
        if mode not in RECOMMENDATION_MODES:
            raise ValueError(
                f"Recommendation {row['mol_id']} has invalid selection group: {mode!r}"
            )
        expected_quadrant = f"{library}_{mode}"
        quadrant = str(row.get("recommendation_quadrant", "")).strip()
        if quadrant != expected_quadrant:
            raise ValueError(
                f"Recommendation {row['mol_id']} has inconsistent quadrant: "
                f"{quadrant!r} != {expected_quadrant!r}"
            )
        expected_policy_tier = (
            "conservative" if mode == "low_risk_steady" else "exploratory"
        )
        policy_tier = str(row.get("selection_policy_tier", "")).strip()
        if policy_tier != expected_policy_tier:
            raise ValueError(
                f"Recommendation {row['mol_id']} has inconsistent policy tier: "
                f"{policy_tier!r} != {expected_policy_tier!r}"
            )
        selected_flag = str(row.get("selected_for_recommendation", "")).lower()
        reserve_flag = str(row.get("selected_for_reserve", "")).lower()
        expected_flags = (
            ("true", "false") if candidate_list == "selected" else ("false", "true")
        )
        if (selected_flag, reserve_flag) != expected_flags:
            raise ValueError(
                f"Recommendation {row['mol_id']} has inconsistent selected/reserve flags"
            )
        row["recommendation_library"] = library
        row["recommendation_mode"] = mode
        row["selection_policy_tier"] = policy_tier
        row["viewer_candidate_list"] = candidate_list
        tested = str(row.get("is_experimental", "")).lower()
        legacy_counted = row.pop("counts_toward_top6", "")
        counted = str(row.setdefault("counts_toward_untested_quota", legacy_counted)).lower()
        if tested not in {"true", "false"} or counted not in {"true", "false"}:
            raise ValueError("Recommendation is missing experimental quota metadata")
        if candidate_list == "selected":
            if (tested == "true") == (counted == "true"):
                raise ValueError("Experimental recommendations must not count toward the untested quota")
            if tested == "true":
                row["viewer_candidate_list"] = "experimental"
        elif tested == "true" or counted == "true":
            raise ValueError("Reserve candidates must be untested and outside the selected quota")
        row["experiment_status"] = "already_tested" if tested == "true" else "untested"
    return rows[:limit] if limit > 0 else rows


def _summary_count(value: object, *, field: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"Recommendation summary {field} must be a non-negative integer")
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Recommendation summary {field} must be a non-negative integer"
        ) from exc
    if result < 0 or result != value:
        raise ValueError(f"Recommendation summary {field} must be a non-negative integer")
    return result


def _check_paired_refits(summary: dict, rows: Iterable[dict[str, str]]) -> None:
    """Check the saved scores against the definitions used by both viewers."""
    paired = summary.get("paired_refits")
    if not isinstance(paired, dict) or paired.get("priority") != {
        "conservative": "joint_improvement_frequency", "exploratory": "mean_joint_gain",
    } or (paired.get("strength_reference"), paired.get("stability_reference"),
          paired.get("invalid_contribution")) != (0, 1, 0):
        raise ValueError("Inconsistent paired refit policy")
    total = _summary_count(paired.get("refits"), field="refits")
    if not total:
        raise ValueError("Missing paired refits")
    for row in rows:
        try:
            n, valid, hits = (int(row[k]) for k in (
                "paired_refits", "valid_refits", "joint_improvement_count",
            ))
            frequency = float(row["joint_improvement_frequency"])
            gain = float(row["mean_joint_gain"])
        except (TypeError, KeyError, ValueError) as exc:
            raise ValueError("Missing or invalid paired refit scores") from exc
        if (n != total or not 0 <= hits <= valid <= n
                or not np.isclose(frequency, hits / n, rtol=1e-10, atol=1e-14)
                or not np.isfinite(gain) or gain < 0):
            raise ValueError("Inconsistent paired refit scores")


def _load_recommendation_summary(
    summary_path: Path,
    selected_rows: list[dict[str, str]],
    reserve_rows: list[dict[str, str]],
) -> dict:
    """Load and cross-check the fixed four-quadrant selection summary."""

    if not summary_path.is_file():
        raise FileNotFoundError(f"Recommendation summary is missing: {summary_path}")
    try:
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Recommendation summary is unreadable: {summary_path}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Recommendation summary must be a JSON object")
    if payload.get("policy") not in (RECOMMENDATION_POLICY, PARETO_POLICY):
        raise ValueError(
            "Recommendation summary has an incompatible selection policy: "
            f"{payload.get('policy')!r}"
        )

    if payload["policy"] == PAIRED_POLICY:
        _check_paired_refits(payload, selected_rows + reserve_rows)

    quota_per_library = _summary_count(
        payload.get("quota_per_library"), field="quota_per_library"
    )
    quota_per_tier = _summary_count(
        payload.get("quota_per_tier"), field="quota_per_tier"
    )
    if quota_per_library != 2 * quota_per_tier:
        raise ValueError("Recommendation summary does not preserve the within-library 50/50 split")
    selected_total = _summary_count(payload.get("selected_total"), field="selected_total")
    reserve_total = _summary_count(payload.get("reserve_total"), field="reserve_total")
    if selected_total != len(selected_rows) or reserve_total != len(reserve_rows):
        raise ValueError(
            "Recommendation summary row totals do not match selected/reserve CSV files"
        )
    tested_total = sum(row["viewer_candidate_list"] == "experimental" for row in selected_rows)
    legacy_total = payload.pop("top6_total", None)
    untested_total = _summary_count(
        payload.setdefault("untested_selected_total", legacy_total), field="untested_selected_total"
    )
    if payload.get("experimental_selected_total") != tested_total or untested_total != selected_total - tested_total:
        raise ValueError("Recommendation experimental/untested totals do not match CSV files")

    quadrants = payload.get("quadrants")
    if not isinstance(quadrants, list):
        raise ValueError("Recommendation summary quadrants must be a list")
    by_quadrant: dict[str, dict] = {}
    for raw in quadrants:
        if not isinstance(raw, dict):
            raise ValueError("Recommendation summary contains a non-object quadrant")
        name = str(raw.get("quadrant", "")).strip()
        if not name or name in by_quadrant:
            raise ValueError("Recommendation summary has a missing or duplicate quadrant")
        by_quadrant[name] = raw

    expected_names = {f"{library}_{mode}" for library, mode in EXPECTED_RECOMMENDATION_QUADRANTS}
    if set(by_quadrant) != expected_names:
        raise ValueError("Recommendation summary does not contain the exact four quadrants")
    for library, mode in EXPECTED_RECOMMENDATION_QUADRANTS:
        name = f"{library}_{mode}"
        raw = by_quadrant[name]
        expected_tier = "conservative" if mode == "low_risk_steady" else "exploratory"
        if (
            raw.get("library") != library
            or raw.get("mode") != mode
            or raw.get("tier") != expected_tier
        ):
            raise ValueError(f"Recommendation summary quadrant metadata is inconsistent: {name}")
        counts = {
            field: _summary_count(raw.get(field), field=f"{name}.{field}")
            for field in ("quota", "qualified", "selected", "reserve", "shortfall")
        }
        observed_selected = sum(
            row.get("recommendation_quadrant") == name and row["viewer_candidate_list"] == "selected" for row in selected_rows
        )
        observed_tested = sum(row.get("recommendation_quadrant") == name and row["viewer_candidate_list"] == "experimental" for row in selected_rows)
        if raw.get("experimental_selected") != observed_tested:
            raise ValueError("Recommendation experimental quadrant count does not match CSV")
        observed_reserve = sum(
            row.get("recommendation_quadrant") == name for row in reserve_rows
        )
        if counts["quota"] != quota_per_tier:
            raise ValueError(f"Recommendation summary quadrant quota is inconsistent: {name}")
        if counts["selected"] != observed_selected or counts["reserve"] != observed_reserve:
            raise ValueError(f"Recommendation summary quadrant rows do not match CSV files: {name}")
        if counts["selected"] + counts["shortfall"] != counts["quota"]:
            raise ValueError(f"Recommendation summary quadrant shortfall is inconsistent: {name}")
        if counts["qualified"] < counts["selected"] + counts["reserve"]:
            raise ValueError(f"Recommendation summary quadrant qualified count is inconsistent: {name}")
    return payload


def _load_recommendation_view_data(
    run_dir: Path,
    limit: int,
) -> tuple[list[dict[str, str]], dict]:
    """Return validated selected/reserve rows plus their four-quadrant summary."""

    validate_recommendation_run(run_dir)
    selected_rows = _load_recommendation_records(
        run_dir / "candidate_recommendations.csv",
        0,
        candidate_list="selected",
    )
    reserve_rows = _load_recommendation_records(
        run_dir / "candidate_recommendation_reserve.csv",
        0,
        candidate_list="reserve",
    )
    overlap = {row["mol_id"] for row in selected_rows} & {
        row["mol_id"] for row in reserve_rows
    }
    if overlap:
        raise ValueError(
            "Selected and reserve recommendation files overlap by mol_id: "
            + ", ".join(sorted(overlap)[:20])
        )
    summary = _load_recommendation_summary(
        run_dir / "recommendation_selection_summary.json",
        selected_rows,
        reserve_rows,
    )
    rows = selected_rows + reserve_rows
    return (rows[:limit] if limit > 0 else rows), summary


def _pareto_rank_text(value) -> str:
    """Normalize CSV rank values such as ``4``, ``4.0``, and blank/NaN."""
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        return ""
    if not np.isfinite(number) or not number.is_integer() or number < 1:
        return ""
    return str(int(number))


def _pareto_rank_sort_key(value) -> int:
    normalized = _pareto_rank_text(value)
    return int(normalized) if normalized else 999999


def filter_records(
    records: Iterable[dict[str, str]],
    *,
    query: str = "",
    source: str = "All sources",
    head: str = "All heads",
    candidate_list: str = "All candidate lists",
    recommendation_library: str = "All libraries",
    recommendation_tier: str = "All tiers",
    recommendation_mode: str = "All recommendation groups",
    ad_risk: str = "All AD risks",
) -> list[dict[str, str]]:
    """Pure filtering used by the GUI and unit tests."""
    query = query.strip().lower()
    result: list[dict[str, str]] = []
    for row in records:
        smiles = str(row.get("canonical_smiles", row.get("smiles", "")))
        if query and query not in str(row.get("mol_id", "")).lower() and query not in smiles.lower():
            continue
        if source != "All sources" and str(row.get("source", "")) != source:
            continue
        if head != "All heads" and str(row.get("head_type", row.get("head", ""))) != head:
            continue
        if candidate_list != "All candidate lists" and str(row.get("viewer_candidate_list", "")) != candidate_list:
            continue
        if recommendation_library != "All libraries" and str(row.get("recommendation_library", row.get("candidate_origin", ""))) != recommendation_library:
            continue
        if recommendation_tier != "All tiers" and str(row.get("recommendation_tier", "")) != recommendation_tier:
            continue
        if recommendation_mode != "All recommendation groups" and str(row.get("recommendation_mode", "")) != recommendation_mode:
            continue
        if ad_risk != "All AD risks" and str(row.get("ad_risk_level", "")) != ad_risk:
            continue
        result.append(row)
    return result


def _save_tag(path: Path, record: dict[str, str], tag: str) -> None:
    """Atomically persist one mol_id-keyed manual repair decision."""
    if tag not in TAG_OPTIONS:
        raise ValueError(f"Unsupported repair curation tag: {tag!r}")
    existing_rows = _read_csv(path)
    existing: dict[str, dict[str, str]] = {}
    for row in existing_rows:
        stable_id = str(row.get("mol_id", "")).strip()
        if not is_molecule_id(stable_id):
            raise ValueError(f"Manual curation has a non-current mol_id: {stable_id!r}")
        if stable_id in existing:
            raise ValueError(f"Manual curation contains duplicate mol_id: {stable_id}")
        existing[stable_id] = row
    mol_id = str(record["mol_id"]).strip()
    if not is_molecule_id(mol_id):
        raise ValueError(f"Repair record has a non-current mol_id: {mol_id!r}")
    canonical = canonical_identity_smiles(
        str(record.get("canonical_smiles", record.get("smiles", "")))
    )
    if molecule_id(canonical) != mol_id:
        raise ValueError(f"Repair record mol_id does not match SMILES: {mol_id}")
    if tag:
        existing[mol_id] = {
            "mol_id": mol_id,
            "canonical_smiles": canonical,
            "curation_class": tag,
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
    else:
        existing.pop(mol_id, None)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["mol_id", "canonical_smiles", "curation_class", "updated_at"]
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for identity in sorted(existing):
            writer.writerow(existing[identity])
    tmp.replace(path)


def _float_text(value: object) -> str:
    try:
        return f"{float(value):.4g}"
    except (TypeError, ValueError):
        return ""


def _integer_sort_value(value: object, default: int = 999999) -> int:
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        return default
    if not np.isfinite(number) or not number.is_integer() or number < 0:
        return default
    return int(number)


def _recommendation_sort_key(row: dict[str, str]) -> tuple:
    candidate_list = str(row.get("viewer_candidate_list", ""))
    rank_field = (
        "selection_rank_within_tier"
        if candidate_list in {"selected", "experimental"}
        else "reserve_rank_within_tier"
    )
    return (
        {"selected": 0, "experimental": 1, "reserve": 2}.get(candidate_list, 9),
        {"commercial": 0, "virtual": 1}.get(
            str(row.get("recommendation_library", "")), 9
        ),
        {"low_risk_steady": 0, "high_risk_high_return": 1}.get(
            str(row.get("recommendation_mode", "")), 9
        ),
        _integer_sort_value(row.get(rank_field)),
        _integer_sort_value(row.get("selection_candidate_rank_within_tier")),
        str(row.get("mol_id", "")),
    )


def _recommendation_rank_text(record: dict, summary: dict) -> str:
    candidate_list = record["viewer_candidate_list"]
    key = "reserve_rank_within_tier" if candidate_list == "reserve" else "selection_rank_within_tier"
    rank = _pareto_rank_text(record.get(key)) or "unavailable"
    if candidate_list == "selected":
        return f"Group rank / quota = {rank} / {summary['quota_per_tier']}"
    label = "Reserve" if candidate_list == "reserve" else "Already tested"
    return f"{label} rank in group = {rank}"


def _paired_metrics_text(record: dict) -> str:
    return (
        f"Steady: joint improvement frequency = {float(record['joint_improvement_frequency']):.2%} "
        f"({record['joint_improvement_count']}/{record['paired_refits']}) | "
        f"Exploratory: mean product of positive gains = {_float_text(record['mean_joint_gain'])} | "
        f"Valid refits = {record['valid_refits']}/{record['paired_refits']}"
    )


def _recommendation_summary_html(summary: dict) -> str:
    paired_note = ""
    if summary.get("policy") == PAIRED_POLICY:
        paired_note = (
            f"Across {summary['paired_refits']['refits']} paired refits, joint improvement requires "
            "Strength &gt; 0 and Stability_AUC &gt; 1. Within the Pareto gate, steady candidates "
            "rank by joint improvement frequency and exploratory candidates by the mean of "
            "Strength times (Stability_AUC - 1). Invalid refits and those without joint "
            "improvement contribute zero to both scores and count in the denominator.<br>"
        )
    rows = []
    by_name = {
        str(item["quadrant"]): item
        for item in summary["quadrants"]
    }
    for library, mode in EXPECTED_RECOMMENDATION_QUADRANTS:
        item = by_name[f"{library}_{mode}"]
        rows.append(
            "<tr>"
            f"<td>{escape(library.title())}</td>"
            f"<td>{escape(RECOMMENDATION_MODE_LABELS[mode])}</td>"
            f"<td>{item['quota']}</td>"
            f"<td>{item['qualified']}</td>"
            f"<td>{item['selected']}</td>"
            f"<td>{item['reserve']}</td>"
            f"<td>{item['shortfall']}</td>"
            "</tr>"
        )
    return (
        "<b>Recommendation groups</b><br>"
        f"{paired_note}"
        "Commercial and virtual quotas are separate and equal. Within each library, "
        "steady and exploratory quotas are also equal.<br>"
        f"Selected untested: {summary['untested_selected_total']} | Target per library: {summary['quota_per_tier']} per recommendation group "
        f"({summary['quota_per_library']} total) | Already tested (outside quota): {summary['experimental_selected_total']} "
        f"| Reserve: {summary['reserve_total']}<br>"
        "Selection groups are relative within each library; AD extrapolation risk is a "
        "separate audit signal.<br><br>"
        "<table border='1' cellspacing='0' cellpadding='4'>"
        "<tr><th>Library</th><th>Selection group</th><th>Quota</th>"
        "<th>Qualified</th><th>Selected</th><th>Reserve</th><th>Shortfall</th></tr>"
        + "".join(rows)
        + "</table>"
    )


def main(
    argv: list[str] | None = None,
    *,
    mode: str = "virtual",
) -> None:
    if mode not in {"virtual", "commercial", "recommendation", "repair"}:
        raise ValueError(f"Unknown viewer mode: {mode}")
    parser = argparse.ArgumentParser(
        description={
            "virtual": "Read-only current virtual-library explorer, keyed by mol_id",
            "commercial": "Read-only managed commercial-library explorer, keyed by mol_id",
            "recommendation": "Read-only current recommendation-run explorer, keyed by mol_id",
            "repair": "Editable current repair-registry viewer, keyed by mol_id",
        }[mode]
    )
    if mode == "virtual":
        parser.add_argument(
            "--virtual-library", type=Path, default=virtual_library_path(),
            help="Current virtual_library.csv path",
        )
    elif mode == "commercial":
        parser.add_argument(
            "--commercial-library", type=Path, default=commercial_molecules_path(),
            help="Current commercial_molecules.csv path",
        )
    elif mode == "recommendation":
        parser.add_argument(
            "--run-dir",
            default="latest",
            help="Current completed recommendation run directory, CSV, or 'latest'",
        )
    else:
        parser.add_argument(
            "--registry", type=Path, default=repair_registry_path(),
            help="Current repair_registry.csv path",
        )
        parser.add_argument(
            "--tag-output", type=Path, default=repair_manual_curation_path(),
            help="Current mol_id-keyed manual curation CSV",
        )
        parser.add_argument(
            "--all", action="store_true",
            help="Show terminal registry rows in addition to active repair rows",
        )
    parser.add_argument("--samples", type=int, default=0, help="Maximum cards to show; 0 means all selected records")
    parser.add_argument("--page-size", type=int, default=60, help="Cards rendered per page")
    args = parser.parse_args(argv)

    editable = mode == "repair"
    recommendation_mode = mode == "recommendation"
    recommendation_summary = None
    if mode == "repair":
        records = _load_repair_records(
            _resolve_cli_path(args.registry),
            _resolve_cli_path(args.tag_output),
            args.all,
            args.samples,
        )
    elif mode == "recommendation":
        recommendation_path = _recommendation_csv(str(args.run_dir))
        records, recommendation_summary = _load_recommendation_view_data(
            recommendation_path.parent,
            args.samples,
        )
    elif mode == "commercial":
        records = _load_library_records(
            _resolve_cli_path(args.commercial_library), label="Commercial library"
        )
        for record in records:
            record["source"] = "commercial"
            record["library"] = "commercial"
        records = records[:args.samples] if args.samples > 0 else records
    else:
        pool_records = _load_library_records(
            _resolve_cli_path(args.virtual_library), label="Virtual library"
        )
        records = pool_records[:args.samples] if args.samples > 0 else pool_records

    try:
        from PyQt5.QtCore import Qt
        from PyQt5.QtGui import QPixmap
        from PyQt5.QtWidgets import QApplication, QComboBox, QFormLayout, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QPushButton, QScrollArea, QVBoxLayout, QWidget
        text_selectable = Qt.TextSelectableByMouse
        app_exec = lambda app: app.exec_()
        qt_binding = "PyQt5"
    except ImportError as exc:
        try:
            from PyQt6.QtCore import Qt
            from PyQt6.QtGui import QPixmap
            from PyQt6.QtWidgets import QApplication, QComboBox, QFormLayout, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QPushButton, QScrollArea, QVBoxLayout, QWidget
            text_selectable = Qt.TextInteractionFlag.TextSelectableByMouse
            app_exec = lambda app: app.exec()
            qt_binding = "PyQt6"
        except ImportError as pyqt6_exc:
            raise SystemExit("PyQt5 or PyQt6 is required for this viewer: " + str(pyqt6_exc)) from exc

    def pil_image_to_pixmap(image) -> QPixmap:
        payload = BytesIO()
        image.save(payload, format="PNG")
        pixmap = QPixmap()
        if not pixmap.loadFromData(payload.getvalue(), "PNG"):
            raise ValueError("Could not convert molecule image to QPixmap")
        return pixmap

    class Viewer(QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.records = records
            self.page_size = max(1, args.page_size)
            self.page = 0
            title = "Repair registry editor" if editable else "Virtual library explorer (read only)"
            if mode == "commercial":
                title = "Commercial library explorer (read only)"
            if recommendation_mode:
                title = "Recommendation explorer (read only)"
            self.setWindowTitle(f"{title} [{qt_binding}]")
            self.resize(1600, 980)
            root = QWidget()
            layout = QHBoxLayout(root)
            sidebar = QWidget()
            sidebar.setMaximumWidth(310)
            filters = QVBoxLayout(sidebar)
            filters.addWidget(QLabel("Filters"))
            filter_form = QFormLayout()
            self.search = QLineEdit()
            self.search.setPlaceholderText("Search mol_id or SMILES")
            self.search.textChanged.connect(self.reset_page)
            filter_form.addRow("Search", self.search)
            self.source = QComboBox()
            self.source.addItems(["All sources", *sorted({str(row.get("source", "")) for row in records if row.get("source")})])
            self.source.currentTextChanged.connect(self.reset_page)
            filter_form.addRow("Source", self.source)
            self.head = QComboBox()
            self.head.addItems(["All heads", *sorted({str(row.get("head_type", row.get("head", ""))) for row in records if row.get("head_type", row.get("head", ""))})])
            self.head.currentTextChanged.connect(self.reset_page)
            filter_form.addRow("Head", self.head)
            self.candidate_list = QComboBox()
            self.library = QComboBox()
            self.mode = QComboBox()
            self.risk = QComboBox()
            if recommendation_mode:
                self.candidate_list.addItem("All recommendations and reserve", "All candidate lists")
                self.candidate_list.addItem("Selected untested recommendations", "selected")
                self.candidate_list.addItem("Already tested recommendations (outside quota)", "experimental")
                self.candidate_list.addItem("Reserve candidates", "reserve")
                self.library.addItems(["All libraries", *sorted({str(row.get("recommendation_library", row.get("candidate_origin", ""))) for row in records if row.get("recommendation_library", row.get("candidate_origin", ""))})])
                self.mode.addItem("All recommendation groups", "All recommendation groups")
                for risk_return_mode in RECOMMENDATION_MODES:
                    self.mode.addItem(
                        RECOMMENDATION_MODE_LABELS[risk_return_mode],
                        risk_return_mode,
                    )
                self.risk.addItems(["All AD risks", *sorted({str(row.get("ad_risk_level", "")) for row in records if row.get("ad_risk_level")})])
                self.candidate_list.currentTextChanged.connect(self.reset_page)
                self.library.currentTextChanged.connect(self.reset_page)
                self.mode.currentTextChanged.connect(self.reset_page)
                self.risk.currentTextChanged.connect(self.reset_page)
                filter_form.addRow("Candidate list", self.candidate_list)
                filter_form.addRow("Library", self.library)
                filter_form.addRow("Recommendation group", self.mode)
                filter_form.addRow("AD extrapolation risk", self.risk)
            filters.addLayout(filter_form)
            self.clear_filters = QPushButton("Clear filters")
            self.clear_filters.clicked.connect(self.clear_filter_values)
            filters.addWidget(self.clear_filters)
            filters.addStretch(1)
            layout.addWidget(sidebar)
            content = QWidget()
            content_layout = QVBoxLayout(content)
            if recommendation_mode and recommendation_summary is not None:
                summary_label = QLabel(
                    _recommendation_summary_html(recommendation_summary)
                )
                summary_label.setWordWrap(True)
                content_layout.addWidget(summary_label)
            toolbar = QHBoxLayout()
            self.previous = QPushButton("Previous")
            self.previous.clicked.connect(self.previous_page)
            toolbar.addWidget(self.previous)
            self.next = QPushButton("Next")
            self.next.clicked.connect(self.next_page)
            toolbar.addWidget(self.next)
            self.count = QLabel()
            toolbar.addWidget(self.count)
            content_layout.addLayout(toolbar)
            self.scroll = QScrollArea()
            self.scroll.setWidgetResizable(True)
            content_layout.addWidget(self.scroll)
            layout.addWidget(content)
            self.setCentralWidget(root)
            self.render()

        def reset_page(self) -> None:
            self.page = 0
            self.render()

        def clear_filter_values(self) -> None:
            for control in (
                self.source,
                self.head,
                self.candidate_list,
                self.library,
                self.mode,
                self.risk,
            ):
                if control.count():
                    control.setCurrentIndex(0)
            self.search.clear()
            self.page = 0
            self.render()

        def previous_page(self) -> None:
            if self.page > 0:
                self.page -= 1
                self.render()

        def next_page(self) -> None:
            self.page += 1
            self.render()

        def render(self) -> None:
            shown = filter_records(
                self.records,
                query=self.search.text(),
                source=self.source.currentText(),
                head=self.head.currentText(),
                candidate_list=(
                    self.candidate_list.currentData()
                    if recommendation_mode
                    else "All candidate lists"
                ),
                recommendation_library=self.library.currentText() if recommendation_mode else "All libraries",
                recommendation_mode=(
                    self.mode.currentData()
                    if recommendation_mode
                    else "All recommendation groups"
                ),
                ad_risk=self.risk.currentText() if recommendation_mode else "All AD risks",
            )
            if recommendation_mode:
                shown.sort(key=_recommendation_sort_key)
            page_count = max(1, (len(shown) + self.page_size - 1) // self.page_size)
            self.page = min(self.page, page_count - 1)
            start = self.page * self.page_size
            visible = shown[start:start + self.page_size]
            prefix = (
                self.candidate_list.currentText()
                if recommendation_mode
                else "Selected molecules"
            )
            self.count.setText(
                f"{prefix}: {start + 1}-{start + len(visible)} / {len(shown)}, page {self.page + 1}/{page_count}"
                if shown else f"{prefix}: 0 / 0"
            )
            self.previous.setEnabled(self.page > 0)
            self.next.setEnabled(self.page + 1 < page_count)
            body = QWidget()
            grid = QGridLayout(body)
            grid.setSpacing(18)
            for position, record in enumerate(visible):
                card = QWidget()
                card_layout = QVBoxLayout(card)
                mol_id = str(record.get("mol_id", ""))
                smiles = str(record.get("canonical_smiles", record.get("smiles", "")))
                card_layout.addWidget(QLabel(f"mol_id={mol_id}"))
                mol = Chem.MolFromSmiles(smiles)
                if mol is not None:
                    image_label = QLabel()
                    image_label.setPixmap(pil_image_to_pixmap(Draw.MolToImage(mol, size=(460, 300))))
                    card_layout.addWidget(image_label)
                else:
                    card_layout.addWidget(QLabel("Invalid SMILES"))
                smiles_label = QLabel(smiles)
                smiles_label.setWordWrap(True)
                smiles_label.setTextInteractionFlags(text_selectable)
                card_layout.addWidget(smiles_label)
                detail = QLabel(
                    f"source={record.get('source', '')} | head={record.get('head_type', record.get('head', ''))}"
                )
                detail.setWordWrap(True)
                card_layout.addWidget(detail)
                vendors = str(record.get("vendors", "")).strip()
                supplier_count = str(record.get("supplier_record_count", "")).strip()
                if vendors or supplier_count:
                    supplier_detail = QLabel(
                        " | ".join(
                            value
                            for value in (
                                f"vendors={vendors}" if vendors else "",
                                f"supplier records={supplier_count}" if supplier_count else "",
                            )
                            if value
                        )
                    )
                    supplier_detail.setWordWrap(True)
                    card_layout.addWidget(supplier_detail)
                if recommendation_mode:
                    candidate_list = str(record.get("viewer_candidate_list", ""))
                    risk_return_mode = str(record.get("recommendation_mode", ""))
                    status = QLabel(
                        " | ".join((
                            RECOMMENDATION_LIST_LABELS.get(candidate_list, candidate_list),
                            RECOMMENDATION_MODE_LABELS.get(
                                risk_return_mode, risk_return_mode
                            ),
                            str(record["recommendation_library"]).title(),
                            _recommendation_rank_text(record, recommendation_summary),
                            f"experimental IDs={record.get('experimental_ids', '') or 'none'}",
                            f"counts toward untested quota={record.get('counts_toward_untested_quota', '')}",
                        ))
                    )
                    status.setWordWrap(True)
                    card_layout.addWidget(status)
                    if recommendation_summary["policy"] == PAIRED_POLICY:
                        paired_metrics = QLabel(_paired_metrics_text(record))
                        paired_metrics.setWordWrap(True)
                        card_layout.addWidget(paired_metrics)
                    predicted_metrics = QLabel(
                        " | ".join((
                            f"Composite score={_float_text(record.get('recommendation_score'))}",
                            f"Strength mean={_float_text(record.get('pred_strength_mean'))}",
                            f"Stability mean={_float_text(record.get('pred_stability_mean'))}",
                            f"safe Strength={_float_text(record.get('safe_strength'))}",
                            f"safe Stability={_float_text(record.get('safe_stability'))}",
                        ))
                    )
                    predicted_metrics.setWordWrap(True)
                    card_layout.addWidget(predicted_metrics)
                    selection_metrics = QLabel(
                        " | ".join((
                            f"relative selection risk={_float_text(record.get('selection_risk_score'))}",
                            f"Pareto layer in group={_pareto_rank_text(record.get('selection_pareto_rank_within_tier')) or 'not ranked'}",
                            f"Candidate rank before diversity selection={_pareto_rank_text(record.get('selection_candidate_rank_within_tier')) or 'not ranked'}",
                        ))
                    )
                    selection_metrics.setWordWrap(True)
                    card_layout.addWidget(selection_metrics)
                    domain_metrics = QLabel(
                        " | ".join((
                            f"AD extrapolation risk={record.get('ad_risk_level', '')}",
                            f"AD distance={_float_text(record.get('ad_distance'))}",
                            f"Strength sigma={_float_text(record.get('pred_strength_sigma'))}",
                            f"Stability sigma={_float_text(record.get('pred_stability_sigma'))}",
                        ))
                    )
                    domain_metrics.setWordWrap(True)
                    card_layout.addWidget(domain_metrics)
                    reason = str(record.get("selection_reason", "")).strip()
                    note = (str(record.get("recommendation_note", "")).strip()
                            .replace("low-risk steady:", "steady:", 1)
                            .replace("high-risk high-return:", "exploratory:", 1))
                    explanation = str(record.get("explanation_summary", "")).strip()
                    for label, value in (
                        ("Selection reason", reason),
                        ("Recommendation note", note),
                        ("Model explanation", explanation),
                    ):
                        if not value:
                            continue
                        note_label = QLabel(f"{label}: {value}")
                        note_label.setWordWrap(True)
                        card_layout.addWidget(note_label)
                if editable:
                    if record.get("failure_reason"):
                        failure = QLabel("failure: " + str(record["failure_reason"]))
                        failure.setWordWrap(True)
                        card_layout.addWidget(failure)
                    controls = QHBoxLayout()
                    combo = QComboBox()
                    combo.addItems(TAG_OPTIONS)
                    current = str(record.get("manual_tag", ""))
                    if current in TAG_OPTIONS:
                        combo.setCurrentText(current)
                    saved = QLabel("Loaded saved tag" if current else "Not tagged")

                    def persist_tag(_value="", r=record, c=combo, status=saved):
                        tag = c.currentText()
                        _save_tag(_resolve_cli_path(args.tag_output), r, tag)
                        r["manual_tag"] = tag
                        status.setText("Saved" if tag else "Tag cleared")

                    combo.currentTextChanged.connect(persist_tag)
                    controls.addWidget(combo)
                    card_layout.addLayout(controls)
                    card_layout.addWidget(saved)
                grid.addWidget(card, position // 3, position % 3)
            self.scroll.setWidget(body)

    app = QApplication(sys.argv)
    if recommendation_mode:
        font = app.font()
        font.setFamily("Times New Roman")
        app.setFont(font)
    viewer = Viewer()
    viewer.show()
    raise SystemExit(app_exec(app))


if __name__ == "__main__":
    main()
