"""Maintainable characterization-to-device bridge for Strength and Stability.

The bridge deliberately keeps the raw experimental tables immutable. Device
replicates are normalized to the reference devices from the same batch, then
aggregated by molecule. The aged REF measurement is not a sample property: it
is used only to construct the sample-relative aged PLQY ratio. The resulting
three sample-relevant characterization signals enter both target models. An
unconstrained robust Huber-L2 regression maps them onto two device-equivalent
targets without assigning a feature to one target or forcing a coefficient
direction:

``Strength``
    Initial PCE gain relative to the same-batch reference.

``Stability_AUC``
    Time-normalized trapezoid area of the sample retention curve divided by
    the reference retention curve. A value above 1 means slower degradation
    than the reference over the observed time window.

This module implements only the first bridge stage. It does not alter the
production descriptor model targets in :mod:`pool_bo.config`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import math
import re
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import pearsonr, spearmanr


BRIDGE_SCHEMA_VERSION = "strength_stability_bridge_v9_dynamic_timepoints"
TRAINING_REQUIRED_COLUMNS = (
    "ID",
    "smiles",
    "head",
    "PLQY",
    "Aged-PLQY",
    "Aged-REF",
    "XRD_ratio",
)
TRAINING_DERIVED_COLUMNS = (
    "PLQY_gain_vs_ref",
    "PLQY_aged_vs_ref",
)
CHARACTERIZATION_PREDICTOR_FORMULAS = {
    "char_log_initial_plqy": "log(PLQY)",
    "char_log_aged_relative_plqy": "log(Aged-PLQY / Aged-REF)",
    "char_log_xrd_ratio": "log(XRD_ratio + xrd_epsilon)",
}
CHARACTERIZATION_PREDICTORS = tuple(
    CHARACTERIZATION_PREDICTOR_FORMULAS
)
CALIBRATED_PLANE_PREDICTORS = ("symbol_u", "symbol_v", "symbol_d")
BRIDGE_FEATURES = ("I", "R", "D")
BRIDGE_FEATURE_TO_PREDICTOR = {
    "I": "symbol_u",
    "R": "symbol_v",
    "D": "symbol_d",
}
CALIBRATED_PLANE_FORMULAS = {
    "symbol_u": "I = log(PLQY)",
    "symbol_v": (
        "R = log(Aged-PLQY / (PLQY * Aged-REF)); "
        "sample retention relative to same-batch REF retention"
    ),
    "symbol_d": "D = -log(XRD_ratio + xrd_epsilon); structural integrity direction",
}
AUTO_BATCH_COLUMNS = ("Batch", "batch", "batch_id", "Batch_ID")
STABILITY_DEFINITIONS = ("self_retention", "vs_ref")
_TIME_COLUMN_RE = re.compile(r"^Time(?:\.(\d+))?$")
_PCE_COLUMN_RE = re.compile(r"^Efficiency \(%\)(?:\.(\d+))?$")
_NUMBER_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)")


def resolve_bridge_features(
    features: Sequence[str] | None,
) -> tuple[tuple[str, ...], list[str]]:
    """Validate user-selected I/R/D terms and return labels plus model columns."""
    selected = (
        BRIDGE_FEATURES
        if features is None
        else tuple(str(item).upper() for item in features)
    )
    if not selected:
        raise ValueError("At least one bridge feature must be selected from I, R, D")
    invalid = [item for item in selected if item not in BRIDGE_FEATURE_TO_PREDICTOR]
    if invalid:
        raise ValueError(
            "Unknown bridge feature(s): " + ", ".join(invalid) + "; choose I, R, D"
        )
    if len(set(selected)) != len(selected):
        raise ValueError("Bridge features must not contain duplicates")
    return tuple(selected), [BRIDGE_FEATURE_TO_PREDICTOR[item] for item in selected]


def read_csv_or_excel(path: str | Path) -> pd.DataFrame:
    """Read a real CSV or an Excel workbook carrying a ``.csv`` suffix."""
    source = Path(path)
    try:
        return pd.read_csv(source, encoding="utf-8-sig")
    except (UnicodeDecodeError, pd.errors.ParserError):
        return pd.read_excel(source, engine="openpyxl")


def _normalize_id(value: object) -> str:
    if pd.isna(value):
        raise ValueError("ID contains a missing value")
    text = str(value).strip()
    if not text:
        raise ValueError("ID contains an empty value")
    if text.upper() == "REF":
        return "REF"
    try:
        numeric = float(text)
    except ValueError:
        return text
    if math.isfinite(numeric) and numeric.is_integer():
        return str(int(numeric))
    return text


def _sort_id_key(value: str) -> tuple[int, float | str]:
    if value == "REF":
        return (0, 0.0)
    try:
        return (1, float(value))
    except ValueError:
        return (2, value)


def _parse_hour(value: object) -> float:
    if isinstance(value, (int, float, np.integer, np.floating)):
        hour = float(value)
    else:
        match = _NUMBER_RE.search(str(value))
        if match is None:
            raise ValueError(f"Cannot parse an hour value from {value!r}")
        hour = float(match.group(0))
    if not math.isfinite(hour) or hour < 0:
        raise ValueError(f"Invalid hour value: {value!r}")
    return hour


def _time_label(hour: float) -> str:
    if float(hour).is_integer():
        return f"{int(hour)}h"
    return f"{hour:g}h"


def _detect_time_columns(device_df: pd.DataFrame) -> list[tuple[float, str, str]]:
    """Return sorted ``(hour, time_column, pce_column)`` triples.

    Excel wide tables pair ``Time``, ``Time.1``, ... with ``Efficiency (%)``,
    ``Efficiency (%).1``, ... . Every recognized PCE column must have its
    matching time column, so an incompletely appended future time point cannot
    be silently omitted from the AUC.
    """
    detected: list[tuple[float, str, str]] = []
    for column in device_df.columns:
        match = _TIME_COLUMN_RE.fullmatch(str(column))
        if match is None:
            continue
        suffix = "" if match.group(1) is None else f".{match.group(1)}"
        pce_column = f"Efficiency (%){suffix}"
        if pce_column not in device_df.columns:
            raise ValueError(
                f"Time column {column!r} has no matching {pce_column!r} column"
            )
        values = device_df[column].dropna().map(_parse_hour)
        unique = np.unique(values.to_numpy(dtype=float))
        if len(unique) != 1:
            raise ValueError(
                f"Time column {column!r} must contain one common time; "
                f"found {unique.tolist()}"
            )
        detected.append((float(unique[0]), str(column), pce_column))

    unpaired_pce_columns: list[str] = []
    for column in device_df.columns:
        match = _PCE_COLUMN_RE.fullmatch(str(column))
        if match is None:
            continue
        suffix = "" if match.group(1) is None else f".{match.group(1)}"
        if f"Time{suffix}" not in device_df.columns:
            unpaired_pce_columns.append(str(column))
    if unpaired_pce_columns:
        raise ValueError(
            "PCE column(s) have no matching Time column: "
            + ", ".join(unpaired_pce_columns)
        )

    if len(detected) < 2:
        raise ValueError("device_data requires at least two Time/PCE column pairs")
    detected.sort(key=lambda item: item[0])
    hours = [item[0] for item in detected]
    if not math.isclose(hours[0], 0.0, abs_tol=1e-12):
        raise ValueError("The first device time point must be 0 hours")
    if len(set(hours)) != len(hours):
        raise ValueError(f"Duplicate device time points found: {hours}")
    return detected


def _trapezoid_average(times: np.ndarray, values: np.ndarray) -> float:
    duration = float(times[-1] - times[0])
    if duration <= 0:
        raise ValueError("Device time points must span a positive duration")
    area = float(
        np.sum(np.diff(times) * (values[:-1] + values[1:]) * 0.5)
    )
    return area / duration


def _scaled_mad(values: Iterable[float]) -> float:
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    if len(array) < 2:
        return float("nan")
    median = float(np.median(array))
    return float(1.4826 * np.median(np.abs(array - median)))


def load_training_characterization(path: str | Path) -> pd.DataFrame:
    """Load normalized raw characterization values and derive audit ratios."""
    return _validated_characterization(read_csv_or_excel(path))


def _validated_characterization(frame: pd.DataFrame) -> pd.DataFrame:
    training_df = frame.dropna(how="all").dropna(axis=1, how="all").copy()
    missing = [
        column for column in TRAINING_REQUIRED_COLUMNS
        if column not in training_df.columns
    ]
    if missing:
        raise ValueError(f"training_data is missing columns: {missing}")
    present_derived = [
        column for column in TRAINING_DERIVED_COLUMNS
        if column in training_df.columns
    ]
    if present_derived and len(present_derived) != len(TRAINING_DERIVED_COLUMNS):
        raise ValueError(
            "training_data contains only part of the optional derived audit "
            f"columns: {present_derived}"
        )
    has_derived = len(present_derived) == len(TRAINING_DERIVED_COLUMNS)

    training_df["_id_key"] = training_df["ID"].map(_normalize_id)
    if training_df["_id_key"].eq("REF").any():
        raise ValueError("training_data must contain molecule IDs only, not REF")
    duplicate_ids = training_df.loc[
        training_df["_id_key"].duplicated(keep=False), "_id_key"
    ].tolist()
    if duplicate_ids:
        raise ValueError(
            "training_data IDs must be unique; duplicates: "
            f"{sorted(set(duplicate_ids), key=_sort_id_key)}"
        )

    if training_df["smiles"].isna().any():
        raise ValueError("training_data column 'smiles' contains missing values")
    training_df["smiles"] = training_df["smiles"].astype(str).str.strip()
    if training_df["smiles"].eq("").any():
        raise ValueError("training_data column 'smiles' contains empty values")
    duplicate_smiles = training_df.loc[
        training_df["smiles"].duplicated(keep=False), "_id_key"
    ].tolist()
    if duplicate_smiles:
        raise ValueError(
            "training_data SMILES must be unique to prevent molecule leakage; "
            f"duplicate IDs: {sorted(set(duplicate_smiles), key=_sort_id_key)}"
        )

    numeric_columns = [
        "head",
        "PLQY",
        "Aged-PLQY",
        "Aged-REF",
        "XRD_ratio",
    ]
    if has_derived:
        numeric_columns.extend(TRAINING_DERIVED_COLUMNS)
    for column in numeric_columns:
        training_df[column] = pd.to_numeric(training_df[column], errors="raise")
        if not np.isfinite(training_df[column].to_numpy(dtype=float)).all():
            raise ValueError(f"training_data column {column!r} contains non-finite values")
    if not training_df["head"].isin((1, 2, 3, 4)).all():
        bad_ids = training_df.loc[
            ~training_df["head"].isin((1, 2, 3, 4)), "_id_key"
        ].tolist()
        raise ValueError(f"head must be one of 1, 2, 3, 4; bad IDs: {bad_ids}")

    for column in ("PLQY", "Aged-PLQY", "Aged-REF"):
        if (training_df[column] <= 0).any():
            bad_ids = training_df.loc[
                training_df[column] <= 0, "_id_key"
            ].tolist()
            raise ValueError(f"{column} must be positive; bad IDs: {bad_ids}")
    calculated_gain = training_df["PLQY"].to_numpy(dtype=float) - 1.0
    calculated_aged = (
        training_df["Aged-PLQY"].to_numpy(dtype=float)
        / training_df["Aged-REF"].to_numpy(dtype=float)
        - 1.0
    )
    if has_derived:
        for column, calculated in (
            ("PLQY_gain_vs_ref", calculated_gain),
            ("PLQY_aged_vs_ref", calculated_aged),
        ):
            existing = training_df[column].to_numpy(dtype=float)
            close = np.isclose(existing, calculated, rtol=1e-6, atol=1e-8)
            if not close.all():
                bad = training_df.loc[~close, "_id_key"].tolist()
                raise ValueError(
                    f"{column} disagrees with normalized raw columns; bad IDs: {bad}"
                )
    training_df["PLQY_gain_vs_ref"] = calculated_gain
    training_df["PLQY_aged_vs_ref"] = calculated_aged

    for column in ("PLQY_gain_vs_ref", "PLQY_aged_vs_ref"):
        if (training_df[column] <= -1).any():
            bad_ids = training_df.loc[training_df[column] <= -1, "_id_key"].tolist()
            raise ValueError(
                f"{column} must be greater than -1 for log-ratio conversion; "
                f"bad IDs: {bad_ids}"
            )
    if (training_df["XRD_ratio"] < 0).any():
        bad_ids = training_df.loc[
            training_df["XRD_ratio"] < 0, "_id_key"
        ].tolist()
        raise ValueError(f"XRD_ratio must be non-negative; bad IDs: {bad_ids}")
    training_df = training_df.reset_index(drop=True)
    training_df.attrs["characterization_input_schema"] = (
        "normalized_raw_characterization_v2"
    )
    training_df.attrs["characterization_input_transformations"] = (
        {
            "PLQY_gain_vs_ref": "PLQY - 1",
            "PLQY_aged_vs_ref": "Aged-PLQY / Aged-REF - 1",
            "model_inputs": "log transforms of all four raw characterization columns",
        }
    )
    return training_df


def _record_input_issue(issues, table, index, row, reason, *, action="excluded"):
    issues.append({"table": table, "row": int(index) + 2, "ID": str(row.get("ID", "")),
                   "action": action, "reason": reason})


def screen_characterization(frame, issues):
    """Select usable primary measurements and reconstruct the optional audit ratios."""
    from ..config import Config
    from ..generation.molecule_identity import canonical_identity_smiles, molecule_id
    from ..generation.smiles_utils import (
        classify_cationic_head_type, is_mono_salt, validate_detached_counterions,
    )

    missing = sorted(set(TRAINING_REQUIRED_COLUMNS).difference(frame.columns))
    if missing:
        raise ValueError(f"training_data is missing columns: {missing}")
    cfg = Config()
    data = frame.reset_index(drop=True).copy()
    data["head"] = data["head"].astype(object)
    valid = {}
    keys = {}
    for i, row in data.iterrows():
        try:
            key = _normalize_id(row["ID"])
            if key == "REF":
                raise ValueError("REF is a device reference")
            keys[i] = key
            smiles = str(row["smiles"]).strip()
            ok, reason = validate_detached_counterions(smiles)
            if not ok:
                raise ValueError(reason)
            canonical = canonical_identity_smiles(smiles)
            head = classify_cationic_head_type(canonical, cfg.HEAD_SMARTS)
            if head is None or not is_mono_salt(canonical, cfg.HEAD_SMARTS, cfg.MAX_N_PLUS):
                raise ValueError("Unsupported cationic head or charge")
            if str(row["head"]).strip() not in {str(head), f"{head}.0"}:
                _record_input_issue(issues, "training", i, row, "head assigned from structure",
                                    action="derived")
            data.at[i, "head"] = head
            for col in ("PLQY", "Aged-PLQY", "Aged-REF", "XRD_ratio"):
                try:
                    value = float(row[col])
                except (ValueError, TypeError):
                    raise ValueError(f"{col} is not numeric") from None
                if not math.isfinite(value) or value < 0 or (value == 0 and col != "XRD_ratio"):
                    raise ValueError(f"{col} is outside the log transform domain")
            ratio = float(row["Aged-PLQY"]) / float(row["Aged-REF"])
            if not math.isfinite(ratio) or min(float(row["PLQY"]), ratio) - 1 <= -1:
                raise ValueError("Unrepresentable PLQY ratio")
            valid[i] = molecule_id(canonical)
        except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
            _record_input_issue(issues, "training", i, row, str(exc))

    duplicate_ids = pd.Series(keys, dtype=str).duplicated(keep=False)
    duplicate_structures = pd.Series(valid, dtype=str).duplicated(keep=False)
    accepted = []
    for i in valid:
        if duplicate_ids[i] or duplicate_structures[i]:
            reason = "duplicate ID" if duplicate_ids[i] else "duplicate molecular identity"
            _record_input_issue(issues, "training", i, data.loc[i], reason)
        else:
            accepted.append(i)
    if not accepted:
        raise ValueError("No usable characterization records")
    selected = data.loc[accepted].drop(columns=list(TRAINING_DERIVED_COLUMNS), errors="ignore")
    prepared = _validated_characterization(selected)
    for column in TRAINING_DERIVED_COLUMNS:
        if column in data:
            observed = pd.to_numeric(data.loc[accepted, column], errors="coerce").to_numpy(float)
            close = np.isclose(observed, prepared[column].to_numpy(float), rtol=1e-6, atol=1e-8)
            for i in np.asarray(accepted)[~close]:
                _record_input_issue(issues, "training", i, data.loc[i],
                                    f"{column} derived from primary values", action="derived")
    return prepared


def screen_device(frame, batch_column, issues):
    """Keep replicate curves with paired PCE values and a same-batch reference."""
    if "ID" not in frame:
        raise ValueError("device_data is missing ID")
    data = frame.reset_index(drop=True).copy()
    batch = _resolve_batch_column(data, batch_column)
    pce = [col for col in data if _PCE_COLUMN_RE.fullmatch(str(col))]
    times = [col for col in data if _TIME_COLUMN_RE.fullmatch(str(col))]
    keys = {}
    for i, row in data.iterrows():
        try:
            key = _normalize_id(row["ID"])
            if pd.isna(row[batch]) or not str(row[batch]).strip():
                raise ValueError("missing batch")
            for col in pce:
                try:
                    value = float(row[col])
                except (TypeError, ValueError):
                    raise ValueError(f"{col} is not numeric") from None
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"{col} must be positive and finite")
            for col in times:
                if pd.notna(row[col]):
                    _parse_hour(row[col])
            keys[i] = (str(row[batch]).strip(), key)
        except (TypeError, ValueError, OverflowError) as exc:
            _record_input_issue(issues, "device", i, row, str(exc))
    references = {b for b, k in keys.values() if k == "REF"}
    accepted = []
    for i, (b, key) in keys.items():
        if b in references:
            accepted.append(i)
        else:
            _record_input_issue(issues, "device", i, data.loc[i], "batch lacks a usable REF")
    if not accepted:
        raise ValueError("No complete device batch with a usable REF")
    result = data.loc[accepted].copy()
    _detect_time_columns(result)
    return result


def prepare_bridge_inputs(training_path, device_path, *, batch_column, bridge_features, issues):
    training = screen_characterization(read_csv_or_excel(training_path), issues)
    device = screen_device(read_csv_or_excel(device_path), batch_column, issues)
    common = set(training["_id_key"]).intersection(device["ID"].map(_normalize_id))
    minimum = len(resolve_bridge_features(bridge_features)[1]) + 3
    if len(common) < minimum:
        raise ValueError(f"Usable molecule overlap is {len(common)}. The bridge requires {minimum}.")
    return training, device, len(common)


def _resolve_batch_column(
    device_df: pd.DataFrame,
    requested: str | None,
) -> str:
    if requested:
        if requested not in device_df.columns:
            raise ValueError(f"Requested batch column {requested!r} does not exist")
        return requested
    resolved = next(
        (column for column in AUTO_BATCH_COLUMNS if column in device_df.columns),
        None,
    )
    if resolved is None:
        raise ValueError(
            "device_data requires a Batch column so every row uses its own batch REF"
        )
    return resolved


def compute_device_metrics(
    device_df: pd.DataFrame,
    *,
    batch_column: str | None = None,
    stability_definition: str = "vs_ref",
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Compute replicate-level and molecule-level device metrics.

    Strength remains normalized to the same-batch REF. Stability defaults to
    sample retention relative to same-batch REF retention; self-retention
    remains available as an explicit alternative and diagnostic.
    """
    if stability_definition not in STABILITY_DEFINITIONS:
        raise ValueError(
            "stability_definition must be one of: "
            + ", ".join(STABILITY_DEFINITIONS)
        )
    if "ID" not in device_df.columns:
        raise ValueError("device_data is missing the ID column")
    frame = device_df.dropna(how="all").copy()
    frame["_id_key"] = frame["ID"].map(_normalize_id)
    resolved_batch = _resolve_batch_column(frame, batch_column)
    if frame[resolved_batch].isna().any():
        raise ValueError(f"Batch column {resolved_batch!r} contains missing values")
    frame["_batch_key"] = frame[resolved_batch].astype(str).str.strip()
    if frame["_batch_key"].eq("").any():
        raise ValueError(f"Batch column {resolved_batch!r} contains empty values")

    time_columns = _detect_time_columns(frame)
    times = np.asarray([item[0] for item in time_columns], dtype=float)
    pce_columns = [item[2] for item in time_columns]
    for column in pce_columns:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        values = frame[column].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError(
                f"device_data column {column!r} must contain finite positive PCE values"
            )

    records: list[dict] = []
    reference_curves: dict[str, list[float]] = {}
    for batch_key, batch_df in frame.groupby("_batch_key", sort=False):
        reference_df = batch_df[batch_df["_id_key"].eq("REF")]
        if reference_df.empty:
            raise ValueError(f"Batch {batch_key!r} has no REF rows")
        reference_curve = reference_df[pce_columns].median(axis=0).to_numpy(dtype=float)
        if (reference_curve <= 0).any():
            raise ValueError(f"Batch {batch_key!r} has a non-positive REF PCE median")
        reference_curves[str(batch_key)] = reference_curve.tolist()
        reference_retention = reference_curve / reference_curve[0]

        for row_index, row in batch_df.iterrows():
            pce = row[pce_columns].to_numpy(dtype=float)
            absolute_vs_ref = pce / reference_curve
            self_retention = pce / pce[0]
            relative_retention = self_retention / reference_retention
            self_stability_auc = _trapezoid_average(times, self_retention)
            vs_ref_stability_auc = _trapezoid_average(times, relative_retention)
            selected_retention = (
                self_retention
                if stability_definition == "self_retention"
                else relative_retention
            )
            stability_auc = (
                self_stability_auc
                if stability_definition == "self_retention"
                else vs_ref_stability_auc
            )
            integrated_performance = _trapezoid_average(times, absolute_vs_ref)
            record = {
                "source_row": int(row_index) + 2,
                "ID": row["_id_key"],
                "batch_id": str(batch_key),
                "is_reference": bool(row["_id_key"] == "REF"),
                "device_strength": float(absolute_vs_ref[0] - 1.0),
                "device_strength_log": float(np.log(absolute_vs_ref[0])),
                "device_stability_auc": float(stability_auc),
                "device_stability_auc_self": float(self_stability_auc),
                "device_stability_auc_vs_ref": float(vs_ref_stability_auc),
                "device_stability_log": float(np.log(stability_auc)),
                "device_integrated_performance_auc": float(integrated_performance),
                "device_end_vs_ref": float(absolute_vs_ref[-1] - 1.0),
            }
            for hour, pce_value, absolute_value, self_value, relative_value, selected_value in zip(
                times,
                pce,
                absolute_vs_ref,
                self_retention,
                relative_retention,
                selected_retention,
            ):
                label = _time_label(float(hour))
                record[f"pce_{label}"] = float(pce_value)
                record[f"pce_vs_ref_{label}"] = float(absolute_value)
                record[f"self_retention_{label}"] = float(self_value)
                record[f"relative_retention_{label}"] = float(relative_value)
                record[f"stability_retention_{label}"] = float(selected_value)
            records.append(record)

    replicate_metrics = pd.DataFrame(records)
    raw_metric_columns = (
        "device_strength",
        "device_stability_auc",
        "device_stability_auc_self",
        "device_stability_auc_vs_ref",
        "device_integrated_performance_auc",
        "device_end_vs_ref",
    )
    batch_summary = (
        replicate_metrics.groupby(["ID", "batch_id"], as_index=False)
        .agg(
            device_count=("source_row", "size"),
            **{column: (column, "median") for column in raw_metric_columns},
        )
    )

    summary_records: list[dict] = []
    for molecule_id, molecule_batches in batch_summary.groupby("ID", sort=False):
        raw_rows = replicate_metrics[replicate_metrics["ID"].eq(molecule_id)]
        record = {
            "ID": molecule_id,
            "batch_count": int(molecule_batches["batch_id"].nunique()),
            "device_count": int(molecule_batches["device_count"].sum()),
        }
        for column in raw_metric_columns:
            record[column] = float(molecule_batches[column].median())
        # Fit on exact log transforms of the reported molecule-level targets.
        # This avoids treating median(log(x)) as identical to log(median(x))
        # when an even number of replicates or batches is present.
        record["device_strength_log"] = float(
            np.log1p(record["device_strength"])
        )
        record["device_stability_log"] = float(
            np.log(record["device_stability_auc"])
        )
        uncertainty_columns = (
            *raw_metric_columns,
            "device_strength_log",
            "device_stability_log",
        )
        for column in uncertainty_columns:
            mad = _scaled_mad(raw_rows[column])
            record[f"{column}_mad"] = mad
            record[f"{column}_sem"] = (
                float(mad / math.sqrt(len(raw_rows)))
                if math.isfinite(mad) and len(raw_rows) > 0
                else float("nan")
            )
        summary_records.append(record)

    molecule_summary = pd.DataFrame(summary_records)
    molecule_summary = molecule_summary.sort_values(
        "ID", key=lambda series: series.map(_sort_id_key)
    ).reset_index(drop=True)
    metadata = {
        "batch_column": resolved_batch,
        "batch_count": int(frame["_batch_key"].nunique()),
        "time_hours": times.tolist(),
        "time_labels": [_time_label(float(hour)) for hour in times],
        "time_columns": [item[1] for item in time_columns],
        "pce_columns": pce_columns,
        "reference_curves": reference_curves,
        "stability_definition": stability_definition,
        "device_rows": int(len(frame)),
        "sample_ids": int(frame.loc[~frame["_id_key"].eq("REF"), "_id_key"].nunique()),
        "reference_rows": int(frame["_id_key"].eq("REF").sum()),
    }
    return replicate_metrics, molecule_summary, metadata


@dataclass
class RobustHuberRidgeModel:
    predictor_names: list[str]
    x_center: list[float]
    x_scale: list[float]
    y_center: float
    y_scale: float
    intercept_scaled: float
    coefficients_scaled: list[float]
    intercept_raw: float
    coefficients_raw: list[float]
    success: bool
    cost: float
    n_observations: int
    ridge_lambda: float
    ridge_alpha_effective: float

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        values = frame[self.predictor_names].to_numpy(dtype=float)
        center = np.asarray(self.x_center, dtype=float)
        scale = np.asarray(self.x_scale, dtype=float)
        coefficients = np.asarray(self.coefficients_scaled, dtype=float)
        standardized = (values - center) / scale
        prediction_scaled = self.intercept_scaled + standardized @ coefficients
        return self.y_center + self.y_scale * prediction_scaled

    def standardized_signed_coefficients(self) -> dict[str, float]:
        return {
            name: float(value)
            for name, value in zip(self.predictor_names, self.coefficients_scaled)
        }

    def standardized_importance(self) -> dict[str, float]:
        coefficients = np.abs(np.asarray(self.coefficients_scaled, dtype=float))
        total = float(coefficients.sum())
        if total <= 1e-12:
            return {name: 0.0 for name in self.predictor_names}
        return {
            name: float(value / total)
            for name, value in zip(self.predictor_names, coefficients)
        }

    def to_dict(self) -> dict:
        result = asdict(self)
        result["coefficient_constraints"] = "none"
        result["standardized_signed_coefficients"] = (
            self.standardized_signed_coefficients()
        )
        result["standardized_importance"] = self.standardized_importance()
        return result


@dataclass
class PositiveAffineOutputCalibrator:
    """Positive-slope output calibration for a selected-feature linear score."""

    intercept: float
    slope: float
    unconstrained_slope: float
    n_observations: int

    def predict(self, raw_prediction: np.ndarray) -> np.ndarray:
        return self.intercept + self.slope * np.asarray(raw_prediction, dtype=float)

    def to_dict(self) -> dict:
        return {
            "family": "positive_affine_output_calibration",
            "formula": "target_log = intercept + slope * linear_mapping_log",
            "intercept": float(self.intercept),
            "slope": float(self.slope),
            "unconstrained_slope": float(self.unconstrained_slope),
            "slope_constraint": "slope >= 0; never reverse the device ranking",
            "n_observations": int(self.n_observations),
        }


def fit_positive_affine_output_calibrator(
    raw_prediction: np.ndarray,
    target: np.ndarray,
) -> PositiveAffineOutputCalibrator:
    """Least-squares scale calibration constrained to preserve score ordering."""
    raw = np.asarray(raw_prediction, dtype=float)
    observed = np.asarray(target, dtype=float)
    valid = np.isfinite(raw) & np.isfinite(observed)
    raw = raw[valid]
    observed = observed[valid]
    if len(raw) == 0:
        raise ValueError("No finite rows are available for output calibration")
    raw_center = float(np.mean(raw))
    observed_center = float(np.mean(observed))
    raw_sum_squares = float(np.sum(np.square(raw - raw_center)))
    unconstrained_slope = (
        float(np.sum((raw - raw_center) * (observed - observed_center)) / raw_sum_squares)
        if raw_sum_squares > 1e-15
        else 0.0
    )
    slope = max(0.0, unconstrained_slope)
    return PositiveAffineOutputCalibrator(
        intercept=float(observed_center - slope * raw_center),
        slope=float(slope),
        unconstrained_slope=float(unconstrained_slope),
        n_observations=int(len(raw)),
    )


def _location_scale(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=float)
    center = np.median(values, axis=0)
    scale = 1.4826 * np.median(np.abs(values - center), axis=0)
    standard_deviation = np.std(values, axis=0, ddof=1)
    scale = np.where(scale > 1e-12, scale, standard_deviation)
    scale = np.where(np.isfinite(scale) & (scale > 1e-12), scale, 1.0)
    return np.atleast_1d(center).astype(float), np.atleast_1d(scale).astype(float)


def fit_robust_huber_ridge(
    frame: pd.DataFrame,
    predictor_names: Sequence[str],
    target_name: str,
    *,
    ridge_lambda: float = 0.3,
    sample_weight: np.ndarray | None = None,
) -> RobustHuberRidgeModel:
    """Fit unrestricted robust coefficients with average-loss L2 shrinkage."""
    predictors = list(predictor_names)
    if ridge_lambda < 0:
        raise ValueError("ridge_lambda must be non-negative")
    if len(frame) < len(predictors) + 3:
        raise ValueError(
            f"Need at least {len(predictors) + 3} rows to fit {predictors}; "
            f"got {len(frame)}"
        )
    y = frame[target_name].to_numpy(dtype=float)
    if not np.isfinite(y).all():
        raise ValueError("Bridge fitting data contains non-finite values")
    if not predictors:
        constant = float(np.median(y))
        return RobustHuberRidgeModel(
            predictor_names=[],
            x_center=[],
            x_scale=[],
            y_center=constant,
            y_scale=1.0,
            intercept_scaled=0.0,
            coefficients_scaled=[],
            intercept_raw=constant,
            coefficients_raw=[],
            success=True,
            cost=float(np.sum(np.abs(y - constant))),
            n_observations=int(len(frame)),
            ridge_lambda=float(ridge_lambda),
            ridge_alpha_effective=0.0,
        )
    if sample_weight is None:
        weights = np.ones(len(frame), dtype=float)
    else:
        weights = np.asarray(sample_weight, dtype=float)
        if weights.shape != (len(frame),):
            raise ValueError("sample_weight must contain one value per fitting row")
        if not np.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError("sample_weight must be finite and positive")
        weights = weights / float(np.mean(weights))
    x = frame[predictors].to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Bridge fitting data contains non-finite values")
    x_center, x_scale = _location_scale(x)
    y_center_array, y_scale_array = _location_scale(y.reshape(-1, 1))
    y_center = float(y_center_array[0])
    y_scale = float(y_scale_array[0])
    z = (x - x_center) / x_scale
    y_standardized = (y - y_center) / y_scale
    design = np.column_stack([np.ones(len(z)), z])
    ridge_alpha_effective = float(len(frame) * ridge_lambda)

    def residuals(parameters: np.ndarray) -> np.ndarray:
        data_residuals = np.sqrt(weights) * (design @ parameters - y_standardized)
        if ridge_alpha_effective == 0:
            return data_residuals
        slope_penalty = math.sqrt(ridge_alpha_effective) * parameters[1:]
        return np.concatenate([data_residuals, slope_penalty])

    initial = np.zeros(len(predictors) + 1, dtype=float)
    fitted = least_squares(
        residuals,
        initial,
        loss="huber",
        f_scale=1.0,
        max_nfev=5000,
    )
    if not fitted.success:
        raise RuntimeError(f"Robust Huber-L2 fit failed: {fitted.message}")
    coefficients_scaled = fitted.x[1:]
    coefficients_raw = y_scale * coefficients_scaled / x_scale
    intercept_raw = float(
        y_center
        + y_scale * fitted.x[0]
        - np.sum(coefficients_raw * x_center)
    )
    return RobustHuberRidgeModel(
        predictor_names=predictors,
        x_center=x_center.tolist(),
        x_scale=x_scale.tolist(),
        y_center=y_center,
        y_scale=y_scale,
        intercept_scaled=float(fitted.x[0]),
        coefficients_scaled=coefficients_scaled.astype(float).tolist(),
        intercept_raw=intercept_raw,
        coefficients_raw=coefficients_raw.astype(float).tolist(),
        success=bool(fitted.success),
        cost=float(fitted.cost),
        n_observations=int(len(frame)),
        ridge_lambda=float(ridge_lambda),
        ridge_alpha_effective=ridge_alpha_effective,
    )


def _safe_spearman(actual: np.ndarray, predicted: np.ndarray) -> float:
    if len(actual) < 3 or np.unique(actual).size < 2 or np.unique(predicted).size < 2:
        return float("nan")
    result = spearmanr(actual, predicted)
    return float(result.statistic)


def _safe_pearson(actual: np.ndarray, predicted: np.ndarray) -> float:
    if len(actual) < 3 or np.unique(actual).size < 2 or np.unique(predicted).size < 2:
        return float("nan")
    result = pearsonr(actual, predicted)
    return float(result.statistic)


def _validation_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    baseline: np.ndarray,
) -> dict:
    residual = actual - predicted
    mae = float(np.mean(np.abs(residual)))
    rmse = float(np.sqrt(np.mean(np.square(residual))))
    total_sum_squares = float(np.sum(np.square(actual - np.mean(actual))))
    r2 = (
        float(1.0 - np.sum(np.square(residual)) / total_sum_squares)
        if total_sum_squares > 1e-15
        else float("nan")
    )
    baseline_mae = float(np.mean(np.abs(actual - baseline)))
    observed_std = float(np.std(actual, ddof=1)) if len(actual) > 1 else float("nan")
    predicted_std = (
        float(np.std(predicted, ddof=1)) if len(predicted) > 1 else float("nan")
    )
    spread_ratio = (
        float(predicted_std / observed_std)
        if np.isfinite(observed_std) and observed_std > 1e-15
        else float("nan")
    )
    return {
        "r2": r2,
        "pearson_r": _safe_pearson(actual, predicted),
        "spearman": _safe_spearman(actual, predicted),
        "mae": mae,
        "rmse": rmse,
        "observed_std": observed_std,
        "predicted_std": predicted_std,
        "prediction_spread_ratio": spread_ratio,
        "baseline_mae": baseline_mae,
        "mae_improvement_fraction": (
            float((baseline_mae - mae) / baseline_mae)
            if baseline_mae > 1e-15
            else float("nan")
        ),
    }


def _add_calibrated_plane_coordinates(frame: pd.DataFrame) -> pd.DataFrame:
    """Build the fixed I/R/D coordinates used by both device targets."""
    result = frame.copy()
    result["symbol_u"] = result["char_log_initial_plqy"]
    result["symbol_v"] = (
        result["char_log_aged_relative_plqy"] - result["char_log_initial_plqy"]
    )
    result["symbol_d"] = -result["char_log_xrd_ratio"]
    return result


def _bootstrap_models(
    frame: pd.DataFrame,
    predictor_names: Sequence[str],
    target_name: str,
    *,
    rounds: int,
    seed: int,
    ridge_lambda: float,
    sample_weight_column: str | None = None,
) -> tuple[list[RobustHuberRidgeModel], int]:
    if rounds <= 0:
        return [], 0
    generator = np.random.default_rng(seed)
    models: list[RobustHuberRidgeModel] = []
    failures = 0
    for _ in range(rounds):
        indices = generator.integers(0, len(frame), size=len(frame))
        sampled = frame.iloc[indices].reset_index(drop=True)
        try:
            model = fit_robust_huber_ridge(
                sampled,
                predictor_names,
                target_name,
                ridge_lambda=ridge_lambda,
                sample_weight=(
                    sampled[sample_weight_column].to_numpy(dtype=float)
                    if sample_weight_column is not None
                    else None
                ),
            )
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            failures += 1
            continue
        if model.success:
            models.append(model)
        else:
            failures += 1
    return models, failures


def _cluster_bootstrap_models(
    frame: pd.DataFrame,
    predictor_names: Sequence[str],
    target_name: str,
    *,
    rounds: int,
    seed: int,
    ridge_lambda: float,
    cluster_column: str = "_id_key",
) -> tuple[list[RobustHuberRidgeModel], int]:
    """Bootstrap molecule clusters while retaining all device repeats per draw."""
    if rounds <= 0:
        return [], 0
    if cluster_column not in frame:
        raise ValueError(f"Missing cluster column for bootstrap: {cluster_column}")
    clusters = frame[cluster_column].drop_duplicates().tolist()
    if not clusters:
        return [], 0
    grouped = {
        cluster: frame.loc[frame[cluster_column].eq(cluster)].copy()
        for cluster in clusters
    }
    generator = np.random.default_rng(seed)
    models: list[RobustHuberRidgeModel] = []
    failures = 0
    for _ in range(rounds):
        sampled_clusters = generator.choice(clusters, size=len(clusters), replace=True)
        sampled = pd.concat(
            [grouped[cluster] for cluster in sampled_clusters],
            ignore_index=True,
        )
        try:
            models.append(
                fit_robust_huber_ridge(
                    sampled,
                    predictor_names,
                    target_name,
                    ridge_lambda=ridge_lambda,
                )
            )
        except (RuntimeError, ValueError):
            failures += 1
    return models, failures


def _cluster_bootstrap_composite_models(
    frame: pd.DataFrame,
    predictor_names: Sequence[str],
    target_name: str,
    *,
    rounds: int,
    seed: int,
    ridge_lambda: float,
    cluster_column: str = "_id_key",
) -> tuple[list[tuple[RobustHuberRidgeModel, PositiveAffineOutputCalibrator]], int]:
    """Bootstrap a plane together with its positive affine output calibration."""
    if rounds <= 0:
        return [], 0
    if cluster_column not in frame:
        raise ValueError(f"Missing cluster column for bootstrap: {cluster_column}")
    clusters = frame[cluster_column].drop_duplicates().tolist()
    if not clusters:
        return [], 0
    grouped = {
        cluster: frame.loc[frame[cluster_column].eq(cluster)].copy()
        for cluster in clusters
    }
    generator = np.random.default_rng(seed)
    models: list[tuple[RobustHuberRidgeModel, PositiveAffineOutputCalibrator]] = []
    failures = 0
    for _ in range(rounds):
        sampled_clusters = generator.choice(clusters, size=len(clusters), replace=True)
        sampled = pd.concat(
            [grouped[cluster] for cluster in sampled_clusters],
            ignore_index=True,
        )
        try:
            plane = fit_robust_huber_ridge(
                sampled,
                predictor_names,
                target_name,
                ridge_lambda=ridge_lambda,
            )
            output_calibrator = fit_positive_affine_output_calibrator(
                plane.predict(sampled),
                sampled[target_name].to_numpy(dtype=float),
            )
            models.append((plane, output_calibrator))
        except (RuntimeError, ValueError):
            failures += 1
    return models, failures


def _prediction_interval(
    models: Sequence[RobustHuberRidgeModel],
    frame: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    if not models:
        missing = np.full(len(frame), np.nan, dtype=float)
        return missing, missing.copy()
    predictions = np.vstack([model.predict(frame) for model in models])
    return (
        np.quantile(predictions, 0.05, axis=0),
        np.quantile(predictions, 0.95, axis=0),
    )


def _composite_prediction_interval(
    models: Sequence[tuple[RobustHuberRidgeModel, PositiveAffineOutputCalibrator]],
    frame: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    if not models:
        missing = np.full(len(frame), np.nan, dtype=float)
        return missing, missing.copy()
    predictions = np.vstack(
        [calibrator.predict(plane.predict(frame)) for plane, calibrator in models]
    )
    return (
        np.quantile(predictions, 0.05, axis=0),
        np.quantile(predictions, 0.95, axis=0),
    )


def _output_calibration_interval(
    calibrators: Sequence[PositiveAffineOutputCalibrator],
) -> dict[str, dict[str, float]]:
    if not calibrators:
        return {}
    return {
        name: {
            "p05": float(np.quantile([getattr(item, name) for item in calibrators], 0.05)),
            "median": float(np.quantile([getattr(item, name) for item in calibrators], 0.50)),
            "p95": float(np.quantile([getattr(item, name) for item in calibrators], 0.95)),
        }
        for name in ("intercept", "slope")
    }


def _coefficient_interval(
    models: Sequence[RobustHuberRidgeModel],
) -> dict[str, dict[str, float]]:
    if not models:
        return {}
    names = models[0].predictor_names
    coefficients = np.asarray([model.coefficients_raw for model in models])
    return {
        name: {
            "p05": float(np.quantile(coefficients[:, index], 0.05)),
            "median": float(np.quantile(coefficients[:, index], 0.50)),
            "p95": float(np.quantile(coefficients[:, index], 0.95)),
            "positive_fraction": float(np.mean(coefficients[:, index] > 0)),
            "negative_fraction": float(np.mean(coefficients[:, index] < 0)),
            "interval_crosses_zero": bool(
                np.quantile(coefficients[:, index], 0.05) <= 0
                <= np.quantile(coefficients[:, index], 0.95)
            ),
        }
        for index, name in enumerate(names)
    }


def _add_replicate_precision_weights(
    frame: pd.DataFrame,
    target_name: str,
) -> str:
    """Add bounded molecule weights from replicate SEM without counting repeats as rows."""
    sem_column = f"{target_name}_sem"
    weight_column = f"{target_name}_fit_weight"
    if sem_column not in frame:
        frame[weight_column] = 1.0
        return weight_column
    sem = pd.to_numeric(frame[sem_column], errors="coerce").to_numpy(dtype=float)
    finite_positive = sem[np.isfinite(sem) & (sem > 0)]
    reference = float(np.median(finite_positive)) if len(finite_positive) else 1.0
    effective_sem = np.where(
        np.isfinite(sem) & (sem > 0),
        sem,
        reference,
    )
    # Bound relative precision so a zero-MAD replicate set cannot dominate.
    effective_sem = np.maximum(effective_sem, reference * 0.5)
    weights = np.square(reference / effective_sem)
    weights = np.clip(weights, 0.25, 4.0)
    frame[weight_column] = weights / float(np.mean(weights))
    return weight_column


def build_bridge(
    training_df: pd.DataFrame,
    device_summary: pd.DataFrame,
    *,
    replicate_metrics: pd.DataFrame | None = None,
    bootstrap_rounds: int = 1000,
    seed: int = 20260722,
    xrd_epsilon: float = 1e-6,
    ridge_lambda: float = 0.3,
    bridge_features: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Fit both selected-feature linear mappings and predict device proxies."""
    if xrd_epsilon <= 0:
        raise ValueError("xrd_epsilon must be positive")
    if ridge_lambda < 0:
        raise ValueError("ridge_lambda must be non-negative")
    characterized = training_df.copy()
    characterized["char_log_initial_plqy"] = np.log(
        characterized["PLQY"].to_numpy(dtype=float)
    )
    characterized["char_log_aged_relative_plqy"] = np.log(
        characterized["Aged-PLQY"].to_numpy(dtype=float)
        / characterized["Aged-REF"].to_numpy(dtype=float)
    )
    characterized["char_log_xrd_ratio"] = np.log(
        characterized["XRD_ratio"].to_numpy(dtype=float) + xrd_epsilon
    )
    characterized = _add_calibrated_plane_coordinates(characterized)

    sample_device = device_summary[~device_summary["ID"].eq("REF")].copy()
    molecule_overlap = characterized.merge(
        sample_device,
        left_on="_id_key",
        right_on="ID",
        how="inner",
        suffixes=("", "_device"),
    )
    selected_bridge_features, selected_predictors = resolve_bridge_features(
        bridge_features
    )
    minimum_overlap = len(selected_predictors) + 3
    if len(molecule_overlap) < minimum_overlap:
        raise ValueError(
            f"At least {minimum_overlap} molecule IDs must overlap between "
            "training_data and device_data"
        )

    if replicate_metrics is None:
        sample_replicates = sample_device.copy()
        sample_replicates["source_row"] = np.arange(len(sample_replicates))
    else:
        sample_replicates = replicate_metrics[
            ~replicate_metrics["ID"].eq("REF")
        ].copy()
    replicate_overlap = characterized.merge(
        sample_replicates,
        left_on="_id_key",
        right_on="ID",
        how="inner",
        suffixes=("", "_device"),
    )
    if replicate_overlap.empty:
        raise ValueError("No non-REF device replicate rows overlap training_data")

    strength_target = "device_strength_log"
    stability_target = "device_stability_log"
    strength_model = fit_robust_huber_ridge(
        replicate_overlap,
        selected_predictors,
        strength_target,
        ridge_lambda=ridge_lambda,
    )
    stability_model = fit_robust_huber_ridge(
        replicate_overlap,
        selected_predictors,
        stability_target,
        ridge_lambda=ridge_lambda,
    )
    strength_output_calibrator = fit_positive_affine_output_calibrator(
        strength_model.predict(replicate_overlap),
        replicate_overlap[strength_target].to_numpy(dtype=float),
    )
    stability_output_calibrator = fit_positive_affine_output_calibrator(
        stability_model.predict(replicate_overlap),
        replicate_overlap[stability_target].to_numpy(dtype=float),
    )
    for frame in (replicate_overlap, molecule_overlap):
        frame["strength_plane_fit_log"] = strength_model.predict(frame)
        frame["stability_plane_fit_log"] = stability_model.predict(frame)
        frame["strength_fit_log"] = strength_output_calibrator.predict(
            frame["strength_plane_fit_log"].to_numpy(dtype=float)
        )
        frame["stability_fit_log"] = stability_output_calibrator.predict(
            frame["stability_plane_fit_log"].to_numpy(dtype=float)
        )
        frame["strength_fit"] = np.expm1(frame["strength_fit_log"])
        frame["stability_auc_fit"] = np.exp(frame["stability_fit_log"])

    strength_fit_log_metrics = _validation_metrics(
        replicate_overlap[strength_target].to_numpy(dtype=float),
        replicate_overlap["strength_fit_log"].to_numpy(dtype=float),
        np.full(len(replicate_overlap), replicate_overlap[strength_target].median(), dtype=float),
    )
    stability_fit_log_metrics = _validation_metrics(
        replicate_overlap[stability_target].to_numpy(dtype=float),
        replicate_overlap["stability_fit_log"].to_numpy(dtype=float),
        np.full(len(replicate_overlap), replicate_overlap[stability_target].median(), dtype=float),
    )
    strength_device_values = (
        replicate_overlap["device_strength"].to_numpy(dtype=float)
        if "device_strength" in replicate_overlap
        else np.expm1(replicate_overlap[strength_target].to_numpy(dtype=float))
    )
    stability_device_values = (
        replicate_overlap["device_stability_auc"].to_numpy(dtype=float)
        if "device_stability_auc" in replicate_overlap
        else np.exp(replicate_overlap[stability_target].to_numpy(dtype=float))
    )
    if "device_strength" not in replicate_overlap:
        replicate_overlap["device_strength"] = strength_device_values
    if "device_strength" not in molecule_overlap:
        molecule_overlap["device_strength"] = np.expm1(
            molecule_overlap[strength_target].to_numpy(dtype=float)
        )
    if "device_stability_auc" not in replicate_overlap:
        replicate_overlap["device_stability_auc"] = stability_device_values
    if "device_stability_auc" not in molecule_overlap:
        molecule_overlap["device_stability_auc"] = np.exp(
            molecule_overlap[stability_target].to_numpy(dtype=float)
        )
    strength_fit_device_metrics = _validation_metrics(
        strength_device_values,
        replicate_overlap["strength_fit"].to_numpy(dtype=float),
        np.full(len(replicate_overlap), np.median(strength_device_values), dtype=float),
    )
    stability_fit_device_metrics = _validation_metrics(
        stability_device_values,
        replicate_overlap["stability_auc_fit"].to_numpy(dtype=float),
        np.full(len(replicate_overlap), np.median(stability_device_values), dtype=float),
    )
    strength_deployment = {
        "status": "calibrated",
        "active_mapping_available": True,
        "active_model_family": "calibrated_plane_positive_affine_output",
        "selection_basis": (
            "one full-data selected-feature Huber-L2 linear mapping followed by a mandatory "
            "positive-slope affine output calibration"
        ),
        "fit_metrics_log_scale": strength_fit_log_metrics,
        "fit_metrics_device_scale": strength_fit_device_metrics,
    }
    stability_deployment = {
        "status": "calibrated",
        "active_mapping_available": True,
        "active_model_family": "calibrated_plane_positive_affine_output",
        "selection_basis": (
            "one full-data selected-feature Huber-L2 linear mapping followed by a mandatory "
            "positive-slope affine output calibration"
        ),
        "fit_metrics_log_scale": stability_fit_log_metrics,
        "fit_metrics_device_scale": stability_fit_device_metrics,
    }

    strength_models, strength_failures = _cluster_bootstrap_composite_models(
        replicate_overlap,
        strength_model.predictor_names,
        strength_target,
        rounds=bootstrap_rounds,
        seed=seed,
        ridge_lambda=ridge_lambda,
    )
    stability_models, stability_failures = _cluster_bootstrap_composite_models(
        replicate_overlap,
        stability_model.predictor_names,
        stability_target,
        rounds=bootstrap_rounds,
        seed=seed + 1,
        ridge_lambda=ridge_lambda,
    )
    strength_plane_bootstrap_models = [plane for plane, _ in strength_models]
    stability_plane_bootstrap_models = [plane for plane, _ in stability_models]
    strength_bootstrap_output_calibrators = [
        calibrator for _, calibrator in strength_models
    ]
    stability_bootstrap_output_calibrators = [
        calibrator for _, calibrator in stability_models
    ]
    strength_plane_log = strength_model.predict(characterized)
    stability_plane_log = stability_model.predict(characterized)
    strength_log = strength_output_calibrator.predict(strength_plane_log)
    stability_log = stability_output_calibrator.predict(stability_plane_log)
    strength_low_log, strength_high_log = _composite_prediction_interval(
        strength_models, characterized
    )
    stability_low_log, stability_high_log = _composite_prediction_interval(
        stability_models, characterized
    )
    characterized["Strength_calibrated_plane_candidate"] = np.expm1(strength_log)
    characterized["Stability_AUC_calibrated_plane_candidate"] = np.exp(
        stability_log
    )
    strength_candidate_source = strength_deployment.get("active_model_family") or (
        "calibrated_plane"
    )
    stability_candidate_source = stability_deployment.get("active_model_family") or (
        "calibrated_plane"
    )
    strength_candidate_log = strength_log
    strength_candidate_low_log = strength_low_log
    strength_candidate_high_log = strength_high_log
    stability_candidate_log = stability_log
    stability_candidate_low_log = stability_low_log
    stability_candidate_high_log = stability_high_log
    characterized["Strength_candidate"] = np.expm1(strength_candidate_log)
    characterized["Strength_candidate_p05"] = np.expm1(strength_candidate_low_log)
    characterized["Strength_candidate_p95"] = np.expm1(strength_candidate_high_log)
    characterized["Stability_AUC_candidate"] = np.exp(stability_candidate_log)
    characterized["Stability_AUC_candidate_p05"] = np.exp(stability_candidate_low_log)
    characterized["Stability_AUC_candidate_p95"] = np.exp(stability_candidate_high_log)
    characterized["Strength_candidate_source"] = strength_candidate_source
    characterized["Stability_AUC_candidate_source"] = stability_candidate_source
    characterized["Strength"] = characterized["Strength_candidate"]
    characterized["Strength_p05"] = characterized["Strength_candidate_p05"]
    characterized["Strength_p95"] = characterized["Strength_candidate_p95"]
    characterized["Stability_AUC"] = characterized["Stability_AUC_candidate"]
    characterized["Stability_AUC_p05"] = characterized[
        "Stability_AUC_candidate_p05"
    ]
    characterized["Stability_AUC_p95"] = characterized[
        "Stability_AUC_candidate_p95"
    ]
    characterized["has_device_data"] = characterized["_id_key"].isin(
        molecule_overlap["_id_key"]
    )
    strength_status = "calibrated"
    stability_status = "calibrated"
    characterized["Strength_bridge_status"] = strength_status
    characterized["Stability_bridge_status"] = stability_status
    characterized["Strength_mapping_status"] = strength_deployment["status"]
    characterized["Stability_mapping_status"] = stability_deployment["status"]
    characterized["bridge_overlap_molecules"] = int(len(molecule_overlap))

    unmatched_device_ids = sorted(
        set(sample_replicates["ID"]) - set(characterized["_id_key"]),
        key=_sort_id_key,
    )
    unmatched_training_ids = sorted(
        set(characterized["_id_key"]) - set(sample_device["ID"]),
        key=_sort_id_key,
    )
    manifest = {
        "schema_version": BRIDGE_SCHEMA_VERSION,
        "n_characterization_rows": int(len(characterized)),
        "characterization_input_schema": training_df.attrs.get(
            "characterization_input_schema", "in_memory_canonical_columns"
        ),
        "characterization_input_transformations": training_df.attrs.get(
            "characterization_input_transformations", {}
        ),
        "n_device_molecules": int(len(sample_device)),
        "n_overlap_molecules": int(len(molecule_overlap)),
        "n_overlap_device_replicates": int(len(replicate_overlap)),
        "unmatched_device_ids": unmatched_device_ids,
        "n_characterization_without_device": int(len(unmatched_training_ids)),
        "xrd_epsilon": float(xrd_epsilon),
        "ridge_lambda_standardized_average_loss": float(ridge_lambda),
        "model_scope": (
            "one fixed user-selected I/R/D linear mapping plus a "
            "positive affine output calibration; no formula search; "
            "Aged-REF is used only inside R"
        ),
        "coefficient_constraints": "none; every coefficient may be positive or negative",
        "fit_rows": (
            "device replicates; repeated I/R/D rows enter the Huber-L2 loss directly, "
            "while bootstrap resamples complete molecule clusters"
        ),
        "selected_bridge_features": list(selected_bridge_features),
        "calibrated_plane_predictors": selected_predictors,
        "deployment_policy": (
            "one fixed full-data selected-feature linear mapping with a positive affine output "
            "calibration is always written; "
            "no LOOCV deployment gate"
        ),
        "bootstrap_interval_scope": (
            "molecule-cluster resampling uncertainty in the fitted mapping only; "
            "not a complete per-device predictive interval"
        ),
        "formulas": {
            **CHARACTERIZATION_PREDICTOR_FORMULAS,
            "aged_relative_plqy": "Aged-PLQY / Aged-REF",
            **CALIBRATED_PLANE_FORMULAS,
            "relative_plqy_retention": (
                "Aged-PLQY / (PLQY * Aged-REF) = "
                "(sample_retention / REF_retention)"
            ),
            "device_strength": "PCE_0 / REF_0 - 1 for each device replicate",
            "device_stability_auc": (
                "time-normalized trapezoid AUC of "
                "(PCE_t/PCE_0)/(REF_t/REF_0)"
            ),
            "output_calibration": (
                "target_log = intercept + slope * linear_mapping_log, with slope >= 0"
            ),
        },
        "strength": {
            "status": strength_status,
            "model": strength_model.to_dict(),
            "fit_metrics_log_scale": strength_fit_log_metrics,
            "fit_metrics_device_scale": strength_fit_device_metrics,
            "bootstrap_requested": int(bootstrap_rounds),
            "bootstrap_successful": int(len(strength_models)),
            "bootstrap_failures": int(strength_failures),
            "coefficient_interval_raw": _coefficient_interval(
                strength_plane_bootstrap_models
            ),
            "output_calibration": strength_output_calibrator.to_dict(),
            "output_calibration_interval": _output_calibration_interval(
                strength_bootstrap_output_calibrators
            ),
            "deployment": strength_deployment,
            "calibrated_plane": {
                "mapping_type": "selected-feature linear mapping",
                "selected_features": list(selected_bridge_features),
                "predictors": selected_predictors,
                "fit_level": "all overlapping device replicate rows",
                "bootstrap": "resample complete molecule clusters with all repeats retained",
                "output_calibration": "positive affine calibration in target log space",
            },
        },
        "stability": {
            "status": stability_status,
            "model": stability_model.to_dict(),
            "fit_metrics_log_scale": stability_fit_log_metrics,
            "fit_metrics_device_scale": stability_fit_device_metrics,
            "bootstrap_requested": int(bootstrap_rounds),
            "bootstrap_successful": int(len(stability_models)),
            "bootstrap_failures": int(stability_failures),
            "coefficient_interval_raw": _coefficient_interval(
                stability_plane_bootstrap_models
            ),
            "output_calibration": stability_output_calibrator.to_dict(),
            "output_calibration_interval": _output_calibration_interval(
                stability_bootstrap_output_calibrators
            ),
            "deployment": stability_deployment,
            "calibrated_plane": {
                "mapping_type": "selected-feature linear mapping",
                "selected_features": list(selected_bridge_features),
                "predictors": selected_predictors,
                "fit_level": "all overlapping device replicate rows",
                "bootstrap": "resample complete molecule clusters with all repeats retained",
                "output_calibration": "positive affine calibration in target log space",
            },
        },
    }
    molecule_overlap.attrs["replicate_overlap"] = replicate_overlap
    return characterized, molecule_overlap, manifest


def run_bridge_analysis(
    training_path: str | Path,
    device_path: str | Path,
    *,
    batch_column: str | None = None,
    stability_definition: str = "vs_ref",
    bootstrap_rounds: int = 1000,
    seed: int = 20260722,
    xrd_epsilon: float = 1e-6,
    ridge_lambda: float = 0.3,
    bridge_features: Sequence[str] | None = None,
    input_issues: list | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Load both input tables and run the complete first-stage analysis."""
    issues = [] if input_issues is None else input_issues
    training_df, device_df, _ = prepare_bridge_inputs(
        training_path, device_path, batch_column=batch_column,
        bridge_features=bridge_features, issues=issues,
    )
    replicate_metrics, device_summary, device_metadata = compute_device_metrics(
        device_df,
        batch_column=batch_column,
        stability_definition=stability_definition,
    )
    predictions, overlap, bridge_manifest = build_bridge(
        training_df,
        device_summary,
        replicate_metrics=replicate_metrics,
        bootstrap_rounds=bootstrap_rounds,
        seed=seed,
        xrd_epsilon=xrd_epsilon,
        ridge_lambda=ridge_lambda,
        bridge_features=bridge_features,
    )
    manifest = {
        "schema_version": BRIDGE_SCHEMA_VERSION,
        "device": device_metadata,
        "bridge": bridge_manifest,
        "input_issues": issues,
    }
    return replicate_metrics, device_summary, predictions, overlap, manifest
