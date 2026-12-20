# -*- coding: utf-8 -*-
"""Shared logging and calibration-data loading helpers for core entry points."""

import io
import hashlib
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from ..generation.molecule_identity import canonical_identity_smiles
from ..generation.smiles_utils import classify_head_type
from ..paths import (
    project_path,
    strength_stability_bridge_state_path,
    training_data_path,
)

logger = logging.getLogger(__name__)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_device_proxy_targets(df: pd.DataFrame, csv_path: Path, cfg: Config) -> pd.DataFrame:
    """Inject active, hash-matched Strength/Stability_AUC labels in memory.

    The raw characterization table stays immutable.  The bridge command writes a
    versioned result under outputs and atomically refreshes a small state pointer;
    this loader validates that pointer against the exact raw training file before
    joining its two device-calibrated target columns by molecule ID.
    """
    explicit_state = getattr(cfg, "TARGET_STATE_PATH", None)
    state_path = project_path(explicit_state) if explicit_state else strength_stability_bridge_state_path()
    if not state_path.is_file():
        raise FileNotFoundError(
            "Device-proxy target pointer is missing. Run "
            "python -m pool_bo.scripts.build_strength_stability first."
        )
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Cannot read device-proxy target pointer: {state_path}") from error

    from .training_context import validate_device_source
    validate_device_source(state)
    expected_hash = str(state.get("training_data_sha256", ""))
    actual_hash = _sha256(csv_path)
    if not expected_hash or expected_hash != actual_hash:
        raise RuntimeError(
            "The active Strength/Stability_AUC labels do not match this training_data.csv. "
            "Rerun python -m pool_bo.scripts.build_strength_stability after saving the raw data."
        )

    asset_value = state.get("target_asset")
    if not asset_value:
        raise RuntimeError("Active device-proxy target pointer has no target_asset entry")
    target_path = project_path(asset_value)
    if not target_path.is_file():
        raise FileNotFoundError(
            f"Active device-proxy target asset is missing: {target_path}. "
            "Rerun build_strength_stability."
        )
    try:
        targets = pd.read_csv(target_path, encoding="utf-8-sig")
    except (UnicodeDecodeError, pd.errors.ParserError):
        targets = pd.read_excel(target_path, engine="openpyxl")

    target_columns = [*cfg.OBJ_COLS]
    interval_columns = [column for target in target_columns for column in (f"{target}_p05", f"{target}_p95")]
    required = [cfg.ID_COL, *target_columns, *interval_columns]
    missing = [column for column in required if column not in targets.columns]
    if missing:
        raise ValueError(f"Device-proxy target asset is missing columns: {missing}")
    if cfg.ID_COL not in df.columns:
        raise ValueError(f"Raw training data is missing ID column: {cfg.ID_COL}")

    source = targets[required].copy()
    if source[cfg.ID_COL].isna().any() or source[cfg.ID_COL].duplicated().any():
        raise ValueError("Device-proxy target asset has missing or duplicate molecule IDs")
    for column in target_columns:
        source[column] = pd.to_numeric(source[column], errors="coerce")
    if not np.isfinite(source[target_columns].to_numpy(dtype=float)).all():
        raise ValueError("Device-proxy target asset contains non-finite Strength/Stability_AUC")
    for target in target_columns:
        lower, upper = f"{target}_p05", f"{target}_p95"
        source[lower] = pd.to_numeric(source[lower], errors="coerce")
        source[upper] = pd.to_numeric(source[upper], errors="coerce")
        if not np.isfinite(source[[lower, upper]].to_numpy(dtype=float)).all() or (source[upper] < source[lower]).any():
            raise ValueError(f"Device-proxy target asset has invalid bootstrap interval for {target}")

    if df[cfg.ID_COL].isna().any() or df[cfg.ID_COL].duplicated().any():
        raise ValueError("Raw training data has missing or duplicate molecule IDs")
    from .strength_stability import _normalize_id
    df = df.copy()
    df["_target_id"] = df[cfg.ID_COL].map(_normalize_id)
    source["_target_id"] = source.pop(cfg.ID_COL).map(_normalize_id)
    raw_ids = set(df["_target_id"])
    target_ids = set(source["_target_id"])
    missing_ids = sorted(raw_ids - target_ids)
    extra_ids = sorted(target_ids - raw_ids)
    if missing_ids or extra_ids:
        raise ValueError(
            "Device-proxy target asset ID set does not match raw training data "
            f"(missing={len(missing_ids)}, extra={len(extra_ids)})."
        )

    out = df.drop(columns=[*target_columns, *interval_columns], errors="ignore").merge(
        source, on="_target_id", how="left", validate="one_to_one"
    ).drop(columns="_target_id")
    logger.info(
        "Injected hash-matched device-proxy targets from %s (%d molecules)",
        target_path, len(out),
    )
    return out


def setup_logging(output_dir: str, cfg: Config):
    """Set up UTF-8 file logging and Windows-safe console logging."""
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, "pipeline.log")

    log = logging.getLogger()
    log.setLevel(logging.INFO)
    log.handlers.clear()

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(fh)

    stream = (
        io.TextIOWrapper(
            sys.stdout.buffer,
            encoding="utf-8",
            errors="replace",
            line_buffering=True,
        )
        if hasattr(sys.stdout, "buffer")
        else sys.stdout
    )
    ch = logging.StreamHandler(stream=stream)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(ch)

    return log


def training_quantum_rows(df, cfg, output_dir):
    """Select complete quantum records within the chosen training protocol."""
    from ..generation.molecule_identity import molecule_id
    from ..generation.quantum_cache import SharedQuantumCache, is_prediction_ready

    cache = SharedQuantumCache()
    ids = df["canonical_smiles"].map(molecule_id)
    entries = cache.entries_by_mol_ids(ids.tolist(), signature=cache.signature)
    ready = ids.map(lambda key: is_prediction_ready(entries.get(key)))
    if not ready.all():
        excluded = df.loc[~ready, [cfg.ID_COL, "canonical_smiles"]].copy()
        excluded["mol_id"] = ids[~ready]
        excluded["quantum_signature"] = cache.signature
        excluded["reason"] = "missing_or_incomplete_quantum_record"
        excluded.to_csv(Path(output_dir) / "training_exclusions.csv", index=False, encoding="utf-8-sig")
        logger.warning("Missing quantum inputs for %d of %d molecules. See training_exclusions.csv",
                       len(excluded), len(df))
    if ready.sum() < 6:
        raise ValueError(f"Nested selection needs at least six usable molecules, found {ready.sum()}")
    return df.loc[ready].reset_index(drop=True)


def load_and_prepare_data(cfg: Config):
    """Load the calibration table, normalize SMILES, and validate head labels."""
    configured = project_path(cfg.CSV_PATH)
    csv_path = Path(
        training_data_path()
        if cfg.CSV_PATH == "data/inputs/training_data.csv" and not configured.is_file()
        else configured
    )
    try:
        df = pd.read_csv(csv_path, encoding=cfg.CSV_ENCODING)
    except (UnicodeDecodeError, pd.errors.ParserError):
        logger.info("CSV parse failed, trying Excel format...")
        df = pd.read_excel(csv_path, engine="openpyxl")
    logger.info("Loaded %d rows from %s", len(df), csv_path)
    from .strength_stability import screen_characterization
    issues = []
    df = screen_characterization(df, issues).drop(columns="_id_key")
    for issue in issues:
        logger.info("Training row %s %s: %s", issue["row"], issue["action"], issue["reason"])
    df = _load_device_proxy_targets(df, csv_path, cfg)

    def _canonical_or_none(value):
        try:
            return canonical_identity_smiles(str(value))
        except Exception:
            return None

    df["canonical_smiles"] = df[cfg.SMILES_COL].apply(_canonical_or_none)
    invalid = df["canonical_smiles"].isna()
    if invalid.any():
        logger.warning("Dropping %d rows with invalid SMILES", invalid.sum())
        df = df[~invalid].reset_index(drop=True)

    for idx, row in df.iterrows():
        smi = row["canonical_smiles"]
        detected = classify_head_type(smi, cfg.HEAD_SMARTS)
        if detected is not None and detected != row[cfg.HEAD_COL]:
            logger.info(
                "Row %d: head %d re-classified as %d (specificity fix)",
                idx,
                row[cfg.HEAD_COL],
                detected,
            )
            df.at[idx, cfg.HEAD_COL] = detected

    from ..generation.smiles_utils import is_mono_salt

    is_mono = df["canonical_smiles"].apply(
        lambda s: is_mono_salt(s, cfg.HEAD_SMARTS, cfg.MAX_N_PLUS)
    )
    multi_head = is_mono[~is_mono]
    if len(multi_head) > 0:
        logger.warning(
            "Found %d molecules with >%d head groups - will be excluded",
            len(multi_head),
            cfg.MAX_N_PLUS,
        )
        df = df[is_mono].reset_index(drop=True)

    df[cfg.HEAD_COL] = df[cfg.HEAD_COL].astype(int)

    from ..generation.experimental_library import (
        build_experimental_identity_index,
        write_experimental_identity_index,
    )
    identity_index = build_experimental_identity_index(
        df,
        source_path=csv_path,
        cfg=cfg,
    )
    canonical_by_id = identity_index.set_index("experimental_id")["canonical_smiles"]
    expected = df[cfg.ID_COL].map(canonical_by_id)
    if expected.isna().any() or not expected.astype(str).eq(df["canonical_smiles"].astype(str)).all():
        raise RuntimeError("Experimental identity index does not match normalized training rows")
    all_identities = build_experimental_identity_index(source_path=csv_path, cfg=cfg)
    df.attrs["experimental_identities"] = all_identities[
        ["experimental_id", "canonical_smiles"]
    ].to_dict("records")
    if not getattr(cfg, "TARGET_STATE_PATH", None):
        write_experimental_identity_index(all_identities)

    logger.info("After normalization: %d valid molecules", len(df))
    for h in [1, 2, 3, 4]:
        n = (df[cfg.HEAD_COL] == h).sum()
        logger.info("  Head %d (%s): %d", h, cfg.HEAD_MAP.get(h, "?"), n)

    return df
