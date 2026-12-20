"""Versioned contracts for persisted xTB-to-DFT calibration assets."""

from __future__ import annotations

from typing import Any


DFT_ATOM_MAPPING_CONTRACT = "dft_fchk_atom_mapping_v1"
ALIGNED_MAPPING_CONTRACT_COLUMN = "dft_atom_mapping_contract"
CALIBRATION_ASSET_SCHEMA = "pool_bo_xtb_dft_calibration_v2"


def build_calibration_asset(calibration: dict, *, scope: str) -> dict:
    """Wrap fitted coefficients with the atom-mapping contract they require."""

    if scope not in {"electronic", "extended"}:
        raise ValueError(f"Unknown calibration asset scope: {scope}")
    return {
        "schema": CALIBRATION_ASSET_SCHEMA,
        "atom_mapping_contract": DFT_ATOM_MAPPING_CONTRACT,
        "scope": scope,
        "calibration": dict(calibration),
    }


def calibration_values_from_asset(
    payload: Any,
    *,
    source: str,
    expected_scope: str | None = None,
) -> dict:
    """Validate the calibration schema and atom mapping."""

    if not isinstance(payload, dict):
        raise ValueError(f"Calibration asset is not a dictionary: {source}")
    if payload.get("schema") != CALIBRATION_ASSET_SCHEMA:
        raise ValueError(
            f"Calibration asset has an incompatible schema: {source}. "
            "Run a full DFT calibration with the current fchk atom mapping."
        )
    if payload.get("atom_mapping_contract") != DFT_ATOM_MAPPING_CONTRACT:
        raise ValueError(
            f"Calibration asset atom-mapping contract is incompatible: {source}"
        )
    if expected_scope is not None and payload.get("scope") != expected_scope:
        raise ValueError(
            f"Calibration asset scope mismatch at {source}: "
            f"{payload.get('scope')} != {expected_scope}"
        )
    calibration = payload.get("calibration")
    if not isinstance(calibration, dict):
        raise ValueError(f"Calibration coefficient table is invalid: {source}")
    return calibration
