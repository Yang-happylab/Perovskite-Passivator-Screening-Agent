# -*- coding: utf-8 -*-
"""Standalone Uni-Mol2 runtime preflight.

The probe is import-safe and never loads model weights. It accepts only the
official ``unimol_tools`` Uni-Mol2 interface and has no fallback backend.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import logging
import os
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

from .schemas import UniMol2Availability, UniMol2Status
from .unimol_tools_runtime import (
    import_unimol_tools,
    import_unimol_tools_module,
)

logger = logging.getLogger(__name__)

_BACKEND_ID = "unimol2"
_PREFLIGHT_VERSION = "u1b.1"

_cached: Optional[UniMol2Availability] = None


def _probe_package() -> Tuple[bool, str, str]:
    """Return whether the official package exposes the Uni-Mol2 model."""
    try:
        spec = importlib.util.find_spec("unimol_tools")
        if spec is None:
            return False, "", "module 'unimol_tools' not found"
    except Exception as exc:
        return False, "", f"importlib.find_spec failed: {exc}"

    try:
        import_unimol_tools()
    except ImportError as exc:
        return False, "", f"ImportError: {exc}"
    except Exception as exc:
        return False, "", f"{type(exc).__name__}: {exc}"

    try:
        version = importlib.metadata.version("unimol_tools")
    except Exception:
        version = "unknown"

    try:
        import_unimol_tools_module("unimol_tools.models.unimolv2")
    except ImportError as exc:
        return True, version, f"Uni-Mol2 model module not found: {exc}"

    return True, version, ""


def _probe_gpu() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


def _probe_api_symbols() -> Dict[str, bool]:
    symbols = {
        "UniMolRepr": False,
        "MolPredict": False,
        "MolTrain": False,
        "unimolv2_model": False,
    }
    try:
        package = import_unimol_tools()
        symbols["UniMolRepr"] = hasattr(package, "UniMolRepr")
        symbols["MolPredict"] = hasattr(package, "MolPredict")
        symbols["MolTrain"] = hasattr(package, "MolTrain")
    except Exception:
        pass
    try:
        import_unimol_tools_module("unimol_tools.models.unimolv2")
        symbols["unimolv2_model"] = True
    except Exception:
        pass
    return symbols


def _check_checkpoint(expected_path: str = "") -> Dict[str, str]:
    candidates = [
        expected_path,
        os.path.expanduser("~/.cache/pool_bo/unimol2"),
        os.path.expanduser("~/.cache/huggingface/hub/models--dptech--Uni-Mol2/"),
    ]
    result = {"status": "not_found", "best_candidate": ""}
    for candidate in candidates:
        if not candidate:
            continue
        if os.path.isdir(candidate):
            found = list(Path(candidate).rglob("checkpoint.pt"))
            if found:
                return {"status": "found", "best_candidate": str(found[0])}
        elif os.path.isfile(candidate):
            return {"status": "found", "best_candidate": candidate}
    result["best_candidate"] = candidates[1]
    return result


def _build_domain_signature(descriptor_names: list[str], n_samples: int = 0) -> str:
    payload = {
        "domain": "cation_passivator",
        "head_types": [1, 2, 3, 4],
        "charge": 1,
        "descriptor_names": sorted(descriptor_names),
        "n_samples_planned": n_samples,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]


def run_preflight(
    geometry_pipeline_signature: str = "",
    descriptor_names: Optional[list[str]] = None,
    n_domain_samples: int = 0,
    checkpoint_path_placeholder: str = "",
) -> UniMol2Availability:
    """Probe the standalone package, API, GPU, and local checkpoint."""
    global _cached

    result = UniMol2Availability(
        backend_id=_BACKEND_ID,
        geometry_pipeline_signature=geometry_pipeline_signature,
        checkpoint_path_placeholder=checkpoint_path_placeholder,
    )
    installed, version, import_error = _probe_package()
    result.package_installed = installed
    result.package_version = version
    result.import_error = import_error
    result.gpu_available = _probe_gpu()
    result.cation_domain_signature = _build_domain_signature(
        descriptor_names or [], n_domain_samples
    )
    result.cation_domain_version = "unimol2_predictor_v1"

    if not installed:
        result.status = UniMol2Status.UNAVAILABLE
        result.notes = "The official unimol_tools package is not installed."
        _cached = result
        return result

    required = ["UniMolRepr", "unimolv2_model"]
    api_symbols = _probe_api_symbols()
    missing = [name for name in required if not api_symbols.get(name, False)]
    if missing:
        result.status = UniMol2Status.INCOMPATIBLE
        result.notes = f"Essential API symbols missing: {missing}."
        _cached = result
        return result

    checkpoint = _check_checkpoint(checkpoint_path_placeholder)
    result.checkpoint_path_placeholder = checkpoint["best_candidate"]
    if checkpoint["status"] == "found":
        result.checkpoint_format_ok = True
        try:
            with open(checkpoint["best_candidate"], "rb") as handle:
                result.checkpoint_provenance_hash = hashlib.sha256(handle.read()).hexdigest()
        except OSError:
            result.checkpoint_format_ok = False

    if result.checkpoint_format_ok:
        result.status = UniMol2Status.AVAILABLE
        result.can_inference = True
        result.can_train = result.gpu_available
        result.can_finetune_cation = result.gpu_available
        result.notes = (
            f"Uni-Mol2 checkpoint found at {result.checkpoint_path_placeholder}."
        )
    else:
        result.status = UniMol2Status.CHECKPOINT_MISSING
        result.notes = "No compatible local Uni-Mol2 checkpoint found."

    result.recommended_model_size = "84M"
    _cached = result
    return result


def get_cached_preflight() -> Optional[UniMol2Availability]:
    return _cached


def save_preflight_report(result: UniMol2Availability, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    data = {
        "preflight_version": _PREFLIGHT_VERSION,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "backend_id": result.backend_id,
        "status": result.status.value,
        "package_version": result.package_version,
        "package_installed": result.package_installed,
        "import_error": result.import_error,
        "gpu_available": result.gpu_available,
        "can_inference": result.can_inference,
        "can_train": result.can_train,
        "can_finetune_cation": result.can_finetune_cation,
        "checkpoint_provenance_hash": result.checkpoint_provenance_hash,
        "checkpoint_path_placeholder": result.checkpoint_path_placeholder,
        "checkpoint_format_ok": result.checkpoint_format_ok,
        "geometry_pipeline_signature": result.geometry_pipeline_signature,
        "cation_domain_signature": result.cation_domain_signature,
        "cation_domain_version": result.cation_domain_version,
        "recommended_model_size": result.recommended_model_size,
        "notes": result.notes,
        "no_silent_fallback_enforced": True,
    }
    report_path = output_dir / "unimol2_preflight.json"
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
    logger.info("Preflight report saved to %s", report_path)
