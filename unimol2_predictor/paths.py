# -*- coding: utf-8 -*-
"""
Portable run-directory helpers.

All paths are resolved through pool_bo.paths so the package remains
portable across drives and machines.
"""

from __future__ import annotations

from pathlib import Path

from pool_bo.paths import output_path, CACHE_ROOT


def unimol2_model_root() -> Path:
    return output_path("models/unimol2")


def unimol2_audit_root() -> Path:
    """Return the root for non-release Uni-Mol2 operational audits."""
    return unimol2_model_root() / "audits"


def unimol2_run_dir(run_id: str) -> Path:
    return unimol2_model_root() / run_id


def unimol2_audit_run_dir(run_id: str) -> Path:
    """Return an isolated audit/smoke run directory outside release versions."""
    return unimol2_audit_root() / run_id


def unimol2_cache_dir() -> Path:
    return CACHE_ROOT / "unimol2"


def run_manifest_path(run_dir: Path) -> Path:
    return run_dir / "run_manifest.json"


def split_manifest_path(run_dir: Path) -> Path:
    return run_dir / "split_manifest.json"


def checkpoint_dir(run_dir: Path) -> Path:
    return run_dir / "checkpoints"


def best_checkpoint_path(run_dir: Path) -> Path:
    return checkpoint_dir(run_dir) / "best.pt"


def last_checkpoint_path(run_dir: Path) -> Path:
    return checkpoint_dir(run_dir) / "last.pt"


def history_path(run_dir: Path) -> Path:
    return run_dir / "history.jsonl"


def plots_dir(run_dir: Path) -> Path:
    return run_dir / "plots"


def evaluation_dir(run_dir: Path) -> Path:
    return run_dir / "evaluation"


def evaluation_predictions_path(run_dir: Path) -> Path:
    return evaluation_dir(run_dir) / "predictions.csv"


def evaluation_metrics_path(run_dir: Path) -> Path:
    return evaluation_dir(run_dir) / "metrics.json"


def diagnostics_plots_dir(run_id: str) -> Path:
    return unimol2_run_dir(run_id) / "diagnostics" / "plots"


def target_manifest_path() -> Path:
    from pool_bo.paths import STATE_ROOT
    from ..paths import quantum_state_path
    return quantum_state_path("unimol2/target_manifest.json")
