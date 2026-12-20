# -*- coding: utf-8 -*-
"""
Basic plotting utilities that consume JSONL metric records.

No model download or GPU required.  matplotlib is the only heavy dependency.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .schemas import MetricRecord

logger = logging.getLogger(__name__)


def _ensure_arial(fontsize: int = 10):
    try:
        plt.rcParams["font.family"] = "Arial"
    except Exception:
        plt.rcParams["font.family"] = "DejaVu Sans"


def plot_loss_curve(
    history_path: Path,
    output_path: Path,
    title: str = "Training and Validation Loss",
) -> Optional[Path]:
    records = _load_history(history_path)
    if not records:
        logger.warning("No history records to plot from %s", history_path)
        return None

    epochs = [r.epoch for r in records]
    train_losses = [r.train_loss for r in records]
    val_losses = [r.val_loss for r in records]

    _ensure_arial()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_losses, "o-", label="Train Loss", color="steelblue", markersize=3)
    if any(np.isfinite(v) for v in val_losses):
        ax.plot(epochs, val_losses, "o-", label="Val Loss", color="coral", markersize=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(str(output_path), dpi=150)
    plt.close(fig)
    logger.info("Loss curve saved to %s", output_path)
    return output_path


def plot_per_target_metrics(
    history_path: Path,
    output_dir: Path,
    target_names: Optional[List[str]] = None,
) -> List[Path]:
    records = _load_history(history_path)
    if not records or not records[-1].per_target_val_mae:
        logger.warning("No per-target metrics in history from %s", history_path)
        return []

    last = records[-1]
    names = target_names or sorted(last.per_target_val_mae.keys())
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []

    _ensure_arial()

    epochs = [r.epoch for r in records]
    for name in names:
        train_vals = [r.per_target_train_mae.get(name, float("nan")) for r in records]
        val_vals = [r.per_target_val_mae.get(name, float("nan")) for r in records]

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(epochs, train_vals, "o-", label=f"{name} Train MAE", color="steelblue", markersize=3)
        ax.plot(epochs, val_vals, "o-", label=f"{name} Val MAE", color="coral", markersize=3)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MAE")
        ax.set_title(f"Per-Target MAE: {name}")
        ax.legend()
        ax.grid(True, alpha=0.3)

        p = output_dir / f"metrics_{name}.png"
        fig.tight_layout()
        fig.savefig(str(p), dpi=150)
        plt.close(fig)
        paths.append(p)

    return paths


def plot_scatter(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
    target_names: Optional[List[str]] = None,
    n_cols: int = 3,
) -> List[Path]:
    n_targets = y_true.shape[1]
    names = target_names or [f"target_{i}" for i in range(n_targets)]
    n_rows = int(np.ceil(n_targets / n_cols))

    _ensure_arial()
    output_dir = output_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4, n_rows * 4))
    if n_targets == 1:
        axes = np.array([[axes]])
    axes = np.atleast_2d(axes)

    for j in range(n_targets):
        row, col = divmod(j, n_cols)
        ax = axes[row][col]
        yt = y_true[:, j]
        yp = y_pred[:, j]
        mask = np.isfinite(yt) & np.isfinite(yp)
        if mask.sum() >= 2:
            ax.scatter(yt[mask], yp[mask], alpha=0.5, s=10, color="steelblue")
            vmin = min(yt[mask].min(), yp[mask].min())
            vmax = max(yt[mask].max(), yp[mask].max())
            ax.plot([vmin, vmax], [vmin, vmax], "k--", alpha=0.3)
        ax.set_title(names[j])
        ax.set_xlabel("True")
        ax.set_ylabel("Predicted")

    for j in range(n_targets, n_rows * n_cols):
        row, col = divmod(j, n_cols)
        axes[row][col].set_visible(False)

    fig.tight_layout()
    fig.savefig(str(output_path), dpi=150)
    plt.close(fig)
    paths.append(output_path)

    return paths


def plot_per_target_scatter_files(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_mask: np.ndarray,
    output_dir: Path,
    target_names: List[str],
    per_target_metrics: Optional[List[dict]] = None,
) -> List[Path]:
    """Write one prediction scatter image for every declared target."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    target_mask = np.asarray(target_mask, dtype=bool)
    if y_true.ndim != 2:
        raise ValueError(f"y_true must be two-dimensional, got {y_true.shape}")
    if y_pred.shape != y_true.shape:
        raise ValueError(
            f"y_pred shape {y_pred.shape} does not match y_true {y_true.shape}"
        )
    if target_mask.shape != y_true.shape:
        raise ValueError(
            f"target_mask shape {target_mask.shape} does not match y_true {y_true.shape}"
        )
    if len(target_names) != y_true.shape[1]:
        raise ValueError(
            f"target name count {len(target_names)} does not match target count "
            f"{y_true.shape[1]}"
        )

    metrics_by_name: Dict[str, dict] = {
        str(row.get("name")): row
        for row in (per_target_metrics or [])
        if isinstance(row, dict) and row.get("name") is not None
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    used_names: set[str] = set()
    _ensure_arial()

    for target_index, target_name in enumerate(target_names):
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(target_name)).strip("._")
        if not safe_name:
            safe_name = f"target_{target_index + 1:02d}"
        candidate = output_dir / f"scatter_{safe_name}.png"
        collision_index = 2
        while candidate.name.casefold() in used_names:
            candidate = output_dir / f"scatter_{safe_name}_{collision_index}.png"
            collision_index += 1
        used_names.add(candidate.name.casefold())

        valid = (
            target_mask[:, target_index]
            & np.isfinite(y_true[:, target_index])
            & np.isfinite(y_pred[:, target_index])
        )
        observed = y_true[valid, target_index]
        predicted = y_pred[valid, target_index]
        metric = metrics_by_name.get(str(target_name), {})
        status = str(metric.get("status", "unknown"))
        spearman = metric.get("spearman")

        fig, ax = plt.subplots(figsize=(5, 5))
        if observed.size:
            ax.scatter(observed, predicted, alpha=0.3, s=7, color="steelblue")
            vmin = float(min(observed.min(), predicted.min()))
            vmax = float(max(observed.max(), predicted.max()))
            if np.isclose(vmin, vmax):
                padding = max(abs(vmin) * 0.05, 0.5)
                vmin -= padding
                vmax += padding
            ax.plot([vmin, vmax], [vmin, vmax], "k--", alpha=0.3)
            ax.set_xlim(vmin, vmax)
            ax.set_ylim(vmin, vmax)
        else:
            ax.text(
                0.5,
                0.5,
                "No finite labeled test predictions",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
        ax.set_xlabel("Observed")
        ax.set_ylabel("Predicted")
        title_parts = [str(target_name), f"n={observed.size}", f"status={status}"]
        if spearman is not None and np.isfinite(spearman):
            title_parts.insert(1, f"sp={float(spearman):.3f}")
        ax.set_title("\n".join((title_parts[0], ", ".join(title_parts[1:]))))
        ax.grid(True, alpha=0.2)
        fig.tight_layout()
        fig.savefig(candidate, dpi=150)
        plt.close(fig)
        paths.append(candidate)

    logger.info(
        "Generated %d per-target prediction scatter plots in %s",
        len(paths),
        output_dir,
    )
    return paths


def _load_history(history_path: Path) -> List[MetricRecord]:
    if not history_path.exists():
        return []
    records: List[MetricRecord] = []
    invalid_count = 0
    with open(history_path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                if not isinstance(d, dict):
                    raise TypeError("history record must be a JSON object")
                if "learning_rate" not in d and "lr" in d:
                    d["learning_rate"] = d["lr"]
                if "wall_time_s" not in d and "elapsed_s" in d:
                    d["wall_time_s"] = d["elapsed_s"]
                d.pop("lr", None)
                d.pop("elapsed_s", None)
                records.append(MetricRecord(**d))
            except Exception as error:
                invalid_count += 1
                if invalid_count <= 3:
                    logger.warning(
                        "Ignoring invalid history record at line %d in %s: %s",
                        line_number,
                        history_path,
                        error,
                    )
    if invalid_count > 3:
        logger.warning(
            "Ignored %d invalid history records in %s; only the first 3 were logged",
            invalid_count,
            history_path,
        )
    return records
