"""Diagnostic figures for the characterization-to-device bridge."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable
import math
import re

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


_FEATURE_LABELS = {
    "symbol_u": "I",
    "symbol_v": "R",
    "symbol_d": "D",
    "term_u": "u",
    "term_v": "v",
    "term_w": "w",
    "term_u_sq": "u^2",
    "term_v_sq": "v^2",
    "term_w_sq": "w^2",
    "term_u_v": "u * v",
    "term_u_w": "u * w",
    "term_v_w": "v * w",
}
_STABILITY_RETENTION_COLUMN_RE = re.compile(
    r"^stability_retention_([-+]?(?:\d+(?:\.\d*)?|\.\d+))h$"
)
def _metric_text(metrics: dict) -> str:
    def format_metric(name: str) -> str:
        value = float(metrics[name])
        return f"{value:.3f}" if math.isfinite(value) else "NA"

    return "\n".join(
        [
            f"R2 = {format_metric('r2')}",
            f"Spearman = {format_metric('spearman')}",
            f"RMSE = {format_metric('rmse')}",
            f"MAE = {format_metric('mae')}",
        ]
    )


def _limits(observed: np.ndarray, predicted: np.ndarray) -> tuple[float, float]:
    low = float(np.nanmin(np.concatenate([observed, predicted])))
    high = float(np.nanmax(np.concatenate([observed, predicted])))
    padding = max((high - low) * 0.08, 1e-3)
    return low - padding, high + padding


def _molecule_color_map(molecule_ids: pd.Series) -> dict[str, tuple[float, ...]]:
    """Assign a stable distinct color to every molecule represented in a panel."""
    ids = sorted(molecule_ids.astype(str).drop_duplicates().tolist())
    colors = [
        color
        for name in ("tab20", "tab20b", "tab20c")
        for color in plt.get_cmap(name).colors
    ]
    if len(ids) > len(colors):
        colors = [tuple(color) for color in plt.get_cmap("turbo", len(ids))(np.arange(len(ids)))]
    return dict(zip(ids, colors))


def _observed_predicted_panel(
    axis: plt.Axes,
    molecule_overlap: pd.DataFrame,
    replicate_overlap: pd.DataFrame,
    *,
    observed_column: str,
    predicted_column: str,
    title: str,
    metrics: dict,
) -> None:
    observed = replicate_overlap[observed_column].to_numpy(dtype=float)
    predicted = replicate_overlap[predicted_column].to_numpy(dtype=float)
    color_map = _molecule_color_map(molecule_overlap["ID"])
    replicate_colors = [color_map[str(value)] for value in replicate_overlap["ID"]]
    molecule_colors = [color_map[str(value)] for value in molecule_overlap["ID"]]
    low, high = _limits(observed, predicted)
    axis.scatter(
        observed,
        predicted,
        s=38,
        color=replicate_colors,
        edgecolor="white",
        linewidth=0.45,
        alpha=0.35,
        label="Device replicates",
    )
    molecule_observed = molecule_overlap[observed_column].to_numpy(dtype=float)
    molecule_predicted = molecule_overlap[predicted_column].to_numpy(dtype=float)
    axis.scatter(
        molecule_observed,
        molecule_predicted,
        s=54,
        marker="D",
        color=molecule_colors,
        edgecolor="#3b2f2f",
        linewidth=0.65,
        alpha=1.0,
        label="Molecule median",
        zorder=3,
    )
    axis.plot([low, high], [low, high], color="#444444", linewidth=1.1)
    for observed_value, predicted_value, molecule_id in zip(
        molecule_observed,
        molecule_predicted,
        molecule_overlap["ID"].astype(str), strict=True
    ):
        axis.annotate(
            molecule_id,
            (observed_value, predicted_value),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7,
            color="#333333",
        )
    axis.set_xlim(low, high)
    axis.set_ylim(low, high)
    axis.set_aspect("equal", adjustable="box")
    axis.set_title(title, fontsize=11)
    axis.set_xlabel("Observed device value")
    axis.set_ylabel("Predicted device value")
    axis.grid(alpha=0.22)
    axis.legend(loc="lower right", fontsize=7, frameon=True)
    axis.text(
        0.03,
        0.97,
        _metric_text(metrics),
        transform=axis.transAxes,
        va="top",
        ha="left",
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.85},
    )


def _save_observed_predicted_pair(
    output_path: Path,
    overlap: pd.DataFrame,
    bridge: dict,
    *,
    prediction_suffix: str,
    metrics_key: str,
    heading: str,
) -> None:
    replicate_overlap = overlap.attrs.get("replicate_overlap", overlap)
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 4.8), dpi=180)
    targets: Iterable[tuple[str, str, str, str]] = (
        (
            "Strength",
            "device_strength",
            f"strength_{prediction_suffix}",
            "strength",
        ),
        (
            "Stability AUC",
            "device_stability_auc",
            f"stability_auc_{prediction_suffix}",
            "stability",
        ),
    )
    for axis, (label, observed, predicted, manifest_key) in zip(axes, targets, strict=True):
        deployment = bridge[manifest_key]["deployment"]
        metrics = bridge[manifest_key][metrics_key]
        _observed_predicted_panel(
            axis,
            overlap,
            replicate_overlap,
            observed_column=observed,
            predicted_column=predicted,
            title=f"{label}: {bridge[manifest_key]['deployment']['status']}",
            metrics=metrics,
        )
    figure.suptitle(
        f"{heading}: {len(overlap)} molecules, {len(replicate_overlap)} device replicates",
        fontsize=12,
        y=0.99,
    )
    figure.tight_layout()
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


def _save_coefficient_plot(output_path: Path, bridge: dict) -> None:
    predictors = list(
        dict.fromkeys(
            bridge["strength"]["model"]["predictor_names"]
            + bridge["stability"]["model"]["predictor_names"]
        )
    )
    if not predictors:
        figure, axis = plt.subplots(figsize=(9.2, 4.9), dpi=180)
        axis.axis("off")
        axis.text(
            0.5,
            0.5,
            "No selected-feature linear-mapping coefficients are available.",
            ha="center",
            va="center",
            fontsize=13,
        )
        figure.tight_layout()
        figure.savefig(output_path, bbox_inches="tight")
        plt.close(figure)
        return
    labels = [_FEATURE_LABELS.get(name, name) for name in predictors]
    strength = [
        bridge["strength"]["model"]["standardized_signed_coefficients"].get(name, 0.0)
        for name in predictors
    ]
    stability = [
        bridge["stability"]["model"]["standardized_signed_coefficients"].get(name, 0.0)
        for name in predictors
    ]
    position = np.arange(len(predictors))
    width = 0.36
    figure, axis = plt.subplots(figsize=(9.2, 4.9), dpi=180)
    axis.bar(position - width / 2, strength, width, label="Strength", color="#2a6fbb")
    axis.bar(position + width / 2, stability, width, label="Stability AUC", color="#d97706")
    axis.axhline(0.0, color="#444444", linewidth=0.9)
    axis.set_xticks(position, labels, rotation=12, ha="right")
    axis.set_ylabel("Standardized signed coefficient")
    axis.set_title("Selected-feature linear-mapping coefficients: association only")
    axis.grid(axis="y", alpha=0.22)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


def _relative_retention_columns(frame: pd.DataFrame) -> list[tuple[float, str]]:
    """Return the selected stability-retention series in time order."""
    columns: list[tuple[float, str]] = []
    for column in frame.columns:
        match = _STABILITY_RETENTION_COLUMN_RE.fullmatch(str(column))
        if match is not None:
            columns.append((float(match.group(1)), str(column)))
    return sorted(columns, key=lambda item: item[0])


def _save_device_stability_curves(output_path: Path, overlap: pd.DataFrame) -> bool:
    """Plot every device repeat and molecule mean relative-retention trajectory."""
    replicate_overlap = overlap.attrs.get("replicate_overlap", overlap)
    retention_columns = _relative_retention_columns(replicate_overlap)
    if len(retention_columns) < 2 or "ID" not in replicate_overlap:
        return False

    times = np.asarray([item[0] for item in retention_columns], dtype=float)
    columns = [item[1] for item in retention_columns]
    samples = replicate_overlap.loc[
        ~replicate_overlap["ID"].astype(str).eq("REF")
    ].copy()
    if samples.empty:
        return False

    color_map = _molecule_color_map(samples["ID"])
    figure, axis = plt.subplots(figsize=(10.4, 6.1), dpi=180)
    molecule_ids = sorted(samples["ID"].astype(str).drop_duplicates().tolist())
    for molecule_id in molecule_ids:
        molecule_rows = samples.loc[samples["ID"].astype(str).eq(molecule_id)]
        trajectories = molecule_rows[columns].apply(
            pd.to_numeric, errors="coerce"
        ).to_numpy(dtype=float)
        color = color_map[molecule_id]
        for trajectory in trajectories:
            axis.plot(
                times,
                trajectory,
                "-o",
                color=color,
                alpha=0.22,
                linewidth=0.9,
                markersize=3.2,
                markeredgewidth=0.0,
                zorder=1,
            )
        mean_trajectory = np.nanmean(trajectories, axis=0)
        stability_auc = float(
            pd.to_numeric(
                molecule_rows["device_stability_auc"], errors="coerce"
            ).mean()
        )
        axis.plot(
            times,
            mean_trajectory,
            "-o",
            color=color,
            linewidth=2.2,
            markersize=5.2,
            markeredgecolor="#303030",
            markeredgewidth=0.45,
            zorder=3,
            label=f"ID {molecule_id}: mean AUC={stability_auc:.3f}",
        )

    axis.axhline(1.0, color="#555555", linewidth=1.0, linestyle="--", zorder=0)
    axis.set_xlabel("Aging time (h)")
    axis.set_ylabel("Normalized PCE retention (0 h = 1)")
    axis.set_title("Device stability trajectories with mean Stability_AUC labels")
    axis.grid(alpha=0.22)
    axis.legend(
        title="Molecule mean",
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        fontsize=7,
        title_fontsize=8,
        frameon=True,
    )
    axis.text(
        0.015,
        0.985,
        "Faint point-lines: device replicates\nOpaque point-lines: molecule means",
        transform=axis.transAxes,
        va="top",
        ha="left",
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.86},
    )
    figure.subplots_adjust(right=0.78)
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)
    return True


def save_bridge_plots(output_dir: str | Path, overlap: pd.DataFrame, bridge: dict) -> list[Path]:
    """Write selected-feature mapping, coefficient, and stability figures."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    paths = [
        output / "01_calibrated_fit_observed_vs_predicted.png",
        output / "02_standardized_coefficients.png",
    ]
    _save_observed_predicted_pair(
        paths[0],
        overlap,
        bridge,
        prediction_suffix="fit",
        metrics_key="fit_metrics_device_scale",
        heading="Full-data selected-feature linear mapping fit",
    )
    _save_coefficient_plot(paths[1], bridge)
    stability_curve_path = output / "03_device_stability_curves.png"
    if _save_device_stability_curves(stability_curve_path, overlap):
        paths.append(stability_curve_path)
    return paths
