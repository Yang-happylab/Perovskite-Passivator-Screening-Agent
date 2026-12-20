# -*- coding: utf-8 -*-
"""
Training plot generation for nested ensemble model diagnostics.

Produces structured diagnostics/ directory with classified plots and tables:
  00_summary/         metrics, index markdown
  01_final_fit/       full-data calibration scatter / rank / residuals / distribution
  02_nested_oof/      OOF generalization plots from the active training protocol
  03_dimensionality_reduction/  PCA variance, loadings, and descriptor membership
  04_model_selection/     model winner counts, inner CV scores
  05_uncertainty/         coverage, error-vs-sigma, sigma components, AD distance
  06_explainability/      final feature importance
"""

import json
import logging
import os

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans", "sans-serif"]
matplotlib.rcParams["mathtext.fontset"] = "stix"

logger = logging.getLogger(__name__)

SMALL_SIZE, MED_SIZE, BIG_SIZE = 10, 12, 14


# ═══════════════════════════════════════════════════════════════════════
#  Directory scaffolding
# ═══════════════════════════════════════════════════════════════════════

_SUBDIRS = [
    "00_summary",
    "01_final_fit",
    "02_nested_oof",
    "03_dimensionality_reduction",
    "04_model_selection",
    "05_uncertainty",
    "06_explainability",
]


def make_training_diagnostics_dirs(run_dir: str):
    diag_root = os.path.join(run_dir, "diagnostics")
    for sd in _SUBDIRS:
        os.makedirs(os.path.join(diag_root, sd), exist_ok=True)
    return diag_root


# ═══════════════════════════════════════════════════════════════════════
#  01_final_fit
# ═══════════════════════════════════════════════════════════════════════

def plot_final_fit_diagnostics(target_data, cfg, out_dir):
    """Full-data calibration scatter, rank, residual, and distribution plots."""
    from scipy.stats import spearmanr
    from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

    diag_dir = os.path.join(out_dir, "diagnostics", "01_final_fit")
    os.makedirs(diag_dir, exist_ok=True)

    metrics_rows = []

    for t_idx, t_name in enumerate(cfg.OBJ_COLS):
        target_label = cfg.TARGET_KEYS[t_idx]
        td = target_data[t_name]
        X_sc = np.asarray(td["X_scaled"], dtype=float)
        y_true = np.asarray(td["y"], dtype=float)
        features = td.get("selected_features", [])

        if "fit_prediction" not in td:
            raise ValueError(f"{t_name} diagnostics lack current fit_prediction data")
        y_pred = np.asarray(td["fit_prediction"], dtype=float)
        sigma = np.asarray(td.get("fit_model_sigma", np.zeros_like(y_pred)), dtype=float)
        ensemble_size = int(td.get("family_member_count", 1))
        residual = y_true - y_pred
        r2 = float(r2_score(y_true, y_pred))
        sp = _spearman_or_zero(y_true, y_pred)
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        mae = float(mean_absolute_error(y_true, y_pred))

        metrics_rows.append({
            "target": t_name, "label": target_label,
            "n_samples": int(len(y_true)),
            "ensemble_size": int(ensemble_size),
            "r2_calibration_fit": _safe_metric(r2),
            "spearman_calibration_fit": _safe_metric(sp),
            "rmse_calibration_fit": _safe_metric(rmse),
            "mae_calibration_fit": _safe_metric(mae),
            "mean_ensemble_sigma": _safe_metric(np.mean(sigma)),
            "n_features": int(len(features)),
        })

        pd.DataFrame({
            "target": y_true,
            "prediction": y_pred,
            "residual": residual,
            "ensemble_sigma": sigma,
        }).to_csv(os.path.join(diag_dir, f"{target_label}_calibration_predictions.csv"),
                  index=False)

        _scatter_plot(y_true, y_pred, target_label, "Experimental target",
                      "Ensemble mean prediction",
                      os.path.join(diag_dir, f"{target_label}_prediction_scatter.png"),
                      cfg, r2=r2, sp=sp)

        _rank_plot(y_true, y_pred, target_label,
                   os.path.join(diag_dir, f"{target_label}_rank_correlation.png"),
                   cfg, sp=sp)

        _residuals_plot(y_true, y_pred, sigma, target_label,
                        os.path.join(diag_dir, f"{target_label}_residuals.png"),
                        cfg, rmse=rmse)

    _target_distribution_plot(target_data, cfg, diag_dir)

    metrics_path = os.path.join(diag_dir, "model_metrics.csv")
    pd.DataFrame(metrics_rows).to_csv(metrics_path, index=False)
    with open(os.path.join(diag_dir, "model_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_rows, f, indent=2, ensure_ascii=False)

    logger.info("Final-fit diagnostics saved to %s", diag_dir)
    return metrics_rows


# ═══════════════════════════════════════════════════════════════════════
#  04_model_selection
# ═══════════════════════════════════════════════════════════════════════

def plot_model_selection_diagnostics(model_sel_trace, cfg, out_dir):
    """Plot model winner counts and inner-CV score distributions."""
    diag_dir = os.path.join(out_dir, "diagnostics", "04_model_selection")
    os.makedirs(diag_dir, exist_ok=True)

    if not model_sel_trace:
        logger.info("No model-selection trace -- skipping")
        return

    # Winner counts
    if "winners" in model_sel_trace:
        _model_winner_counts(model_sel_trace["winners"], cfg, diag_dir)

    # Inner CV scores
    if "scores" in model_sel_trace:
        _model_inner_cv_scores(model_sel_trace["scores"], cfg, diag_dir)

    src = os.path.join(out_dir, "diagnostics", "04_model_selection")
    with open(os.path.join(src, "model_selection_trace.json"), "w", encoding="utf-8") as f:
        json.dump(model_sel_trace, f, indent=2, ensure_ascii=False, default=str)

    logger.info("Model-selection diagnostics saved to %s", diag_dir)


# ═══════════════════════════════════════════════════════════════════════
#  05_uncertainty
# ═══════════════════════════════════════════════════════════════════════

def plot_uncertainty_diagnostics(run_dir, cfg, out_dir):
    """Plot coverage, error-vs-sigma, sigma components, and AD distance."""
    diag_dir = os.path.join(out_dir, "diagnostics", "05_uncertainty")
    os.makedirs(diag_dir, exist_ok=True)

    # Prefer outer grouped OOF predictions.  Full-data fit residuals are kept
    # in 01_final_fit for interpolation inspection but are not uncertainty
    # calibration evidence.
    fit_dir = os.path.join(out_dir, "diagnostics", "01_final_fit")
    outer_oof_dir = os.path.join(out_dir, "diagnostics", "02_nested_oof")
    for target_label in cfg.TARGET_KEYS:
        csv_path = os.path.join(outer_oof_dir, f"{target_label}_selected_model_oof.csv")
        using_outer_oof = os.path.isfile(csv_path)
        if not using_outer_oof:
            csv_path = os.path.join(fit_dir, f"{target_label}_calibration_predictions.csv")
        if not os.path.isfile(csv_path):
            continue
        df = pd.read_csv(csv_path)
        sigma_col = "oof_reliability_sigma" if using_outer_oof else "ensemble_sigma"
        if "residual" not in df.columns or sigma_col not in df.columns:
            continue
        y_true = df["target"].values if "target" in df.columns else None
        residual = np.abs(df["residual"].values)
        sigma = df[sigma_col].values

        _coverage_plot(y_true, residual, sigma, target_label,
                       os.path.join(diag_dir, f"uncertainty_coverage_{target_label}.png"),
                       cfg)
        _error_vs_sigma_plot(residual, sigma, target_label,
                             os.path.join(diag_dir, f"error_vs_sigma_{target_label}.png"),
                             cfg)

    # AD distance distribution
    unc_dir = os.path.join(run_dir, "uncertainty")
    ad_path = os.path.join(unc_dir, "ad_scorers.pkl")
    if os.path.isfile(ad_path):
        _ad_distance_distribution(run_dir, cfg, diag_dir)

    # Sigma components (if available)
    _sigma_components_plot(run_dir, cfg, diag_dir)

    logger.info("Uncertainty diagnostics saved to %s", diag_dir)


# Chemical category translations used by current PCA loading audits.
_CATEGORY_CN = {
    "charge_distribution": "电荷分布",
    "reactivity_fukui": "Fukui反应性",
    "electrostatic": "静电势",
    "ALIE": "局域电离能",
    "energy_levels": "前线轨道",
    "dipole": "偶极",
    "hydrophobicity": "疏水性",
    "polarity_surface": "极性表面积",
    "topology_shape": "拓扑与形状",
    "bonding_conformation": "成键与构象",
    "molecular_size": "分子尺寸",
    "electronic_indices": "电拓扑态",
    "fraction_sp3": "sp3比例",
    "aromaticity": "芳香性",
    "QED": "类药性质",
    "other": "其他结构描述符",
}


# 03_dimensionality_reduction

def write_pca_dimensionality_reduction_diagnostics(preprocessor, selected_components_by_target,
                                                   cfg, output_dir):
    """Write an auditable, model-neutral view of the saved PCA transform.

    PCA is fitted from X only.  These artifacts make the descriptor-to-PC
    mapping observable, but never feed back into model choice or prediction.
    """
    if getattr(preprocessor, "pca", None) is None or not preprocessor.input_feature_names:
        raise ValueError("PCA dimensionality-reduction diagnostics require a fitted preprocessor")

    from .explainability import categorize_feature

    diag_dir = os.path.join(output_dir, "diagnostics", "03_dimensionality_reduction")
    os.makedirs(diag_dir, exist_ok=True)

    names = np.asarray(preprocessor.input_feature_names, dtype=object)
    components = np.asarray(preprocessor.pca.components_, dtype=float)
    variance = np.asarray(preprocessor.pca.explained_variance_ratio_, dtype=float)
    n_components, n_features = components.shape
    if len(names) != n_features:
        raise ValueError("PCA component matrix and descriptor names have inconsistent widths")

    selected_components_by_target = {
        str(name): int(value) for name, value in selected_components_by_target.items()
        if int(value) > 0
    }
    active_q = max(selected_components_by_target.values(), default=n_components)
    active_q = max(1, min(int(active_q), n_components))

    cumulative = np.cumsum(variance)
    variance_df = pd.DataFrame({
        "component": [f"PC{index + 1}" for index in range(n_components)],
        "component_index": np.arange(1, n_components + 1),
        "explained_variance_ratio": variance,
        "cumulative_explained_variance_ratio": cumulative,
        "used_by_final_model": np.arange(1, n_components + 1) <= active_q,
    })
    variance_df.to_csv(os.path.join(diag_dir, "pca_variance.csv"), index=False)

    loading_rows = []
    summary_rows = []
    for component_index, loading in enumerate(components, start=1):
        order = np.argsort(np.abs(loading))[::-1]
        for rank, feature_index in enumerate(order, start=1):
            feature = str(names[feature_index])
            category = categorize_feature(feature)
            loading_rows.append({
                "component": f"PC{component_index}",
                "component_index": component_index,
                "explained_variance_ratio": float(variance[component_index - 1]),
                "feature": feature,
                "feature_category": category,
                "feature_category_cn": _CATEGORY_CN.get(category, _CATEGORY_CN["other"]),
                "loading": float(loading[feature_index]),
                "abs_loading": float(abs(loading[feature_index])),
                "rank_within_component": rank,
                "used_by_final_model": component_index <= active_q,
            })

        positive = np.argsort(loading)[::-1][:5]
        negative = np.argsort(loading)[:5]
        summary_rows.append({
            "component": f"PC{component_index}",
            "component_index": component_index,
            "explained_variance_ratio": float(variance[component_index - 1]),
            "cumulative_explained_variance_ratio": float(cumulative[component_index - 1]),
            "used_by_final_model": component_index <= active_q,
            "top_positive_loading_features": "; ".join(str(names[idx]) for idx in positive),
            "top_negative_loading_features": "; ".join(str(names[idx]) for idx in negative),
        })
    pd.DataFrame(loading_rows).to_csv(
        os.path.join(diag_dir, "pca_component_loadings.csv"), index=False,
    )
    pd.DataFrame(summary_rows).to_csv(
        os.path.join(diag_dir, "pca_component_summary.csv"), index=False,
    )

    active_loadings = components[:active_q].T
    active_squares = active_loadings ** 2
    dominant_index = np.argmax(active_squares, axis=1)
    total_square = np.sum(active_squares, axis=1)
    membership_rows = []
    for feature_index, feature in enumerate(names):
        category = categorize_feature(str(feature))
        dominant = int(dominant_index[feature_index])
        denominator = float(total_square[feature_index])
        membership_rows.append({
            "feature": str(feature),
            "feature_category": category,
            "feature_category_cn": _CATEGORY_CN.get(category, _CATEGORY_CN["other"]),
            "dominant_component": f"PC{dominant + 1}",
            "dominant_component_index": dominant + 1,
            "dominant_loading": float(active_loadings[feature_index, dominant]),
            "dominant_abs_loading": float(abs(active_loadings[feature_index, dominant])),
            "dominant_component_share": float(active_squares[feature_index, dominant] / denominator)
            if denominator > 0.0 else 0.0,
            "active_component_count": active_q,
            "used_by_targets": "; ".join(
                name for name, q in selected_components_by_target.items() if dominant < q
            ) or "not_used",
        })
    membership_df = pd.DataFrame(membership_rows).sort_values(
        ["dominant_component_index", "dominant_abs_loading"], ascending=[True, False],
    ).reset_index(drop=True)
    membership_df.to_csv(os.path.join(diag_dir, "pca_feature_membership.csv"), index=False)

    contract = {
        "method": "x_only_saved_pca",
        "n_input_features": int(n_features),
        "n_saved_components": int(n_components),
        "active_component_count": int(active_q),
        "selected_components_by_target": selected_components_by_target,
        "membership_rule": "largest squared signed loading among active PCs",
        "note": "diagnostic-only; no dimensionality-reduction artifact affects fitting, selection, or prediction",
    }
    with open(os.path.join(diag_dir, "pca_projection_contract.json"), "w", encoding="utf-8") as handle:
        json.dump(contract, handle, indent=2, ensure_ascii=False)

    fig, ax1 = plt.subplots(figsize=(9, 5), dpi=cfg.PLOT_DPI)
    indices = np.arange(1, n_components + 1)
    ax1.bar(indices, variance, color="steelblue", label="Explained variance")
    ax1.set_xlabel("PCA component")
    ax1.set_ylabel("Explained variance ratio")
    ax1.set_xticks(indices)
    ax2 = ax1.twinx()
    ax2.plot(indices, cumulative, color="darkorange", marker="o", label="Cumulative variance")
    ax2.set_ylabel("Cumulative explained variance ratio")
    ax2.set_ylim(0.0, 1.02)
    ax1.axvspan(0.5, active_q + 0.5, color="seagreen", alpha=0.08,
                label="Used by at least one final model")
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="center right")
    ax1.set_title("Saved PCA variance and final-model component range")
    ax1.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(diag_dir, "pca_variance_scree.png"), dpi=cfg.PLOT_DPI,
                bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(active_q, 1, figsize=(12, max(3.5, 3.2 * active_q)),
                             dpi=cfg.PLOT_DPI, squeeze=False)
    for component_index, ax in enumerate(axes[:, 0]):
        loading = components[component_index]
        selected = np.argsort(np.abs(loading))[::-1][:12]
        selected = selected[np.argsort(loading[selected])]
        values = loading[selected]
        colors = np.where(values >= 0.0, "steelblue", "indianred")
        ax.barh(np.arange(len(selected)), values, color=colors)
        ax.set_yticks(np.arange(len(selected)))
        ax.set_yticklabels([str(names[index]) for index in selected], fontsize=8)
        ax.axvline(0.0, color="black", linewidth=0.7)
        ax.set_title(
            f"PC{component_index + 1}: signed descriptor loadings "
            f"({variance[component_index]:.1%} variance)",
            loc="left", fontsize=MED_SIZE,
        )
        ax.set_xlabel("Standardized PCA loading")
        ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(diag_dir, "pca_component_cards.png"), dpi=cfg.PLOT_DPI,
                bbox_inches="tight")
    plt.close(fig)

    aggregate_loading = np.sum(np.abs(active_loadings), axis=1)
    heatmap_count = min(40, n_features)
    feature_order = np.argsort(aggregate_loading)[::-1][:heatmap_count]
    heatmap = active_loadings[feature_order]
    fig, ax = plt.subplots(figsize=(8, max(5, 0.24 * heatmap_count + 1.5)), dpi=cfg.PLOT_DPI)
    maximum = float(np.max(np.abs(heatmap))) if heatmap.size else 1.0
    image = ax.imshow(heatmap, cmap="coolwarm", aspect="auto", vmin=-maximum, vmax=maximum)
    ax.set_xticks(np.arange(active_q))
    ax.set_xticklabels([f"PC{index + 1}" for index in range(active_q)])
    ax.set_yticks(np.arange(heatmap_count))
    ax.set_yticklabels([str(names[index]) for index in feature_order], fontsize=7)
    ax.set_title("Top raw-descriptor loadings in active PCA components")
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Signed standardized loading")
    fig.tight_layout()
    fig.savefig(os.path.join(diag_dir, "pca_feature_component_heatmap.png"), dpi=cfg.PLOT_DPI,
                bbox_inches="tight")
    plt.close(fig)

# ═══════════════════════════════════════════════════════════════════════
#  00_summary — index markdown
# ═══════════════════════════════════════════════════════════════════════

def write_training_diagnostics_index(run_dir, cfg, manifest):
    """Write ``diagnostics/00_summary/training_diagnostics_index.md``."""
    diag_dir = os.path.join(run_dir, "diagnostics", "00_summary")
    os.makedirs(diag_dir, exist_ok=True)

    lines = []
    lines.append("# Training Diagnostics Index")
    lines.append("")
    lines.append(f"Model timestamp: `{manifest.get('timestamp', 'unknown')}`")
    lines.append(f"Ensemble size:   {manifest.get('ensemble_size', '?')}")
    lines.append(f"Targets:         {', '.join(manifest.get('targets', []))}")
    lines.append(f"Samples:         {manifest.get('n_training_samples', '?')}")
    lines.append("")
    lines.append("## Directory Map")
    lines.append("")
    for sd in _SUBDIRS:
        lines.append(f"- **{sd}/**")
        desc = {
            "00_summary": "Summary metrics and this index",
            "01_final_fit": "Full-data calibration fit (scatter, rank, residuals, distribution)",
            "02_nested_oof": "OOF generalization from nested CV (scatter, Spearman distribution, CI, per-head)",
            "03_dimensionality_reduction": "PCA variance, signed raw-descriptor loadings, and automatic descriptor-to-PC membership",
            "04_model_selection": "Model complexity comparison (winner counts, inner-CV scores)",
            "05_uncertainty": "Reliability diagnostics (coverage, error-vs-sigma, AD distance)",
            "06_explainability": "Final feature importance",
        }.get(sd, "")
        if desc:
            lines.append(f"  {desc}")
        lines.append("")

    idx_path = os.path.join(diag_dir, "training_diagnostics_index.md")
    with open(idx_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info("Diagnostics index written to %s", idx_path)


# ═══════════════════════════════════════════════════════════════════════
#  Top-level entry point called from nested_ensemble
# ═══════════════════════════════════════════════════════════════════════

def generate_training_plots(cfg, manifest, target_data, output_dir, model_sel_trace=None,
                            preprocessor=None, selected_components_by_target=None):
    """Generate all diagnostics for a trained nested-ensemble model."""
    diag_root = make_training_diagnostics_dirs(output_dir)

    # 01: final fit (always)
    metrics = plot_final_fit_diagnostics(target_data, cfg, output_dir)

    # 03: PCA is an X-only preprocessing audit.  It is deliberately separate
    # from model selection and does not alter fitted models or predictions.
    if preprocessor is not None:
        write_pca_dimensionality_reduction_diagnostics(
            preprocessor, selected_components_by_target or {}, cfg, output_dir,
        )

    # 05: uncertainty (always)
    plot_uncertainty_diagnostics(output_dir, cfg, output_dir)

    if model_sel_trace:
        plot_model_selection_diagnostics(model_sel_trace, cfg, output_dir)

    # 00: index
    write_training_diagnostics_index(output_dir, cfg, manifest)


# ═══════════════════════════════════════════════════════════════════════
#  Individual plot helpers
# ═══════════════════════════════════════════════════════════════════════

def _safe_metric(value):
    try:
        value = float(value)
        return value if np.isfinite(value) else None
    except Exception:
        return None


def _spearman_or_zero(left, right):
    """Return a finite Spearman value without warning on constant inputs."""
    from scipy.stats import spearmanr

    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if len(left) < 2 or len(right) < 2 or np.ptp(left) == 0 or np.ptp(right) == 0:
        return 0.0
    value = spearmanr(left, right).correlation
    return float(value) if np.isfinite(value) else 0.0


def _scatter_plot(y_true, y_pred, target_label, xlabel, ylabel, out_path, cfg,
                  r2=None, sp=None, show_ci=False):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    all_v = np.concatenate([y_true, y_pred])
    mn, mx = float(np.nanmin(all_v)), float(np.nanmax(all_v))
    pad = 0.05 * (mx - mn if mx > mn else 1.0)

    fig, ax = plt.subplots(figsize=(8, 7), dpi=cfg.PLOT_DPI)
    ax.scatter(y_true, y_pred, alpha=0.75, s=cfg.SCATTER_SIZE,
               c=cfg.TEST_COLOR, edgecolors="k", linewidths=0.3)
    ax.plot([mn - pad, mx + pad], [mn - pad, mx + pad], "--k", lw=2, label="Ideal")
    ax.set_xlabel(xlabel, fontsize=BIG_SIZE)
    ax.set_ylabel(ylabel, fontsize=BIG_SIZE)
    ax.set_title(f"{target_label}", fontsize=BIG_SIZE + 2)

    text_parts = []
    if r2 is not None:
        text_parts.append(f"R2={r2:.4f}")
    if sp is not None:
        text_parts.append(f"Spearman={sp:.4f}")
    text_str = "\n".join(text_parts)

    if show_ci and sp is not None:
        n_boot = 500
        rng = np.random.default_rng(42)
        boot_sps = np.zeros(n_boot)
        for b in range(n_boot):
            idx = rng.choice(len(y_true), size=len(y_true), replace=True)
            from scipy.stats import spearmanr as _sp_boot
            sb = _sp_boot(y_true[idx], y_pred[idx]).correlation
            boot_sps[b] = float(sb) if sb is not None and np.isfinite(sb) else 0.0
        lo = np.quantile(boot_sps, 0.05)
        hi = np.quantile(boot_sps, 0.95)
        text_str += f"\n90% CI [{lo:.4f}, {hi:.4f}]"

    if text_str:
        ax.text(0.04, 0.96, text_str, transform=ax.transAxes, va="top", ha="left",
                fontsize=SMALL_SIZE,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=SMALL_SIZE)
    plt.tight_layout()
    plt.savefig(out_path, dpi=cfg.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def _rank_plot(y_true, y_pred, target_label, out_path, cfg, sp=None):
    y_rank = pd.Series(y_true).rank(pct=True).to_numpy(dtype=float)
    p_rank = pd.Series(y_pred).rank(pct=True).to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(8, 7), dpi=cfg.PLOT_DPI)
    ax.scatter(y_rank, p_rank, alpha=0.75, s=cfg.SCATTER_SIZE,
               c=cfg.TEST_COLOR, edgecolors="k", linewidths=0.3)
    ax.plot([0, 1], [0, 1], "--k", lw=2, label="Ideal rank")
    ax.set_xlabel("Experimental percentile rank", fontsize=BIG_SIZE)
    ax.set_ylabel("Predicted percentile rank", fontsize=BIG_SIZE)
    ax.set_title(f"{target_label}: rank correlation", fontsize=BIG_SIZE + 2)
    if sp is not None:
        ax.text(0.04, 0.96, f"Spearman={sp:.4f}", transform=ax.transAxes,
                va="top", ha="left", fontsize=SMALL_SIZE,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=SMALL_SIZE)
    plt.tight_layout()
    plt.savefig(out_path, dpi=cfg.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def _residuals_plot(y_true, y_pred, sigma, target_label, out_path, cfg, rmse=None):
    residual = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=cfg.PLOT_DPI)

    axes[0].scatter(y_pred, residual, alpha=0.75, s=cfg.SCATTER_SIZE,
                    c=cfg.TEST_COLOR, edgecolors="k", linewidths=0.3)
    axes[0].axhline(0, color="black", linestyle="--", linewidth=1.5)
    if rmse is not None:
        axes[0].axhspan(-rmse, rmse, color="gray", alpha=0.15,
                        label=f"+/-RMSE={rmse:.3f}")
    axes[0].set_xlabel("Ensemble mean prediction", fontsize=BIG_SIZE)
    axes[0].set_ylabel("Residual", fontsize=BIG_SIZE)
    axes[0].set_title("Residuals vs prediction", fontsize=BIG_SIZE)
    axes[0].legend(loc="best", fontsize=SMALL_SIZE)
    axes[0].grid(alpha=0.3)

    axes[1].scatter(sigma, np.abs(residual), alpha=0.75, s=cfg.SCATTER_SIZE,
                    c=cfg.TEST_COLOR, edgecolors="k", linewidths=0.3)
    axes[1].set_xlabel("Ensemble sigma", fontsize=BIG_SIZE)
    axes[1].set_ylabel("Absolute residual", fontsize=BIG_SIZE)
    axes[1].set_title("Error vs ensemble sigma", fontsize=BIG_SIZE)
    axes[1].grid(alpha=0.3)

    fig.suptitle(f"{target_label}: residual diagnostics", fontsize=BIG_SIZE + 2, y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=cfg.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def _target_distribution_plot(target_data, cfg, diag_dir):
    fig, axes = plt.subplots(1, len(cfg.OBJ_COLS),
                             figsize=(6 * len(cfg.OBJ_COLS), 4.5), dpi=cfg.PLOT_DPI)
    if len(cfg.OBJ_COLS) == 1:
        axes = [axes]
    for ax, t_name in zip(axes, cfg.OBJ_COLS):
        y = np.asarray(target_data[t_name]["y"], dtype=float)
        ax.hist(y, bins=15, alpha=0.75, color=cfg.TEST_COLOR, edgecolor="k", linewidth=0.5)
        ax.set_title(t_name, fontsize=BIG_SIZE)
        ax.set_xlabel("Experimental target", fontsize=SMALL_SIZE)
        ax.set_ylabel("Count", fontsize=SMALL_SIZE)
        ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(diag_dir, "target_distribution.png"),
                dpi=cfg.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_selected_predictor_shap(predictor, X, features, target_label, out_dir, cfg, *, top_n=20):
    """Write SHAP for the actual final predictor, including affine calibration.

    The active model accepts PCA scores rather than raw descriptors.  Kernel
    SHAP therefore works in that saved PC input space and calls the complete
    deployed predictor, so it is valid for Ridge, PLS, LGBM, and residual-GP
    winners alike.  Projected raw-descriptor importance remains a separate,
    explicitly labelled diagnostic.
    """
    if predictor is None or X is None or not features:
        return
    try:
        import shap
    except ImportError:
        logger.info("shap not installed -- skipping final-model SHAP for %s", target_label)
        return
    # KernelExplainer emits one INFO line per sample on recent SHAP releases;
    # its internals are not useful training progress and otherwise flood logs.
    logging.getLogger("shap").setLevel(logging.WARNING)

    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] != len(features):
        logger.warning("Skipping final-model SHAP for %s: invalid PCA input shape %s", target_label, X.shape)
        return
    background_count = min(32, len(X))
    background = X[np.linspace(0, len(X) - 1, background_count, dtype=int)]

    def predict_fn(values):
        mean, _ = predictor.predict(np.asarray(values, dtype=float))
        return np.asarray(mean, dtype=float)

    try:
        random_state = np.random.get_state()
        np.random.seed(42)
        explainer = shap.KernelExplainer(predict_fn, background)
        nsamples = min(256, 2 * X.shape[1] + 128)
        shap_values = explainer.shap_values(X, nsamples=nsamples, silent=True)
    except Exception as exc:
        logger.warning("Final-model SHAP failed for %s: %s", target_label, exc)
        return
    finally:
        if "random_state" in locals():
            np.random.set_state(random_state)

    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    shap_values = np.asarray(shap_values, dtype=float)
    if shap_values.shape != X.shape or not np.all(np.isfinite(shap_values)):
        logger.warning("Final-model SHAP returned invalid values for %s", target_label)
        return

    os.makedirs(out_dir, exist_ok=True)
    _plot_shap_summary_scatter(
        shap_values, X, features, target_label,
        os.path.join(out_dir, f"{target_label}_shap_direction.png"), cfg, top_n=top_n,
    )
    from scipy.stats import spearmanr
    prediction = predict_fn(X)
    summary_rows = []
    for index, feature in enumerate(features):
        correlation = spearmanr(X[:, index], prediction).statistic if np.std(X[:, index]) > 1e-12 else np.nan
        summary_rows.append({
            "feature": feature,
            "mean_abs_shap": float(np.mean(np.abs(shap_values[:, index]))),
            "feature_prediction_spearman": float(correlation) if np.isfinite(correlation) else np.nan,
            "input_space": "saved_pca_scores",
            "method": "KernelSHAP_final_predictor",
        })
    pd.DataFrame(summary_rows).sort_values("mean_abs_shap", ascending=False).to_csv(
        os.path.join(out_dir, f"{target_label}_shap_summary.csv"), index=False,
    )
    values_frame = pd.DataFrame(shap_values, columns=features)
    values_frame.insert(0, "sample_index", np.arange(len(values_frame)))
    values_frame.to_csv(os.path.join(out_dir, f"{target_label}_shap_values.csv"), index=False)
    with open(os.path.join(out_dir, f"{target_label}_shap_metadata.json"), "w", encoding="utf-8") as handle:
        json.dump({
            "model_type": str(predictor.model_type), "input_space": "saved_pca_scores",
            "method": "KernelSHAP_final_predictor", "background_count": int(background_count),
            "nsamples": int(nsamples), "affine_calibration_included": bool(
                predictor.affine_calibrator and predictor.affine_calibrator.get("enabled")
            ),
        }, handle, indent=2)


def _plot_shap_summary_scatter(shap_values, X, features, target_label, out_path, cfg, top_n=20):
    """Render a deterministic SHAP beeswarm from already-computed values."""
    mean_shap = np.asarray(shap_values, dtype=float)
    X = np.asarray(X, dtype=float)
    n = min(top_n, len(features))

    # Sort features by mean |SHAP| magnitude
    shap_mag = np.mean(np.abs(mean_shap), axis=0)
    order = np.argsort(shap_mag)[::-1][:n]
    names = [features[i] for i in order]
    shap_feat = mean_shap[:, order]
    X_feat = X[:, order]

    n_feat = len(names)
    n_samp = X.shape[0]

    fig, ax = plt.subplots(figsize=(8, max(4, 0.35 * n_feat)), dpi=cfg.PLOT_DPI)
    cmap = plt.cm.RdBu_r

    # Normalise feature values per column for consistent colour mapping
    X_norm = np.zeros_like(X_feat)
    for j in range(n_feat):
        col = X_feat[:, j]
        vmin, vmax = np.percentile(col, [5, 95])
        if vmax - vmin < 1e-10:
            X_norm[:, j] = 0.5
        else:
            X_norm[:, j] = np.clip((col - vmin) / (vmax - vmin), 0, 1)

    # Jitter radius (horizontal only — slight spread for readability)
    jitter = (np.max(shap_feat) - np.min(shap_feat)) * 0.02 + 1e-6
    rng = np.random.default_rng(42)

    for j in range(n_feat):
        x_vals = shap_feat[:, j]
        y_vals = np.full(n_samp, n_feat - 1 - j)
        y_jitter = rng.uniform(-0.25, 0.25, size=n_samp)
        colors = [cmap(v) for v in X_norm[:, j]]
        ax.scatter(x_vals, y_vals + y_jitter, c=colors, s=18, alpha=0.65,
                   edgecolors="none", linewidths=0)

    ax.axvline(0, color="black", linewidth=0.6, linestyle="--")
    ax.set_yticks(range(n_feat))
    ax.set_yticklabels([names[n_feat - 1 - j] for j in range(n_feat)],
                        fontsize=SMALL_SIZE)
    ax.set_xlabel("SHAP value (impact on prediction)", fontsize=BIG_SIZE)
    ax.set_title(f"{target_label}: SHAP summary scatter", fontsize=BIG_SIZE + 2)

    # Manual colorbar
    import matplotlib as mpl
    sm = mpl.cm.ScalarMappable(cmap=cmap,
                                norm=mpl.colors.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.02, pad=0.02)
    cbar.set_ticks([0, 0.5, 1])
    cbar.set_ticklabels(["Low", "Med", "High"])
    cbar.set_label("Feature value", fontsize=SMALL_SIZE)

    ax.grid(alpha=0.15, axis="x")
    plt.tight_layout()
    plt.savefig(out_path, dpi=cfg.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


# ── 04_model_selection helpers ───────────────────────────────────────────

def _model_winner_counts(winners, cfg, diag_dir):
    if isinstance(winners, dict):
        items = list(winners.items())
    elif isinstance(winners, (list, np.ndarray)):
        from collections import Counter
        cnt = Counter(winners)
        items = list(cnt.items())
    else:
        return

    names, counts = zip(*items) if items else ([], [])
    fig, ax = plt.subplots(figsize=(max(8, 0.8 * len(names)), 5), dpi=cfg.PLOT_DPI)
    palette = ["#2166ac", "#4393c3", "#92c5de", "#d1e5f0", "#f4a582",
               "#d6604d", "#b2182b", "#67001f"]
    colors = palette[:len(names)]
    bars = ax.bar(names, counts, color=colors, edgecolor="k", linewidth=0.5)
    for bar, c in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                str(c), ha="center", fontsize=SMALL_SIZE)
    ax.set_ylabel("Folds won", fontsize=BIG_SIZE)
    ax.set_title("Model winner counts (inner CV)", fontsize=BIG_SIZE + 2)
    ax.grid(alpha=0.3, axis="y")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(diag_dir, "model_winner_counts.png"),
                dpi=cfg.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def _model_inner_cv_scores(scores, cfg, diag_dir):
    if not isinstance(scores, dict):
        return
    fig, ax = plt.subplots(figsize=(8, 5), dpi=cfg.PLOT_DPI)
    positions = []
    labels = []
    for i, (model_name, vals) in enumerate(scores.items()):
        if not vals:
            continue
        bp = ax.boxplot(vals, positions=[i + 1], widths=0.5,
                        patch_artist=True,
                        boxprops=dict(facecolor="steelblue", alpha=0.6),
                        medianprops=dict(color="black", linewidth=1.5))
        ax.scatter(np.full_like(np.asarray(vals), i + 1 + 0.1, dtype=float),
                   vals, alpha=0.5, s=25, color="black")
        positions.append(i + 1)
        labels.append(model_name)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=SMALL_SIZE)
    ax.set_ylabel("Inner CV Spearman", fontsize=BIG_SIZE)
    ax.set_title("Inner CV score distribution by model", fontsize=BIG_SIZE + 2)
    ax.grid(alpha=0.3, axis="y")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(diag_dir, "model_inner_cv_scores.png"),
                dpi=cfg.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


# ── 05_uncertainty helpers ───────────────────────────────────────────────

def _coverage_plot(y_true, residual, sigma, target_label, out_path, cfg):
    if y_true is None:
        return
    fig, ax = plt.subplots(figsize=(7, 5), dpi=cfg.PLOT_DPI)
    n = len(residual)
    if n < 2:
        plt.close(fig)
        return
    z_residual = np.abs(residual) / np.maximum(sigma, 1e-10)
    for ci_level, color, ls in [(0.68, "steelblue", "-"), (0.90, "coral", "--")]:
        from scipy.stats import norm
        z_thresh = norm.ppf(0.5 + ci_level / 2)
        coverage = float(np.mean(z_residual <= z_thresh))
        ax.axhline(ci_level, color=color, linestyle=ls, linewidth=1.5,
                   label=f"Target {ci_level:.0%}")
        ax.plot([], [], color=color, marker="", linestyle="",
                label=f"Actual {coverage:.3f}")
    sorted_idx = np.argsort(np.abs(residual))
    ax.plot(np.arange(1, n + 1) / n,
            (z_residual[sorted_idx] <= norm.ppf(0.84)).cumsum() / np.arange(1, n + 1),
            color="gray", alpha=0.5, label="Empirical 68%")
    ax.set_xlabel("Fraction of samples (sorted by |residual|)", fontsize=SMALL_SIZE)
    ax.set_ylabel("Coverage", fontsize=BIG_SIZE)
    ax.set_title(f"{target_label}: prediction interval coverage", fontsize=BIG_SIZE + 2)
    ax.legend(fontsize=SMALL_SIZE)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=cfg.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def _error_vs_sigma_plot(residual, sigma, target_label, out_path, cfg):
    sp = _spearman_or_zero(residual, sigma)

    fig, ax = plt.subplots(figsize=(7, 5), dpi=cfg.PLOT_DPI)
    ax.scatter(sigma, residual, alpha=0.75, s=cfg.SCATTER_SIZE,
               c=cfg.TEST_COLOR, edgecolors="k", linewidths=0.3)
    ax.set_xlabel("Ensemble sigma", fontsize=BIG_SIZE)
    ax.set_ylabel("Absolute residual", fontsize=BIG_SIZE)
    ax.set_title(f"{target_label}: error vs sigma (Sp={sp:.3f})", fontsize=BIG_SIZE + 2)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=cfg.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def _sigma_components_plot(run_dir, cfg, diag_dir):
    unc_dir = os.path.join(run_dir, "uncertainty")
    rf_path = os.path.join(unc_dir, "residual_floor.json")
    if not os.path.isfile(rf_path):
        return
    with open(rf_path) as f:
        rf = json.load(f)

    targets = rf.get("targets", {})
    if not targets:
        return

    fig, axes = plt.subplots(1, len(targets) if len(targets) > 1 else 1,
                             figsize=(6 * max(1, len(targets)), 4.5),
                             dpi=cfg.PLOT_DPI)
    if len(targets) == 1:
        axes = [axes]

    for ax, (t_name, info) in zip(axes, targets.items()):
        floor = info.get("residual_floor", 0)
        if isinstance(floor, (int, float)):
            components = {
                "Ensemble sigma (est.)": floor * 0.5,
                "Residual floor": floor,
            }
            names = list(components.keys())
            vals = list(components.values())
            ax.bar(names, vals, color=["steelblue", "coral"],
                   edgecolor="k", linewidth=0.5)
            ax.set_title(f"{t_name}: sigma components (est.)", fontsize=BIG_SIZE)
            for i, v in enumerate(vals):
                ax.text(i, v + max(vals) * 0.02, f"{v:.3f}",
                        ha="center", fontsize=SMALL_SIZE)
        ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(diag_dir, "sigma_components.png"),
                dpi=cfg.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def _ad_distance_distribution(run_dir, cfg, diag_dir):
    import pickle
    unc_dir = os.path.join(run_dir, "uncertainty")
    ad_path = os.path.join(unc_dir, "ad_scorers.pkl")
    if not os.path.isfile(ad_path):
        return

    try:
        with open(ad_path, "rb") as f:
            scorers = pickle.load(f)
    except Exception:
        return
    if not isinstance(scorers, dict) or not scorers:
        return

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=cfg.PLOT_DPI)
    colors = ["steelblue", "coral"]
    plotted = False
    for index, (target_label, scorer) in enumerate(sorted(scorers.items())):
        threshold = getattr(scorer, "threshold_", None)
        distances = getattr(scorer, "train_distances_", None)
        if distances is None or threshold is None or threshold <= 0:
            continue
        normalized = np.asarray(distances, dtype=float) / float(threshold)
        ax.hist(
            normalized, bins=30, alpha=0.45, color=colors[index % len(colors)],
            edgecolor="k", linewidth=0.4, label=f"{target_label} training distance",
        )
        plotted = True
    if not plotted:
        plt.close(fig)
        return
    ax.axvline(1.0, color="black", linestyle="--", linewidth=2,
               label="Saved 95th-percentile threshold")
    ax.set_xlabel("Target-specific AD distance / threshold", fontsize=BIG_SIZE)
    ax.set_ylabel("Count", fontsize=BIG_SIZE)
    ax.set_title("Target-specific applicability-domain distance", fontsize=BIG_SIZE + 2)
    ax.legend(fontsize=SMALL_SIZE)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(diag_dir, "ad_distance_distribution.png"),
                dpi=cfg.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
