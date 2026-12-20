# -*- coding: utf-8 -*-
"""
Visualization: calibration scatter plots.
"""

import logging
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..config import Config

logger = logging.getLogger(__name__)


def plot_calibration_scatter(xtb_raw, xtb_cal, dft_true, label: str,
                              metrics: dict, save_path: str, cfg: Config):
    xtb_raw = np.asarray(xtb_raw, dtype=float)
    xtb_cal = np.asarray(xtb_cal, dtype=float)
    dft_true = np.asarray(dft_true, dtype=float)
    if len(dft_true) < 3:
        logger.warning("Calibration plot skipped for %s (n=%d < 3)", label, len(dft_true))
        return

    fig, ax = plt.subplots(figsize=(10, 8), dpi=cfg.PLOT_DPI)
    ax.scatter(dft_true, xtb_raw, alpha=0.55, c="lightgray",
               s=cfg.SCATTER_SIZE, label="Before calibration (raw xTB)",
               edgecolors="silver", linewidths=0.4)
    ax.scatter(dft_true, xtb_cal, alpha=cfg.TEST_ALPHA, c=cfg.TEST_COLOR,
               s=cfg.SCATTER_SIZE, label="After calibration (a*x+b)",
               edgecolors='k', linewidths=0.4)
    all_v = np.concatenate([dft_true, xtb_raw, xtb_cal])
    mn, mx = float(all_v.min()), float(all_v.max())
    pad = 0.05 * (mx - mn if mx > mn else 1.0)
    ax.plot([mn - pad, mx + pad], [mn - pad, mx + pad], "--k", lw=3, label="Ideal (y=x)")
    ax.set_xlabel(f"DFT reference ({label})", fontsize=14)
    ax.set_ylabel(f"xTB predicted ({label})", fontsize=14)
    ax.legend(fontsize=11, loc="best")
    r_val = float(metrics.get("r", 0.0))
    r2_cv = float(metrics.get("r2_cv", 0.0))
    ax.text(0.95, 0.05,
            f"r = {r_val:.4f}\nR2(LOO-CV) = {r2_cv:.4f}",
            transform=ax.transAxes, fontsize=14, ha="right", va="bottom",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
    ax.set_title(f"xTB-DFT Calibration: {label}", fontsize=16)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=cfg.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)

    res_cal = xtb_cal - dft_true
    res_raw = xtb_raw - dft_true
    rmse_cal = float(np.sqrt(np.mean(res_cal ** 2)))
    rmse_raw = float(np.sqrt(np.mean(res_raw ** 2)))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=cfg.PLOT_DPI)

    ax = axes[0]
    ax.scatter(xtb_raw, res_raw, alpha=0.55, c="lightgray",
               s=cfg.SCATTER_SIZE, label=f"Before (RMSE={rmse_raw:.3f})",
               edgecolors="silver", linewidths=0.3)
    ax.scatter(xtb_cal, res_cal, alpha=cfg.TEST_ALPHA, c=cfg.TEST_COLOR,
               s=cfg.SCATTER_SIZE, label=f"After (RMSE={rmse_cal:.3f})",
               edgecolors='k', linewidths=0.3)
    ax.axhline(0, color='black', linestyle='--', linewidth=2)
    ax.axhspan(-rmse_cal, rmse_cal, color=cfg.TEST_COLOR, alpha=0.12,
               label=f"+/-RMSE_after={rmse_cal:.3f}")
    ax.set_xlabel("Predicted (xTB)", fontsize=14)
    ax.set_ylabel("Residual (xTB - DFT)", fontsize=14)
    ax.set_title(f"{label}: Residuals vs Predicted", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.hist(res_raw, bins=12, alpha=0.5, color="lightgray",
            label="Before", density=True, edgecolor='k', linewidth=0.5)
    ax.hist(res_cal, bins=12, alpha=0.7, color=cfg.TEST_COLOR,
            label="After", density=True, edgecolor='k', linewidth=0.5)
    try:
        from scipy.stats import gaussian_kde
        for res, color, ls in [(res_raw, "gray", '--'), (res_cal, cfg.TEST_COLOR, '-')]:
            if len(res) > 3 and np.std(res) > 1e-12:
                kde = gaussian_kde(res)
                x_r = np.linspace(float(res.min()), float(res.max()), 200)
                ax.plot(x_r, kde(x_r), color=color, lw=2, linestyle=ls)
    except Exception:
        pass
    ax.axvline(0, color='black', linestyle='--', linewidth=2)
    ax.set_xlabel("Residual (xTB - DFT)", fontsize=14)
    ax.set_ylabel("Density", fontsize=14)
    ax.set_title(f"{label}: Residual Distribution", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)

    fig.suptitle(f"xTB-DFT Calibration: {label} - Residual Analysis",
                 fontsize=16, y=1.02)
    plt.tight_layout()
    base, ext = os.path.splitext(save_path)
    plt.savefig(f"{base}_residuals{ext}", dpi=cfg.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Calibration plot saved to %s (+ residuals)", save_path)
