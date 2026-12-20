# -*- coding: utf-8 -*-
"""Numerically safe absolute Pearson correlation for fold preprocessing."""

import numpy as np


def _safe_abs_corrcoef(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("X must be a 2D array")
    n_rows, n_cols = arr.shape
    if n_cols == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if n_rows < 2:
        return np.eye(n_cols, dtype=np.float64)

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    centered = arr - arr.mean(axis=0, keepdims=True)
    ss = np.sum(centered * centered, axis=0)
    valid = ss > 1e-24
    normed = np.zeros_like(centered, dtype=np.float64)
    if np.any(valid):
        normed[:, valid] = centered[:, valid] / np.sqrt(ss[valid])
    corr = np.abs(normed.T @ normed)
    corr[~np.isfinite(corr)] = 0.0
    np.fill_diagonal(corr, 1.0)
    return corr
