"""Fold-local, target-independent preprocessing for the active PCA workflow."""

from typing import Dict, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer

from pool_bo.core.metrics import _safe_abs_corrcoef


def apply_fold_pre_filter(
    X_train_df: pd.DataFrame,
    missing_thresh: float = 0.20,
    var_thresh: float = 1e-6,
    corr_thresh: float = 0.90,
    return_state: bool = False,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, Dict]]:
    """Fit missing-value, variance, and correlation filters on one train fold."""
    missing_frac = X_train_df.isna().mean()
    keep_cols = missing_frac[missing_frac <= missing_thresh].index.tolist()
    X = X_train_df[keep_cols].copy()

    imputer = SimpleImputer(strategy="median")
    X_vals = imputer.fit_transform(X)
    X = pd.DataFrame(X_vals, columns=X.columns, index=X.index)

    var_sel = VarianceThreshold(threshold=var_thresh)
    X_vals = var_sel.fit_transform(X)
    kept_cols = [column for column, keep in zip(X.columns, var_sel.get_support()) if keep]
    X = pd.DataFrame(X_vals, columns=kept_cols, index=X.index)

    if corr_thresh > 0 and X.shape[1] > 1:
        values = X.values
        variance_order = np.argsort(-np.var(values, axis=0))
        correlation = _safe_abs_corrcoef(values)
        np.fill_diagonal(correlation, 0.0)
        kept_indices = []
        for index in variance_order:
            if not kept_indices or np.all(correlation[index, kept_indices] <= corr_thresh):
                kept_indices.append(index)
        X = X.iloc[:, sorted(kept_indices)]

    if return_state:
        return X, {
            "keep_cols": keep_cols,
            "imputer": imputer,
            "var_selector": var_sel,
            "final_names": list(X.columns),
        }
    return X


def transform_with_state(X_df: pd.DataFrame, state: Dict) -> pd.DataFrame:
    """Apply a preprocessing state fitted on the corresponding train fold."""
    X = X_df.reindex(columns=state["keep_cols"])
    values = state["imputer"].transform(X)
    X = pd.DataFrame(values, columns=state["keep_cols"], index=X.index)
    final_names = state["final_names"]
    return X[final_names]
