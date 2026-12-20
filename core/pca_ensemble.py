# -*- coding: utf-8 -*-
"""Fold-wise selection of PCA dimensions and regression models.

The deployed feature space is descriptor-only.  Functional-head labels are
used upstream to calculate chemically meaningful descriptors, but are never
joined as predictors and never used to define validation folds.  Both targets use the same repeated outer folds.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import time
from copy import copy
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import dataclass, field
from threading import RLock
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import ElasticNetCV, Ridge, RidgeCV
from sklearn.metrics import mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from ..paths import NATIVE_QUANTUM
from .nested_training import apply_fold_pre_filter, transform_with_state
from .prediction_diversity import audit_prediction_diversity

logger = logging.getLogger(__name__)


class DeploymentQualityGateError(RuntimeError):
    """A fail-closed deployment gate carrying its candidate evidence."""

    def __init__(self, message: str, *, summary: pd.DataFrame, thresholds: dict[str, float]):
        super().__init__(message)
        self.summary = summary.copy()
        self.thresholds = dict(thresholds)


OOF_ESTIMAND = "nested_repeated_kfold_selection_given_bridge_labels"
ACTIVE_FEATURE_CONTRACT = "nested_kfold_scalar_descriptors_q20_v19"
SCALAR_FEATURE_CONTRACT = "nested_kfold_scalar_descriptors_q32_v18"
DATASET_FEATURE_CONTRACT = "fixed_kfold_crossfit_fold_target_scaled_lgbm_training_diversity_oof_fit_weighted_mordred_recomputed_q32_v17"
SUPPORTED_FEATURE_CONTRACTS = (
    (ACTIVE_FEATURE_CONTRACT, SCALAR_FEATURE_CONTRACT) if NATIVE_QUANTUM
    else (ACTIVE_FEATURE_CONTRACT, SCALAR_FEATURE_CONTRACT, DATASET_FEATURE_CONTRACT)
)
MODEL_ORDER = (
    "ridge", "pls_ridge", "lgbm", "lgbm_ridge_blend",
    "ridge_residual_gp", "ridge_residual_gp_ensemble",
)
MODEL_LABELS = {
    "ridge": "PCA-Ridge",
    "pls_ridge": "PCA-PLS-Ridge",
    "lgbm": "PCA-LGBM committee",
    "lgbm_ridge_blend": "PCA-LGBM/Ridge fixed blend",
    "ridge_residual_gp": "PCA-Ridge+ResidualMaternGP",
    "ridge_residual_gp_ensemble": "PCA-Ridge+ResidualMaternGP committee",
}
LGBM_COMMITTEE_PARAMS = {
    "n_estimators": 60,
    "max_depth": 2,
    "num_leaves": 4,
    "min_child_samples": 20,
    "subsample": 0.60,
    # LightGBM ignores ``subsample`` unless bagging is explicitly enabled.
    # One row sample per boosting round makes fixed-seed committee members
    # genuinely different without increasing tree depth or capacity.
    "subsample_freq": 1,
    "colsample_bytree": 0.60,
    "reg_alpha": 0.5,
    "reg_lambda": 0.5,
    "verbosity": -1,
}


@dataclass
class TrainingTargetStandardizer:
    """Serializable training-only target transform with unit-safe inversion.

    The interface is intentionally model-agnostic: callers fit it on exactly
    their training labels, transform labels for fitting, then restore both a
    predicted mean and its same-unit standard deviation together.  The default
    state is identity, so models that do not opt in preserve their historical
    input/output contract.
    """

    mean_: float = 0.0
    scale_: float = 1.0
    fitted_: bool = False

    def fit(self, y: np.ndarray, sample_weight=None) -> "TrainingTargetStandardizer":
        values = np.asarray(y, dtype=float).ravel()
        if values.size < 2 or not np.isfinite(values).all():
            raise ValueError("Target standardization requires at least two finite labels")
        if sample_weight is None:
            mean = float(np.mean(values))
            variance = float(np.mean((values - mean) ** 2))
        else:
            weights = np.asarray(sample_weight, dtype=float).ravel()
            if weights.shape != values.shape or not np.isfinite(weights).all() or (weights <= 0.0).any():
                raise ValueError("sample_weight must be finite, positive, and aligned with target labels")
            mean = float(np.average(values, weights=weights))
            variance = float(np.average((values - mean) ** 2, weights=weights))
        self.mean_ = mean
        self.scale_ = max(float(np.sqrt(max(variance, 0.0))), 1e-8)
        self.fitted_ = True
        return self

    def transform(self, y: np.ndarray) -> np.ndarray:
        values = np.asarray(y, dtype=float)
        if not self.fitted_:
            return values
        return (values - self.mean_) / self.scale_

    def inverse_mean_sigma(self, mean: np.ndarray, sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean_values = np.asarray(mean, dtype=float)
        sigma_values = np.asarray(sigma, dtype=float)
        if not self.fitted_:
            return mean_values, sigma_values
        return self.mean_ + self.scale_ * mean_values, self.scale_ * sigma_values


def _make_lgbm_committee_member(*, random_state: int):
    """Create one member of the current fixed PCA-LGBM committee."""
    seed = int(random_state)
    return lgb.LGBMRegressor(
        **LGBM_COMMITTEE_PARAMS,
        random_state=seed,
        bagging_seed=seed + 101,
        feature_fraction_seed=seed + 211,
        n_jobs=1,
    )


class TrainingProgressReporter:
    """Atomically persist low-noise progress for one predictive-model run."""

    def __init__(self, output_dir: str, *, target_total: int):
        self.output_dir = output_dir
        self.target_total = int(target_total)
        self.started_at = time.monotonic()
        self.path = os.path.join(output_dir, "progress.json")
        # Strength and Stability can report independently.  Keep a single
        # atomic writer so their temporary progress files never race.
        self._lock = RLock()

    def _write_payload(self, payload: dict) -> None:
        """Atomically replace progress with bounded 9P/Windows lock tolerance."""
        temp_path = f"{self.path}.{os.getpid()}.tmp"
        with open(temp_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
        for attempt in range(8):
            try:
                os.replace(temp_path, self.path)
                return
            except PermissionError:
                if attempt == 7:
                    raise
                # Windows readers can briefly hold a 9P file handle. Preserve
                # atomic replacement rather than falling back to in-place write.
                time.sleep(0.05 * (attempt + 1))

    def update(self, phase: str, *, target_name: str | None = None,
               target_label: str | None = None, target_index: int | None = None,
               completed: int | None = None, total: int | None = None,
               detail: str | None = None, log: bool = False) -> None:
        with self._lock:
            elapsed = time.monotonic() - self.started_at
            percent = None
            eta = None
            if completed is not None and total is not None and total > 0:
                percent = 100.0 * completed / total
                if completed > 0:
                    eta = elapsed / completed * (total - completed)
            payload = {
                "status": "running",
                "model_ready": False,
                "phase": phase,
                "target": {
                    "name": target_name,
                    "label": target_label,
                    "index": target_index,
                    "total": self.target_total,
                },
                "phase_progress": {
                    "completed": completed,
                    "total": total,
                    "percent": percent,
                    "eta_seconds": eta,
                },
                "elapsed_seconds": elapsed,
                "detail": detail,
                "updated_at_unix": time.time(),
            }
            self._write_payload(payload)
            if log:
                suffix = "" if percent is None else f" {percent:.1f}%"
                eta_text = "" if eta is None else f", ETA {eta / 60:.1f} min"
                logger.info("[progress] %s%s%s%s", phase, suffix, eta_text,
                            "" if detail is None else f"; {detail}")

    def complete(self, *, detail: str | None = None) -> None:
        with self._lock:
            elapsed = time.monotonic() - self.started_at
            payload = {
                "status": "complete",
                "model_ready": True,
                "phase": "complete",
                "target": {"name": None, "label": None, "index": self.target_total,
                           "total": self.target_total},
                "phase_progress": {"completed": 1, "total": 1, "percent": 100.0,
                                   "eta_seconds": 0.0},
                "elapsed_seconds": elapsed,
                "detail": detail,
                "updated_at_unix": time.time(),
            }
            self._write_payload(payload)
            logger.info("[progress] complete; elapsed %.1f min", elapsed / 60)


def _safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 3 or np.ptp(y_true) == 0 or np.ptp(y_pred) == 0:
        return 0.0
    value = spearmanr(y_true, y_pred).correlation
    return float(value) if np.isfinite(value) else 0.0


def _fit_with_optional_weight(model, X, y, sample_weight=None):
    if sample_weight is None:
        return model.fit(X, y)
    try:
        return model.fit(X, y, sample_weight=sample_weight)
    except TypeError:
        return model.fit(X, y)


@dataclass
class PcaInputPreprocessor:
    """X-only filtering, standardization, and PCA shared by both targets."""

    missing_thresh: float
    variance_thresh: float
    correlation_thresh: float
    max_components: int
    filter_state: dict | None = None
    scaler: StandardScaler | None = None
    pca: PCA | None = None
    input_feature_names: list[str] | None = None

    def fit(self, X_raw: pd.DataFrame, _head_onehot: np.ndarray | None = None) -> "PcaInputPreprocessor":
        # Cartesian components of an ionic dipole depend on molecular orientation.
        axes = {f"{prefix}xtb_Dipole_{axis}" for prefix in ("", "SUP_") for axis in "xyz"}
        filtered, self.filter_state = apply_fold_pre_filter(
            X_raw.drop(columns=list(axes), errors="ignore"),
            missing_thresh=self.missing_thresh,
            var_thresh=self.variance_thresh,
            corr_thresh=self.correlation_thresh,
            return_state=True,
        )
        self.input_feature_names = list(filtered.columns)
        self.scaler = StandardScaler()
        scaled = self.scaler.fit_transform(filtered)
        n_components = min(self.max_components, scaled.shape[0] - 1, scaled.shape[1])
        if n_components < 1:
            raise ValueError("Adaptive PCA requires at least two samples and one feature")
        self.pca = PCA(n_components=n_components, random_state=0)
        self.pca.fit(scaled)
        return self

    def transform_scaled(self, X_raw: pd.DataFrame, _head_onehot: np.ndarray | None = None) -> np.ndarray:
        if self.filter_state is None or self.scaler is None:
            raise RuntimeError("PcaInputPreprocessor is not fitted")
        filtered = transform_with_state(X_raw, self.filter_state)
        filtered = filtered.reindex(columns=self.input_feature_names)
        return self.scaler.transform(filtered)

    def transform(self, X_raw: pd.DataFrame, _head_onehot: np.ndarray | None = None) -> np.ndarray:
        if self.pca is None:
            raise RuntimeError("PcaInputPreprocessor is not fitted")
        return self.pca.transform(self.transform_scaled(X_raw))


def make_feature_space_clusters(X_raw: pd.DataFrame, cfg, random_state: int) -> tuple[np.ndarray, dict]:
    """Make validation groups from X alone, with automatic cluster count."""
    prep = PcaInputPreprocessor(
        missing_thresh=cfg.MISSING_THRESH,
        variance_thresh=cfg.LOW_VARIANCE_THRESH,
        correlation_thresh=0.90,
        max_components=min(int(getattr(cfg, "FEATURE_CLUSTER_PCA_COMPONENTS", 12)), len(X_raw) - 1),
    ).fit(X_raw)
    scores = prep.transform(X_raw)
    n_cluster_features = min(scores.shape[1], int(getattr(cfg, "FEATURE_CLUSTER_PCA_COMPONENTS", 12)))
    geometry = scores[:, :max(1, n_cluster_features)]
    minimum = max(2, int(getattr(cfg, "FEATURE_CLUSTER_MIN", 3)))
    maximum = min(int(getattr(cfg, "FEATURE_CLUSTER_MAX", 8)), len(X_raw) // 3)
    candidates = []
    for k in range(minimum, maximum + 1):
        labels = KMeans(n_clusters=k, n_init=20, random_state=random_state).fit_predict(geometry)
        counts = np.bincount(labels)
        if counts.min() < 2:
            continue
        candidates.append((float(silhouette_score(geometry, labels)), k, labels, counts))
    if not candidates:
        raise ValueError("Feature-space clustering could not create at least two non-singleton groups")
    score, k, labels, counts = max(candidates, key=lambda item: (item[0], -item[1]))
    return np.asarray([f"feature_cluster_{item}" for item in labels], dtype=str), {
        "method": "x_only_pca_kmeans_silhouette",
        "candidate_cluster_counts": [int(item[1]) for item in candidates],
        "selected_cluster_count": int(k),
        "selected_silhouette": float(score),
        "cluster_sizes": [int(item) for item in counts],
        "pca_components_for_clustering": int(n_cluster_features),
        "predictor_input": "descriptor_only_no_head_columns",
    }


class PcaPlsRidgeRegressor:
    """A low-rank supervised correction on fold-fitted PCA scores."""

    def __init__(self, n_components: int):
        self.n_components = int(n_components)
        self.pls: PLSRegression | None = None
        self.ridge: RidgeCV | None = None

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight=None):
        n_components = min(self.n_components, X.shape[1], X.shape[0] - 1)
        if n_components < 1:
            raise ValueError("PLS-Ridge needs at least one latent component")
        self.pls = PLSRegression(n_components=n_components, scale=False, max_iter=500)
        if sample_weight is None:
            scores = self.pls.fit_transform(X, y.reshape(-1, 1))[0]
        else:
            root_weight = np.sqrt(np.asarray(sample_weight, dtype=float)).reshape(-1, 1)
            scores = self.pls.fit_transform(X * root_weight, y.reshape(-1, 1) * root_weight)[0]
        self.ridge = RidgeCV(alphas=np.logspace(-3, 3, 19)).fit(scores, y, sample_weight=sample_weight)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.pls is None or self.ridge is None:
            raise RuntimeError("PLS-Ridge is not fitted")
        return np.asarray(self.ridge.predict(self.pls.transform(X)), dtype=float).ravel()


class RelaxedElasticNetRegressor:
    """Automatic sparse selection, followed by less biased ridge refitting."""

    def __init__(self, max_features: int, random_state: int):
        self.max_features = int(max_features)
        self.random_state = int(random_state)
        self.selector: ElasticNetCV | None = None
        self.refit: RidgeCV | None = None
        self.selected_indices_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight=None):
        self.selector = ElasticNetCV(
            l1_ratio=(0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.95, 1.0),
            alphas=80, cv=min(5, max(2, len(y) // 8)), max_iter=10000, tol=1e-4,
            random_state=self.random_state,
        )
        _fit_with_optional_weight(self.selector, X, y, sample_weight)
        magnitude = np.abs(np.asarray(self.selector.coef_, dtype=float))
        selected = np.flatnonzero(magnitude > 1e-10)
        if len(selected) > self.max_features:
            selected = np.argsort(magnitude)[-self.max_features:]
        if len(selected) == 0:
            selected = np.asarray([int(np.argmax(magnitude))], dtype=int)
        self.selected_indices_ = np.sort(selected)
        self.refit = RidgeCV(alphas=np.logspace(-3, 3, 19)).fit(
            X[:, self.selected_indices_], y, sample_weight=sample_weight,
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.refit is None or self.selected_indices_ is None:
            raise RuntimeError("RelaxedElasticNetRegressor is not fitted")
        return np.asarray(self.refit.predict(X[:, self.selected_indices_]), dtype=float).ravel()


class RidgeResidualGpRegressor:
    """Cross-fitted Ridge ensemble with a bounded, low-dimensional GP correction.

    The GP never receives a Ridge training residual.  It is trained only on
    residuals from Ridge ensembles that did not see the corresponding sample.
    This prevents the residual stage from turning a flexible GP into a training
    set interpolator on scarce calibration data.
    """

    def __init__(self, q: int, random_state: int, cfg=None, *, residual_blend=None,
                 ridge_oof_cache=None, ridge_oof_seed=None):
        self.q, self.random_state, self.cfg = int(q), int(random_state), cfg
        self.ridge_oof_cache = ridge_oof_cache
        self.ridge_oof_seed = int(random_state if ridge_oof_seed is None else ridge_oof_seed)
        self.gp_q = min(self.q, int(getattr(cfg, "RESIDUAL_GP_MAX_COMPONENTS", 4)))
        self.residual_blend = float(0.5 if residual_blend is None else residual_blend)
        if not 0.0 <= self.residual_blend <= 0.5:
            raise ValueError("residual_blend must be within [0.0, 0.5]")
        self.residual_model: GaussianProcessRegressor | None = None
        self.base_model: ModelCommittee | None = None
        self.ridge_oof_prediction_: np.ndarray | None = None
        self.ridge_oof_cache_hit_ = False

    def _cross_fitted_ridge_prediction(self, X: np.ndarray, y: np.ndarray, sample_weight=None) -> np.ndarray:
        n_splits = min(int(getattr(self.cfg, "RESIDUAL_GP_INNER_FOLDS", 3)), max(2, len(y) // 16))
        cache_key = (self.q, n_splits, self.ridge_oof_seed)
        if self.ridge_oof_cache is not None and cache_key in self.ridge_oof_cache:
            self.ridge_oof_cache_hit_ = True
            return self.ridge_oof_cache[cache_key].copy()
        oof = np.full(len(y), np.nan)
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=self.ridge_oof_seed + 271)
        weights = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
        for fold, (train_idx, valid_idx) in enumerate(splitter.split(X)):
            ridge = ModelCommittee("ridge", self.q, self.ridge_oof_seed + 1000 + fold, self.cfg, for_cv=True)
            _fit_with_optional_weight(ridge, X[train_idx], y[train_idx],
                                      None if weights is None else weights[train_idx])
            oof[valid_idx], _ = ridge.predict_with_sigma(X[valid_idx])
        if not np.all(np.isfinite(oof)):
            raise RuntimeError("Cross-fitted Ridge residual construction did not cover every sample")
        if self.ridge_oof_cache is not None:
            self.ridge_oof_cache[cache_key] = oof.copy()
        return oof

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight=None):
        y = np.asarray(y, dtype=float)
        self.base_model = ModelCommittee("ridge", self.q, self.random_state, self.cfg, for_cv=True)
        _fit_with_optional_weight(self.base_model, X, y, sample_weight)
        if self.residual_blend == 0.0:
            return self
        self.ridge_oof_prediction_ = self._cross_fitted_ridge_prediction(X, y, sample_weight)
        residual_oof = y - self.ridge_oof_prediction_
        signal = float(getattr(self.cfg, "RESIDUAL_GP_SIGNAL_VARIANCE", 0.5))
        noise = float(getattr(self.cfg, "RESIDUAL_GP_WHITE_NOISE", 1.0))
        kernel = ConstantKernel(signal) * Matern(length_scale=np.ones(self.gp_q), nu=1.5) + WhiteKernel(noise)
        self.residual_model = GaussianProcessRegressor(kernel=kernel, normalize_y=True, optimizer=None,
                                                       random_state=self.random_state)
        if sample_weight is not None:
            normalized = np.asarray(sample_weight, dtype=float) / max(float(np.mean(sample_weight)), 1e-12)
            self.residual_model.alpha = 0.05 / np.maximum(normalized, 0.05)
        self.residual_model.fit(X[:, :self.gp_q], residual_oof)
        return self

    def predict_with_sigma(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if getattr(self, "base_model", None) is None:
            raise RuntimeError(
                "Residual-GP predictor lacks the current cross-fitted base_model contract"
            )
        base_mean, base_sigma = self.base_model.predict_with_sigma(X)
        if self.residual_blend == 0.0 or self.residual_model is None:
            return np.asarray(base_mean, dtype=float), np.maximum(base_sigma, 1e-8)
        residual, gp_sigma = self.residual_model.predict(X[:, :self.gp_q], return_std=True)
        mean = base_mean + self.residual_blend * residual
        sigma = np.sqrt(base_sigma ** 2 + (self.residual_blend * gp_sigma) ** 2)
        return np.asarray(mean, dtype=float), np.maximum(sigma, 1e-8)


class RidgeResidualGpCommitteeRegressor:
    """Fixed nearby-q residual-GP committee; native GP sigma remains diagnostic."""

    def __init__(self, center_q: int, random_state: int, cfg=None, *, residual_blend=None,
                 ridge_oof_cache=None, ridge_oof_seed=None):
        self.center_q, self.random_state = int(center_q), int(random_state)
        self.cfg = cfg
        self.ridge_oof_cache = ridge_oof_cache
        self.ridge_oof_seed = int(random_state if ridge_oof_seed is None else ridge_oof_seed)
        self.residual_blend = float(0.5 if residual_blend is None else residual_blend)
        self.member_qs: list[int] = []
        self.models: list[RidgeResidualGpRegressor] = []
        self.native_sigma_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight=None):
        max_q = X.shape[1]
        self.member_qs = sorted({max(1, min(max_q, self.center_q + delta)) for delta in (-1, 0, 1)})
        self.models = []
        for offset, q in enumerate(self.member_qs):
            model = RidgeResidualGpRegressor(
                q=q, random_state=self.random_state + offset, cfg=self.cfg,
                residual_blend=self.residual_blend,
                ridge_oof_cache=self.ridge_oof_cache, ridge_oof_seed=self.ridge_oof_seed,
            )
            model.fit(X[:, :q], y, sample_weight=sample_weight)
            self.models.append(model)
        return self

    def predict_with_sigma(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        means, native = [], []
        for q, model in zip(self.member_qs, self.models):
            mean, sigma = model.predict_with_sigma(X[:, :q])
            means.append(mean); native.append(sigma)
        stacked = np.asarray(means)
        self.native_sigma_ = np.mean(np.asarray(native), axis=0)
        spread = stacked.std(axis=0, ddof=1) if len(stacked) > 1 else np.zeros(stacked.shape[1])
        return stacked.mean(axis=0), spread


class ModelCommittee:
    """Small fixed committee; member spread is retained as model uncertainty.

    LGBM uses the target scale fitted on its own training fold only.  Fixed
    LightGBM regularization otherwise changes its effective strength whenever a
    target is rescaled, which was especially harmful for the narrow Stability
    target.  The stored mean and scale restore both predictions and committee
    spread to the physical target unit before any downstream selection, blend,
    residual floor, or safety calculation sees them.
    """

    def __init__(self, model_type: str, q: int, random_state: int, cfg, *, for_cv: bool):
        self.model_type, self.q, self.random_state = model_type, int(q), int(random_state)
        self.cfg, self.for_cv, self.models = cfg, bool(for_cv), []
        self.target_transform_ = TrainingTargetStandardizer()

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight=None):
        if self.model_type == "ridge":
            center = RidgeCV(alphas=np.logspace(-3, 3, 19)).fit(X, y, sample_weight=sample_weight).alpha_
            factors = np.asarray([1 / 3, 1.0, 3.0])[:int(getattr(self.cfg, "LINEAR_COMMITTEE_MEMBERS", 3))]
            self.models = [Ridge(alpha=float(center * factor)).fit(X, y, sample_weight=sample_weight) for factor in factors]
        elif self.model_type == "pls_ridge":
            n_members = int(getattr(self.cfg, "LINEAR_COMMITTEE_MEMBERS", 3))
            components = sorted({max(1, self.q - 1), self.q, self.q + 1})[:n_members]
            self.models = [PcaPlsRidgeRegressor(component).fit(X, y, sample_weight=sample_weight) for component in components]
        elif self.model_type == "lgbm":
            self.target_transform_.fit(y, sample_weight)
            scaled_y = self.target_transform_.transform(y)
            size = int(getattr(self.cfg, "LGBM_CV_COMMITTEE_MEMBERS", 5) if self.for_cv else getattr(self.cfg, "LGBM_COMMITTEE_MEMBERS", 50))
            def fit_member(offset: int):
                member = _make_lgbm_committee_member(
                    random_state=self.random_state + offset,
                )
                _fit_with_optional_weight(member, X, scaled_y, sample_weight)
                return member
            workers = min(size, int(getattr(self.cfg, "LGBM_COMMITTEE_WORKERS", 8)))
            if workers > 1:
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    self.models = list(executor.map(fit_member, range(size)))
            else:
                self.models = [fit_member(offset) for offset in range(size)]
        else:
            raise KeyError(self.model_type)
        return self

    def predict_with_sigma(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        predictions = []
        for model in self.models:
            names = list(getattr(model, "feature_name_", []) or [])
            model_input = pd.DataFrame(X, columns=names) if names else X
            predictions.append(np.asarray(model.predict(model_input), dtype=float).ravel())
        stacked = np.asarray(predictions)
        mean = stacked.mean(axis=0)
        sigma = stacked.std(axis=0, ddof=1) if len(stacked) > 1 else np.zeros(stacked.shape[1])
        # Direct historical pickle inspection remains numerically safe: active
        # pipeline loading rejects the old feature contract before unpickling,
        # while an audit-only old committee without this field retains identity
        # output semantics instead of failing at attribute lookup.
        transform = getattr(self, "target_transform_", TrainingTargetStandardizer())
        return transform.inverse_mean_sigma(mean, sigma)


class LgbmRidgeBlendRegressor:
    """One fixed, auditable LGBM/Ridge blend with family disagreement sigma."""

    def __init__(self, q: int, random_state: int, cfg, *, for_cv: bool):
        self.q = int(q)
        self.random_state = int(random_state)
        self.cfg = cfg
        self.for_cv = bool(for_cv)
        self.lgbm_weight = float(getattr(cfg, "LGBM_RIDGE_BLEND_WEIGHT", 0.75))
        if not 0.0 < self.lgbm_weight < 1.0:
            raise ValueError("LGBM_RIDGE_BLEND_WEIGHT must lie strictly within (0, 1)")
        self.lgbm = ModelCommittee("lgbm", q, random_state, cfg, for_cv=for_cv)
        self.ridge = ModelCommittee("ridge", q, random_state, cfg, for_cv=for_cv)
        self.family_disagreement_: np.ndarray | None = None

    @property
    def models(self) -> list:
        """Expose fitted members for existing artifact-count diagnostics."""
        return [*self.lgbm.models, *self.ridge.models]

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight=None):
        self.lgbm.fit(X, y, sample_weight=sample_weight)
        self.ridge.fit(X, y, sample_weight=sample_weight)
        return self

    def predict_with_sigma(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lgbm_mean, lgbm_sigma = self.lgbm.predict_with_sigma(X)
        ridge_mean, ridge_sigma = self.ridge.predict_with_sigma(X)
        weight = self.lgbm_weight
        mean = weight * lgbm_mean + (1.0 - weight) * ridge_mean
        self.family_disagreement_ = np.abs(lgbm_mean - ridge_mean)
        # Keep the uncertainty decomposition deliberately simple: scaled
        # within-family spread plus the disagreement of the two mean models.
        sigma = np.sqrt(
            (weight * lgbm_sigma) ** 2
            + ((1.0 - weight) * ridge_sigma) ** 2
            + (weight * (1.0 - weight) * self.family_disagreement_) ** 2
        )
        return mean, sigma

    def component_importance(self) -> np.ndarray:
        """Return scale-comparable PCA importance for explanation artifacts."""
        lgbm = np.mean([
            np.asarray(model.feature_importances_, dtype=float)
            for model in self.lgbm.models
        ], axis=0)
        ridge = np.mean([
            np.abs(np.asarray(model.coef_, dtype=float))
            for model in self.ridge.models
        ], axis=0)

        def normalized(values: np.ndarray) -> np.ndarray:
            total = float(np.sum(values))
            return values / total if total > 0.0 else np.full_like(values, 1.0 / len(values))

        return (
            self.lgbm_weight * normalized(lgbm)
            + (1.0 - self.lgbm_weight) * normalized(ridge)
        )


def _make_model(model_type: str, q: int, random_state: int, cfg, *, for_cv: bool = False,
                residual_blend=None, ridge_oof_cache=None, ridge_oof_seed=None):
    if model_type in {"ridge", "pls_ridge", "lgbm"}:
        return ModelCommittee(model_type, q, random_state, cfg, for_cv=for_cv)
    if model_type == "lgbm_ridge_blend":
        return LgbmRidgeBlendRegressor(q, random_state, cfg, for_cv=for_cv)
    if model_type == "ridge_residual_gp":
        return RidgeResidualGpRegressor(q=q, random_state=random_state, cfg=cfg,
                                        residual_blend=residual_blend,
                                        ridge_oof_cache=ridge_oof_cache, ridge_oof_seed=ridge_oof_seed)
    if model_type == "ridge_residual_gp_ensemble":
        return RidgeResidualGpCommitteeRegressor(center_q=q, random_state=random_state, cfg=cfg,
                                                 residual_blend=residual_blend,
                                                 ridge_oof_cache=ridge_oof_cache, ridge_oof_seed=ridge_oof_seed)
    raise KeyError(f"Unknown model type: {model_type}")


def _predict(model, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if hasattr(model, "predict_with_sigma"):
        return model.predict_with_sigma(X)
    names = list(getattr(model, "feature_name_", []) or [])
    model_input = pd.DataFrame(X, columns=names) if names else X
    return np.asarray(model.predict(model_input), dtype=float).ravel(), np.zeros(len(X), dtype=float)


@dataclass
class PcaTargetPredictor:
    model_type: str
    q: int
    model: Any
    residual_floor: float
    selection_summary: dict
    affine_calibrator: dict | None = None
    input_q: int | None = None
    residual_floor_source: str = "strict_outer_oof_mad"

    def deployment_candidate_id(self) -> str:
        """Return a stable identifier for one serialized deployment candidate."""
        blend = float(self.selection_summary.get("residual_blend", 0.0))
        blend_token = f"{blend:.3f}".rstrip("0").rstrip(".").replace(".", "p")
        return f"{self.model_type}_q{int(self.q)}_b{blend_token or '0'}"

    def predict(self, pca_scores: np.ndarray, scaled_features: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        q_used = self.input_q or self.q
        mean, sigma = _predict(self.model, pca_scores[:, :q_used])
        if self.affine_calibrator and self.affine_calibrator.get("enabled"):
            mean = self.affine_calibrator["intercept"] + self.affine_calibrator["slope"] * mean
        if self.model_type.startswith("ridge_residual_gp"):
            sigma = np.zeros_like(mean)
        return mean, sigma


def _residual_gp_blends(cfg) -> tuple[float, ...]:
    """Return the bounded, fixed correction strengths in deterministic order."""
    raw = getattr(cfg, "RESIDUAL_GP_BLEND_CANDIDATES", (0.25, 0.5))
    values = sorted({float(value) for value in raw})
    if not values or any(value <= 0.0 or value > 0.5 for value in values):
        raise ValueError("RESIDUAL_GP_BLEND_CANDIDATES must be nonempty and within (0.0, 0.5]")
    return tuple(values)


def _candidate_specs(q_cap: int, cfg):
    for q in range(1, q_cap + 1):
        for model_type in MODEL_ORDER:
            if model_type.startswith("ridge_residual_gp"):
                for residual_blend in _residual_gp_blends(cfg):
                    yield model_type, q, residual_blend
            else:
                yield model_type, q, 0.0


def _single_blas_thread_context():
    """Prevent candidate-level GP threads from nesting BLAS/OpenMP workers."""
    try:
        from threadpoolctl import threadpool_limits
        return threadpool_limits(limits=1)
    except Exception:
        return nullcontext()


def _component_limit(cfg) -> int:
    cap = int(getattr(cfg, "PCA_MAX_COMPONENTS", 20))
    if not 1 <= cap <= 20:
        raise ValueError("PCA_MAX_COMPONENTS must be between 1 and 20")
    return cap


def _input_q(model_type: str, q: int, available: int | None = None) -> int:
    """Return the PCA width required by a model candidate."""
    width = int(q) + 1 if model_type == "ridge_residual_gp_ensemble" else int(q)
    return max(1, min(width, int(available))) if available is not None else max(1, width)


@dataclass
class PreparedFold:
    train_idx: np.ndarray
    valid_idx: np.ndarray
    train_scores: np.ndarray
    valid_scores: np.ndarray
    ridge_oof_cache: dict = field(default_factory=dict)


def _prepare_fold(X_raw, train_idx, valid_idx, *, max_components, cfg) -> PreparedFold:
    """Fit fold preprocessing once and share it across every candidate."""
    preprocessor = PcaInputPreprocessor(
        cfg.MISSING_THRESH, cfg.LOW_VARIANCE_THRESH, 0.90, max_components,
    ).fit(X_raw.iloc[train_idx])
    return PreparedFold(
        train_idx=np.asarray(train_idx), valid_idx=np.asarray(valid_idx),
        train_scores=preprocessor.transform(X_raw.iloc[train_idx]),
        valid_scores=preprocessor.transform(X_raw.iloc[valid_idx]),
    )


def _fit_prepared_fold(prepared, y, *, q, model_type, cfg, seed, sample_weight=None, residual_blend=0.0,
                       ridge_oof_seed=None):
    model = _make_model(
        model_type, max(q, 1), seed, cfg, for_cv=True,
        residual_blend=residual_blend,
        ridge_oof_cache=prepared.ridge_oof_cache if model_type.startswith("ridge_residual_gp") else None,
        ridge_oof_seed=ridge_oof_seed,
    )
    q_used = _input_q(model_type, q, prepared.train_scores.shape[1])
    X_train = prepared.train_scores[:, :q_used]
    X_valid = prepared.valid_scores[:, :q_used]
    if model_type == "lgbm":
        X_train = pd.DataFrame(X_train, columns=[f"PC{index + 1}" for index in range(q_used)])
    weights = None if sample_weight is None else np.asarray(sample_weight)[prepared.train_idx]
    _fit_with_optional_weight(model, X_train, y[prepared.train_idx], weights)
    return _predict(model, X_valid)


def _fit_fold_predict(X_raw, y, train_idx, valid_idx, *, q, model_type, cfg, seed, sample_weight=None,
                      residual_blend=0.0):
    prepared = _prepare_fold(X_raw, train_idx, valid_idx, max_components=_input_q(model_type, q, _component_limit(cfg)), cfg=cfg)
    return _fit_prepared_fold(prepared, y, q=q, model_type=model_type, cfg=cfg, seed=seed,
                              sample_weight=sample_weight, residual_blend=residual_blend)


def _fit_strict_affine_calibrator(X_raw, groups, y, *, q, model_type, cfg, random_state, sample_weight=None,
                                  residual_blend=0.0) -> dict:
    """Fit a positive affine map only from inner OOF predictions of one family."""
    n = len(y)
    folds = min(int(getattr(cfg, "PCA_INNER_FOLDS", 3)), max(2, n // 16))
    oof = np.full(n, np.nan)
    for repeat, fold, train_idx, valid_idx in _repeated_kfold_splits(
        len(groups), n_splits=folds, n_repeats=1, random_state=random_state,
    ):
        prepared = _prepare_fold(X_raw, train_idx, valid_idx, max_components=_input_q(model_type, q, _component_limit(cfg)), cfg=cfg)
        pred, _ = _fit_prepared_fold(prepared, y, q=q, model_type=model_type, cfg=cfg,
                                     seed=random_state + 1000 * fold, sample_weight=sample_weight,
                                     residual_blend=residual_blend)
        oof[valid_idx] = pred
    valid = np.isfinite(oof)
    if valid.sum() < 3 or np.ptp(oof[valid]) < 1e-12:
        return {"enabled": False, "reason": "insufficient_inner_oof", "raw_oof": oof}
    slope, intercept = np.polyfit(oof[valid], np.asarray(y)[valid], 1)
    slope = float(max(0.0, slope))
    calibrated = intercept + slope * oof[valid]
    raw_metrics = _candidate_metrics(np.asarray(y)[valid], oof[valid], np.zeros(valid.sum()))
    cal_metrics = _candidate_metrics(np.asarray(y)[valid], calibrated, np.zeros(valid.sum()))
    enabled = (cal_metrics["r2"] > raw_metrics["r2"] and cal_metrics["rmse"] < raw_metrics["rmse"] and
               cal_metrics["spearman"] >= raw_metrics["spearman"] - 1e-12 and
               cal_metrics["std_ratio"] > raw_metrics["std_ratio"])
    return {"enabled": bool(enabled), "intercept": float(intercept), "slope": slope,
            "raw_metrics": raw_metrics, "calibrated_metrics": cal_metrics, "raw_oof": oof}


def _apply_affine(pred: np.ndarray, calibrator: dict) -> np.ndarray:
    if calibrator.get("enabled"):
        return calibrator["intercept"] + calibrator["slope"] * np.asarray(pred, dtype=float)
    return np.asarray(pred, dtype=float)


def _affine_metadata(calibrator: dict) -> dict:
    """Remove transient OOF arrays before serializing calibration metadata."""
    return {key: value for key, value in calibrator.items() if key != "raw_oof"}


def _repeated_kfold_splits(n_samples: int, *, n_splits: int,
                           n_repeats: int, random_state: int):
    """Yield deterministic repeated-KFold membership for ``n_samples`` rows."""
    n_samples = int(n_samples)
    n_splits = min(int(n_splits), n_samples)
    if n_splits < 2:
        raise ValueError("Need at least two samples for repeated KFold")
    sample_index = np.arange(n_samples)
    for repeat in range(max(1, int(n_repeats))):
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=random_state + repeat)
        for fold, (train_idx, valid_idx) in enumerate(splitter.split(sample_index)):
            yield repeat, fold, train_idx, valid_idx


def _candidate_metrics(y_true: np.ndarray, pred: np.ndarray, sigma: np.ndarray) -> dict:
    residual = np.asarray(y_true) - np.asarray(pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, pred)))
    sigma = np.maximum(np.asarray(sigma), 1e-8)
    sigma_for_nlpd = np.maximum(sigma, rmse * 0.2)
    std_y = float(np.std(y_true, ddof=1)) if len(y_true) > 1 else 0.0
    std_pred = float(np.std(pred, ddof=1)) if len(pred) > 1 else 0.0
    return {
        "spearman": _safe_spearman(y_true, pred), "r2": float(r2_score(y_true, pred)), "rmse": rmse,
        "nlpd": float(np.mean(0.5 * np.log(2 * np.pi * sigma_for_nlpd ** 2) + residual ** 2 / (2 * sigma_for_nlpd ** 2))),
        "std_ratio": std_pred / max(std_y, 1e-12),
        "p_on_y_slope": float(np.polyfit(y_true, pred, 1)[0]) if std_y > 1e-12 else 0.0,
        "error_sigma_spearman": _safe_spearman(np.abs(residual), sigma) if np.ptp(sigma) > 1e-12 else 0.0,
        "coverage_164": float(np.mean(np.abs(residual) <= 1.64 * sigma)),
    }


def _normalize_candidate_trace(trace: pd.DataFrame) -> pd.DataFrame:
    """Validate and type-normalize the current explicit candidate coordinates."""
    required = {"model", "q", "residual_blend"}
    missing = sorted(required - set(trace.columns))
    if missing:
        raise ValueError(f"Candidate trace lacks required columns: {missing}")
    normalized = trace.copy()
    normalized["q"] = pd.to_numeric(normalized["q"], errors="raise").astype(int)
    normalized["residual_blend"] = pd.to_numeric(
        normalized["residual_blend"], errors="raise",
    ).astype(float)
    if not np.isfinite(normalized["residual_blend"]).all():
        raise ValueError("Candidate trace residual_blend must be finite")
    return normalized


def _summarize_candidates(trace: pd.DataFrame) -> pd.DataFrame:
    trace = _normalize_candidate_trace(trace)
    summary = trace.groupby(["model", "q", "residual_blend"], as_index=False).agg(
        spearman_mean=("spearman", "mean"), spearman_se=("spearman", "sem"),
        r2_mean=("r2", "mean"), r2_se=("r2", "sem"), rmse_mean=("rmse", "mean"),
        nlpd_mean=("nlpd", "mean"), std_ratio_mean=("std_ratio", "mean"),
        p_on_y_slope_mean=("p_on_y_slope", "mean"),
        error_sigma_spearman_mean=("error_sigma_spearman", "mean"),
        coverage_164_mean=("coverage_164", "mean"), n_folds=("spearman", "size"),
    )
    summary["balanced_mean"] = np.minimum(summary["r2_mean"], summary["spearman_mean"])
    summary["balanced_se"] = np.sqrt(summary["r2_se"].fillna(0.0) ** 2 + summary["spearman_se"].fillna(0.0) ** 2)
    summary["balanced_lcb"] = summary["balanced_mean"] - summary["balanced_se"]
    return summary


def _choose_candidate(summary: pd.DataFrame, cfg, trace: pd.DataFrame | None = None) -> dict:
    """Wide exploration gate with non-negotiable accuracy/compression floors."""
    if "residual_blend" not in summary:
        summary = summary.copy()
        summary["residual_blend"] = np.where(
            summary["model"].astype(str).str.startswith("ridge_residual_gp"), 0.5, 0.0,
        )
    if trace is not None:
        trace = _normalize_candidate_trace(trace)
    ridge = summary[summary["model"] == "ridge"].sort_values(
        ["balanced_mean", "r2_mean", "spearman_mean"], ascending=False)
    if ridge.empty:
        raise RuntimeError("PCA-Ridge baseline did not complete")
    baseline = ridge.iloc[0]
    allowed = summary.copy()
    allowed["win_rate_vs_ridge"] = 0.0
    if trace is not None and {"repeat", "fold"}.issubset(trace.columns):
        base_folds = trace[(trace["model"] == "ridge") & (trace["q"] == int(baseline["q"]))].copy()
        base_folds["balanced"] = np.minimum(base_folds["r2"], base_folds["spearman"])
        for index, row in allowed.iterrows():
            cand = trace[(trace["model"] == row["model"]) & (trace["q"] == row["q"]) &
                         (trace["residual_blend"] == row["residual_blend"])].copy()
            cand["balanced"] = np.minimum(cand["r2"], cand["spearman"])
            merged = cand.merge(base_folds[["repeat", "fold", "balanced"]], on=["repeat", "fold"], suffixes=("", "_ridge"))
            if not merged.empty:
                allowed.loc[index, "win_rate_vs_ridge"] = float((merged["balanced"] > merged["balanced_ridge"]).mean())
    # GP mean-model eligibility is deliberately independent of native GP sigma.
    # Sigma calibration is recorded diagnostically and never blocks mean selection.
    allowed["gp_gate_pass"] = True
    allowed["quality_floor_pass"] = ((allowed["r2_mean"] > 0.0) &
                                      (allowed["spearman_mean"] >= float(getattr(cfg, "EXPLORATION_MIN_SPEARMAN", 0.20))) &
                                      (allowed["std_ratio_mean"] >= float(getattr(cfg, "EXPLORATION_MIN_STD_RATIO", 0.25))))
    allowed["exploration_pass"] = ((allowed["balanced_mean"] >= float(baseline["balanced_mean"])) |
                                    (allowed["win_rate_vs_ridge"] > 0.50))
    eligible = allowed[(allowed["quality_floor_pass"] & allowed["exploration_pass"]) |
                       ((allowed["model"] == "ridge") & allowed["quality_floor_pass"])].copy()
    if eligible.empty:
        eligible = ridge.iloc[[0]].copy()
        eligible["quality_floor_pass"] = False
        eligible["exploration_pass"] = False
        eligible["win_rate_vs_ridge"] = 0.0
        eligible["gp_gate_pass"] = True
    eligible["_compression_gap"] = np.abs(1.0 - eligible["std_ratio_mean"])
    eligible["_model_order"] = eligible["model"].map({name: index for index, name in enumerate(MODEL_ORDER)})
    return eligible.sort_values(
        ["balanced_mean", "win_rate_vs_ridge", "r2_mean", "spearman_mean", "rmse_mean", "_compression_gap", "q", "_model_order"],
        ascending=[False, False, False, False, True, True, True, True],
    ).iloc[0].drop(labels=["_compression_gap", "_model_order"]).to_dict()


def evaluate_adaptive_candidates(X_raw: pd.DataFrame, groups: np.ndarray, y: np.ndarray, cfg, random_state: int, *,
                                 sample_weight=None, n_splits: int | None = None, n_repeats: int | None = None):
    q_cap = min(_component_limit(cfg), len(y) - 2)
    if q_cap < 1:
        raise ValueError("Need at least three calibration molecules for model selection")
    n_splits = n_splits or min(int(getattr(cfg, "PCA_SELECTION_FOLDS", 4)), max(2, len(y) // 12))
    n_repeats = n_repeats or int(getattr(cfg, "PCA_SELECTION_REPEATS", 3))
    rows = []
    for repeat, fold, train_idx, valid_idx in _repeated_kfold_splits(
        len(groups), n_splits=n_splits, n_repeats=n_repeats,
        random_state=random_state,
    ):
        prepared = _prepare_fold(X_raw, train_idx, valid_idx, max_components=q_cap, cfg=cfg)
        fold_seed = random_state + 10000 * repeat + 100 * fold
        specs = list(enumerate(_candidate_specs(q_cap, cfg)))

        def fit_candidate(item):
            model_index, (model_type, q, residual_blend) = item
            try:
                pred, sigma = _fit_prepared_fold(prepared, y, q=q, model_type=model_type, cfg=cfg,
                                                  seed=fold_seed + model_index, sample_weight=sample_weight,
                                                  residual_blend=residual_blend,
                                                  ridge_oof_seed=fold_seed)
            except Exception as exc:
                logger.debug("Candidate failed %s q=%d blend=%.2f: %s", model_type, q, residual_blend, exc)
                return model_index, None
            row = {"repeat": repeat, "fold": fold, "model": model_type, "q": q,
                   "residual_blend": residual_blend}
            row.update(_candidate_metrics(y[valid_idx], pred, sigma))
            return model_index, row

        # LGBM already has its own bounded member-level parallelism.  Only GP
        # candidates share a separate, shallow parallel frontier.
        non_gp = [item for item in specs if not item[1][0].startswith("ridge_residual_gp")]
        gp_direct = [item for item in specs if item[1][0] == "ridge_residual_gp"]
        gp_committee = [item for item in specs if item[1][0] == "ridge_residual_gp_ensemble"]
        completed = [fit_candidate(item) for item in non_gp]
        workers = int(getattr(cfg, "PCA_GP_CANDIDATE_WORKERS", 3))

        def run_gp_stage(stage_specs):
            stage_workers = min(len(stage_specs), workers)
            if stage_workers > 1:
                with _single_blas_thread_context():
                    with ThreadPoolExecutor(max_workers=stage_workers) as executor:
                        return list(executor.map(fit_candidate, stage_specs))
            return [fit_candidate(item) for item in stage_specs]

        # PCA-Ridge is the sole zero-correction baseline.  For each positive
        # GP blend, run exactly one direct candidate per q before the next
        # blend so the first pass fills the Ridge-OOF cache and later work
        # only reads it.
        for residual_blend in _residual_gp_blends(cfg):
            completed.extend(run_gp_stage(
                [item for item in gp_direct if item[1][2] == residual_blend]
            ))
        # Nearby-q committees now reuse all populated positive-blend caches.
        completed.extend(run_gp_stage(gp_committee))
        rows.extend(row for _, row in sorted(completed, key=lambda item: item[0]) if row is not None)
    trace = pd.DataFrame(rows)
    if trace.empty:
        raise RuntimeError("All adaptive latent-space model candidates failed")
    return trace, _choose_candidate(_summarize_candidates(trace), cfg, trace)


def nested_group_oof(X_raw: pd.DataFrame, groups: np.ndarray, y: np.ndarray, cfg, random_state: int, *,
                     sample_weight=None, progress: TrainingProgressReporter | None = None,
                     target_name: str | None = None, target_label: str | None = None,
                     target_index: int | None = None):
    outer_splits = min(int(getattr(cfg, "PCA_OUTER_FOLDS", 4)), max(2, len(y) // 12))
    if len(groups) != len(y) or len(np.unique(groups)) != len(y):
        raise ValueError("Nested KFold expects one row per molecule")
    pred_sum = np.zeros(len(y)); raw_sum = np.zeros(len(y)); sigma_sum = np.zeros(len(y)); counts = np.zeros(len(y)); rows = []
    outer_repeats = int(getattr(cfg, "PCA_OUTER_REPEATS", 2))
    total_outer_folds = outer_splits * outer_repeats
    if progress is not None:
        progress.update(
            "strict_outer_oof", target_name=target_name, target_label=target_label,
            target_index=target_index, completed=0, total=total_outer_folds,
            detail=f"{outer_repeats} repeats x {outer_splits} folds",
            log=True,
        )
    splits = list(_repeated_kfold_splits(
        len(groups), n_splits=outer_splits, n_repeats=outer_repeats,
        random_state=random_state,
    ))
    outer_workers = min(int(getattr(cfg, "PCA_OUTER_FOLD_WORKERS", 1)), len(splits))
    jobs = [
        (order, repeat, fold, train_idx, valid_idx)
        for order, (repeat, fold, train_idx, valid_idx) in enumerate(splits)
    ]
    if outer_workers > 1:
        worker_cfg = _outer_fold_worker_config(cfg)
        logger.info(
            "Strict OOF target %s: %d independent outer folds in %d processes; worker GP/LGBM budgets=1",
            target_name, len(jobs), outer_workers,
        )
        completed_results = {}
        with ProcessPoolExecutor(max_workers=outer_workers) as executor:
            futures = {
                executor.submit(
                    _fit_outer_fold_job, X_raw, groups, y, worker_cfg, random_state,
                    repeat, fold, train_idx, valid_idx, sample_weight,
                ): order
                for order, repeat, fold, train_idx, valid_idx in jobs
            }
            for completed_outer_folds, future in enumerate(as_completed(futures), start=1):
                completed_results[futures[future]] = future.result()
                if progress is not None:
                    progress.update(
                        "strict_outer_oof", target_name=target_name, target_label=target_label,
                        target_index=target_index, completed=completed_outer_folds, total=total_outer_folds,
                        detail=f"completed {completed_outer_folds}/{total_outer_folds} independent outer folds",
                        log=(completed_outer_folds % outer_splits == 0 or completed_outer_folds == total_outer_folds),
                    )
        ordered_results = [completed_results[order] for order, *_ in jobs]
    else:
        ordered_results = []
        for completed_outer_folds, (_, repeat, fold, train_idx, valid_idx) in enumerate(jobs, start=1):
            ordered_results.append(_fit_outer_fold_job(
                X_raw, groups, y, cfg, random_state, repeat, fold, train_idx, valid_idx, sample_weight,
            ))
            if progress is not None:
                progress.update(
                    "strict_outer_oof", target_name=target_name, target_label=target_label,
                    target_index=target_index, completed=completed_outer_folds, total=total_outer_folds,
                    detail=f"repeat {repeat + 1}/{outer_repeats}, fold {fold + 1}/{outer_splits}",
                    log=(fold + 1 == outer_splits or completed_outer_folds == total_outer_folds),
                )
    # Merge strictly in split order.  This makes repeated-OOF accumulation
    # independent of worker completion order and preserves exact reproducibility.
    for result in ordered_results:
        repeat, fold, valid_idx, pred, sigma, raw_pred, row = result
        pred_sum[valid_idx] += pred; raw_sum[valid_idx] += raw_pred; sigma_sum[valid_idx] += sigma; counts[valid_idx] += 1
        row["validation_mol_ids"] = json.dumps([str(groups[i]) for i in valid_idx])
        rows.append(row)
    if not np.all(counts == outer_repeats):
        raise RuntimeError("Incomplete repeated outer-fold coverage")
    return (np.divide(pred_sum, counts, out=np.full(len(y), np.nan), where=counts > 0),
            np.divide(sigma_sum, counts, out=np.zeros(len(y)), where=counts > 0),
            np.divide(raw_sum, counts, out=np.full(len(y), np.nan), where=counts > 0), pd.DataFrame(rows))


def _outer_fold_worker_config(cfg):
    """Prevent a process-level outer fold pool from nesting its own executors."""
    worker_cfg = copy(cfg)
    worker_cfg.PCA_OUTER_FOLD_WORKERS = 1
    worker_cfg.PCA_GP_CANDIDATE_WORKERS = 1
    worker_cfg.LGBM_COMMITTEE_WORKERS = 1
    return worker_cfg


def _fit_outer_fold_job(X_raw, groups, y, cfg, random_state, repeat, fold, train_idx, valid_idx, sample_weight):
    """One fully isolated outer-fold job; module scope keeps it process-picklable."""
    with _single_blas_thread_context():
        inner_trace, chosen = evaluate_adaptive_candidates(
            X_raw.iloc[train_idx].reset_index(drop=True), groups[train_idx], y[train_idx], cfg,
            random_state + 100000 * repeat + 1000 * fold,
            sample_weight=None if sample_weight is None else np.asarray(sample_weight)[train_idx],
            n_splits=min(int(getattr(cfg, "PCA_INNER_FOLDS", 3)), max(2, len(train_idx) // 16)),
            n_repeats=int(getattr(cfg, "PCA_INNER_REPEATS", 1)),
        )
        q, model_type = int(chosen["q"]), str(chosen["model"])
        residual_blend = float(chosen.get("residual_blend", 0.0))
        affine = _fit_strict_affine_calibrator(
            X_raw.iloc[train_idx].reset_index(drop=True), groups[train_idx], y[train_idx], q=q,
            model_type=model_type, cfg=cfg, random_state=random_state + 500000 * repeat + 2000 * fold,
            sample_weight=None if sample_weight is None else np.asarray(sample_weight)[train_idx],
            residual_blend=residual_blend,
        )
        prepared = _prepare_fold(X_raw, train_idx, valid_idx, max_components=_input_q(model_type, q, _component_limit(cfg)), cfg=cfg)
        raw_pred, sigma = _fit_prepared_fold(prepared, y, q=q, model_type=model_type, cfg=cfg,
                                             seed=random_state + 10000 * repeat + 100 * fold,
                                             sample_weight=sample_weight, residual_blend=residual_blend)
        pred = _apply_affine(raw_pred, affine)
    row = {"outer_repeat": repeat, "outer_fold": fold, "model": model_type, "q": q,
           "residual_blend": residual_blend,
           "n_inner_candidate_rows": int(len(inner_trace)) if inner_trace is not None else 0,
           "forced_candidate": False, "affine_enabled": bool(affine.get("enabled")),
           "affine_slope": float(affine.get("slope", 1.0))}
    row.update(_candidate_metrics(y[valid_idx], pred, sigma))
    return repeat, fold, valid_idx, pred, sigma, raw_pred, row


def _deployment_quality_mask(summary: pd.DataFrame, cfg) -> pd.Series:
    """Return the small set of non-negotiable deployment-quality gates."""
    min_r2 = float(getattr(cfg, "DEPLOYMENT_MIN_R2", 0.03))
    min_spearman = float(getattr(
        cfg, "DEPLOYMENT_MIN_SPEARMAN",
        getattr(cfg, "EXPLORATION_MIN_SPEARMAN", 0.20),
    ))
    min_std_ratio = float(getattr(
        cfg, "DEPLOYMENT_MIN_STD_RATIO",
        getattr(cfg, "EXPLORATION_MIN_STD_RATIO", 0.25),
    ))
    return (
        np.isfinite(summary["r2_mean"])
        & np.isfinite(summary["spearman_mean"])
        & np.isfinite(summary["std_ratio_mean"])
        & (summary["r2_mean"] >= min_r2)
        & (summary["spearman_mean"] >= min_spearman)
        & (summary["std_ratio_mean"] >= min_std_ratio)
    )


def _deployment_gate_thresholds(cfg) -> dict[str, float]:
    """Return the numerical deployment gates in one serializable record."""
    return {
        "min_r2": float(getattr(cfg, "DEPLOYMENT_MIN_R2", 0.03)),
        "min_spearman": float(getattr(
            cfg, "DEPLOYMENT_MIN_SPEARMAN",
            getattr(cfg, "EXPLORATION_MIN_SPEARMAN", 0.20),
        )),
        "min_std_ratio": float(getattr(
            cfg, "DEPLOYMENT_MIN_STD_RATIO",
            getattr(cfg, "EXPLORATION_MIN_STD_RATIO", 0.25),
        )),
    }


def _write_deployment_gate_failure_report(output_dir: str, *, target_name: str, label: str,
                                          summary: pd.DataFrame, thresholds: dict[str, float]) -> str:
    """Persist candidate evidence before a fail-closed deployment error."""
    target_dir = os.path.join(output_dir, label)
    os.makedirs(target_dir, exist_ok=True)
    table = summary.copy()
    required = ["model", "q", "residual_blend", "r2_mean", "spearman_mean", "std_ratio_mean", "rmse_mean"]
    missing = [column for column in required if column not in table.columns]
    if missing:
        raise RuntimeError(f"Deployment-gate report is missing candidate columns: {missing}")
    table["r2_shortfall"] = np.maximum(0.0, thresholds["min_r2"] - table["r2_mean"])
    table["spearman_shortfall"] = np.maximum(0.0, thresholds["min_spearman"] - table["spearman_mean"])
    table["std_ratio_shortfall"] = np.maximum(0.0, thresholds["min_std_ratio"] - table["std_ratio_mean"])
    table["total_gate_shortfall"] = (
        table["r2_shortfall"] + table["spearman_shortfall"] + table["std_ratio_shortfall"]
    )
    table = table.sort_values(
        ["total_gate_shortfall", "r2_mean", "spearman_mean", "std_ratio_mean", "rmse_mean"],
        ascending=[True, False, False, False, True],
    )
    csv_path = os.path.join(target_dir, "candidate_deployment_gate_report.csv")
    table.to_csv(csv_path, index=False)
    best = {
        "max_r2": float(summary["r2_mean"].max()),
        "max_spearman": float(summary["spearman_mean"].max()),
        "max_std_ratio": float(summary["std_ratio_mean"].max()),
    }
    closest = table.head(10).where(pd.notna(table.head(10)), None).to_dict(orient="records")
    json_path = os.path.join(target_dir, "candidate_deployment_gate_report.json")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump({
            "status": "blocked_no_deployable_candidate",
            "target": target_name,
            "target_label": label,
            "thresholds": thresholds,
            "best_observed": best,
            "candidate_count": int(len(table)),
            "closest_candidates": closest,
            "csv": os.path.basename(csv_path),
        }, handle, indent=2, ensure_ascii=False, default=float)
    return json_path


def _write_training_diversity_failure_report(
        output_dir: str, *, target_name: str, label: str, target_std: float,
        candidate_rows: list[dict[str, Any]]) -> str:
    """Persist final-fit diversity evidence before rejecting every candidate."""
    target_dir = os.path.join(output_dir, label)
    os.makedirs(target_dir, exist_ok=True)
    flattened_rows: list[dict[str, Any]] = []
    for candidate in candidate_rows:
        audit = dict(candidate.get("audit", {}))
        row = {key: value for key, value in candidate.items() if key != "audit"}
        row.update({f"audit_{key}": value for key, value in audit.items()})
        flattened_rows.append(row)
    table = pd.DataFrame(flattened_rows)
    csv_path = os.path.join(target_dir, "training_prediction_diversity_report.csv")
    table.to_csv(csv_path, index=False)
    json_path = os.path.join(target_dir, "training_prediction_diversity_report.json")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump({
            "status": "blocked_no_oof_qualified_training_diversity_candidate",
            "target": target_name,
            "target_label": label,
            "training_target_std": float(target_std),
            "candidate_count": int(len(candidate_rows)),
            "candidates": candidate_rows,
        }, handle, indent=2, ensure_ascii=False, default=float)
    return json_path


def _r2_guarded_deployment_fallback(summary: pd.DataFrame, fallback: dict, cfg, *,
                                    prefer_spread: bool = True) -> dict:
    """Choose an OOF-qualified fallback without sacrificing BO value.

    No family receives an automatic deployment preference.  This keeps the
    fixed blend available when it earns its place, but prevents it from
    overriding a more accurate and more numerically expanded single family.
    """
    qualified = summary[_deployment_quality_mask(summary, cfg)].copy()
    thresholds = _deployment_gate_thresholds(cfg)
    min_r2 = thresholds["min_r2"]
    min_spearman = thresholds["min_spearman"]
    min_std_ratio = thresholds["min_std_ratio"]
    if qualified.empty:
        raise DeploymentQualityGateError(
            "No deployable candidate satisfies the quantitative-value gates: "
            f"mean R2 >= {min_r2:.3f}, mean Spearman >= {min_spearman:.3f}, "
            f"and prediction std ratio >= {min_std_ratio:.3f}",
            summary=summary, thresholds=thresholds,
        )

    best_r2 = float(qualified["r2_mean"].max())
    r2_margin = float(getattr(cfg, "DEPLOYMENT_R2_NONINFERIOR_MARGIN", 0.02))
    r2_noninferior = qualified[qualified["r2_mean"] >= best_r2 - r2_margin].copy()
    best_spearman = float(r2_noninferior["spearman_mean"].max())
    spearman_margin = float(getattr(cfg, "DEPLOYMENT_SPEARMAN_NONINFERIOR_MARGIN", 0.02))
    candidates = r2_noninferior[
        r2_noninferior["spearman_mean"] >= best_spearman - spearman_margin
    ].copy()
    selection = "outer_no_consensus_r2_spearman_noninferior_spread_aware"

    candidates["_compression_gap"] = np.abs(1.0 - candidates["std_ratio_mean"])
    candidates["_model_order"] = candidates["model"].map(
        {name: index for index, name in enumerate(MODEL_ORDER)}
    ).fillna(len(MODEL_ORDER))
    sort_columns = ["_compression_gap", "r2_mean", "spearman_mean", "rmse_mean", "q", "_model_order"]
    ascending = [True, False, False, True, True, True]
    if not prefer_spread:
        sort_columns = ["r2_mean", "spearman_mean", "rmse_mean", "_compression_gap", "q", "_model_order"]
        ascending = [False, False, True, True, True, True]
        selection = "outer_no_consensus_best_r2_candidate"
    chosen = candidates.sort_values(sort_columns, ascending=ascending).iloc[0].drop(
        labels=["_compression_gap", "_model_order"]
    ).to_dict()
    chosen.update({
        "deployment_selection": selection,
        "deployment_r2_floor_pass": True,
        "deployment_min_r2": min_r2,
        "deployment_min_spearman": min_spearman,
        "deployment_min_std_ratio": min_std_ratio,
        "deployment_best_qualified_r2": best_r2,
        "deployment_r2_noninferior_margin": r2_margin,
        "deployment_best_r2_noninferior_spearman": best_spearman,
        "deployment_spearman_noninferior_margin": spearman_margin,
        "inner_candidate_winner": {
            "model": str(fallback["model"]),
            "q": int(fallback["q"]),
            "residual_blend": float(fallback["residual_blend"]),
        },
    })
    return chosen


def _deployment_diversity_fallback_order(summary: pd.DataFrame, primary: dict, cfg) -> list[dict]:
    """Return a bounded, OOF-qualified fallback order for pool diversity checks.

    The primary remains the ordinary consensus/fallback selection.  Later
    candidates are only allowed when they stay near the best quantitative and
    rank scores, so a smooth but weak model can never replace a useful one.
    """
    qualified = summary[_deployment_quality_mask(summary, cfg)].copy()
    if qualified.empty:
        raise RuntimeError("No OOF-qualified candidate is available for diversity fallback")
    best_r2 = float(qualified["r2_mean"].max())
    best_spearman = float(qualified["spearman_mean"].max())
    r2_margin = float(getattr(cfg, "DEPLOYMENT_DIVERSITY_R2_NONINFERIOR_MARGIN", 0.02))
    spearman_margin = float(getattr(cfg, "DEPLOYMENT_DIVERSITY_SPEARMAN_NONINFERIOR_MARGIN", 0.02))
    limit = int(getattr(cfg, "DEPLOYMENT_DIVERSITY_FALLBACK_LIMIT", 4))
    if r2_margin < 0.0 or spearman_margin < 0.0 or limit < 1:
        raise ValueError("Deployment diversity fallback margins must be non-negative and limit positive")

    near_optimal = qualified[
        (qualified["r2_mean"] >= best_r2 - r2_margin)
        & (qualified["spearman_mean"] >= best_spearman - spearman_margin)
    ].copy()
    near_optimal["_compression_gap"] = np.abs(1.0 - near_optimal["std_ratio_mean"])
    near_optimal["_model_order"] = near_optimal["model"].map(
        {name: index for index, name in enumerate(MODEL_ORDER)}
    ).fillna(len(MODEL_ORDER))
    near_optimal = near_optimal.sort_values(
        ["r2_mean", "spearman_mean", "_compression_gap", "rmse_mean", "q", "_model_order"],
        ascending=[False, False, True, True, True, True],
    )

    def _record(row: dict) -> dict:
        return {
            "model": str(row["model"]),
            "q": int(row["q"]),
            "residual_blend": float(row.get("residual_blend", 0.0)),
            "r2_mean": float(row["r2_mean"]),
            "spearman_mean": float(row["spearman_mean"]),
            "std_ratio_mean": float(row["std_ratio_mean"]),
            "rmse_mean": float(row["rmse_mean"]),
        }

    ordered = [_record(primary)]
    seen = {(ordered[0]["model"], ordered[0]["q"], ordered[0]["residual_blend"])}
    for _, row in near_optimal.iterrows():
        record = _record(row.to_dict())
        identity = (record["model"], record["q"], record["residual_blend"])
        if identity not in seen:
            ordered.append(record)
            seen.add(identity)
        if len(ordered) >= limit:
            break
    return ordered


def _outer_family_vote_summary(outer_trace: pd.DataFrame) -> dict:
    """Summarize family support by repeat, with tied repeats abstaining."""
    order = {name: index for index, name in enumerate(MODEL_ORDER)}

    def ranked_counts(values) -> list[tuple[str, int]]:
        counts = pd.Series(values, dtype=object).value_counts()
        return sorted(
            ((str(name), int(count)) for name, count in counts.items()),
            key=lambda item: (-item[1], order.get(item[0], len(order)), item[0]),
        )

    if "outer_repeat" not in outer_trace.columns:
        ranked = ranked_counts(outer_trace["model"])
        top_model, top_count = ranked[0]
        runner_count = ranked[1][1] if len(ranked) > 1 else 0
        total = len(outer_trace)
        return {
            "model": top_model,
            "family_count": top_count,
            "family_support": top_count / total,
            "runner_up_support": runner_count / total,
            "support_margin": (top_count - runner_count) / total,
            "total_units": total,
            "abstentions": 0,
            "vote_unit": "outer_fold",
        }

    repeats = sorted(pd.unique(outer_trace["outer_repeat"]))
    votes: list[str] = []
    for repeat in repeats:
        ranked = ranked_counts(outer_trace.loc[
            outer_trace["outer_repeat"] == repeat, "model"
        ])
        if ranked and (len(ranked) == 1 or ranked[0][1] > ranked[1][1]):
            votes.append(ranked[0][0])
    ranked_votes = ranked_counts(votes) if votes else []
    if ranked_votes:
        top_model, top_count = ranked_votes[0]
        runner_count = ranked_votes[1][1] if len(ranked_votes) > 1 else 0
    else:
        top_model = ranked_counts(outer_trace["model"])[0][0]
        top_count = runner_count = 0
    total = len(repeats)
    return {
        "model": top_model,
        "family_count": top_count,
        "family_support": top_count / total,
        "runner_up_support": runner_count / total,
        "support_margin": (top_count - runner_count) / total,
        "total_units": total,
        "abstentions": total - len(votes),
        "vote_unit": "outer_repeat_unique_mode",
    }


def _deployment_choice_from_outer_consensus(candidate_trace: pd.DataFrame, outer_trace: pd.DataFrame,
                                            fallback: dict, cfg) -> dict:
    """Use overwhelming repeat-level consensus, else an R2-guarded fallback."""
    missing_fallback = sorted({"model", "q", "residual_blend"} - set(fallback))
    if missing_fallback:
        raise ValueError(f"Fallback candidate lacks required coordinates: {missing_fallback}")
    candidate_trace = _normalize_candidate_trace(candidate_trace)
    summary = _summarize_candidates(candidate_trace)
    outer_trace = _normalize_candidate_trace(outer_trace) if not outer_trace.empty else outer_trace
    if outer_trace.empty:
        result = _r2_guarded_deployment_fallback(summary, fallback, cfg, prefer_spread=True)
        result["deployment_selection"] = "no_outer_trace_r2_guarded_fallback"
        return result

    votes = _outer_family_vote_summary(outer_trace)
    model_type = str(votes["model"])
    family_support = float(votes["family_support"])
    required = float(getattr(cfg, "DEPLOYMENT_OUTER_FAMILY_SUPPORT", 0.60))
    required_margin = float(getattr(cfg, "DEPLOYMENT_OUTER_FAMILY_MARGIN", 0.15))
    consensus_metadata = {
        "outer_consensus_top_family": model_type,
        "outer_family_support": family_support,
        "outer_family_runner_up_support": float(votes["runner_up_support"]),
        "outer_family_support_margin": float(votes["support_margin"]),
        "outer_family_required_support": required,
        "outer_family_required_margin": required_margin,
        "outer_family_vote_unit": str(votes["vote_unit"]),
        "outer_family_vote_count": int(votes["family_count"]),
        "outer_family_total_vote_units": int(votes["total_units"]),
        "outer_family_abstentions": int(votes["abstentions"]),
    }
    if family_support < required or float(votes["support_margin"]) < required_margin:
        result = _r2_guarded_deployment_fallback(summary, fallback, cfg, prefer_spread=True)
        result.update(consensus_metadata)
        return result

    family_rows = outer_trace[outer_trace["model"] == model_type]
    family_count = len(family_rows)
    q_counts = family_rows["q"].value_counts()
    q, q_count = int(q_counts.index[0]), int(q_counts.iloc[0])
    q_rows = family_rows[family_rows["q"] == q]
    blend_counts = q_rows["residual_blend"].value_counts()
    residual_blend, blend_count = float(blend_counts.index[0]), int(blend_counts.iloc[0])
    q_support = float(q_count / family_count)
    q_required = float(getattr(cfg, "DEPLOYMENT_OUTER_Q_SUPPORT", 0.30))
    q_candidate_min_support = float(getattr(cfg, "DEPLOYMENT_OUTER_Q_CANDIDATE_SUPPORT", 0.10))
    supported_qs = sorted(int(value) for value, count in q_counts.items()
                         if count / family_count >= q_candidate_min_support)
    selection = "repeated_outer_kfold_consensus"
    if q_support < q_required and supported_qs:
        # q is a capacity choice rather than a separate model family.  Resolve
        # a weak q mode only among q values repeatedly observed for the winning
        # family, then prefer R2 before rank and prediction-spread diagnostics.
        eligible = summary[(summary["model"] == model_type) &
                           (summary["q"].isin(supported_qs)) &
                           (summary["residual_blend"] == residual_blend)].copy()
        if not eligible.empty:
            eligible["_compression_gap"] = np.abs(1.0 - eligible["std_ratio_mean"])
            chosen_row = eligible.sort_values(
                ["r2_mean", "spearman_mean", "rmse_mean", "_compression_gap", "q"],
                ascending=[False, False, True, True, True],
            ).iloc[0]
            q = int(chosen_row["q"])
            residual_blend = float(chosen_row["residual_blend"])
            q_count = int(q_counts[q])
            blend_count = int(((family_rows["q"] == q) &
                               (family_rows["residual_blend"] == residual_blend)).sum())
            q_support = float(q_count / family_count)
            selection = "repeated_outer_kfold_low_q_support_r2_tiebreak"
    matched = summary[(summary["model"] == model_type) & (summary["q"] == q) &
                      (summary["residual_blend"] == residual_blend)]
    if matched.empty or not bool(_deployment_quality_mask(matched, cfg).iloc[0]):
        result = _r2_guarded_deployment_fallback(summary, fallback, cfg, prefer_spread=True)
        result["deployment_selection"] = "outer_consensus_candidate_failed_numeric_gate_r2_fallback"
        result["outer_consensus_rejected_candidate"] = {
            "model": model_type, "q": q, "residual_blend": residual_blend,
        }
        result.update(consensus_metadata)
        return result

    result = matched.iloc[0].to_dict()
    result.update({"model": model_type, "q": q, "residual_blend": residual_blend,
                   "deployment_selection": selection,
                   "deployment_r2_floor_pass": True,
                   "deployment_min_r2": float(getattr(cfg, "DEPLOYMENT_MIN_R2", 0.03)),
                   "outer_q_support_within_family": q_support,
                   "outer_blend_support_within_family_q": float(blend_count / q_count),
                   "outer_q_required_support": q_required,
                   "outer_q_candidate_min_support": q_candidate_min_support,
                   "outer_q_supported_values": supported_qs,
                   "inner_candidate_winner": {
                       "model": str(fallback["model"]), "q": int(fallback["q"]),
                       "residual_blend": float(fallback["residual_blend"]),
                   }})
    result.update(consensus_metadata)
    return result


def _target_worker_config(cfg, target_workers: int):
    """Return an isolated config that shares bounded candidate budgets across targets."""
    worker_cfg = copy(cfg)
    if target_workers > 1:
        # The two targets have no shared labels or fitted state.  Preserve their
        # within-fold candidate parallelism, but allocate it from one bounded
        # total budget so the two local executors cannot oversubscribe the CPU.
        total_gp_workers = int(getattr(cfg, "PCA_TOTAL_GP_CANDIDATE_WORKERS", 8))
        worker_cfg.PCA_GP_CANDIDATE_WORKERS = max(1, total_gp_workers // target_workers)
        total_lgbm_workers = int(getattr(cfg, "LGBM_COMMITTEE_WORKERS", 8))
        worker_cfg.LGBM_COMMITTEE_WORKERS = max(1, (total_lgbm_workers + target_workers - 1) // target_workers)
    return worker_cfg


def _model_fit_settings(cfg):
    """Persist only the numerical settings used by the fitted regressors."""
    fields = (
        "LINEAR_COMMITTEE_MEMBERS", "LGBM_COMMITTEE_MEMBERS",
        "LGBM_CV_COMMITTEE_MEMBERS", "LGBM_COMMITTEE_WORKERS",
        "LGBM_RIDGE_BLEND_WEIGHT", "RESIDUAL_GP_MAX_COMPONENTS",
        "RESIDUAL_GP_INNER_FOLDS", "RESIDUAL_GP_SIGNAL_VARIANCE",
        "RESIDUAL_GP_WHITE_NOISE",
    )
    return SimpleNamespace(**{k: getattr(cfg, k) for k in fields if hasattr(cfg, k)})


def _fit_final_deployment_candidate(cfg, X_raw: pd.DataFrame, groups: np.ndarray, X_pca: np.ndarray,
                                    *, y: np.ndarray, target_index: int, selection: dict,
                                    sample_weight, residual_floor: float,
                                    residual_floor_source: str, seed_offset: int) -> PcaTargetPredictor:
    """Fit one bounded deployment candidate in the saved PCA feature space."""
    q, model_type = int(selection["q"]), str(selection["model"])
    residual_blend = float(selection.get("residual_blend", 0.0))
    model = _make_model(
        model_type, max(q, 1), cfg.RANDOM_STATE + target_index + seed_offset, _model_fit_settings(cfg),
        residual_blend=residual_blend,
    )
    input_q = _input_q(model_type, q, X_pca.shape[1])
    fit_input = X_pca[:, :input_q]
    if model_type == "lgbm":
        fit_input = pd.DataFrame(fit_input, columns=[f"PC{index + 1}" for index in range(input_q)])
    _fit_with_optional_weight(model, fit_input, y, sample_weight)
    affine = _fit_strict_affine_calibrator(
        X_raw, groups, y, q=q, model_type=model_type, cfg=cfg,
        random_state=cfg.RANDOM_STATE + 8000 + target_index + seed_offset,
        sample_weight=sample_weight, residual_blend=residual_blend,
    )
    return PcaTargetPredictor(
        model_type, q, model, float(max(residual_floor, 1e-6)), selection,
        affine, input_q, residual_floor_source=residual_floor_source,
    )


def _fit_pca_target(cfg, X_raw: pd.DataFrame, groups: np.ndarray, X_pca: np.ndarray, *, target_name: str,
                    y: np.ndarray, label: str, target_index: int, output_dir: str, sample_weight=None,
                    progress: TrainingProgressReporter | None = None):
    """Fit one independent target while preserving serial folds within that target."""
    y = np.asarray(y, dtype=float)
    if progress is not None:
        progress.update(
            "initial_candidate_selection", target_name=target_name, target_label=label,
            target_index=target_index + 1, detail="evaluating PCA dimensions and model families",
            log=True,
        )
    trace, inner_choice = evaluate_adaptive_candidates(
        X_raw, groups, y, cfg, cfg.RANDOM_STATE + target_index * 1000, sample_weight=sample_weight,
    )
    oof_mean, oof_sigma, raw_oof_mean, outer_trace = nested_group_oof(
        X_raw, groups, y, cfg, cfg.RANDOM_STATE,
        sample_weight=sample_weight, progress=progress, target_name=target_name, target_label=label,
        target_index=target_index + 1,
    )
    summary = _summarize_candidates(trace)
    try:
        chosen = _deployment_choice_from_outer_consensus(trace, outer_trace, inner_choice, cfg)
    except DeploymentQualityGateError as exc:
        target_dir = os.path.join(output_dir, label)
        os.makedirs(target_dir, exist_ok=True)
        trace.to_csv(os.path.join(target_dir, "candidate_cv_trace.csv"), index=False)
        report_path = _write_deployment_gate_failure_report(
            output_dir, target_name=target_name, label=label,
            summary=exc.summary, thresholds=exc.thresholds,
        )
        logger.error(
            "Deployment gate blocked %s; max R2=%.4f, max Spearman=%.4f, max spread=%.4f; report=%s",
            target_name,
            float(exc.summary["r2_mean"].max()),
            float(exc.summary["spearman_mean"].max()),
            float(exc.summary["std_ratio_mean"].max()),
            report_path,
        )
        raise RuntimeError(
            f"{exc}. Candidate evidence was saved to {report_path}"
        ) from exc
    residual = y - oof_mean
    floor = float(max(1.4826 * np.nanmedian(np.abs(residual - np.nanmedian(residual))), 1e-6))
    deployment_candidates = _deployment_diversity_fallback_order(summary, chosen, cfg)
    chosen = dict(chosen)
    chosen["deployment_diversity_candidates"] = deployment_candidates
    chosen["deployment_diversity_candidate_count"] = len(deployment_candidates)
    if str(chosen["model"]) == "lgbm_ridge_blend":
        chosen["lgbm_ridge_blend_weight"] = float(getattr(cfg, "LGBM_RIDGE_BLEND_WEIGHT", 0.75))
    predictor = _fit_final_deployment_candidate(
        cfg, X_raw, groups, X_pca, y=y, target_index=target_index, selection=chosen,
        sample_weight=sample_weight, residual_floor=floor,
        residual_floor_source="strict_outer_oof_mad", seed_offset=0,
    )
    candidate_predictors = [predictor]
    for rank, fallback_spec in enumerate(deployment_candidates[1:], start=1):
        fallback_selection = dict(fallback_spec)
        fallback_selection.update({
            "deployment_selection": "training_prediction_diversity_candidate",
            "deployment_fallback_rank": rank,
            "deployment_primary_candidate": predictor.deployment_candidate_id(),
        })
        if str(fallback_selection["model"]) == "lgbm_ridge_blend":
            fallback_selection["lgbm_ridge_blend_weight"] = float(
                getattr(cfg, "LGBM_RIDGE_BLEND_WEIGHT", 0.75)
            )
        candidate_predictors.append(_fit_final_deployment_candidate(
            cfg, X_raw, groups, X_pca, y=y, target_index=target_index,
            selection=fallback_selection, sample_weight=sample_weight,
            residual_floor=floor,
            residual_floor_source="nested_selection_oof_mad",
            seed_offset=100 * rank,
        ))
    training_diversity_rows = []
    target_std = float(np.std(y, ddof=1))
    selected_predictor = None
    for rank, candidate in enumerate(candidate_predictors):
        candidate_mean, _ = candidate.predict(X_pca)
        diversity = audit_prediction_diversity(
            candidate_mean, target_std=target_std, target_label=label, cfg=cfg,
            min_rows_override=2,
        )
        row = {
            "rank": rank,
            "candidate_id": candidate.deployment_candidate_id(),
            "model": candidate.model_type,
            "q": int(candidate.q),
            "residual_blend": float(candidate.selection_summary.get("residual_blend", 0.0)),
            "audit": diversity.to_dict(),
        }
        training_diversity_rows.append(row)
        if diversity.deployable:
            selected_predictor = candidate
            break
    if selected_predictor is None:
        target_dir = os.path.join(output_dir, label)
        os.makedirs(target_dir, exist_ok=True)
        trace.to_csv(os.path.join(target_dir, "candidate_cv_trace.csv"), index=False)
        report_path = _write_training_diversity_failure_report(
            output_dir, target_name=target_name, label=label, target_std=target_std,
            candidate_rows=training_diversity_rows,
        )
        logger.error(
            "Training prediction-diversity gate blocked %s; candidates=%d; report=%s",
            target_name, len(training_diversity_rows), report_path,
        )
        raise RuntimeError(
            "No OOF-qualified candidate passes the training prediction-diversity gate for "
            f"{target_name}. Candidate evidence was saved to {report_path}"
        )
    if selected_predictor is not predictor:
        primary_candidate_id = predictor.deployment_candidate_id()
        selected_predictor.selection_summary.update({
            "deployment_selection": "training_prediction_diversity_fallback",
            "deployment_primary_candidate": primary_candidate_id,
            "deployment_fallback_rank": next(
                row["rank"] for row in training_diversity_rows if row["audit"]["deployable"]
            ),
        })
    # Selection of a deployment model must never replace held-out predictions.
    selected_predictor.residual_floor = floor
    selected_predictor.residual_floor_source = "nested_selection_oof_mad"
    selected_predictor.selection_summary["oof_estimand"] = OOF_ESTIMAND
    selected_predictor.selection_summary["training_prediction_diversity_audit"] = training_diversity_rows
    selected_predictor.selection_summary["deployment_diversity_candidates"] = deployment_candidates
    selected_predictor.selection_summary["deployment_diversity_candidate_count"] = len(deployment_candidates)
    # The serialized predictor is exactly the model used by pool prediction.
    # Other training candidates are deliberately discarded after selection.
    predictor = selected_predictor
    chosen = predictor.selection_summary
    q, model_type = predictor.q, predictor.model_type
    residual_blend = float(predictor.selection_summary.get("residual_blend", 0.0))
    target_dir = os.path.join(output_dir, label)
    os.makedirs(target_dir, exist_ok=True)
    trace.to_csv(os.path.join(target_dir, "candidate_cv_trace.csv"), index=False)
    outer_trace.to_csv(os.path.join(target_dir, "outer_feature_cluster_selection_trace.csv"), index=False)
    pd.DataFrame({"mol_id": groups, "target": y, "oof_prediction": oof_mean, "raw_oof_prediction": raw_oof_mean, "model_sigma": oof_sigma,
                  "oof_reliability_sigma": np.sqrt(oof_sigma ** 2 + floor ** 2), "residual": residual,
                  "label_reliability_weight": 1.0 if sample_weight is None else sample_weight}).to_csv(
                      os.path.join(target_dir, "selected_model_oof.csv"), index=False)
    # Gate the nested selection procedure independently of the deployment fit.
    # Evidence remains available on failure, but no deployment model is written.
    from ..model_contracts import final_oof_gate_evidence
    final_gate = final_oof_gate_evidence(
        os.path.join(target_dir, "selected_model_oof.csv"), label, cfg,
    )
    final_gate["deployment_candidate_id"] = predictor.deployment_candidate_id()
    final_gate["estimand"] = OOF_ESTIMAND
    final_gate["outer_folds"] = min(int(getattr(cfg, "PCA_OUTER_FOLDS", 4)), max(2, len(y) // 12))
    final_gate["outer_repeats"] = int(getattr(cfg, "PCA_OUTER_REPEATS", 2))
    final_gate["random_state"] = int(cfg.RANDOM_STATE)
    with open(os.path.join(target_dir, "final_oof_gate.json"), "w", encoding="utf-8") as handle:
        json.dump(final_gate, handle, indent=2, allow_nan=False)
    if final_gate["status"] != "passed":
        raise RuntimeError(
            f"Final OOF deployment gate blocked {target_name}: {final_gate['failed_checks']}; "
            f"evidence={target_dir}/final_oof_gate.json"
        )
    chosen["final_oof_gate"] = final_gate
    with open(os.path.join(target_dir, "model.pkl"), "wb") as handle:
        pickle.dump(predictor, handle)
    with open(os.path.join(target_dir, "selection.json"), "w", encoding="utf-8") as handle:
        json.dump({"chosen": chosen, "model_label": MODEL_LABELS[model_type],
                   "affine_calibrator": _affine_metadata(predictor.affine_calibrator),
                   "selection_rule": "outer_family_consensus_or_oof_quality_and_diversity",
                   "outer_evaluation": OOF_ESTIMAND,
                   }, handle, indent=2, ensure_ascii=False, default=float)
    if progress is not None:
        detail = (
            f"selected {model_type}, q={q}, "
            f"lgbm_weight={getattr(cfg, 'LGBM_RIDGE_BLEND_WEIGHT', 0.75):.2f}"
            if model_type == "lgbm_ridge_blend"
            else f"selected {model_type}, q={q}, residual_blend={residual_blend:.2f}"
        )
        progress.update(
            "target_final_fit", target_name=target_name, target_label=label,
            target_index=target_index + 1, completed=1, total=1,
            detail=detail, log=True,
        )
    return target_name, label, predictor, trace, outer_trace


def train_pca_competition(cfg, X_raw: pd.DataFrame, groups: np.ndarray, y_by_target: dict[str, np.ndarray],
                          target_labels: dict[str, str], output_dir: str, *, sample_weights_by_target=None,
                          progress: TrainingProgressReporter | None = None):
    os.makedirs(output_dir, exist_ok=True)
    preprocessor = PcaInputPreprocessor(cfg.MISSING_THRESH, cfg.LOW_VARIANCE_THRESH, 0.90,
                                         _component_limit(cfg)).fit(X_raw)
    X_pca = preprocessor.transform(X_raw)
    targets, selection_traces, outer_traces = {}, {}, {}
    jobs = [
        {
            "target_name": target_name,
            "y": y,
            "label": target_labels[target_name],
            "target_index": target_index,
            "sample_weight": None if sample_weights_by_target is None else sample_weights_by_target.get(target_name),
        }
        for target_index, (target_name, y) in enumerate(y_by_target.items())
    ]
    requested_workers = int(getattr(cfg, "PCA_TARGET_WORKERS", 1))
    outer_fold_workers = int(getattr(cfg, "PCA_OUTER_FOLD_WORKERS", 1))
    if requested_workers < 1:
        raise ValueError("PCA_TARGET_WORKERS must be at least 1")
    if outer_fold_workers < 1:
        raise ValueError("PCA_OUTER_FOLD_WORKERS must be at least 1")
    if outer_fold_workers > 1 and requested_workers > 1:
        logger.info(
            "Outer-fold process pool is active; using one target dispatcher to keep the global CPU budget bounded",
        )
        requested_workers = 1
    target_workers = min(requested_workers, len(jobs))
    worker_cfg = _target_worker_config(cfg, target_workers)

    def fit_job(job):
        return _fit_pca_target(worker_cfg, X_raw, groups, X_pca, output_dir=output_dir, progress=progress, **job)

    if target_workers == 1:
        results = [fit_job(job) for job in jobs]
    else:
        logger.info(
            "Training %d independent targets concurrently; each target keeps serial outer CV, shared GP budget=%d (%d per target), LGBM workers=%d",
            target_workers, int(getattr(cfg, "PCA_TOTAL_GP_CANDIDATE_WORKERS", 8)),
            int(worker_cfg.PCA_GP_CANDIDATE_WORKERS), int(worker_cfg.LGBM_COMMITTEE_WORKERS),
        )
        # This is a scheduling boundary, not CV parallelism.  Limiting BLAS for
        # the complete two-target scope avoids hidden OpenMP oversubscription.
        with _single_blas_thread_context():
            with ThreadPoolExecutor(max_workers=target_workers, thread_name_prefix="pca-target") as executor:
                results = list(executor.map(fit_job, jobs))
    for target_name, label, predictor, trace, outer_trace in results:
        targets[label] = predictor
        selection_traces[target_name] = trace
        outer_traces[target_name] = outer_trace
    with open(os.path.join(output_dir, "pca_preprocessor.pkl"), "wb") as handle:
        pickle.dump(preprocessor, handle)
    return {"preprocessor": preprocessor, "targets": targets, "selection_traces": selection_traces,
            "outer_traces": outer_traces}


def pca_raw_feature_importance(preprocessor: PcaInputPreprocessor, predictor: PcaTargetPredictor) -> pd.DataFrame:
    component_weight = _component_weights(preprocessor, predictor)
    q_used = predictor.input_q or predictor.q
    values = np.abs(preprocessor.pca.components_[:q_used]).T @ component_weight
    return pd.DataFrame({"feature": preprocessor.input_feature_names, "importance": values,
                         "method": "PCA_projection"}).sort_values("importance", ascending=False).reset_index(drop=True)


def _component_weights(preprocessor: PcaInputPreprocessor, predictor: PcaTargetPredictor) -> np.ndarray:
    q_used = predictor.input_q or predictor.q
    if predictor.model_type == "ridge":
        return np.mean([np.abs(np.asarray(model.coef_, dtype=float)) for model in predictor.model.models], axis=0)
    if predictor.model_type == "lgbm":
        return np.mean([np.asarray(model.feature_importances_, dtype=float) for model in predictor.model.models], axis=0)
    if predictor.model_type == "lgbm_ridge_blend":
        return predictor.model.component_importance()
    return preprocessor.pca.explained_variance_ratio_[:q_used]


def explain_pca_recommendations(rec_df: pd.DataFrame, ensemble: dict,
                                X_raw_pool: pd.DataFrame, cfg,
                                output_dir: str,
                                *,
                                pca_scores: np.ndarray | None = None) -> pd.DataFrame:
    """Persist explicitly labelled PCA-projection explanation heuristics."""
    from .explainability import categorize_feature
    exp_dir = os.path.join(output_dir, "explainability"); os.makedirs(exp_dir, exist_ok=True)
    preprocessor = ensemble["preprocessor"]
    scores = (
        np.asarray(pca_scores, dtype=float)
        if pca_scores is not None
        else preprocessor.transform(X_raw_pool)
    )
    if len(scores) != len(X_raw_pool):
        raise ValueError("pca_scores must align one-to-one with X_raw_pool")
    result, top_n = rec_df.copy(), min(len(rec_df), 200)
    selected_rows = (
        result["prediction_row_index"].to_numpy(dtype=int)[:top_n]
        if "prediction_row_index" in result.columns
        else np.arange(top_n, dtype=int)
    )
    for target_index, target_name in enumerate(cfg.OBJ_COLS):
        label = cfg.TARGET_KEYS[target_index]; predictor = ensemble["targets"][label]
        importance = pca_raw_feature_importance(preprocessor, predictor)
        importance["category"] = importance["feature"].map(categorize_feature)
        importance.to_csv(
            os.path.join(exp_dir, f"{label}_pca_projected_importance.csv"),
            index=False,
        )
        weights = _component_weights(preprocessor, predictor)
        q_used = predictor.input_q or predictor.q
        contribution = (scores[selected_rows, :q_used] * weights) @ preprocessor.pca.components_[:q_used]
        positive, negative = [], []
        for row in contribution:
            positive.append(", ".join(np.asarray(preprocessor.input_feature_names)[np.argsort(row)[::-1][:4]]))
            negative.append(", ".join(np.asarray(preprocessor.input_feature_names)[np.argsort(row)[:4]]))
        prefix = "strength" if label == "strength" else "stability"
        result[f"{prefix}_pca_projection_positive_features"] = (
            positive + ["not_computed"] * (len(result) - top_n)
        )
        result[f"{prefix}_pca_projection_negative_features"] = (
            negative + ["not_computed"] * (len(result) - top_n)
        )
    result["explanation_summary"] = (
        "PCA-projection heuristic; inspect saved PCA importance and AD risk"
    )
    return result
