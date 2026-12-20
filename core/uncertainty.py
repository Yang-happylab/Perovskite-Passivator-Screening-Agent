"""Target-specific latent-space applicability-domain scoring for BO models."""

from typing import Optional

import numpy as np
from sklearn.neighbors import NearestNeighbors


class ApplicabilityDomainScorer:
    """Fit a kNN threshold in one target's saved X-only latent space."""

    def __init__(self, k: int = 5, threshold_percentile: float = 95.0,
                 alpha_scale: Optional[float] = None):
        self.k = int(k)
        self.threshold_percentile = float(threshold_percentile)
        self.alpha_scale = alpha_scale
        self._X_train: Optional[np.ndarray] = None
        self._global_nn: Optional[NearestNeighbors] = None
        self._global_threshold: Optional[float] = None
        self._threshold: Optional[float] = None
        self.train_distances_: Optional[np.ndarray] = None
        self.threshold_: Optional[float] = None
        self.threshold_percentile_ = self.threshold_percentile

    def fit(self, X_train: np.ndarray):
        """Fit one head-independent target-space AD scorer."""
        values = np.asarray(X_train, dtype=np.float64)
        if values.ndim != 2 or len(values) < 2:
            raise ValueError("Applicability-domain fitting requires at least two 2D rows")
        if not np.isfinite(values).all():
            raise ValueError("Applicability-domain training features must be finite")
        self._X_train = values
        self._global_nn = NearestNeighbors(
            n_neighbors=min(self.k + 1, len(values)), metric="euclidean",
        ).fit(values)
        distances, _ = self._global_nn.kneighbors(values)
        leave_one_out = distances[:, 1:] if distances.shape[1] > 1 else distances
        self._global_threshold = float(np.percentile(
            leave_one_out.ravel(), self.threshold_percentile,
        ))
        self._threshold = self._global_threshold
        self.train_distances_ = leave_one_out.ravel().astype(float)
        self.threshold_ = self._global_threshold
        return self

    def score(self, X_candidate: np.ndarray, floor: float = 1.0) -> dict:
        """Return target-space AD distance, normalized distance, and penalty."""
        if self._global_nn is None or self._global_threshold is None:
            raise RuntimeError("Applicability-domain scorer is not fitted")
        values = np.asarray(X_candidate, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != self._X_train.shape[1]:
            raise ValueError("Candidate features do not match the fitted AD width")
        if not np.isfinite(values).all():
            raise ValueError("Applicability-domain candidate features must be finite")

        neighbor_distances, _ = self._global_nn.kneighbors(values)
        distances = neighbor_distances[:, 0].astype(float)
        thresholds = np.full(len(values), self._global_threshold, dtype=float)
        distance_ratio = distances / max(self._global_threshold, 1e-12)
        alpha = (
            float(self.alpha_scale)
            if self.alpha_scale is not None
            else float(floor) / max(self._global_threshold, 1e-6)
        )
        penalties = alpha * np.maximum(0.0, distances - thresholds)
        risk_levels = np.full(len(values), "low", dtype=object)
        risk_levels[distances > thresholds] = "medium"
        risk_levels[distances > 2.0 * thresholds] = "high"
        return {
            "ad_distance": distances,
            "ad_threshold": thresholds,
            "ad_distance_ratio": distance_ratio,
            "ad_penalty": penalties,
            "ad_risk_level": risk_levels,
        }
