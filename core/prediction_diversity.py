"""Unit-invariant deployment audit for prediction plateaus.

This guard intentionally evaluates model means only.  It uses no candidate
labels, so it can be applied to an arbitrary future screening pool without
turning pool composition into a training target.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PredictionDiversityAudit:
    """Summary of one target's deployability on an unlabeled candidate pool."""

    target_label: str
    n_predictions: int
    target_std: float
    bin_width: float
    distinct_bins: int
    max_bin_count: int
    max_bin_share: float
    min_required_rows: int
    min_required_bins: int
    max_allowed_bin_share: float
    deployable: bool
    failure_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["failure_reasons"] = list(self.failure_reasons)
        return payload


def audit_prediction_diversity(prediction_mean, *, target_std: float, target_label: str, cfg,
                               min_rows_override: int | None = None) -> PredictionDiversityAudit:
    """Check whether predictions retain enough continuous ranking resolution.

    Bins are expressed as a fixed fraction of the measured target standard
    deviation, not in display decimals.  This preserves the same behavior if a
    future target is rescaled or a training-only target transform changes.
    """
    values = np.asarray(prediction_mean, dtype=float).ravel()
    if not np.isfinite(target_std) or float(target_std) <= 0.0:
        raise ValueError(f"Prediction diversity requires a positive target std for {target_label}")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"Prediction diversity received non-finite means for {target_label}")

    fraction = float(getattr(cfg, "PREDICTION_DIVERSITY_BIN_WIDTH_TARGET_STD", 0.02))
    target_max_share_name = f"PREDICTION_DIVERSITY_MAX_BIN_SHARE_{str(target_label).upper()}"
    max_share = float(getattr(
        cfg, target_max_share_name,
        getattr(cfg, "PREDICTION_DIVERSITY_MAX_BIN_SHARE", 0.10),
    ))
    min_bins = int(getattr(cfg, "PREDICTION_DIVERSITY_MIN_DISTINCT_BINS", 20))
    min_rows = int(getattr(cfg, "PREDICTION_DIVERSITY_MIN_ROWS", 200)) \
        if min_rows_override is None else int(min_rows_override)
    if not 0.0 < fraction <= 1.0:
        raise ValueError("PREDICTION_DIVERSITY_BIN_WIDTH_TARGET_STD must be within (0, 1]")
    if not 0.0 < max_share <= 1.0:
        raise ValueError("PREDICTION_DIVERSITY_MAX_BIN_SHARE must be within (0, 1]")
    if min_bins < 2 or min_rows < 2:
        raise ValueError("Prediction diversity minimum rows and bins must both be at least 2")

    bin_width = float(target_std) * fraction
    # Keep bin identities in floating point and center them first.  The
    # independent numerical guard may subsequently exclude a few catastrophic
    # but finite predictions; converting those values to int64 here would emit
    # an overflow warning and is unnecessary for an occupancy audit.
    bin_ids = np.floor((values - np.median(values)) / bin_width)
    _, counts = np.unique(bin_ids, return_counts=True)
    n_predictions = int(values.size)
    distinct_bins = int(counts.size)
    max_bin_count = int(counts.max()) if n_predictions else 0
    observed_share = float(max_bin_count / n_predictions) if n_predictions else 1.0
    reasons: list[str] = []
    if n_predictions < min_rows:
        reasons.append("insufficient_candidate_rows")
    if distinct_bins < min_bins:
        reasons.append("too_few_normalized_prediction_bins")
    if observed_share > max_share:
        reasons.append("largest_normalized_prediction_bin_too_concentrated")
    return PredictionDiversityAudit(
        target_label=str(target_label),
        n_predictions=n_predictions,
        target_std=float(target_std),
        bin_width=bin_width,
        distinct_bins=distinct_bins,
        max_bin_count=max_bin_count,
        max_bin_share=observed_share,
        min_required_rows=min_rows,
        min_required_bins=min_bins,
        max_allowed_bin_share=max_share,
        deployable=not reasons,
        failure_reasons=tuple(reasons),
    )
