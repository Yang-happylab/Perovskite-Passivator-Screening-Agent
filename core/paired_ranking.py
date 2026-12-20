"""Paired training-subset refits for ranking within a Pareto gate."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config

from . import pca_ensemble as pe
from .nested_ensemble import _build_raw_training_descriptors
from .uncertainty import ApplicabilityDomainScorer

logger = logging.getLogger(__name__)
PRIORITIES = {
    "conservative": "joint_improvement_frequency",
    "exploratory": "mean_joint_gain",
}


def _training_inputs(model_dir, df, cfg):
    """Recover the exact molecule order used for the recorded outer splits."""
    from ..generation.molecule_identity import molecule_id

    frame = df.set_index(df["canonical_smiles"].map(molecule_id), verify_integrity=True)
    labels = {}
    ids = None
    for name, key in zip(cfg.OBJ_COLS, cfg.TARGET_KEYS):
        saved = pd.read_csv(
            Path(model_dir) / key / "selected_model_oof.csv",
            usecols=["mol_id", "target"], float_precision="round_trip",
        )
        order = pd.Index(saved["mol_id"])
        if not order.is_unique or (ids is not None and not order.equals(ids)):
            raise ValueError("The two OOF tables must have the same unique molecule order")
        ids = order
        y = frame.loc[ids, name].to_numpy(dtype=float)
        if not np.allclose(y, saved["target"], rtol=1e-12, atol=1e-14):
            raise ValueError(f"Training labels differ from the fitted model for {name}")
        labels[key] = y
    raw = _build_raw_training_descriptors(cfg, frame.loc[ids].reset_index(drop=True))
    return ids.to_numpy(dtype=str), raw, labels


def _paired_outcomes(strength, stability, valid):
    """Keep invalid draws in both denominators with zero contribution."""
    hit = valid & (strength > 0.0) & (stability > 1.0)
    gain = np.zeros_like(strength, dtype=float)
    gain[hit] = strength[hit] * (stability[hit] - 1.0)
    return hit, gain


def _one_refit(ix, training, labels, candidates, targets, prep_args, cfg, bounds):
    obs = training.iloc[ix]
    prep = pe.PcaInputPreprocessor(*prep_args).fit(obs)
    train_scores = prep.transform(obs)
    # Only the retained columns enter the PCA. Use their fold-local medians.
    names = prep.input_feature_names
    matrix = pd.DataFrame(candidates, columns=training.columns, copy=False)[names]
    medians = pd.Series(prep.filter_state["imputer"].statistics_, index=prep.filter_state["keep_cols"])
    valid = matrix.isna().mean(axis=1).to_numpy() <= cfg.PREDICTION_MAX_REQUIRED_FEATURE_MISSING
    scores = prep.pca.transform(prep.scaler.transform(matrix.fillna(medians)))
    means = {}
    for key, (template, seed) in targets.items():
        q = template.input_q or template.q
        if q > train_scores.shape[1]:
            raise ValueError(f"Refit cannot reproduce the selected {key} dimension {q}")
        model = pe._make_model(
            template.model_type, template.q, seed, cfg, for_cv=False,
            residual_blend=float(template.selection_summary.get("residual_blend", 0.0)),
        )
        x = train_scores[:, :q]
        fit_input = x
        if template.model_type == "lgbm":
            fit_input = pd.DataFrame(x, columns=[f"PC{i + 1}" for i in range(q)])
        model.fit(fit_input, labels[key][ix])
        mu, spread = replace(template, model=model).predict(scores)
        floor = template.residual_floor
        ad = ApplicabilityDomainScorer(k=5, threshold_percentile=95.0).fit(x).score(
            scores[:, :q], floor=floor,
        )
        sigma = np.sqrt(np.maximum(spread, 1e-8) ** 2 + floor ** 2 + ad["ad_penalty"] ** 2)
        guard = bounds[key]
        valid &= (
            (ad["ad_distance_ratio"] <= 2.0)
            & (mu >= guard["mean_lower"]) & (mu <= guard["mean_upper"])
            & (sigma <= guard["sigma_upper"])
        )
        means[key] = mu
    hit, gain = _paired_outcomes(means["strength"], means["stability"], valid)
    return valid, hit, gain


def _aggregate(valid, hit, gain):
    return pd.DataFrame({
        "paired_refits": len(valid),
        "valid_refits": valid.sum(axis=0),
        "joint_improvement_count": hit.sum(axis=0),
        "joint_improvement_frequency": hit.mean(axis=0),
        "mean_joint_gain": gain.mean(axis=0),
    })


def paired_refit_scores(model_dir, ensemble, df, raw, mol_ids, cfg, bounds, output_dir):
    """Refit both selected predictors on each shared training subset.

    Model families, dimensions, calibration and residual floors stay fixed.
    The scores describe sensitivity to fitting subsets conditional on selection.
    """
    manifest = ensemble["manifest"]
    prep = ensemble["preprocessor"]
    ids, training, labels = _training_inputs(model_dir, df, cfg)
    if len(ids) != manifest["n_training_samples"] or len(mol_ids) != len(raw):
        raise ValueError("Paired refit row count does not match the model or candidate pool")
    if set(training.columns) != set(raw.columns):
        raise ValueError("Training and candidate descriptor schemas differ")
    candidates = raw.reindex(columns=training.columns).to_numpy(dtype=float)
    folds = min(int(manifest["outer_folds"]), max(2, len(ids) // 12))
    repeats = int(manifest["validation_seeds"])
    seed = int(manifest["outer_seed"])
    if repeats < 1 or folds < 2:
        raise ValueError("Paired refits require a valid repeated KFold design")
    subsets = [ix for _, _, ix, _ in pe._repeated_kfold_splits(
        len(ids), n_splits=folds, n_repeats=repeats, random_state=seed,
    )]
    targets = {
        key: (replace(h, model=None), int(h.model.random_state))
        for key, h in ensemble["targets"].items()
    }
    prep_args = (prep.missing_thresh, prep.variance_thresh, prep.correlation_thresh, prep.max_components)
    worker_cfg = pe._outer_fold_worker_config(cfg)
    worker_cfg.LGBM_COMMITTEE_MEMBERS = int(manifest["lgbm_committee_members"])
    worker_cfg.LGBM_RIDGE_BLEND_WEIGHT = float(manifest["lgbm_ridge_blend_weight"])
    workers = max(1, min(int(cfg.PCA_OUTER_FOLD_WORKERS), len(subsets)))
    logger.info("Paired refits: %d subsets, %d candidates, %d workers", len(subsets), len(raw), workers)
    # Share the large numeric array by memory mapping, also on spawn-based hosts.
    with parallel_config(backend="loky", inner_max_num_threads=1), pe._single_blas_thread_context():
        results = Parallel(n_jobs=workers, max_nbytes="1M", mmap_mode="r")(
            delayed(_one_refit)(
                ix, training, labels, candidates, targets, prep_args, worker_cfg, bounds,
            ) for ix in subsets
        )
    valid, hit, gain = (np.stack(items) for items in zip(*results))
    inclusion = np.zeros((len(subsets), len(ids)), dtype=bool)
    for row, ix in enumerate(subsets):
        inclusion[row, ix] = True
    path = Path(output_dir) / "paired_refits.npz"
    np.savez_compressed(
        path, training_ids=ids, included=inclusion, mol_ids=np.asarray(mol_ids, dtype=str),
        valid=valid, joint_improvement=hit, joint_gain=gain,
    )
    summary = {
        "folds": folds, "repeats": repeats, "first_seed": seed, "refits": len(subsets),
        "priority": PRIORITIES, "invalid_contribution": 0,
        "strength_reference": 0.0, "stability_reference": 1.0,
        "max_required_missing": float(cfg.PREDICTION_MAX_REQUIRED_FEATURE_MISSING),
        "max_ad_ratio": 2.0,
        "fixed_predictors": {k: h.deployment_candidate_id() for k, (h, _) in targets.items()},
        "draw_file": path.name, "draw_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    return _aggregate(valid, hit, gain), summary
