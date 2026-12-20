# -*- coding: utf-8 -*-
"""Current adaptive-PCA predictive-model training, loading, and inference."""

import json
import logging
import os
import pickle
import time
from datetime import datetime

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _eval_nested_ensemble(model_dir, cfg):
    """Evaluate a saved nested ensemble model on calibration data."""
    from scipy.stats import spearmanr

    from .feature_extraction import FeatureExtractor
    from .pipeline_io import load_and_prepare_data
    from .training_context import validate_training_context

    validate_training_context(model_dir, cfg)
    ensemble = load_nested_ensemble_model(model_dir, cfg)
    df = load_and_prepare_data(cfg)

    smiles_list = df["canonical_smiles"].tolist()
    head_types = df[cfg.HEAD_COL].values.astype(int)
    # Build raw descriptors
    from copy import deepcopy
    cf_fe = deepcopy(cfg)
    cf_fe.FEATURE_CACHE_ENABLED = True
    fe = FeatureExtractor(cf_fe)
    desc_df, supp_df = fe._extract_raw_descriptors(smiles_list, head_types)
    merged = pd.concat([desc_df.reset_index(drop=True), supp_df.reset_index(drop=True)], axis=1)
    merged = merged.replace([np.inf, -np.inf], np.nan)
    X_desc = merged

    Y_true = df[cfg.OBJ_COLS].values.astype(np.float64)

    print("\n" + "=" * 70)
    print(f"NESTED ENSEMBLE EVALUATION")
    print(f"  Model: {model_dir}")
    print(f"  Ensemble size: {ensemble['manifest']['ensemble_size']}")
    print("=" * 70)

    for t_idx, t_name in enumerate(cfg.OBJ_COLS):
        target_label = cfg.TARGET_KEYS[t_idx]
        if target_label not in ensemble["targets"]:
            continue
        mean, sigma = predict_nested_ensemble(ensemble, X_desc, target_label)
        sp, _ = spearmanr(Y_true[:, t_idx], mean)
        print(f"\n{t_name} ({target_label}):")
        print(f"  Spearman: {sp:.4f}")
        print(f"  Mean sigma: {sigma.mean():.4f}")
        target_info = ensemble["targets"][target_label]
        print(f"  Selected PCA components: {target_info.q}")
        print(f"  Selected model: {target_info.model_type}")


def _build_raw_training_descriptors(cfg, df):
    """Build unfiltered named descriptors; filtering is fit inside model folds."""
    from copy import deepcopy
    from .feature_extraction import FeatureExtractor
    heads = df[cfg.HEAD_COL].values.astype(int)
    feature_cfg = deepcopy(cfg)
    feature_cfg.FEATURE_CACHE_ENABLED = True
    extractor = FeatureExtractor(feature_cfg)
    descriptors, supplementary = extractor._extract_raw_descriptors(
        df["canonical_smiles"].tolist(), heads)
    raw = pd.concat([descriptors.reset_index(drop=True), supplementary.reset_index(drop=True)], axis=1)
    return raw.replace([np.inf, -np.inf], np.nan)


def _write_pca_selection_diagnostics(output_dir, target_data, cfg):
    """Write model/component selection and selected-model OOF visual diagnostics."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr
    from sklearn.metrics import r2_score

    diag_dir = os.path.join(output_dir, "diagnostics", "04_model_selection")
    os.makedirs(diag_dir, exist_ok=True)
    oof_dir = os.path.join(output_dir, "diagnostics", "02_nested_oof")
    os.makedirs(oof_dir, exist_ok=True)
    for target_name, data in target_data.items():
        trace = data.get("candidate_trace")
        if trace is None or trace.empty:
            continue
        group_columns = ["model", "q"] + (["residual_blend"] if "residual_blend" in trace.columns else [])
        summary = trace.groupby(group_columns, as_index=False).agg(
            spearman=("spearman", "mean"), r2=("r2", "mean"), rmse=("rmse", "mean"))
        summary.to_csv(os.path.join(diag_dir, f"{data['target_label']}_adaptive_pca_candidates.csv"), index=False)
        outer_trace = data.get("outer_feature_cluster_trace")
        if outer_trace is not None and not outer_trace.empty:
            outer_trace.to_csv(
                os.path.join(oof_dir, f"{data['target_label']}_outer_feature_cluster_selection_trace.csv"), index=False,
            )
        fig, ax = plt.subplots(figsize=(8, 5), dpi=cfg.PLOT_DPI)
        plot_group = ["model"] + (["residual_blend"] if "residual_blend" in summary.columns else [])
        for key, sub in summary.groupby(plot_group):
            if isinstance(key, tuple):
                model, residual_blend = key
                label = f"{model} (blend={residual_blend:g})"
            else:
                label = str(key)
            ax.plot(sub["q"], sub["spearman"], marker="o", label=label)
        ax.set_xlabel("PCA components (0 = automatic sparse model)")
        ax.set_ylabel("Repeated-CV Spearman")
        ax.set_title(f"{target_name}: adaptive PCA model comparison")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(diag_dir, f"{data['target_label']}_adaptive_pca_spearman.png"),
                    dpi=cfg.PLOT_DPI, bbox_inches="tight")
        plt.close(fig)
        oof_path = os.path.join(output_dir, data["target_label"], "selected_model_oof.csv")
        if os.path.isfile(oof_path):
            oof = pd.read_csv(oof_path)
            y_true = oof["target"].to_numpy(dtype=float)
            y_pred = oof["oof_prediction"].to_numpy(dtype=float)
            finite = np.isfinite(y_true) & np.isfinite(y_pred)
            y_true, y_pred = y_true[finite], y_pred[finite]
            if len(y_true) >= 3:
                oof.to_csv(os.path.join(oof_dir, f"{data['target_label']}_selected_model_oof.csv"), index=False)
                residual = y_true - y_pred
                truth_std = float(np.std(y_true, ddof=1))
                pred_std = float(np.std(y_pred, ddof=1))
                outer_metrics = {
                    "protocol": "nested_repeated_kfold_selection_given_bridge_labels",
                    "r2": float(r2_score(y_true, y_pred)),
                    "spearman": float(spearmanr(y_true, y_pred).correlation),
                    "rmse": float(np.sqrt(np.mean(residual ** 2))),
                    "mae": float(np.mean(np.abs(residual))),
                    "truth_std": truth_std,
                    "prediction_std": pred_std,
                    "prediction_to_truth_std_ratio": pred_std / max(truth_std, 1e-12),
                    "prediction_on_truth_slope": float(np.polyfit(y_true, y_pred, 1)[0]),
                }
                with open(os.path.join(oof_dir, f"{data['target_label']}_outer_feature_cluster_metrics.json"), "w", encoding="utf-8") as handle:
                    json.dump(outer_metrics, handle, indent=2)
                fig, ax = plt.subplots(figsize=(7, 6), dpi=cfg.PLOT_DPI)
                ax.scatter(y_true, y_pred, s=cfg.SCATTER_SIZE, alpha=0.75)
                lo, hi = float(min(y_true.min(), y_pred.min())), float(max(y_true.max(), y_pred.max()))
                ax.plot([lo, hi], [lo, hi], "--", color="black", label="ideal")
                ax.set_xlabel("Experimental target")
                ax.set_ylabel("Nested selection OOF prediction")
                ax.set_title(f"{target_name}: nested selection OOF")
                ax.legend()
                ax.grid(alpha=0.3)
                fig.tight_layout()
                fig.savefig(os.path.join(oof_dir, f"{data['target_label']}_selected_model_oof_scatter.png"),
                            dpi=cfg.PLOT_DPI, bbox_inches="tight")
                plt.close(fig)


def run_nested_ensemble_training(cfg, df, output_dir, ensemble_size=50):
    """Train the active leak-resistant adaptive-PCA model competition.

    ``ensemble_size`` directly controls the production LGBM committee. Model
    uncertainty comes from committee spread (for non-GP committees), nested OOF
    residual floor, and applicability domain. Native GP variance is diagnostic
    only and never enters the deployed reliability score.
    """
    import time
    from datetime import datetime
    from .pca_ensemble import (
        OOF_ESTIMAND, MODEL_LABELS, pca_raw_feature_importance,
        TrainingProgressReporter, train_pca_competition,
    )
    from .uncertainty import ApplicabilityDomainScorer

    ensemble_size = int(ensemble_size)
    if ensemble_size < 1:
        raise ValueError("ensemble_size must be at least 1")
    cfg.LGBM_COMMITTEE_MEMBERS = ensemble_size
    cfg.LGBM_CV_COMMITTEE_MEMBERS = min(
        int(getattr(cfg, "LGBM_CV_COMMITTEE_MEMBERS", 5)), ensemble_size,
    )

    started = time.time()
    progress = TrainingProgressReporter(output_dir, target_total=len(cfg.OBJ_COLS))
    progress.update("descriptor_preparation", detail="loading cached xTB/DFT-corrected descriptors", log=True)
    raw = _build_raw_training_descriptors(cfg, df)
    progress.update("pca_model_competition", detail="descriptor preparation complete", log=True)
    from ..generation.molecule_identity import molecule_id
    fixed_kfold_index = np.asarray([molecule_id(smi) for smi in df["canonical_smiles"]])
    if len(np.unique(fixed_kfold_index)) != len(raw):
        raise ValueError("Aggregate repeated observations by molecule before KFold")
    y_by_target = {name: df[name].values.astype(float) for name in cfg.OBJ_COLS}
    target_labels = dict(zip(cfg.OBJ_COLS, cfg.TARGET_KEYS))
    trained = train_pca_competition(
        cfg, raw, fixed_kfold_index, y_by_target, target_labels, output_dir, progress=progress,
    )
    progress.update("post_fit_artifacts", detail="writing uncertainty, OOF, and explanation artifacts", log=True)
    preprocessor = trained["preprocessor"]
    pca_scores = preprocessor.transform(raw)
    scaled_features = preprocessor.transform_scaled(raw)

    target_data = {}
    residual_floors = {}
    for target_name, label in target_labels.items():
        predictor = trained["targets"][label]
        mean, model_sigma = predictor.predict(pca_scores, scaled_features)
        input_q = predictor.input_q or predictor.q
        selected = [f"PC{idx + 1}" for idx in range(input_q)]
        trace = trained["selection_traces"][target_name]
        outer_trace = trained["outer_traces"][target_name]
        target_data[target_name] = {
            "target_label": label,
            "selected_features": selected,
            "X_scaled": pca_scores[:, :input_q],
            "y": y_by_target[target_name],
            "members": [],
            "fit_prediction": mean,
            "fit_model_sigma": model_sigma,
            "family_member_count": len(getattr(predictor.model, "models", [])) or 1,
            "candidate_trace": trace,
            "outer_feature_cluster_trace": outer_trace,
            "model_selection": predictor.selection_summary,
            "model_type": predictor.model_type,
        }
        residual_floors[target_name] = predictor.residual_floor

        importance = pca_raw_feature_importance(preprocessor, predictor)
        exp_dir = os.path.join(output_dir, "diagnostics", "06_explainability")
        os.makedirs(exp_dir, exist_ok=True)
        importance.to_csv(os.path.join(exp_dir, f"{label}_pca_projected_importance.csv"), index=False)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        top = importance.head(20).iloc[::-1]
        fig, ax = plt.subplots(figsize=(9, max(5, 0.35 * len(top))), dpi=cfg.PLOT_DPI)
        ax.barh(top["feature"], top["importance"], color="steelblue")
        ax.set_xlabel("PCA-projected importance")
        ax.set_title(f"{target_name}: projected raw-descriptor importance")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        fig.savefig(os.path.join(exp_dir, f"{label}_pca_projected_importance.png"),
                    dpi=cfg.PLOT_DPI, bbox_inches="tight")
        plt.close(fig)
        if not getattr(cfg, "_no_plots", False):
            from .training_plots import plot_selected_predictor_shap
            plot_selected_predictor_shap(
                predictor, pca_scores[:, :input_q], selected, label, exp_dir, cfg,
            )

    ad_scorers = {}
    ad_spaces = {}
    for target_name, label in target_labels.items():
        predictor = trained["targets"][label]
        ad_scorers[label] = {}
        ad_spaces[label] = {}
        candidate_id = predictor.deployment_candidate_id()
        input_q = int(predictor.input_q or predictor.q)
        scorer = ApplicabilityDomainScorer(k=5, threshold_percentile=95.0)
        scorer.fit(pca_scores[:, :input_q])
        ad_scorers[label][candidate_id] = scorer
        ad_spaces[label][candidate_id] = {
            "target_name": target_name,
            "target_label": label,
            "candidate_id": candidate_id,
            "features": [f"PC{idx + 1}" for idx in range(input_q)],
            "n_features": input_q,
            "residual_floor_source": predictor.residual_floor_source,
        }
    unc_dir = os.path.join(output_dir, "uncertainty")
    os.makedirs(unc_dir, exist_ok=True)
    with open(os.path.join(unc_dir, "residual_floor.json"), "w", encoding="utf-8") as handle:
        json.dump(residual_floors, handle, indent=2)
    with open(os.path.join(unc_dir, "ad_scorers.pkl"), "wb") as handle:
        pickle.dump(ad_scorers, handle)
    with open(os.path.join(unc_dir, "ad_feature_spaces.json"), "w", encoding="utf-8") as handle:
        json.dump(ad_spaces, handle, indent=2)
    uncertainty_config = {
        "method": "target_model_sigma_plus_target_oof_floor_plus_target_ad",
        "ad_k": 5,
        "ad_threshold_percentile": 95.0,
        "ad_scope": "one saved PCA space per serialized deployment candidate",
        "blend_disagreement": "LGBM/Ridge mean disagreement when the fixed blend is selected",
    }
    with open(os.path.join(unc_dir, "uncertainty_config.json"), "w", encoding="utf-8") as handle:
        json.dump(uncertainty_config, handle, indent=2)

    from ..model_contracts import expected_predictive_contract

    manifest = {
        "version": "16.0-nested-selection",
        **expected_predictive_contract(cfg),
        "timestamp": datetime.now().isoformat(),
        "ensemble_size": ensemble_size,
        "requested_ensemble_size": ensemble_size,
        "model_type": "descriptor-only family committees: PCA Ridge, PLS-Ridge, fold-target-standardized stochastic LGBM, fixed 75/25 LGBM-Ridge blend, residual GP, residual-GP nearby-q committee; optional strict inner-OOF positive affine calibration",
        "targets": list(cfg.OBJ_COLS), "target_keys": list(cfg.TARGET_KEYS),
        "n_training_samples": len(df),
        "pca_max_components": int(getattr(cfg, "PCA_MAX_COMPONENTS", 20)),
        "outer_folds": int(getattr(cfg, "PCA_OUTER_FOLDS", 5)),
        "target_workers": int(getattr(cfg, "PCA_TARGET_WORKERS", 1)),
        "outer_fold_workers": int(getattr(cfg, "PCA_OUTER_FOLD_WORKERS", 1)),
        "total_gp_candidate_workers": int(getattr(cfg, "PCA_TOTAL_GP_CANDIDATE_WORKERS", 8)),
        "parallelism": "strict OOF outer folds run in a bounded process pool; each fold has isolated preprocessing and single-threaded candidate fits; target-level concurrency is disabled while that pool is active",
        "selection_protocol": OOF_ESTIMAND,
        "outer_seed": int(cfg.RANDOM_STATE),
        "label_scope": "conditional_on_fitted_device_bridge",
        "selected_model_by_target": {
            name: MODEL_LABELS[target_data[name]["model_type"]] for name in cfg.OBJ_COLS},
        "selected_components_by_target": {name: len(target_data[name]["selected_features"]) for name in cfg.OBJ_COLS},
        "validation_seeds": int(getattr(cfg, "PCA_OUTER_REPEATS", 50)),
        "lgbm_committee_members": int(getattr(cfg, "LGBM_COMMITTEE_MEMBERS", 50)),
        "lgbm_ridge_blend_weight": float(getattr(cfg, "LGBM_RIDGE_BLEND_WEIGHT", 0.75)),
        "label_weighting": "unweighted fit with bootstrap intervals recorded separately",
        "uncertainty_config": uncertainty_config,
        "elapsed_seconds": float(time.time() - started),
    }
    # Persist grouped OOF first so uncertainty diagnostics use the only valid
    # error estimates, rather than optimistic full-data interpolation residuals.
    _write_pca_selection_diagnostics(output_dir, target_data, cfg)
    if not getattr(cfg, "_no_plots", False):
        progress.update("diagnostic_plots", detail="rendering fit, OOF, uncertainty, and SHAP diagnostics", log=True)
        from .training_plots import generate_training_plots
        generate_training_plots(
            cfg, manifest, target_data, output_dir,
            preprocessor=preprocessor,
            selected_components_by_target=manifest["selected_components_by_target"],
        )
    progress.update("writing_manifest", detail="validating final model artifact", log=True)
    with open(os.path.join(output_dir, "model_manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
    progress.complete(detail="model_manifest.json written; artifact is ready to load")
    logger.info("Adaptive PCA model training complete in %.1fs", time.time() - started)
    return manifest


def load_nested_ensemble_model(model_dir, cfg=None):
    """Preflight and load one current-contract adaptive-PCA artifact.

    Contract validation happens before any pickle is opened. Historical model
    directories therefore remain auditable on disk, but cannot be relabelled or
    used accidentally after an identity, quantum, calibration, or feature
    contract change.
    """
    from ..model_contracts import inspect_predictive_model_dir, ModelContractError

    report = inspect_predictive_model_dir(model_dir, cfg)
    if not report.ready:
        raise ModelContractError(report.summary())
    model_dir = report.resolved_path
    with open(os.path.join(model_dir, "model_manifest.json"), encoding="utf-8") as handle:
        manifest = json.load(handle)
    with open(os.path.join(model_dir, "pca_preprocessor.pkl"), "rb") as handle:
        preprocessor = pickle.load(handle)
    targets = {}
    for label in manifest["target_keys"]:
        with open(os.path.join(model_dir, label, "model.pkl"), "rb") as handle:
            targets[label] = pickle.load(handle)
    ensemble = {"manifest": manifest, "preprocessor": preprocessor, "targets": targets}
    unc_dir = os.path.join(model_dir, "uncertainty")
    for name in ("residual_floor.json", "uncertainty_config.json"):
        path = os.path.join(unc_dir, name)
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as handle:
                ensemble[name.removesuffix(".json")] = json.load(handle)
    return ensemble


def predict_nested_ensemble(ensemble, X_desc, target_label):
    """Predict one target without any pool-time fitting or head input."""
    raw = X_desc if isinstance(X_desc, pd.DataFrame) else pd.DataFrame(X_desc)
    scores = ensemble["preprocessor"].transform(raw)
    scaled = ensemble["preprocessor"].transform_scaled(raw)
    return ensemble["targets"][target_label].predict(scores, scaled)
