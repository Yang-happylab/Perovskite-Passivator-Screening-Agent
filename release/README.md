# Model and screening files

[中文版](README_CN.md) | [Model provenance](../MODEL_PROVENANCE.md) | [Manifest](manifests/release_manifest.json)

The 40 files include the fixed-geometry calibration, MoLlama adapter, Uni-Mol2 regression head, device bridge, predictive models and screening results. The [model provenance guide](../MODEL_PROVENANCE.md) identifies the separately obtained base models and their terms.

The predictive models use bridge-derived labels for 132 molecules. Out-of-fold estimates are conditional on these labels. Screening covered 23,688 distinct candidates. The four groups each contain ten untested candidates. The selection also includes five measured molecules. The reserve list contains 24 candidates. The paired refit archive records training subsets, validity masks, joint improvements and gains across 250 refits.

## Restore

Retrieve the Git LFS files and restore the [training data](../data/training/baseline_v1/README.md). Run the following commands from the directory containing `pool_bo/`.

```bash
python -m pool_bo.scripts.publish_release --check
python -m pool_bo.scripts.publish_release --restore --execute
python -m pool_bo.scripts.check_model_interfaces --only bo
```

The installer verifies SHA-256 hashes and requires unoccupied destinations. It restores the calibration to `data/state/fixed/calibration/`, the device-target pointer to `data/state/strength_stability/`, the models to `outputs/models/` and the screening results to `outputs/predictions/`.

## Files relative to `release/`

```text
calibration/calibration_extended.pkl
calibration/xtb_calibration.pkl
models/mollama/latest.json
models/mollama/mollama_v1/adapter/README.md
models/mollama/mollama_v1/adapter/adapter_config.json
models/mollama/mollama_v1/adapter/adapter_model.safetensors
models/mollama/mollama_v1/adapter/tokenizer.json
models/mollama/mollama_v1/adapter/tokenizer_config.json
models/mollama/releases/mollama_v1.json
models/predictive/train_v1/model_manifest.json
models/predictive/train_v1/pca_preprocessor.pkl
models/predictive/train_v1/progress.json
models/predictive/train_v1/stability/final_oof_gate.json
models/predictive/train_v1/stability/model.pkl
models/predictive/train_v1/stability/selected_model_oof.csv
models/predictive/train_v1/strength/final_oof_gate.json
models/predictive/train_v1/strength/model.pkl
models/predictive/train_v1/strength/selected_model_oof.csv
models/predictive/train_v1/training_context.json
models/predictive/train_v1/uncertainty/ad_feature_spaces.json
models/predictive/train_v1/uncertainty/ad_scorers.pkl
models/predictive/train_v1/uncertainty/residual_floor.json
models/predictive/train_v1/uncertainty/uncertainty_config.json
models/strength_stability/run_v1/bridge_manifest.json
models/strength_stability/run_v1/characterization_strength_stability.csv
models/unimol2/latest.json
models/unimol2/releases/unimol2_v1.json
models/unimol2/unimol2_v1/best.pt
models/unimol2/unimol2_v1/inference_bundle.json
models/unimol2/unimol2_v1/split_manifest.json
recommendations/run_v1/candidate_predictions_raw.csv
recommendations/run_v1/candidate_recommendation_reserve.csv
recommendations/run_v1/candidate_recommendations.csv
recommendations/run_v1/commercial_recommendation_sources.csv
recommendations/run_v1/paired_refits.npz
recommendations/run_v1/prediction_diversity_audit.json
recommendations/run_v1/prediction_numeric_guard.json
recommendations/run_v1/recommendation_selection_summary.json
recommendations/run_v1/run_manifest.json
state/strength_stability/latest_calibrated_targets.json
```
