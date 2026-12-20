# 模型与筛选文件

[English](README.md) | [模型来源](../MODEL_PROVENANCE_CN.md) | [文件清单](manifests/release_manifest.json)

共 40 个文件，涵盖固定构象校准参数、MoLlama 适配器、Uni-Mol2 回归头、器件桥接、预测模型和筛选结果。[模型来源说明](../MODEL_PROVENANCE_CN.md)列出了需另行获取的基座模型及相关条款。

预测模型使用 132 个分子的器件桥接标签。折外估计以这些已拟合的标签为条件。本次筛选覆盖 23,688 个不同候选。四组各入选 10 个未测试分子，另有 5 个已测试分子入选，候补名单包含 24 个分子。配对重拟合归档记录了 250 次重拟合的训练子集、有效性掩码、联合改善标记及增益。

## 恢复

获取 Git LFS 文件并恢复[训练数据](../data/training/baseline_v1/README_CN.md)后，从包含 `pool_bo/` 的目录执行以下命令。

```bash
python -m pool_bo.scripts.publish_release --check
python -m pool_bo.scripts.publish_release --restore --execute
python -m pool_bo.scripts.check_model_interfaces --only bo
```

恢复程序逐项核验 SHA-256，目标文件如已存在则停止。校准参数恢复至 `data/state/fixed/calibration/`，器件目标指针恢复至 `data/state/strength_stability/`，模型恢复至 `outputs/models/`，筛选结果恢复至 `outputs/predictions/`。

## 相对于 `release/` 的文件路径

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
