#!/usr/bin/env python3
"""Build the maintainable first-stage Strength/Stability device bridge.

Usage:
    python -m pool_bo.scripts.build_strength_stability
    python -m pool_bo.scripts.build_strength_stability --batch-col Batch
    python -m pool_bo.scripts.build_strength_stability --bootstrap-rounds 2000
    python -m pool_bo.scripts.build_strength_stability --ridge-lambda 0.3
    python -m pool_bo.scripts.build_strength_stability --stability-definition self_retention
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT_ROOT.parent
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

from pool_bo.core.strength_stability import BRIDGE_FEATURES, run_bridge_analysis
from pool_bo.core.strength_stability_plots import save_bridge_plots
from pool_bo.paths import (
    device_data_path,
    project_path,
    strength_stability_bridge_state_path,
    strength_stability_model_root,
    training_data_path,
    versioned_output,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _portable_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    return value


def _fmt(value: Any, digits: int = 3) -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "NA"
    return f"{numeric:.{digits}f}" if math.isfinite(numeric) else "NA"


_FEATURE_LABELS = {
    "symbol_u": "I = log(PLQY)",
    "symbol_v": "R = 相对PLQY保持性",
    "symbol_d": "D = -log(XRD峰面积比 + eps)",
}


def _feature_diagnostic_lines(title: str, result: dict) -> list[str]:
    model = result["model"]
    signed = model["standardized_signed_coefficients"]
    importance = model["standardized_importance"]
    intervals = result["coefficient_interval_raw"]
    lines = [
        f"### {title}",
        "",
        "| 表征输入 | 标准化有符号系数 | 绝对贡献占比 | bootstrap原始系数p05/median/p95 | 区间跨0 |",
        "|----------|--------------------|--------------|---------------------------------|---------|",
    ]
    if not model["predictor_names"]:
        lines.append("- 已选表征项线性映射未保留有效系数。")
        return lines
    for predictor in model["predictor_names"]:
        interval = intervals.get(predictor, {})
        interval_text = (
            f"{_fmt(interval.get('p05'), 4)} / "
            f"{_fmt(interval.get('median'), 4)} / "
            f"{_fmt(interval.get('p95'), 4)}"
        )
        crosses_zero = "是" if interval.get("interval_crosses_zero") else "否"
        lines.append(
            f"| {_FEATURE_LABELS.get(predictor, predictor)} | "
            f"{_fmt(signed.get(predictor), 4)} | "
            f"{_fmt(importance.get(predictor), 3)} | "
            f"{interval_text} | {crosses_zero} |"
        )
    return lines


def _calibration_lines(title: str, result: dict) -> list[str]:
    plane = result["calibrated_plane"]
    deployment = result["deployment"]
    output_calibration = result["output_calibration"]
    output_interval = result["output_calibration_interval"]
    slope_interval = output_interval.get("slope", {})
    return [
        f"### {title} 固定器件线性校准映射",
        "",
        f"- 固定坐标: `{', '.join(plane['predictors'])}`",
        f"- 映射类型: {plane['mapping_type']}",
        f"- 拟合层级: {plane['fit_level']}",
        f"- 参数不确定性: {plane['bootstrap']}",
        f"- 映射部署状态: `{deployment['status']}`",
        f"- 当前模型: `{deployment['active_model_family'] or '无'}`",
        (
            "- 输出校准: `target_log = intercept + slope * linear_mapping_log`，"
            f"其中 slope={_fmt(output_calibration['slope'], 4)}，"
            "限制为非负以保持排序方向。"
        ),
        (
            "- 输出校准斜率 bootstrap p05/median/p95: "
            f"{_fmt(slope_interval.get('p05'), 4)} / "
            f"{_fmt(slope_interval.get('median'), 4)} / "
            f"{_fmt(slope_interval.get('p95'), 4)}"
        ),
        "- 输出策略: 使用当前全部重叠器件数据直接校准，不设置留一法部署门槛。",
    ]


def _write_summary(path: Path, manifest: dict) -> None:
    device = manifest["device"]
    bridge = manifest["bridge"]
    strength = bridge["strength"]
    stability = bridge["stability"]
    strength_metrics = strength["fit_metrics_log_scale"]
    stability_metrics = stability["fit_metrics_log_scale"]
    strength_fit_device = strength["fit_metrics_device_scale"]
    stability_fit_device = stability["fit_metrics_device_scale"]
    selected_bridge_features = ", ".join(bridge["selected_bridge_features"])
    stability_definition = device["stability_definition"]
    if stability_definition == "self_retention":
        stability_target_text = (
            "样品PCE相对于自身0 h PCE的保持率，对全部时间点做梯形积分并除以总时长。"
        )
        stability_plot_text = "样品自身0 h 归一化保持率"
        stability_interpretation_text = (
            "Stability_AUC等于1表示平均保持初始性能；小于1表示发生衰减。"
        )
    else:
        stability_target_text = (
            "样品保持率除以同批REF保持率后，对全部时间点做梯形积分并除以总时长。"
        )
        stability_plot_text = "相对于同批REF的保持率"
        stability_interpretation_text = (
            "Stability_AUC大于1表示样品比REF衰减慢，小于1表示衰减更快。"
        )
    stability_initial_signed = stability["model"][
        "standardized_signed_coefficients"
    ].get("symbol_u", float("nan"))
    stability_initial_interval = stability["coefficient_interval_raw"].get(
        "symbol_u", {}
    )
    if math.isfinite(float(stability_initial_signed)) and stability_initial_signed < 0:
        low_start_note = (
            "- 低起点警示: 自由拟合把初始PLQY学成了Stability负相关"
            + (
                "，且bootstrap区间未跨0。"
                if not stability_initial_interval.get("interval_crosses_zero", True)
                else "，但bootstrap区间跨0。"
            )
            + "这可能包含低初始值更容易表现出高保持率的统计效应，不能单独按Stability排序，必须同时检查Strength、末时刻相对REF和综合AUC。"
        )
    else:
        low_start_note = (
            "- 低起点警示: 当前初始PLQY系数未表现为负，但仍不得单独按Stability排序。"
        )
    batch_note = f"按列 `{device['batch_column']}` 进行同批REF归一化。"
    lines = [
        "# Strength与Stability第一阶段桥接报告",
        "",
        "## 数据范围",
        "",
        f"- 表征分子数: {bridge['n_characterization_rows']}",
        f"- 表征输入格式: {bridge['characterization_input_schema']}",
        f"- 标准化平均损失L2 lambda: {bridge['ridge_lambda_standardized_average_loss']}",
        f"- 进入两个目标映射的表征项: {selected_bridge_features}",
        f"- 器件分子数: {bridge['n_device_molecules']}",
        f"- 成功匹配分子数: {bridge['n_overlap_molecules']}",
        (
            "- 线性映射拟合行: "
            f"{bridge['n_overlap_device_replicates']} 条器件重复；"
            f"对应 {bridge['n_overlap_molecules']} 个分子。"
        ),
        "- 同一分子的所有器件重复共同进入 Huber-L2 拟合，bootstrap 按分子簇重采样。",
        f"- 器件时间点: {device['time_hours']}",
        f"- 批次说明: {batch_note}",
        "",
        "## 指标定义",
        "",
        "- Strength器件真值: 初始PCE相对同批REF的增益。",
        f"- Stability_AUC器件真值: {stability_target_text}",
        f"- {stability_interpretation_text}",
        "- 低起点但不下降的样品仍可能有高Stability，因此必须同时检查Strength、末时刻相对REF和综合AUC。",
        "",
        "## 桥接诊断",
        "",
        "| 桥接 | 状态 | 全数据 Spearman | 全数据 MAE | 中位数基线MAE |",
        "|------|------|----------------|-----------|----------------|",
        (
            f"| Strength | {strength['status']} | "
            f"{_fmt(strength_metrics['spearman'])} | "
            f"{_fmt(strength_metrics['mae'])} | "
            f"{_fmt(strength_metrics['baseline_mae'])} |"
        ),
        (
            f"| Stability | {stability['status']} | "
            f"{_fmt(stability_metrics['spearman'])} | "
            f"{_fmt(stability_metrics['mae'])} | "
            f"{_fmt(stability_metrics['baseline_mae'])} |"
        ),
        "",
        "以上MAE均在对数器件目标尺度上。相对于全部重叠器件分子的中位数基线:",
        "",
        "### 器件原始尺度的拟合质量",
        "",
        "| 目标 | 全数据拟合 R2 | 全数据 Spearman | 全数据 RMSE | 全数据 MAE |",
        "|------|----------------|------------------|------------|-----------|",
        (
            f"| Strength | {_fmt(strength_fit_device['r2'])} | "
            f"{_fmt(strength_fit_device['spearman'])} | "
            f"{_fmt(strength_fit_device['rmse'])} | "
            f"{_fmt(strength_fit_device['mae'])} |"
        ),
        (
            f"| Stability_AUC | {_fmt(stability_fit_device['r2'])} | "
            f"{_fmt(stability_fit_device['spearman'])} | "
            f"{_fmt(stability_fit_device['rmse'])} | "
            f"{_fmt(stability_fit_device['mae'])} |"
        ),
        "",
        "这里的指标描述当前全部器件重复上的校准拟合；新增器件后会用全部重叠重复重新拟合。",
        "",
        (
            "- Strength: 当前数值映射"
            + (
                "优于中位数基线。"
                if strength_metrics["mae"] < strength_metrics["baseline_mae"]
                else "未优于中位数基线。"
            )
        ),
        (
            "- Stability: 当前数值映射"
            + (
                "优于中位数基线；"
                if stability_metrics["mae"] < stability_metrics["baseline_mae"]
                else "未优于中位数基线；"
            )
            + (
                "排序方向为正。"
                if stability_metrics["spearman"] > 0
                else "排序方向为负或无明显排序。"
            )
        ),
        "",
        "## 表征变量与拟合边界",
        "",
        "脚本使用固定的已选表征项线性映射，不搜索公式。可从I=log(PLQY)、R=log(Aged-PLQY/(PLQY*Aged-REF))、D=-log(XRD_ratio+eps)中选择进入Strength和Stability_AUC的项；系数不限制正负。`Aged-REF`不作为直接输入，只参与R的本批REF老化校正。",
        "每次直接用全部重叠器件重复拟合一张Huber-L2线性映射，再以`target_log = intercept + slope * linear_mapping_log`做仅两参数的输出校准。slope限制为非负，因此只校正预测幅度而不反转原有排序；参数bootstrap按分子簇重采样，并保留被抽中分子的全部重复。",
        "",
        *_calibration_lines("Strength", strength),
        "",
        *_calibration_lines("Stability", stability),
        "",
        *_feature_diagnostic_lines("Strength", strength),
        "",
        *_feature_diagnostic_lines("Stability", stability),
        "",
        "有符号系数只表示当前小样本条件关联。表征量彼此相关时，不能把单个系数解释为独立机制或因果贡献。",
        low_start_note,
        "",
        "状态`calibrated`表示已按当前全部器件数据完成校准；新增器件后重新运行同一命令即可更新系数。",
        "bootstrap区间只反映分子重抽样下映射参数的不确定性，不是单个器件的完整预测区间。",
        "",
        "## 输出用途",
        "",
        "- `device_replicate_metrics.csv`: 每个器件重复的归一化指标，包括自身保持率和相对于同批 REF 的保持率。",
        "- `device_molecule_summary.csv`: 分子级稳健汇总和重复误差，含两种稳定性AUC口径。",
        "- `bridge_overlap.csv`: 分子中位数汇总、全数据拟合值和分子标识。",
        "- `bridge_replicate_overlap.csv`: 每条器件重复的实测值、原始线性映射值、非负斜率输出校准后的预测值和拟合残差。",
        "- `characterization_strength_stability.csv`: 全部表征分子的正式Strength和Stability_AUC校准值及bootstrap区间。",
        "- `bridge_manifest.json`: 公式、模型系数、全数据拟合指标、输入哈希和数据版本。",
        "- `plots/01_calibrated_fit_observed_vs_predicted.png`: 已选I/R/D项线性映射经非负斜率输出校准后的重复级拟合图；每个分子固定一种颜色，半透明圆点为所有器件重复，不透明菱形为同色分子中位数，标题标注分子数和重复数。",
        "- `plots/02_standardized_coefficients.png`: 已选表征项的标准化有符号系数，仅作关联诊断。",
        f"- `plots/03_device_stability_curves.png`: {stability_plot_text}稳定性点线图；同分子同色，半透明线为全部器件重复，实线为分子平均轨迹，右侧图例标注各分子的平均Stability_AUC。",
        "",
        "原始training_data.csv和device_data.csv没有被修改。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build device-calibrated Strength and Stability_AUC targets."
    )
    parser.add_argument(
        "--training-data",
        default=None,
        help="Raw characterization CSV/XLSX path relative to the project root.",
    )
    parser.add_argument(
        "--device-data",
        default=None,
        help="Wide device CSV/XLSX path relative to the project root.",
    )
    parser.add_argument(
        "--batch-col",
        default=None,
        help="Optional batch column. Auto-detects Batch/batch/batch_id when omitted.",
    )
    parser.add_argument(
        "--stability-definition",
        choices=("self_retention", "vs_ref"),
        default="vs_ref",
        help=(
            "Stability_AUC definition: vs_ref (default) or the sample-only "
            "self_retention alternative."
        ),
    )
    parser.add_argument(
        "--bridge-features",
        nargs="+",
        type=str.upper,
        choices=BRIDGE_FEATURES,
        default=list(BRIDGE_FEATURES),
        metavar="{I,R,D}",
        help=(
            "Selected mapping terms shared by Strength and Stability_AUC. "
            "Default: I R D."
        ),
    )
    parser.add_argument(
        "--bootstrap-rounds",
        type=int,
        default=1000,
        help="Molecule-level bootstrap rounds for bridge intervals.",
    )
    parser.add_argument("--seed", type=int, default=20260722)
    parser.add_argument("--check-inputs", action="store_true",
                        help="Validate input rows, batch references and overlap without fitting or writing")
    parser.add_argument("--no-activate", action="store_true",
                        help="Write run-local target state without changing active targets or latest")
    parser.add_argument("--xrd-epsilon", type=float, default=1e-6)
    parser.add_argument(
        "--ridge-lambda",
        type=float,
        default=0.3,
        help="Fixed L2 lambda on standardized average loss (default: 0.3).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Explicit output directory. By default, create the next run_vN directory.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    training_path = project_path(args.training_data) if args.training_data else training_data_path()
    device_path = project_path(args.device_data) if args.device_data else device_data_path()
    if not training_path.is_file():
        print(f"[FAIL] training data not found: {_portable_path(training_path)}")
        return 2
    if not device_path.is_file():
        print(f"[FAIL] device data not found: {_portable_path(device_path)}")
        return 2
    if args.bootstrap_rounds < 0:
        print("[FAIL] --bootstrap-rounds must be non-negative")
        return 2
    if args.ridge_lambda < 0:
        print("[FAIL] --ridge-lambda must be non-negative")
        return 2

    try:
        input_hashes = {
            "training_data": _sha256(training_path),
            "device_data": _sha256(device_path),
        }
    except OSError as error:
        print(f"[FAIL] cannot read an input file consistently: {error}")
        return 1

    issues = []
    if args.check_inputs:
        from pool_bo.core.strength_stability import prepare_bridge_inputs
        try:
            training, device, count = prepare_bridge_inputs(
                training_path, device_path, batch_column=args.batch_col,
                bridge_features=args.bridge_features, issues=issues,
            )
        except (ValueError, OSError) as error:
            print(json.dumps({"ready": False, "reason": str(error), "issues": issues}, ensure_ascii=False))
            return 1
        print(json.dumps({"ready": True, "training": len(training), "device": len(device),
                          "overlap": count, "issues": issues}, ensure_ascii=False))
        return 0

    def write_issues():
        if issues:
            path = output_dir / "input_issues.csv"
            with path.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["table", "row", "ID", "action", "reason"])
                writer.writeheader()
                writer.writerows(issues)
            print(f"Input details: {_portable_path(path)}")

    if args.output_dir:
        output_dir = project_path(args.output_dir)
        output_root = output_dir.parent
        try:
            output_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            print(f"[FAIL] output directory already exists: {_portable_path(output_dir)}")
            return 2
    else:
        output_root = strength_stability_model_root()
        output_dir = versioned_output(output_root)

    try:
        (
            replicate_metrics,
            device_summary,
            predictions,
            overlap,
            manifest,
        ) = run_bridge_analysis(
            training_path,
            device_path,
            batch_column=args.batch_col,
            stability_definition=args.stability_definition,
            bootstrap_rounds=args.bootstrap_rounds,
            seed=args.seed,
            xrd_epsilon=args.xrd_epsilon,
            ridge_lambda=args.ridge_lambda,
            bridge_features=args.bridge_features, input_issues=issues,
        )
        plot_paths = save_bridge_plots(
            output_dir / "plots", overlap, manifest["bridge"]
        )
        final_hashes = {
            "training_data": _sha256(training_path),
            "device_data": _sha256(device_path),
        }
        if final_hashes != input_hashes:
            raise RuntimeError(
                "an input file changed while the bridge was running; rerun after saving"
            )
    except Exception as error:
        write_issues()
        try:
            output_dir.rmdir()
        except OSError:
            pass
        print(f"[FAIL] {type(error).__name__}: {error}")
        return 1

    write_issues()
    manifest["run"] = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "training_data": _portable_path(training_path),
        "device_data": _portable_path(device_path),
        "training_data_sha256": input_hashes["training_data"],
        "device_data_sha256": input_hashes["device_data"],
        "output_dir": _portable_path(output_dir),
        "seed": int(args.seed),
        "ridge_lambda": float(args.ridge_lambda),
        "stability_definition": args.stability_definition,
        "bridge_features": list(args.bridge_features),
        "plots": [_portable_path(path) for path in plot_paths],
    }

    replicate_metrics.to_csv(
        output_dir / "device_replicate_metrics.csv", index=False, encoding="utf-8-sig"
    )
    device_summary.to_csv(
        output_dir / "device_molecule_summary.csv", index=False, encoding="utf-8-sig"
    )
    overlap.drop(columns=["_id_key"], errors="ignore").to_csv(
        output_dir / "bridge_overlap.csv", index=False, encoding="utf-8-sig"
    )
    replicate_overlap = overlap.attrs.get("replicate_overlap")
    if replicate_overlap is not None:
        replicate_overlap.drop(columns=["_id_key"], errors="ignore").to_csv(
            output_dir / "bridge_replicate_overlap.csv",
            index=False,
            encoding="utf-8-sig",
        )
    predictions.drop(columns=["_id_key"], errors="ignore").to_csv(
        output_dir / "characterization_strength_stability.csv",
        index=False,
        encoding="utf-8-sig",
    )
    (output_dir / "bridge_manifest.json").write_text(
        json.dumps(_json_safe(manifest), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_summary(output_dir / "summary.md", manifest)
    output_root.mkdir(parents=True, exist_ok=True)
    if not args.no_activate:
        (output_root / "latest_run.txt").write_text(
            _portable_path(output_dir) + "\n", encoding="utf-8"
        )
    active_state_path = (output_dir / "target_state.json" if args.no_activate
                         else strength_stability_bridge_state_path())
    active_state_path.parent.mkdir(parents=True, exist_ok=True)
    previous_active_state = None
    if active_state_path.is_file():
        history_dir = versioned_output(active_state_path.parent / "history", "targets")
        previous_active_state = history_dir / active_state_path.name
        shutil.copy2(active_state_path, previous_active_state)
    bridge_feature_args = " ".join(args.bridge_features)
    active_state = {
        "schema_version": "strength_stability_active_targets_v1",
        "created_at": manifest["run"]["created_at"],
        "target_asset": _portable_path(
            output_dir / "characterization_strength_stability.csv"
        ),
        "bridge_manifest": _portable_path(output_dir / "bridge_manifest.json"),
        "training_data": manifest["run"]["training_data"],
        "training_data_sha256": input_hashes["training_data"],
        "device_data": manifest["run"]["device_data"],
        "device_data_sha256": input_hashes["device_data"],
        "stability_definition": args.stability_definition,
        "bridge_features": list(args.bridge_features),
        "rollback_command": (
            "python -m pool_bo.scripts.build_strength_stability "
            "--stability-definition vs_ref "
            f"--bridge-features {bridge_feature_args}"
            if args.stability_definition == "self_retention"
            else "python -m pool_bo.scripts.build_strength_stability "
            "--stability-definition self_retention "
            f"--bridge-features {bridge_feature_args}"
        ),
        "previous_active_state": (
            _portable_path(previous_active_state)
            if previous_active_state is not None
            else None
        ),
    }
    active_state_path.write_text(
        json.dumps(active_state, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if not args.no_activate:
        (output_dir / "target_state.json").write_text(
            json.dumps(active_state, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    bridge = manifest["bridge"]
    print(
        "[PASS] device metrics: "
        f"rows={manifest['device']['device_rows']} "
        f"device_molecules={bridge['n_device_molecules']} "
        f"overlap_molecules={bridge['n_overlap_molecules']} "
        f"replicates={bridge['n_overlap_device_replicates']}"
    )
    for name in ("strength", "stability"):
        result = bridge[name]
        metrics = result["fit_metrics_log_scale"]
        device_metrics = result["fit_metrics_device_scale"]
        print(
            f"[PASS] {name}: status={result['status']} "
            f"mapping={result['deployment']['status']} "
            f"fit_r2={_fmt(device_metrics['r2'])} "
            f"fit_spearman={_fmt(metrics['spearman'])} "
            f"fit_rmse={_fmt(device_metrics['rmse'])} "
            f"fit_mae={_fmt(device_metrics['mae'])} "
            f"spread_ratio={_fmt(device_metrics['prediction_spread_ratio'])}"
        )
    print(f"[PASS] outputs: {_portable_path(output_dir)}")
    print(f"[PASS] target state: {_portable_path(active_state_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
