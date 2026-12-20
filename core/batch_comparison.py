"""Prepare or execute an isolated two-scope experiment-batch comparison.

The default action only snapshots validated inputs.  Scientific bridge fitting,
model training, and candidate prediction require the explicit ``--execute``
flag.  Every run uses a new directory and never activates a global target state.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any, Iterable

from ..paths import (
    next_output_name,
    OUTPUTS_ROOT,
    PROJECT_ROOT,
    calibration_asset_path,
    commercial_catalog_records_path,
    commercial_molecules_path,
    device_data_path,
    repair_manual_curation_path,
    repair_registry_path,
    shared_quantum_cache_path,
    source_cache_path,
    training_data_path,
    virtual_library_path,
)


SCHEMA_VERSION = "batch_comparison_v1"
SCENARIOS = (("batch1", ("1",)), ("batch1_2", ("1", "2")))
TARGET_KEYS = ("strength", "stability")


class ComparisonError(RuntimeError):
    """Raised when comparison inputs or preserved artifacts are invalid."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _source_entry(path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        return {"path": str(resolved), "exists": False, "sha256": None, "bytes": None}
    return {
        "path": str(resolved),
        "exists": True,
        "sha256": _sha256(resolved),
        "bytes": resolved.stat().st_size,
    }


def _candidate_sources() -> dict[str, dict[str, Any]]:
    quantum_cache = shared_quantum_cache_path()
    paths = {
        "virtual_library": virtual_library_path(),
        "shared_quantum_cache": quantum_cache,
        "shared_quantum_cache_wal": Path(str(quantum_cache) + "-wal"),
        "commercial_molecules": commercial_molecules_path(),
        "commercial_catalog_records": commercial_catalog_records_path(),
        "pubchem_source_cache": source_cache_path("pubchem_filtered.json"),
        "chemspider_source_cache": source_cache_path("chemspider_filtered.json"),
        "mollama_source_cache": source_cache_path("mollama_generated.json"),
        "rgroup_source_cache": source_cache_path("rgroup_generated.json"),
        "repair_registry": repair_registry_path(),
        "repair_manual_curation": repair_manual_curation_path(),
        "xtb_calibration": calibration_asset_path("xtb_calibration.pkl"),
        "xtb_calibration_extended": calibration_asset_path("calibration_extended.pkl"),
        "runtime_config": PROJECT_ROOT / "config.py",
    }
    return {name: _source_entry(path) for name, path in paths.items()}


def _assert_sources_unchanged(expected: dict[str, dict[str, Any]]) -> None:
    changed = []
    for name, old in expected.items():
        current = _source_entry(Path(old["path"]))
        if (current["exists"], current["sha256"], current["bytes"]) != (
            old["exists"], old["sha256"], old["bytes"]
        ):
            changed.append(name)
    if changed:
        raise ComparisonError(
            "candidate/source inputs changed after preparation: " + ", ".join(changed)
        )


def _read_batched_csv(
    path: Path,
    *,
    batch_column: str,
    required_columns: tuple[str, ...],
    label: str,
) -> tuple[list[str], list[list[str]], int]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.reader(handle))
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        raise ComparisonError(f"cannot read {label} CSV: {error}") from error
    if not rows:
        raise ComparisonError(f"{label} CSV is empty")
    header = rows[0]
    missing = [name for name in required_columns if name not in header]
    if missing:
        raise ComparisonError(f"{label} CSV is missing columns: " + ", ".join(missing))
    if any(header.count(name) != 1 for name in required_columns):
        raise ComparisonError(f"{label} CSV has ambiguous identity or batch columns")
    batch_index = header.index(batch_column)
    width = len(header)
    data = []
    observed_batches: set[str] = set()
    for line_number, row in enumerate(rows[1:], start=2):
        if len(row) != width:
            raise ComparisonError(
                f"{label} CSV row {line_number} has {len(row)} fields; expected {width}"
            )
        batch = row[batch_index].strip()
        if batch not in {"1", "2"}:
            raise ComparisonError(
                f"{label} CSV row {line_number} has invalid batch {batch!r}; expected 1 or 2"
            )
        observed_batches.add(batch)
        data.append(row)
    if observed_batches != {"1", "2"}:
        absent = sorted({"1", "2"} - observed_batches)
        raise ComparisonError(f"{label} CSV is missing required batch(es): " + ", ".join(absent))
    return header, data, batch_index


def _read_training(path: Path) -> tuple[list[str], list[list[str]], int]:
    header, data, batch_index = _read_batched_csv(
        path, batch_column="batch", required_columns=("batch", "ID", "smiles"),
        label="training",
    )
    id_index = header.index("ID")
    smiles_index = header.index("smiles")
    ids: set[str] = set()
    smiles_batches: dict[str, set[str]] = {}
    for line_number, row in enumerate(data, start=2):
        batch = row[batch_index].strip()
        identifier = row[id_index].strip()
        smiles = row[smiles_index].strip()
        if not identifier:
            raise ComparisonError(f"training CSV row {line_number} has a missing ID")
        if identifier in ids:
            raise ComparisonError(f"training CSV has duplicate ID: {identifier}")
        if not smiles:
            raise ComparisonError(f"training CSV row {line_number} has a missing smiles value")
        ids.add(identifier)
        smiles_batches.setdefault(smiles, set()).add(batch)
    cross_batch = sorted(smiles for smiles, batches in smiles_batches.items() if len(batches) > 1)
    if cross_batch:
        raise ComparisonError(
            "the same smiles occurs across experiment batches: " + ", ".join(cross_batch[:5])
        )
    return header, data, batch_index


def _read_device(path: Path, batch_column: str) -> tuple[list[str], list[list[str]], int]:
    header, data, batch_index = _read_batched_csv(
        path, batch_column=batch_column, required_columns=(batch_column, "ID"),
        label="device",
    )
    id_index = header.index("ID")
    for batch in ("1", "2"):
        selected = [row for row in data if row[batch_index].strip() == batch]
        if not selected:
            raise ComparisonError(f"device CSV batch {batch} has no rows")
        if not any(row[id_index].strip().upper() == "REF" for row in selected):
            raise ComparisonError(f"device CSV batch {batch} has no REF row")
    return header, data, batch_index


def _snapshot_training(
    destination: Path,
    header: list[str],
    rows: Iterable[list[str]],
    batch_index: int,
    included_batches: tuple[str, ...],
) -> tuple[list[str], int]:
    selected = [row for row in rows if row[batch_index].strip() in included_batches]
    id_index = header.index("ID")
    with destination.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\r\n")
        writer.writerow(header)
        writer.writerows(selected)
    return [row[id_index].strip() for row in selected], len(selected)


def _snapshot_rows(
    destination: Path,
    header: list[str],
    rows: Iterable[list[str]],
    batch_index: int,
    included_batches: tuple[str, ...],
) -> int:
    selected = [row for row in rows if row[batch_index].strip() in included_batches]
    with destination.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\r\n")
        writer.writerow(header)
        writer.writerows(selected)
    return len(selected)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare or execute isolated batch-1 and cumulative batch-1+2 comparisons."
    )
    parser.add_argument("--training-data", default=None)
    parser.add_argument("--device-data", default=None,
                        help="Shared/current device CSV; defaults to data/inputs/device_data.csv")
    parser.add_argument("--device-batch-col", default="Batch",
                        help="Device experiment-batch column (default: Batch)")
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--execute", action="store_true",
                        help="Run bridge, nested training, and prediction for both scenarios")
    return parser.parse_args(argv)


def _resolve(value: str | None, default: Path) -> Path:
    if value is None:
        return default.resolve()
    candidate = Path(value).expanduser()
    return (candidate if candidate.is_absolute() else PROJECT_ROOT / candidate).resolve()


def _scenario_commands(scenario_dir: Path, device_batch_column: str) -> list[list[str]]:
    csv_path = scenario_dir / "inputs" / "training_data.csv"
    device_path = scenario_dir / "inputs" / "device_data.csv"
    bridge_run = scenario_dir / "bridge"
    target_state = bridge_run / "target_state.json"
    model_dir = scenario_dir / "model"
    predictions_dir = scenario_dir / "predictions"
    return [
        [sys.executable, "-m", "pool_bo.scripts.build_strength_stability",
         "--training-data", str(csv_path), "--device-data", str(device_path),
         "--batch-col", device_batch_column,
         "--output-dir", str(bridge_run), "--no-activate"],
        [sys.executable, "-m", "pool_bo.core.train_model", "--csv", str(csv_path),
         "--output-dir", str(model_dir), "--target-state", str(target_state),
         "--nested-ensemble"],
        [sys.executable, "-m", "pool_bo.core.run_pipeline", "--csv", str(csv_path),
         "--output-dir", str(predictions_dir), "--target-state", str(target_state),
         "--model-dir", str(model_dir)],
    ]


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _oof_metrics(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not {"target", "oof_prediction"}.issubset(reader.fieldnames):
            return None
        pairs = []
        for row in reader:
            try:
                actual = float(row["target"])
                predicted = float(row["oof_prediction"])
            except (TypeError, ValueError):
                continue
            if math.isfinite(actual) and math.isfinite(predicted):
                pairs.append((actual, predicted))
    if not pairs:
        return None
    errors = [predicted - actual for actual, predicted in pairs]
    mean_actual = sum(actual for actual, _ in pairs) / len(pairs)
    denominator = sum((actual - mean_actual) ** 2 for actual, _ in pairs)
    numerator = sum(error * error for error in errors)
    return {
        "source": str(path.resolve()),
        "n": len(pairs),
        "mae": sum(abs(error) for error in errors) / len(errors),
        "rmse": math.sqrt(numerator / len(errors)),
        "r2": (1.0 - numerator / denominator) if denominator else None,
    }


def _find_prediction_run(predictions_dir: Path) -> Path | None:
    matches = sorted(predictions_dir.glob("run_*/run_manifest.json"))
    if len(matches) != 1:
        return None
    return matches[0].parent


def _prediction_rows(run_dir: Path | None) -> dict[str, dict[str, float]]:
    if run_dir is None:
        return {}
    path = run_dir / "candidate_predictions_raw.csv"
    if not path.is_file():
        return {}
    result: dict[str, dict[str, float]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            mol_id = str(row.get("mol_id", "")).strip()
            if not mol_id:
                continue
            values: dict[str, float] = {}
            for target in TARGET_KEYS:
                try:
                    value = float(row[f"pred_{target}_mean"])
                except (KeyError, TypeError, ValueError):
                    continue
                if math.isfinite(value):
                    values[target] = value
            result[mol_id] = values
    return result


def _bridge_label_rows(scenario_dir: Path) -> dict[str, dict[str, float]]:
    path = scenario_dir / "bridge" / "characterization_strength_stability.csv"
    if not path.is_file():
        return {}
    result: dict[str, dict[str, float]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            identifier = str(row.get("ID", "")).strip()
            if not identifier:
                continue
            values: dict[str, float] = {}
            for column in ("Strength", "Stability_AUC"):
                try:
                    value = float(row[column])
                except (KeyError, TypeError, ValueError):
                    continue
                if math.isfinite(value):
                    values[column] = value
            result[identifier] = values
    return result


def _paired_deltas(
    left: dict[str, dict[str, float]],
    right: dict[str, dict[str, float]],
    fields: Iterable[str],
) -> dict[str, Any] | None:
    if not left and not right:
        return None
    intersection = sorted(set(left) & set(right))
    deltas: dict[str, Any] = {}
    for field in fields:
        values = [right[key][field] - left[key][field] for key in intersection
                  if field in left[key] and field in right[key]]
        deltas[field] = {
            "n_paired": len(values),
            "batch1_2_minus_batch1_mean": sum(values) / len(values) if values else None,
            "batch1_2_minus_batch1_min": min(values) if values else None,
            "batch1_2_minus_batch1_max": max(values) if values else None,
        }
    return {
        "intersection_ids": len(intersection),
        "only_batch1_ids": len(set(left) - set(right)),
        "only_batch1_2_ids": len(set(right) - set(left)),
        "fields": deltas,
    }


def _build_comparison(run_root: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    comparison: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": _now(),
        "interpretation": (
            "OOF metrics are scenario-internal diagnostics conditional on each scenario's fitted "
            "bridge labels. Label and candidate deltas use shared identifiers only and are "
            "descriptive, not held-out batch-2 performance."
        ),
        "limitations": [
            "This workflow does not provide a true held-out batch-2 evaluation.",
            "Listed candidate, quantum, calibration, and config files receive before/after integrity checks but are not copied as historical snapshots.",
            "Shared device records still produce a separate scenario-specific bridge fit for each training scope.",
        ],
        "scenarios": {},
        "paired_bridge_label_deltas": None,
        "paired_candidate_prediction_deltas": None,
    }
    prediction_sets: dict[str, dict[str, dict[str, float]]] = {}
    bridge_sets: dict[str, dict[str, dict[str, float]]] = {}
    for name, _ in SCENARIOS:
        scenario_dir = run_root / name
        model_manifest = _load_json(scenario_dir / "model" / "model_manifest.json")
        prediction_run = _find_prediction_run(scenario_dir / "predictions")
        run_manifest = _load_json(prediction_run / "run_manifest.json") if prediction_run else None
        oof = {
            target: _oof_metrics(scenario_dir / "model" / target / "selected_model_oof.csv")
            for target in TARGET_KEYS
        }
        comparison["scenarios"][name] = {
            "status": manifest["scenarios"][name]["status"],
            "training_rows": manifest["scenarios"][name]["training_rows"],
            "model_manifest": model_manifest,
            "oof_metrics": oof,
            "prediction_run_dir": str(prediction_run.resolve()) if prediction_run else None,
            "prediction_run_manifest": run_manifest,
        }
        prediction_sets[name] = _prediction_rows(prediction_run)
        bridge_sets[name] = _bridge_label_rows(scenario_dir)
    comparison["paired_bridge_label_deltas"] = _paired_deltas(
        bridge_sets["batch1"], bridge_sets["batch1_2"], ("Strength", "Stability_AUC")
    )
    left = prediction_sets["batch1"]
    right = prediction_sets["batch1_2"]
    paired_predictions = _paired_deltas(left, right, TARGET_KEYS)
    if paired_predictions is not None:
        comparison["paired_candidate_prediction_deltas"] = {
            "intersection_mol_ids": paired_predictions.pop("intersection_ids"),
            "only_batch1_mol_ids": paired_predictions.pop("only_batch1_ids"),
            "only_batch1_2_mol_ids": paired_predictions.pop("only_batch1_2_ids"),
            "targets": paired_predictions.pop("fields"),
        }
    return comparison


def _write_comparison(run_root: Path, manifest: dict[str, Any]) -> None:
    comparison = _build_comparison(run_root, manifest)
    _write_json(run_root / "comparison.json", comparison)
    lines = [
        "# Experiment batch comparison", "",
        "[中文](comparison_CN.md)", "",
        comparison["interpretation"], "",
        "| Scenario | Training rows | Status | Prediction run |",
        "|---|---:|---|---|",
    ]
    for name, _ in SCENARIOS:
        item = comparison["scenarios"][name]
        lines.append(
            f"| {name} | {item['training_rows']} | {item['status']} | "
            f"{item['prediction_run_dir'] or 'not available'} |"
        )
    lines.extend(["", "No cross-scenario score is reported unless its source artifact exists.", "",
                  "## Limitations", ""])
    lines.extend(f"- {text}" for text in comparison["limitations"])
    (run_root / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    chinese_lines = [
        "# 实验批次比较", "",
        "[English](comparison.md)", "",
        "OOF 指标是以各场景独立拟合的桥接标签为条件的场景内诊断。桥接标签和候选预测差值仅比较共同标识，不能解释为批次 2 的端到端留出验证。", "",
        "| 场景 | 训练行数 | 状态 | 预测运行目录 |",
        "|---|---:|---|---|",
    ]
    for name, _ in SCENARIOS:
        item = comparison["scenarios"][name]
        chinese_lines.append(
            f"| {name} | {item['training_rows']} | {item['status']} | "
            f"{item['prediction_run_dir'] or '尚不可用'} |"
        )
    chinese_lines.extend([
        "", "只有在来源结果文件存在时才报告跨场景数值，不构造缺失分数。", "",
        "## 局限", "",
        "- 当前流程不提供真正的批次 2 留出评估。",
        "- 所列候选、量化、校准和配置文件只做运行前后完整性检查，不复制为历史冻结包。",
        "- 两个场景会分别拟合各自的桥接映射。", "",
    ])
    (run_root / "comparison_CN.md").write_text(
        "\n".join(chinese_lines), encoding="utf-8"
    )


def _prepare(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    training = _resolve(args.training_data, training_data_path())
    shared_device = _resolve(args.device_data, device_data_path())
    for label, path in (("training data", training), ("device data", shared_device)):
        if not path.is_file():
            raise ComparisonError(f"{label} not found: {path}")
    source_hashes = {
        "training_data": _source_entry(training),
        "device_data": _source_entry(shared_device),
    }
    header, rows, batch_index = _read_training(training)
    device_header, device_rows, device_batch_index = _read_device(
        shared_device, args.device_batch_col
    )
    _assert_sources_unchanged(source_hashes)
    candidate_sources = _candidate_sources()
    output_root = _resolve(args.output_root, OUTPUTS_ROOT / "batch_comparison")
    run_root = output_root / next_output_name(output_root)
    try:
        run_root.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise ComparisonError(f"comparison output already exists: {run_root}") from error
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "created_at": _now(),
        "mode": "execute" if args.execute else "prepare-only",
        "device_batch_column": args.device_batch_col,
        "chronological_scope": "batch1 uses experiment batch 1; batch1_2 uses batches 1 and 2",
        "source_inputs": source_hashes,
        "candidate_source_fingerprints": candidate_sources,
        "limitations": [
            "No true held-out batch-2 evaluation is performed.",
            "Listed candidate, quantum, calibration, and config files are not copied into a historical frozen package.",
        ],
        "scenarios": {},
    }
    for name, batches in SCENARIOS:
        scenario_dir = run_root / name
        inputs_dir = scenario_dir / "inputs"
        inputs_dir.mkdir(parents=True)
        snapshot_training = inputs_dir / "training_data.csv"
        identifiers, count = _snapshot_training(
            snapshot_training, header, rows, batch_index, batches
        )
        snapshot_device = inputs_dir / "device_data.csv"
        device_count = _snapshot_rows(
            snapshot_device, device_header, device_rows, device_batch_index, batches
        )
        commands = _scenario_commands(scenario_dir, args.device_batch_col)
        manifest["scenarios"][name] = {
            "experiment_batches": list(batches),
            "training_rows": count,
            "device_rows": device_count,
            "molecule_ids": identifiers,
            "status": "prepared",
            "paths": {
                "root": str(scenario_dir.resolve()),
                "training_data": str(snapshot_training.resolve()),
                "device_data": str(snapshot_device.resolve()),
                "bridge": str((scenario_dir / "bridge").resolve()),
                "target_state": str((scenario_dir / "bridge" / "target_state.json").resolve()),
                "model": str((scenario_dir / "model").resolve()),
                "predictions": str((scenario_dir / "predictions").resolve()),
            },
            "snapshot_hashes": {
                "training_data": _sha256(snapshot_training),
                "device_data": _sha256(snapshot_device),
            },
            "snapshot_sizes": {
                "training_data": snapshot_training.stat().st_size,
                "device_data": snapshot_device.stat().st_size,
            },
            "commands": commands,
            "steps": [],
        }
    _write_json(run_root / "manifest.json", manifest)
    _write_comparison(run_root, manifest)
    return run_root, manifest


def _run(run_root: Path, manifest: dict[str, Any]) -> int:
    step_names = ("bridge", "train", "predict")
    execution_lock = {
        **{f"source:{name}": value for name, value in manifest["source_inputs"].items()},
        **{f"candidate:{name}": value for name, value in manifest["candidate_source_fingerprints"].items()},
    }
    snapshot_lock = {}
    for scenario_name, _ in SCENARIOS:
        for input_name in ("training_data", "device_data"):
            path = Path(manifest["scenarios"][scenario_name]["paths"][input_name])
            snapshot_lock[f"snapshot:{scenario_name}:{input_name}"] = {
                "path": str(path),
                "exists": True,
                "sha256": manifest["scenarios"][scenario_name]["snapshot_hashes"][input_name],
                "bytes": manifest["scenarios"][scenario_name]["snapshot_sizes"][input_name],
            }
    execution_lock.update(snapshot_lock)
    try:
        _assert_sources_unchanged(snapshot_lock)
    except ComparisonError as error:
        manifest["pre_execution_snapshot_check"] = {"status": "failed", "error": str(error)}
        _write_json(run_root / "manifest.json", manifest)
        _write_comparison(run_root, manifest)
        print(f"[FAIL] pre-execution snapshot check: {error}")
        return 1
    result_code = 0
    for scenario_name, _ in SCENARIOS:
        scenario = manifest["scenarios"][scenario_name]
        scenario["status"] = "running"
        _write_json(run_root / "manifest.json", manifest)
        for step_name, command in zip(step_names, scenario["commands"]):
            try:
                completed = subprocess.run(command, cwd=PROJECT_ROOT.parent, check=False)
                return_code = int(completed.returncode)
            except OSError as error:
                scenario["steps"].append({
                    "name": step_name, "status": "failed", "returncode": None,
                    "finished_at": _now(), "error": str(error),
                })
                scenario["status"] = "failed"
                print(f"[FAIL] {scenario_name} {step_name}: {error}")
                result_code = 1
                break
            scenario["steps"].append({
                "name": step_name,
                "status": "complete" if return_code == 0 else "failed",
                "returncode": return_code,
                "finished_at": _now(),
            })
            if return_code != 0:
                scenario["status"] = "failed"
                print(f"[FAIL] {scenario_name} {step_name} exited with {return_code}")
                result_code = return_code
                break
            _write_json(run_root / "manifest.json", manifest)
        if result_code:
            _write_json(run_root / "manifest.json", manifest)
            _write_comparison(run_root, manifest)
            break
        scenario["status"] = "complete"
        _write_json(run_root / "manifest.json", manifest)
        _write_comparison(run_root, manifest)
    try:
        _assert_sources_unchanged(execution_lock)
    except ComparisonError as error:
        for scenario in manifest["scenarios"].values():
            if scenario["status"] == "complete":
                scenario["status"] = "failed_integrity_check"
        manifest["post_execution_source_check"] = {"status": "failed", "error": str(error)}
        _write_json(run_root / "manifest.json", manifest)
        _write_comparison(run_root, manifest)
        print(f"[FAIL] post-execution source check: {error}")
        return result_code or 1
    manifest["post_execution_source_check"] = {"status": "complete", "checked_at": _now()}
    _write_json(run_root / "manifest.json", manifest)
    _write_comparison(run_root, manifest)
    return result_code


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        run_root, manifest = _prepare(args)
    except ComparisonError as error:
        print(f"[FAIL] {error}", file=sys.stderr)
        return 2
    print(f"[PASS] comparison prepared: {run_root}")
    if not args.execute:
        print("[PASS] prepare-only mode; no bridge, training, or prediction was run")
        return 0
    return _run(run_root, manifest)


if __name__ == "__main__":
    raise SystemExit(main())
