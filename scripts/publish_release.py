#!/usr/bin/env python3
"""Publish checked inference/recommendation files; restore without overwriting."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "pool_bo_selected_release_v2"
MANIFEST = "manifests/release_manifest.json"
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "README.md", "tokenizer_config.json", "tokenizer.json")
PREDICTOR_FILES = ("model_manifest.json", "progress.json", "training_context.json", "pca_preprocessor.pkl",
    "uncertainty/residual_floor.json", "uncertainty/ad_scorers.pkl", "uncertainty/ad_feature_spaces.json",
    "uncertainty/uncertainty_config.json", "strength/model.pkl", "strength/selected_model_oof.csv",
    "stability/model.pkl", "stability/selected_model_oof.csv",
    "strength/final_oof_gate.json", "stability/final_oof_gate.json")
RECOMMENDATION_FILES = ("candidate_predictions_raw.csv", "candidate_recommendations.csv",
    "candidate_recommendation_reserve.csv", "prediction_diversity_audit.json",
    "recommendation_selection_summary.json", "run_manifest.json", "commercial_recommendation_sources.csv",
    "paired_refits.npz", "prediction_numeric_guard.json")
CALIBRATION_FILES = ("xtb_calibration.pkl", "calibration_extended.pkl")

def _relative(value: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise ValueError("Expected a portable relative path")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in value.split("/")):
        raise ValueError("Unsafe relative path")
    return path

def _safe(root: Path, value: str) -> Path:
    relative = _relative(value)
    root = root.absolute()
    for current in [root, *root.parents]:
        if current.is_symlink() or (hasattr(current, "is_junction") and current.is_junction()):
            raise ValueError("Linked roots are not accepted")
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink() or (hasattr(current, "is_junction") and current.is_junction()):
            raise ValueError("Linked paths are not accepted")
    current.resolve().relative_to(root.resolve())
    return current

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def _restore_for(value: str) -> str:
    parts = _relative(value).parts
    if len(parts) >= 3 and parts[0] == "models":
        family, tail = parts[1], parts[2:]
        valid = False
        if family in {"mollama", "unimol2"}:
            valid = tail == ("latest.json",) or (len(tail) == 2 and tail[0] == "releases" and tail[1].endswith(".json"))
            if family == "mollama":
                valid |= len(tail) == 3 and tail[1] == "adapter" and tail[2] in ADAPTER_FILES
            else:
                valid |= len(tail) == 2 and tail[1] in {"best.pt", "inference_bundle.json", "split_manifest.json"}
        elif family == "predictive":
            valid = len(tail) >= 2 and "/".join(tail[1:]) in PREDICTOR_FILES
        elif family == "strength_stability":
            valid = len(tail) == 2 and tail[1] in {"characterization_strength_stability.csv", "bridge_manifest.json"}
        if valid:
            return "outputs/" + value
    if len(parts) == 3 and parts[0] == "recommendations" and parts[1].startswith("run_") and parts[2] in RECOMMENDATION_FILES:
        return "outputs/predictions/" + "/".join(parts[1:])
    if len(parts) == 2 and parts[0] == "calibration" and parts[1] in CALIBRATION_FILES:
        return "data/state/fixed/" + value
    if value == "state/strength_stability/latest_calibrated_targets.json":
        return "data/" + value
    raise ValueError("File is outside the fixed release allowlist")

def _entry(source: Path, path: str) -> dict:
    restore = _restore_for(path)
    if source.absolute() != _safe(PROJECT_ROOT, restore).absolute():
        raise ValueError("Source does not match its fixed restoration path")
    if not source.is_file():
        raise ValueError(f"Required source is missing: {restore}")
    return {"path": path, "restore_path": restore, "size": source.stat().st_size, "sha256": _sha256(source)}

def _load_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value

def build_selection(predictor_dir: str = "latest", run_dir: str | None = None) -> dict:
    # Check/restore deliberately do not import scientific packages or inspect source state.
    from pool_bo.model_release import resolve_release
    from pool_bo.paths import output_version
    from pool_bo.core.training_context import validate_training_context
    from pool_bo.config import Config
    from pool_bo.model_contracts import inspect_predictive_model, inspect_predictive_model_dir
    from pool_bo.core.recommendation_run import validate_recommendation_run
    assets = []
    for family in ("mollama", "unimol2"):
        card = resolve_release(family)
        version = str(card["version"])
        if len(_relative(version).parts) != 1:
            raise ValueError("Invalid model version")
        prefix = f"models/{family}/"
        expected = f"{version}/adapter" if family == "mollama" else f"{version}/inference_bundle.json"
        if card["artifact"]["path"] != expected:
            raise ValueError("Model artifact is outside the selected layout")
        names = [f"releases/{version}.json", "latest.json"]
        names += ([f"{version}/adapter/{name}" for name in ADAPTER_FILES] if family == "mollama"
                  else [f"{version}/best.pt", f"{version}/inference_bundle.json"])
        if family == "unimol2" and _safe(PROJECT_ROOT, f"outputs/{prefix}{version}/split_manifest.json").is_file():
            names.append(f"{version}/split_manifest.json")
        pointer = _load_json(_safe(PROJECT_ROOT, f"outputs/{prefix}latest.json"))
        if pointer.get("version") != version or pointer.get("schema") != "model_release_v1":
            raise ValueError("Latest pointer differs from verified model release")
        if family == "unimol2":
            bundle = _load_json(_safe(PROJECT_ROOT, f"outputs/{prefix}{version}/inference_bundle.json"))
            if _sha256(_safe(PROJECT_ROOT, f"outputs/{prefix}{version}/best.pt")) != bundle.get("checkpoint_sha256"):
                raise ValueError("Uni-Mol2 checkpoint checksum differs from its bundle")
        for name in names:
            assets.append(_entry(_safe(PROJECT_ROOT, f"outputs/{prefix}{name}"), prefix + name))
    report = inspect_predictive_model(predictor_dir)
    if not report.ready:
        raise ValueError(report.summary())
    predictor = Path(report.resolved_path)
    if not inspect_predictive_model_dir(predictor).ready:
        raise ValueError("Predictive model contract changed during selection")
    validate_training_context(predictor, Config())
    for name in PREDICTOR_FILES:
        assets.append(_entry(predictor / name, f"models/predictive/{predictor.name}/{name}"))
    for name in CALIBRATION_FILES:
        assets.append(_entry(_safe(PROJECT_ROOT, f"data/state/fixed/calibration/{name}"), f"calibration/{name}"))
    pointer_path = _safe(PROJECT_ROOT, "data/state/strength_stability/latest_calibrated_targets.json")
    pointer = _load_json(pointer_path)
    for key in ("training_data", "device_data"):
        if _sha256(_safe(PROJECT_ROOT, str(pointer[key]))) != pointer[key + "_sha256"]:
            raise ValueError("Bridge raw-input checksum mismatch")
    assets.append(_entry(pointer_path, "state/strength_stability/latest_calibrated_targets.json"))
    for key in ("target_asset", "bridge_manifest"):
        source = _safe(PROJECT_ROOT, str(pointer[key]))
        relative = source.relative_to(PROJECT_ROOT).as_posix()
        if not relative.startswith("outputs/models/strength_stability/"):
            raise ValueError("Bridge asset is outside the fixed model root")
        assets.append(_entry(source, relative.removeprefix("outputs/")))
    candidates = ([(Path(run_dir) if Path(run_dir).is_absolute() else _safe(PROJECT_ROOT, run_dir))] if run_dir else sorted(_safe(PROJECT_ROOT, "outputs/predictions").glob("run_*"),
        key=lambda path: (output_version(path), path.stat().st_mtime), reverse=True))
    selected = None
    for candidate in candidates:
        try:
            run = validate_recommendation_run(candidate)
            if run.get("model_dir") != predictor.name:
                raise ValueError("The recommendations and predictor must use the same model directory")
            summary = _load_json(candidate / "recommendation_selection_summary.json")
            draws = summary.get("paired_refits")
            if (not isinstance(draws, dict) or draws.get("draw_file") != "paired_refits.npz"
                    or draws.get("draw_sha256") != _sha256(candidate / "paired_refits.npz")):
                raise ValueError("Paired refit checksum mismatch")
        except (ValueError, RuntimeError, OSError):
            if run_dir:
                raise
            continue
        selected = candidate
        break
    if selected is None:
        raise ValueError("No complete current recommendation run exists")
    for name in RECOMMENDATION_FILES:
        assets.append(_entry(selected / name, f"recommendations/{selected.name}/{name}"))
    manifest = {"release_schema": SCHEMA, "created_at": datetime.now(timezone.utc).isoformat(),
                "assets": sorted(assets, key=lambda item: item["path"])}
    if version := output_version(selected):
        manifest["screening_version"] = f"v{version}"
    return manifest

def check_release() -> dict:
    root = _safe(PROJECT_ROOT, "release")
    manifest = _load_json(_safe(root, MANIFEST))
    if manifest.get("release_schema") != SCHEMA:
        raise ValueError("Unsupported release manifest schema")
    assets = manifest.get("assets")
    if not isinstance(assets, list) or not assets:
        raise ValueError("Release manifest has no assets")
    seen = set()
    for item in assets:
        path = item["path"]
        if path in seen or item["restore_path"] != _restore_for(path):
            raise ValueError("Duplicate or invalid restoration mapping")
        seen.add(path)
        source = _safe(root, path)
        _safe(PROJECT_ROOT, item["restore_path"])
        if not source.is_file() or source.stat().st_size != item["size"] or _sha256(source) != item["sha256"]:
            raise ValueError(f"Release checksum mismatch: {path}")
    if "screening_version" in manifest:
        version = manifest["screening_version"]
        runs = {path.split("/")[1] for path in seen if path.startswith("recommendations/")}
        if runs != {f"run_{version}"}:
            raise ValueError("Screening version differs from the recommendation directory")
    return manifest

def _copy_checked(source: Path, destination: Path, item: dict) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as original, destination.open("xb") as copied:
        shutil.copyfileobj(original, copied, 1024 * 1024)
    if destination.stat().st_size != item["size"] or _sha256(destination) != item["sha256"]:
        destination.unlink()
        raise ValueError("Copied asset checksum mismatch")

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--predictor-dir", default="latest")
    parser.add_argument("--run-dir", default=None)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="Verify existing release without source artifacts")
    modes.add_argument("--restore", action="store_true", help="Restore without overwriting; dry-run unless --execute")
    args = parser.parse_args(argv)
    try:
        root = _safe(PROJECT_ROOT, "release")
        manifest = check_release() if args.check or args.restore else build_selection(args.predictor_dir, args.run_dir)
        assets = manifest["assets"]
        print(f"[PASS] validated {len(assets)} files, {sum(item['size'] for item in assets)} bytes")
        if args.check:
            return 0
        destinations = [_safe(PROJECT_ROOT, item["restore_path"]) if args.restore else _safe(root, item["path"]) for item in assets]
        if not args.restore:
            destinations.append(_safe(root, MANIFEST))
        if any(path.exists() for path in destinations):
            raise ValueError("A destination already exists; no files were copied")
        if not args.execute:
            print("[PASS] dry-run only; no files were copied")
            return 0
        for item in assets:
            source = _safe(root, item["path"]) if args.restore else _safe(PROJECT_ROOT, item["restore_path"])
            destination = _safe(PROJECT_ROOT, item["restore_path"]) if args.restore else _safe(root, item["path"])
            _copy_checked(source, destination, item)
        if not args.restore:
            destination = _safe(root, MANIFEST)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("x", encoding="utf-8") as handle:
                json.dump(manifest, handle, indent=2, ensure_ascii=False)
                handle.write("\n")
        print("[PASS] selected files restored" if args.restore else "[PASS] selected release published")
        return 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        print(f"[FAIL] {error}")
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
