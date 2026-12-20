# -*- coding: utf-8 -*-
"""U3a: Frozen-84M inference bundle — XYZ-only quantum property predictor."""

import hashlib, json, logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .config import EMBEDDING_DIM, XTB_REFERENCE_SIGNATURE
from .real_backend import UniMol2RealBackend, TargetNormalizer
from .multitask_train import RegressionHead
from .smoke_builder import load_manifest
from pool_bo.model_contracts import (
    ModelContractReport,
    UNIMOL2_MODEL_CONTRACT,
    UNIMOL2_TARGET_COUNT,
    active_data_contract,
)
from pool_bo.model_release import ReleaseError, create_release, model_root, resolve_release

logger = logging.getLogger(__name__)

BUNDLE_SCHEMA_VERSION = "u3a2_v2"


def _expected_checkpoint_contract(manifest) -> Dict:
    return {
        "model_contract": UNIMOL2_MODEL_CONTRACT,
        **active_data_contract(),
        "target_schema_version": manifest.schema_version,
        "target_manifest_signature": manifest.signature,
        "geometry_signature": XTB_REFERENCE_SIGNATURE,
    }


def _contract_mismatches(observed: Dict, expected: Dict) -> Dict:
    return {
        key: {"observed": observed.get(key), "expected": value}
        for key, value in expected.items()
        if observed.get(key) != value
    }


class InferenceBundle:
    """Loadable frozen-84M XYZ-only quantum property predictor."""

    def __init__(self, run_dir: str):
        self.run_dir = Path(run_dir)
        self._loaded = False
        self.target_names: List[str] = []
        self.target_units: Dict[str, str] = {}
        self.target_label_modes: Dict[str, str] = {}
        self.bundle_checksum = ""

    def load(self) -> bool:
        run = self.run_dir
        best = run / "best.pt"
        if not best.exists():
            logger.error("best.pt not found: %s", best)
            return False

        from .smoke_builder import load_manifest as _load_manifest
        try:
            manifest = _load_manifest()
        except Exception as error:
            logger.error("Current target manifest is unavailable: %s", error)
            return False
        if manifest.n_targets != UNIMOL2_TARGET_COUNT:
            logger.error(
                "Current target manifest has %d targets; expected %d",
                manifest.n_targets,
                UNIMOL2_TARGET_COUNT,
            )
            return False

        ckpt = torch.load(best, map_location="cpu")
        checkpoint_contract = ckpt.get("model_contract")
        if not isinstance(checkpoint_contract, dict):
            logger.error("Checkpoint has no current model_contract: %s", best)
            return False
        mismatches = _contract_mismatches(
            checkpoint_contract,
            _expected_checkpoint_contract(manifest),
        )
        required_embedding_keys = (
            "embedding_cache_contract",
            "embedding_cache_signature",
            "embedding_checkpoint_sha256",
        )
        missing_embedding_keys = [
            key for key in required_embedding_keys if not checkpoint_contract.get(key)
        ]
        if mismatches or missing_embedding_keys:
            logger.error(
                "Checkpoint model contract mismatch: mismatches=%s missing=%s",
                mismatches,
                missing_embedding_keys,
            )
            return False
        nm = ckpt.get("normalizer", {})
        self.normalizer = TargetNormalizer()
        self.normalizer.mean = np.array(nm.get("mean", []), dtype=np.float32)
        self.normalizer.std = np.array(nm.get("std", []), dtype=np.float32)
        if (
            self.normalizer.mean.shape != (manifest.n_targets,)
            or self.normalizer.std.shape != (manifest.n_targets,)
            or not np.all(np.isfinite(self.normalizer.mean))
            or not np.all(np.isfinite(self.normalizer.std))
            or np.any(self.normalizer.std <= 0)
        ):
            logger.error("Checkpoint normalizer does not match the current contract")
            return False

        self.model = RegressionHead(input_dim=EMBEDDING_DIM, output_dim=manifest.n_targets)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()

        self.target_names = manifest.target_names
        for f in manifest.fields:
            self.target_units[f.name] = f.unit or ""
            self.target_label_modes[f.name] = f.label_mode

        backend = UniMol2RealBackend()
        if not backend.load():
            return False
        if backend.checkpoint_sha256 != checkpoint_contract["embedding_checkpoint_sha256"]:
            logger.error(
                "Uni-Mol2 backbone checkpoint mismatch: runtime=%s training=%s",
                backend.checkpoint_sha256,
                checkpoint_contract["embedding_checkpoint_sha256"],
            )
            return False
        self.backend = backend
        self._model_contract = dict(checkpoint_contract)

        sha = hashlib.sha256()
        sha.update(best.read_bytes())
        self._checkpoint_sha256 = sha.hexdigest()

        ns_data = json.dumps({"mean": self.normalizer.mean.tolist(),
                               "std": self.normalizer.std.tolist()}, sort_keys=True)
        self._normalizer_checksum = hashlib.sha256(ns_data.encode()).hexdigest()[:16]

        head_config = json.dumps({
            "hidden_dims": [512, 256], "dropout": 0.1,
            "input_dim": EMBEDDING_DIM, "output_dim": manifest.n_targets,
        }, sort_keys=True)
        self._head_config_checksum = hashlib.sha256(head_config.encode()).hexdigest()[:16]

        self._manifest_signature = manifest.signature
        self._split_signature = ckpt.get("split_sig", "")

        self.bundle_checksum = hashlib.sha256(json.dumps({
            "checkpoint_sha256": self._checkpoint_sha256,
            "manifest_signature": self._manifest_signature,
            "target_names": self.target_names,
            "normalizer_checksum": self._normalizer_checksum,
            "head_config_checksum": self._head_config_checksum,
            "bundle_schema_version": BUNDLE_SCHEMA_VERSION,
            "geometry_signature": XTB_REFERENCE_SIGNATURE,
            "execution_mode": "sequential_3d_api",
            "actual_model_call_size": 1,
            "model_contract": self._model_contract,
        }, sort_keys=True).encode()).hexdigest()[:16]

        self._loaded = True
        logger.info("InferenceBundle loaded: %s, checksum=%s, %d targets",
                     run, self.bundle_checksum, len(self.target_names))
        return True

    @property
    def available(self) -> bool:
        return self._loaded

    def validate_provenance(self, expect: Dict = None) -> Dict:
        result = {}
        if not expect:
            return result
        if "checkpoint_sha256" in expect:
            result["checkpoint_sha256"] = self._checkpoint_sha256 == expect["checkpoint_sha256"]
        if "target_manifest_signature" in expect:
            result["target_manifest_signature"] = self._manifest_signature == expect["target_manifest_signature"]
        if "normalizer_checksum" in expect:
            result["normalizer_checksum"] = self._normalizer_checksum == expect["normalizer_checksum"]
        if "geometry_signature" in expect:
            result["geometry_signature"] = XTB_REFERENCE_SIGNATURE == expect["geometry_signature"]
        return result

    def predict_xyz(
        self,
        atoms: List[str],
        coordinates: np.ndarray,
        charge: int = 1,
        *,
        inference_geometry_signature: str | None = None,
        prediction_level: str = "formal_quantum_surrogate",
    ) -> Dict:
        if not self._loaded:
            raise RuntimeError("Bundle not loaded")
        if not isinstance(atoms, list) or not all(isinstance(a, str) for a in atoms):
            raise TypeError("atoms must be list of strings")
        if not isinstance(coordinates, np.ndarray) or coordinates.ndim != 2 or coordinates.shape[1] != 3:
            raise ValueError("coordinates must be (n_atoms, 3) array")
        if coordinates.shape[0] != len(atoms):
            raise ValueError(f"atom count mismatch: {len(atoms)} vs {coordinates.shape[0]} coords")
        if not np.all(np.isfinite(coordinates)):
            raise ValueError("coordinates contain non-finite values")
        explicit_screening_provenance = (
            inference_geometry_signature is not None
            or prediction_level != "formal_quantum_surrogate"
        )
        geometry_signature = inference_geometry_signature or XTB_REFERENCE_SIGNATURE
        if not isinstance(geometry_signature, str) or not geometry_signature.strip():
            raise ValueError("inference_geometry_signature must be a non-empty string")
        if not isinstance(prediction_level, str) or not prediction_level.strip():
            raise ValueError("prediction_level must be a non-empty string")

        emb = self.backend.compute_embeddings_3d([atoms], [coordinates.astype(np.float64)])
        if not np.all(np.isfinite(emb)):
            raise RuntimeError("embedding computation produced non-finite values")

        device = next(self.model.parameters()).device
        with torch.no_grad():
            pred_norm = self.model(torch.tensor(emb, dtype=torch.float32).to(device)).cpu().numpy()
        pred_raw = self.normalizer.inverse_transform(pred_norm)

        outputs = {}
        for j, name in enumerate(self.target_names):
            outputs[name] = {
                "value": round(float(pred_raw[0, j]), 8),
                "finite": bool(np.isfinite(pred_raw[0, j])),
                "unit": self.target_units.get(name, ""),
            }
        if not isinstance(getattr(self, "_model_contract", None), dict):
            raise RuntimeError("Bundle has no validated current model contract")
        provenance = {
            "bundle_checksum": self.bundle_checksum,
            "model_contract": self._model_contract["model_contract"],
            "identity_contract": self._model_contract["identity_contract"],
            "quantum_signature": self._model_contract["quantum_signature"],
            "fragment_descriptor_schema": self._model_contract["fragment_descriptor_schema"],
            "checkpoint_sha256": self._checkpoint_sha256[:24],
            "manifest_signature": self._manifest_signature,
            "normalizer_checksum": self._normalizer_checksum,
            "head_config_checksum": self._head_config_checksum,
            "execution_mode": "sequential_3d_api",
            "actual_model_call_size": 1,
            "n_targets": len(self.target_names),
            "geometry_signature": geometry_signature,
        }
        if explicit_screening_provenance:
            # The formal default keeps its historical payload. Screening
            # callers add explicit training/input fields so an AIMNet2 input
            # can never be presented as xTB reference geometry.
            provenance.update({
                "model_training_geometry_signature": XTB_REFERENCE_SIGNATURE,
                "inference_geometry_signature": geometry_signature,
                "prediction_level": prediction_level,
            })
        return {"predictions": outputs, "provenance": provenance}

    def predict_batch_xyz(self, atoms_list: List[List[str]],
                          coords_list: List[np.ndarray]) -> List[Dict]:
        return [self.predict_xyz(a, c) for a, c in zip(atoms_list, coords_list)]


def create_bundle(run_dir: str) -> Dict:
    """Persist a loadable bundle and register its version after a smoke load."""
    bundle = InferenceBundle(run_dir)
    if not bundle.load():
        return {"status": "failed", "reason": "bundle load failed"}
    manifest = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        **bundle._model_contract,
        "checkpoint_sha256": bundle._checkpoint_sha256,
        "target_manifest_signature": bundle._manifest_signature,
        "normalizer_checksum": bundle._normalizer_checksum,
        "head_config_checksum": bundle._head_config_checksum,
        "n_targets": len(bundle.target_names),
        "targets": bundle.target_names,
        "execution_mode": "sequential_3d_api",
        "actual_model_call_size": 1,
        "geometry_signature": XTB_REFERENCE_SIGNATURE,
    }
    payload = json.dumps(manifest, sort_keys=True)
    manifest["self_checksum"] = hashlib.sha256(payload.encode()).hexdigest()[:16]
    bundle_path = bundle.run_dir / "inference_bundle.json"
    bundle_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    register_bundle_release(str(bundle.run_dir), bundle.run_dir.name)
    logger.info("Bundle manifest: %s", bundle_path)
    return manifest


class BundleValidationError(RuntimeError):
    pass


def register_bundle_release(run_dir: str, version: str | None = None) -> Dict:
    """Register a validated bundle externally, without writing into its run directory."""
    run = Path(run_dir).resolve()
    bundle_path = run / "inference_bundle.json"
    data = validate_persisted_bundle(str(bundle_path), str(run))
    return create_release(
        model="unimol2",
        version=version or run.name,
        artifact_path=bundle_path,
        data_count=int(data["n_targets"]),
        data_sha256=str(data["target_manifest_signature"]),
        contract=UNIMOL2_MODEL_CONTRACT,
        base_model="unimol2_84m",
        metrics={"n_targets": int(data["n_targets"])},
        allow_existing=True,
    )


def resolve_bundle_run(version: str | None = None) -> Path:
    """Resolve a named or latest verified release to its immutable run directory."""
    requested_version = None if version in (None, "latest") else version
    try:
        card = resolve_release("unimol2", requested_version)
    except ReleaseError as error:
        raise BundleValidationError(str(error)) from error
    if card.get("contract") != UNIMOL2_MODEL_CONTRACT:
        raise BundleValidationError(
            "Uni-Mol2 release uses a retired model contract: "
            f"{card.get('contract')} != {UNIMOL2_MODEL_CONTRACT}. Retraining is required."
        )
    bundle_path = (model_root("unimol2") / card["artifact"]["path"]).resolve()
    run = bundle_path.parent
    validate_persisted_bundle(str(bundle_path), str(run))
    return run


def inspect_unimol2_release(version: str | None = None) -> ModelContractReport:
    """Inspect a release contract without loading the backbone or checkpoint."""
    requested = version or "latest"
    expected = {
        "model_contract": UNIMOL2_MODEL_CONTRACT,
        **active_data_contract(),
        "bundle_schema_version": BUNDLE_SCHEMA_VERSION,
        "target_count": UNIMOL2_TARGET_COUNT,
        "geometry_signature": XTB_REFERENCE_SIGNATURE,
    }
    report = ModelContractReport(
        model="unimol2",
        requested=requested,
        status="missing",
        expected=expected,
    )
    try:
        target_manifest = load_manifest()
    except (OSError, ValueError, KeyError, TypeError) as error:
        report.status = "incompatible"
        report.notes.append(f"current target manifest is unavailable: {error}")
        return report
    if target_manifest.n_targets != UNIMOL2_TARGET_COUNT:
        report.status = "incompatible"
        report.mismatches["target_count"] = {
            "observed": target_manifest.n_targets,
            "expected": UNIMOL2_TARGET_COUNT,
        }
        report.notes.append("rebuild the current Uni-Mol2 target manifest")
        return report

    requested_version = None if version in (None, "latest") else version
    try:
        card = resolve_release("unimol2", requested_version)
        bundle_path = (model_root("unimol2") / card["artifact"]["path"]).resolve()
        run = bundle_path.parent
        data = json.loads(bundle_path.read_text(encoding="utf-8"))
    except (ReleaseError, OSError, KeyError, json.JSONDecodeError) as error:
        report.status = "incompatible"
        report.notes.append(str(error))
        return report
    report.resolved_path = str(run)
    report.observed = {
        "model_contract": data.get("model_contract"),
        "data_contract_schema": data.get("data_contract_schema"),
        "identity_version": data.get("identity_version"),
        "identity_contract": data.get("identity_contract"),
        "quantum_signature": data.get("quantum_signature"),
        "fragment_descriptor_schema": data.get("fragment_descriptor_schema"),
        "bundle_schema_version": data.get("schema_version"),
        "target_count": data.get("n_targets"),
        "geometry_signature": data.get("geometry_signature"),
    }
    if card.get("contract") != UNIMOL2_MODEL_CONTRACT:
        report.observed["model_contract"] = card.get("contract")
    report.mismatches = {
        key: {"observed": report.observed.get(key), "expected": value}
        for key, value in expected.items()
        if report.observed.get(key) != value
    }
    if report.mismatches:
        report.status = "incompatible"
        report.notes.append("retrain and publish Uni-Mol2 under the current contract")
        return report
    try:
        validate_persisted_bundle(str(bundle_path))
    except BundleValidationError as error:
        report.status = "incompatible"
        report.notes.append(str(error))
        return report
    best_path = run / "best.pt"
    if not best_path.is_file():
        report.status = "incompatible"
        report.missing_files.append("best.pt")
        return report
    if hashlib.sha256(best_path.read_bytes()).hexdigest() != data["checkpoint_sha256"]:
        report.status = "incompatible"
        report.notes.append("best.pt checksum does not match inference_bundle.json")
        return report
    report.status = "ready"
    return report


def load_predictor(version: str | None = None) -> InferenceBundle:
    """Load a named or latest verified predictor for reusable XYZ inference."""
    run = resolve_bundle_run(version)
    bundle = InferenceBundle(str(run))
    if not bundle.load():
        raise BundleValidationError(f"could not load predictor release: {run}")
    return bundle


def validate_persisted_bundle(manifest_path: str, accepted_run_dir: str = None) -> Dict:
    """Validate a persisted inference bundle manifest against the accepted run.

    Args:
        manifest_path: path to an inference_bundle.json file
        accepted_run_dir: path to the accepted U2e run directory

    Returns:
        The parsed manifest dict if valid.

    Raises:
        BundleValidationError on any mismatch.
    """
    mp = Path(manifest_path)
    if not mp.exists():
        raise BundleValidationError(f"manifest not found: {mp}")

    try:
        data = json.loads(mp.read_text())
    except Exception as e:
        raise BundleValidationError(f"manifest parse failed: {e}")

    schema = data.get("schema_version")
    if schema != BUNDLE_SCHEMA_VERSION:
        raise BundleValidationError(
            f"schema version mismatch: got {schema}, expected {BUNDLE_SCHEMA_VERSION}"
        )

    if "self_checksum" not in data:
        raise BundleValidationError("missing self_checksum")

    rebuild = json.dumps(
        {k: v for k, v in sorted(data.items()) if k != "self_checksum"},
        sort_keys=True,
    )
    recomputed = hashlib.sha256(rebuild.encode()).hexdigest()[:16]
    if recomputed != data["self_checksum"]:
        raise BundleValidationError(
            f"self_checksum mismatch: got {data['self_checksum']}, computed {recomputed}"
        )

    required_keys = [
        "model_contract", "data_contract_schema", "identity_version",
        "identity_contract", "quantum_signature", "fragment_descriptor_schema",
        "target_schema_version", "embedding_cache_contract",
        "embedding_cache_signature", "embedding_checkpoint_sha256",
        "checkpoint_sha256", "target_manifest_signature",
        "normalizer_checksum", "head_config_checksum",
        "geometry_signature", "execution_mode", "actual_model_call_size",
        "n_targets", "targets",
    ]
    for key in required_keys:
        if key not in data:
            raise BundleValidationError(f"missing required key: {key}")

    if data.get("execution_mode") != "sequential_3d_api":
        raise BundleValidationError(
            f"execution_mode mismatch: {data.get('execution_mode')}"
        )
    if data.get("actual_model_call_size") != 1:
        raise BundleValidationError(
            f"actual_model_call_size must be 1, got {data.get('actual_model_call_size')}"
        )

    from .smoke_builder import load_manifest
    try:
        target_manifest = load_manifest()
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise BundleValidationError(
            f"current target manifest is unavailable or incompatible: {error}"
        ) from error
    expected_contract = _expected_checkpoint_contract(target_manifest)
    contract_mismatches = _contract_mismatches(data, expected_contract)
    if contract_mismatches:
        raise BundleValidationError(
            f"bundle model contract mismatch: {contract_mismatches}"
        )

    if data.get("n_targets") != UNIMOL2_TARGET_COUNT:
        raise BundleValidationError(
            f"n_targets must be {UNIMOL2_TARGET_COUNT}, got {data.get('n_targets')}"
        )

    targets = data.get("targets")
    if not isinstance(targets, list) or len(targets) != UNIMOL2_TARGET_COUNT:
        raise BundleValidationError(
            f"targets must be a list of {UNIMOL2_TARGET_COUNT}, got "
            f"{type(targets).__name__} of len "
            f"{len(targets) if isinstance(targets, list) else 'N/A'}"
        )
    if targets != target_manifest.target_names:
        raise BundleValidationError("bundle targets do not match the current target manifest order")

    if accepted_run_dir:
        run = Path(accepted_run_dir)
        best = run / "best.pt"
        if not best.exists():
            raise BundleValidationError(f"accepted run best.pt not found: {best}")

        import torch
        ckpt = torch.load(best, map_location="cpu")

        checkpoint_actual = hashlib.sha256(best.read_bytes()).hexdigest()
        if checkpoint_actual != data["checkpoint_sha256"]:
            raise BundleValidationError(
                f"checkpoint_sha256 mismatch: manifest has {data['checkpoint_sha256'][:24]}..., "
                f"disk has {checkpoint_actual[:24]}..."
            )

        checkpoint_contract = ckpt.get("model_contract")
        if not isinstance(checkpoint_contract, dict):
            raise BundleValidationError("checkpoint has no current model_contract")
        checkpoint_mismatches = _contract_mismatches(
            checkpoint_contract,
            expected_contract | {
                "embedding_cache_contract": data["embedding_cache_contract"],
                "embedding_cache_signature": data["embedding_cache_signature"],
                "embedding_checkpoint_sha256": data["embedding_checkpoint_sha256"],
            },
        )
        if checkpoint_mismatches:
            raise BundleValidationError(
                f"checkpoint model contract mismatch: {checkpoint_mismatches}"
            )
        if target_manifest.signature != data["target_manifest_signature"]:
            raise BundleValidationError(
                f"target_manifest_signature mismatch: manifest has {data['target_manifest_signature']}, "
                f"expected {target_manifest.signature}"
            )

        nm = ckpt.get("normalizer", {})
        ns_data = json.dumps({
            "mean": nm.get("mean", []),
            "std": nm.get("std", []),
        }, sort_keys=True)
        nc_actual = hashlib.sha256(ns_data.encode()).hexdigest()[:16]
        if nc_actual != data["normalizer_checksum"]:
            raise BundleValidationError(
                f"normalizer_checksum mismatch: manifest has {data['normalizer_checksum']}, "
                f"disk has {nc_actual}"
            )

        head_config_actual = json.dumps({
            "hidden_dims": [512, 256], "dropout": 0.1,
            "input_dim": 768, "output_dim": UNIMOL2_TARGET_COUNT,
        }, sort_keys=True)
        hc_actual = hashlib.sha256(head_config_actual.encode()).hexdigest()[:16]
        if hc_actual != data["head_config_checksum"]:
            raise BundleValidationError(
                f"head_config_checksum mismatch: manifest has {data['head_config_checksum']}, "
                f"disk has {hc_actual}"
            )
        if data.get("geometry_signature") != "xtb_reference_u1a2_v1":
            raise BundleValidationError(
                f"geometry_signature mismatch: {data.get('geometry_signature')}"
            )

    return data


def main() -> None:
    """Preflight or register a current-contract Uni-Mol2 bundle."""
    import argparse

    parser = argparse.ArgumentParser(description="Uni-Mol2 inference-bundle release helper")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--register-release", default=None, metavar="RUN_DIR",
                      help="Validate a completed run and make it selectable by version")
    mode.add_argument("--preflight", action="store_true",
                      help="Validate a named or latest release without loading the model backend")
    parser.add_argument("--version", default=None,
                        help="Release version for --register-release (default: run directory name)")
    args = parser.parse_args()
    if args.preflight:
        report = inspect_unimol2_release(args.version)
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2, sort_keys=True))
        raise SystemExit(0 if report.ready else 1)
    release = register_bundle_release(args.register_release, args.version)
    print(f"[PASS] registered unimol2 release {release['version']}")


if __name__ == "__main__":
    main()
