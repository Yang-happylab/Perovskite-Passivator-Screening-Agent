# -*- coding: utf-8 -*-
"""Bounded single-molecule screening prediction.

The public router first checks the current shared raw-quantum cache read-only.
A complete hit goes directly through the existing final predictive model.  A
non-hit uses a small ETKDG budget, AIMNet2 ranking/relaxation, the existing
frozen Uni-Mol2 quantum-property predictor, and the same final model.  Neither
route writes the shared quantum cache or any project data table.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import pickle
import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem

from ..config import Config
from ..core.feature_extraction import FeatureExtractor
from ..core.nested_ensemble import load_nested_ensemble_model, predict_nested_ensemble
from ..generation.quantum_cache import (
    SharedQuantumCache,
    current_quantum_signature,
    is_prediction_ready,
)
from ..generation.structure_validator import validate_candidate_smiles
from ..model_contracts import (
    ModelContractError, UNIMOL2_TARGET_COUNT,
    resolve_predictive_model_dir as resolve_current_predictive_model_dir,
)
from ..quantum.xtb_properties import _compute_3d_descriptors
from .config import UNIMOL2_ATOMIC_NUMBERS, XTB_REFERENCE_SIGNATURE
from .inference_bundle import load_predictor


FAST_RESULT_SCHEMA = "fast_single_screening_v1"
FAST_PREDICTION_LEVEL = "fast_approximate_screening_only"
ROUTED_RESULT_SCHEMA = "single_salt_cache_first_prediction_v1"
FORMAL_CACHE_PREDICTION_LEVEL = "formal_cached_quantum_prediction"
DEFAULT_STRATEGY_NAME = "robust"
DEFAULT_TIMEOUT_SECONDS = 15.0


@dataclass(frozen=True)
class FastStrategy:
    """One explicit latency/geometry-search tradeoff."""

    name: str
    n_conformers: int
    relax_candidates: int
    relax_steps: int
    relax_fmax: float
    accept_max_force: float
    prune_rms_threshold: float = 0.10
    random_seed: int = 574

    @property
    def geometry_signature(self) -> str:
        return (
            "etkdgv3_aimnet2_relaxed_fast_v1:"
            f"{self.name}:n{self.n_conformers}:top{self.relax_candidates}:"
            f"steps{self.relax_steps}:fmax{self.relax_fmax:g}"
        )


FAST_STRATEGIES: Dict[str, FastStrategy] = {
    "latency": FastStrategy(
        name="latency",
        n_conformers=4,
        relax_candidates=1,
        relax_steps=20,
        relax_fmax=0.15,
        accept_max_force=0.75,
    ),
    "balanced": FastStrategy(
        name="balanced",
        n_conformers=8,
        relax_candidates=2,
        relax_steps=35,
        relax_fmax=0.10,
        accept_max_force=0.50,
    ),
    "robust": FastStrategy(
        name="robust",
        n_conformers=16,
        relax_candidates=3,
        relax_steps=60,
        relax_fmax=0.08,
        accept_max_force=0.40,
    ),
}


class FastPredictionError(RuntimeError):
    """Visible, structured failure for a screening request."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        stage: str,
        details: dict | None = None,
    ) -> None:
        super().__init__(message)
        self.code = str(code)
        self.stage = str(stage)
        self.details = dict(details or {})

    def to_dict(self) -> dict:
        return {
            "status": "failed",
            "error": {
                "code": self.code,
                "stage": self.stage,
                "message": str(self),
                "details": self.details,
            },
        }


class FastPredictionTimeout(FastPredictionError):
    def __init__(self, stage: str, timeout_seconds: float) -> None:
        super().__init__(
            "timeout",
            f"Fast prediction exceeded the {timeout_seconds:.3f}s request timeout",
            stage=stage,
            details={"timeout_seconds": float(timeout_seconds)},
        )


@dataclass
class FastGeometry:
    mol: Chem.Mol
    strategy: FastStrategy
    n_embedded: int
    n_finite_ranked: int
    n_relaxed_successful: int
    selected_pre_relax_rank: int
    pre_relax_energy: float
    relaxed_energy: float
    max_force: float
    timings: dict


class _SessionTTLCache:
    """Small process-local cache; never persisted."""

    def __init__(self, ttl_seconds: float, max_entries: int) -> None:
        self.ttl_seconds = max(0.0, float(ttl_seconds))
        self.max_entries = max(0, int(max_entries))
        self._values: OrderedDict[tuple, tuple[float, dict]] = OrderedDict()

    def get(self, key: tuple) -> dict | None:
        if self.ttl_seconds <= 0 or self.max_entries <= 0:
            return None
        now = time.monotonic()
        item = self._values.pop(key, None)
        if item is None:
            return None
        expires_at, value = item
        if expires_at <= now:
            return None
        self._values[key] = item
        return copy.deepcopy(value)

    def put(self, key: tuple, value: dict) -> None:
        if self.ttl_seconds <= 0 or self.max_entries <= 0:
            return
        self._values.pop(key, None)
        self._values[key] = (time.monotonic() + self.ttl_seconds, copy.deepcopy(value))
        while len(self._values) > self.max_entries:
            self._values.popitem(last=False)

    def clear(self) -> None:
        self._values.clear()


def _resolve_strategy(strategy: str | FastStrategy) -> FastStrategy:
    if isinstance(strategy, FastStrategy):
        return strategy
    try:
        return FAST_STRATEGIES[str(strategy)]
    except KeyError as exc:
        raise FastPredictionError(
            "unknown_strategy",
            f"Unknown fast strategy: {strategy!r}",
            stage="configuration",
            details={"available": sorted(FAST_STRATEGIES)},
        ) from exc


def resolve_predictive_model_dir(
    value: str | os.PathLike | None = None,
    cfg: Config | None = None,
) -> Path:
    """Resolve only a model satisfying the current shared data contract."""

    requested = "latest" if value is None else str(value)
    try:
        path, _ = resolve_current_predictive_model_dir(requested, cfg)
        return path
    except ModelContractError as error:
        raise FastPredictionError(
            "predictive_model_incompatible",
            str(error),
            stage="model_load",
        ) from error


def _remaining_seconds(deadline: float | None) -> float | None:
    return None if deadline is None else deadline - time.monotonic()


def _check_deadline(deadline: float | None, stage: str, timeout_seconds: float) -> None:
    remaining = _remaining_seconds(deadline)
    if remaining is not None and remaining <= 0:
        raise FastPredictionTimeout(stage, timeout_seconds)


def _single_conformer_copy(mol: Chem.Mol, conformer_id: int) -> Chem.Mol:
    result = Chem.Mol(mol)
    result.RemoveAllConformers()
    result.AddConformer(Chem.Conformer(mol.GetConformer(conformer_id)), assignId=True)
    return result


def _relax_aimnet2_candidate(
    mol: Chem.Mol,
    strategy: FastStrategy,
    *,
    deadline: float | None,
    timeout_seconds: float,
) -> tuple[Chem.Mol, float, float]:
    """Relax one candidate with a cooperative per-optimizer deadline."""

    try:
        from ase.optimize import LBFGS
        from ..quantum.aimnet2_opt import _get_calculator, ase_to_rdkit, rdkit_to_ase
    except Exception as exc:
        raise FastPredictionError(
            "aimnet2_runtime_unavailable",
            f"AIMNet2 relaxation runtime is unavailable: {exc}",
            stage="aimnet2_relax",
        ) from exc

    calculator = _get_calculator("cuda")
    if calculator is None:
        raise FastPredictionError(
            "aimnet2_model_unavailable",
            "AIMNet2 calculator could not be loaded",
            stage="aimnet2_relax",
        )

    atoms = rdkit_to_ase(mol, charge=1)
    atoms.calc = calculator
    optimizer = LBFGS(atoms, logfile=None)

    def _deadline_observer() -> None:
        _check_deadline(deadline, "aimnet2_relax", timeout_seconds)

    optimizer.attach(_deadline_observer, interval=1)
    try:
        # AIMNet2ASE obtains forces through autograd.  ``torch.no_grad`` makes
        # energy-only ranking work but invalidates geometry relaxation.
        optimizer.run(fmax=strategy.relax_fmax, steps=strategy.relax_steps)
        _check_deadline(deadline, "aimnet2_relax", timeout_seconds)
        forces = np.asarray(atoms.get_forces(), dtype=float)
        positions = np.asarray(atoms.get_positions(), dtype=float)
        energy = float(atoms.get_potential_energy())
    except FastPredictionTimeout:
        raise
    except Exception as exc:
        raise FastPredictionError(
            "aimnet2_relax_failed",
            f"AIMNet2 relaxation failed: {exc}",
            stage="aimnet2_relax",
        ) from exc

    if not np.all(np.isfinite(positions)) or not np.isfinite(energy):
        raise FastPredictionError(
            "nonfinite_geometry",
            "AIMNet2 relaxation returned non-finite geometry or energy",
            stage="aimnet2_relax",
        )
    max_force = float(np.sqrt(np.sum(forces * forces, axis=1)).max())
    if not np.isfinite(max_force) or max_force > strategy.accept_max_force:
        raise FastPredictionError(
            "geometry_not_relaxed",
            "AIMNet2 candidate did not reach the screening force acceptance limit",
            stage="aimnet2_relax",
            details={
                "max_force_ev_per_angstrom": max_force,
                "accept_max_force_ev_per_angstrom": strategy.accept_max_force,
            },
        )
    return ase_to_rdkit(atoms, mol), energy, max_force


def generate_fast_geometry(
    canonical_smiles: str,
    strategy: str | FastStrategy = DEFAULT_STRATEGY_NAME,
    *,
    deadline: float | None = None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> FastGeometry:
    """Generate, rank, and relax a deliberately small conformer set."""

    selected = _resolve_strategy(strategy)
    timings: dict[str, float] = {}
    started = time.perf_counter()
    mol = Chem.MolFromSmiles(canonical_smiles)
    if mol is None:
        raise FastPredictionError(
            "rdkit_parse_failure",
            "Validated canonical SMILES could not be parsed for geometry generation",
            stage="etkdg",
        )
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(selected.random_seed)
    params.pruneRmsThresh = float(selected.prune_rms_threshold)
    if hasattr(params, "numThreads"):
        params.numThreads = 0
    remaining = _remaining_seconds(deadline)
    if remaining is not None and hasattr(params, "timeout"):
        params.timeout = max(1, int(math.ceil(remaining)))
    _check_deadline(deadline, "etkdg", timeout_seconds)
    try:
        cids = list(AllChem.EmbedMultipleConfs(mol_h, selected.n_conformers, params))
    except Exception as exc:
        raise FastPredictionError(
            "etkdg_failed",
            f"ETKDG conformer generation failed: {exc}",
            stage="etkdg",
        ) from exc
    timings["etkdg_seconds"] = time.perf_counter() - started
    _check_deadline(deadline, "etkdg", timeout_seconds)
    if not cids:
        raise FastPredictionError(
            "etkdg_no_conformers",
            "ETKDG produced no conformers; no geometry fallback was used",
            stage="etkdg",
        )

    candidates = [_single_conformer_copy(mol_h, cid) for cid in cids]
    score_started = time.perf_counter()
    try:
        from ..quantum.aimnet2_opt import batch_aimnet2_energies

        energies = np.asarray(batch_aimnet2_energies(candidates, charge=1), dtype=float)
    except Exception as exc:
        raise FastPredictionError(
            "aimnet2_score_failed",
            f"AIMNet2 conformer scoring failed: {exc}",
            stage="aimnet2_score",
        ) from exc
    timings["aimnet2_score_seconds"] = time.perf_counter() - score_started
    _check_deadline(deadline, "aimnet2_score", timeout_seconds)
    finite_indices = np.flatnonzero(np.isfinite(energies))
    if len(finite_indices) == 0:
        symbols = sorted({atom.GetSymbol() for atom in mol_h.GetAtoms()})
        raise FastPredictionError(
            "aimnet2_no_finite_energies",
            "AIMNet2 returned no finite conformer energies; no unranked geometry was used",
            stage="aimnet2_score",
            details={"elements": symbols},
        )
    ranked_indices = sorted(finite_indices.tolist(), key=lambda index: float(energies[index]))
    relax_indices = ranked_indices[: min(selected.relax_candidates, len(ranked_indices))]

    relax_started = time.perf_counter()
    relaxed: list[tuple[float, int, float, Chem.Mol, float]] = []
    failures: list[dict] = []
    for rank, index in enumerate(relax_indices, start=1):
        _check_deadline(deadline, "aimnet2_relax", timeout_seconds)
        try:
            relaxed_mol, relaxed_energy, max_force = _relax_aimnet2_candidate(
                candidates[index],
                selected,
                deadline=deadline,
                timeout_seconds=timeout_seconds,
            )
            relaxed.append(
                (relaxed_energy, rank, float(energies[index]), relaxed_mol, max_force)
            )
        except FastPredictionTimeout:
            raise
        except FastPredictionError as exc:
            failures.append(exc.to_dict()["error"])
    timings["aimnet2_relax_seconds"] = time.perf_counter() - relax_started
    if not relaxed:
        raise FastPredictionError(
            "aimnet2_all_relaxations_failed",
            "Every low-energy AIMNet2 relaxation candidate failed acceptance",
            stage="aimnet2_relax",
            details={"candidate_failures": failures},
        )
    best_energy, best_rank, pre_energy, best_mol, best_force = min(
        relaxed, key=lambda item: item[0]
    )
    return FastGeometry(
        mol=best_mol,
        strategy=selected,
        n_embedded=len(candidates),
        n_finite_ranked=len(finite_indices),
        n_relaxed_successful=len(relaxed),
        selected_pre_relax_rank=best_rank,
        pre_relax_energy=pre_energy,
        relaxed_energy=best_energy,
        max_force=best_force,
        timings=timings,
    )


def _atoms_and_coordinates(mol: Chem.Mol) -> tuple[list[str], np.ndarray]:
    if mol.GetNumConformers() != 1:
        raise FastPredictionError(
            "invalid_geometry_count",
            "Fast inference requires exactly one selected relaxed conformer",
            stage="unimol2_prediction",
        )
    conformer = mol.GetConformer()
    atoms = [atom.GetSymbol() for atom in mol.GetAtoms()]
    coordinates = np.asarray(
        [list(conformer.GetAtomPosition(index)) for index in range(mol.GetNumAtoms())],
        dtype=np.float64,
    )
    if coordinates.shape != (len(atoms), 3) or not np.all(np.isfinite(coordinates)):
        raise FastPredictionError(
            "invalid_geometry_coordinates",
            "Selected AIMNet2 geometry has invalid coordinates",
            stage="unimol2_prediction",
        )
    return atoms, coordinates


def _finite_quantum_properties(result: dict, expected_names: Iterable[str]) -> dict:
    predictions = result.get("predictions") if isinstance(result, dict) else None
    if not isinstance(predictions, dict):
        raise FastPredictionError(
            "unimol2_output_invalid",
            "Uni-Mol2 did not return a predictions mapping",
            stage="unimol2_prediction",
        )
    expected = list(expected_names)
    if set(predictions) != set(expected):
        raise FastPredictionError(
            "unimol2_target_mismatch",
            "Uni-Mol2 output targets do not match the loaded bundle",
            stage="unimol2_prediction",
            details={
                "expected_count": len(expected),
                "actual_count": len(predictions),
                "missing": sorted(set(expected) - set(predictions)),
                "extra": sorted(set(predictions) - set(expected)),
            },
        )
    values = {name: float(predictions[name]["value"]) for name in expected}
    bad = [name for name, value in values.items() if not np.isfinite(value)]
    if bad:
        raise FastPredictionError(
            "unimol2_nonfinite",
            "Uni-Mol2 returned non-finite quantum predictions",
            stage="unimol2_prediction",
            details={"targets": bad},
        )
    return values


class FastPredictionService:
    """Warm, serial single-molecule fast prediction service."""

    def __init__(
        self,
        *,
        predictive_model_dir: str | os.PathLike | None = None,
        unimol_version: str | None = None,
        cfg: Config | None = None,
        cache_ttl_seconds: float = 300.0,
        cache_max_entries: int = 64,
    ) -> None:
        self.cfg = copy.deepcopy(cfg or Config())
        self.cfg.FEATURE_CACHE_ENABLED = False
        self.cfg.FEATURE_N_JOBS = 1
        self.predictive_model_dir = resolve_predictive_model_dir(
            predictive_model_dir, self.cfg,
        )
        self.unimol_version = unimol_version
        self._cache = _SessionTTLCache(cache_ttl_seconds, cache_max_entries)
        self._lock = threading.RLock()
        self._final_warmed = False
        self._warmed = False
        self._unimol = None
        self._ensemble = None
        self._extractor = None
        self._ad_scorers = None
        self._ad_spaces = None
        self._oof_reference = None
        self._final_load_seconds = 0.0
        self._load_seconds = 0.0

    @property
    def warmed(self) -> bool:
        return self._warmed

    @property
    def final_predictor_warmed(self) -> bool:
        return self._final_warmed

    def warmup_final_predictor(self) -> dict:
        """Load only the existing final Strength/Stability predictor path.

        A shared-cache hit does not need AIMNet2 or Uni-Mol2, so keeping this
        warmup separate avoids paying either model's cold-load cost for a
        molecule whose formal raw quantum record already exists.
        """

        with self._lock:
            if self._final_warmed:
                return {"status": "ready", "already_warm": True, "load_seconds": 0.0}
            started = time.perf_counter()
            try:
                self._ensemble = load_nested_ensemble_model(
                    str(self.predictive_model_dir), self.cfg,
                )
                self._extractor = FeatureExtractor(self.cfg)
                unc_dir = self.predictive_model_dir / "uncertainty"
                with (unc_dir / "ad_scorers.pkl").open("rb") as handle:
                    self._ad_scorers = pickle.load(handle)
                self._ad_spaces = json.loads(
                    (unc_dir / "ad_feature_spaces.json").read_text(encoding="utf-8")
                )
                from ..core.run_pipeline import _load_strict_oof_pareto_reference

                self._oof_reference = _load_strict_oof_pareto_reference(
                    str(self.predictive_model_dir), self.cfg
                )
                if self._oof_reference is None:
                    raise RuntimeError("strict OOF numerical reference unavailable")
            except FastPredictionError:
                raise
            except Exception as exc:
                raise FastPredictionError(
                    "model_load_failed",
                    f"Final Strength/Stability model warmup failed: {exc}",
                    stage="model_load",
                ) from exc
            self._final_load_seconds = time.perf_counter() - started
            self._final_warmed = True
            return {
                "status": "ready",
                "already_warm": False,
                "load_seconds": self._final_load_seconds,
                "predictive_model_dir": str(self.predictive_model_dir),
                "predictive_model_version": self._ensemble["manifest"]["version"],
            }

    def warmup(self) -> dict:
        """Load all model artifacts without running a molecule prediction."""

        with self._lock:
            if self._warmed:
                return {"status": "ready", "already_warm": True, "load_seconds": 0.0}
            started = time.perf_counter()
            try:
                self.warmup_final_predictor()
                # Load the geometry model as part of cold-start accounting.
                from ..quantum.aimnet2_opt import _get_calculator

                if _get_calculator("cuda") is None:
                    raise RuntimeError("AIMNet2 calculator unavailable")
                self._unimol = load_predictor(self.unimol_version)
            except FastPredictionError:
                raise
            except Exception as exc:
                raise FastPredictionError(
                    "model_load_failed",
                    f"Fast prediction model warmup failed: {exc}",
                    stage="model_load",
                ) from exc
            self._load_seconds = time.perf_counter() - started
            self._warmed = True
            return {
                "status": "ready",
                "already_warm": False,
                "load_seconds": self._load_seconds,
                "predictive_model_dir": str(self.predictive_model_dir),
                "predictive_model_version": self._ensemble["manifest"]["version"],
                "unimol_release_version": self._unimol.run_dir.name,
                "unimol_bundle_checksum": self._unimol.bundle_checksum,
            }

    def warmup_execution(
        self,
        smiles: str,
        *,
        strategy: str | FastStrategy = DEFAULT_STRATEGY_NAME,
        timeout_seconds: float = 60.0,
    ) -> dict:
        """Warm model loads, GPU kernels, imports, and the final predictor path.

        A long-lived service should call this once at startup with a known
        valid molecule. The returned result is never inserted into the TTL
        request cache, so subsequent timing cannot be a result-cache hit.
        """

        self.warmup()
        return self.predict(
            smiles,
            strategy=strategy,
            timeout_seconds=timeout_seconds,
            use_session_cache=False,
        )

    def _validate_identity(self, smiles: str) -> tuple[Any, str, list[int]]:
        validation = validate_candidate_smiles(smiles, source="fast_single_screening", cfg=self.cfg)
        if validation.status not in {"accepted", "repaired"}:
            raise FastPredictionError(
                "structure_validation_failed",
                validation.reason or "Input is not a valid +1 mono-salt cation",
                stage="validation",
                details={"rule": validation.rule, "status": validation.status},
            )
        canonical = validation.corrected_smiles or validation.canonical_smiles
        mol = Chem.MolFromSmiles(canonical)
        if mol is None:
            raise FastPredictionError(
                "canonical_parse_failed",
                "Validated screening structure could not be parsed",
                stage="validation",
            )
        atomic_numbers = sorted({atom.GetAtomicNum() for atom in Chem.AddHs(mol).GetAtoms()})
        return validation, canonical, atomic_numbers

    def _validate(self, smiles: str) -> tuple[Any, str, list[int]]:
        validation, canonical, atomic_numbers = self._validate_identity(smiles)
        unsupported = sorted(set(atomic_numbers) - set(UNIMOL2_ATOMIC_NUMBERS))
        if unsupported:
            raise FastPredictionError(
                "unsupported_elements",
                "The fast Uni-Mol2 path does not support every element in the validated cation",
                stage="validation",
                details={
                    "unsupported_atomic_numbers": unsupported,
                    "supported_atomic_numbers": list(UNIMOL2_ATOMIC_NUMBERS),
                },
            )
        return validation, canonical, atomic_numbers

    @staticmethod
    def _input_provenance(
        raw_smiles: str,
        validation: Any,
        canonical: str,
        atomic_numbers: list[int],
    ) -> dict:
        return {
            "raw_smiles": raw_smiles,
            "canonical_cation_smiles": canonical,
            "mol_id": validation.mol_id,
            "head_type": int(validation.head_type),
            "validation_status": validation.status,
            "validation_rule": validation.rule,
            "atomic_numbers": atomic_numbers,
        }

    def _final_predictions(self, raw: pd.DataFrame) -> dict:
        from ..core.run_pipeline import (
            _model_scale_numeric_credibility,
            _required_feature_missing_fraction,
        )

        preprocessor = self._ensemble["preprocessor"]
        missing_fraction, required_features = _required_feature_missing_fraction(raw, preprocessor)
        max_missing = float(
            getattr(self.cfg, "PREDICTION_MAX_REQUIRED_FEATURE_MISSING", 0.20)
        )
        if missing_fraction[0] > max_missing:
            missing_names = raw.reindex(columns=required_features).columns[
                raw.reindex(columns=required_features).iloc[0].isna()
            ].tolist()
            raise FastPredictionError(
                "final_model_features_incomplete",
                "Fast quantum prediction does not satisfy the saved final-model feature contract",
                stage="final_prediction",
                details={
                    "missing_fraction": float(missing_fraction[0]),
                    "max_missing_fraction": max_missing,
                    "missing_features": missing_names,
                },
            )

        # Ensure transform_with_state sees every training-time input column;
        # missing values are then handled by the saved training-only imputer.
        keep_columns = list(preprocessor.filter_state["keep_cols"])
        aligned = raw.reindex(columns=keep_columns)
        results: dict[str, dict] = {}
        for target_name, target_label in zip(self.cfg.OBJ_COLS, self.cfg.TARGET_KEYS):
            mean, model_sigma = predict_nested_ensemble(
                self._ensemble,
                aligned,
                target_label,
            )
            predictor = self._ensemble["targets"][target_label]
            floor = float(getattr(
                predictor,
                "residual_floor",
                self._ensemble["residual_floor"][target_name],
            ))
            results[target_label] = {
                "target_name": target_name,
                "mean": float(mean[0]),
                "model_sigma": float(max(model_sigma[0], 1e-8)),
                "residual_floor": floor,
            }

        scores = preprocessor.transform(aligned)
        ad_results = {}
        for target_name, target_label in zip(self.cfg.OBJ_COLS, self.cfg.TARGET_KEYS):
            scorer, n_ad = self._target_ad_artifact(target_label)
            predictor = self._ensemble["targets"][target_label]
            floor = float(getattr(
                predictor,
                "residual_floor",
                self._ensemble["residual_floor"][target_name],
            ))
            ad = scorer.score(
                scores[:, :n_ad],
                floor=floor,
            )
            ad_results[target_label] = ad
            result = results[target_label]
            ad_penalty = float(ad["ad_penalty"][0])
            result["sigma"] = float(
                math.sqrt(
                    result["model_sigma"] ** 2
                    + result["residual_floor"] ** 2
                    + ad_penalty ** 2
                )
            )

        worst_label = max(
            self.cfg.TARGET_KEYS,
            key=lambda label: float(ad_results[label]["ad_distance_ratio"][0]),
        )
        risk_rank = {"low": 0, "medium": 1, "high": 2}
        aggregate_risk = max(
            (str(ad_results[label]["ad_risk_level"][0]) for label in self.cfg.TARGET_KEYS),
            key=risk_rank.__getitem__,
        )
        aggregate_penalty = max(
            float(ad_results[label]["ad_penalty"][0]) for label in self.cfg.TARGET_KEYS
        )
        ad_targets = {
            target_name: {
                "distance": float(ad_results[target_label]["ad_distance"][0]),
                "threshold": float(ad_results[target_label]["ad_threshold"][0]),
                "distance_ratio": float(ad_results[target_label]["ad_distance_ratio"][0]),
                "penalty": float(ad_results[target_label]["ad_penalty"][0]),
                "risk_level": str(ad_results[target_label]["ad_risk_level"][0]),
            }
            for target_name, target_label in zip(self.cfg.OBJ_COLS, self.cfg.TARGET_KEYS)
        }

        guard_frame = pd.DataFrame(
            {
                "pred_strength_mean": [results["strength"]["mean"]],
                "pred_strength_sigma": [results["strength"]["sigma"]],
                "pred_stability_mean": [results["stability"]["mean"]],
                "pred_stability_sigma": [results["stability"]["sigma"]],
            }
        )
        credible, bounds = _model_scale_numeric_credibility(
            guard_frame, self._oof_reference, self.cfg
        )
        if not bool(credible[0]):
            raise FastPredictionError(
                "final_prediction_numerical_outlier",
                "Final Strength/Stability prediction failed the saved-model numerical guard",
                stage="final_prediction",
                details={"numeric_guard": bounds},
            )
        return {
            "Strength": results["strength"],
            "Stability_AUC": results["stability"],
            "applicability_domain": {
                "distance": float(ad_results[worst_label]["ad_distance_ratio"][0]),
                "distance_ratio": float(ad_results[worst_label]["ad_distance_ratio"][0]),
                "penalty": aggregate_penalty,
                "risk_level": aggregate_risk,
                "target": str(worst_label),
                "distance_metric": "max_target_threshold_ratio",
                "targets": ad_targets,
            },
            "model_required_feature_missing_fraction": float(missing_fraction[0]),
            "numerically_credible": True,
            "numeric_guard": bounds,
        }

    def _target_ad_artifact(self, target_label: str) -> tuple[Any, int]:
        """Resolve the AD scorer in the exact saved deployment-candidate space.

        Current models store each target's scorer below its immutable deployment
        candidate ID.  The flat layout is retained only to load older valid
        releases that predate candidate-specific AD artifacts.
        """

        if target_label not in self._ad_scorers or target_label not in self._ad_spaces:
            raise FastPredictionError(
                "target_ad_missing",
                f"Saved target-specific AD artifact is missing {target_label!r}",
                stage="final_prediction",
            )
        scorer_entry = self._ad_scorers[target_label]
        space_entry = self._ad_spaces[target_label]
        predictor = self._ensemble["targets"][target_label]
        candidate_id = predictor.deployment_candidate_id()
        if isinstance(scorer_entry, dict) and isinstance(space_entry, dict):
            if candidate_id not in scorer_entry or candidate_id not in space_entry:
                raise FastPredictionError(
                    "target_ad_missing",
                    f"Saved target-specific AD artifact is missing {target_label!r}:{candidate_id}",
                    stage="final_prediction",
                )
            space = space_entry[candidate_id]
            if "n_features" not in space:
                raise FastPredictionError(
                    "target_ad_invalid",
                    f"Saved target-specific AD feature space is invalid for {target_label!r}:{candidate_id}",
                    stage="final_prediction",
                )
            return scorer_entry[candidate_id], int(space["n_features"])
        if isinstance(space_entry, dict) and "n_features" in space_entry and hasattr(scorer_entry, "score"):
            return scorer_entry, int(space_entry["n_features"])
        raise FastPredictionError(
            "target_ad_invalid",
            f"Saved target-specific AD artifact has an unsupported layout for {target_label!r}",
            stage="final_prediction",
        )

    def predict_auto(self, smiles: str, *, strategy=DEFAULT_STRATEGY_NAME,
                     timeout_seconds=DEFAULT_TIMEOUT_SECONDS, use_session_cache=True) -> dict:
        """Read formal quantum cache first, with bounded fast fallback."""
        return self._predict_auto(smiles, strategy=strategy, timeout_seconds=timeout_seconds,
                                  use_session_cache=use_session_cache)

    def predict_sandbox(self, smiles: str, sandbox) -> dict:
        """Predict from validated sandbox/read-through quantum data; never fall back."""
        result = self._predict_auto(
            smiles, quantum_cache=sandbox.overlay_cache, require_cached=True,
        )
        canonical = result['input']['canonical_cation_smiles']
        entry = sandbox.sandbox_cache.lookup(canonical, signature=current_quantum_signature())
        if entry is not None and is_prediction_ready(entry):
            result['route'] = 'sandbox_quantum_prediction'
            result['provenance'].update(
                execution_route=result['route'], formal_quantum_record=False,
                prediction_level='sandbox_quantum_prediction',
                request_router='sandbox_quantum_cache_only_v1',
                raw_quantum_source='sandbox_xtb_multiwfn',
                raw_quantum_persistence='sandbox_only', sandbox_id=sandbox.paths.sandbox_id,
                shared_quantum_cache_access='read_only',
            )
            result['cache_lookup']['access'] = 'read_only_sandbox_hit'
            result['geometry']['source'] = 'xTB-reference sandbox cache'
            result['warnings'] = [
                'Prediction uses sandbox xTB/Multiwfn properties. Formal cache was not written.',
                'Quantum calculation does not constitute measured device performance.',
            ]
        return result

    def _predict_auto(
        self,
        smiles: str,
        *,
        strategy: str | FastStrategy = DEFAULT_STRATEGY_NAME,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        use_session_cache: bool = True,
        quantum_cache=None,
        require_cached: bool = False,
    ) -> dict:
        """Use a complete formal cache record, otherwise run the fast branch.

        The cache lookup is read-only and restricted to the current quantum
        signature.  Missing, failed, or prediction-incomplete records are not
        repaired here; they are reported in provenance and the molecule is
        treated as unknown by the bounded fast screening branch.
        """

        if not isinstance(smiles, str) or not smiles.strip():
            raise FastPredictionError(
                "empty_smiles", "A non-empty salt SMILES is required", stage="validation"
            )
        timeout_seconds = float(timeout_seconds)
        if not np.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise FastPredictionError(
                "invalid_timeout",
                "timeout_seconds must be finite and positive",
                stage="configuration",
            )
        selected = _resolve_strategy(strategy)

        request_started = time.perf_counter()
        deadline = time.monotonic() + timeout_seconds
        with self._lock:
            stage_started = time.perf_counter()
            validation, canonical, atomic_numbers = self._validate_identity(smiles.strip())
            router_validation_seconds = time.perf_counter() - stage_started
            _check_deadline(deadline, "validation", timeout_seconds)

            signature = current_quantum_signature()
            stage_started = time.perf_counter()
            try:
                entry = (quantum_cache if quantum_cache is not None else SharedQuantumCache()).lookup(canonical, signature=signature)
            except Exception as exc:
                raise FastPredictionError(
                    "shared_cache_lookup_failed",
                    f"Read-only shared quantum cache lookup failed: {exc}",
                    stage="shared_cache_lookup",
                ) from exc
            cache_lookup_seconds = time.perf_counter() - stage_started
            _check_deadline(deadline, "shared_cache_lookup", timeout_seconds)

            if entry is None:
                cache_status = "miss"
            elif entry.get("status") == "failed":
                cache_status = "failed_tombstone"
            elif not is_prediction_ready(entry):
                cache_status = "incomplete"
            else:
                cache_status = "hit"

            cache_lookup = {
                "status": cache_status,
                "quantum_signature": signature,
                "access": f"read_only_{cache_status}",
                "write": "none",
            }
            if entry is not None and entry.get("reason"):
                cache_lookup["reason"] = str(entry["reason"])

            if cache_status != "hit":
                if require_cached:
                    raise FastPredictionError('quantum_result_unavailable',
                                              'No complete current-signature quantum result; fast fallback is disabled',
                                              stage='shared_cache_lookup')
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise FastPredictionTimeout("shared_cache_lookup", timeout_seconds)
                result = self.predict(
                    smiles,
                    strategy=selected,
                    timeout_seconds=remaining,
                    use_session_cache=use_session_cache,
                )
                fast_branch_seconds = float(result["timings"]["total_seconds"])
                result["route"] = "fast_approximate_screening"
                result["cache_lookup"] = cache_lookup
                result["provenance"].update({
                    "result_schema": ROUTED_RESULT_SCHEMA,
                    "request_router": "shared_quantum_cache_first_v1",
                    "execution_route": "fast_approximate_screening",
                    "shared_quantum_cache_access": f"read_only_{cache_status}",
                    "shared_quantum_cache_write": "none",
                    "shared_quantum_cache_lookup_status": cache_status,
                    "quantum_signature_checked": signature,
                })
                result["timings"].update({
                    "router_validation_seconds": router_validation_seconds,
                    "shared_quantum_cache_lookup_seconds": cache_lookup_seconds,
                    "fast_branch_seconds": fast_branch_seconds,
                    "total_seconds": time.perf_counter() - request_started,
                })
                result["warnings"].append(
                    "No complete current-signature shared quantum record was reused; "
                    "the request entered the approximate fast screening branch."
                )
                return result

            cached_head_type = int(entry["head_type"])
            if cached_head_type != int(validation.head_type):
                raise FastPredictionError(
                    "shared_cache_identity_mismatch",
                    "The shared quantum cache head type conflicts with current validation",
                    stage="shared_cache_lookup",
                    details={
                        "mol_id": validation.mol_id,
                        "validated_head_type": int(validation.head_type),
                        "cached_head_type": cached_head_type,
                    },
                )

            was_final_warm = self._final_warmed
            warmup_result = self.warmup_final_predictor()
            _check_deadline(deadline, "model_load", timeout_seconds)

            stage_started = time.perf_counter()
            desc_df, supp_df = self._extractor.extract_raw_descriptors_from_memory(
                [canonical],
                np.asarray([validation.head_type], dtype=int),
                [{"props": dict(entry["props"]), "d3d": dict(entry["d3d"])}],
            )
            raw = pd.concat(
                [desc_df.reset_index(drop=True), supp_df.reset_index(drop=True)], axis=1
            ).replace([np.inf, -np.inf], np.nan)
            descriptor_seconds = time.perf_counter() - stage_started
            _check_deadline(deadline, "feature_extraction", timeout_seconds)

            stage_started = time.perf_counter()
            final = self._final_predictions(raw)
            final_seconds = time.perf_counter() - stage_started
            _check_deadline(deadline, "final_prediction", timeout_seconds)

            provenance = {
                "result_schema": ROUTED_RESULT_SCHEMA,
                "request_router": "shared_quantum_cache_first_v1",
                "execution_route": "shared_quantum_cache_hit",
                "prediction_level": FORMAL_CACHE_PREDICTION_LEVEL,
                "screening_only": False,
                "formal_quantum_route": True,
                "formal_quantum_record": True,
                "calculation_performed": False,
                "model_training_geometry_signature": XTB_REFERENCE_SIGNATURE,
                "inference_geometry_signature": XTB_REFERENCE_SIGNATURE,
                "raw_quantum_source": "shared_quantum_cache",
                "raw_quantum_persistence": "existing",
                "shared_quantum_cache_access": "read_only_hit",
                "shared_quantum_cache_write": "none",
                "quantum_signature": signature,
                "predictive_model_dir": str(self.predictive_model_dir),
                "predictive_model_version": self._ensemble["manifest"]["version"],
            }
            return {
                "status": "complete",
                "route": "shared_quantum_cache_hit",
                "screening_only": False,
                "session_cache_hit": False,
                "input": self._input_provenance(
                    smiles, validation, canonical, atomic_numbers,
                ),
                "cache_lookup": cache_lookup,
                "strategy": None,
                "geometry": {
                    "source": "xTB-reference shared cache",
                    "signature": XTB_REFERENCE_SIGNATURE,
                },
                "predictions": final,
                "provenance": provenance,
                "timings": {
                    "router_validation_seconds": router_validation_seconds,
                    "shared_quantum_cache_lookup_seconds": cache_lookup_seconds,
                    "descriptor_extraction_seconds": descriptor_seconds,
                    "final_strength_stability_seconds": final_seconds,
                    "cold_final_model_load_seconds": (
                        0.0 if was_final_warm else warmup_result["load_seconds"]
                    ),
                    "total_seconds": time.perf_counter() - request_started,
                },
                "warnings": [
                    "Reused an existing complete formal xTB/Multiwfn record; no quantum calculation was run.",
                    "The shared quantum cache was opened read-only and no project data was written.",
                ],
            }

    def predict(
        self,
        smiles: str,
        *,
        strategy: str | FastStrategy = DEFAULT_STRATEGY_NAME,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        use_session_cache: bool = True,
    ) -> dict:
        """Return final Strength/Stability predictions for one salt."""

        if not isinstance(smiles, str) or not smiles.strip():
            raise FastPredictionError(
                "empty_smiles", "A non-empty salt SMILES is required", stage="validation"
            )
        timeout_seconds = float(timeout_seconds)
        if not np.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise FastPredictionError(
                "invalid_timeout",
                "timeout_seconds must be finite and positive",
                stage="configuration",
            )
        selected = _resolve_strategy(strategy)
        request_started = time.perf_counter()
        deadline = time.monotonic() + timeout_seconds
        with self._lock:
            was_warm = self._warmed
            warmup_result = self.warmup()
            _check_deadline(deadline, "model_load", timeout_seconds)

            stage_started = time.perf_counter()
            validation, canonical, atomic_numbers = self._validate(smiles.strip())
            validation_seconds = time.perf_counter() - stage_started
            _check_deadline(deadline, "validation", timeout_seconds)

            cache_key = (
                canonical,
                selected,
                self._unimol.bundle_checksum,
                self._ensemble["manifest"]["version"],
            )
            if use_session_cache:
                cached = self._cache.get(cache_key)
                if cached is not None:
                    cached["session_cache_hit"] = True
                    # Computational identity is counterion-free, but request
                    # provenance must still describe the current user input.
                    cached["input"] = self._input_provenance(
                        smiles, validation, canonical, atomic_numbers,
                    )
                    cached["timings"] = {
                        "validation_seconds": validation_seconds,
                        "total_seconds": time.perf_counter() - request_started,
                        "cold_model_load_seconds": 0.0 if was_warm else warmup_result["load_seconds"],
                    }
                    return cached

            geometry = generate_fast_geometry(
                canonical,
                selected,
                deadline=deadline,
                timeout_seconds=timeout_seconds,
            )
            atoms, coordinates = _atoms_and_coordinates(geometry.mol)

            stage_started = time.perf_counter()
            try:
                quantum_result = self._unimol.predict_xyz(
                    atoms,
                    coordinates,
                    charge=1,
                    inference_geometry_signature=selected.geometry_signature,
                    prediction_level=FAST_PREDICTION_LEVEL,
                )
            except Exception as exc:
                raise FastPredictionError(
                    "unimol2_prediction_failed",
                    f"Uni-Mol2 quantum-property prediction failed: {exc}",
                    stage="unimol2_prediction",
                ) from exc
            quantum_seconds = time.perf_counter() - stage_started
            _check_deadline(deadline, "unimol2_prediction", timeout_seconds)
            quantum_props = _finite_quantum_properties(
                quantum_result, self._unimol.target_names
            )

            stage_started = time.perf_counter()
            d3d = _compute_3d_descriptors(geometry.mol)
            if not d3d:
                raise FastPredictionError(
                    "geometry_descriptors_failed",
                    "AIMNet2 geometry produced no 3D screening descriptors",
                    stage="feature_extraction",
                )
            desc_df, supp_df = self._extractor.extract_raw_descriptors_from_memory(
                [canonical],
                np.asarray([validation.head_type], dtype=int),
                [{"props": quantum_props, "d3d": d3d}],
            )
            raw = pd.concat(
                [desc_df.reset_index(drop=True), supp_df.reset_index(drop=True)], axis=1
            ).replace([np.inf, -np.inf], np.nan)
            descriptor_seconds = time.perf_counter() - stage_started
            _check_deadline(deadline, "feature_extraction", timeout_seconds)

            stage_started = time.perf_counter()
            final = self._final_predictions(raw)
            final_seconds = time.perf_counter() - stage_started
            _check_deadline(deadline, "final_prediction", timeout_seconds)

            total_seconds = time.perf_counter() - request_started
            provenance = dict(quantum_result.get("provenance", {}))
            provenance.update(
                {
                    "result_schema": FAST_RESULT_SCHEMA,
                    "prediction_level": FAST_PREDICTION_LEVEL,
                    "screening_only": True,
                    "formal_quantum_route": False,
                    "calculation_performed": True,
                    "model_training_geometry_signature": XTB_REFERENCE_SIGNATURE,
                    "inference_geometry_signature": selected.geometry_signature,
                    "raw_quantum_source": f"unimol2_84m_predicted_{UNIMOL2_TARGET_COUNT}",
                    "raw_quantum_persistence": "none",
                    "shared_quantum_cache_access": "none",
                    "shared_quantum_cache_write": "none",
                    "unimol_release_version": self._unimol.run_dir.name,
                    "unimol_bundle_checksum": self._unimol.bundle_checksum,
                    "predictive_model_dir": str(self.predictive_model_dir),
                    "predictive_model_version": self._ensemble["manifest"]["version"],
                }
            )
            result = {
                "status": "complete",
                "route": "fast_approximate_screening",
                "screening_only": True,
                "session_cache_hit": False,
                "input": self._input_provenance(
                    smiles, validation, canonical, atomic_numbers,
                ),
                "strategy": asdict(selected) | {"geometry_signature": selected.geometry_signature},
                "geometry": {
                    "source": "AIMNet2-relaxed",
                    "n_embedded": geometry.n_embedded,
                    "n_finite_ranked": geometry.n_finite_ranked,
                    "n_relaxed_successful": geometry.n_relaxed_successful,
                    "selected_pre_relax_rank": geometry.selected_pre_relax_rank,
                    "pre_relax_energy_ev": geometry.pre_relax_energy,
                    "relaxed_energy_ev": geometry.relaxed_energy,
                    "max_force_ev_per_angstrom": geometry.max_force,
                },
                "predictions": final,
                "provenance": provenance,
                "timings": {
                    "validation_seconds": validation_seconds,
                    **geometry.timings,
                    "unimol2_quantum_prediction_seconds": quantum_seconds,
                    "descriptor_extraction_seconds": descriptor_seconds,
                    "final_strength_stability_seconds": final_seconds,
                    "cold_model_load_seconds": 0.0 if was_warm else warmup_result["load_seconds"],
                    "total_seconds": total_seconds,
                },
                "warnings": [
                    "Approximate screening only; do not use as a formal xTB/Multiwfn result.",
                    "Model training geometry is xTB reference; this request used AIMNet2-relaxed inference geometry.",
                    "The result was not written to shared quantum cache, libraries, training data, outputs, or release assets.",
                ],
            }
            if use_session_cache:
                self._cache.put(cache_key, result)
            return result


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Cache-first single-salt Strength/Stability prediction"
    )
    parser.add_argument("--smiles", required=True, help="User-supplied salt SMILES")
    parser.add_argument(
        "--strategy", choices=sorted(FAST_STRATEGIES), default=DEFAULT_STRATEGY_NAME
    )
    parser.add_argument("--timeout-seconds", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--predictive-model-dir", default=None)
    parser.add_argument("--unimol-version", default=None)
    parser.add_argument("--no-session-cache", action="store_true")
    parser.add_argument(
        "--force-fast",
        action="store_true",
        help="Bypass the read-only shared-cache lookup for a fast-path diagnostic",
    )
    args = parser.parse_args(argv)

    try:
        service = FastPredictionService(
            predictive_model_dir=args.predictive_model_dir,
            unimol_version=args.unimol_version,
        )
        predict_method = service.predict if args.force_fast else service.predict_auto
        result = predict_method(
            args.smiles,
            strategy=args.strategy,
            timeout_seconds=args.timeout_seconds,
            use_session_cache=not args.no_session_cache,
        )
    except FastPredictionError as exc:
        print(json.dumps(exc.to_dict(), indent=2, ensure_ascii=False, default=_json_default))
        return 2
    print(json.dumps(result, indent=2, ensure_ascii=False, default=_json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
