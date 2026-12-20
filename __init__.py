import os
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent
if (_PROJECT_ROOT / '.frozen_baseline').exists():
    raise RuntimeError('Frozen baseline: do not execute this snapshot. Use the separate test workspace.')
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from .config import Config
from .generation.smiles_utils import (
    normalize_smiles, classify_head_type, validate_molecule,
    count_head_groups, is_mono_salt,
    strip_counterions, make_chloride_salt_smiles,
)


_LAZY_EXPORTS = {
    "FeatureExtractor": (".core.feature_extraction", "FeatureExtractor"),
    "fit_objective_transformers": (".core.train_model", "fit_objective_transformers"),
    "apply_objective_transform": (".core.train_model", "apply_objective_transform"),
    "build_model_list_gp": (".core.train_model", "build_model_list_gp"),
    "predict_mtgp": (".core.train_model", "predict_mtgp"),
    "inverse_transform_objectives": (".core.train_model", "inverse_transform_objectives"),
    "estimate_noise_lower_bounds": (".core.train_model", "estimate_noise_lower_bounds"),
    "multi_objective_alternating_split": (".core.train_model", "multi_objective_alternating_split"),
    "run_pool_qehvi": (".core.pool_qehvi", "run_pool_qehvi"),
    "extract_pareto_front": (".core.pool_qehvi", "extract_pareto_front"),
    "build_virtual_library": (".generation.build_library", "build_virtual_library"),
    "build_fragment_library": (".generation.build_library", "build_fragment_library"),
    "plot_pareto_2d": (".core.visualize", "plot_pareto_2d"),
    "plot_feature_importance": (".core.visualize", "plot_feature_importance"),
    "export_recommendations": (".core.visualize", "export_recommendations"),
}


def __getattr__(name):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _LAZY_EXPORTS[name]
    from importlib import import_module
    value = getattr(import_module(module_name, __name__), attr_name)
    globals()[name] = value
    return value


__all__ = [
    "Config",
    "normalize_smiles",
    "classify_head_type",
    "validate_molecule",
    "count_head_groups",
    "is_mono_salt",
    "strip_counterions",
    "make_chloride_salt_smiles",
    *_LAZY_EXPORTS,
]
