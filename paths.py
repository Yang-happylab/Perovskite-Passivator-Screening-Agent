"""Portable filesystem path resolution for pool_bo.

Project-owned files are always resolved from this repository directory, never
from the current working directory. Machine-specific external resources use
environment variables first and portable auto-detection second.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data"
INPUTS_ROOT = DATA_ROOT / "inputs"
STATE_ROOT = DATA_ROOT / "state"
CACHE_ROOT = DATA_ROOT / "cache"
OUTPUTS_ROOT = PROJECT_ROOT / "outputs"
RELEASE_ROOT = PROJECT_ROOT / "release"
INTEGRITY_ROOT = DATA_ROOT / "integrity"


def output_version(path: Path) -> int:
    """Numeric ordering for versioned outputs. Unversioned runs retain their existing ordering."""
    match = re.fullmatch(r"[a-z][a-z0-9_]*_v([1-9][0-9]*)", path.name)
    return int(match[1]) if match else 0


def next_output_name(root: str | Path, prefix: str = "run") -> str:
    """Preview the next name without creating files or reserving a version."""
    if not re.fullmatch(r"[a-z][a-z0-9_]*", prefix):
        raise ValueError("Invalid output prefix")
    pattern = re.compile(rf"{prefix}_v([1-9][0-9]*)", re.IGNORECASE)
    version = max((int(match[1]) for p in Path(root).glob(f"{prefix}_v*")
                   if (match := pattern.fullmatch(p.name))), default=0)
    return f"{prefix}_v{version + 1}"


def versioned_output(root: str | Path, prefix: str = "run", *, staged: Path | None = None) -> Path:
    """Reserve the next output directory, or publish a finished directory by rename."""
    root = Path(root)
    name = next_output_name(root, prefix)
    root.mkdir(parents=True, exist_ok=True)
    while True:
        target = root / name
        try:
            if staged is None:
                target.mkdir()
            else:
                if target.exists() or target.is_symlink():
                    raise FileExistsError(target)
                staged.rename(target)
        except OSError:
            if target.exists() or target.is_symlink():
                candidate = next_output_name(root, prefix)
                if candidate != name:
                    name = candidate
                    continue
            raise
        return target


def _quantum_source() -> str:
    """Bind input data, calibration, geometry and field definitions for this process."""
    source = os.environ.get("POOL_BO_QUANTUM_SOURCE", "").strip().lower()
    if not source:
        if (STATE_ROOT / "fixed" / "shared_quantum_cache.sqlite").is_file():
            return "fixed"
        installed = (STATE_ROOT / "shared_quantum_cache.sqlite").is_file() or (
            STATE_ROOT / "calibration" / "xtb_calibration.pkl"
        ).is_file()
        return "dataset" if installed else "calculation"
    if source not in {"dataset", "calculation", "fixed"}:
        raise ValueError("POOL_BO_QUANTUM_SOURCE must be dataset, calculation or fixed")
    return source


QUANTUM_SOURCE = _quantum_source()
FIXED_QUANTUM = QUANTUM_SOURCE == "fixed"
NATIVE_QUANTUM = QUANTUM_SOURCE in {"calculation", "fixed"}


def quantum_state_path(relative: str) -> Path:
    if FIXED_QUANTUM:
        snapshot = env_path("POOL_BO_FIXED_STATE") or STATE_ROOT / "fixed"
        return snapshot / relative
    root = STATE_ROOT / "calculation" if NATIVE_QUANTUM else STATE_ROOT
    return root / relative


def input_path(filename: str) -> Path:
    """Return a managed project input path."""
    return INPUTS_ROOT / filename


def training_data_path() -> Path:
    return input_path("training_data.csv")


def device_data_path() -> Path:
    return input_path("device_data.csv")


def state_path(relative: str) -> Path:
    """Return a mutable project state path."""
    return STATE_ROOT / relative


def integrity_path(relative: str = "") -> Path:
    """Return a maintained identity/repair audit path."""
    return (INTEGRITY_ROOT / relative).resolve()


def repair_registry_path() -> Path:
    return integrity_path("repair_registry.csv")


def repair_manual_curation_path() -> Path:
    return integrity_path("repair_manual_curation.csv")


def repair_snapshot_dir() -> Path:
    return state_path("repair_snapshots")


def virtual_library_path() -> Path:
    """Return the active counterion-free virtual candidate list."""
    return state_path("virtual_library.csv")


def shared_quantum_cache_path() -> Path:
    """Return the sole writable source-independent raw quantum cache."""
    return quantum_state_path("shared_quantum_cache.sqlite")


def experimental_identity_index_path() -> Path:
    """Return the source-only ID-to-mol_id index for experimental molecules."""
    return state_path("experimental_identity_index.csv")


def user_exploration_index_path() -> Path:
    """Return the private, minimal identity index for workstation exploration.

    This is deliberately separate from managed candidate lists and the shared
    raw-quantum cache.  It records only user-selected identities and compact
    presentation metadata needed to reopen an exploration in the workstation.
    """
    return state_path("user_exploration/user_exploration.sqlite")


def commercial_state_dir() -> Path:
    """Return the managed, provenance-only commercial-library state directory."""
    return state_path("commercial")


def commercial_molecules_path() -> Path:
    return commercial_state_dir() / "commercial_molecules.csv"


def commercial_catalog_records_path() -> Path:
    return commercial_state_dir() / "commercial_catalog_records.csv"


def commercial_qc_path() -> Path:
    return commercial_state_dir() / "commercial_qc.csv"


def commercial_import_manifest_path() -> Path:
    return commercial_state_dir() / "import_manifest.json"


def source_cache_path(filename: str) -> Path:
    return state_path(f"source_cache/{filename}")


def descriptor_cache_dir() -> Path:
    """Return the sole disposable raw-descriptor cache directory."""
    return env_path("POOL_BO_DESCRIPTOR_CACHE_DIR") or CACHE_ROOT / "descriptors"


def training_state_dir() -> Path:
    return quantum_state_path("training")


def training_certification_root() -> Path:
    """Return versioned full-scan training-certification state."""
    return quantum_state_path("repair_certification")


def mollama_certification_root() -> Path:
    """MoLlama uses structure eligibility independently of quantum coverage."""
    return state_path("repair_certification") if FIXED_QUANTUM else training_certification_root()


def training_certification_latest_path() -> Path:
    """Return the atomically replaced pointer to the latest full scan."""
    return training_certification_root() / "latest.json"


def candidate_certification_root() -> Path:
    """Resolve structural membership independently of quantum target availability."""
    if training_certification_latest_path().is_file():
        return training_certification_root()
    return state_path("repair_certification")


def calibration_state_dir() -> Path:
    return quantum_state_path("calibration")


def strength_stability_bridge_state_path() -> Path:
    """Return the active, hash-verified device-proxy target pointer."""
    return state_path("strength_stability/latest_calibrated_targets.json")


def calibration_asset_path(filename: str) -> Path:
    return calibration_state_dir() / filename


def dft_properties_path() -> Path:
    return calibration_state_dir() / "dft_properties.csv"


def dft_3d_descriptors_path() -> Path:
    return calibration_state_dir() / "dft_3d_descriptors.csv"


def output_path(relative: str = "") -> Path:
    """Return a canonical generated-output path. New runs always write here."""
    return (OUTPUTS_ROOT / relative).resolve()


def runtime_log_dir() -> Path:
    """Return the sole active runtime-log directory for all components."""
    return output_path("logs")


def prediction_output_root() -> Path:
    return output_path("predictions")


def predictive_model_root() -> Path:
    return output_path("models/predictive")


def strength_stability_model_root() -> Path:
    """Return the versioned first-stage Strength/Stability mapping root."""
    return output_path("models/strength_stability")


def model_search_roots() -> tuple[Path, ...]:
    """Return the sole production model root."""
    return (predictive_model_root(),)


def calculation_cache_path() -> Path:
    return state_path("calculation/shared_quantum_cache.sqlite")


def calculation_xtb_dir() -> Path:
    return output_path("quantum/calculation/shared/xtb")


def calculation_structures_dir() -> Path:
    return output_path("quantum/calculation/shared/structures")


def shared_quantum_xtb_dir() -> Path:
    """Return the shared xTB artifact root, keyed only by ``mol_id``."""
    return calculation_xtb_dir() if NATIVE_QUANTUM else output_path("quantum/shared/xtb")


def shared_quantum_structures_dir() -> Path:
    """Return the shared optimized-structure root, keyed only by ``mol_id``."""
    if FIXED_QUANTUM:
        return output_path("quantum/shared/structures")
    return calculation_structures_dir() if NATIVE_QUANTUM else output_path("quantum/shared/structures")


def quantum_sandbox_root() -> Path:
    """Return the reusable, non-formal quantum-calculation sandbox root."""
    return output_path("quantum/calculation/sandbox")


def benchmark_output_root() -> Path:
    return output_path("benchmarks")


def viewer_output_root() -> Path:
    return output_path("viewers")


def release_path(relative: str = "") -> Path:
    """Return a version-controlled, explicitly published release asset path."""
    return (RELEASE_ROOT / relative).resolve()


def _expand(path: str | os.PathLike) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(path)))).resolve()


def project_path(path: str | os.PathLike) -> Path:
    """Resolve a path relative to the repository root."""
    candidate = Path(os.path.expandvars(os.path.expanduser(str(path))))
    if candidate.is_absolute():
        return candidate.resolve()
    return (PROJECT_ROOT / candidate).resolve()


def env_path(name: str) -> Path | None:
    value = os.environ.get(name, "").strip()
    if not value:
        return None
    candidate = Path(os.path.expandvars(os.path.expanduser(value)))
    if candidate.is_absolute():
        return candidate.resolve()
    return (PROJECT_ROOT / candidate).resolve()


def _first_existing(candidates: Iterable[Path], kind: str) -> Path | None:
    for candidate in candidates:
        if kind == "file" and candidate.is_file():
            return candidate.resolve()
        if kind == "dir" and candidate.is_dir():
            return candidate.resolve()
    return None


def external_dir(
    env_name: str,
    project_relative: str,
) -> Path:
    """Resolve an explicit external override or a canonical project location."""
    configured = env_path(env_name)
    if configured is not None:
        return configured
    return project_path(project_relative)


def dft_root() -> Path:
    return external_dir("POOL_BO_DFT_ROOT", "outputs/quantum/dft")


def atom_fchk_dir() -> Path:
    return external_dir("POOL_BO_ATOM_FCHK_DIR", "data/inputs/atomfchk")


def atom_refs_dir() -> Path:
    configured = env_path("XTB_ATOM_REFS_DIR")
    if configured is not None:
        return configured
    cache_base = env_path("XDG_CACHE_HOME") or (Path.home() / ".cache")
    cached = cache_base / "pool_bo"
    if cached.is_dir() and any(cached.glob("*.molden")):
        return cached.resolve()
    return (PROJECT_ROOT / "quantum" / "atom_refs").resolve()


def multiwfn_candidates() -> list[Path]:
    configured = env_path("MULTIWFN_EXE")
    candidates = [
        configured,
        PROJECT_ROOT / "tools" / "Multiwfn",
        Path.home() / "bin" / "Multiwfn",
        Path("/usr/local/bin/Multiwfn"),
    ]
    result = []
    for candidate in candidates:
        if candidate is not None and candidate not in result:
            result.append(candidate)
    return result


def multiwfn_lib_dir(executable: str | os.PathLike) -> Path | None:
    configured = env_path("MULTIWFN_LIB_DIR")
    candidates = [
        configured,
        Path(executable).expanduser().resolve().parent / "lib",
        Path.home() / "bin" / "lib",
        PROJECT_ROOT / "tools" / "lib",
    ]
    return _first_existing(
        [candidate for candidate in candidates if candidate is not None],
        "dir",
    )


def multiwfn_settings_path() -> Path:
    configured = env_path("MULTIWFN_SETTINGS")
    if configured is not None:
        return configured
    project_settings = PROJECT_ROOT / "tools" / "settings.ini"
    home_settings = Path.home() / "bin" / "settings.ini"
    return _first_existing([project_settings, home_settings], "file") or project_settings.resolve()


def xtb_candidates() -> list[Path]:
    configured = env_path("XTB_EXE")
    conda_prefix = os.environ.get("CONDA_PREFIX", "").strip()
    candidates = [
        configured,
        Path(conda_prefix) / "bin" / "xtb" if conda_prefix else None,
        PROJECT_ROOT / "tools" / "xtb",
        Path("/usr/local/bin/xtb"),
    ]
    return [
        candidate for candidate in candidates
        if candidate is not None
    ]


def three_dmol_js_path() -> Path:
    configured = env_path("POOL_BO_3DMOL_JS")
    return configured or (PROJECT_ROOT / "vendor" / "3Dmol-min.js").resolve()


def hwinfo_dir() -> Path:
    configured = env_path("POOL_BO_HWINFO_DIR")
    return configured or (PROJECT_ROOT / "tools" / "hwinfo").resolve()
