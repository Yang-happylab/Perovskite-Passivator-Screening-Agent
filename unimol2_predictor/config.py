# -*- coding: utf-8 -*-
"""
Portable run-configuration helpers for the Uni-Mol2 quantum-property predictor.

All paths are resolved through pool_bo.paths so the package remains portable
across drives, WSL mounts, and machines.  No fixed username or drive letter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

from pool_bo.paths import output_path, project_path


# ---- fixed backend identity (U0b will verify at runtime) ----------------

BACKEND_ID = "unimol2"
MODEL_SIZE = "84M"
EMBEDDING_DIM = 768

# ---- geometry pipeline signature ----------------------------------------
# This encodes the ETKDGv3+MMFF94 protocol with default parameters.
# Every run manifest records it so that incompatible geometry changes
# are detected on resume.
GEOMETRY_SIGNATURE = "etkdgv3_mmff94_u0_v1"
AIMNET2_GEOMETRY_SIGNATURE = "etkdgv3_aimnet2_u1a1_v1"
XTB_REFERENCE_SIGNATURE = "xtb_reference_u1a2_v1"

# ---- element set supported by Uni-Mol2 84M ------------------------------

UNIMOL2_ATOMIC_NUMBERS: Tuple[int, ...] = (1, 5, 6, 7, 8, 9, 15, 16, 17, 35, 53)

# ---- target discovery thresholds -----------------------------------------

MIN_COVERAGE_FRACTION: float = 0.5

# ---- quantum section prefixes (for field classification) ------------------

QUANTUM_SECTION_PREFIXES: Dict[str, str] = {
    "xtb_": "props",
    "mwfn_": "props",
    "cal_": "cal",
}

# ---- cheap-label prefixes to exclude from quantum target manifest ---------
# Fields starting with any of these are RDKit/Mordred and stay out of the
# quantum-v2 target contract.

NON_QUANTUM_PREFIXES: Tuple[str, ...] = (
    "SUP_", "Mordred_",
)

# ---- quantum field category map (prefix -> category string) ----------------

FIELD_CATEGORY_MAP: Dict[str, str] = {
    "xtb_Energy": "electronic",
    "xtb_HOMO": "electronic",
    "xtb_LUMO": "electronic",
    "xtb_Gap": "electronic",
    "xtb_Dipole": "polarity",
    "xtb_WBO": "bond_order",
    "mwfn_ESP_": "esp",
    "mwfn_ALIE_": "alie",
    "mwfn_Vol_": "volume",
    "mwfn_Pol_": "volume",
    "mwfn_ADCH_": "adch",
    "mwfn_f_plus_": "reactivity",
    "mwfn_f_minus_": "reactivity",
    "mwfn_f_zero_": "reactivity",
    "mwfn_Dualf_": "reactivity",
    "cal_ESP_": "esp",
    "cal_Vol_": "volume",
    "cal_Pol_": "volume",
    "cal_ADCH_": "adch",
    "cal_HOMO": "electronic",
    "cal_LUMO": "electronic",
    "cal_Gap": "electronic",
    "cal_Dipole": "polarity",
    "cal_Energy": "electronic",
}


# ---- run configuration dataclass ----------------------------------------

DEFAULT_MAX_EPOCHS = 300
DEFAULT_EARLY_STOPPING_PATIENCE = 20

@dataclass
class RunConfig:
    n_conformers: int = 4
    conformer_seed: int = 42
    mmff_optimize: bool = True

    test_ratio: float = 0.15
    val_ratio: float = 0.10
    split_seed: int = 42
    min_test_samples: int = 100

    batch_size: int = 16
    max_epochs: int = DEFAULT_MAX_EPOCHS
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    early_stopping_patience: int = DEFAULT_EARLY_STOPPING_PATIENCE
    lr_scheduler_patience: int = 5
    lr_scheduler_factor: float = 0.5
    head_hidden_dims: List[int] = field(default_factory=lambda: [512, 256])
    head_dropout: float = 0.1
    backbone_frozen: bool = True
    seed: int = 42

    # Smoke-mode overrides
    smoke_n_molecules: int = 16
    smoke_max_epochs: int = 1
    smoke_batch_size: int = 8
    smoke_n_conformers: int = 2

    output_root: str = "outputs/models/unimol2"
    diagnostics_root: str = "outputs/models/unimol2/audits"
    cache_root: str = "data/cache/unimol2"

    @property
    def output_dir(self) -> Path:
        return project_path(self.output_root)

    @property
    def diagnostics_dir(self) -> Path:
        return project_path(self.diagnostics_root)

    @property
    def cache_dir(self) -> Path:
        return project_path(self.cache_root)

    def run_dir(self, run_id: str) -> Path:
        return self.output_dir / run_id


# ---- default instance ---------------------------------------------------

DEFAULT_RUN_CONFIG = RunConfig()
