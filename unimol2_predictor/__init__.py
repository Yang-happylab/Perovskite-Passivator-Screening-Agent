# -*- coding: utf-8 -*-
"""Uni-Mol2 quantum-property training and inference interfaces."""

from .config import (
    BACKEND_ID,
    MODEL_SIZE,
    EMBEDDING_DIM,
    GEOMETRY_SIGNATURE,
    RunConfig,
    DEFAULT_RUN_CONFIG,
)
from .schemas import (
    TargetManifest,
    TargetFieldMeta,
    TargetManifestStatus,
    SampleRecord,
    ConformerRecord,
    SampleDataset,
    DatasetSummary,
    SplitManifest,
    RunManifest,
    CheckpointMeta,
    MetricRecord,
    EvaluationResult,
)
from .split import (
    chemical_space_split,
    load_split_manifest,
    save_chemical_space_split_audit,
    save_split_manifest,
    stratified_split,
)
from .plots import plot_loss_curve, plot_per_target_metrics, plot_scatter
from .target_discovery import discover_targets_from_dicts, discover_targets
from .data import align_dataset, _check_eligibility
