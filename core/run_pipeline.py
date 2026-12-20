# -*- coding: utf-8 -*-
"""
Main pipeline: Pool-based Multi-Objective Bayesian Optimization

Usage:
    python -m pool_bo.core.run_pipeline --model-dir outputs/models/predictive/train_v1

Or programmatically:
    from pool_bo.core.run_pipeline import run_pipeline
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config
from .feature_extraction import FeatureExtractor
from .pipeline_io import load_and_prepare_data, setup_logging
from .recommendation_run import (
    DEFAULT_RECOMMENDATION_QUOTA_PER_LIBRARY,
    PAIRED_POLICY,
    PARETO_POLICY,
    write_completed_recommendation_run,
)
from .prediction_diversity import audit_prediction_diversity
from .paired_ranking import PRIORITIES, paired_refit_scores
from .nested_ensemble import (
    load_nested_ensemble_model,
)
from ..generation.build_library import build_virtual_library
from ..paths import (
    versioned_output,
    project_path,
)
from ..model_contracts import (
    ModelContractError,
    inspect_predictive_model,
    resolve_predictive_model_dir,
)

logger = logging.getLogger(__name__)


def _project_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _resolve_output_root(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.join(_project_root(), path)


def _candidate_source(cfg):
    from ..paths import commercial_molecules_path, candidate_certification_root, virtual_library_path
    source = getattr(cfg, "CANDIDATE_SOURCE", "auto")
    if source == "auto":
        if virtual_library_path().is_file() and commercial_molecules_path().is_file():
            return "managed"
        return "certified" if (candidate_certification_root() / "latest.json").is_file() else "managed"
    return source


def _candidate_tables(cfg, existing, output_dir):
    from ..generation.commercial_library import certified_library_tables
    from ..paths import commercial_catalog_records_path, virtual_library_path

    if _candidate_source(cfg) == "certified":
        tables, provenance = certified_library_tables()
        virtual, commercial = tables["virtual"], tables["commercial"]
    else:
        commercial = None
        if virtual_library_path().is_file():
            virtual = pd.read_csv(virtual_library_path(), encoding="utf-8-sig")
        else:
            virtual = build_virtual_library(
                cfg, include_pubchem=True, include_chemspider=True, include_generated=True,
                existing_df=existing,
                validation_audit_path=os.path.join(output_dir, "candidate_structure_validation_audit.csv"),
                validation_summary_path=os.path.join(output_dir, "candidate_structure_validation_summary.json"),
            )
        provenance = {"source": "managed"}
    provenance["supplier_catalog"] = commercial_catalog_records_path().is_file()
    pool, audit = _merge_commercial_candidates(virtual, existing, commercial=commercial)
    if pool.empty:
        raise ValueError("No candidate identities in the selected libraries")
    return pool, audit, provenance


def _merge_commercial_candidates(
    pool_df: pd.DataFrame,
    existing_df: pd.DataFrame,
    *, commercial=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Merge the required commercial library with virtual candidates."""
    from ..generation.commercial_library import (
        merge_recommendation_candidates,
        require_commercial_library,
    )
    from ..generation.molecule_identity import molecule_id
    if commercial is None:
        require_commercial_library()
    excluded = {
        molecule_id(smiles)
        for smiles in existing_df["canonical_smiles"].dropna().astype(str)
    }
    merged, audit = merge_recommendation_candidates(
        pool_df, excluded_mol_ids=excluded, commercial=commercial,
    )
    logger.info(
        "Recommendation candidates: virtual=%d commercial-priority merged=%d overlap=%d",
        len(pool_df), len(merged), len(audit),
    )
    return merged, audit


def predict_pool_with_nested_ensemble(model_dir, cfg, pool_limit=None,
                                       top_n=DEFAULT_RECOMMENDATION_QUOTA_PER_LIBRARY):
    """Predict both managed libraries with the current adaptive-PCA model.

    Args:
        model_dir: Path to model directory from Step 2.4.
        cfg: Config instance.
        pool_limit: Max prediction-ready pool molecules (None = all).
        top_n: Recommendation quota for each library.

    Returns:
        result_df: DataFrame with mean/sigma/AD/recommendation fields.
        output_dir: Directory where results were saved.
    """
    from .training_context import validate_training_context
    validate_training_context(model_dir, cfg)
    ensemble = load_nested_ensemble_model(model_dir, cfg)
    from .pca_ensemble import SUPPORTED_FEATURE_CONTRACTS
    if ensemble["manifest"].get("feature_contract") not in SUPPORTED_FEATURE_CONTRACTS:
        raise ModelContractError("Unsupported predictive feature contract after preflight")
    return _predict_pool_with_adaptive_pca(
        model_dir, cfg, pool_limit=pool_limit, top_n=top_n,
        ensemble=ensemble,
    )



# ═══════════════════════════════════════════════════════════════════════════
# Pareto 工具函数
# ═══════════════════════════════════════════════════════════════════════════

def _extract_pareto_layers_reference(gain, ret):
    """Quadratic reference implementation for standard Pareto fronts.

    Returns pareto_rank array (1 = first front, 2 = second, ...).
    """
    gain = np.asarray(gain, dtype=float)
    ret = np.asarray(ret, dtype=float)
    n = len(gain)
    rank = np.zeros(n, dtype=int)
    remaining = np.arange(n)
    current_rank = 1

    while len(remaining) > 0:
        g = gain[remaining]
        r = ret[remaining]
        # Standard maximization dominance: no worse in either objective and
        # strictly better in at least one.  Exact duplicate points do not
        # dominate each other and therefore remain in the same layer.
        mask = np.ones(len(g), dtype=bool)
        for i in range(len(g)):
            dominates = (g >= g[i]) & (r >= r[i]) & (
                (g > g[i]) | (r > r[i])
            )
            if np.any(dominates):
                mask[i] = False
        front = remaining[mask]
        rank[front] = current_rank
        remaining = remaining[~mask]
        current_rank += 1

    return rank


def _extract_pareto_layers(gain, ret):
    """Return standard two-objective Pareto layers in O(n log n) time.

    A candidate dominates another when it is no worse in either maximization
    objective and strictly better in at least one.  Points are processed by
    descending gain and retention.  Exact coordinate duplicates are queried
    and updated as one group so they remain in the same layer, while an equal
    value in only one objective is correctly dominated by the better value in
    the other objective.
    """
    gain = np.asarray(gain, dtype=float)
    ret = np.asarray(ret, dtype=float)
    if gain.shape != ret.shape:
        raise ValueError("gain and ret must have identical shapes")
    n = len(gain)
    if n == 0:
        return np.zeros(0, dtype=int)
    if not (np.isfinite(gain).all() and np.isfinite(ret).all()):
        return _extract_pareto_layers_reference(gain, ret)

    unique_ret = np.unique(ret)
    retention_index = np.searchsorted(unique_ret, ret)
    # Reverse the ascending coordinate: prefix positions are strictly higher
    # retention values.  Fenwick nodes store the maximum layer seen so far.
    reverse_index = len(unique_ret) - retention_index
    tree = np.zeros(len(unique_ret) + 1, dtype=int)
    rank = np.ones(n, dtype=int)
    order = np.lexsort((-ret, -gain))

    def query(position: int) -> int:
        best = 0
        while position > 0:
            best = max(best, int(tree[position]))
            position -= position & -position
        return best

    def update(position: int, value: int) -> None:
        while position < len(tree):
            if value > tree[position]:
                tree[position] = value
            position += position & -position

    start = 0
    while start < n:
        stop = start + 1
        first = order[start]
        while (
            stop < n
            and gain[order[stop]] == gain[first]
            and ret[order[stop]] == ret[first]
        ):
            stop += 1
        group = order[start:stop]
        group_rank = query(int(reverse_index[first])) + 1
        rank[group] = group_rank
        update(int(reverse_index[first]), group_rank)
        start = stop
    return rank


def _assign_pareto_region(gain, ret, pareto_rank, n_bins=3):
    """Assign each molecule to a Pareto region based on its position.

    Returns array of labels: 'high_strength_edge', 'high_stability_edge',
    'balanced_knee', 'dominated_backup'.
    """
    gain = np.asarray(gain, dtype=float)
    ret = np.asarray(ret, dtype=float)
    n = len(gain)
    region = np.full(n, "dominated_backup", dtype=object)

    # Only consider front-1 and front-2 for edge/knee classification
    front_mask = pareto_rank <= 2

    gain_pct = np.zeros_like(gain)
    ret_pct = np.zeros_like(ret)
    front_gain = gain[front_mask]
    front_ret = ret[front_mask]
    if len(front_gain) > 0:
        gain_min, gain_max = front_gain.min(), front_gain.max()
        ret_min, ret_max = front_ret.min(), front_ret.max()
        gain_range = max(gain_max - gain_min, 1e-10)
        ret_range = max(ret_max - ret_min, 1e-10)
        gain_pct[front_mask] = (gain[front_mask] - gain_min) / gain_range
        ret_pct[front_mask] = (ret[front_mask] - ret_min) / ret_range

    # Edge detection on front-1/2: high in one direction, not the other
    for i in range(n):
        if pareto_rank[i] > 2:
            continue
        gp, rp = gain_pct[i], ret_pct[i]
        if gp >= 0.67 and rp < 0.67:
            region[i] = "high_strength_edge"
        elif rp >= 0.67 and gp < 0.67:
            region[i] = "high_stability_edge"
        elif gp >= 0.33 and rp >= 0.33:
            region[i] = "balanced_knee"
        else:
            region[i] = "dominated_backup"
    return region


def _hypervolume_2d(gain, ret, reference_gain, reference_ret):
    """Return exact 2D maximization hypervolume above a fixed reference."""
    gain = np.asarray(gain, dtype=float)
    ret = np.asarray(ret, dtype=float)
    finite = np.isfinite(gain) & np.isfinite(ret)
    gain, ret = gain[finite], ret[finite]
    if len(gain) == 0:
        return 0.0

    # Descending gain makes the retained best retention a skyline.  Every time
    # retention increases, the new horizontal strip extends from the fixed
    # reference gain to the current point's gain.
    order = np.lexsort((-ret, -gain))
    best_ret = float(reference_ret)
    hypervolume = 0.0
    for current_gain, current_ret in zip(gain[order], ret[order]):
        if current_gain <= reference_gain or current_ret <= best_ret:
            continue
        hypervolume += (
            (float(current_gain) - float(reference_gain))
            * (float(current_ret) - best_ret)
        )
        best_ret = float(current_ret)
    return float(max(hypervolume, 0.0))


def _compute_deterministic_hvi(pool_gain, pool_ret, train_gain, train_ret):
    """2D hypervolume improvement for each candidate relative to training."""
    pool_gain = np.asarray(pool_gain, dtype=float)
    pool_ret = np.asarray(pool_ret, dtype=float)
    train_gain = np.asarray(train_gain, dtype=float)
    train_ret = np.asarray(train_ret, dtype=float)

    finite_train = np.isfinite(train_gain) & np.isfinite(train_ret)
    train_gain, train_ret = train_gain[finite_train], train_ret[finite_train]
    if len(train_gain) == 0:
        return np.zeros(len(pool_gain), dtype=float)

    train_rank = _extract_pareto_layers(train_gain, train_ret)
    front_g = train_gain[train_rank == 1]
    front_r = train_ret[train_rank == 1]
    # The reference is fixed from the complete strict-OOF prediction set, not
    # from the changing candidate front.  It is no better than any training
    # prediction in either objective and therefore defines a reproducible
    # model-scale rectangle.
    ref_g = float(np.min(train_gain))
    ref_r = float(np.min(train_ret))
    base_hv = _hypervolume_2d(front_g, front_r, ref_g, ref_r)
    hvi = np.zeros(len(pool_gain))
    for i in range(len(pool_gain)):
        if not (np.isfinite(pool_gain[i]) and np.isfinite(pool_ret[i])):
            continue
        new_hv = _hypervolume_2d(
            np.append(front_g, pool_gain[i]),
            np.append(front_r, pool_ret[i]),
            ref_g,
            ref_r,
        )
        hvi[i] = max(0.0, new_hv - base_hv)
    return hvi


def _diverse_candidate_indices(
    candidates: pd.DataFrame,
    limit: int,
    max_tanimoto: float,
    existing_smiles=(),
) -> list:
    """Greedily retain ranked candidates without near-duplicate structures."""
    if limit <= 0 or candidates.empty:
        return []
    if "canonical_smiles" not in candidates.columns or max_tanimoto >= 1.0:
        return list(candidates.index[:limit])

    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    selected = []
    selected_fingerprints = []
    for smiles in existing_smiles:
        molecule = Chem.MolFromSmiles(str(smiles))
        if molecule is not None:
            selected_fingerprints.append(generator.GetFingerprint(molecule))

    for index, row in candidates.iterrows():
        molecule = Chem.MolFromSmiles(str(row["canonical_smiles"]))
        if molecule is None:
            continue
        fingerprint = generator.GetFingerprint(molecule)
        if selected_fingerprints:
            similarities = DataStructs.BulkTanimotoSimilarity(
                fingerprint, selected_fingerprints,
            )
            if max(similarities) > max_tanimoto:
                continue
        selected.append(index)
        selected_fingerprints.append(fingerprint)
        if len(selected) >= limit:
            break
    return selected


def _select_two_tier_recommendations(
    df: pd.DataFrame,
    quota_per_library: int,
    *,
    max_pareto_layer: int = 3,
    reserve_per_tier: int = 6,
    max_tanimoto: float = 0.85,
) -> pd.DataFrame:
    """Apply the fixed 50/50 library and steady/exploratory selection policy.

    Commercial and virtual candidates never compete for quota.  Inside each
    library, exactly half of an even quota is reserved for steady candidates
    using safe objectives and half for exploratory candidates using mean
    objectives.  The groups are disjoint and deterministic.  Standard Pareto
    layers provide the selection gate; no candidate outside
    ``max_pareto_layer`` is silently backfilled just to satisfy quota.
    Extreme AD-risk rows remain audit-only. Within the gate, paired refit
    scores take precedence over the Pareto and HVI tie breakers.
    """
    if quota_per_library < 2 or quota_per_library % 2:
        raise ValueError(
            "quota_per_library must be an even integer of at least 2 "
            "to preserve the fixed 50/50 tier policy"
        )
    if max_pareto_layer < 1:
        raise ValueError("max_pareto_layer must be at least 1")
    if reserve_per_tier < 0:
        raise ValueError("reserve_per_tier cannot be negative")
    if not 0.0 <= max_tanimoto <= 1.0:
        raise ValueError("max_tanimoto must lie in [0, 1]")

    ranked = df.copy()
    ranked["_selection_identity"] = (
        ranked["mol_id"].astype(str)
        if "mol_id" in ranked.columns
        else ranked.index.to_series().map(lambda value: f"row_{value:012d}")
    )
    ranked["recommendation_library"] = ranked.get(
        "candidate_origin", pd.Series("virtual", index=ranked.index)
    ).fillna("virtual").astype(str).str.lower()
    ranked.loc[
        ~ranked["recommendation_library"].isin({"commercial", "virtual"}),
        "recommendation_library",
    ] = "virtual"
    ranked["source_priority"] = ranked["recommendation_library"].map(
        {"commercial": 0, "virtual": 1}
    ).astype(int)
    ranked["frontier_push"] = ranked.get("mean_hvi", ranked["hvi"]).astype(float)
    ranked["selected_for_recommendation"] = False
    ranked["is_experimental"] = ranked.get(
        "is_experimental", pd.Series(False, index=ranked.index)
    ).map(lambda value: str(value).lower() == "true")
    ranked["counts_toward_untested_quota"] = False
    ranked["selected_for_reserve"] = False
    ranked["recommendation_tier"] = "unselected"
    ranked["recommendation_mode"] = "unselected"
    ranked["recommendation_quadrant"] = "unselected"
    ranked["selection_policy_tier"] = "unassigned"
    ranked["selection_reason"] = "not_selected"
    ranked["selection_risk_score"] = np.nan
    ranked["uncertainty_score"] = np.nan
    ranked["selection_pareto_rank_within_tier"] = pd.NA
    ranked["selection_candidate_rank_within_tier"] = pd.NA
    ranked["selection_rank_within_tier"] = pd.NA
    ranked["reserve_rank_within_tier"] = pd.NA
    ranked["recommendation_rank_within_library"] = pd.NA

    tier_quota = quota_per_library // 2
    tier_specs = {
        "conservative": {
            "bucket": "low_risk",
            "mode": "low_risk_steady",
            "gain": "safe_strength",
            "ret": "safe_stability",
            "sort": [
                "selection_pareto_rank_within_tier", "hvi",
                "safe_recommendation_score", "selection_risk_score",
                "_selection_identity",
            ],
            "ascending": [True, False, False, True, True],
            "reason": "safe_pareto_low_risk_steady",
        },
        "exploratory": {
            "bucket": "high_risk",
            "mode": "high_risk_high_return",
            "gain": "pred_strength_mean",
            "ret": "pred_stability_mean",
            "sort": [
                "selection_pareto_rank_within_tier", "mean_hvi",
                "recommendation_score", "selection_risk_score",
                "_selection_identity",
            ],
            "ascending": [True, False, False, True, True],
            "reason": "mean_pareto_high_risk_high_return",
        },
    }

    priorities = set(PRIORITIES.values())
    if priorities.intersection(ranked.columns):
        if not priorities.issubset(ranked.columns):
            raise ValueError("Both paired refit priorities are required")
        for tier, spec in tier_specs.items():
            field = PRIORITIES[tier]
            values = ranked[field].to_numpy(dtype=float)
            if not np.isfinite(values).all() or (values < 0).any() or (
                tier == "conservative" and (values > 1).any()
            ):
                raise ValueError(f"Invalid paired refit scores in {field}")
            spec["sort"].insert(0, field)
            spec["ascending"].insert(0, False)
            spec["reason"] = field + "_within_" + spec["reason"]

    for library in ("commercial", "virtual"):
        library_index = ranked.index[ranked["recommendation_library"] == library]
        if len(library_index) == 0:
            logger.warning("Recommendation library %s has no candidates", library)
            continue

        admissible_index = ranked.index[
            (ranked["recommendation_library"] == library)
            & ranked["ad_risk_level"].astype(str).ne("high")
        ]
        extreme_index = library_index.difference(admissible_index)
        ranked.loc[extreme_index, "selection_policy_tier"] = "extreme_risk_audit_only"
        ranked.loc[extreme_index, "selection_reason"] = "extreme_ad_risk_audit_only"
        if len(admissible_index) == 0:
            logger.warning("Recommendation library %s has no non-high-AD candidates", library)
            continue

        subset = ranked.loc[admissible_index]
        risk_parts = [
            subset["pred_strength_sigma"].rank(pct=True, method="average"),
            subset["pred_stability_sigma"].rank(pct=True, method="average"),
        ]
        if "ad_distance" in subset.columns:
            risk_parts.append(subset["ad_distance"].rank(pct=True, method="average"))
        elif "ad_penalty" in subset.columns:
            risk_parts.append(subset["ad_penalty"].rank(pct=True, method="average"))
        risk_score = sum(risk_parts) / len(risk_parts)
        ranked.loc[admissible_index, "selection_risk_score"] = risk_score
        ranked.loc[admissible_index, "uncertainty_score"] = risk_score

        risk_order = ranked.loc[admissible_index].sort_values(
            ["selection_risk_score", "_selection_identity"],
            ascending=[True, True], kind="mergesort",
        ).index
        low_count = (len(risk_order) + 1) // 2
        risk_buckets = {
            "low_risk": risk_order[:low_count],
            "high_risk": risk_order[low_count:],
        }
        library_selected = []
        library_original_selected = []

        for tier, spec in tier_specs.items():
            bucket_index = risk_buckets[spec["bucket"]]
            ranked.loc[bucket_index, "selection_policy_tier"] = tier
            if len(bucket_index) == 0:
                logger.warning("Recommendation quadrant %s_%s has no candidates", library, tier)
                continue

            tier_rank = _extract_pareto_layers(
                ranked.loc[bucket_index, spec["gain"]].to_numpy(dtype=float),
                ranked.loc[bucket_index, spec["ret"]].to_numpy(dtype=float),
            )
            ranked.loc[bucket_index, "selection_pareto_rank_within_tier"] = tier_rank
            qualified = ranked.loc[
                bucket_index[tier_rank <= max_pareto_layer]
            ].sort_values(
                spec["sort"], ascending=spec["ascending"], kind="mergesort",
            )
            ranked.loc[qualified.index, "selection_candidate_rank_within_tier"] = range(
                1, len(qualified) + 1
            )

            existing_smiles = (
                ranked.loc[library_selected, "canonical_smiles"].tolist()
                if library_selected and "canonical_smiles" in ranked.columns
                else []
            )
            original_selected = _diverse_candidate_indices(
                qualified,
                tier_quota,
                max_tanimoto,
                existing_smiles=(ranked.loc[library_original_selected, "canonical_smiles"].tolist()
                                 if library_original_selected and "canonical_smiles" in ranked else []),
            )
            library_original_selected.extend(original_selected)
            experimental_selected = [i for i in original_selected if ranked.at[i, "is_experimental"]]
            untested = qualified.loc[~qualified["is_experimental"]]
            selected = _diverse_candidate_indices(
                untested, tier_quota, max_tanimoto, existing_smiles=existing_smiles,
            )
            library_selected.extend(selected)
            remaining = untested.drop(index=selected)
            reserve = _diverse_candidate_indices(
                remaining,
                reserve_per_tier,
                max_tanimoto,
                existing_smiles=(
                    ranked.loc[selected, "canonical_smiles"].tolist()
                    if selected and "canonical_smiles" in ranked.columns
                    else []
                ),
            )

            quadrant = f"{library}_{spec['mode']}"
            for position, index in enumerate(experimental_selected, start=1):
                ranked.loc[index, [
                    "selected_for_recommendation", "recommendation_tier",
                    "recommendation_mode", "recommendation_quadrant",
                    "selection_reason", "selection_rank_within_tier",
                ]] = [True, tier, spec["mode"], quadrant, "already_tested_recommendation", position]
            for position, index in enumerate(selected, start=1):
                ranked.loc[index, "counts_toward_untested_quota"] = True
                ranked.loc[index, [
                    "selected_for_recommendation", "recommendation_tier",
                    "recommendation_mode", "recommendation_quadrant",
                    "selection_reason", "selection_rank_within_tier",
                ]] = [True, tier, spec["mode"], quadrant, spec["reason"], position]
            for position, index in enumerate(reserve, start=1):
                ranked.loc[index, [
                    "selected_for_reserve", "recommendation_mode",
                    "recommendation_quadrant", "selection_reason",
                    "reserve_rank_within_tier",
                ]] = [True, spec["mode"], quadrant, "qualified_reserve", position]

            if len(selected) < tier_quota:
                logger.warning(
                    "Recommendation quadrant %s selected %d/%d after Pareto and diversity gates",
                    quadrant, len(selected), tier_quota,
                )

        chosen = ranked.loc[library_selected].copy()
        if not chosen.empty:
            chosen["_tier_order"] = chosen["recommendation_tier"].map(
                {"conservative": 0, "exploratory": 1}
            )
            chosen = chosen.sort_values(
                ["_tier_order", "selection_rank_within_tier", "_selection_identity"],
                kind="mergesort",
            )
            ranked.loc[chosen.index, "recommendation_rank_within_library"] = range(
                1, len(chosen) + 1
            )
    return ranked


def _selected_recommendations(df: pd.DataFrame) -> pd.DataFrame:
    """Return only selected rows in commercial-first, tier-first order."""
    tier_order = {"conservative": 0, "exploratory": 1}
    selected = df.loc[df["selected_for_recommendation"].fillna(False)].copy()
    selected["_tier_order"] = selected["recommendation_tier"].map(tier_order).fillna(9)
    return selected.sort_values(
        ["is_experimental", "source_priority", "_tier_order", "selection_rank_within_tier", "_selection_identity"],
        ascending=[True, True, True, True, True], kind="mergesort",
    ).drop(columns=["_tier_order", "_selection_identity"]).reset_index(drop=True)


def _reserve_recommendations(df: pd.DataFrame) -> pd.DataFrame:
    """Return deterministic per-quadrant reserve rows."""
    reserve = df.loc[df["selected_for_reserve"].fillna(False)].copy()
    if reserve.empty:
        return reserve.drop(columns=["_selection_identity"], errors="ignore")
    return reserve.sort_values(
        ["source_priority", "recommendation_quadrant", "reserve_rank_within_tier",
         "_selection_identity"],
        ascending=[True, True, True, True], kind="mergesort",
    ).drop(columns=["_selection_identity"]).reset_index(drop=True)


def _recommendation_selection_summary(
    df: pd.DataFrame,
    quota_per_library: int,
) -> dict:
    """Build an auditable summary of fixed quadrant quotas and shortfalls."""
    tier_quota = quota_per_library // 2
    quadrants = []
    modes = {
        "conservative": "low_risk_steady",
        "exploratory": "high_risk_high_return",
    }
    for library in ("commercial", "virtual"):
        for tier, mode in modes.items():
            policy_mask = (
                (df["recommendation_library"] == library)
                & (df["selection_policy_tier"] == tier)
            )
            selected = int((policy_mask & df["counts_toward_untested_quota"]).sum())
            experimental_selected = int((policy_mask & df["selected_for_recommendation"] & df["is_experimental"]).sum())
            reserve = int((policy_mask & df["selected_for_reserve"]).sum())
            qualified = int((policy_mask & df["selection_candidate_rank_within_tier"].notna()).sum())
            quadrants.append({
                "quadrant": f"{library}_{mode}",
                "library": library,
                "tier": tier,
                "mode": mode,
                "quota": tier_quota,
                "qualified": qualified,
                "selected": selected,
                "experimental_selected": experimental_selected,
                "reserve": reserve,
                "shortfall": max(0, tier_quota - selected),
            })
    return {
        "policy": (PAIRED_POLICY if set(PRIORITIES.values()).issubset(df.columns)
                   else PARETO_POLICY),
        "quota_per_library": int(quota_per_library),
        "quota_per_tier": int(tier_quota),
        "selected_total": int(df["selected_for_recommendation"].sum()),
        "untested_selected_total": int(df["counts_toward_untested_quota"].sum()),
        "experimental_selected_total": int((df["selected_for_recommendation"] & df["is_experimental"]).sum()),
        "reserve_total": int(df["selected_for_reserve"].sum()),
        "quadrants": quadrants,
    }


def _load_strict_oof_pareto_reference(model_dir, cfg):
    """Load the active model's strict-OOF reference in prediction units.

    Pool predictions must not be compared directly with observed training labels
    for hypervolume: small-sample models can be correctly rank-informative while
    their predicted numerical spread is compressed.  The saved strict OOF
    predictions and sigmas are the like-for-like baseline for safe Pareto/HVI.
    """
    rows = {}
    expected_length = None
    for target_name, target_label in zip(cfg.OBJ_COLS, cfg.TARGET_KEYS):
        path = os.path.join(model_dir, target_label, "selected_model_oof.csv")
        if not os.path.isfile(path):
            logger.warning("Strict OOF Pareto reference unavailable: %s is missing", path)
            return None
        frame = pd.read_csv(path)
        required = {"oof_prediction", "oof_reliability_sigma"}
        if not required.issubset(frame.columns):
            logger.warning("Strict OOF Pareto reference unavailable: %s has no %s",
                           path, sorted(required - set(frame.columns)))
            return None
        if expected_length is None:
            expected_length = len(frame)
        elif len(frame) != expected_length:
            logger.warning("Strict OOF Pareto reference unavailable: target row counts differ")
            return None
        mean = frame["oof_prediction"].to_numpy(dtype=float)
        sigma = frame["oof_reliability_sigma"].to_numpy(dtype=float)
        if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(sigma))):
            logger.warning("Strict OOF Pareto reference unavailable: non-finite values in %s", path)
            return None
        rows[f"ref_{target_label}_mean"] = mean
        rows[f"ref_{target_label}_sigma"] = np.maximum(sigma, 0.0)

    reference = pd.DataFrame(rows)
    reference.attrs["reference_space"] = "strict_oof_model_scale"
    reference.attrs["model_dir"] = str(model_dir)
    return reference


def _align_residual_gp_oof_reference(oof_reference, deployment_candidates):
    """Apply the deployed GP uncertainty convention to the safe HVI reference."""
    if oof_reference is None:
        return None, {}
    floors = {
        label: float(predictor.residual_floor)
        for label, predictor in deployment_candidates.items()
        if predictor.model_type.startswith("ridge_residual_gp")
    }
    if not floors:
        return oof_reference, floors
    # Deployed residual GP omits its model sigma. OOF estimates still retain
    # that diagnostic, so use only the residual floor for the safe reference.
    ranking_reference = oof_reference.assign(**{
        f"ref_{label}_sigma": floor for label, floor in floors.items()
    })
    return ranking_reference, floors


def _required_feature_missing_fraction(raw: pd.DataFrame, preprocessor) -> tuple[np.ndarray, list[str]]:
    """Measure missingness only in the saved PCA input feature contract."""
    required = list(getattr(preprocessor, "input_feature_names", None) or [])
    if not required:
        raise RuntimeError("Saved PCA preprocessor has no input feature contract")
    required_frame = raw.reindex(columns=required)
    return required_frame.isna().mean(axis=1).to_numpy(dtype=float), required


def _model_scale_numeric_credibility(result_df: pd.DataFrame, oof_reference, cfg):
    """Flag numerical explosions without limiting ordinary model-scale exploration."""
    span_multiplier = float(getattr(cfg, "PREDICTION_NUMERIC_GUARD_SPANS", 10.0))
    if span_multiplier <= 0:
        raise ValueError("PREDICTION_NUMERIC_GUARD_SPANS must be positive")
    required_reference = {
        "ref_strength_mean", "ref_strength_sigma",
        "ref_stability_mean", "ref_stability_sigma",
    }
    has_reference = isinstance(oof_reference, pd.DataFrame) \
        and required_reference.issubset(oof_reference.columns)
    mask = np.ones(len(result_df), dtype=bool)
    bounds = {"source": "strict_oof" if has_reference else "pool_robust_fallback",
              "span_multiplier": span_multiplier, "targets": {}}
    for target in ("strength", "stability"):
        mean_col, sigma_col = f"pred_{target}_mean", f"pred_{target}_sigma"
        if has_reference:
            reference_mean = oof_reference[f"ref_{target}_mean"].to_numpy(dtype=float)
            reference_sigma = oof_reference[f"ref_{target}_sigma"].to_numpy(dtype=float)
        else:
            reference_mean = result_df[mean_col].to_numpy(dtype=float)
            reference_sigma = result_df[sigma_col].to_numpy(dtype=float)
        reference_mean = reference_mean[np.isfinite(reference_mean)]
        reference_sigma = reference_sigma[np.isfinite(reference_sigma)]
        if len(reference_mean) < 3:
            raise RuntimeError(f"Cannot establish numerical prediction guard for {target}")
        lo, hi = np.quantile(reference_mean, [0.01, 0.99])
        span = max(float(hi - lo), float(np.nanmedian(np.abs(reference_sigma))), 1e-8)
        mean_lo, mean_hi = float(lo - span_multiplier * span), float(hi + span_multiplier * span)
        sigma_hi = float(max(np.quantile(reference_sigma, 0.99), 0.0) + span_multiplier * span)
        mean = result_df[mean_col].to_numpy(dtype=float)
        sigma = result_df[sigma_col].to_numpy(dtype=float)
        mask &= np.isfinite(mean) & np.isfinite(sigma) & (mean >= mean_lo) & (mean <= mean_hi) \
            & (sigma >= 0.0) & (sigma <= sigma_hi)
        bounds["targets"][target] = {
            "mean_lower": mean_lo, "mean_upper": mean_hi, "sigma_upper": sigma_hi,
        }
    return mask, bounds


def postprocess_recommendations(result_df, cfg, train_df=None,
                                top_n=DEFAULT_RECOMMENDATION_QUOTA_PER_LIBRARY,
                                beta_explore=0.10, lambda_ad=0.30, oof_reference=None):
    """Annotate all eligible predictions and select two recommendation tiers.

    Args:
        result_df: Output from predict_pool_with_nested_ensemble.
        top_n: Recommendation quota for each library.
        beta_explore: Exploration weight on normalized sigma.
        lambda_ad: AD penalty weight in risk-adjusted score.
        oof_reference: Strict OOF mean/sigma reference in the saved model's
            prediction units.  When supplied, it is the only valid reference
            for safe Pareto HVI; observed training labels remain diagnostics.

    Returns:
        All eligible predictions with selection fields.  Use
        ``_selected_recommendations`` for the user-facing CSV.
    """
    df = result_df.copy()
    df["prediction_row_index"] = df.index

    # Drop molecules with NaN predictions in either target
    nan_mask = df["pred_strength_mean"].isna() | df["pred_stability_mean"].isna()
    n_nan = int(nan_mask.sum())
    if n_nan > 0:
        logger.info("Excluding %d molecules with NaN predictions (missing selected features)", n_nan)
        df = df[~nan_mask].reset_index(drop=True)

    # ── 1. Uncertainty source ──
    gain_ens = df["pred_strength_ensemble_sigma"].values ** 2
    ret_ens = df["pred_stability_ensemble_sigma"].values ** 2
    gain_ad_var = df.get("strength_ad_penalty", df["ad_penalty"]).values ** 2
    ret_ad_var = df.get("stability_ad_penalty", df["ad_penalty"]).values ** 2

    # Estimate floor variance from min sigma (floor = min observed sigma per target)
    gain_floor_var = df["pred_strength_sigma"].values ** 2 - gain_ens - gain_ad_var
    ret_floor_var = df["pred_stability_sigma"].values ** 2 - ret_ens - ret_ad_var
    gain_floor_var = np.maximum(gain_floor_var, 0)
    ret_floor_var = np.maximum(ret_floor_var, 0)

    # Per target: which component dominates?
    def _dominant_source(ens_var, floor_var, ad_var):
        sources = np.full(len(ens_var), "mixed", dtype=object)
        vals = np.stack([ens_var, floor_var, ad_var], axis=1)
        max_idx = np.argmax(vals, axis=1)
        labels = np.array(["ensemble", "residual_floor", "ad_penalty"])
        sources = labels[max_idx]
        # If one component > 60%, it's dominant; otherwise mixed
        total = ens_var + floor_var + ad_var + 1e-12
        dominant_mask = vals.max(axis=1) / total > 0.6
        sources[~dominant_mask] = "mixed"
        return sources

    df["uncertainty_source_strength"] = _dominant_source(
        gain_ens, gain_floor_var, gain_ad_var,
    )
    df["uncertainty_source_stability"] = _dominant_source(
        ret_ens, ret_floor_var, ret_ad_var,
    )

    # ── 2. Risk-adjusted score ──
    gain_m = df["pred_strength_mean"].values
    ret_m = df["pred_stability_mean"].values
    gain_s = df["pred_strength_sigma"].values
    ret_s = df["pred_stability_sigma"].values
    ad_p = df.get("ad_distance_ratio", df["ad_penalty"]).values

    # Normalize to [0,1]
    def _norm(x):
        x_min, x_max = np.nanmin(x), np.nanmax(x)
        if x_max - x_min < 1e-10:
            return np.zeros_like(x)
        return (x - x_min) / (x_max - x_min)

    norm_gain_m = _norm(gain_m)
    norm_ret_m = _norm(ret_m)
    norm_gain_s = _norm(gain_s)
    norm_ret_s = _norm(ret_s)
    norm_ad_p = _norm(ad_p)

    score = (norm_gain_m + norm_ret_m) / 2.0 \
            + beta_explore * (norm_gain_s + norm_ret_s) / 2.0 \
            - lambda_ad * norm_ad_p

    df["recommendation_score"] = score

    # ── 3. Pareto fields ──
    sigma_k = getattr(cfg, "PARETO_SIGMA_K", 0.5)
    explore_k = getattr(cfg, "PARETO_EXPLORE_K", 0.25)

    df["safe_strength"] = gain_m - sigma_k * gain_s
    df["safe_stability"] = ret_m - sigma_k * ret_s
    df["optimistic_strength"] = gain_m + explore_k * gain_s
    df["optimistic_stability"] = ret_m + explore_k * ret_s
    df["safe_recommendation_score"] = (
        _norm(df["safe_strength"].to_numpy(dtype=float))
        + _norm(df["safe_stability"].to_numpy(dtype=float))
    ) / 2.0

    df["pareto_rank"] = _extract_pareto_layers(
        df["safe_strength"].values, df["safe_stability"].values)
    df["pareto_front"] = df["pareto_rank"] == 1
    df["mean_pareto_rank"] = _extract_pareto_layers(gain_m, ret_m)
    df["mean_pareto_front"] = df["mean_pareto_rank"] == 1
    df["pareto_region"] = _assign_pareto_region(
        df["pred_strength_mean"].values, df["pred_stability_mean"].values,
        df["pareto_rank"].values)

    logger.info("Pareto: front-1=%d, front-2=%d, front-3=%d, >front-3=%d",
                int((df["pareto_rank"] == 1).sum()),
                int((df["pareto_rank"] == 2).sum()),
                int((df["pareto_rank"] == 3).sum()),
                int((df["pareto_rank"] > 3).sum()))

    # ── 3b. Deterministic HVI ──
    # Use strict OOF values for the training reference so pool and baseline
    # occupy the same compressed model scale.  Mixing predicted pool means with
    # observed labels falsely makes every candidate look far from the frontier.
    required_reference = {
        "ref_strength_mean", "ref_strength_sigma",
        "ref_stability_mean", "ref_stability_sigma",
    }
    if isinstance(oof_reference, pd.DataFrame) and required_reference.issubset(oof_reference.columns):
        ref_strength = oof_reference["ref_strength_mean"].to_numpy(dtype=float) \
            - sigma_k * oof_reference["ref_strength_sigma"].to_numpy(dtype=float)
        ref_stability = oof_reference["ref_stability_mean"].to_numpy(dtype=float) \
            - sigma_k * oof_reference["ref_stability_sigma"].to_numpy(dtype=float)
        df["hvi"] = _compute_deterministic_hvi(
            df["safe_strength"].values, df["safe_stability"].values,
            ref_strength, ref_stability,
        )
        df["mean_hvi"] = _compute_deterministic_hvi(
            df["pred_strength_mean"].values, df["pred_stability_mean"].values,
            oof_reference["ref_strength_mean"].to_numpy(dtype=float),
            oof_reference["ref_stability_mean"].to_numpy(dtype=float),
        )
        df["pareto_reference_space"] = "strict_oof_safe_model_scale"
        n_hvi = int(np.sum(df["hvi"] > 1e-10))
        logger.info("HVI: %d candidates improve strict-OOF model-scale hypervolume", n_hvi)
    else:
        df["hvi"] = 0.0
        df["mean_hvi"] = 0.0
        df["pareto_reference_space"] = "unavailable_no_strict_oof_reference"
        logger.warning("HVI disabled because no strict-OOF model-scale reference is available")

    # ── 4. Fixed 50/50 library and 50/50 risk-return selection ──
    # High AD-risk candidates remain visible in raw predictions but never fill
    # a formal quadrant.  Quota shortfalls are reported rather than silently
    # backfilled with candidates outside the configured Pareto layer gate.
    if train_df is not None:
        from ..generation.molecule_identity import molecule_id
        experimental_ids = {}
        identities = train_df.attrs.get("experimental_identities")
        if identities is None:
            identities = train_df.rename(columns={cfg.ID_COL: "experimental_id"}).to_dict("records")
        for experimental_row in identities:
            identity = molecule_id(experimental_row["canonical_smiles"])
            experimental_ids.setdefault(identity, []).append(str(experimental_row["experimental_id"]))
        df["is_experimental"] = df["mol_id"].isin(experimental_ids)
        df["experimental_ids"] = df["mol_id"].map(
            lambda identity: ";".join(experimental_ids.get(identity, []))
        )
    df = _select_two_tier_recommendations(
        df,
        top_n,
        max_pareto_layer=int(getattr(cfg, "RECOMMENDATION_MAX_PARETO_LAYER", 3)),
        reserve_per_tier=int(getattr(cfg, "RECOMMENDATION_RESERVE_PER_TIER", 6)),
        max_tanimoto=float(getattr(cfg, "RECOMMENDATION_MAX_TANIMOTO", 0.85)),
    )

    # ── 5. Interpretation notes ──
    gain_m_thresh = np.percentile(gain_m[~np.isnan(gain_m)], 60)
    ret_m_thresh = np.percentile(ret_m[~np.isnan(ret_m)], 60)
    gain_m_low = np.percentile(gain_m[~np.isnan(gain_m)], 30)
    ret_m_low = np.percentile(ret_m[~np.isnan(ret_m)], 30)
    gain_s_thresh = np.percentile(gain_s[~np.isnan(gain_s)], 40)
    ret_s_thresh = np.percentile(ret_s[~np.isnan(ret_s)], 40)
    strength_note = pd.Series(
        np.select(
            [gain_m > gain_m_thresh, gain_m >= gain_m_low],
            ["high predicted strength", "moderate strength"],
            default="low strength",
        ),
        index=df.index,
        dtype=object,
    )
    stability_note = pd.Series(
        np.select(
            [ret_m > ret_m_thresh, ret_m >= ret_m_low],
            ["high predicted stability", "moderate stability"],
            default="low stability",
        ),
        index=df.index,
        dtype=object,
    )
    strength_note += np.where(gain_s > gain_s_thresh, "; high uncertainty", "")
    stability_note += np.where(ret_s > ret_s_thresh, "; high uncertainty", "")
    strength_note += np.where(
        df["uncertainty_source_strength"].to_numpy() == "ad_penalty",
        "; uncertainty mainly from AD distance",
        "",
    )
    stability_note += np.where(
        df["uncertainty_source_stability"].to_numpy() == "ad_penalty",
        "; uncertainty mainly from AD distance",
        "",
    )
    df["strength_confidence_note"] = strength_note
    df["stability_confidence_note"] = stability_note
    df["ad_note"] = np.select(
        [df["ad_risk_level"] == "high", df["ad_risk_level"] == "medium"],
        [
            "high risk: retained for audit but excluded from recommendation tiers",
            "medium AD risk",
        ],
        default="within training domain",
    )
    df["recommendation_note"] = np.select(
        [
            df["recommendation_tier"] == "conservative",
            df["recommendation_tier"] == "exploratory",
        ],
        [
            "steady: safe Pareto-qualified within its source library",
            "exploratory: mean Pareto-qualified within its source library",
        ],
        default=np.where(
            df["selected_for_reserve"].fillna(False),
            "qualified reserve in the same library and risk-return quadrant",
            "not selected: retained in the prediction audit table",
        ),
    )

    return df


# ═══════════════════════════════════════════════════════════════════════════
# Pareto visual diagnostics
# ═══════════════════════════════════════════════════════════════════════════

def _plot_pareto_diagnostics(out, rec, train_df, output_dir, cfg, ensemble,
                              oof_reference=None):
    """Generate mean-space overview and safe-space Pareto diagnostics."""
    import matplotlib
    matplotlib.use("Agg")
    try:
        matplotlib.rcParams["font.family"] = "sans-serif"
        matplotlib.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "sans-serif"]
        matplotlib.rcParams["mathtext.fontset"] = "stix"
    except Exception:
        pass
    import matplotlib.pyplot as plt

    plot_dir = os.path.join(output_dir, "recommendation_plots", "pareto")
    os.makedirs(plot_dir, exist_ok=True)

    if "prediction_numerically_credible" in rec.columns:
        n_rejected = int((~rec["prediction_numerically_credible"].fillna(False)).sum())
        rec = rec.loc[rec["prediction_numerically_credible"].fillna(False)].reset_index(drop=True)
        if n_rejected:
            logger.info("Pareto plots omit %d numerical prediction outliers", n_rejected)
    if rec.empty:
        raise RuntimeError("No numerically credible recommendations are available for Pareto plotting")

    sigma_k = getattr(cfg, "PARETO_SIGMA_K", 0.5)
    required_reference = {
        "ref_strength_mean", "ref_strength_sigma",
        "ref_stability_mean", "ref_stability_sigma",
    }
    has_oof_reference = isinstance(oof_reference, pd.DataFrame) \
        and required_reference.issubset(oof_reference.columns)
    if has_oof_reference:
        train_mean_gain = oof_reference["ref_strength_mean"].to_numpy(dtype=float)
        train_mean_ret = oof_reference["ref_stability_mean"].to_numpy(dtype=float)
        train_mean_rank = _extract_pareto_layers(train_mean_gain, train_mean_ret)
        train_mean_front = train_mean_rank == 1
        train_safe_gain = train_mean_gain \
            - sigma_k * oof_reference["ref_strength_sigma"].to_numpy(dtype=float)
        train_safe_ret = train_mean_ret \
            - sigma_k * oof_reference["ref_stability_sigma"].to_numpy(dtype=float)
        train_safe_rank = _extract_pareto_layers(train_safe_gain, train_safe_ret)
        train_safe_front = train_safe_rank == 1
    else:
        train_mean_gain = np.empty(0, dtype=float)
        train_mean_ret = np.empty(0, dtype=float)
        train_mean_front = np.zeros(0, dtype=bool)
        train_safe_gain = np.empty(0, dtype=float)
        train_safe_ret = np.empty(0, dtype=float)
        train_safe_front = np.zeros(0, dtype=bool)
        logger.warning("Pareto overview omits training reference without strict OOF predictions")

    # ── Pool data ──
    # Pareto layers, HVI, and recommendation selection keep using safe values.
    # The primary overview alone uses prediction means to avoid visually
    # presenting the uncertainty-adjusted ceiling as a raw model ceiling.
    pool_gain = rec["safe_strength"].values.astype(float)
    pool_ret = rec["safe_stability"].values.astype(float)
    mean_gain = rec["pred_strength_mean"].values.astype(float)
    mean_ret = rec["pred_stability_mean"].values.astype(float)
    pareto_rank = rec["pareto_rank"].values
    ad_risk = rec["ad_risk_level"].values
    selected_mask = rec.get(
        "selected_for_recommendation", pd.Series(False, index=rec.index)
    ).fillna(False).to_numpy(dtype=bool)
    top_n_idx = np.flatnonzero(selected_mask)

    # ── 1. pareto_pool_overview.png ──
    fig, ax = plt.subplots(figsize=(10, 8), dpi=cfg.PLOT_DPI)
    if has_oof_reference:
        ax.scatter(train_mean_gain, train_mean_ret, alpha=0.4, s=30, c="lightgray",
                   edgecolors="silver", linewidths=0.3, label="Training strict OOF")
        train_f_gain = train_mean_gain[train_mean_front]
        train_f_ret = train_mean_ret[train_mean_front]
        order = np.argsort(train_f_gain)
        ax.plot(train_f_gain[order], train_f_ret[order], "r.-", lw=2, ms=6,
                label="Training strict-OOF mean Pareto front")
    ax.scatter(mean_gain, mean_ret, alpha=0.15, s=8, c="steelblue",
               edgecolors="none", label="Pool")
    ax.scatter(mean_gain[top_n_idx], mean_ret[top_n_idx], alpha=0.85, s=55,
               c="darkorange", edgecolors="k", linewidths=0.5,
               marker="D", label=f"Selected {len(top_n_idx)} rec.")
    ax.set_xlabel("Predicted Strength mean (model scale)", fontsize=13)
    ax.set_ylabel("Predicted Stability mean (model scale)", fontsize=13)
    ax.set_title("Predicted means: pool versus strict-OOF training reference", fontsize=15)
    ax.legend(fontsize=10, loc="best")
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "pareto_pool_overview.png"),
                dpi=cfg.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)

    # ── 2. pareto_pool_overview_safe.png ──
    fig, ax = plt.subplots(figsize=(10, 8), dpi=cfg.PLOT_DPI)
    if has_oof_reference:
        ax.scatter(train_safe_gain, train_safe_ret, alpha=0.4, s=30, c="lightgray",
                   edgecolors="silver", linewidths=0.3, label="Training strict OOF")
        train_f_gain = train_safe_gain[train_safe_front]
        train_f_ret = train_safe_ret[train_safe_front]
        order = np.argsort(train_f_gain)
        ax.plot(train_f_gain[order], train_f_ret[order], "r.-", lw=2, ms=6,
                label="Training strict-OOF safe Pareto front")
    ax.scatter(pool_gain, pool_ret, alpha=0.15, s=8, c="steelblue",
               edgecolors="none", label="Pool")
    ax.scatter(pool_gain[top_n_idx], pool_ret[top_n_idx], alpha=0.85, s=55,
               c="darkorange", edgecolors="k", linewidths=0.5,
               marker="D", label=f"Selected {len(top_n_idx)} rec.")
    ax.set_xlabel("Safe Strength (model scale)", fontsize=13)
    ax.set_ylabel("Safe Stability (model scale)", fontsize=13)
    ax.set_title("Safe Pareto: pool versus strict-OOF training reference", fontsize=15)
    ax.legend(fontsize=10, loc="best")
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "pareto_pool_overview_safe.png"),
                dpi=cfg.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)

    # ── 3. pareto_layers.png ──
    fig, ax = plt.subplots(figsize=(10, 8), dpi=cfg.PLOT_DPI)
    layer_colors = {1: "#d7191c", 2: "#fdae61", 3: "#abd9e9", 4: "lightgray"}
    for r in (1, 2, 3):
        mask = pareto_rank == r
        if mask.any():
            ax.scatter(pool_gain[mask], pool_ret[mask], alpha=0.5, s=12,
                       c=layer_colors[r], edgecolors="none", label=f"Rank {r}")
    deeper = pareto_rank > 3
    if deeper.any():
        ax.scatter(pool_gain[deeper], pool_ret[deeper], alpha=0.2, s=5,
                   c="lightgray", edgecolors="none", label="Rank >=4")
    ax.scatter(pool_gain[top_n_idx], pool_ret[top_n_idx], alpha=0.9, s=60,
               c="none", edgecolors="k", linewidths=1.2, marker="D",
               label=f"Selected {len(top_n_idx)} rec.")
    ax.set_xlabel("Safe Strength (model scale)", fontsize=13)
    ax.set_ylabel("Safe Stability (model scale)", fontsize=13)
    ax.set_title("Pareto layers (safe objective)", fontsize=15)
    ax.legend(fontsize=10, loc="best")
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "pareto_layers.png"),
                dpi=cfg.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)

    # ── 4. pareto_ad_risk_map.png ──
    fig, ax = plt.subplots(figsize=(10, 8), dpi=cfg.PLOT_DPI)
    risk_colors = {"low": "#2c7bb6", "medium": "#fdae61", "high": "#d7191c"}
    for level in ["low", "medium", "high"]:
        mask = ad_risk == level
        if not mask.any():
            continue
        ax.scatter(pool_gain[mask], pool_ret[mask], alpha=0.45, s=10,
                   c=risk_colors[level], edgecolors="none",
                   label=f"AD risk: {level}")
    ax.scatter(pool_gain[top_n_idx], pool_ret[top_n_idx], alpha=0.9, s=65,
               c="none", edgecolors="black", linewidths=1.5, marker="D",
               label=f"Selected {len(top_n_idx)} rec.")
    ax.set_xlabel("Safe Strength (model scale)", fontsize=13)
    ax.set_ylabel("Safe Stability (model scale)", fontsize=13)
    ax.set_title("Pareto: AD risk map", fontsize=15)
    ax.legend(fontsize=10, loc="best")
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "pareto_ad_risk_map.png"),
                dpi=cfg.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)

    # ── 5. pareto_safe_vs_mean.png ──
    safe_g = rec["safe_strength"].values.astype(float)
    safe_r = rec["safe_stability"].values.astype(float)
    safe_rank = _extract_pareto_layers(safe_g, safe_r)
    mean_rank_pool = _extract_pareto_layers(mean_gain, mean_ret)

    fig, ax = plt.subplots(figsize=(10, 8), dpi=cfg.PLOT_DPI)
    # Mean front
    ax.scatter(mean_gain[mean_rank_pool > 1], mean_ret[mean_rank_pool > 1],
               alpha=0.1, s=6, c="lightgray", edgecolors="none")
    mf_g = mean_gain[mean_rank_pool == 1]; mf_r = mean_ret[mean_rank_pool == 1]
    mf_order = np.argsort(mf_g)
    ax.plot(mf_g[mf_order], mf_r[mf_order], "b-", lw=2, label="Mean front")
    # Safe front
    sf_g = safe_g[safe_rank == 1]; sf_r = safe_r[safe_rank == 1]
    sf_order = np.argsort(sf_g)
    ax.plot(sf_g[sf_order], sf_r[sf_order], "r--", lw=2, label="Safe front")
    # Points that are on mean front but NOT on safe front
    mean_front_set = set(np.where(mean_rank_pool == 1)[0])
    safe_front_set = set(np.where(safe_rank == 1)[0])
    only_mean = list(mean_front_set - safe_front_set)
    if only_mean:
        ax.scatter(mean_gain[only_mean], mean_ret[only_mean], alpha=0.7, s=40,
                   c="darkred", linewidths=0.8, marker="x",
                   label=f"Mean-only ({len(only_mean)} candidates)")
    ax.set_xlabel("Strength model prediction", fontsize=13)
    ax.set_ylabel("Stability model prediction", fontsize=13)
    ax.set_title("Pareto front: mean vs safe objective", fontsize=15)
    ax.legend(fontsize=10, loc="best")
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "pareto_safe_vs_mean.png"),
                dpi=cfg.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)

    # ── 6. hvi_distribution.png ──
    if "hvi" in rec.columns:
        fig, ax = plt.subplots(figsize=(8, 5), dpi=cfg.PLOT_DPI)
        hvi_vals = rec["hvi"].values
        pos_hvi = hvi_vals[hvi_vals > 1e-10]
        if len(pos_hvi):
            ax.hist(pos_hvi, bins=30, color="steelblue", edgecolor="k", linewidth=0.5)
            selected_positive = selected_mask & (hvi_vals > 1e-10)
            ax.scatter(hvi_vals[selected_positive], np.full(np.sum(selected_positive), -1.0),
                       marker="v", c="darkorange", s=40)
            ax.set_xlabel("HVI", fontsize=13)
            ax.set_ylabel("Count", fontsize=13)
        else:
            ax.text(0.5, 0.5, "No candidate improves strict-OOF model-scale HVI",
                    ha="center", va="center", transform=ax.transAxes, fontsize=13)
            ax.set_axis_off()
        ax.set_title("Strict-OOF model-scale hypervolume improvement", fontsize=15)
        if len(pos_hvi):
            ax.grid(alpha=0.2)
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, "hvi_distribution.png"),
                    dpi=cfg.PLOT_DPI, bbox_inches="tight")
        plt.close(fig)

    # ── 7. pareto_region_counts.png ──
    region_counts = rec["pareto_region"].value_counts()
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=cfg.PLOT_DPI)
    colors = {"high_strength_edge": "#d7191c", "balanced_knee": "#abd9e9",
              "high_stability_edge": "#2c7bb6", "dominated_backup": "lightgray"}
    bars = ax.bar(region_counts.index, region_counts.values,
                  color=[colors.get(r, "gray") for r in region_counts.index],
                  edgecolor="k", linewidth=0.5)
    ax.set_ylabel("Count", fontsize=13)
    ax.set_title("Pareto region counts (all pool)", fontsize=15)
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right", fontsize=9)
    ax.grid(alpha=0.2, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "pareto_region_counts.png"),
                dpi=cfg.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)

    # ── 8. recommendation_tier_counts.png ──
    if "recommendation_tier" in rec.columns:
        selected = rec.loc[selected_mask]
        tier_counts = selected.groupby(["recommendation_library", "recommendation_tier"]).size()
        tier_order = [
            "commercial_conservative", "commercial_exploratory",
            "virtual_conservative", "virtual_exploratory",
        ]
        tc = {name: tier_counts.get(tuple(name.split("_", 1)), 0) for name in tier_order}
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=cfg.PLOT_DPI)
        colors = {"commercial_conservative": "#2c7bb6", "commercial_exploratory": "#fdae61",
                  "virtual_conservative": "#abd9e9", "virtual_exploratory": "#d7191c"}
        ax.bar(list(tc.keys()), list(tc.values()),
               color=[colors.get(name, "gray") for name in tc],
               edgecolor="k", linewidth=0.5)
        ax.set_ylabel("Count", fontsize=13)
        ax.set_title("Selected recommendation tiers", fontsize=15)
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right", fontsize=9)
        ax.grid(alpha=0.2, axis="y")
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, "recommendation_tier_counts.png"),
                    dpi=cfg.PLOT_DPI, bbox_inches="tight")
        plt.close(fig)

    # ── 9. pareto_head_distribution.png ──
    head_types = rec["head_type"].values
    front_mask = rec["pareto_front"].values
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=cfg.PLOT_DPI)
    for ax_i, (title, mask) in enumerate(
            [("Pareto front-1", front_mask), ("Selected recommendations", top_n_idx)]):
        ax = axes[ax_i]
        if isinstance(mask, (list, np.ndarray)) and mask.dtype == bool:
            h_vals = head_types[mask]
        else:
            h_vals = head_types[list(mask)]
        from collections import Counter
        hc = Counter(h_vals)
        heads = sorted(hc.keys())
        ax.bar([f"H{h}" for h in heads], [hc[h] for h in heads],
               color="steelblue", edgecolor="k", linewidth=0.5)
        ax.set_title(title, fontsize=13)
        ax.set_ylabel("Count", fontsize=13)
        ax.grid(alpha=0.2, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "pareto_head_distribution.png"),
                dpi=cfg.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)

    # ── 10. pareto_tradeoff_curve.png ──
    fig, ax = plt.subplots(figsize=(8, 5), dpi=cfg.PLOT_DPI)
    front_g = pool_gain[pareto_rank == 1]
    front_r = pool_ret[pareto_rank == 1]
    if len(front_g) > 1:
        order2 = np.argsort(front_g)
        ax.plot(front_g[order2], front_r[order2], "r.-", lw=2, ms=6,
                label="Safe front-1")
    front_g2 = pool_gain[pareto_rank == 2]
    front_r2 = pool_ret[pareto_rank == 2]
    if len(front_g2) > 1:
        order2b = np.argsort(front_g2)
        ax.plot(front_g2[order2b], front_r2[order2b], "b.--", lw=1.5, ms=4,
                alpha=0.6, label="Safe front-2")
    ax.set_xlabel("Safe Strength (model scale)", fontsize=13)
    ax.set_ylabel("Safe Stability (model scale)", fontsize=13)
    ax.set_title("Pareto trade-off curve (safe objective)", fontsize=15)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(fontsize=10, loc="best")
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "pareto_tradeoff_curve.png"),
                dpi=cfg.PLOT_DPI, bbox_inches="tight")
    plt.close(fig)

    logger.info("Pareto diagnostics saved to %s", plot_dir)


def _predict_pool_with_adaptive_pca(model_dir, cfg, pool_limit, top_n,
                                    ensemble):
    """Prediction branch for the fold-fit adaptive-PCA model artifact."""
    import pickle
    from ..generation.molecule_identity import molecule_id
    from ..generation.quantum_cache import SharedQuantumCache, is_prediction_ready
    from .pca_ensemble import ACTIVE_FEATURE_CONTRACT, explain_pca_recommendations

    output_dir = str(versioned_output(_resolve_output_root(cfg.OUTPUT_ROOT)))
    setup_logging(output_dir, cfg)
    df = load_and_prepare_data(cfg)
    existing = df[["canonical_smiles", cfg.HEAD_COL]].rename(columns={cfg.HEAD_COL: "head_type"})
    existing["source"] = "existing"
    pool_df, commercial_overlap_audit, candidate_source = _candidate_tables(cfg, existing, output_dir)
    logger.info("Candidate identities: %s", candidate_source)
    exclusion_frames = []
    if "mol_id" not in pool_df.columns:
        pool_df["mol_id"] = pool_df["canonical_smiles"].map(molecule_id)
    quantum_read_started = time.perf_counter()
    cache = SharedQuantumCache()
    quantum_by_id = cache.entries_by_mol_ids(
        pool_df["mol_id"].astype(str).tolist(), signature=cache.signature,
    )
    quantum_entries = [
        quantum_by_id.get(str(mol_id))
        for mol_id in pool_df["mol_id"]
    ]
    ready = pd.Series(
        [is_prediction_ready(entry) for entry in quantum_entries],
        index=pool_df.index,
        dtype=bool,
    )
    logger.info(
        "Shared quantum cache batch read: requested=%d returned=%d elapsed=%.3fs",
        len(pool_df), len(quantum_by_id), time.perf_counter() - quantum_read_started,
    )
    if (~ready).any():
        quantum_excluded = pool_df.loc[~ready].copy()
        quantum_excluded["exclusion_reason"] = "quantum_descriptor_incomplete"
        quantum_excluded["model_required_feature_missing_fraction"] = np.nan
        exclusion_frames.append(quantum_excluded)
    logger.info("Prediction-ready xTB cache: %d/%d molecules have complete quantum descriptors",
                int(ready.sum()), len(pool_df))
    quantum_entries = [
        entry for entry, keep in zip(quantum_entries, ready.to_numpy()) if keep
    ]
    pool_df = pool_df[ready].reset_index(drop=True)
    if pool_limit and pool_limit < len(pool_df):
        pool_df = pool_df.iloc[:pool_limit].reset_index(drop=True)
        quantum_entries = quantum_entries[:pool_limit]
    if pool_df.empty:
        raise RuntimeError("No prediction-ready candidates found -- run compute_pool_xtb first")

    from copy import deepcopy
    feature_cfg = deepcopy(cfg)
    feature_cfg.FEATURE_CACHE_ENABLED = True
    extractor = FeatureExtractor(feature_cfg)
    pool_heads = pool_df["head_type"].values.astype(int)
    descriptors, supplementary = extractor._extract_raw_descriptors(
        pool_df["canonical_smiles"].tolist(),
        pool_heads,
        quantum_entries=quantum_entries,
    )
    raw = pd.concat([descriptors.reset_index(drop=True), supplementary.reset_index(drop=True)], axis=1)
    raw = raw.replace([np.inf, -np.inf], np.nan)
    missing_fraction, required_features = _required_feature_missing_fraction(
        raw, ensemble["preprocessor"],
    )
    max_missing = float(getattr(cfg, "PREDICTION_MAX_REQUIRED_FEATURE_MISSING", 0.20))
    if not 0.0 <= max_missing <= 1.0:
        raise ValueError("PREDICTION_MAX_REQUIRED_FEATURE_MISSING must be within [0, 1]")
    valid = missing_fraction <= max_missing
    if (~valid).any():
        feature_excluded = pool_df.loc[~valid].copy()
        feature_excluded["exclusion_reason"] = "model_required_feature_missing_gt_threshold"
        feature_excluded["model_required_feature_missing_fraction"] = missing_fraction[~valid]
        exclusion_frames.append(feature_excluded)
    logger.info(
        "Model-input eligibility: %d/%d molecules use <= %.0f%% missing saved PCA features (%d required)",
        int(valid.sum()), len(valid), 100 * max_missing, len(required_features),
    )
    raw = raw[valid].reset_index(drop=True)
    pool_df = pool_df[valid].reset_index(drop=True)
    missing_fraction = missing_fraction[valid]
    audit_columns = ["mol_id", "canonical_smiles", "source", "head_type", "exclusion_reason",
                     "model_required_feature_missing_fraction"]
    if exclusion_frames:
        audit = pd.concat(exclusion_frames, ignore_index=True)
        audit.reindex(columns=audit_columns).to_csv(
            os.path.join(output_dir, "prediction_exclusions.csv"), index=False,
        )
        logger.info("Prediction exclusions written: %d rows", len(audit))
    if pool_df.empty:
        raise RuntimeError("No molecules meet the saved-model feature-missingness threshold")

    preprocessor = ensemble["preprocessor"]
    scaled = preprocessor.transform_scaled(raw)
    scores = preprocessor.pca.transform(scaled)
    results = {}
    deployment_candidates = {}
    diversity_audit = {
        "contract": "target_std_normalized_prediction_diversity_v1",
        "candidate_rows": int(len(pool_df)),
        "targets": {},
    }
    for target_name, label in zip(cfg.OBJ_COLS, cfg.TARGET_KEYS):
        target_std = float(np.std(df[target_name].to_numpy(dtype=float), ddof=1))
        candidate_audits = []
        selected_candidate = None
        selected_mean = selected_sigma = None
        # The training bundle already chose and strictly revalidated one
        # diversity-qualified predictor. Pool prediction verifies that exact
        # model on the actual library; it must never switch model families.
        for rank, candidate in enumerate((ensemble["targets"][label],)):
            mean, model_sigma = candidate.predict(scores, scaled)
            audit = audit_prediction_diversity(
                mean, target_std=target_std, target_label=label, cfg=cfg,
            )
            candidate_audits.append({
                "rank": rank,
                "candidate_id": candidate.deployment_candidate_id(),
                "model": candidate.model_type,
                "q": int(candidate.q),
                "residual_blend": float(candidate.selection_summary.get("residual_blend", 0.0)),
                "selection": str(candidate.selection_summary.get("deployment_selection", "")),
                "audit": audit.to_dict(),
            })
            if audit.deployable:
                selected_candidate = candidate
                selected_mean, selected_sigma = mean, model_sigma
                break
        diversity_audit["targets"][label] = {
            "selected_candidate_id": (
                selected_candidate.deployment_candidate_id() if selected_candidate is not None else None
            ),
            "selected_rank": (
                next((row["rank"] for row in candidate_audits if row["audit"]["deployable"]), None)
            ),
            "candidates": candidate_audits,
        }
        if selected_candidate is None:
            diversity_audit["status"] = "blocked_no_diverse_oof_qualified_candidate"
            audit_path = os.path.join(output_dir, "prediction_diversity_audit.json")
            with open(audit_path, "w", encoding="utf-8") as handle:
                json.dump(diversity_audit, handle, indent=2, ensure_ascii=False)
            raise RuntimeError(
                f"Prediction diversity deployment gate failed for {target_name}; "
                f"no OOF-qualified candidate passed. Audit: {audit_path}"
            )
        deployment_candidates[label] = selected_candidate
        results[label] = {
            "mean": selected_mean,
            "ensemble_sigma": np.maximum(selected_sigma, 1e-8),
        }
    diversity_audit["status"] = "passed"
    with open(os.path.join(output_dir, "prediction_diversity_audit.json"), "w", encoding="utf-8") as handle:
        json.dump(diversity_audit, handle, indent=2, ensure_ascii=False)

    unc_dir = os.path.join(model_dir, "uncertainty")
    with open(os.path.join(unc_dir, "ad_scorers.pkl"), "rb") as handle:
        ad_scorers = pickle.load(handle)
    with open(os.path.join(unc_dir, "ad_feature_spaces.json"), encoding="utf-8") as handle:
        ad_spaces = json.load(handle)
    ad_by_label = {}
    for target_name, label in zip(cfg.OBJ_COLS, cfg.TARGET_KEYS):
        candidate = deployment_candidates[label]
        candidate_id = candidate.deployment_candidate_id()
        if label not in ad_scorers or label not in ad_spaces \
                or candidate_id not in ad_scorers[label] or candidate_id not in ad_spaces[label]:
            raise RuntimeError(f"Saved target/candidate-specific AD artifact is missing {label}:{candidate_id}")
        n_ad = int(ad_spaces[label][candidate_id]["n_features"])
        ad = ad_scorers[label][candidate_id].score(
            scores[:, :n_ad], floor=candidate.residual_floor,
        )
        ad_by_label[label] = ad
        result = results[label]
        result["sigma_final"] = np.sqrt(result["ensemble_sigma"] ** 2 + candidate.residual_floor ** 2
                                        + ad["ad_penalty"] ** 2)

    columns = ["canonical_smiles", "head_type"]
    if "mol_id" in pool_df.columns:
        columns.insert(0, "mol_id")
    if "source" in pool_df.columns:
        columns.append("source")
    for column in ("candidate_origin", "commercial_available", "virtual_overlap"):
        if column in pool_df.columns:
            columns.append(column)
    out = pool_df[columns].copy()
    for label in cfg.TARGET_KEYS:
        out[f"pred_{label}_mean"] = results[label]["mean"]
        out[f"pred_{label}_sigma"] = results[label]["sigma_final"]
        out[f"pred_{label}_ensemble_sigma"] = results[label]["ensemble_sigma"]
        out[f"{label}_ad_distance"] = ad_by_label[label]["ad_distance"]
        out[f"{label}_ad_threshold"] = ad_by_label[label]["ad_threshold"]
        out[f"{label}_ad_distance_ratio"] = ad_by_label[label]["ad_distance_ratio"]
        out[f"{label}_ad_penalty"] = ad_by_label[label]["ad_penalty"]
        out[f"{label}_ad_risk_level"] = ad_by_label[label]["ad_risk_level"]
        candidate = deployment_candidates[label]
        out[f"{label}_deployment_candidate"] = candidate.deployment_candidate_id()
        # Training fixes the model family for the entire pool.
        out[f"{label}_deployment_fallback_used"] = False
        out[f"{label}_training_diversity_fallback_selected"] = bool(
            candidate.selection_summary.get("deployment_selection")
            == "training_prediction_diversity_fallback"
        )
    out["model_required_feature_missing_fraction"] = missing_fraction
    ad_ratios = np.vstack([
        ad_by_label[label]["ad_distance_ratio"] for label in cfg.TARGET_KEYS
    ])
    ad_penalties = np.vstack([
        ad_by_label[label]["ad_penalty"] for label in cfg.TARGET_KEYS
    ])
    worst_target = np.argmax(ad_ratios, axis=0)
    target_labels = np.asarray(cfg.TARGET_KEYS, dtype=object)
    risk_rank = {"low": 0, "medium": 1, "high": 2}
    risk_matrix = np.vstack([
        np.asarray([
            risk_rank[str(value)] for value in ad_by_label[label]["ad_risk_level"]
        ], dtype=int)
        for label in cfg.TARGET_KEYS
    ])
    aggregate_risk = np.asarray(["low", "medium", "high"], dtype=object)[
        risk_matrix.max(axis=0)
    ]
    # Aggregate risk uses the larger of the two distance-to-threshold ratios.
    out["ad_distance"] = ad_ratios.max(axis=0)
    out["ad_distance_ratio"] = out["ad_distance"]
    out["ad_threshold"] = 1.0
    out["ad_penalty"] = ad_penalties.max(axis=0)
    out["ad_risk_level"] = aggregate_risk
    out["ad_target"] = target_labels[worst_target]
    out["ad_distance_metric"] = "max_target_threshold_ratio"
    out["model_dir"] = Path(model_dir).name
    out["model_strategy_version"] = ensemble["manifest"]["version"]
    oof_reference = _load_strict_oof_pareto_reference(model_dir, cfg)
    numerically_credible, numeric_guard = _model_scale_numeric_credibility(
        out, oof_reference, cfg,
    )
    out["prediction_numerically_credible"] = numerically_credible
    out["prediction_status"] = np.where(
        numerically_credible, "eligible", "numerical_outlier",
    )
    numeric_guard["eligible_count"] = int(numerically_credible.sum())
    numeric_guard["numerical_outlier_count"] = int((~numerically_credible).sum())
    with open(os.path.join(output_dir, "prediction_numeric_guard.json"), "w", encoding="utf-8") as handle:
        json.dump(numeric_guard, handle, indent=2)
    if (~numerically_credible).any():
        logger.warning(
            "Numerical prediction guard excluded %d/%d rows from ranking and Pareto plots",
            int((~numerically_credible).sum()), len(out),
        )
    if not numerically_credible.any():
        raise RuntimeError("All eligible predictions were rejected by the numerical safety guard")
    refit_summary = None
    if ensemble["manifest"]["feature_contract"] == ACTIVE_FEATURE_CONTRACT:
        refit_scores, refit_summary = paired_refit_scores(
            model_dir, ensemble, df, raw, out["mol_id"], cfg, numeric_guard["targets"], output_dir,
        )
        out = pd.concat([out, refit_scores], axis=1)
    else:
        logger.info("Using the saved model contract's Pareto and HVI ranking without paired refits")
    out.to_csv(os.path.join(output_dir, "candidate_predictions_raw.csv"), index=False)
    ranking_out = out.loc[numerically_credible].reset_index(drop=True)
    ranking_raw = raw[numerically_credible].reset_index(drop=True)
    ranking_scores = scores[numerically_credible]
    ranking_reference, residual_gp_oof_floors = _align_residual_gp_oof_reference(
        oof_reference, deployment_candidates,
    )
    ranked_rec = postprocess_recommendations(
        ranking_out, cfg, train_df=df, top_n=top_n,
        oof_reference=ranking_reference,
    )
    reserve = _reserve_recommendations(ranked_rec)
    reserve.to_csv(
        os.path.join(output_dir, "candidate_recommendation_reserve.csv"), index=False,
    )
    selection_summary = _recommendation_selection_summary(ranked_rec, top_n)
    selection_summary["candidate_input"] = candidate_source
    if refit_summary is not None:
        selection_summary["paired_refits"] = refit_summary
    selection_summary["safe_hvi_residual_gp_oof_floors"] = residual_gp_oof_floors
    with open(
        os.path.join(output_dir, "recommendation_selection_summary.json"),
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(selection_summary, handle, indent=2, ensure_ascii=False)
    for quadrant in selection_summary["quadrants"]:
        if quadrant["shortfall"]:
            logger.warning(
                "Recommendation quota shortfall: %s selected=%d quota=%d",
                quadrant["quadrant"], quadrant["selected"], quadrant["quota"],
            )
    rec = _selected_recommendations(ranked_rec)
    rec = explain_pca_recommendations(
        rec,
        ensemble,
        ranking_raw,
        cfg,
        output_dir,
        pca_scores=ranking_scores,
    )
    rec.to_csv(os.path.join(output_dir, "candidate_recommendations.csv"), index=False)
    from ..generation.commercial_library import write_recommendation_commercial_sources
    commercial_overlap_audit.to_csv(
        os.path.join(output_dir, "commercial_virtual_overlap_audit.csv"), index=False,
    )
    provenance_path = write_recommendation_commercial_sources(
        rec, output_dir, certified=candidate_source["source"] == "certified",
    )
    logger.info("Commercial recommendation provenance saved: %s", provenance_path)
    _plot_pareto_diagnostics(out, ranked_rec, df, output_dir, cfg, ensemble,
                              oof_reference=ranking_reference)
    manifest_path = write_completed_recommendation_run(
        output_dir,
        model_dir=model_dir,
        model_manifest=ensemble["manifest"],
        candidate_rows=len(out),
        recommendation_rows=len(rec),
    )
    logger.info("Recommendation run manifest saved: %s", manifest_path)
    logger.info("Adaptive-PCA prediction complete: %d molecules, output=%s", len(out), output_dir)
    return rec, output_dir


def main():
    parser = argparse.ArgumentParser(
        description="Candidate prediction and recommendation with nested ensemble model")
    parser.add_argument("--csv", type=str, default=None, help="Path to CSV data file")
    parser.add_argument("--target-state", default=None,
                        help="Explicit bridge target_state.json matching --csv")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory")
    parser.add_argument("--candidate-source", choices=("auto", "certified", "managed"), default="auto",
                        help="Candidate identities from certified membership or managed library tables")
    parser.add_argument("--model-dir", type=str, default=None,
                        help="Current-contract model directory, or the literal token 'latest'")
    parser.add_argument("--preflight-only", action="store_true",
                        help="Validate the model/data interface without prediction or output creation")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit prediction-ready cached molecules to first N (for testing)")
    parser.add_argument(
        "--top-n", type=int, default=DEFAULT_RECOMMENDATION_QUOTA_PER_LIBRARY,
        help=("Even recommendation quota per library (default 20: "
              "10 steady, 10 exploratory)"),
    )
    args = parser.parse_args()

    if not args.model_dir:
        parser.error("--model-dir is required. "
                     "First train a model: python -m pool_bo.core.train_model --nested-ensemble --ensemble-size 30")

    cfg = Config()
    cfg.TARGET_STATE_PATH = args.target_state
    cfg.CANDIDATE_SOURCE = args.candidate_source
    if args.csv:
        cfg.CSV_PATH = str(project_path(args.csv))
    if args.output_dir:
        cfg.OUTPUT_ROOT = str(project_path(args.output_dir))

    report = inspect_predictive_model(args.model_dir, cfg)
    if args.preflight_only:
        status = report.to_dict()
        if report.ready:
            from ..generation.quantum_cache import SharedQuantumCache
            from ..generation.commercial_library import certified_library_tables, require_commercial_library
            from .training_context import validate_training_context
            resolved, _ = resolve_predictive_model_dir(args.model_dir, cfg)
            validate_training_context(resolved, cfg)
            if _candidate_source(cfg) == "certified":
                libraries, info = certified_library_tables()
                ids = set().union(*(set(frame["mol_id"]) for frame in libraries.values()))
                hits = ids.intersection(SharedQuantumCache().referenced_mol_ids())
                info.update({"distinct": len(ids), "cached": len(hits)})
                status["candidate_input"] = info
                if not hits:
                    status["status"] = "missing_candidate_quantum_records"
            else:
                require_commercial_library()
                status["candidate_input"] = {"source": "managed"}
        print(json.dumps(status, indent=2, ensure_ascii=False))
        if not report.ready or status["status"] != "ready":
            raise SystemExit(1)
        return
    try:
        resolved_model_dir, _ = resolve_predictive_model_dir(args.model_dir, cfg)
    except ModelContractError as error:
        print(f"[FAIL] {error}", file=sys.stderr)
        raise SystemExit(2) from None

    if sys.platform == "win32":
        import multiprocessing
        multiprocessing.set_start_method("spawn", force=True)

    predict_pool_with_nested_ensemble(str(resolved_model_dir), cfg, pool_limit=args.limit,
                                       top_n=args.top_n)


# Windows multiprocessing guard: required for n_jobs=-1 in sklearn/LightGBM
if __name__ == "__main__":
    # Fix Windows console encoding for Chinese characters
    import sys
    import os
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
        # Set environment variable for pandas CSV output
        os.environ["PYTHONIOENCODING"] = "utf-8"

    main()
