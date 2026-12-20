# -*- coding: utf-8 -*-
"""Deterministic Uni-Mol2 dataset splitting utilities.

The production retraining route uses only frozen xTB-geometry Uni-Mol2
embeddings to define a lightweight representative chemical-space split.
Head type and target values never participate in that selection.  The older
scaffold shuffle remains available for the synthetic U0 smoke workflow only.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .schemas import SampleRecord, SplitManifest

logger = logging.getLogger(__name__)

CHEMICAL_SPACE_SPLIT_ALGORITHM = "unimol2_embedding_pca_minibatch_kmeans_v1"


@dataclass(frozen=True)
class ChemicalSpaceSplitAudit:
    """In-memory X-only coordinates used to write split audit artifacts."""

    coordinates_2d: np.ndarray
    cluster_labels: np.ndarray
    centroid_distances: np.ndarray


def _round_half_up(value: float) -> int:
    return int(math.floor(float(value) + 0.5))


def _target_counts(total: int, test_ratio: float, val_ratio: float) -> Tuple[int, int, int]:
    if total < 3:
        raise ValueError("chemical-space split requires at least 3 samples")
    if not 0.0 <= test_ratio < 1.0 or not 0.0 <= val_ratio < 1.0:
        raise ValueError("test_ratio and val_ratio must be in [0, 1)")
    if test_ratio + val_ratio >= 1.0:
        raise ValueError("test_ratio + val_ratio must be less than 1")

    n_test = _round_half_up(total * test_ratio)
    n_val = _round_half_up(total * val_ratio)
    if test_ratio > 0:
        n_test = max(1, n_test)
    if val_ratio > 0:
        n_val = max(1, n_val)
    if n_test + n_val >= total:
        raise ValueError("requested validation and test sets leave no training samples")
    return total - n_test - n_val, n_val, n_test


def _embedding_fingerprint(
    ordered_mol_ids: List[str],
    ordered_embeddings: np.ndarray,
    representation_signature: str,
) -> str:
    digest = hashlib.sha256()
    digest.update(representation_signature.encode("utf-8"))
    for mol_id in ordered_mol_ids:
        digest.update(mol_id.encode("utf-8"))
        digest.update(b"\0")
    values = np.ascontiguousarray(ordered_embeddings, dtype="<f4")
    digest.update(memoryview(values).cast("B"))
    return digest.hexdigest()


def _allocate_cluster_quota(
    cluster_sizes: Dict[int, int],
    target: int,
    *,
    capacities: Optional[Dict[int, int]] = None,
    seed: int,
) -> Dict[int, int]:
    """Allocate an exact proportional quota with deterministic remainder ties."""
    labels = sorted(cluster_sizes)
    caps = capacities or dict(cluster_sizes)
    if target < 0 or target > sum(caps.get(label, 0) for label in labels):
        raise ValueError("cluster quota exceeds available capacity")
    if target == 0:
        return {label: 0 for label in labels}

    weight_total = float(sum(cluster_sizes.values()))
    ideal = {
        label: target * cluster_sizes[label] / weight_total
        for label in labels
    }
    allocation = {
        label: min(int(math.floor(ideal[label])), int(caps.get(label, 0)))
        for label in labels
    }
    remaining = target - sum(allocation.values())
    while remaining > 0:
        candidates = [
            label for label in labels
            if allocation[label] < int(caps.get(label, 0))
        ]
        if not candidates:
            raise RuntimeError("could not satisfy exact cluster allocation")
        candidates.sort(key=lambda label: (
            -(ideal[label] - allocation[label]),
            _deterministic_hash(f"cluster:{label}", seed),
        ))
        for label in candidates:
            if remaining == 0:
                break
            allocation[label] += 1
            remaining -= 1
    return allocation


def _select_cluster_members(
    members: List[int],
    quota: int,
    *,
    samples: List[SampleRecord],
    centroid_distances: np.ndarray,
    seed: int,
    cluster_label: int,
    split_name: str,
) -> List[int]:
    if quota <= 0:
        return []
    if quota > len(members):
        raise ValueError("cluster member quota exceeds available members")

    anchor = min(
        members,
        key=lambda idx: (float(centroid_distances[idx]), samples[idx].mol_id),
    )
    if quota == 1:
        return [anchor]
    remainder = [idx for idx in members if idx != anchor]
    remainder.sort(key=lambda idx: (
        _deterministic_hash(
            f"{split_name}:{cluster_label}:{samples[idx].mol_id}", seed
        ),
        samples[idx].mol_id,
    ))
    return [anchor, *remainder[:quota - 1]]


def chemical_space_split(
    samples: List[SampleRecord],
    embeddings: np.ndarray,
    *,
    test_ratio: float = 0.10,
    val_ratio: float = 0.10,
    seed: int = 42,
    pca_components: int = 32,
    min_clusters: int = 64,
    max_clusters: int = 256,
    representation_signature: str = "",
) -> Tuple[SplitManifest, ChemicalSpaceSplitAudit]:
    """Build a representative X-only split from frozen Uni-Mol2 embeddings.

    PCA and MiniBatchKMeans are fitted only to the supplied embeddings.  Head
    labels, source labels, SMILES scaffolds, and quantum-property targets are
    deliberately absent from every selection decision.
    """
    total = len(samples)
    n_train, n_val, n_test = _target_counts(total, test_ratio, val_ratio)
    if len({sample.mol_id for sample in samples}) != total:
        raise ValueError("chemical-space split requires unique mol_id values")

    values = np.asarray(embeddings, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != total or values.shape[1] < 1:
        raise ValueError("embeddings must have shape (n_samples, n_features)")
    if not np.all(np.isfinite(values)):
        raise ValueError("embeddings contain non-finite values")
    if pca_components < 1:
        raise ValueError("pca_components must be positive")
    if min_clusters < 1 or max_clusters < min_clusters:
        raise ValueError("cluster bounds are invalid")

    # Sorting by stable molecular identity makes fitting independent of caller row order.
    ordered_indices = sorted(range(total), key=lambda idx: samples[idx].mol_id)
    ordered_ids = [samples[idx].mol_id for idx in ordered_indices]
    ordered_values = values[ordered_indices]

    from sklearn.cluster import MiniBatchKMeans
    from sklearn.decomposition import PCA

    actual_components = min(int(pca_components), total - 1, values.shape[1])
    pca = PCA(
        n_components=actual_components,
        svd_solver="randomized",
        random_state=seed,
    )
    ordered_scores = pca.fit_transform(ordered_values)
    component_scale = np.std(ordered_scores, axis=0, ddof=0)
    component_scale = np.where(component_scale > 1e-12, component_scale, 1.0)
    ordered_space = ordered_scores / component_scale

    requested_clusters = min(
        total,
        max(min_clusters, min(max_clusters, _round_half_up(math.sqrt(total)))),
    )
    batch_size = min(total, max(256, requested_clusters * 4))
    clusterer = MiniBatchKMeans(
        n_clusters=requested_clusters,
        batch_size=batch_size,
        n_init=10,
        max_iter=200,
        max_no_improvement=20,
        reassignment_ratio=0.0,
        random_state=seed,
    )
    ordered_labels = clusterer.fit_predict(ordered_space).astype(np.int64)
    ordered_distances = np.linalg.norm(
        ordered_space - clusterer.cluster_centers_[ordered_labels], axis=1
    )

    labels = np.empty(total, dtype=np.int64)
    distances = np.empty(total, dtype=np.float64)
    coordinates_2d = np.zeros((total, 2), dtype=np.float64)
    for position, original_index in enumerate(ordered_indices):
        labels[original_index] = ordered_labels[position]
        distances[original_index] = ordered_distances[position]
        shown = min(2, ordered_space.shape[1])
        coordinates_2d[original_index, :shown] = ordered_space[position, :shown]

    unique_labels, counts = np.unique(labels, return_counts=True)
    cluster_sizes = {
        int(label): int(count)
        for label, count in zip(unique_labels.tolist(), counts.tolist())
    }
    test_quota = _allocate_cluster_quota(
        cluster_sizes, n_test, seed=seed + 101
    )
    remaining_capacity = {
        label: cluster_sizes[label] - test_quota[label]
        for label in cluster_sizes
    }
    val_quota = _allocate_cluster_quota(
        cluster_sizes,
        n_val,
        capacities=remaining_capacity,
        seed=seed + 202,
    )

    test_indices: List[int] = []
    val_indices: List[int] = []
    cluster_split_counts: Dict[str, Dict[str, int]] = {}
    for label in sorted(cluster_sizes):
        members = [idx for idx in range(total) if int(labels[idx]) == label]
        selected_test = _select_cluster_members(
            members,
            test_quota[label],
            samples=samples,
            centroid_distances=distances,
            seed=seed + 303,
            cluster_label=label,
            split_name="test",
        )
        test_set = set(selected_test)
        available_for_val = [idx for idx in members if idx not in test_set]
        selected_val = _select_cluster_members(
            available_for_val,
            val_quota[label],
            samples=samples,
            centroid_distances=distances,
            seed=seed + 404,
            cluster_label=label,
            split_name="validation",
        )
        test_indices.extend(selected_test)
        val_indices.extend(selected_val)
        cluster_split_counts[str(label)] = {
            "total": cluster_sizes[label],
            "train": cluster_sizes[label] - len(selected_test) - len(selected_val),
            "val": len(selected_val),
            "test": len(selected_test),
        }

    test_indices = sorted(test_indices)
    val_indices = sorted(val_indices)
    held_out = set(test_indices) | set(val_indices)
    train_indices = [idx for idx in range(total) if idx not in held_out]
    if (len(train_indices), len(val_indices), len(test_indices)) != (n_train, n_val, n_test):
        raise RuntimeError("chemical-space split did not meet exact global counts")

    train_mol_ids = [samples[idx].mol_id for idx in train_indices]
    val_mol_ids = [samples[idx].mol_id for idx in val_indices]
    test_mol_ids = [samples[idx].mol_id for idx in test_indices]
    embedding_fingerprint = _embedding_fingerprint(
        ordered_ids, ordered_values, representation_signature
    )
    split_payload = {
        "algorithm": CHEMICAL_SPACE_SPLIT_ALGORITHM,
        "seed": seed,
        "representation_signature": representation_signature,
        "embedding_fingerprint": embedding_fingerprint,
        "train": sorted(train_mol_ids),
        "val": sorted(val_mol_ids),
        "test": sorted(test_mol_ids),
    }
    split_hash = hashlib.sha256(
        json.dumps(split_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:24]

    head_counts: Dict[str, int] = {"total": total}
    for name, indices in (
        ("train", train_indices),
        ("val", val_indices),
        ("test", test_indices),
    ):
        for idx in indices:
            head = str(samples[idx].head_type)
            key = f"{name}_head{head}"
            head_counts[key] = head_counts.get(key, 0) + 1

    requested_ratios = {
        "train": 1.0 - test_ratio - val_ratio,
        "val": val_ratio,
        "test": test_ratio,
    }
    achieved_ratios = {
        "train": len(train_indices) / total,
        "val": len(val_indices) / total,
        "test": len(test_indices) / total,
    }
    explained = np.nan_to_num(
        pca.explained_variance_ratio_, nan=0.0, posinf=0.0, neginf=0.0
    )
    manifest = SplitManifest(
        version="u0.2.0",
        algorithm=CHEMICAL_SPACE_SPLIT_ALGORITHM,
        representation_signature=representation_signature,
        embedding_fingerprint=embedding_fingerprint,
        split_seed=seed,
        n_total=total,
        n_train=len(train_indices),
        n_val=len(val_indices),
        n_test=len(test_indices),
        requested_ratios=requested_ratios,
        achieved_ratios=achieved_ratios,
        pca_components=actual_components,
        pca_explained_variance_ratio=[float(value) for value in explained],
        requested_n_clusters=requested_clusters,
        n_clusters=len(cluster_sizes),
        cluster_counts={str(label): size for label, size in sorted(cluster_sizes.items())},
        cluster_split_counts=cluster_split_counts,
        train_mol_ids=train_mol_ids,
        val_mol_ids=val_mol_ids,
        test_mol_ids=test_mol_ids,
        train_indices=train_indices,
        val_indices=val_indices,
        test_indices=test_indices,
        head_counts=head_counts,
        frozen=False,
        split_hash=split_hash,
    )
    logger.info(
        "Chemical-space split: train=%d, val=%d, test=%d, clusters=%d, hash=%s",
        manifest.n_train,
        manifest.n_val,
        manifest.n_test,
        manifest.n_clusters,
        manifest.split_hash,
    )
    return manifest, ChemicalSpaceSplitAudit(
        coordinates_2d=coordinates_2d,
        cluster_labels=labels,
        centroid_distances=distances,
    )


def _bemis_murcko_smiles(smi: str) -> str:
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return ""
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        if scaffold is None:
            return ""
        return Chem.MolToSmiles(scaffold)
    except Exception:
        return ""


def _deterministic_hash(s: str, seed: int = 42) -> int:
    h = hashlib.md5(f"{seed}:{s}".encode("utf-8")).hexdigest()
    return int(h[:8], 16)


def stratified_split(
    samples: List[SampleRecord],
    test_ratio: float = 0.15,
    val_ratio: float = 0.10,
    seed: int = 42,
    min_test: int = 100,
    frozen_test_mol_ids: Optional[Set[str]] = None,
) -> SplitManifest:
    """Shuffle scaffolds for synthetic datasets and smoke tests.

    ``head_type`` is counted after assignment for audit only; it does not
    influence scaffold grouping, quotas, or member selection.
    """
    total = len(samples)
    target_test = max(int(total * test_ratio), min_test)
    target_val = max(int(total * val_ratio), 1)

    if frozen_test_mol_ids and len(frozen_test_mol_ids) > 0:
        test_indices = [
            i for i, s in enumerate(samples)
            if s.mol_id in frozen_test_mol_ids
        ]
    else:
        test_indices = []

    if len(test_indices) == 0:
        scaffolds = [_bemis_murcko_smiles(s.canonical_smiles) for s in samples]
        test_indices = _assign_test_by_scaffold(
            scaffolds, target_test, seed
        )

    test_set = set(test_indices)
    remain = [i for i in range(total) if i not in test_set]

    target_val_actual = min(target_val, len(remain))
    remain_scaffolds = [_bemis_murcko_smiles(samples[i].canonical_smiles) for i in remain]
    val_idx = _assign_test_by_scaffold(remain_scaffolds, target_val_actual, seed + 1)
    val_indices = [remain[idx] for idx in val_idx]
    val_set = set(val_indices)

    train_indices = [i for i in range(total) if i not in test_set and i not in val_set]

    test_mol_ids = [samples[i].mol_id for i in test_indices]
    test_scaffolds = sorted(set(
        _bemis_murcko_smiles(samples[i].canonical_smiles)
        for i in test_indices
    ))

    head_counts: Dict[str, int] = {"total": total}
    for name, idxs in [("train", train_indices), ("val", val_indices), ("test", test_indices)]:
        for i in idxs:
            ht = str(samples[i].head_type)
            key = f"{name}_head{ht}"
            head_counts[key] = head_counts.get(key, 0) + 1

    split_hash = hashlib.sha256(
        json.dumps(sorted(test_mol_ids)).encode("utf-8")
    ).hexdigest()[:24]

    logger.info(
        "Split: train=%d, val=%d, test=%d, scaffolds=%d, hash=%s",
        len(train_indices), len(val_indices), len(test_indices),
        len(test_scaffolds), split_hash,
    )

    return SplitManifest(
        algorithm="legacy_scaffold_shuffle_v1",
        representation_signature="bemis_murcko_smiles",
        split_seed=seed,
        n_total=total,
        n_train=len(train_indices),
        n_val=len(val_indices),
        n_test=len(test_indices),
        requested_ratios={
            "train": 1.0 - test_ratio - val_ratio,
            "val": val_ratio,
            "test": test_ratio,
        },
        achieved_ratios={
            "train": len(train_indices) / total if total else 0.0,
            "val": len(val_indices) / total if total else 0.0,
            "test": len(test_indices) / total if total else 0.0,
        },
        test_scaffolds=test_scaffolds,
        train_mol_ids=[samples[i].mol_id for i in train_indices],
        val_mol_ids=[samples[i].mol_id for i in val_indices],
        test_mol_ids=test_mol_ids,
        train_indices=train_indices,
        val_indices=val_indices,
        test_indices=test_indices,
        head_counts=head_counts,
        frozen=(frozen_test_mol_ids is not None),
        split_hash=split_hash,
    )


def _assign_test_by_scaffold(
    scaffold_list: List[str],
    target: int,
    seed: int,
) -> List[int]:
    scaffold_groups: Dict[str, List[int]] = defaultdict(list)
    for i, sc in enumerate(scaffold_list):
        key = sc if sc else f"_nosca_{i}"
        scaffold_groups[key].append(i)

    scaffolds = sorted(scaffold_groups, key=lambda x: _deterministic_hash(x, seed))
    rng = np.random.RandomState(seed)
    scaffold_order = list(range(len(scaffolds)))
    rng.shuffle(scaffold_order)

    selected: List[int] = []
    for si in scaffold_order:
        if len(selected) >= target:
            break
        candidates = scaffold_groups[scaffolds[si]]
        if len(selected) + len(candidates) <= target * 1.5:
            selected.extend(candidates)

    return sorted(selected)


def save_split_manifest(manifest: SplitManifest, path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(asdict(manifest), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    logger.info("Split manifest saved to %s", output)


def load_split_manifest(path) -> SplitManifest:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return SplitManifest(**{k: v for k, v in data.items()})


def save_chemical_space_split_audit(
    manifest: SplitManifest,
    audit: ChemicalSpaceSplitAudit,
    samples: List[SampleRecord],
    output_dir,
    *,
    make_plot: bool = True,
) -> None:
    """Persist compact, human-readable evidence for a chemical-space split."""
    if manifest.algorithm != CHEMICAL_SPACE_SPLIT_ALGORITHM:
        raise ValueError("chemical-space audit requires a chemical-space split manifest")
    if len(samples) != manifest.n_total:
        raise ValueError("sample count does not match split manifest")

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    train_set = set(manifest.train_indices)
    val_set = set(manifest.val_indices)
    test_set = set(manifest.test_indices)

    def split_name(index: int) -> str:
        if index in train_set:
            return "train"
        if index in val_set:
            return "validation"
        if index in test_set:
            return "test"
        raise RuntimeError(f"sample index is absent from split: {index}")

    membership_rows = []
    for index, sample in enumerate(samples):
        membership_rows.append({
            "mol_id": sample.mol_id,
            "split": split_name(index),
            "cluster_id": int(audit.cluster_labels[index]),
            "distance_to_cluster_centroid": float(audit.centroid_distances[index]),
            "pca1_standardized": float(audit.coordinates_2d[index, 0]),
            "pca2_standardized": float(audit.coordinates_2d[index, 1]),
            "head_type_audit_only": sample.head_type,
            "source_audit_only": sample.source,
            "canonical_smiles": sample.canonical_smiles,
        })
    membership_rows.sort(key=lambda row: row["mol_id"])
    membership_path = destination / "split_membership.csv"
    with membership_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(membership_rows[0]))
        writer.writeheader()
        writer.writerows(membership_rows)

    cluster_path = destination / "cluster_allocation.csv"
    with cluster_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = ["cluster_id", "total", "train", "validation", "test"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for label, counts in sorted(
            manifest.cluster_split_counts.items(), key=lambda item: int(item[0])
        ):
            writer.writerow({
                "cluster_id": int(label),
                "total": counts["total"],
                "train": counts["train"],
                "validation": counts["val"],
                "test": counts["test"],
            })

    quantile_levels = (0.0, 0.25, 0.5, 0.75, 0.95, 1.0)
    distance_quantiles: Dict[str, Dict[str, float]] = {}
    for name, indices in (
        ("train", manifest.train_indices),
        ("validation", manifest.val_indices),
        ("test", manifest.test_indices),
    ):
        values = audit.centroid_distances[indices]
        quantiles = np.quantile(values, quantile_levels)
        distance_quantiles[name] = {
            f"q{int(level * 100):02d}": float(value)
            for level, value in zip(quantile_levels, quantiles)
        }

    try:
        import sklearn
        sklearn_version = sklearn.__version__
    except Exception:
        sklearn_version = "unknown"
    summary = {
        "algorithm": manifest.algorithm,
        "selection_inputs": "frozen_embeddings_only",
        "head_role": "audit_only",
        "target_role": "not_used",
        "representation_signature": manifest.representation_signature,
        "embedding_fingerprint": manifest.embedding_fingerprint,
        "split_hash": manifest.split_hash,
        "split_seed": manifest.split_seed,
        "counts": {
            "total": manifest.n_total,
            "train": manifest.n_train,
            "validation": manifest.n_val,
            "test": manifest.n_test,
        },
        "requested_ratios": manifest.requested_ratios,
        "achieved_ratios": manifest.achieved_ratios,
        "pca_components": manifest.pca_components,
        "pca_explained_variance_ratio": manifest.pca_explained_variance_ratio,
        "requested_n_clusters": manifest.requested_n_clusters,
        "n_clusters": manifest.n_clusters,
        "centroid_distance_quantiles": distance_quantiles,
        "head_counts_audit_only": manifest.head_counts,
        "software": {
            "numpy": np.__version__,
            "scikit_learn": sklearn_version,
        },
    }
    (destination / "split_audit_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if make_plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9, 7))
        styles = (
            ("train", manifest.train_indices, "#b8b8b8", 8, 0.35),
            ("validation", manifest.val_indices, "#2878b5", 14, 0.70),
            ("test", manifest.test_indices, "#d1495b", 14, 0.70),
        )
        for name, indices, color, size, alpha in styles:
            coords = audit.coordinates_2d[indices]
            ax.scatter(
                coords[:, 0],
                coords[:, 1],
                s=size,
                alpha=alpha,
                color=color,
                label=f"{name} (n={len(indices)})",
                rasterized=True,
            )
        ax.set_xlabel("standardized PC1")
        ax.set_ylabel("standardized PC2")
        ax.set_title("Uni-Mol2 X-only representative chemical-space split")
        ax.text(
            0.01,
            0.01,
            "Head type is audit-only and is not used for selection.",
            transform=ax.transAxes,
            fontsize=9,
            color="#444444",
        )
        ax.legend(loc="best", frameon=False)
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(destination / "chemical_space_split.png", dpi=180)
        plt.close(fig)

    logger.info("Chemical-space split audit saved to %s", destination)
