# -*- coding: utf-8 -*-
"""U2e: Frozen 84M multi-task regression training on cached embeddings."""

import argparse, json, logging, os, sys, time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, TextIO, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from scipy.stats import spearmanr
from tqdm import tqdm

from pool_bo.paths import next_output_name, project_path, runtime_log_dir
from pool_bo.model_contracts import (
    UNIMOL2_MODEL_CONTRACT,
    UNIMOL2_TARGET_COUNT,
    active_data_contract,
)
from pool_bo.quantum.property_quality import quantum_property_issue
from pool_bo.training_certification import (
    TrainingCertificationError,
    TrainingCertificationSnapshot,
)
from .config import (
    DEFAULT_EARLY_STOPPING_PATIENCE,
    DEFAULT_MAX_EPOCHS,
    XTB_REFERENCE_SIGNATURE,
)
from .schemas import TargetManifest
from .smoke_builder import load_manifest
from .cache_builder import EMBEDDING_CACHE_CONTRACT, validate_embedding_cache
from .shared_data import (
    current_unimol2_training_binding,
    load_validated_unimol2_training_snapshot,
)
from .real_backend import EMBEDDING_DIM, MaskAwareMSELoss, TargetNormalizer
from .split import (
    chemical_space_split,
    save_chemical_space_split_audit,
    save_split_manifest,
)

logger = logging.getLogger(__name__)

HEARTBEAT = runtime_log_dir() / "unimol2_multitask_training_heartbeat.json"
TRAINING_LOG_INTERVAL_EPOCHS = 5


class EmbeddingCacheResolutionError(RuntimeError):
    """Raised when automatic cache discovery cannot make a safe choice."""


class _EpochTrainingProgress:
    """TTY epoch bar plus bounded logs for interactive and redirected runs."""

    def __init__(
        self,
        *,
        total: int,
        show_progress: bool | None,
        stream: TextIO | None = None,
        log_interval: int = TRAINING_LOG_INTERVAL_EPOCHS,
    ) -> None:
        self.total = int(total)
        self.stream = stream if stream is not None else sys.stderr
        self.log_interval = max(1, int(log_interval))
        self.completed = 0
        self._last_summary_completed = -1
        self._show_bar = (
            bool(getattr(self.stream, "isatty", lambda: False)())
            if show_progress is None
            else bool(show_progress)
        )
        self._bar = None
        if self._show_bar:
            self._bar = tqdm(
                total=self.total,
                desc="Uni-Mol2 training",
                unit="epoch",
                ascii=True,
                dynamic_ncols=True,
                mininterval=0.5,
                file=self.stream,
            )

    def advance(
        self,
        *,
        completed: int,
        train_loss: float,
        val_loss: float,
        best_val: float,
        lr: float,
        status: str = "training",
        force_log: bool = False,
    ) -> None:
        completed = int(completed)
        if completed < self.completed:
            raise ValueError("training progress cannot move backwards")
        if self._bar is not None:
            self._bar.set_postfix_str(
                "train={:.4f} val={:.4f} best={:.4f} lr={:.2e}".format(
                    train_loss,
                    val_loss,
                    best_val,
                    lr,
                ),
                refresh=False,
            )
            self._bar.update(completed - self.completed)
        self.completed = completed
        if force_log or completed % self.log_interval == 0:
            self._emit_summary(
                train_loss=train_loss,
                val_loss=val_loss,
                best_val=best_val,
                lr=lr,
                status=status,
            )

    def close(self) -> None:
        if self._bar is not None:
            self._bar.close()
            self._bar = None

    def _emit_summary(
        self,
        *,
        train_loss: float,
        val_loss: float,
        best_val: float,
        lr: float,
        status: str,
    ) -> None:
        if self._last_summary_completed == self.completed:
            return
        line = (
            "[PROGRESS] epoch={} total={} train={:.4f} val={:.4f} "
            "best={:.4f} lr={:.2e} status={}"
        ).format(
            self.completed,
            self.total,
            train_loss,
            val_loss,
            best_val,
            lr,
            status,
        )
        if self._bar is not None:
            tqdm.write(line, file=self.stream)
        else:
            logger.info(line)
        self._last_summary_completed = self.completed


def resolve_release_version(version: Optional[str] = None) -> str:
    """Choose the next numbered release without modifying the model directory."""
    resolved = version or next_output_name(project_path("outputs/models/unimol2"), "unimol2")
    if (
        Path(resolved).name != resolved
        or resolved in {".", ".."}
        or "/" in resolved
        or "\\" in resolved
    ):
        raise ValueError("--version must be a directory name, not a path")
    return resolved


def _hb(phase: str, completed: int, total: int, elapsed: float,
        heartbeat_path: Optional[Path] = None, **kw):
    p = heartbeat_path or Path(HEARTBEAT)
    p.parent.mkdir(parents=True, exist_ok=True)
    d = {}
    if p.exists():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
    d.update({"phase": phase, "completed": completed, "total": total,
               "elapsed_s": round(elapsed, 1),
               "timestamp": datetime.now(timezone.utc).isoformat(),
               "pid": os.getpid(), **kw})
    temp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(d), encoding="utf-8")
    temp.replace(p)


def _preflight_training_cache(
    cache_signature: str,
) -> tuple[dict, dict[str, dict], TrainingCertificationSnapshot]:
    """Validate cache files and bind them to current certified SQLite rows."""
    cache_manifest = validate_embedding_cache(cache_signature)
    certified_row_map, certification = load_validated_unimol2_training_snapshot(
        cache_manifest
    )
    return cache_manifest, certified_row_map, certification


def _cache_manifest_discovery_mismatch(
    cache_signature: str,
    cache_manifest: object,
    current_binding: dict[str, object],
) -> str | None:
    """Return a cheap rejection reason before full shard validation."""
    if not isinstance(cache_manifest, dict):
        return "cache_manifest.json is not a JSON object"
    expected = {
        "cache_contract": EMBEDDING_CACHE_CONTRACT,
        "cache_signature": cache_signature,
        **current_binding,
    }
    mismatched_keys = [
        key for key, value in expected.items() if cache_manifest.get(key) != value
    ]
    if mismatched_keys:
        return "current binding mismatch: " + ", ".join(sorted(mismatched_keys))
    status = cache_manifest.get("status")
    if status is not None and status != "complete":
        return f"cache status is {status!r}, not 'complete'"
    try:
        failures = {
            key: int(cache_manifest.get(key, -1))
            for key in (
                "n_failed",
                "n_excluded_missing_xyz",
                "n_excluded_parse",
            )
        }
    except (TypeError, ValueError) as error:
        return f"invalid failure counts: {error}"
    if any(value != 0 for value in failures.values()):
        return f"failed or excluded rows: {failures}"
    return None


def _resolve_and_preflight_training_cache(
    cache_signature: str | None,
) -> tuple[str, dict, dict[str, dict], TrainingCertificationSnapshot]:
    """Resolve one cache without guessing, then perform the full identity gate."""
    if cache_signature:
        cache_manifest, certified_row_map, certification = (
            _preflight_training_cache(cache_signature)
        )
        return (
            cache_signature,
            cache_manifest,
            certified_row_map,
            certification,
        )

    current_binding, current_certification = current_unimol2_training_binding()
    cache_root = project_path("data/cache/unimol2")
    candidates: list[tuple[str, dict]] = []
    rejections: list[str] = []
    if cache_root.is_dir():
        for cache_dir in sorted(
            (path for path in cache_root.iterdir() if path.is_dir()),
            key=lambda path: path.name,
        ):
            manifest_path = cache_dir / "cache_manifest.json"
            if not manifest_path.is_file():
                continue
            try:
                candidate_manifest = json.loads(
                    manifest_path.read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError) as error:
                rejections.append(f"{cache_dir.name}: unreadable manifest ({error})")
                continue
            mismatch = _cache_manifest_discovery_mismatch(
                cache_dir.name,
                candidate_manifest,
                current_binding,
            )
            if mismatch is not None:
                rejections.append(f"{cache_dir.name}: {mismatch}")
                continue
            try:
                validated_manifest = validate_embedding_cache(cache_dir.name)
            except (RuntimeError, OSError, ValueError, TypeError) as error:
                rejections.append(f"{cache_dir.name}: {error}")
                continue
            candidates.append((cache_dir.name, validated_manifest))

    if not candidates:
        details = "; ".join(rejections[:3])
        suffix = f" Rejected examples: {details}." if details else ""
        raise EmbeddingCacheResolutionError(
            "no unique current valid Uni-Mol2 embedding cache was found for "
            f"certification {current_certification.scan_id}. Run "
            "python -m pool_bo.unimol2_predictor.cache_builder "
            "--cache-dir data/cache/unimol2, or pass --cache-signature "
            f"explicitly for diagnosis.{suffix}"
        )
    if len(candidates) > 1:
        signatures = ", ".join(signature for signature, _ in candidates)
        raise EmbeddingCacheResolutionError(
            "multiple current valid Uni-Mol2 embedding caches were found: "
            f"{signatures}. Pass --cache-signature explicitly; automatic "
            "selection never guesses by timestamp or filesystem order."
        )

    resolved_signature, cache_manifest = candidates[0]
    certified_row_map, certification = load_validated_unimol2_training_snapshot(
        cache_manifest
    )
    logger.info(
        "Automatically selected current embedding cache: %s",
        resolved_signature,
    )
    return resolved_signature, cache_manifest, certified_row_map, certification


def _load_cache(
    cache_sig: str,
    certified_row_map: dict[str, dict],
) -> Tuple[np.ndarray, List[str], List[dict]]:
    base = project_path("data/cache/unimol2") / cache_sig
    index = json.loads((base / "index.json").read_text(encoding="utf-8"))
    mol_ids = sorted(index.keys())
    certified_ids = set(certified_row_map)
    cache_ids = set(mol_ids)
    if cache_ids != certified_ids:
        raise ValueError(
            "embedding cache cohort does not match the current certified cohort: "
            f"missing={sorted(certified_ids - cache_ids)[:5]}, "
            f"uncertified={sorted(cache_ids - certified_ids)[:5]}"
        )
    all_emb = np.zeros((len(mol_ids), EMBEDDING_DIM), dtype=np.float32)
    positions_by_shard: dict[int, list[tuple[int, int]]] = {}
    for row_index, mol_id in enumerate(mol_ids):
        info = index[mol_id]
        positions_by_shard.setdefault(int(info["shard"]), []).append(
            (row_index, int(info["offset"]))
        )
    for shard_number, positions in sorted(positions_by_shard.items()):
        shard = np.load(base / f"shard_{shard_number:04d}.npy")
        if shard.ndim != 2 or shard.shape[1] != EMBEDDING_DIM:
            raise ValueError(
                f"embedding shard has invalid shape: shard_{shard_number:04d}.npy {shard.shape}"
            )
        for row_index, offset in positions:
            if offset >= len(shard):
                raise ValueError(
                    f"embedding cache offset is out of range: shard={shard_number}, offset={offset}"
                )
            all_emb[row_index] = shard[offset]
    rows = [certified_row_map[mol_id] for mol_id in mol_ids]
    return all_emb, mol_ids, rows


def _build_targets(rows: List[dict], manifest: TargetManifest) -> Tuple[np.ndarray, np.ndarray]:
    n = len(rows)
    nt = manifest.n_targets
    tgt = np.full((n, nt), np.nan, dtype=np.float64)
    for i, row in enumerate(rows):
        props = row.get("props", {})
        issue = quantum_property_issue(props)
        if issue is not None:
            raise TrainingCertificationError(
                f"invalid Uni-Mol2 quantum labels for {row['mol_id']}: {issue}"
            )
        for j, name in enumerate(manifest.target_names):
            value = props.get(name)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                tgt[i, j] = value
    mask = np.isfinite(tgt)
    tgt[~mask] = 0.0
    return tgt, mask


class RegressionHead(nn.Module):
    def __init__(self, input_dim=768, hidden_dims=None, output_dim=UNIMOL2_TARGET_COUNT, dropout=0.1):
        super().__init__()
        hidden_dims = hidden_dims or [512, 256]
        layers = []
        prev = input_dim
        for hd in hidden_dims:
            layers.append(nn.Linear(prev, hd))
            layers.append(nn.LayerNorm(hd))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
            prev = hd
        layers.append(nn.Linear(prev, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def _training_medians(targets, mask, train_indices):
    """Per-target L1 constant fit on observed training entries only."""
    values = np.asarray(targets)[train_indices]
    valid = np.asarray(mask, dtype=bool)[train_indices] & np.isfinite(values)
    return [
        float(np.median(column[observed])) if observed.any() else None
        for column, observed in zip(values.T, valid.T)
    ]


def run_multitask_training(max_epochs: int = DEFAULT_MAX_EPOCHS,
                           patience: int = DEFAULT_EARLY_STOPPING_PATIENCE,
                           batch_size: int = 256,
                           lr: float = 1e-3, seed: int = 42,
                           cache_signature: str | None = None,
                           version: Optional[str] = None,
                           heartbeat_path: Optional[Path] = None,
                           *, show_progress: bool | None = None):
    """Train a new immutable 84M release from one safely resolved cache."""
    run_id = resolve_release_version(version)
    run_dir = project_path(f"outputs/models/unimol2/{run_id}")
    if run_dir.exists():
        raise FileExistsError(f"release directory already exists: {run_dir}")
    manifest = load_manifest()
    if manifest.n_targets != UNIMOL2_TARGET_COUNT:
        raise ValueError(
            f"current target manifest has {manifest.n_targets} targets; "
            f"expected {UNIMOL2_TARGET_COUNT}"
        )
    (
        cache_signature,
        cache_manifest,
        certified_row_map,
        _certification,
    ) = _resolve_and_preflight_training_cache(
        cache_signature
    )
    all_emb, mol_ids, rows = _load_cache(
        cache_signature,
        certified_row_map,
    )
    target_arr, target_mask = _build_targets(rows, manifest)
    run_dir.mkdir(parents=True)
    local_heartbeat = heartbeat_path or run_dir / "progress.json"
    logger.info("Starting immutable Uni-Mol2 release: %s", run_id)

    t0 = time.perf_counter()
    _hb(
        "init",
        0,
        0,
        0,
        heartbeat_path=local_heartbeat,
        release_version=run_id,
        cache_signature=cache_signature,
    )

    logger.info("Loaded %d embeddings, target coverage=%.3f", len(mol_ids), target_mask.mean())

    from .schemas import SampleRecord
    samples = [SampleRecord(mol_id=mid, canonical_smiles=str(r.get("canonical_smiles", "")),
                            head_type=int(r.get("head_type", 1)), source=str(r.get("source", "")))
               for mid, r in zip(mol_ids, rows)]

    representation_signature = (
        f"unimol2_84m_embedding:{XTB_REFERENCE_SIGNATURE}:{cache_signature}"
    )
    split, split_audit = chemical_space_split(
        samples,
        all_emb,
        test_ratio=0.10,
        val_ratio=0.10,
        seed=seed,
        pca_components=32,
        min_clusters=64,
        max_clusters=256,
        representation_signature=representation_signature,
    )
    save_split_manifest(split, run_dir / "split_manifest.json")
    save_chemical_space_split_audit(
        split,
        split_audit,
        samples,
        run_dir / "split_audit",
    )
    _hb("split", len(samples), len(samples), time.perf_counter() - t0,
        heartbeat_path=local_heartbeat, train=split.n_train, val=split.n_val,
        test=split.n_test, split_hash=split.split_hash,
        split_algorithm=split.algorithm, n_clusters=split.n_clusters)

    ti, vi, tei = split.train_indices, split.val_indices, split.test_indices

    medians = _training_medians(target_arr, target_mask, ti)
    normalizer = TargetNormalizer()
    normalizer.fit(target_arr[ti], target_mask[ti])
    train_tgt = normalizer.transform(target_arr[ti], target_mask[ti])
    val_tgt = normalizer.transform(target_arr[vi], target_mask[vi])

    device = torch.device("cuda")
    model = RegressionHead(input_dim=EMBEDDING_DIM, output_dim=manifest.n_targets).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Trainable params: %d", trainable)

    loss_fn = MaskAwareMSELoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5)

    train_ds = TensorDataset(
        torch.tensor(all_emb[ti], dtype=torch.float32),
        torch.tensor(train_tgt, dtype=torch.float32),
        torch.tensor(target_mask[ti], dtype=torch.float32),
    )
    val_ds = TensorDataset(
        torch.tensor(all_emb[vi], dtype=torch.float32),
        torch.tensor(val_tgt, dtype=torch.float32),
        torch.tensor(target_mask[vi], dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    best_val = float("inf")
    best_epoch = 0
    no_improve = 0
    history = []
    t_total = 0
    model_contract = {
        "model_contract": UNIMOL2_MODEL_CONTRACT,
        **active_data_contract(),
        "target_schema_version": manifest.schema_version,
        "target_manifest_signature": manifest.signature,
        "embedding_cache_contract": cache_manifest["cache_contract"],
        "embedding_cache_signature": cache_signature,
        "embedding_checkpoint_sha256": cache_manifest["checkpoint_sha256"],
        "training_certification_contract": cache_manifest[
            "training_certification_contract"
        ],
        "training_certification_scan_id": cache_manifest[
            "training_certification_scan_id"
        ],
        "training_certification_manifest_sha256": cache_manifest[
            "training_certification_manifest_sha256"
        ],
        "training_certification_records_sha256": cache_manifest[
            "training_certification_records_sha256"
        ],
        "geometry_signature": XTB_REFERENCE_SIGNATURE,
    }

    progress = _EpochTrainingProgress(
        total=max_epochs,
        show_progress=show_progress,
    )
    early_stopped = False
    try:
        for epoch in range(max_epochs):
            model.train()
            train_losses = []
            for bem, btg, bmk in train_loader:
                bem, btg, bmk = bem.to(device), btg.to(device), bmk.to(device)
                opt.zero_grad()
                loss = loss_fn(model(bem), btg, bmk)
                loss.backward()
                opt.step()
                train_losses.append(loss.item())
            avg_train = float(np.mean(train_losses))

            model.eval()
            val_losses = []
            with torch.no_grad():
                for bem, btg, bmk in val_loader:
                    bem, btg, bmk = bem.to(device), btg.to(device), bmk.to(device)
                    val_losses.append(loss_fn(model(bem), btg, bmk).item())
            avg_val = float(np.mean(val_losses))
            sched.step(avg_val)
            t_total = time.perf_counter() - t0
            current_lr = float(opt.param_groups[0]["lr"])

            history.append({
                "epoch": epoch,
                "step": epoch + 1,
                "train_loss": avg_train,
                "val_loss": avg_val,
                "learning_rate": current_lr,
                "wall_time_s": round(t_total, 1),
            })

            if avg_val < best_val:
                best_val = avg_val; best_epoch = epoch; no_improve = 0
                torch.save({"model": model.state_dict(), "epoch": epoch, "best_val": best_val,
                            "normalizer": {"mean": normalizer.mean.tolist(), "std": normalizer.std.tolist()},
                            "split_sig": split.split_hash,
                            "model_contract": model_contract},
                           run_dir / "best.pt")
            else:
                no_improve += 1

            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "model_contract": model_contract},
                       run_dir / "last.pt")

            completed = epoch + 1
            should_stop = no_improve >= patience
            _hb(
                "training",
                completed,
                max_epochs,
                t_total,
                heartbeat_path=local_heartbeat,
                train_loss=round(avg_train, 6),
                val_loss=round(avg_val, 6),
                best_epoch=best_epoch,
                early_stopped=should_stop,
            )
            progress.advance(
                completed=completed,
                train_loss=avg_train,
                val_loss=avg_val,
                best_val=best_val,
                lr=current_lr,
                status="early_stop" if should_stop else "training",
                force_log=should_stop or completed == max_epochs,
            )
            if should_stop:
                early_stopped = True
                logger.info("Early stopping after epoch %d", completed)
                break
    finally:
        progress.close()

    epochs_run = len(history)
    _hb("evaluating", epochs_run, max_epochs, t_total,
        heartbeat_path=local_heartbeat, best_epoch=best_epoch,
        best_val=round(best_val, 6), epochs_run=epochs_run,
        early_stopped=early_stopped)

    ckpt = torch.load(run_dir / "best.pt", map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model = model.to(device)
    model.eval()

    test_emb = torch.tensor(all_emb[tei], dtype=torch.float32).to(device)
    with torch.no_grad():
        pred_norm = model(test_emb).cpu().numpy()
    pred_raw = normalizer.inverse_transform(pred_norm)

    # Per-target metrics
    per_target = []
    worse_than_baseline = []
    for j, f in enumerate(manifest.fields):
        m = target_mask[tei, j]
        n = int(m.sum())
        if n < 3:
            per_target.append({"name": f.name, "label_mode": f.label_mode, "n": n,
                               "status": "insufficient_test_labels"})
            continue
        yt = target_arr[tei, j][m]
        yp = pred_raw[:, j][m]
        if not np.all(np.isfinite(yp)):
            per_target.append({"name": f.name, "label_mode": f.label_mode, "n": n,
                               "status": "nonfinite_prediction",
                               "nan_pred_count": int(np.isnan(yp).sum()),
                               "inf_pred_count": int(np.isinf(yp).sum())})
            continue
        if not np.all(np.isfinite(yt)):
            per_target.append({"name": f.name, "label_mode": f.label_mode, "n": n,
                               "status": "nonfinite_label",
                               "nan_label_count": int(np.isnan(yt).sum()),
                               "inf_label_count": int(np.isinf(yt).sum())})
            continue
        mae = float(np.mean(np.abs(yt - yp)))
        rmse = float(np.sqrt(np.mean((yt - yp)**2)))
        r, _ = spearmanr(yt, yp)
        sp = float(r) if np.isfinite(r) else float("nan")
        constant = medians[j]
        baseline = float(np.mean(np.abs(yt - constant))) if constant is not None else None
        ratio = mae / baseline if baseline is not None and baseline > 0 else None
        row = {
            "name": f.name, "label_mode": f.label_mode, "n": n,
            "mae": round(mae, 6), "rmse": round(rmse, 6),
            "spearman": round(sp, 6) if np.isfinite(sp) else None,
            "training_median": constant,
            "baseline_mae": round(baseline, 6) if baseline is not None else None,
            "mae_ratio_to_baseline": round(ratio, 4) if ratio is not None else None,
            "status": "ok",
        }
        per_target.append(row)
        if ratio is not None and np.isfinite(ratio) and ratio >= 1.0:
            worse_than_baseline.append(row["name"])

    overall_sp = np.nanmean([t["spearman"] for t in per_target if t.get("spearman") is not None and np.isfinite(t["spearman"])])
    n_sp_finite = sum(1 for t in per_target if t.get("spearman") is not None and np.isfinite(t["spearman"]))

    # Summaries by tier and status
    tier_summary = defaultdict(lambda: {"n_total": 0, "n_spearman": 0, "spearman": []})
    status_counts: Dict[str, int] = {}
    for t in per_target:
        s = t["status"]
        status_counts[s] = status_counts.get(s, 0) + 1
        m = t.get("label_mode", "unknown")
        tier_summary[m]["n_total"] += 1
        sp = t.get("spearman")
        if sp is not None and np.isfinite(sp):
            tier_summary[m]["n_spearman"] += 1
            tier_summary[m]["spearman"].append(sp)

    manifest_data = {
        "task": "u2e_frozen_84m_multitask",
        **model_contract,
        "release_version": run_id,
        "cache_signature": cache_signature,
        "split_signature": split.split_hash,
        "split_algorithm": split.algorithm,
        "split_representation_signature": split.representation_signature,
        "split_embedding_fingerprint": split.embedding_fingerprint,
        "split_seed": split.split_seed,
        "split_pca_components": split.pca_components,
        "split_n_clusters": split.n_clusters,
        "target_manifest_signature": manifest.signature,
        "n_targets": manifest.n_targets,
        "trainable_params": trainable,
        "n_train": split.n_train, "n_val": split.n_val, "n_test": split.n_test,
        "epochs_run": len(history),
        "best_epoch": best_epoch, "best_val_loss": round(best_val, 6),
        "overall_spearman": round(float(overall_sp), 4) if n_sp_finite > 0 else None,
        "n_spearman_finite": n_sp_finite,
        "n_spearman_total": manifest.n_targets,
        "status_counts": status_counts,
        "constant_baseline": "training_median_observed",
        "worse_than_baseline": worse_than_baseline,
        "tier_summary": {k: {"n_total": v["n_total"], "n_spearman": v["n_spearman"],
                              "mean_spearman": round(np.mean(v["spearman"]), 4) if v["spearman"] else None}
                         for k, v in sorted(tier_summary.items())},
        "per_target": per_target,
        "history": history,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    diag = run_dir / "diagnostics"
    diag.mkdir(parents=True, exist_ok=True)
    hp_dir = run_dir / "plots"
    hp_dir.mkdir(parents=True, exist_ok=True)
    hist_path = run_dir / "history.jsonl"
    hist_path.write_text(
        "\n".join(json.dumps(row) for row in history),
        encoding="utf-8",
    )

    from .plots import plot_loss_curve, plot_per_target_scatter_files

    loss_curve_path = plot_loss_curve(hist_path, hp_dir / "loss_curve.png")
    if (
        loss_curve_path is None
        or not loss_curve_path.is_file()
        or loss_curve_path.stat().st_size == 0
    ):
        raise RuntimeError("required training loss curve was not generated")

    # Metric distribution: Spearman histogram
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try: plt.rcParams["font.family"] = "Arial"
    except: pass
    spearman_vals = [t["spearman"] for t in per_target if t.get("spearman") is not None and np.isfinite(t["spearman"])]
    spearman_distribution_path = None
    if spearman_vals:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(spearman_vals, bins=20, color="steelblue", edgecolor="white")
        ax.set_xlabel("Spearman r"); ax.set_ylabel("Targets")
        ax.set_title(f"{manifest.n_targets}-Target Test Spearman Distribution (n={n_sp_finite} finite, median={np.median(spearman_vals):.3f})")
        ax.grid(True, alpha=0.3)
        spearman_distribution_path = hp_dir / "spearman_distribution.png"
        fig.tight_layout()
        fig.savefig(spearman_distribution_path, dpi=150)
        plt.close(fig)
        if (
            not spearman_distribution_path.is_file()
            or spearman_distribution_path.stat().st_size == 0
        ):
            raise RuntimeError("Spearman distribution plot was not generated")

    scatter_paths = plot_per_target_scatter_files(
        target_arr[tei],
        pred_raw,
        target_mask[tei],
        hp_dir,
        manifest.target_names,
        per_target,
    )
    if len(scatter_paths) != manifest.n_targets:
        raise RuntimeError(
            f"generated {len(scatter_paths)} target scatter plots; "
            f"expected {manifest.n_targets}"
        )
    missing_scatter_paths = [
        path for path in scatter_paths
        if not path.is_file() or path.stat().st_size == 0
    ]
    if missing_scatter_paths:
        raise RuntimeError(
            "required target scatter plots are missing or empty: "
            + ", ".join(path.name for path in missing_scatter_paths[:5])
        )

    metrics_by_name = {str(row["name"]): row for row in per_target}
    target_plot_records = []
    for target_name, scatter_path in zip(manifest.target_names, scatter_paths):
        metric = metrics_by_name.get(target_name, {})
        target_plot_records.append({
            "name": target_name,
            "file": scatter_path.relative_to(run_dir).as_posix(),
            "status": metric.get("status", "unknown"),
            "n": int(metric.get("n", 0)),
            "spearman": metric.get("spearman"),
        })
    plot_manifest = {
        "schema_version": "unimol2_training_plots_v1",
        "n_targets_expected": manifest.n_targets,
        "n_target_scatter_plots": len(target_plot_records),
        "loss_curve": loss_curve_path.relative_to(run_dir).as_posix(),
        "spearman_distribution": (
            spearman_distribution_path.relative_to(run_dir).as_posix()
            if spearman_distribution_path is not None
            else None
        ),
        "target_scatter_plots": target_plot_records,
    }
    plot_manifest_path = hp_dir / "plot_manifest.json"
    plot_manifest_path.write_text(
        json.dumps(plot_manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    persisted_plot_manifest = json.loads(
        plot_manifest_path.read_text(encoding="utf-8")
    )
    persisted_target_plots = persisted_plot_manifest.get(
        "target_scatter_plots", []
    )
    if (
        persisted_plot_manifest.get("n_targets_expected") != manifest.n_targets
        or persisted_plot_manifest.get("n_target_scatter_plots") != manifest.n_targets
        or len(persisted_target_plots) != manifest.n_targets
        or [row.get("name") for row in persisted_target_plots]
        != list(manifest.target_names)
    ):
        raise RuntimeError("persisted plot manifest does not exactly cover all targets")
    manifest_data["plot_summary"] = {
        "schema_version": plot_manifest["schema_version"],
        "manifest": plot_manifest_path.relative_to(run_dir).as_posix(),
        "n_target_scatter_plots": len(target_plot_records),
        "loss_curve": plot_manifest["loss_curve"],
        "spearman_distribution": plot_manifest["spearman_distribution"],
    }
    (diag / "training_metrics.json").write_text(
        json.dumps(manifest_data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest_data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    from .inference_bundle import create_bundle
    bundle = create_bundle(str(run_dir))
    if bundle.get("status") == "failed":
        raise RuntimeError(f"inference bundle creation failed: {bundle['reason']}")

    _hb("done", epochs_run, max_epochs, time.perf_counter() - t0,
        heartbeat_path=local_heartbeat, release_version=run_id,
        epochs_run=epochs_run, early_stopped=early_stopped)
    logger.info("Training complete. Run: %s, best_val=%.4f, overall_sp=%.4f", run_dir, best_val, overall_sp)
    return run_dir, best_val, overall_sp


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--max-epochs", type=int, default=DEFAULT_MAX_EPOCHS)
    p.add_argument("--patience", type=int, default=DEFAULT_EARLY_STOPPING_PATIENCE)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--cache-signature",
        default=None,
        help=(
            "Embedding-cache directory name produced by cache_builder. "
            "Omit to select the unique cache bound to the current certification."
        ),
    )
    p.add_argument("--version", default=None,
                   help="New immutable release version (default: unimol2_vN)")
    p.add_argument("--heartbeat-path", default=None,
                   help="Optional local progress JSON path")
    p.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable the interactive epoch bar; periodic progress logs remain enabled",
    )
    p.add_argument("--dry-run", action="store_true",
                   help="Check the selected cache and version without training")
    p.add_argument("--evaluate-only", action="store_true", help="Load checkpoint and evaluate only")
    p.add_argument("--checkpoint-path", type=str, default=None, help="Path to best.pt for eval-only")
    args = p.parse_args()

    if args.dry_run:
        try:
            run_id = resolve_release_version(args.version)
        except ValueError as error:
            p.error(str(error))
        if Path(run_id).name != run_id:
            p.error("--version must be a directory name, not a path")
        try:
            (
                resolved_cache_signature,
                cache_manifest,
                certified_row_map,
                certification,
            ) = (
                _resolve_and_preflight_training_cache(args.cache_signature)
            )
        except RuntimeError as error:
            p.error(str(error))
        run_dir = project_path(f"outputs/models/unimol2/{run_id}")
        if run_dir.exists():
            p.error(f"release directory already exists: {run_dir}")
        target_manifest = load_manifest()
        if target_manifest.n_targets != UNIMOL2_TARGET_COUNT:
            p.error(
                f"target manifest has {target_manifest.n_targets} targets; "
                f"expected {UNIMOL2_TARGET_COUNT}"
            )
        print(json.dumps({
            "status": "ready",
            "version": run_id,
            "cache_signature": resolved_cache_signature,
            "n_targets": target_manifest.n_targets,
            "model_contract": UNIMOL2_MODEL_CONTRACT,
            "identity_contract": target_manifest.identity_contract,
            "quantum_signature": target_manifest.quantum_signature,
            "fragment_descriptor_schema": target_manifest.fragment_descriptor_schema,
            "embedding_cache_contract": cache_manifest["cache_contract"],
            "training_certification_scan_id": certification.scan_id,
            "training_certification_manifest_sha256": certification.manifest_sha256,
            "n_candidates": len(certified_row_map),
            "identity_fingerprint": cache_manifest["identity_fingerprint"],
        }, sort_keys=True))
        raise SystemExit(0)

    if args.evaluate_only and args.checkpoint_path:
        run_multitask_training(0, 0, args.batch_size, args.lr, args.seed,
                               args.cache_signature, args.version,
                               Path(args.heartbeat_path) if args.heartbeat_path else None,
                               show_progress=False if args.no_progress else None)
    else:
        run_multitask_training(args.max_epochs, args.patience, args.batch_size, args.lr, args.seed,
                               args.cache_signature, args.version,
                               Path(args.heartbeat_path) if args.heartbeat_path else None,
                               show_progress=False if args.no_progress else None)
