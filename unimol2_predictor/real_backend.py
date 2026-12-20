# -*- coding: utf-8 -*-
"""
Real Uni-Mol2 84M backend and training utilities for U1b.

Frozen 84M backbone → CLS embeddings → trainable multitask regression head.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from ..model_contracts import UNIMOL2_TARGET_COUNT
from torch.utils.data import DataLoader, TensorDataset

from pool_bo.quantum.property_quality import FLOAT32_MAX
from .config import EMBEDDING_DIM
from .schemas import MetricRecord, RunManifest
from .paths import (
    unimol2_run_dir, run_manifest_path, split_manifest_path,
    checkpoint_dir, best_checkpoint_path, last_checkpoint_path,
    history_path, plots_dir,
)
from .unimol_tools_runtime import import_unimol_tools

logger = logging.getLogger(__name__)

# ---- regression head ---------------------------------------------------

class MultiTargetRegressionHead(nn.Module):
    def __init__(self, input_dim: int = 768, hidden_dims: List[int] = None,
                 output_dim: int = UNIMOL2_TARGET_COUNT, dropout: float = 0.1):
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---- mask-aware loss ----------------------------------------------------

class MaskAwareMSELoss(nn.Module):
    def forward(self, pred: torch.Tensor, target: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        target_safe = torch.where(mask.bool(), target, torch.zeros_like(target))
        diff = (pred - target_safe) * mask
        loss = (diff ** 2).sum() / mask.sum().clamp(min=1)
        return loss


# ---- real Uni-Mol2 backend ----------------------------------------------

class UniMol2RealBackend:
    def __init__(self, device: str = "cuda"):
        self._device = device
        self._repr_model = None
        self._loaded = False
        self._checkpoint_path = ""
        self._checkpoint_sha256 = ""

    @property
    def available(self) -> bool:
        return self._loaded

    def load(self) -> bool:
        from .preflight import run_preflight
        preflight = run_preflight()
        if not preflight.package_installed or not preflight.can_inference:
            logger.error("Uni-Mol2 preflight: not available")
            return False
        ckpt = preflight.checkpoint_path_placeholder
        if not ckpt or not os.path.exists(ckpt):
            logger.error("Checkpoint not found: %s", ckpt)
            return False
        try:
            package = import_unimol_tools()
            UniMolRepr = package.UniMolRepr
            self._repr_model = UniMolRepr(
                data_type="molecule",
                model_name="unimolv2",
                model_size="84m",
                remove_hs=False,
                pretrained_model_path=ckpt,
            )
        except Exception as e:
            logger.error("Failed to load UniMolRepr: %s", e)
            return False
        self._checkpoint_path = ckpt
        sha = hashlib.sha256()
        with open(ckpt, "rb") as f:
            while True:
                chunk = f.read(1 << 20)
                if not chunk:
                    break
                sha.update(chunk)
        self._checkpoint_sha256 = sha.hexdigest()
        self._loaded = True
        active_device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(
            "Uni-Mol2 84M loaded: device=%s gpu_count=%d checkpoint_sha256=%s",
            active_device,
            torch.cuda.device_count() if active_device == "cuda" else 0,
            self._checkpoint_sha256[:24],
        )
        return True

    def compute_embeddings(self, xyz_paths: List[Optional[str]],
                           smiles_list: List[str]) -> np.ndarray:
        if not self._loaded:
            raise RuntimeError("Backend not loaded")
        reps = []
        batch_size = 8
        for i in range(0, len(smiles_list), batch_size):
            batch = smiles_list[i:i + batch_size]
            output = self._repr_model.get_repr(batch, return_atomic_reprs=False)
            for cr in output:
                if hasattr(cr, "detach"):
                    reps.append(cr.detach().cpu().numpy().astype(np.float32))
                elif isinstance(cr, np.ndarray):
                    reps.append(cr.astype(np.float32))
                else:
                    reps.append(np.array(cr, dtype=np.float32))
        return np.stack(reps, axis=0)

    def compute_embeddings_3d(
        self,
        atoms_list: List[List[str]],
        coords_list: List[np.ndarray],
        return_tensor: bool = False,
    ) -> np.ndarray:
        """Compute 768-d CLS embeddings using genuine 3D coordinates.

        Args:
            atoms_list: list of atom symbol lists, one per molecule
            coords_list: list of (n_atoms, 3) coordinate arrays
            return_tensor: if True, return torch tensor on GPU

        Returns:
            (n_molecules, 768) float32 array of CLS embeddings
        """
        if not self._loaded:
            raise RuntimeError("Backend not loaded")
        reps = []
        for atoms, coords in zip(atoms_list, coords_list):
            data = {
                "atoms": atoms,
                "coordinates": coords.astype(np.float64),
            }
            output = self._repr_model.get_repr(data, return_atomic_reprs=False,
                                                return_tensor=return_tensor)
            for cr in output:
                if hasattr(cr, "detach"):
                    reps.append(cr.detach().cpu().numpy().astype(np.float32))
                elif isinstance(cr, np.ndarray):
                    reps.append(cr.astype(np.float32))
                else:
                    reps.append(np.array(cr, dtype=np.float32))
        return np.stack(reps, axis=0)

    @property
    def checkpoint_sha256(self) -> str:
        return self._checkpoint_sha256


# ---- target normalizer --------------------------------------------------

def _require_float32_targets(values: np.ndarray, mask: np.ndarray, stage: str) -> None:
    invalid = np.asarray(mask, dtype=bool) & ~(
        (values >= -FLOAT32_MAX) & (values <= FLOAT32_MAX)
    )
    if invalid.any():
        row, column = np.argwhere(invalid)[0]
        raise ValueError(
            f"{stage} target at row {row}, column {column} is nonfinite "
            "or outside the finite float32 range"
        )


class TargetNormalizer:
    def __init__(self):
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None

    def fit(self, values: np.ndarray, mask: np.ndarray):
        mask = np.asarray(mask, dtype=bool)
        _require_float32_targets(values, mask, "raw")
        self.mean = np.zeros(values.shape[1], dtype=np.float32)
        self.std = np.ones(values.shape[1], dtype=np.float32)
        for j in range(values.shape[1]):
            col = values[:, j][mask[:, j]].astype(np.float64, copy=False)
            if len(col) > 0:
                self.mean[j] = float(np.mean(col))
                s = float(np.std(col))
                self.std[j] = s if s > 1e-8 else 1.0

    def transform(self, values: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        if mask is not None:
            _require_float32_targets(values, mask, "raw")
        if self.mean is None:
            return values
        mean_safe = np.where(np.isfinite(self.mean), self.mean, 0.0)
        std_safe = np.where((np.isfinite(self.std) & (self.std > 1e-8)), self.std, 1.0)
        normalized = (values - mean_safe.astype(np.float64)) / std_safe
        if mask is not None:
            _require_float32_targets(normalized, mask, "normalized")
        return normalized

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        if self.mean is None:
            return values
        mean_safe = np.where(np.isfinite(self.mean), self.mean, 0.0)
        std_safe = np.where((np.isfinite(self.std) & (self.std > 1e-8)), self.std, 1.0)
        return values * std_safe + mean_safe


# ---- training state -----------------------------------------------------

@dataclass
class TrainingState:
    epoch: int = 0
    step: int = 0
    best_val_loss: float = float("inf")
    rng_state: Any = None
    optimizer_state: Any = None
    scheduler_state: Any = None


# ---- training loop ------------------------------------------------------

def train_real_smoke(
    run_id: str,
    train_embeddings: np.ndarray,
    train_targets: np.ndarray,
    train_mask: np.ndarray,
    val_embeddings: np.ndarray,
    val_targets: np.ndarray,
    val_mask: np.ndarray,
    max_epochs: int = 20,
    batch_size: int = 8,
    lr: float = 1e-4,
    patience: int = 4,
    seed: int = 42,
    checkpoint_sha256: str = "",
    target_manifest_sig: str = "",
    geometry_sig: str = "",
    split_sig: str = "",
    cohort_sig: str = "",
) -> Tuple[Path, List[MetricRecord]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_targets = train_targets.shape[1]

    normalizer = TargetNormalizer()
    normalizer.fit(train_targets, train_mask)
    train_targets_norm = normalizer.transform(train_targets, train_mask)
    val_targets_norm = normalizer.transform(val_targets, val_mask)

    model = MultiTargetRegressionHead(
        input_dim=EMBEDDING_DIM, output_dim=n_targets,
    ).to(device)
    frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    loss_fn = MaskAwareMSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=patience // 2,
    )

    train_dataset = TensorDataset(
        torch.tensor(train_embeddings, dtype=torch.float32),
        torch.tensor(train_targets_norm, dtype=torch.float32),
        torch.tensor(train_mask, dtype=torch.float32),
    )
    val_dataset = TensorDataset(
        torch.tensor(val_embeddings, dtype=torch.float32),
        torch.tensor(val_targets_norm, dtype=torch.float32),
        torch.tensor(val_mask, dtype=torch.float32),
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    history: List[MetricRecord] = []

    run_dir = unimol2_run_dir(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = checkpoint_dir(run_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    hp = history_path(run_dir)

    t_total = 0.0

    for epoch in range(max_epochs):
        model.train()
        train_losses = []
        t0 = time.perf_counter()
        for batch_emb, batch_tgt, batch_mask in train_loader:
            batch_emb = batch_emb.to(device, non_blocking=True)
            batch_tgt = batch_tgt.to(device, non_blocking=True)
            batch_mask = batch_mask.to(device, non_blocking=True)

            optimizer.zero_grad()
            pred = model(batch_emb)
            loss = loss_fn(pred, batch_tgt, batch_mask)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        t_train = time.perf_counter() - t0
        avg_train_loss = float(np.mean(train_losses))

        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch_emb, batch_tgt, batch_mask in val_loader:
                batch_emb = batch_emb.to(device, non_blocking=True)
                batch_tgt = batch_tgt.to(device, non_blocking=True)
                batch_mask = batch_mask.to(device, non_blocking=True)
                pred = model(batch_emb)
                loss = loss_fn(pred, batch_tgt, batch_mask)
                val_losses.append(loss.item())
        avg_val_loss = float(np.mean(val_losses))
        t_val = time.perf_counter() - t0 - t_train

        scheduler.step(avg_val_loss)
        t_total += time.perf_counter() - t0

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch, "best_val_loss": best_val_loss,
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
            }, best_checkpoint_path(run_dir))
        else:
            epochs_no_improve += 1

        torch.save({
            "model_state_dict": model.state_dict(),
            "epoch": epoch, "best_val_loss": best_val_loss,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        }, last_checkpoint_path(run_dir))

        rec = MetricRecord(
            epoch=epoch, step=epoch if epoch > 0 else (epoch + 1),
            train_loss=avg_train_loss,
            val_loss=avg_val_loss,
            per_target_train_mae={},
            per_target_val_mae={},
            per_target_val_spearman={},
            learning_rate=optimizer.param_groups[0]["lr"],
            wall_time_s=round(t_total, 2),
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
        )
        history.append(rec)

        with open(hp, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec.__dict__ if hasattr(rec, '__dict__') else {}, ensure_ascii=False) + "\n")

        logger.info("epoch=%d train=%.4f val=%.4f best=%.4f lr=%.2e",
                      epoch, avg_train_loss, avg_val_loss, best_val_loss,
                      optimizer.param_groups[0]["lr"])

        if epochs_no_improve >= patience:
            logger.info("Early stopping at epoch %d", epoch)
            break

    rm = RunManifest(
        run_id=run_id,
        created=time.strftime("%Y-%m-%dT%H:%M:%S"),
        target_manifest_signature=target_manifest_sig,
        split_hash=split_sig,
        backbone_id="unimol2-84m",
        backbone_checkpoint_sha256=checkpoint_sha256,
        geometry_signature=geometry_sig,
        config_snapshot={
            "max_epochs": max_epochs, "batch_size": batch_size, "lr": lr,
            "patience": patience, "seed": seed, "frozen_params": frozen_params,
            "trainable_params": trainable_params,
            "n_targets": n_targets, "device": str(device),
            "cohort_sig": cohort_sig,
        },
        status="completed",
    )
    with open(run_manifest_path(run_dir), "w", encoding="utf-8") as f:
        json.dump(rm.__dict__ if hasattr(rm, '__dict__') else {}, f, indent=2, ensure_ascii=False)

    from .plots import plot_loss_curve
    pd = plots_dir(run_dir)
    pd.mkdir(parents=True, exist_ok=True)
    plot_loss_curve(hp, pd / "loss_curve.png")

    logger.info("Run complete: %s, best_val=%.4f at epoch %d", run_dir, best_val_loss, best_epoch)
    return run_dir, history
