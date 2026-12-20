# -*- coding: utf-8 -*-
"""
Full-pool Uni-Mol2 training with a frozen 84M backbone.

Corpus building, embedding cache, batch profiling, training, and evaluation
on the complete eligible xTB-reference corpus.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from scipy.stats import spearmanr

from pool_bo.paths import project_path, versioned_output
from .schemas import (
    TargetManifest, TargetFieldMeta, SampleRecord, SplitManifest,
    MetricRecord, RunManifest,
)
from .paths import unimol2_model_root, unimol2_run_dir, checkpoint_dir, best_checkpoint_path, last_checkpoint_path
from .real_backend import (
    UniMol2RealBackend, MultiTargetRegressionHead, MaskAwareMSELoss,
    TargetNormalizer, EMBEDDING_DIM,
)
from .smoke_builder import load_manifest, load_xtb_xyz, load_cache_index, load_cache_entries_by_mol_ids
from .shared_data import load_shared_quantum_rows
from .split import stratified_split as scaffold_head_split

logger = logging.getLogger(__name__)


def _corpus_signature(mol_ids: List[str]) -> str:
    return hashlib.sha256(json.dumps(sorted(mol_ids)).encode()).hexdigest()[:24]


def build_eligible_corpus() -> Tuple[List[SampleRecord], np.ndarray, np.ndarray, Dict]:
    manifest = load_manifest()
    cache_index = load_cache_index()

    rows = [row for row in load_shared_quantum_rows() if row["mol_id"] in cache_index]

    eligible = []
    n_no_xyz = 0
    n_element_mismatch = 0

    for row in rows:
        mol_id = str(row["mol_id"])
        xyz = load_xtb_xyz(mol_id)
        if xyz is None:
            n_no_xyz += 1
            continue
        coords, syms = xyz
        from rdkit import Chem
        mol = Chem.MolFromSmiles(str(row["canonical_smiles"]))
        if mol is None:
            n_no_xyz += 1
            continue
        mol_h = Chem.AddHs(mol)
        rdkit_syms = [a.GetSymbol() for a in mol_h.GetAtoms()]
        if len(syms) != len(rdkit_syms):
            n_element_mismatch += 1
            continue
        from collections import Counter
        if Counter(syms) != Counter(rdkit_syms):
            n_element_mismatch += 1
            continue

        eligible.append(SampleRecord(
            mol_id=mol_id,
            canonical_smiles=str(row["canonical_smiles"]),
            head_type=int(row["head_type"]),
            source=str(row.get("source", "")),
            charge=1,
            atom_symbols=syms,
        ))

    logger.info("Corpus: %d eligible (no_xyz=%d, elem_mismatch=%d)",
                len(eligible), n_no_xyz, n_element_mismatch)

    mol_ids = {s.mol_id for s in eligible}
    cache_entries = load_cache_entries_by_mol_ids(mol_ids, cache_index)

    n_targets = manifest.n_targets
    target_rows = []
    for s in eligible:
        entry = cache_entries.get(s.mol_id, {})
        props = entry.get("props", {})
        vals = np.full(n_targets, np.nan, dtype=np.float64)
        for j, name in enumerate(manifest.target_names):
            v = props.get(name)
            if v is not None and isinstance(v, (int, float)) and not isinstance(v, bool):
                if np.isfinite(v):
                    vals[j] = float(v)
        target_rows.append(vals)

    target_arr = np.array(target_rows, dtype=np.float64)
    target_mask = np.isfinite(target_arr)

    exclusion = {"no_xyz_or_parse": n_no_xyz, "element_mismatch": n_element_mismatch}
    return eligible, target_arr, target_mask, exclusion


def run_full_baseline(run_id: Optional[str] = None):
    logger.info("Full-pool Uni-Mol2 training with a frozen 84M backbone")

    t_start = time.perf_counter()
    manifest = load_manifest()
    corpus, target_arr, target_mask, exclusion = build_eligible_corpus()
    corpus_sig = _corpus_signature([s.mol_id for s in corpus])
    logger.info("Corpus: %d samples, sig=%s, excluded=%s",
                len(corpus), corpus_sig, exclusion)

    split = scaffold_head_split(corpus, test_ratio=0.10, val_ratio=0.10,
                                min_test=max(100, len(corpus) // 10), seed=42)
    logger.info("Split: train=%d val=%d test=%d sig=%s",
                split.n_train, split.n_val, split.n_test, split.split_hash)

    backend = UniMol2RealBackend()
    if not backend.load():
        raise RuntimeError("Uni-Mol2 84M not available")

    batch_size = _profile_batch_size(backend)
    logger.info("Profiled batch_size: %d", batch_size)

    if run_id:
        run_dir = unimol2_run_dir(run_id)
        run_dir.mkdir(parents=True, exist_ok=True)
    else:
        run_dir = versioned_output(unimol2_model_root(), "u2a_84m")
        run_id = run_dir.name
    heartbeat_path = run_dir / "heartbeat.json"
    ckpt_dir = checkpoint_dir(run_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    _write_heartbeat(heartbeat_path, "corpus_built", len(corpus), len(corpus),
                     time.perf_counter() - t_start, None)

    all_smiles = [s.canonical_smiles for s in corpus]
    emb_cache_sig = hashlib.sha256(
        f"{backend.checkpoint_sha256}:xtb_reference_u1a2_v1:{corpus_sig}".encode()
    ).hexdigest()[:16]
    emb_cache_dir = project_path(f"data/cache/unimol2/embeddings/{emb_cache_sig}")
    emb_cache_dir.mkdir(parents=True, exist_ok=True)

    all_emb, emb_time = _compute_or_load_embeddings(
        backend, all_smiles, emb_cache_dir, batch_size, heartbeat_path, t_start,
    )
    logger.info("Embeddings: shape=%s elapsed=%.0fs", all_emb.shape, emb_time)

    train_idx = split.train_indices
    val_idx = split.val_indices
    test_idx = split.test_indices

    normalizer = TargetNormalizer()
    normalizer.fit(target_arr[train_idx], target_mask[train_idx])

    train_tgt = normalizer.transform(target_arr[train_idx])
    val_tgt = normalizer.transform(target_arr[val_idx])
    test_tgt = normalizer.transform(target_arr[test_idx])

    _write_heartbeat(heartbeat_path, "training", 0, 0,
                     time.perf_counter() - t_start, None)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultiTargetRegressionHead(
        input_dim=EMBEDDING_DIM, output_dim=manifest.n_targets,
    ).to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Trainable params: %d", trainable)

    loss_fn = MaskAwareMSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5,
    )

    train_ds = TensorDataset(
        torch.tensor(all_emb[train_idx], dtype=torch.float32),
        torch.tensor(train_tgt, dtype=torch.float32),
        torch.tensor(target_mask[train_idx], dtype=torch.float32),
    )
    val_ds = TensorDataset(
        torch.tensor(all_emb[val_idx], dtype=torch.float32),
        torch.tensor(val_tgt, dtype=torch.float32),
        torch.tensor(target_mask[val_idx], dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    history_path = run_dir / "history.jsonl"
    hp = run_dir / "plots"
    hp.mkdir(parents=True, exist_ok=True)

    max_epochs = 50
    patience = 8
    best_val = float("inf")
    best_epoch = 0
    no_improve = 0
    history: List[MetricRecord] = []
    t_total = time.perf_counter() - t_start

    for epoch in range(max_epochs):
        model.train()
        train_losses = []
        t0 = time.perf_counter()
        for bem, btg, bmk in train_loader:
            bem = bem.to(device); btg = btg.to(device); bmk = bmk.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(bem), btg, bmk)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
        avg_train = float(np.mean(train_losses))

        model.eval()
        val_losses = []
        with torch.no_grad():
            for bem, btg, bmk in val_loader:
                bem = bem.to(device); btg = btg.to(device); bmk = bmk.to(device)
                loss = loss_fn(model(bem), btg, bmk)
                val_losses.append(loss.item())
        avg_val = float(np.mean(val_losses))
        scheduler.step(avg_val)
        t_total = time.perf_counter() - t_start

        if avg_val < best_val:
            best_val = avg_val; best_epoch = epoch; no_improve = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch, "best_val_loss": best_val,
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
            }, best_checkpoint_path(run_dir))
        else:
            no_improve += 1

        torch.save({
            "model_state_dict": model.state_dict(),
            "epoch": epoch, "best_val_loss": best_val,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        }, last_checkpoint_path(run_dir))

        rec = MetricRecord(
            epoch=epoch, step=epoch + 1,
            train_loss=avg_train, val_loss=avg_val,
            learning_rate=optimizer.param_groups[0]["lr"],
            wall_time_s=round(t_total, 1),
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        history.append(rec)
        with open(history_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec.__dict__ if hasattr(rec, '__dict__') else {}, ensure_ascii=False) + "\n")

        logger.info("ep=%d train=%.4f val=%.4f best=%.4f lr=%.2e",
                      epoch, avg_train, avg_val, best_val, optimizer.param_groups[0]["lr"])

        if (epoch + 1) % 5 == 0 or epoch == 0:
            _write_heartbeat(heartbeat_path, "training", epoch + 1, max_epochs,
                             t_total, avg_val)

        if no_improve >= patience:
            logger.info("Early stop at epoch %d", epoch)
            break

    _write_heartbeat(heartbeat_path, "evaluating", max_epochs, max_epochs, t_total, best_val)

    checkpoint = torch.load(best_checkpoint_path(run_dir), map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    test_metrics = _compute_test_metrics(
        model, all_emb[test_idx], target_arr[test_idx], target_mask[test_idx],
        normalizer, manifest, device,
    )

    from .plots import plot_loss_curve
    plot_loss_curve(history_path, hp / "loss_curve.png")

    rm = RunManifest(
        run_id=run_id,
        created=datetime.now(timezone.utc).isoformat(),
        target_manifest_signature=manifest.signature,
        split_hash=split.split_hash,
        backbone_id="unimol2-84m",
        backbone_checkpoint_sha256=backend.checkpoint_sha256,
        geometry_signature="xtb_reference_u1a2_v1",
        config_snapshot={
            "n_train": split.n_train, "n_val": split.n_val, "n_test": split.n_test,
            "n_targets": manifest.n_targets, "batch_size": batch_size,
            "trainable_params": trainable, "device": str(device),
            "corpus_sig": corpus_sig, "emb_cache_sig": emb_cache_sig,
        },
        status="completed",
    )
    with open(run_dir / "run_manifest.json", "w", encoding="utf-8") as f:
        json.dump(rm.__dict__ if hasattr(rm, '__dict__') else {}, f, indent=2, ensure_ascii=False)

    with open(run_dir / "split_manifest.json", "w", encoding="utf-8") as f:
        json.dump({  # simplified split manifest
            "n_train": split.n_train, "n_val": split.n_val, "n_test": split.n_test,
            "split_hash": split.split_hash, "test_mol_ids": split.test_mol_ids[:10],
        }, f, indent=2)

    with open(run_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2, ensure_ascii=False)

    _write_heartbeat(heartbeat_path, "completed", max_epochs, max_epochs,
                     time.perf_counter() - t_start, best_val)
    logger.info("Run complete: %s, best_val=%.4f", run_dir, best_val)
    return run_dir, best_val, test_metrics


def _profile_batch_size(backend: UniMol2RealBackend) -> int:
    test_smiles = ["[NH4+]", "CC[NH3+]", "C1=CC=[NH+]C=C1"]
    for bs in [64, 48, 32, 24, 16, 8]:
        try:
            for i in range(0, len(test_smiles), bs):
                batch = test_smiles[i:i + bs]
                backend.compute_embeddings(None, batch)
            return bs
        except (RuntimeError, torch.cuda.OutOfMemoryError):
            continue
    return 8


def _compute_or_load_embeddings(
    backend, smiles_list, cache_dir, batch_size, heartbeat_path, t_start,
) -> Tuple[np.ndarray, float]:
    n_total = len(smiles_list)
    index_path = cache_dir / "index.json"
    done: Dict[int, str] = {}
    if index_path.exists():
        done = {int(k): v for k, v in json.loads(index_path.read_text()).items()}

    missing = [i for i in range(n_total) if i not in done]
    if not missing:
        logger.info("All %d embeddings cached, loading...", n_total)
        all_emb = np.zeros((n_total, EMBEDDING_DIM), dtype=np.float32)
        for i, cid in done.items():
            all_emb[i] = np.load(cache_dir / f"{cid}.npy")
        return all_emb, 0.0

    logger.info("Computing %d/%d embeddings...", len(missing), n_total)
    all_emb = np.zeros((n_total, EMBEDDING_DIM), dtype=np.float32)
    for i, cid in done.items():
        all_emb[i] = np.load(cache_dir / f"{cid}.npy")

    t0 = time.perf_counter()
    for start in range(0, len(missing), batch_size):
        batch_idx = missing[start:start + batch_size]
        batch_smiles = [smiles_list[i] for i in batch_idx]
        embs = backend.compute_embeddings(None, batch_smiles)
        for k, idx in enumerate(batch_idx):
            all_emb[idx] = embs[k]
            cid = f"{idx:06d}"
            np.save(cache_dir / f"{cid}.npy", embs[k])
            done[idx] = cid

        if start % (batch_size * 50) == 0:
            index_path.write_text(json.dumps({str(k): v for k, v in done.items()}))
            _write_heartbeat(heartbeat_path, "embedding_cache",
                             start + len(batch_idx), n_total,
                             time.perf_counter() - t_start, None)

    index_path.write_text(json.dumps({str(k): v for k, v in done.items()}))
    elapsed = time.perf_counter() - t0
    return all_emb, elapsed


def _compute_test_metrics(
    model, test_emb, test_tgt_raw, test_mask, normalizer, manifest, device,
) -> Dict:
    test_tensor = torch.tensor(test_emb, dtype=torch.float32).to(device)
    with torch.no_grad():
        pred_norm = model(test_tensor).cpu().numpy()
    pred_raw = normalizer.inverse_transform(pred_norm)

    per_target = []
    for j, name in enumerate(manifest.target_names):
        m = test_mask[:, j]
        n = int(m.sum())
        if n < 3:
            per_target.append({"name": name, "n": n, "label_mode": manifest.fields[j].label_mode})
            continue
        yt = test_tgt_raw[:, j][m]
        yp = pred_raw[:, j][m]
        mae = float(np.mean(np.abs(yt - yp)))
        rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
        r, _ = spearmanr(yt, yp)
        sp = float(r) if np.isfinite(r) else float("nan")
        per_target.append({
            "name": name, "n": n, "label_mode": manifest.fields[j].label_mode,
            "mae": round(mae, 6), "rmse": round(rmse, 6), "spearman": round(sp, 6),
        })

    overall_spearman = np.nanmean([t.get("spearman", float("nan")) for t in per_target])
    tier_results = defaultdict(list)
    for t in per_target:
        if "spearman" in t and np.isfinite(t["spearman"]):
            tier_results[t.get("label_mode", "unknown")].append(t["spearman"])

    return {
        "n_test": len(test_emb),
        "per_target": per_target,
        "overall_spearman": round(float(overall_spearman), 4),
        "tier_mean_spearman": {k: round(float(np.mean(v)), 4) for k, v in sorted(tier_results.items())},
        "label_mode_counts": {f.label_mode: sum(1 for t in per_target if t.get("label_mode") == f.label_mode)
                              for f in manifest.fields if f.label_mode in ("complete", "masked", "sparse_masked")},
    }


def _write_heartbeat(path: Path, phase: str, completed: int, total: int,
                     elapsed: float, loss: Optional[float]) -> None:
    hb = {
        "phase": phase, "completed": completed, "total": total,
        "elapsed_s": round(elapsed, 1), "loss": round(loss, 6) if loss is not None else None,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(hb))
