# -*- coding: utf-8 -*-
"""
Standalone MoLlama LoRA fine-tuning for molecular generation.

Loads the structure-certified slice of the latest repair full-scan snapshot,
fine-tunes LoRA on the base MoLlama model, and saves the adapter.
Idempotent — skips training if adapter already exists.

Usage:
    python -m pool_bo.generation.train_mollama                           # train to the next numbered version
    python -m pool_bo.generation.train_mollama --version mollama_custom  # train to a named version
    python -m pool_bo.generation.train_mollama --epochs 10               # train 10 epochs
    python -m pool_bo.generation.train_mollama --resume --epochs 3       # continue from checkpoint
"""

import json
import hashlib
import logging
import math
import os
import sys
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors

from .smiles_utils import (
    classify_cationic_head_type,
    is_mono_salt,
    is_organic,
)
from .molecule_identity import (
    IDENTITY_VERSION,
    canonical_identity_smiles,
    molecule_id,
)
from ..paths import (
    output_path,
    next_output_name,
    training_state_dir,
    mollama_certification_root,
)
from ..model_release import create_release
from ..training_certification import (
    TrainingCertificationSnapshot,
    load_mollama_training_records,
    load_training_certification,
)

logger = logging.getLogger(__name__)

_MODEL_NAME = "acharkq/MoLlama"
_MAX_SEQ_LENGTH = 256
_TRAIN_VAL_SPLIT = 0.90
_LORA_R = 16
_LORA_ALPHA = 32
_LORA_DROPOUT = 0.1
_LORA_TARGET_MODULES = ["q_proj", "v_proj", "k_proj", "o_proj",
                       "gate_proj", "up_proj", "down_proj"]


def _file_fingerprint(path: Path) -> dict | None:
    """Return an auditable fingerprint for one corpus input file."""
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "size": path.stat().st_size,
        "mtime": path.stat().st_mtime,
        "sha256": digest.hexdigest(),
    }


def _save_training_manifest(
    molecules,
    cfg,
    version: str,
    source_summary: dict,
    certification: TrainingCertificationSnapshot,
    version_root: Path,
) -> dict:
    """Persist the exact corpus and both current and version-local manifests."""
    output_dir = training_state_dir()
    output_dir.mkdir(parents=True, exist_ok=True)
    records = [
        {"mol_id": molecule_id(smiles), "canonical_smiles": smiles, "head_type": head}
        for smiles, head in molecules
    ]
    payload = json.dumps(
        records, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    head_counts = Counter(head for _, head in molecules)
    source_files = {}
    for name, path in {
        "training_certification_manifest": certification.root / "manifest.json",
        "certified_identities": certification.root / "certified_identities.csv",
    }.items():
        fingerprint = _file_fingerprint(path)
        if fingerprint is not None:
            source_files[name] = fingerprint
    manifest = {
        "identity_version": IDENTITY_VERSION,
        "version": version,
        "total": len(records),
        "head_counts": {str(key): value for key, value in sorted(head_counts.items())},
        "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "source_files": source_files,
        "source_summary": source_summary,
        "training_certification": {
            "contract": certification.manifest["contract"],
            "scan_id": certification.scan_id,
            "manifest_sha256": certification.manifest_sha256,
            "records_sha256": certification.manifest["records_sha256"],
            "identity_fingerprint": certification.manifest[
                "mollama_identity_fingerprint"
            ],
        },
        "filters": {
            "mw_min": cfg.MW_MIN,
            "mw_max": cfg.MW_MAX,
            "max_n_plus": cfg.MAX_N_PLUS,
            "net_charge": 1,
            "explicit_isotopes_allowed": False,
        },
    }

    version_root.mkdir(parents=True, exist_ok=True)
    version_manifest_path = version_root / "training_manifest.json"
    if version_manifest_path.is_file():
        try:
            existing_manifest = json.loads(
                version_manifest_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(
                f"version-local training manifest is unreadable: "
                f"{version_manifest_path}: {error}"
            ) from error
        if existing_manifest != manifest:
            raise ValueError(
                "version-local training manifest does not match the current "
                f"certified corpus: {version_manifest_path}"
            )
    else:
        version_manifest_tmp = version_manifest_path.with_suffix(".json.tmp")
        version_manifest_tmp.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(version_manifest_tmp, version_manifest_path)

    corpus_path = output_dir / "mollama_training.json"
    corpus_tmp = corpus_path.with_suffix(".json.tmp")
    corpus_tmp.write_text(payload, encoding="utf-8")
    os.replace(corpus_tmp, corpus_path)
    manifest_path = output_dir / "mollama_training_manifest.json"
    manifest_tmp = manifest_path.with_suffix(".json.tmp")
    manifest_tmp.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(manifest_tmp, manifest_path)
    return manifest


def _validated_training_record(smiles: str, cfg) -> tuple[str, int] | None:
    """Apply current production filters and return canonical SMILES/head."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    # Source caches can contain malformed historical records. They are rejected
    # below; suppress RDKit's repeated parse diagnostics at this terminal boundary.
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    if any(atom.GetIsotope() for atom in mol.GetAtoms()):
        return None
    canonical = canonical_identity_smiles(smiles.strip())
    mol = Chem.MolFromSmiles(canonical)
    if mol is None:
        return None
    if not is_organic(canonical):
        return None
    mw = Descriptors.MolWt(mol)
    if mw < cfg.MW_MIN or mw > cfg.MW_MAX:
        return None
    head = classify_cationic_head_type(canonical, cfg.HEAD_SMARTS, mol=mol)
    if head is None:
        return None
    if not is_mono_salt(canonical, cfg.HEAD_SMARTS, cfg.MAX_N_PLUS):
        return None
    return canonical, int(head)


def load_training_corpus(cfg=None) -> tuple[list, dict, TrainingCertificationSnapshot]:
    """Load only structure-certified identities from the latest full scan."""
    if cfg is None:
        from pool_bo.config import Config
        cfg = Config()
    snapshot = load_training_certification(root=mollama_certification_root())
    certified_records, certification = load_mollama_training_records(snapshot)
    molecules: list[tuple[str, int]] = []
    seen: set[str] = set()
    for row in certified_records:
        certified_smiles = str(row["canonical_smiles"])
        structure = Chem.MolFromSmiles(certified_smiles)
        if structure is None:
            raise ValueError(f"Invalid certified SMILES for {row['mol_id']}")
        if len(Chem.GetMolFrags(structure)) != 1:
            logger.info("Excluded disconnected training structure %s", row["mol_id"])
            continue
        validated = _validated_training_record(certified_smiles, cfg)
        if validated is None:
            raise ValueError(
                "full-scan-certified MoLlama identity fails the current training "
                f"structure filters: {row['mol_id']}"
            )
        smiles, head_type = validated
        if smiles != certified_smiles or head_type != int(row["head_type"]):
            raise ValueError(
                "full-scan certification disagrees with the current MoLlama "
                f"identity/head contract: {row['mol_id']}"
            )
        if smiles in seen:
            raise ValueError(f"duplicate certified MoLlama SMILES: {row['mol_id']}")
        seen.add(smiles)
        molecules.append((smiles, head_type))

    source_summary = {
        "certification_scan_id": certification.scan_id,
        "certified_identities": certification.manifest["counts"][
            "certified_identities"
        ],
        "eligible_unique": len(molecules),
        "excluded_from_mollama": (
            certification.manifest["counts"]["certified_identities"] - len(molecules)
        ),
        "source_counts": certification.manifest["counts"]["mollama_sources"],
    }
    logger.info(
        "Training certification: scan=%s eligible=%d certified=%d",
        certification.scan_id,
        len(molecules),
        certification.manifest["counts"]["certified_identities"],
    )
    return molecules, source_summary, certification


def _resolve_training_version(version: str = "") -> str:
    """Keep explicit release names for creation and resumption."""
    return version or next_output_name(output_path("models/mollama"), "mollama")


def _encode_corpus(molecules):
    """Keep molecule identities aligned through encoding, splitting and sampling."""
    import selfies as sf

    encoded, excluded = [], []
    for smi, head in molecules:
        mid = molecule_id(smi)
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                raise ValueError("invalid SMILES")
            seq = sf.encoder(Chem.MolToSmiles(Chem.RemoveHs(mol), canonical=True))
            if not seq:
                raise ValueError("empty SELFIES sequence")
        except Exception as exc:
            excluded.append({"mol_id": mid, "reason": type(exc).__name__, "detail": str(exc)})
            continue
        encoded.append({"mol_id": mid, "head": int(head), "selfies": seq})
    logger.info("SELFIES encoded: %d / %d valid", len(encoded), len(molecules))
    return encoded, excluded


def _sampling_weights(heads):
    counts = Counter(heads)
    return np.asarray([1.0 / counts[h] for h in heads], dtype=float)


def build_balanced_dataset(molecules: list, head_smarts: dict) -> tuple:
    rows, _ = _encode_corpus(molecules)
    return [r["selfies"] for r in rows], _sampling_weights([r["head"] for r in rows])


def _record_split(root, rows, excluded, train_idx, val_idx, *, resume):
    payload = {
        "seed": 42, "sampling": "inverse_training_head_frequency_with_replacement",
        "padding_label": -100, "max_length": _MAX_SEQ_LENGTH,
        "train_ids": [rows[i]["mol_id"] for i in train_idx],
        "validation_ids": [rows[i]["mol_id"] for i in val_idx],
        "sequence_sha256": hashlib.sha256(
            json.dumps(rows, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest(),
        "excluded": excluded,
    }
    path = root / "encoding_split.json"
    if path.is_file():
        if json.loads(path.read_text(encoding="utf-8")) != payload:
            raise ValueError("MoLlama encoding or split differs from the checkpoint input")
    elif resume:
        raise ValueError("Checkpoint is missing the MoLlama encoding and split record")
    else:
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


class _BalancedSampling:
    """Apply head balancing only to training examples. Evaluation remains exhaustive."""

    def _get_train_sampler(self, train_dataset=None):
        dataset = self.train_dataset if train_dataset is None else train_dataset
        return torch.utils.data.WeightedRandomSampler(
            weights=dataset.sampling_weights, num_samples=len(dataset), replacement=True,
        )


class SelfiesDataset(torch.utils.data.Dataset):
    def __init__(self, selfies_list, tokenizer, max_length, *, heads=None):
        self.data = selfies_list
        if heads is not None:
            if len(heads) != len(self.data):
                raise ValueError("MoLlama head and sequence counts differ")
            self.sampling_weights = _sampling_weights(heads)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sfs = self.data[idx]
        enc = self.tokenizer(sfs, truncation=True, max_length=self.max_length,
                             padding="max_length", return_tensors="pt")
        input_ids = enc["input_ids"].squeeze(0)
        attn_mask = enc["attention_mask"].squeeze(0)
        return {"input_ids": input_ids, "attention_mask": attn_mask,
                "labels": input_ids.masked_fill(attn_mask.eq(0), -100)}


# ── Callbacks ────────────────────────────────────────────────────────────

class EvalLoggingCallback:
    """Prints eval_loss + perplexity to console after each evaluation."""
    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics is None:
            return
        loss = metrics.get("eval_loss")
        if loss is not None:
            ppl = math.exp(min(loss, 20))
            logger.info("EVAL  step=%d  eval_loss=%.4f  ppl=%.1f",
                        state.global_step, loss, ppl)


# ── Training ─────────────────────────────────────────────────────────────

def _find_latest_checkpoint(ckpt_dir: str) -> str:
    """Return path to the most recent checkpoint directory, or '' if none found."""
    if not os.path.isdir(ckpt_dir):
        return ""
    checkpoints = []
    for name in os.listdir(ckpt_dir):
        full = os.path.join(ckpt_dir, name)
        if os.path.isdir(full):
            # Prefer epoch checkpoints, then step checkpoints
            if name.startswith("ckpt_epoch"):
                checkpoints.append((int(name.replace("ckpt_epoch", "")), full))
            elif name.startswith("checkpoint-"):
                checkpoints.append((int(name.split("-")[-1]), full))
    if not checkpoints:
        return ""
    checkpoints.sort(key=lambda x: x[0], reverse=True)
    return checkpoints[0][1]


def _normalize_checkpoint_paths(checkpoint_dir: str, checkpoint_root: str) -> None:
    """Repair absolute Trainer paths after copying the repository."""
    state_path = os.path.join(checkpoint_dir, "trainer_state.json")
    if not os.path.isfile(state_path):
        return
    try:
        with open(state_path, "r", encoding="utf-8") as handle:
            state = json.load(handle)
    except Exception as exc:
        logger.warning("Could not inspect checkpoint paths: %s", exc)
        return
    best = str(state.get("best_model_checkpoint", "") or "")
    if not best:
        return
    portable = os.path.join(checkpoint_root, os.path.basename(best.rstrip("/\\")))
    if not os.path.isdir(portable):
        logger.warning("Saved best checkpoint no longer exists: %s", portable)
        return
    portable = os.path.abspath(portable)
    if best == portable:
        return
    state["best_model_checkpoint"] = portable
    tmp_path = state_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(state, handle, ensure_ascii=False, indent=2)
    os.replace(tmp_path, state_path)
    logger.info("Rebased copied checkpoint path: %s", portable)


def _save_training_curve(checkpoint_root: str, version_root: Path):
    """Extract log history and keep curve artifacts beside their adapter version."""
    if not os.path.isdir(checkpoint_root):
        return
    candidates = []
    for name in os.listdir(checkpoint_root):
        sp = os.path.join(checkpoint_root, name, "trainer_state.json")
        if os.path.isfile(sp):
            mtime = os.path.getmtime(sp)
            candidates.append((mtime, sp))
    if not candidates:
        return
    candidates.sort(key=lambda x: x[0], reverse=True)
    state_path = candidates[0][1]
    try:
        with open(state_path, "r") as f:
            state = json.load(f)
    except Exception:
        return
    history = state.get("log_history", [])
    rows = []
    for entry in history:
        row = {}
        for key in ("step", "epoch", "loss", "eval_loss", "grad_norm",
                     "learning_rate", "eval_runtime", "eval_samples_per_second"):
            v = entry.get(key)
            if v is not None:
                row[key] = v
        if row.get("eval_loss") is not None:
            row["ppl"] = round(math.exp(min(row["eval_loss"], 20)), 1)
        rows.append(row)
    if rows:
        df = pd.DataFrame(rows)
        version_root.mkdir(parents=True, exist_ok=True)
        curve_csv = version_root / "training_curve.csv"
        curve_png = version_root / "training_curve.png"
        df.to_csv(curve_csv, index=False)
        logger.info("Training curve saved: %d entries -> %s", len(rows), curve_csv)
        _plot_training_curve(df, curve_png)


def _plot_training_curve(df: pd.DataFrame, curve_png: Path):
    """Plot training/eval loss and perplexity curves."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.info("matplotlib not installed — skip plot")
        return

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # ── Panel 1: Loss ──
    train = df.dropna(subset=["loss"])
    eval_ = df.dropna(subset=["eval_loss"])
    if len(train) > 0:
        ax1.plot(train["epoch"], train["loss"], "steelblue", alpha=0.5, lw=0.8, label="train loss")
        # Smoothed
        if len(train) > 10:
            smoothed = train["loss"].rolling(window=min(20, len(train)), min_periods=1).mean()
            ax1.plot(train["epoch"], smoothed, "steelblue", lw=2, label="train (smoothed)")
    if len(eval_) > 0:
        ax1.plot(eval_["epoch"], eval_["eval_loss"], "coral", lw=2, marker="o", label="eval loss")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # ── Panel 2: Perplexity ──
    if len(eval_) > 0 and "ppl" in df.columns:
        ppl_data = eval_.dropna(subset=["ppl"])
        if len(ppl_data) > 0:
            ax2.plot(ppl_data["epoch"], ppl_data["ppl"], "darkgreen", lw=2, marker="s", label="eval ppl")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Perplexity")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.suptitle("MoLlama LoRA Training Curve", fontsize=14)
    fig.tight_layout()
    fig.savefig(curve_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Training curve plot saved -> %s", curve_png)


def train_mollama(cfg=None, resume: bool = False,
                  epochs: int = 0, version: str = ""):
    """Fine-tune MoLlama with LoRA, save adapter.

    Args:
        cfg:  Config object (auto-loaded if None)
        resume: Continue an unfinished named version without replacing an adapter.
        epochs: Override MOLLAMA_EPOCHS (0 = use config)
    """
    if cfg is None:
        from pool_bo.config import Config
        cfg = Config()
    selected_name = _resolve_training_version(version)
    if (selected_name in {".", ".."} or "/" in selected_name or "\\" in selected_name
            or os.path.basename(selected_name) != selected_name):
        raise ValueError("--version must be a directory name, not a path")
    version_root = output_path(f"models/mollama/{selected_name}")
    adapter_path = os.path.abspath(str(version_root / "adapter"))
    ckpt_dir = os.path.abspath(str(version_root / "checkpoints"))

    if resume:
        if os.path.isdir(adapter_path):
            raise ValueError("cannot resume a completed adapter release; choose a new --version")
        latest_ckpt = _find_latest_checkpoint(ckpt_dir)
        if not latest_ckpt:
            logger.error("--resume specified but no checkpoint found in %s", ckpt_dir)
            return ""
        _normalize_checkpoint_paths(latest_ckpt, ckpt_dir)
        logger.info("Resuming from checkpoint: %s", latest_ckpt)
    else:
        latest_ckpt = ""

    if os.path.isdir(adapter_path):
        raise ValueError(f"release already has an adapter: {selected_name}")
    if not resume:
        version_root.mkdir(parents=True, exist_ok=False)
    if epochs > 0:
        cfg.MOLLAMA_EPOCHS = epochs

    # ── Load data ──
    logger.info("Loading training data ...")
    molecules, source_summary, certification = load_training_corpus(cfg=cfg)
    training_manifest = _save_training_manifest(
        molecules,
        cfg,
        selected_name,
        source_summary,
        certification,
        version_root,
    )
    heads = Counter(h for _, h in molecules)
    logger.info("Head distribution: %s",
                " / ".join(f"head{h}={c}" for h, c in sorted(heads.items())))

    rows, excluded = _encode_corpus(molecules)
    selfies_list = [r["selfies"] for r in rows]
    if len(selfies_list) < 50:
        logger.error("Not enough SELFIES data (%d) — need at least 50", len(selfies_list))
        return ""

    # ── Split ──
    n = len(selfies_list)
    indices = np.random.default_rng(42).permutation(n)
    n_train = int(n * _TRAIN_VAL_SPLIT)
    train_idx = indices[:n_train]
    val_idx = indices[n_train:]
    _record_split(version_root, rows, excluded, train_idx, val_idx, resume=resume)

    # ── Load model ──
    from transformers import (
        LlamaForCausalLM, AutoTokenizer, Trainer, TrainingArguments,
        TrainerCallback, EarlyStoppingCallback,
    )
    from peft import LoraConfig, get_peft_model, TaskType

    logger.info("Loading MoLlama from %s ...", _MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(_MODEL_NAME)
    tokenizer.add_bos_token = True
    tokenizer.add_eos_token = True
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = LlamaForCausalLM.from_pretrained(
        _MODEL_NAME, torch_dtype=torch.float16, device_map="auto")
    model.config.pad_token_id = tokenizer.pad_token_id

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(getattr(cfg, "MOLLAMA_LORA_R", _LORA_R)),
        lora_alpha=int(getattr(cfg, "MOLLAMA_LORA_ALPHA", _LORA_ALPHA)),
        lora_dropout=float(getattr(cfg, "MOLLAMA_LORA_DROPOUT", _LORA_DROPOUT)),
        target_modules=list(getattr(cfg, "MOLLAMA_LORA_TARGET_MODULES", _LORA_TARGET_MODULES)),
    )
    model = get_peft_model(model, lora_config)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info("LoRA: %d/%d params trainable (%.2f%%)", trainable, total,
                100.0 * trainable / total)

    # ── Datasets ──
    train_ds = SelfiesDataset(
        [selfies_list[i] for i in train_idx], tokenizer, _MAX_SEQ_LENGTH,
        heads=[rows[i]["head"] for i in train_idx],
    )
    val_ds = SelfiesDataset([selfies_list[i] for i in val_idx],
                             tokenizer, _MAX_SEQ_LENGTH)

    # ── Training args ──
    n_epochs = int(getattr(cfg, "MOLLAMA_EPOCHS", 5))
    grad_accum = int(getattr(cfg, "MOLLAMA_GRAD_ACCUM", 4))
    batch_size = 8
    lr = float(getattr(cfg, "MOLLAMA_LR", 3e-4))

    total_steps = (len(train_ds) // batch_size // grad_accum) * n_epochs

    training_args = TrainingArguments(
        output_dir=ckpt_dir,
        num_train_epochs=n_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        weight_decay=0.01,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        logging_steps=20,
        save_strategy="steps",
        save_steps=100,
        eval_strategy="steps",
        eval_steps=100,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=True,
        dataloader_num_workers=0,
        report_to="none",
        remove_unused_columns=False,
    )

    # Subclass TrainerCallback for eval logging
    class _EvalCallback(TrainerCallback):
        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if metrics is None:
                return
            loss = metrics.get("eval_loss")
            if loss is not None:
                ppl = math.exp(min(loss, 20))
                logger.info("EVAL  epoch=%.2f  step=%d  eval_loss=%.4f  ppl=%.1f",
                            state.epoch or 0, state.global_step, loss, ppl)

    class BalancedTrainer(_BalancedSampling, Trainer):
        pass

    trainer = BalancedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        callbacks=[_EvalCallback(), EarlyStoppingCallback(early_stopping_patience=3,
                                                          early_stopping_threshold=0.001)],
    )

    logger.info("Starting training (%d epochs, batch=%d, grad_accum=%d) ...",
                n_epochs, batch_size, grad_accum)
    trainer.train(resume_from_checkpoint=latest_ckpt or None)

    # ── Save final adapter ──
    os.makedirs(adapter_path, exist_ok=True)
    model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    logger.info("Adapter saved to %s", adapter_path)

    create_release(
        model="mollama",
        version=selected_name,
        artifact_path=Path(adapter_path),
        data_count=training_manifest["total"],
        data_sha256=training_manifest["sha256"],
        contract="smiles_cation_v1",
        base_model=_MODEL_NAME,
        metrics={"best_eval_loss": trainer.state.best_metric},
    )
    logger.info("MoLlama release ready: %s", selected_name)

    # ── Save training curve CSV ──
    _save_training_curve(ckpt_dir, version_root)

    return adapter_path


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    import argparse
    parser = argparse.ArgumentParser(description="MoLlama LoRA training")
    parser.add_argument("--resume", action="store_true", help="Continue an unfinished named version")
    parser.add_argument("--epochs", type=int, default=0, help="Number of epochs (0=use config)")
    parser.add_argument(
        "--version", default="",
        help="New or resumed release version (default: mollama_vN)",
    )
    args = parser.parse_args()

    train_mollama(
        resume=args.resume,
        epochs=args.epochs,
        version=args.version,
    )


if __name__ == "__main__":
    main()
