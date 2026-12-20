# -*- coding: utf-8 -*-
"""
MoLlama + LoRA fine-tuning for molecular generation.

960M-parameter LLaMA-2 transformer pre-trained on 1.8B SELFIES molecules.
LoRA adds ~8M trainable parameters on top, keeping the backbone frozen.

Usage:
    python -m pool_bo.mollama.mollama_trainer --train

Workflow:
    1. Load MoLlama from HuggingFace (cached after first download)
    2. Prepare SELFIES training data from PubChem + ChemSpider + target
    3. Class-balanced sampling (under-represented heads up-weighted)
    4. LoRA fine-tune with checkpoint every epoch
    5. Save LoRA adapter weights for inference
"""

import json
import logging
import math
import os
import re
import sys
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from tqdm import tqdm

from rdkit import Chem

from ..generation.smiles_utils import is_organic, classify_head_type

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────

_MODEL_NAME = "acharkq/MoLlama"
_LORA_R = 16
_LORA_ALPHA = 32
_LORA_DROPOUT = 0.1
_LORA_TARGET_MODULES = ["q_proj", "v_proj", "k_proj", "o_proj"]
_LEARNING_RATE = 3e-4
_NUM_EPOCHS = 5
_BATCH_SIZE = 4
_GRADIENT_ACCUMULATION = 4
_MAX_SEQ_LENGTH = 256
_TRAIN_VAL_SPLIT = 0.95
_SAVE_EVERY_N_STEPS = 500
_CHECKPOINT_DIR = "mollama_checkpoints"
_ADAPTER_SAVE_PATH = "mollama_lora_adapter"

# ── Data helpers ───────────────────────────────────────────────────────────


def _load_cache_json(path: str) -> List[dict]:
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _classify_head(smi: str, head_smarts: Dict[int, str]) -> int:
    """Return head type 1-4 or 0 if none match.

    Thin wrapper around smiles_utils.classify_head_type so that SMARTS
    compilation is cached centrally.
    """
    head = classify_head_type(smi, head_smarts)
    return head if head is not None else 0


def load_training_data(head_smarts: Dict[int, str],
                       data_dir: str = None) -> List[Tuple[str, int]]:
    """Load PubChem + ChemSpider + target SMILES with organic filter.

    Returns list of (canonical_smiles, head_type).
    """
    if data_dir is None:
        data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)))

    # Target molecules
    csv_path = os.path.join(os.path.dirname(data_dir), "training_data.csv")
    target_smiles = []
    if os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path, encoding="utf-8-sig")
        except (UnicodeDecodeError, pd.errors.ParserError):
            df = pd.read_excel(csv_path, engine="openpyxl")
        for _, row in df.iterrows():
            smi = row.get("smiles", "")
            if not is_organic(smi):
                continue
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            smi = Chem.MolToSmiles(mol, canonical=True)
            head = _classify_head(smi, head_smarts)
            if head > 0:
                target_smiles.append((smi, head))

    # PubChem cache
    pubchem_path = os.path.join(data_dir, "pubchem_filtered.json")
    pubchem = []
    for d in _load_cache_json(pubchem_path):
        smi = d.get("canonical_smiles", d.get("smiles", ""))
        if smi and is_organic(smi):
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            smi = Chem.MolToSmiles(mol, canonical=True)
            head = _classify_head(smi, head_smarts)
            if head > 0:
                pubchem.append((smi, head))

    # ChemSpider cache
    chemsp_path = os.path.join(data_dir, "chemspider_filtered.json")
    chemsp = []
    for d in _load_cache_json(chemsp_path):
        smi = d.get("canonical_smiles", d.get("smiles", ""))
        if smi and is_organic(smi):
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            smi = Chem.MolToSmiles(mol, canonical=True)
            head = _classify_head(smi, head_smarts)
            if head > 0:
                chemsp.append((smi, head))

    # Deduplicate
    seen = set()
    all_data = []
    for smi, head in target_smiles + pubchem + chemsp:
        if smi not in seen:
            seen.add(smi)
            all_data.append((smi, head))

    return all_data


def build_balanced_dataset(data: List[Tuple[str, int]],
                           head_smarts: Dict[int, str]) -> Tuple[List[str], np.ndarray]:
    """Convert SMILES to SELFIES with class-balanced weights.

    Returns:
        selfies_list: list of SELFIES strings
        sample_weights: weight for each sample (higher for under-represented head)
    """
    import selfies as sf

    selfies_list = []
    head_list = []

    for smi, head in data:
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            mol = Chem.RemoveHs(mol)
            smi_canon = Chem.MolToSmiles(mol, canonical=True)
            s = sf.encoder(smi_canon)
            if s is not None and len(s) > 2:
                selfies_list.append(s)
                head_list.append(head)
        except Exception:
            continue

    # Class-balancing: inverse-frequency weights
    head_counts = Counter(head_list)
    total = len(head_list)
    head_weight = {h: total / max(count, 1) for h, count in head_counts.items()}
    head_weight = {h: w / max(head_weight.values()) for h, w in head_weight.items()}
    # Normalize so max weight = 1.0, min ~ 0.25-0.5
    sample_weights = np.array([head_weight[h] for h in head_list], dtype=np.float32)

    return selfies_list, sample_weights


# ── Dataset ────────────────────────────────────────────────────────────────


class SelfiesDataset(Dataset):
    """Autoregressive SELFIES dataset for causal LM training."""

    def __init__(self, selfies_list: List[str], tokenizer, max_length: int = _MAX_SEQ_LENGTH):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []

        for s in tqdm(selfies_list, desc="Tokenizing SELFIES"):
            # Tokenize with BOS/EOS
            tokens = tokenizer.encode(s)
            if tokens and tokens[-1] == tokenizer.eos_token_id:
                tokens = tokens[:-1]
            tokens = tokens[:max_length - 1] + [tokenizer.eos_token_id]
            pad_count = max_length - len(tokens)
            input_ids = tokens + [tokenizer.pad_token_id] * pad_count
            attention_mask = [1] * len(tokens) + [0] * pad_count
            labels = tokens + [-100] * pad_count

            self.examples.append({
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
                "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            })

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


# ── Training ───────────────────────────────────────────────────────────────


def _collate_fn(batch):
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "labels": torch.stack([b["labels"] for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
    }


def train_lora(cfg, head_smarts: Dict[int, str],
               data_dir: Optional[str] = None,
               checkpoint_dir: Optional[str] = None,
               adapter_save_path: Optional[str] = None):
    """Full LoRA fine-tuning pipeline.

    Args:
        cfg: Config object with MoLlama settings
        head_smarts: SMARTS patterns for head classification
        data_dir: directory containing JSON caches and CSV
        checkpoint_dir: where to save epoch checkpoints
        adapter_save_path: final LoRA adapter save path
    """
    from transformers import (
        LlamaForCausalLM, AutoTokenizer,
        get_linear_schedule_with_warmup,
    )
    from peft import LoraConfig, get_peft_model, TaskType

    if checkpoint_dir is None:
        checkpoint_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                      _CHECKPOINT_DIR)
    if adapter_save_path is None:
        adapter_save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         _ADAPTER_SAVE_PATH)

    os.makedirs(checkpoint_dir, exist_ok=True)

    # ── Load data ──
    logger.info("=" * 60)
    logger.info("Loading training data (PubChem + ChemSpider + target) ...")
    all_data = load_training_data(head_smarts, data_dir=data_dir)
    heads = Counter(h for _, h in all_data)
    logger.info("Loaded %d unique molecules: %s",
                len(all_data),
                " / ".join(f"head{h}={c}" for h, c in sorted(heads.items())))
    logger.info("Converting to SELFIES with class balancing ...")
    selfies_list, sample_weights = build_balanced_dataset(all_data, head_smarts)
    logger.info("SELFIES encoded: %d valid sequences", len(selfies_list))

    # ── Split train/val ──
    n = len(selfies_list)
    indices = np.random.default_rng(42).permutation(n)
    n_train = int(n * _TRAIN_VAL_SPLIT)
    train_idx = indices[:n_train]
    val_idx = indices[n_train:]

    # ── Load model & tokenizer ──
    logger.info("Loading MoLlama model & tokenizer from %s ...", _MODEL_NAME)
    logger.info("(first download ~4 GB, cached for subsequent runs)")
    tokenizer = AutoTokenizer.from_pretrained(_MODEL_NAME)
    tokenizer.add_bos_token = True
    tokenizer.add_eos_token = True
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = LlamaForCausalLM.from_pretrained(
        _MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model.config.pad_token_id = tokenizer.pad_token_id

    # ── LoRA ──
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(getattr(cfg, "MOLLAMA_LORA_R", _LORA_R)),
        lora_alpha=int(getattr(cfg, "MOLLAMA_LORA_ALPHA", _LORA_ALPHA)),
        lora_dropout=float(getattr(cfg, "MOLLAMA_LORA_DROPOUT", _LORA_DROPOUT)),
        target_modules=list(getattr(cfg, "MOLLAMA_LORA_TARGET_MODULES",
                                    _LORA_TARGET_MODULES)),
    )
    model = get_peft_model(model, lora_config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info("LoRA applied: %d / %d parameters trainable (%.2f%%)",
                trainable, total, 100.0 * trainable / total)

    # ── Datasets ──
    train_dataset = SelfiesDataset([selfies_list[i] for i in train_idx],
                                   tokenizer, _MAX_SEQ_LENGTH)
    val_dataset = SelfiesDataset([selfies_list[i] for i in val_idx],
                                 tokenizer, _MAX_SEQ_LENGTH)

    # Weighted sampler for class balancing
    train_weights = sample_weights[train_idx]
    train_weights = train_weights / train_weights.sum()
    sampler = WeightedRandomSampler(train_weights, len(train_dataset),
                                    replacement=True)

    train_loader = DataLoader(
        train_dataset, batch_size=_BATCH_SIZE, sampler=sampler,
        collate_fn=_collate_fn, pin_memory=True, num_workers=0)
    val_loader = DataLoader(
        val_dataset, batch_size=_BATCH_SIZE, shuffle=False,
        collate_fn=_collate_fn, pin_memory=True, num_workers=0)

    # ── Optimizer & scheduler ──
    lr = float(getattr(cfg, "MOLLAMA_LR", _LEARNING_RATE))
    epochs = int(getattr(cfg, "MOLLAMA_EPOCHS", _NUM_EPOCHS))
    grad_acc = int(getattr(cfg, "MOLLAMA_GRAD_ACCUM", _GRADIENT_ACCUMULATION))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    total_steps = (len(train_loader) // grad_acc) * epochs
    warmup = int(total_steps * 0.05)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup, total_steps)

    # ── Training loop ──
    logger.info("Training: %d epochs, lr=%.1e, batch=%d×%d(acc), samples=%d",
                epochs, lr, _BATCH_SIZE, grad_acc, len(train_dataset))
    device = next(model.parameters()).device
    global_step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_steps = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}",
                    ncols=100, unit="batch")
        optimizer.zero_grad()

        for batch in pbar:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss / grad_acc
            loss.backward()

            epoch_loss += loss.item()
            epoch_steps += 1

            if (epoch_steps % grad_acc == 0) or (epoch_steps == len(train_loader)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

            pbar.set_postfix({
                "loss": f"{loss.item() * grad_acc:.4f}",
                "lr": f"{scheduler.get_last_lr()[0]:.2e}",
                "step": global_step,
            })

            if global_step % _SAVE_EVERY_N_STEPS == 0 and global_step > 0:
                ckpt_path = os.path.join(checkpoint_dir, f"ckpt_step{global_step}")
                model.save_pretrained(ckpt_path)
                tokenizer.save_pretrained(ckpt_path)

        # ── Epoch end: validation + checkpoint ──
        avg_train_loss = epoch_loss / max(epoch_steps, 1) * grad_acc

        model.eval()
        val_loss = 0.0
        val_steps = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**batch)
                val_loss += outputs.loss.item()
                val_steps += 1
        avg_val_loss = val_loss / max(val_steps, 1)

        perplexity_train = math.exp(avg_train_loss)
        perplexity_val = math.exp(avg_val_loss)

        logger.info("Epoch %d/%d | train_loss=%.4f ppl=%.2f | val_loss=%.4f ppl=%.2f | lr=%.2e",
                    epoch, epochs, avg_train_loss, perplexity_train,
                    avg_val_loss, perplexity_val,
                    scheduler.get_last_lr()[0])

        # Checkpoint
        ckpt_path = os.path.join(checkpoint_dir, f"ckpt_epoch{epoch}")
        model.save_pretrained(ckpt_path)
        tokenizer.save_pretrained(ckpt_path)
        logger.info("  Checkpoint → %s", ckpt_path)

    # ── Final save ──
    model.save_pretrained(adapter_save_path)
    tokenizer.save_pretrained(adapter_save_path)
    logger.info("Final LoRA adapter saved to %s", adapter_save_path)
    logger.info("Training complete!")
    return model, tokenizer


# ── Inference / Generation ──────────────────────────────────────────────────


def load_model_and_tokenizer(model_name: str = _MODEL_NAME,
                              adapter_path: str = None):
    """Load base MoLlama model + optional LoRA adapter for inference.

    Args:
        model_name: HuggingFace model ID or local path
        adapter_path: path to saved LoRA adapter (None = no adapter)

    Returns:
        (model, tokenizer)
    """
    from transformers import LlamaForCausalLM, AutoTokenizer
    from peft import PeftModel

    logger.info("Loading tokenizer from %s ...", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.add_bos_token = True
    tokenizer.add_eos_token = True
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    logger.info("Loading base model from %s (FP16) ...", model_name)
    base_model = LlamaForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    base_model.config.pad_token_id = tokenizer.pad_token_id

    if adapter_path and os.path.isdir(adapter_path):
        logger.info("Loading LoRA adapter from %s ...", adapter_path)
        model = PeftModel.from_pretrained(base_model, adapter_path)
        model = model.merge_and_unload()
        logger.info("LoRA adapter loaded and merged")
        return model, tokenizer

    logger.info("No LoRA adapter — using base MoLlama model")
    return base_model, tokenizer


def generate_molecules(model, tokenizer, n_per_head: int,
                       head_smarts: Dict[int, str],
                       mw_min: float = 50, mw_max: float = 600,
                       temperature: float = 1.3,
                       max_attempts_multiplier: int = 5) -> pd.DataFrame:
    """Generate molecules using LoRA-tuned MoLlama.

    Generates SELFIES unconditionally, decodes to SMILES, then filters
    by head group SMARTS match and molecular weight.

    Args:
        model: LoRA-tuned MoLlama model
        tokenizer: SELFIES tokenizer
        n_per_head: target number of molecules per head type
        head_smarts: {head_id: smarts_pattern} for classification
        mw_min/mw_max: molecular weight filter
        temperature: sampling temperature (>1 for diversity)
        max_attempts_multiplier: generate n_per_head × this many attempts

    Returns:
        DataFrame with columns: smiles, head_type, source
    """
    import selfies as sf

    device = next(model.parameters()).device
    model.eval()

    total_needed = n_per_head * 4
    max_attempts = total_needed * max_attempts_multiplier

    results = []
    head_counts = {h: 0 for h in [1, 2, 3, 4]}
    all_smi = set()

    logger.info("Generating up to %d SELFIES sequences (target: %d/head) ...",
                max_attempts, n_per_head)

    pbar = tqdm(total=total_needed, desc="MoLlama generation", ncols=100)

    with torch.no_grad():
        for i in range(max_attempts):
            if all(c >= n_per_head for c in head_counts.values()):
                break

            # Unconditional generation
            input_ids = torch.tensor([[tokenizer.bos_token_id]], device=device)

            outputs = model.generate(
                input_ids,
                max_length=_MAX_SEQ_LENGTH,
                do_sample=True,
                temperature=temperature,
                top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                num_return_sequences=1,
            )

            selfies_str = tokenizer.decode(outputs[0], skip_special_tokens=True)
            if not selfies_str or len(selfies_str) < 4:
                continue

            try:
                smi = sf.decoder(selfies_str)
            except Exception:
                continue

            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            smi = Chem.MolToSmiles(mol, canonical=True)
            if smi in all_smi:
                continue

            # MW filter
            mw = Descriptors.MolWt(mol)
            if mw < mw_min or mw > mw_max:
                continue

            # Head classification (cached SMARTS via smiles_utils)
            head = classify_head_type(smi, head_smarts)
            head = head if head is not None else 0
            if head == 0:
                continue
            if head_counts[head] >= n_per_head:
                continue

            results.append({
                "smiles": smi,
                "canonical_smiles": smi,
                "source": "MoLlama",
                "head": head,
                "head_type": head,
            })
            all_smi.add(smi)
            head_counts[head] += 1
            pbar.update(1)

    pbar.close()
    logger.info("Generated: %s",
                " / ".join(f"head{h}={head_counts[h]}" for h in [1, 2, 3, 4]))
    return pd.DataFrame(results)


# ── Descriptor helpers ─────────────────────────────────────────────────────
from rdkit.Chem import Descriptors  # noqa


def _compute_rdkit_2d(smiles_list):
    """Quick 2D descriptors for pre-filtering."""
    rows = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            rows.append({"logP": 0, "TPSA": 0})
            continue
        rows.append({
            "logP": Descriptors.MolLogP(mol),
            "TPSA": Descriptors.TPSA(mol),
            "MW": Descriptors.MolWt(mol),
            "HBA": Descriptors.NumHAcceptors(mol),
            "HBD": Descriptors.NumHDonors(mol),
            "RotB": Descriptors.NumRotatableBonds(mol),
        })
    return pd.DataFrame(rows)


# ── CLI entry ──────────────────────────────────────────────────────────────


def main():
    import argparse

    parser = argparse.ArgumentParser(description="MoLlama LoRA fine-tuning")
    parser.add_argument("--train", action="store_true",
                        help="Run LoRA fine-tuning")
    parser.add_argument("--generate", type=str, default="",
                        help="Generate molecules (provide adapter path)")
    parser.add_argument("--n-per-head", type=int, default=500,
                        help="Molecules per head type for generation")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        datefmt="%H:%M:%S")

    from ..config import Config
    cfg = Config()

    if args.train:
        train_lora(cfg, cfg.HEAD_SMARTS)
    elif args.generate:
        from peft import PeftModel
        from transformers import LlamaForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.generate)
        tokenizer.add_bos_token = True
        tokenizer.add_eos_token = True
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        base_model = LlamaForCausalLM.from_pretrained(
            _MODEL_NAME, torch_dtype=torch.float16, device_map="auto")
        model = PeftModel.from_pretrained(base_model, args.generate)
        df = generate_molecules(model, tokenizer, args.n_per_head,
                                cfg.HEAD_SMARTS,
                                mw_min=cfg.MW_MIN, mw_max=cfg.MW_MAX)
        out_path = os.path.join(os.path.dirname(args.generate), "mollama_generated.csv")
        df.to_csv(out_path, index=False)
        print(f"Saved {len(df)} molecules to {out_path}")


if __name__ == "__main__":
    main()
