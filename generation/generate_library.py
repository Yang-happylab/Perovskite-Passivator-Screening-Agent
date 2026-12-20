# -*- coding: utf-8 -*-
"""
Standalone MoLlama molecular generation — ammonium (head1) only.

Loads the LoRA-tuned MoLlama adapter, generates ammonium molecules until
the target count is reached, deduplicates against all existing sources
(CSV + PubChem + ChemSpider + Fragment), and saves to
data/mollama_generated.json.

R-groups from these ammonium molecules are later transplanted to
head2/3/4 templates by rgroup_transplant.py.

Idempotent — skips generation if cache exists and is fresh.

Usage:
    python -m pool_bo.generation.generate_library           # generate (skip if cached)
    python -m pool_bo.generation.generate_library --force   # force re-generate
"""

import gc
import json
import logging
import os
import time

# Set BEFORE importing torch — enables expandable-segment allocator which
# eliminates the CUDA fragmentation that builds up over thousands of variable-length
# generation batches and eventually OOMs the GPU during long inference loops.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import Descriptors

from .smiles_utils import (
    classify_cationic_head_type,
    is_mono_salt,
    is_organic,
    make_chloride_salt_smiles,
)
from .molecule_identity import molecule_id
from .generation_quota import current_generation_quota
from ..paths import source_cache_path, training_data_path
from ..core.cache import load_json_cache
from ..model_release import model_root, resolve_release

logger = logging.getLogger(__name__)

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_SCRIPT_DIR)
_CACHE_PATH = str(source_cache_path("mollama_generated.json"))
_MODEL_NAME = "acharkq/MoLlama"
_MAX_SEQ_LENGTH = 256
BATCH_SIZE = 64  # batch generation (sweet spot: GPU util & CPU pipeline balance)

# ── Pre-compiled SMARTS pattern for ammonium (head1) classification ──
_COMPILED_SMARTS = {
    1: Chem.MolFromSmarts("[N+;X4]"),
}
_ALLOWED_ATOMS = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53}


# ── Pre-compiled ammonium SMARTS for fast inline check ──
_AMMONIUM_SMARTS = _COMPILED_SMARTS[1]


def _process_one(selfies_str, seen, head_count, target_n, results,
                  mw_min, mw_max, cfg):
    """Process a single generated SELFIES: decode → validate → store (ammonium only).
    
    Only accepts head1 [N+;X4] (ammonium).  Non-ammonium molecules are discarded.
    R-groups from these ammonium molecules are later transplanted to head2/3/4
    templates by rgroup_transplant.py.
    """
    import selfies as sf

    if not selfies_str or len(selfies_str) < 4:
        return head_count

    try:
        smi = sf.decoder(selfies_str)
    except Exception:
        return head_count

    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return head_count

    try:
        smi = Chem.MolToSmiles(mol, canonical=True)
        if smi in seen:
            return head_count

        if head_count >= target_n:
            return head_count

        mw = Descriptors.MolWt(mol)
        if mw < mw_min or mw > mw_max:
            return head_count

        if not mol.HasSubstructMatch(_AMMONIUM_SMARTS):
            return head_count

        if not all(a.GetAtomicNum() in _ALLOWED_ATOMS for a in mol.GetAtoms()):
            return head_count

        n_plus = len(mol.GetSubstructMatches(_AMMONIUM_SMARTS))
        if n_plus != 1:
            return head_count
        if classify_cationic_head_type(smi, cfg.HEAD_SMARTS, mol=mol) != 1:
            return head_count
        if not is_mono_salt(smi, cfg.HEAD_SMARTS, cfg.MAX_N_PLUS):
            return head_count

        salt_smi = make_chloride_salt_smiles(smi)
        results.append({
            "mol_id": molecule_id(smi),
            "smiles": smi,
            "canonical_smiles": smi,
            "source": "MoLlama",
            "head": 1,
            "head_type": 1,
            "MW": mw,
            "salt_smiles": salt_smi,
            "model_version": getattr(cfg, "MOLLAMA_MODEL_VERSION", "production"),
        })
        seen.add(smi)
        return head_count + 1
    finally:
        # Explicitly drop the RDKit Mol reference. RDKit's C++ objects are freed
        # via Python refcounting; without this the local `mol` lingers in the
        # caller's frame across the decode loop and accumulates millions of mol
        # objects in RAM over a multi-hour run.
        del mol


def _build_dedup_set():
    seen = set()

    csv_path = str(training_data_path())
    if os.path.isfile(csv_path):
        try:
            df = pd.read_csv(csv_path, encoding="utf-8-sig")
        except (UnicodeDecodeError, pd.errors.ParserError):
            df = pd.read_excel(csv_path, engine="openpyxl")
        for smi in df.get("smiles", []):
            if not isinstance(smi, str) or not smi.strip():
                continue
            mol = Chem.MolFromSmiles(smi)
            if mol:
                seen.add(Chem.MolToSmiles(mol, canonical=True))

    for cache_name in ["pubchem_filtered.json", "chemspider_filtered.json"]:
        path = str(source_cache_path(cache_name))
        if not os.path.isfile(path):
            continue
        try:
            with open(path, 'r') as f:
                records = json.load(f)
            for rec in records:
                smi = rec.get("canonical_smiles", rec.get("smiles",
                              rec.get("salt_smiles", "")))
                if not smi or not isinstance(smi, str):
                    continue
                mol = Chem.MolFromSmiles(smi)
                if mol:
                    seen.add(Chem.MolToSmiles(mol, canonical=True))
        except Exception:
            continue

    try:
        from .build_library import build_fragment_library
        from ..config import Config
        cfg = Config()
        frag_df = build_fragment_library(cfg)
        for smi in frag_df.get("smiles", []):
            mol = Chem.MolFromSmiles(smi)
            if mol:
                seen.add(Chem.MolToSmiles(mol, canonical=True))
    except Exception:
        pass

    logger.info("Dedup set: %d existing molecules", len(seen))
    return seen


def _validated_existing_head1(rec, cfg):
    """Return a normalized retained record, or None under current rules."""
    smi = rec.get("canonical_smiles", rec.get("smiles", ""))
    if not isinstance(smi, str) or not smi.strip():
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    mw = Descriptors.MolWt(mol)
    if mw < cfg.MW_MIN or mw > cfg.MW_MAX:
        return None
    if not is_organic(canonical):
        return None
    if classify_cationic_head_type(canonical, cfg.HEAD_SMARTS, mol=mol) != 1:
        return None
    if not is_mono_salt(canonical, cfg.HEAD_SMARTS, cfg.MAX_N_PLUS):
        return None
    retained = dict(rec)
    retained.update({
        "mol_id": molecule_id(canonical),
        "smiles": canonical,
        "canonical_smiles": canonical,
        "source": "MoLlama",
        "head": 1,
        "head_type": 1,
        "MW": mw,
        "salt_smiles": make_chloride_salt_smiles(canonical),
    })
    retained.setdefault("model_version", "untracked")
    return retained


def resolve_mollama_adapter(version: str | None = None):
    """Resolve a selected immutable MoLlama release."""
    release = resolve_release("mollama", version)
    return (model_root("mollama") / release["artifact"]["path"]).resolve(), release


def generate_one_mollama_ammonium(cfg=None, version: str | None = None, *, max_batches: int = 80) -> dict:
    """Generate one validated head-1 record without touching library caches.

    This is the workstation-only, no-target exploration adapter.  It reuses
    the production MoLlama sampler and validation policy but never reads or
    writes ``mollama_generated.json`` and never updates any managed list.
    """
    from ..mollama.mollama_trainer import load_model_and_tokenizer

    if cfg is None:
        from ..config import Config
        cfg = Config()
    adapter_path, release = resolve_mollama_adapter(version)
    cfg.MOLLAMA_MODEL_VERSION = release["version"]
    model, tokenizer = load_model_and_tokenizer(_MODEL_NAME, str(adapter_path))
    device = next(model.parameters()).device
    model.eval()
    results: list[dict] = []
    seen: set[str] = set()
    for _ in range(max(1, int(max_batches))):
        with torch.no_grad():
            input_ids = torch.tensor([[tokenizer.bos_token_id]], device=device)
            outputs = model.generate(
                input_ids,
                max_length=_MAX_SEQ_LENGTH,
                do_sample=True,
                temperature=1.2,
                top_k=50,
                top_p=0.90,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                num_return_sequences=BATCH_SIZE,
            )
        decoded = [tokenizer.decode(outputs[index], skip_special_tokens=True) for index in range(outputs.shape[0])]
        del outputs
        for selfies_str in decoded:
            _process_one(selfies_str, seen, len(results), 1, results, cfg.MW_MIN, cfg.MW_MAX, cfg)
            if results:
                return results[0]
    raise RuntimeError("MoLlama could not produce one accepted ammonium within the bounded exploration budget")


def generate_mollama_library(cfg=None, force=False, resume=False, version: str | None = None):
    from ..mollama.mollama_trainer import load_model_and_tokenizer

    os.makedirs(os.path.dirname(_CACHE_PATH), exist_ok=True)

    if not force and not resume:
        max_age = getattr(cfg, "MOLLAMA_CACHE_DAYS", 60) if cfg else 60
        cached, info = load_json_cache(_CACHE_PATH, max_age)
        if cached is not None and len(cached) > 0:
            logger.info("MoLlama cache: %s -- using cached %d molecules (skip)", info, len(cached))
            return False

    if cfg is None:
        from ..config import Config
        cfg = Config()

    quota_plan = current_generation_quota(cfg)
    additional_n = quota_plan.per_head
    logger.info(
        "Generation quota: target_total=%d existing=%d deficit=%d per_head=%d",
        quota_plan.target_total,
        quota_plan.existing_count,
        quota_plan.deficit,
        quota_plan.per_head,
    )
    if additional_n == 0:
        logger.info("Generation quota already satisfied; preserving MoLlama cache")
        return False

    seen = _build_dedup_set()
    results = []
    head_count = 0

    # ── Resume: load existing cache and continue ──
    if resume and os.path.isfile(_CACHE_PATH):
        try:
            with open(_CACHE_PATH, "r", encoding="utf-8") as f:
                existing = json.load(f)
            resumed = 0
            rejected = 0
            for rec in existing:
                retained = _validated_existing_head1(rec, cfg)
                if retained is None:
                    rejected += 1
                    continue
                smi = retained["canonical_smiles"]
                if smi not in seen:
                    results.append(retained)
                    seen.add(smi)
                    head_count += 1
                    resumed += 1
            logger.info("Resume: loaded %d molecules from existing cache  |  %d/%d ammonium",
                        resumed, head_count, head_count + additional_n)
            logger.info("Resume: rejected %d old records under current filters", rejected)
        except Exception as e:
            logger.warning("Resume load failed: %s — starting fresh", e)

    mw_min = getattr(cfg, "MW_MIN", 50)
    mw_max = getattr(cfg, "MW_MAX", 600)

    try:
        adapter_path, release = resolve_mollama_adapter(version)
    except ReleaseError as error:
        logger.error("MoLlama release is unavailable: %s", error)
        return False

    cfg.MOLLAMA_MODEL_VERSION = release["version"]
    logger.info("Loading MoLlama release %s from %s ...", release["version"], adapter_path)
    model, tokenizer = load_model_and_tokenizer(_MODEL_NAME, str(adapter_path))
    device = next(model.parameters()).device
    model.eval()

    target_n = head_count + additional_n
    logger.info("Generating %d additional ammonium (head1) molecules ...", additional_n)
    logger.info("MW range: %.0f-%.0f, temp=1.2, top_k=50, top_p=0.90", mw_min, mw_max)

    save_interval = 20
    last_saved = 0
    batch_size = BATCH_SIZE
    t0 = time.time()
    bi = 0

    with torch.no_grad():
        while head_count < target_n:
            input_ids = torch.tensor([[tokenizer.bos_token_id]], device=device)

            outputs = model.generate(
                input_ids,
                max_length=_MAX_SEQ_LENGTH,
                do_sample=True,
                temperature=1.2,
                top_k=50,
                top_p=0.90,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                num_return_sequences=batch_size,
            )

            # Decode all sequences first, then drop the GPU tensor reference before
            # processing — keeps no idle CUDA tensors alive during the RDKit stage.
            decoded = [tokenizer.decode(outputs[j], skip_special_tokens=True)
                       for j in range(outputs.shape[0])]
            del outputs

            for selfies_str in decoded:
                head_count = _process_one(selfies_str, seen, head_count, target_n,
                                          results, mw_min, mw_max, cfg)
                if head_count >= target_n:
                    break

            bi += 1
            if bi % 50 == 0:
                elapsed = time.time() - t0
                rate = head_count / max(elapsed, 1)
                remain = (target_n - head_count) / max(rate, 1e-6)
                # Periodic memory hygiene: reclaim unreachable RDKit/Python objects
                # and return freed CUDA blocks to the OS. Critical for long inference
                # loops where lazy GC + allocator fragmentation would otherwise OOM.
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if torch.cuda.is_available():
                    alloc = torch.cuda.memory_allocated() / 1024**3
                    reserved = torch.cuda.memory_reserved() / 1024**3
                    logger.info("  batch %d: %d/%d ammonium (%.0f/min), est. remaining %.0f min | "
                                "VRAM alloc %.2fG / reserved %.2fG",
                                bi, head_count, target_n, rate * 60, remain / 60,
                                alloc, reserved)
                else:
                    logger.info("  batch %d: %d/%d ammonium (%.0f/min), est. remaining %.0f min",
                                bi, head_count, target_n, rate * 60, remain / 60)

            if len(results) - last_saved >= save_interval:
                _save_progress(results, head_count, target_n)
                last_saved = len(results)

    elapsed = time.time() - t0

    _save_progress(results, head_count, target_n, final=True)

    logger.info("Generation complete: %d ammonium (head1) molecules in %.0f min (%.0f mol/min)",
               len(results), elapsed / 60, len(results) / max(elapsed, 1) * 60)
    return True


def _save_progress(results, head_count, target_n, final=False):
    if not results:
        return
    df = pd.DataFrame(results)
    df = df.drop_duplicates(subset=["canonical_smiles"])
    os.makedirs(os.path.dirname(_CACHE_PATH), exist_ok=True)
    with open(_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(df.to_dict(orient="records"), f, ensure_ascii=False)
    tag = "final" if final else "checkpoint"
    logger.info("  %s: %d/%d ammonium molecules cached", tag, len(df), target_n)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    import argparse
    parser = argparse.ArgumentParser(description="MoLlama molecular generation")
    parser.add_argument("--force", action="store_true", help="Force re-generate from scratch")
    parser.add_argument("--resume", action="store_true", help="Resume from existing cache")
    parser.add_argument(
        "--top-up", action="store_true",
        help="Revalidate retained records and generate only the missing quota",
    )
    parser.add_argument("--version", default=None, help="MoLlama release version (default: latest verified)")
    args = parser.parse_args()

    generate_mollama_library(
        force=args.force,
        resume=args.resume or args.top_up,
        version=args.version,
    )


if __name__ == "__main__":
    main()
