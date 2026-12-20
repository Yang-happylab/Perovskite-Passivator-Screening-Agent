# -*- coding: utf-8 -*-
"""
Standalone PubChem / ChemSpider download + filter.

Downloads molecules from PubChem and ChemSpider APIs, filters by
head SMARTS, molecular weight, and organic atoms, then saves to JSON
cache files. Existing caches never expire by age and are replaced only by an
explicit ``--force`` refresh.

Usage:
    python -m pool_bo.generation.download_library            # both
    python -m pool_bo.generation.download_library --pubchem  # PubChem only
    python -m pool_bo.generation.download_library --chemspider  # ChemSpider only
    python -m pool_bo.generation.download_library --force    # manual refresh
    python -m pool_bo.generation.download_library --validate-existing  # audit cached SMILES (dry-run)
    python -m pool_bo.generation.download_library --validate-existing --validate-limit 500  # sample 500 per source
"""

import json
import logging
import os
import shutil
import sys
import time
from typing import Optional

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

from ..paths import DATA_ROOT, PROJECT_ROOT, project_path, source_cache_path
from ..core.cache import load_json_cache, save_json_cache

logger = logging.getLogger(__name__)

_PUBCHEM_CACHE = str(source_cache_path("pubchem_filtered.json"))
_CHEMSPIDER_CACHE = str(source_cache_path("chemspider_filtered.json"))


def _should_skip_source_refresh(cache_path: str, source: str) -> bool:
    """Never replace an existing source cache without explicit ``--force``."""
    if not os.path.isfile(cache_path):
        return False
    cached, info = load_json_cache(cache_path)
    if cached is None:
        logger.warning(
            "%s: existing cache is unreadable; automatic refresh is disabled. "
            "Inspect it or rerun with --force",
            source,
        )
    else:
        logger.info(
            "%s: %s - using cached %d molecules (skip)",
            source,
            info,
            len(cached),
        )
    return True


def _save_refresh(cache_path: str, result: pd.DataFrame, source: str) -> bool:
    """Atomically replace a source cache, preserving the previous nonempty file."""
    if result is None or len(result) == 0:
        logger.warning("%s: refresh produced no valid records; existing cache preserved", source)
        return False
    if os.path.isfile(cache_path):
        backup = cache_path + f".pre_refresh_{time.strftime('%Y%m%d_%H%M%S')}"
        shutil.copy2(cache_path, backup)
        logger.info("%s: previous cache backed up to %s", source, backup)
    return save_json_cache(cache_path, result)


def merge_source_records_by_mol_id(
    refreshed: pd.DataFrame,
    existing: pd.DataFrame,
    source: str,
) -> pd.DataFrame:
    """Keep refreshed source rows first, then retain old identities not returned.

    Both inputs are expected to have passed the current structure validator.
    Stable IDs are derived from the final counterion-free SMILES.
    """
    from ..generation.molecule_identity import molecule_id

    def with_identity(df: pd.DataFrame) -> pd.DataFrame:
        records: list[dict] = []
        for row in df.to_dict(orient="records") if len(df) else []:
            smiles = str(row.get("smiles") or row.get("canonical_smiles") or "").strip()
            try:
                identity = molecule_id(smiles)
            except ValueError:
                logger.warning("%s: skipping identity-invalid cached row: %s", source, smiles[:80])
                continue
            normalized = dict(row)
            normalized["smiles"] = smiles
            normalized["canonical_smiles"] = smiles
            normalized["mol_id"] = identity
            records.append(normalized)
        return pd.DataFrame(records) if records else df.iloc[0:0].copy()

    refreshed_with_id = with_identity(refreshed)
    existing_with_id = with_identity(existing)
    combined = pd.concat([refreshed_with_id, existing_with_id], ignore_index=True)
    if len(combined) == 0:
        return combined
    merged = combined.drop_duplicates(subset=["mol_id"], keep="first").reset_index(drop=True)
    retained_existing = len(merged) - len(refreshed_with_id)
    logger.info(
        "%s: stable-ID cache merge refreshed=%d existing=%d retained_existing=%d total=%d",
        source,
        len(refreshed_with_id),
        len(existing_with_id),
        retained_existing,
        len(merged),
    )
    return merged


def _merge_refreshed_with_existing_cache(
    cache_path: str,
    refreshed: pd.DataFrame,
    source: str,
    cfg,
    validation_output: str | None,
) -> pd.DataFrame:
    """Validate the old source cache and merge identities missing from refresh."""
    if not os.path.isfile(cache_path):
        return refreshed
    try:
        existing = pd.read_json(cache_path)
    except Exception as exc:
        logger.warning("%s: cannot read existing cache for stable-ID merge: %s", source, exc)
        return refreshed
    if len(existing) == 0:
        return refreshed
    existing_validated, _ = filter_dataframe_with_validator(
        existing,
        source,
        cfg,
        output_path=validation_output,
        mode="refresh_existing_cache_filter",
        append=True,
    )
    return merge_source_records_by_mol_id(refreshed, existing_validated, source)


# PubChem utilities

def _search_pubchem(query_smiles: str, max_molecules: int = 5000,
                    mw_min: float = 50, mw_max: float = 600) -> pd.DataFrame:
    import urllib.request, urllib.parse
    encoded = urllib.parse.quote(query_smiles, safe='')
    url = (f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/"
           f"fastsubstructure/smiles/{encoded}/"
           f"property/SMILES,MolecularWeight/"
            f"JSON?MaxRecords={min(max_molecules, 2000)}")
    for attempt in range(2):
        try:
            req = urllib.request.Request(url)
            req.add_header('User-Agent', 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)')
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode('utf-8'))
            break
        except Exception as e:
            if attempt == 1:
                logger.warning("PubChem query '%s' failed: %s", query_smiles[:30], e)
                return pd.DataFrame()
    props = data.get("PropertyTable", {}).get("Properties", [])
    if not props:
        return pd.DataFrame()
    rows = []
    for p in props:
        mw = p.get("MolecularWeight")
        smi = (p.get("SMILES") or "").strip()
        if not smi or mw is None:
            continue
        mw = float(mw)
        if mw < mw_min or mw > mw_max:
            continue
        rows.append({"smiles": smi, "MW": mw})
    return pd.DataFrame(rows)


def _postprocess_pubchem(df, head_id, cfg, label=""):
    """Strip counterions, filter organics, add standard fields.

    Primary/extra PubChem queries return raw SMILES that may include
    counterions (e.g. [Cl-].[NH4+]).  This normalises them to cation-only
    form so the pool dedups on actual cation identity.
    """
    from ..generation.smiles_utils import (
        classify_head_type, strip_counterions, make_chloride_salt_smiles,
        is_mono_salt, is_organic,
    )
    from ..generation.charge_normalization import is_charge_one_candidate
    rows = []
    for _, row in df.iterrows():
        smi_raw = str(row.get("smiles", ""))
        mw_raw = float(row.get("MW", 0))
        mol = Chem.MolFromSmiles(smi_raw)
        if mol is None:
            continue
        mol = Chem.RemoveHs(mol)
        if not is_organic(Chem.MolToSmiles(mol, canonical=True)):
            continue
        if mw_raw < cfg.MW_MIN or mw_raw > cfg.MW_MAX:
            continue
        canonical = Chem.MolToSmiles(mol, canonical=True)
        cation_smi = strip_counterions(canonical)
        cation_mol = Chem.MolFromSmiles(cation_smi)
        if (
            cation_mol is None
            or not is_charge_one_candidate(cation_mol)
            or not is_mono_salt(cation_smi, cfg.HEAD_SMARTS, cfg.MAX_N_PLUS)
        ):
            continue
        detected_head = classify_head_type(cation_smi, cfg.HEAD_SMARTS, mol=cation_mol)
        if detected_head is None:
            continue
        mw = Descriptors.MolWt(mol)
        rows.append({
            "smiles": cation_smi,
            "MW": mw,
            "head": detected_head,
            "source": "PubChem",
            "salt_smiles": make_chloride_salt_smiles(cation_smi),
        })
    return pd.DataFrame(rows)


def download_pubchem(
    cfg,
    force: bool = False,
    validator_audit: bool = False,
    validator_filter: bool = False,
    validation_output: str | None = None,
    validation_append: bool = False,
) -> bool:
    """Download PubChem molecules for all head types, filter, save cache.

    Returns True if cache was created/updated, False on skip/failure.
    """
    from ..generation.smiles_utils import (
        classify_head_type, strip_counterions, make_chloride_salt_smiles,
        is_mono_salt, is_organic,
    )
    from ..generation.charge_normalization import (
        formal_net_charge,
        has_preexisting_cationic_center,
        is_charge_one_candidate,
    )

    cache_path = _PUBCHEM_CACHE
    if not force and _should_skip_source_refresh(cache_path, "PubChem"):
        return False

    logger.info("PubChem: downloading ...")
    neutral_mols = {}
    for h in [4, 3, 2, 1]:
        raw = cfg.CHEMSPIDER_SEARCH_SMARTS.get(h, "")
        p = Chem.MolFromSmarts(raw)
        if p is not None:
            neutral_mols[h] = p

    parts = []
    for head_id, smarts in cfg.HEAD_SMARTS.items():
        label = cfg.HEAD_MAP[head_id]
        logger.info("  Head %d (%s) ...", head_id, label)

        # Primary
        q = cfg.HEAD_SUBSTRUCTURE_SMILES.get(head_id, "")
        if q:
            df = _search_pubchem(q, cfg.PUBCHEM_MAX_PER_HEAD, cfg.MW_MIN, cfg.MW_MAX)
            if len(df) > 0:
                df["head"] = head_id
                df = _postprocess_pubchem(df, head_id, cfg, label="primary")
                if len(df) > 0:
                    parts.append(df)
                    logger.info("    primary: %d molecules", len(df))

        # Extra
        for extra in cfg.HEAD_SUBSTRUCTURE_SMILES_EXTRA.get(head_id, []):
            df = _search_pubchem(extra, cfg.PUBCHEM_MAX_PER_HEAD, cfg.MW_MIN, cfg.MW_MAX)
            if len(df) > 0:
                df["head"] = head_id
                df = _postprocess_pubchem(df, head_id, cfg, label="extra")
                if len(df) > 0:
                    parts.append(df)
                    logger.info("    extra: %d molecules", len(df))

        # Neutral -> protonate
        for nsmi in cfg.HEAD_SUBSTRUCTURE_NEUTRAL_SMILES.get(head_id, []):
            n_df = _search_pubchem(nsmi, cfg.PUBCHEM_MAX_PER_HEAD, cfg.MW_MIN, cfg.MW_MAX)
            if len(n_df) == 0:
                continue
            cation_rows = []
            for _, row in n_df.iterrows():
                smi_raw = row.get("smiles", "")
                mol = Chem.MolFromSmiles(smi_raw)
                if mol is None:
                    continue
                mol = Chem.RemoveHs(mol)
                if formal_net_charge(mol) != 0 or has_preexisting_cationic_center(mol):
                    continue
                n_detected = None
                for h in [4, 3, 2, 1]:
                    p = neutral_mols.get(h)
                    if p is not None and mol.HasSubstructMatch(p):
                        n_detected = h
                        break
                if n_detected is None:
                    continue
                match = mol.GetSubstructMatch(neutral_mols[n_detected])
                if not match:
                    continue
                mol_rw = Chem.RWMol(mol)
                mol_rw.GetAtomWithIdx(match[0]).SetFormalCharge(1)
                try:
                    Chem.SanitizeMol(mol_rw)
                except Exception:
                    continue
                if not is_charge_one_candidate(mol_rw):
                    continue
                cation_smi = Chem.MolToSmiles(mol_rw, canonical=True)
                cation_smi = strip_counterions(cation_smi)
                cation_mol = Chem.MolFromSmiles(cation_smi)
                detected_head = (
                    classify_head_type(cation_smi, cfg.HEAD_SMARTS, mol=cation_mol)
                    if cation_mol is not None else None
                )
                if detected_head is None:
                    continue
                if not is_mono_salt(cation_smi, cfg.HEAD_SMARTS, cfg.MAX_N_PLUS):
                    continue
                mw = Descriptors.MolWt(mol_rw)
                if mw < cfg.MW_MIN or mw > cfg.MW_MAX:
                    continue
                cation_rows.append({
                    "smiles": cation_smi,
                    "MW": mw,
                    "head": detected_head,
                    "source": "PubChem",
                    "salt_smiles": make_chloride_salt_smiles(cation_smi),
                })
            if cation_rows:
                parts.append(pd.DataFrame(cation_rows))
                logger.info("    neutral: %d molecules (protonated)", len(cation_rows))

    # Shared broad query: [NH2+]=C catches all =NH2+-C cations.
    # Heads 2/3/4 all share the =NH2+-C core.  This single broad query
    # finds molecules that the head-specific queries miss, then classifies
    # each result locally via SMARTS (4 -> 3 -> 2 -> 1).
    logger.info("  Broad query [NH2+]=C (shared across heads 2/3/4) ...")
    broad_df = _search_pubchem("[NH2+]=C", cfg.PUBCHEM_MAX_PER_HEAD,
                                cfg.MW_MIN, cfg.MW_MAX)
    if len(broad_df) > 0:
        from ..generation.smiles_utils import classify_head_type
        cation_pats = {}
        for h in [4, 3, 2, 1]:
            s = cfg.HEAD_SMARTS.get(h, "")
            p = Chem.MolFromSmarts(s)
            if p is not None:
                cation_pats[h] = p
        broad_rows = []
        for _, row in broad_df.iterrows():
            smi = row.get("smiles", "")
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            mol = Chem.RemoveHs(mol)
            if not is_organic(Chem.MolToSmiles(mol, canonical=True)):
                continue
            h = classify_head_type(Chem.MolToSmiles(mol, canonical=True),
                                    cfg.HEAD_SMARTS)
            if h in (2, 3, 4):
                canonical = Chem.MolToSmiles(mol, canonical=True)
                canonical = strip_counterions(canonical)
                broad_rows.append({
                    "smiles": canonical,
                    "MW": Descriptors.MolWt(mol),
                    "head": h,
                    "source": "PubChem",
                    "salt_smiles": make_chloride_salt_smiles(canonical),
                })
        if broad_rows:
            parts.append(pd.DataFrame(broad_rows))
            logger.info("    broad: %d molecules classified (heads 2/3/4)", len(broad_rows))

    if parts:
        result = pd.concat(parts, ignore_index=True)
        if validator_filter:
            result, _ = filter_dataframe_with_validator(
                result,
                "PubChem",
                cfg,
                output_path=validation_output,
                mode="download_filter",
                append=validation_append,
            )
            result = _merge_refreshed_with_existing_cache(
                cache_path,
                result,
                "PubChem",
                cfg,
                validation_output,
            )
        elif validator_audit:
            audit_dataframe_with_validator(
                result,
                "PubChem",
                cfg,
                output_path=validation_output,
                mode="download_refresh",
                append=validation_append,
            )
        if not _save_refresh(cache_path, result, "PubChem"):
            return False
        logger.info("PubChem: saved %d molecules to cache", len(result))
        return True
    logger.warning("PubChem: no results; existing cache preserved")
    return False


# ChemSpider utilities

def _search_chemspider(query_smiles: str, api_key: str, max_mol: int = 500,
                       mw_min: float = 50, mw_max: float = 600) -> pd.DataFrame:
    import time, json, urllib.request

    base = "https://api.rsc.org/compounds/v1"
    headers = {"apikey": api_key, "Content-Type": "application/json"}

    # Element filter
    payload = json.dumps({"includeElements": ["N"]}).encode('utf-8')
    req = urllib.request.Request(f"{base}/filter/element", data=payload,
                                  headers=headers, method='POST')
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            qid = json.loads(resp.read().decode('utf-8')).get("queryId")
    except Exception as e:
        logger.warning("ChemSpider filter failed: %s", e)
        return pd.DataFrame()

    if not qid:
        return pd.DataFrame()

    # Poll status
    for _ in range(30):
        time.sleep(2)
        try:
            with urllib.request.urlopen(
                urllib.request.Request(f"{base}/filter/{qid}/status", headers=headers),
                timeout=10) as resp:
                st = json.loads(resp.read().decode('utf-8'))
            if st.get("status") in ("Complete", "Failed", "Unknown"):
                break
        except Exception:
            continue

    count = st.get("count", 0)
    if count == 0:
        return pd.DataFrame()

    # Fetch record IDs in pages (API limit: 100 per page)
    max_fetch = min(count, 5000)
    page_size = 100
    all_ids = []
    for offset in range(0, max_fetch, page_size):
        chunk = min(page_size, max_fetch - offset)
        get_url = f"{base}/filter/{qid}/results?start={offset}&count={chunk}"
        try:
            with urllib.request.urlopen(
                    urllib.request.Request(get_url, headers=headers), timeout=30) as resp:
                rec_data = json.loads(resp.read().decode('utf-8'))
            page_ids = rec_data.get("results", []) if isinstance(rec_data, dict) else rec_data
            all_ids.extend(page_ids)
        except Exception:
            continue
    rec_ids = all_ids

    if not rec_ids:
        return pd.DataFrame()

    # Batch detail fetch
    rows = []
    batch_size = 50
    for i in range(0, len(rec_ids), batch_size):
        batch = rec_ids[i:i + batch_size]
        payload = json.dumps({"recordIds": batch, "fields": ["smiles", "molecularWeight"]}).encode('utf-8')
        try:
            req = urllib.request.Request(f"{base}/records/batch", data=payload,
                                          headers=headers, method='POST')
            with urllib.request.urlopen(req, timeout=30) as resp:
                details = json.loads(resp.read().decode('utf-8'))
            for d in details.get("records", []):
                mw = d.get("molecularWeight")
                smi = (d.get("smiles") or "").strip()
                if not smi or mw is None:
                    continue
                mw = float(mw)
                if mw < mw_min or mw > mw_max:
                    continue
                rows.append({"smiles": smi, "MW": mw})
        except Exception:
            continue

    return pd.DataFrame(rows)


def _local_smarts_match(df: pd.DataFrame, head_smarts: dict, neutral_smarts: dict,
                        mw_min: float, mw_max: float):
    """Filter ChemSpider results by local SMARTS matching (cation + neutral)."""
    from ..generation.smiles_utils import (
        classify_head_type, is_mono_salt, strip_counterions,
        make_chloride_salt_smiles,
    )
    from ..generation.charge_normalization import (
        formal_net_charge,
        has_preexisting_cationic_center,
        is_charge_one_candidate,
    )

    neutral_pats = {}
    for h in [4, 3, 2, 1]:
        s = neutral_smarts.get(h, "")
        if s:
            p = Chem.MolFromSmarts(s)
            if p is not None:
                neutral_pats[h] = p

    results = []
    for _, row in df.iterrows():
        smi = str(row.get("smiles", ""))
        mw = float(row.get("MW", 0))
        if not smi or mw < mw_min or mw > mw_max:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue

        # Cationic head match first. Neutral higher-head skeletons do not
        # override a lower cationic head.
        detected_head = classify_head_type("", head_smarts, mol=mol)
        if detected_head is not None:
            cation_smi = Chem.MolToSmiles(mol, canonical=True)
            cation_smi = strip_counterions(cation_smi)
            cation_mol = Chem.MolFromSmiles(cation_smi)
            if (
                cation_mol is None
                or not is_charge_one_candidate(cation_mol)
                or not is_mono_salt(cation_smi, head_smarts, max_n_plus=1)
            ):
                continue
            results.append({
                "smiles": cation_smi, "MW": Descriptors.MolWt(mol),
                "head": detected_head, "source": "ChemSpider",
                "salt_smiles": make_chloride_salt_smiles(cation_smi),
            })
        else:
            # Neutral match -> protonate
            if formal_net_charge(mol) != 0 or has_preexisting_cationic_center(mol):
                continue
            for h in [4, 3, 2, 1]:
                p = neutral_pats.get(h)
                if p is not None and mol.HasSubstructMatch(p):
                    match = mol.GetSubstructMatch(p)
                    if match:
                        mol_rw = Chem.RWMol(mol)
                        mol_rw.GetAtomWithIdx(match[0]).SetFormalCharge(1)
                        try:
                            Chem.SanitizeMol(mol_rw)
                        except Exception:
                            continue
                        if not is_charge_one_candidate(mol_rw):
                            continue
                        cation_smi = Chem.MolToSmiles(mol_rw, canonical=True)
                        cation_smi = strip_counterions(cation_smi)
                        if not is_mono_salt(cation_smi, head_smarts, max_n_plus=1):
                            continue
                        results.append({
                            "smiles": cation_smi, "MW": Descriptors.MolWt(mol_rw),
                            "head": h, "source": "ChemSpider",
                            "salt_smiles": make_chloride_salt_smiles(cation_smi),
                        })
                    break
    return pd.DataFrame(results)


def download_chemspider(
    cfg,
    force: bool = False,
    validator_audit: bool = False,
    validator_filter: bool = False,
    validation_output: str | None = None,
    validation_append: bool = False,
) -> bool:
    """Download ChemSpider molecules, filter by SMARTS, save cache."""
    from ..generation.smiles_utils import normalize_smiles

    cache_path = _CHEMSPIDER_CACHE
    if not force and _should_skip_source_refresh(cache_path, "ChemSpider"):
        return False

    if not cfg.CHEMSPIDER_API_KEY:
        logger.info("ChemSpider: no API key - skip")
        return False

    logger.info("ChemSpider: downloading ...")
    # Use the first head's minimal SMILES as query
    q = cfg.HEAD_SUBSTRUCTURE_SMILES.get(1, "[NH4+]")
    raw_df = _search_chemspider(q, cfg.CHEMSPIDER_API_KEY,
                                 cfg.CHEMSPIDER_MAX_PER_HEAD,
                                 cfg.MW_MIN, cfg.MW_MAX)
    if len(raw_df) == 0:
        logger.warning("ChemSpider: no API results; existing cache preserved")
        return False

    result = _local_smarts_match(raw_df, cfg.HEAD_SMARTS,
                                  cfg.CHEMSPIDER_SEARCH_SMARTS,
                                  cfg.MW_MIN, cfg.MW_MAX)
    if len(result) > 0:
        # Dedup + normalize
        result["smiles_raw"] = result["smiles"]
        result["smiles"] = result["smiles_raw"].apply(normalize_smiles)
        result = result.drop_duplicates(subset=["smiles"])
    if validator_filter:
        result, _ = filter_dataframe_with_validator(
            result,
            "ChemSpider",
            cfg,
            output_path=validation_output,
            mode="download_filter",
            append=validation_append,
        )
        result = _merge_refreshed_with_existing_cache(
            cache_path,
            result,
            "ChemSpider",
            cfg,
            validation_output,
        )
    elif validator_audit:
        audit_dataframe_with_validator(
            result,
            "ChemSpider",
            cfg,
            output_path=validation_output,
            mode="download_refresh",
            append=validation_append,
        )
    if not _save_refresh(cache_path, result, "ChemSpider"):
        return False
    logger.info("ChemSpider: saved %d molecules to cache", len(result))
    return True


# Validation audit (dry-run, no network, no cache modification)

def _validation_audit_output_path(output_path: str | None) -> str:
    if output_path is None:
        output_path = str(DATA_ROOT / "integrity" / "library_validation_audit.csv")
    return str(project_path(output_path))


def _validation_audit_fieldnames() -> list[str]:
    return [
        "mode", "source", "idx", "input_smiles", "status", "rule", "reason",
        "canonical_smiles", "corrected_smiles", "mol_id", "head_type",
    ]


def _build_validation_rows(
    records: list[dict],
    source: str,
    cfg,
    mode: str,
) -> list[dict]:
    from .structure_validator import validate_candidate_smiles

    rows: list[dict] = []
    for i, row in enumerate(records):
        smiles = str(row.get("smiles", ""))
        result = validate_candidate_smiles(smiles, source=_source_key(source), cfg=cfg)
        rows.append({
            "mode": mode,
            "source": source,
            "idx": i + 1,
            "input_smiles": smiles,
            "status": result.status,
            "rule": result.rule,
            "reason": result.reason,
            "canonical_smiles": result.canonical_smiles,
            "corrected_smiles": result.corrected_smiles,
            "mol_id": result.mol_id,
            "head_type": result.head_type,
        })
    return rows


def _write_validation_audit(
    rows: list[dict],
    output_path: str | None = None,
    append: bool = False,
) -> str | None:
    import csv

    if not rows:
        return None

    resolved = _validation_audit_output_path(output_path)
    os.makedirs(os.path.dirname(resolved), exist_ok=True)
    should_append = append and os.path.isfile(resolved)
    mode = "a" if should_append else "w"

    with open(resolved, mode, newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_validation_audit_fieldnames())
        if not should_append:
            writer.writeheader()
        writer.writerows(rows)
    logger.info("Validation: wrote %d audit rows to %s", len(rows), resolved)
    return resolved


def _reset_validation_audit(output_path: str | None = None) -> str:
    import csv

    resolved = _validation_audit_output_path(output_path)
    os.makedirs(os.path.dirname(resolved), exist_ok=True)
    with open(resolved, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_validation_audit_fieldnames())
        writer.writeheader()
    logger.info("Validation: reset audit report at %s", resolved)
    return resolved


def audit_dataframe_with_validator(
    df: pd.DataFrame,
    source: str,
    cfg,
    output_path: str | None = None,
    mode: str = "download_refresh",
    append: bool = False,
) -> list[dict]:
    """Run structure validation audit on candidate rows without mutating them."""
    records = df.to_dict(orient="records") if df is not None and len(df) > 0 else []
    rows = _build_validation_rows(records, source, cfg, mode)
    _write_validation_audit(rows, output_path=output_path, append=append)
    _print_validation_summary(rows)
    return rows


def _validated_smiles_for_output(row: dict, validation_row: dict) -> str | None:
    status = validation_row.get("status", "")
    if status not in {"accepted", "repaired"}:
        return None
    corrected = str(validation_row.get("corrected_smiles") or "").strip()
    canonical = str(validation_row.get("canonical_smiles") or "").strip()
    original = str(row.get("smiles", "")).strip()
    return corrected or canonical or original or None


def filter_dataframe_with_validator(
    df: pd.DataFrame,
    source: str,
    cfg,
    output_path: str | None = None,
    mode: str = "download_filter",
    append: bool = False,
) -> tuple[pd.DataFrame, list[dict]]:
    """Apply structure validation as an opt-in source filter.

    Accepted rows are kept. Repaired rows are kept with their SMILES replaced
    by the deterministic corrected/canonical SMILES. Rejected rows are removed.
    The input DataFrame is not mutated.
    """
    from rdkit.Chem import Descriptors

    from ..generation.molecule_identity import molecule_id
    from ..generation.smiles_utils import make_chloride_salt_smiles

    records = df.to_dict(orient="records") if df is not None and len(df) > 0 else []
    audit_rows = _build_validation_rows(records, source, cfg, mode)
    _write_validation_audit(audit_rows, output_path=output_path, append=append)
    _print_validation_summary(audit_rows)

    kept: list[dict] = []
    rejected = 0
    repaired = 0
    for row, audit_row in zip(records, audit_rows):
        new_smiles = _validated_smiles_for_output(row, audit_row)
        if not new_smiles:
            rejected += 1
            continue
        new_row = dict(row)
        if new_smiles != str(row.get("smiles", "")).strip():
            repaired += 1
        new_row["smiles"] = new_smiles
        new_row["canonical_smiles"] = new_smiles
        head_type = audit_row.get("head_type")
        if head_type:
            new_row["head"] = int(head_type)
        mol = Chem.MolFromSmiles(new_smiles)
        if mol is not None:
            new_row["MW"] = Descriptors.MolWt(mol)
        new_row["mol_id"] = audit_row.get("mol_id") or molecule_id(new_smiles)
        new_row["salt_smiles"] = make_chloride_salt_smiles(new_smiles)
        kept.append(new_row)

    result = pd.DataFrame(kept, columns=list(df.columns) if len(kept) == 0 else None)
    duplicate_identity = 0
    if len(result) > 0:
        # The validator has already canonicalized accepted/repaired structures and
        # assigned a stable identity. Keep one deterministic first occurrence per
        # final molecular identity rather than relying on source SMILES text.
        before_dedup = len(result)
        result = result.drop_duplicates(subset=["mol_id"], keep="first").reset_index(drop=True)
        duplicate_identity = before_dedup - len(result)
    logger.info(
        "Validation filter: %s kept=%d repaired=%d rejected=%d duplicate_identity=%d",
        source,
        len(result),
        repaired,
        rejected,
        duplicate_identity,
    )
    return result, audit_rows


def validate_existing_cache(
    cfg,
    validate_limit: int = 200,
    output_path: str | None = None,
    cache_dir: str | None = None,
) -> list[dict]:
    """Audit-only: validate existing cached molecules with structure_validator.

    Reads pubchem_filtered.json and chemspider_filtered.json from their
    configured paths, samples up to *validate_limit* rows per source
    (0 = all), and runs :func:`validate_candidate_smiles` on each.
    Results are written to a CSV and a concise plain-ASCII summary is
    printed.  No network calls, no cache modifications, no xTB/Multiwfn.

    Args:
        cfg: Config instance.
        validate_limit: max rows per source (0 = all).
        output_path: audit CSV path; defaults to
            ``data/integrity/library_validation_audit.csv``.
        cache_dir: optional override for the data directory containing
            ``pubchem_filtered.json`` and ``chemspider_filtered.json``
            (for testing).
    """
    if cache_dir is None:
        cache_defs = [
            ("PubChem", str(source_cache_path("pubchem_filtered.json"))),
            ("ChemSpider", str(source_cache_path("chemspider_filtered.json"))),
        ]
    else:
        cache_dir = str(project_path(cache_dir))
        cache_defs = [
            ("PubChem", os.path.join(cache_dir, "pubchem_filtered.json")),
            ("ChemSpider", os.path.join(cache_dir, "chemspider_filtered.json")),
        ]

    all_results: list[dict] = []

    for source, cache_path in cache_defs:
        if not os.path.isfile(cache_path):
            logger.info("Validation: %s cache not found at %s -- skipping", source, cache_path)
            continue
        try:
            with open(cache_path, "r", encoding="utf-8") as fh:
                records = json.load(fh)
        except Exception as exc:
            logger.warning("Validation: failed to read %s cache: %s", source, exc)
            continue
        if not records:
            logger.info("Validation: %s cache is empty -- skipping", source)
            continue

        limit = validate_limit if validate_limit > 0 else len(records)
        sample = records[:limit]
        logger.info("Validation: auditing %d / %d %s cached molecules",
                     len(sample), len(records), source)

        all_results.extend(_build_validation_rows(sample, source, cfg, "existing_cache"))

    if not all_results:
        _print_validation_summary(all_results)
        return all_results

    _write_validation_audit(all_results, output_path=output_path, append=False)
    _print_validation_summary(all_results)
    return all_results


def _source_key(source: str) -> str:
    return {"PubChem": "pubchem", "ChemSpider": "chemspider"}.get(source, source.lower())


def _print_validation_summary(results: list[dict]) -> None:
    from collections import Counter
    if not results:
        print("Validation: no results to summarize")
        return

    status_counts: Counter = Counter(r["status"] for r in results)
    rule_counts: Counter = Counter(r["rule"] for r in results)
    source_counts: Counter = Counter(r["source"] for r in results)
    total = len(results)

    print(f"\n{'=' * 60}")
    print(f"  Library Validation Audit Summary")
    print(f"{'=' * 60}")
    print(f"  Total audited : {total}")
    print()
    print(f"  By source:")
    for src in sorted(source_counts):
        cnt = source_counts[src]
        print(f"    {src:16s}: {cnt:6d}  ({100.0 * cnt / total:5.1f}%)")
    print()
    print(f"  By status:")
    for status in sorted(status_counts):
        cnt = status_counts[status]
        print(f"    {status:12s}: {cnt:6d}  ({100.0 * cnt / total:5.1f}%)")
    print()
    max_rule = max((len(r) for r in rule_counts), default=30)
    print(f"  By rule:")
    for rule in sorted(rule_counts):
        cnt = rule_counts[rule]
        print(f"    {rule:{max_rule}s}: {cnt:6d}  ({100.0 * cnt / total:5.1f}%)")
    print(f"{'=' * 60}\n")


# Main

def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    import argparse
    parser = argparse.ArgumentParser(description="PubChem / ChemSpider download")
    parser.add_argument("--pubchem", action="store_true")
    parser.add_argument("--chemspider", action="store_true")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Manually refresh and replace existing source caches",
    )
    parser.add_argument("--validate-existing", action="store_true",
                        help="Audit-only: validate existing cached molecules (no network)")
    parser.add_argument("--validate-limit", type=int, default=200,
                        help="Max molecules to audit per source (0=all, default 200)")
    parser.add_argument("--validate-output", type=str, default=None,
                        help="Audit CSV path (default: data/integrity/library_validation_audit.csv)")
    parser.add_argument("--validator-audit", action="store_true",
                        help="When a source cache is created/refreshed, audit rows before saving")
    parser.add_argument("--validator-filter", action="store_true",
                        help="When a source cache is created/refreshed, apply validator repairs/rejections")
    args = parser.parse_args()

    # Import Config from parent package
    sys.path.insert(0, str(PROJECT_ROOT))
    from pool_bo.config import Config
    cfg = Config()

    if args.validate_existing:
        validate_existing_cache(cfg, validate_limit=args.validate_limit,
                                output_path=args.validate_output)
        return

    # Default: both
    do_pc = args.pubchem or not (args.pubchem or args.chemspider)
    do_cs = args.chemspider or not (args.pubchem or args.chemspider)

    validator_audit = args.validator_audit or args.validator_filter
    validation_append = False
    if validator_audit:
        _reset_validation_audit(args.validate_output)
        validation_append = True
    if do_pc:
        saved = download_pubchem(
            cfg,
            force=args.force,
            validator_audit=validator_audit,
            validator_filter=args.validator_filter,
            validation_output=args.validate_output,
            validation_append=validation_append,
        )
        if validator_audit and saved:
            validation_append = True
    if do_cs:
        download_chemspider(
            cfg,
            force=args.force,
            validator_audit=validator_audit,
            validator_filter=args.validator_filter,
            validation_output=args.validate_output,
            validation_append=validation_append,
        )


if __name__ == "__main__":
    main()
