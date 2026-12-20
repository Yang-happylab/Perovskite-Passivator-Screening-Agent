# -*- coding: utf-8 -*-
"""
Virtual library construction: PubChem + ChemSpider search + fragment recombination.

Builds a pool of real, synthesizable molecules for pool-based BO.
"""

import csv
import json
import logging
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

from ..config import Config
from ..paths import (
    DATA_ROOT,
    PROJECT_ROOT,
    virtual_library_path,
    source_cache_path,
    training_data_path,
)
from ..core.cache import load_json_cache, save_json_cache
from .smiles_utils import (
    normalize_smiles, classify_head_type, validate_molecule,
    is_mono_salt, make_chloride_salt_smiles, strip_counterions,
    is_organic, parse_smiles_quiet,
)
from .molecule_identity import canonical_identity_smiles, molecule_id
from .charge_normalization import (
    formal_net_charge,
    has_preexisting_cationic_center,
    is_charge_one_candidate,
)

logger = logging.getLogger(__name__)


_FINAL_LIBRARY_VALIDATION_FIELDS = [
    "mode", "source", "idx", "input_smiles", "status", "rule", "reason",
    "canonical_smiles", "corrected_smiles", "mol_id", "head_type",
]

_EXPERIMENTAL_OVERLAP_FIELDS = [
    "mol_id", "canonical_smiles", "source", "head_type", "reason",
]

_FINAL_VALIDATION_CFG: Config | None = None


def _load_experimental_molecule_ids(cfg: Config) -> set[str]:
    """Load stable identities from the experimental calibration table."""
    csv_path = training_data_path() if cfg.CSV_PATH == "data/inputs/training_data.csv" else PROJECT_ROOT / str(cfg.CSV_PATH)
    if not csv_path.is_file():
        logger.warning("Experimental training table not found: %s", csv_path)
        return set()
    try:
        try:
            training_df = pd.read_csv(csv_path, encoding="utf-8-sig")
        except Exception:
            training_df = pd.read_excel(csv_path)
    except Exception as exc:
        logger.warning("Failed reading experimental training table %s: %s", csv_path, exc)
        return set()
    if "smiles" not in training_df.columns:
        logger.warning("Experimental training table has no smiles column: %s", csv_path)
        return set()

    identities: set[str] = set()
    for smiles in training_df["smiles"].dropna().astype(str):
        try:
            identities.add(molecule_id(smiles))
        except ValueError:
            logger.warning("Skipping identity-invalid experimental SMILES: %s", smiles[:80])
    logger.info("Experimental identity set: %d molecules", len(identities))
    return identities


def _load_permanent_exclusion_ids() -> set[str]:
    """Load mol_id-keyed exclusions written by the maintained repair flow."""
    path = DATA_ROOT / "integrity" / "excluded_molecules.csv"
    if not path.is_file():
        return set()
    try:
        excluded = pd.read_csv(path, encoding="utf-8-sig")
    except Exception as exc:
        logger.warning("Failed to load permanent exclusions %s: %s", path, exc)
        return set()

    return {
        str(value).strip()
        for value in excluded.get("mol_id", pd.Series(dtype=str)).dropna()
        if str(value).strip()
    }


def _exclude_experimental_overlaps(
    df: pd.DataFrame,
    experimental_ids: set[str],
) -> tuple[pd.DataFrame, list[dict]]:
    """Remove virtual-pool candidates whose stable ID belongs to experiment."""
    if len(df) == 0 or not experimental_ids:
        return df, []
    result = df.copy()
    if "mol_id" not in result.columns:
        result["mol_id"] = result["canonical_smiles"].apply(molecule_id)
    overlap = result[result["mol_id"].isin(experimental_ids)]
    audit_rows = [
        {
            "mol_id": row["mol_id"],
            "canonical_smiles": row.get("canonical_smiles", ""),
            "source": row.get("source", "unknown"),
            "head_type": row.get("head_type", ""),
            "reason": "experimental_identity_has_highest_priority",
        }
        for row in overlap.to_dict(orient="records")
    ]
    if audit_rows:
        logger.info("Experimental-priority dedup: removed %d virtual candidates", len(audit_rows))
    return result[~result["mol_id"].isin(experimental_ids)].copy(), audit_rows


def _write_experimental_overlap_audit(rows: list[dict], audit_path: str) -> None:
    os.makedirs(os.path.dirname(audit_path), exist_ok=True)
    with open(audit_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_EXPERIMENTAL_OVERLAP_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _validate_final_structure_record(
    item: tuple[int, dict],
    cfg: Config,
) -> tuple[dict | None, dict]:
    """Validate one candidate and return persistence plus audit projections."""
    from .structure_validator import validate_candidate_smiles

    idx, row = item
    source = str(row.get("source", "unknown"))
    input_smiles = str(
        row.get("canonical_smiles") or row.get("smiles") or ""
    ).strip()
    validation = validate_candidate_smiles(input_smiles, source=source, cfg=cfg)
    final_canonical = ""
    if validation.status in {"accepted", "repaired"}:
        final_smiles = str(
            validation.corrected_smiles or validation.canonical_smiles
        ).strip()
        normalized = normalize_smiles(final_smiles) or ""
        final_canonical = canonical_identity_smiles(normalized) if normalized else ""
        if not final_canonical:
            validation.status = "rejected"
            validation.rule = "validator_output_invalid"
            validation.reason = "Validator produced an invalid final SMILES"
            validation.mol_id = ""
            validation.head_type = 0
        elif not validate_molecule(final_canonical, cfg.MW_MIN, cfg.MW_MAX):
            validation.status = "rejected"
            validation.rule = "outside_mw_range"
            validation.reason = (
                f"Outside configured molecular-weight range "
                f"[{cfg.MW_MIN}, {cfg.MW_MAX}]"
            )
            validation.mol_id = ""
            validation.head_type = 0

    audit_row = {
        "mode": "final_library",
        "source": source,
        "idx": idx,
        "input_smiles": input_smiles,
        "status": validation.status,
        "rule": validation.rule,
        "reason": validation.reason,
        "canonical_smiles": validation.canonical_smiles,
        "corrected_smiles": validation.corrected_smiles,
        "mol_id": validation.mol_id,
        "head_type": validation.head_type,
    }
    if validation.status not in {"accepted", "repaired"}:
        return None, audit_row

    new_row = dict(row)
    new_row["smiles"] = final_canonical
    new_row["canonical_smiles"] = final_canonical
    new_row["mol_id"] = molecule_id(final_canonical)
    new_row["head_type"] = int(validation.head_type)
    new_row["salt_smiles"] = make_chloride_salt_smiles(final_canonical)
    return new_row, audit_row


def _initialize_final_validation_worker(cfg: Config) -> None:
    global _FINAL_VALIDATION_CFG
    _FINAL_VALIDATION_CFG = cfg


def _validate_final_structure_record_process(
    item: tuple[int, dict],
) -> tuple[dict | None, dict]:
    if _FINAL_VALIDATION_CFG is None:
        raise RuntimeError("Final structure validation worker was not initialized")
    return _validate_final_structure_record(item, _FINAL_VALIDATION_CFG)


def _apply_final_structure_validation(
    df: pd.DataFrame,
    cfg: Config,
    audit_path: str | None = None,
) -> tuple[pd.DataFrame, list[dict]]:
    """Validate every final-library candidate with the shared structure gate.

    Large cohorts reuse the full-scan pattern: independent records run in a
    bounded process pool and results merge in input order.  Cached generated
    and source records therefore retain the same deterministic repair and
    rejection policy as the serial reference path.
    """
    records = df.to_dict(orient="records") if len(df) else []
    items = list(enumerate(records))
    requested_workers = int(
        getattr(cfg, "FINAL_STRUCTURE_VALIDATION_WORKERS", 12)
    )
    workers = max(
        1,
        min(requested_workers, os.cpu_count() or 1, len(items) or 1),
    )
    min_batch = int(
        getattr(cfg, "FINAL_STRUCTURE_VALIDATION_PARALLEL_MIN_BATCH", 256)
    )
    started = time.perf_counter()
    if len(items) >= min_batch and workers > 1:
        chunksize = max(1, len(items) // (workers * 8))
        logger.info(
            "Final structure validation process pool: molecules=%d workers=%d chunksize=%d",
            len(items), workers, chunksize,
        )
        try:
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_initialize_final_validation_worker,
                initargs=(cfg,),
            ) as executor:
                results = list(executor.map(
                    _validate_final_structure_record_process,
                    items,
                    chunksize=chunksize,
                ))
        except Exception as exc:
            logger.warning(
                "Final structure validation process pool failed (%s); using serial fallback",
                exc,
            )
            results = [_validate_final_structure_record(item, cfg) for item in items]
    else:
        results = [_validate_final_structure_record(item, cfg) for item in items]

    kept = [row for row, _audit in results if row is not None]
    audit_rows = [audit for _row, audit in results]
    repaired = sum(row["status"] == "repaired" for row in audit_rows)
    rejected = sum(row["status"] == "rejected" for row in audit_rows)

    if audit_path:
        os.makedirs(os.path.dirname(audit_path), exist_ok=True)
        with open(audit_path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=_FINAL_LIBRARY_VALIDATION_FIELDS)
            writer.writeheader()
            writer.writerows(audit_rows)

    result = pd.DataFrame(kept) if kept else df.iloc[0:0].copy()
    logger.info(
        "Final structure validation: kept=%d repaired=%d rejected=%d elapsed=%.1fs%s",
        len(result),
        repaired,
        rejected,
        time.perf_counter() - started,
        f" audit={audit_path}" if audit_path else "",
    )
    return result, audit_rows


def _write_final_structure_validation_summary(
    audit_rows: list[dict],
    summary_path: str,
) -> None:
    """Write an actionable aggregate beside a detailed validation audit."""
    status_counts = Counter(str(row.get("status", "unknown")) for row in audit_rows)
    rejected_rule_counts = Counter(
        str(row.get("rule", "unknown"))
        for row in audit_rows
        if row.get("status") == "rejected"
    )
    source_status_counts = Counter(
        (str(row.get("source", "unknown")), str(row.get("status", "unknown")))
        for row in audit_rows
    )
    payload = {
        "schema_version": "candidate_structure_validation_summary_v1",
        "input_rows": len(audit_rows),
        "status_counts": dict(sorted(status_counts.items())),
        "rejected_rule_counts": dict(sorted(rejected_rule_counts.items())),
        "source_status_counts": [
            {"source": source, "status": status, "count": count}
            for (source, status), count in sorted(source_status_counts.items())
        ],
    }
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def _inchi_key_or_none(smiles: str) -> str | None:
    mol = parse_smiles_quiet(smiles)
    return Chem.MolToInchiKey(mol) if mol is not None else None


def _pubchem_cache_path():
    return str(source_cache_path("pubchem_filtered.json"))


def _chemspider_cache_path():
    return str(source_cache_path("chemspider_filtered.json"))


def search_pubchem_by_substructure(smarts: str, max_molecules: int = 5000,
                                    mw_min: float = 50, mw_max: float = 600,
                                    query_smiles: str = ""
                                    ) -> pd.DataFrame:
    """Search PubChem via PUG REST fastsubstructure, with local JSON cache."""
    import urllib.request
    import urllib.parse
    import json
    import os as _os

    results = []
    if not query_smiles:
        logger.warning("No query SMILES for PubChem search")
        return pd.DataFrame()

    encoded = urllib.parse.quote(query_smiles, safe='')
    fetch_count = min(max_molecules, 2000)

    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/"
        f"fastsubstructure/smiles/{encoded}/"
        f"property/SMILES,MolecularWeight/"
        f"JSON?MaxRecords={fetch_count}"
    )

    for attempt in range(2):
        try:
            req = urllib.request.Request(url)
            req.add_header('User-Agent', 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)')
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode('utf-8'))
            break
        except Exception as e:
            if attempt == 0:
                continue
            else:
                logger.warning("PubChem search failed for %s: %s", query_smiles, e)
                return pd.DataFrame()

    props = data.get('PropertyTable', {}).get('Properties', [])
    if not props:
        logger.warning("No molecules found from PubChem for: %s", query_smiles)
        return pd.DataFrame()

    for p in props:
        cid = p.get('CID')
        smi_raw = p.get('SMILES', '')
        mol = parse_smiles_quiet(smi_raw)
        if mol is None:
            continue
        mol = Chem.RemoveHs(mol)
        mw = Descriptors.MolWt(mol)
        if mw < mw_min or mw > mw_max:
            continue
        canonical = Chem.MolToSmiles(mol, canonical=True)
        if not _is_allowed_counterion(canonical):
            continue  # reject non-(Cl⁻/Br⁻/I⁻) counterions
        cation_smiles = strip_counterions(canonical)
        results.append({
            "smiles": cation_smiles,
            "CID": cid,
            "MW": mw,
            "source": "PubChem",
            "salt_smiles": make_chloride_salt_smiles(cation_smiles),
        })
        if len(results) >= max_molecules:
            break

    df = pd.DataFrame(results) if results else pd.DataFrame()
    logger.info("PubChem search for '%s': found %d molecules", query_smiles, len(df))
    return df


def search_chemspider_by_substructure(smiles_query: str, max_molecules: int = 500,
                                       mw_min: float = 50, mw_max: float = 600,
                                       api_key: str = "",
                                       head_smarts: dict = None
                                       ) -> pd.DataFrame:
    """Search ChemSpider via RSC API element filter + local cation-first matching.

    ChemSpider returns mostly neutral free bases.  We first try cation SMARTS
    (HEAD_SMARTS from config) to find already-protonated molecules; if that
    fails, we fall back to neutral SMARTS (CHEMSPIDER_SEARCH_SMARTS) and
    protonate the matched N by setting formal charge +1.  All results are
    normalised to cation form and deduplicated on that basis.
    """
    import urllib.request
    import json
    import time

    if not api_key:
        logger.warning("ChemSpider API key not set — skipping ChemSpider search")
        return pd.DataFrame()

    base_url = "https://api.rsc.org/compounds/v1"
    headers = {"apikey": api_key, "Content-Type": "application/json"}

    # Pre-compile neutral SMARTS. Cationic classification uses the shared
    # charge-aware classifier below.
    from ..config import Config
    _cfg = Config()
    neutral_smarts_raw = _cfg.CHEMSPIDER_SEARCH_SMARTS
    if head_smarts is not None:
        neutral_smarts_raw = head_smarts  # override

    neutral_smarts_mols = {}
    for h in [4, 3, 2, 1]:
        ns = neutral_smarts_raw.get(h, "")
        p2 = Chem.MolFromSmarts(ns)
        if p2 is not None:
            neutral_smarts_mols[h] = p2

    # ── Step 1: Submit element filter (N-containing) ─────────────────
    ...
    try:
        filter_data = json.dumps({
            "includeElements": ["N"],
            "options": {"Complexity": "any", "Isotopic": "any"}
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/filter/element", data=filter_data, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=30) as resp:
            filter_resp = json.loads(resp.read().decode("utf-8"))
        query_id = filter_resp.get("queryId", "")
    except Exception as e:
        logger.warning("ChemSpider element filter failed: %s", e)
        return pd.DataFrame()

    if not query_id:
        logger.warning("ChemSpider element filter returned no queryId")
        return pd.DataFrame()

    # ── Step 2: Poll status until complete ──────────────────────────
    for _ in range(30):
        time.sleep(2)
        try:
            req = urllib.request.Request(
                f"{base_url}/filter/{query_id}/status",
                headers={"apikey": api_key})
            with urllib.request.urlopen(req, timeout=15) as resp:
                status_resp = json.loads(resp.read().decode("utf-8"))
            status = status_resp.get("status", "")
            cnt = status_resp.get("count", 0)
            logger.info("ChemSpider filter status: %s (count=%d)", status, cnt)
            if status == "Complete":
                break
            elif status in ("Failed", "Suspended", "Unknown", "Not Found"):
                logger.warning("ChemSpider filter failed: status=%s", status)
                return pd.DataFrame()
        except Exception as e:
            logger.debug("ChemSpider status poll: %s", e)
    else:
        logger.warning("ChemSpider filter timed out")
        return pd.DataFrame()

    # ── Step 3: Fetch results (record IDs) ──────────────────────────
    all_record_ids = []
    start = 0
    batch_count = 500
    max_fetch = max_molecules * 4  # fetch 4x since many won't pass SMARTS
    while len(all_record_ids) < max_fetch:
        try:
            req = urllib.request.Request(
                f"{base_url}/filter/{query_id}/results?start={start}&count={batch_count}",
                headers={"apikey": api_key})
            with urllib.request.urlopen(req, timeout=30) as resp:
                result_resp = json.loads(resp.read().decode("utf-8"))
            record_ids = result_resp.get("results", [])
            if not record_ids:
                break
            all_record_ids.extend(record_ids)
            start += len(record_ids)
            time.sleep(0.3)
        except Exception as e:
            logger.warning("ChemSpider results fetch error: %s", e)
            break

    if not all_record_ids:
        logger.warning("No matching ChemSpider compounds")
        return pd.DataFrame()

    logger.info("ChemSpider: %d record IDs fetched", len(all_record_ids))
    all_record_ids = all_record_ids[:max_fetch]

    # ── Step 4: Batch fetch details + local SMARTS matching ─────────
    results = []
    detail_batch_size = 100
    seen_smiles = set()
    debug_logged = False
    mw_skip_count = 0
    parse_fail_count = 0
    smarts_skip_count = 0
    protonation_fail = 0

    for i in range(0, len(all_record_ids), detail_batch_size):
        if len(results) >= max_molecules:
            break
        batch = all_record_ids[i:i + detail_batch_size]
        try:
            detail_data = json.dumps({
                "recordIds": batch,
                "fields": ["SMILES", "MolecularWeight"]
            }).encode("utf-8")
            req = urllib.request.Request(
                f"{base_url}/records/batch",
                data=detail_data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=60) as resp:
                detail_resp = json.loads(resp.read().decode("utf-8"))

            if not debug_logged and detail_resp.get("records"):
                first_rec = detail_resp["records"][0]
                logger.info("ChemSpider sample record keys: %s", list(first_rec.keys()))
                logger.info("ChemSpider sample SMILES: %s, MW: %s",
                           first_rec.get("SMILES", first_rec.get("smiles", "N/A")),
                           first_rec.get("MolecularWeight", first_rec.get("molecularWeight", "N/A")))
                debug_logged = True

            for rec in detail_resp.get("records", []):
                smi_raw = rec.get("SMILES", rec.get("smiles", ""))
                mw_raw = rec.get("MolecularWeight", rec.get("molecularWeight", 0))
                try:
                    mw_val = float(mw_raw)
                except (ValueError, TypeError):
                    mw_val = 0.0
                if not smi_raw or mw_val < mw_min or mw_val > mw_max:
                    mw_skip_count += 1
                    continue

                mol = parse_smiles_quiet(smi_raw)
                if mol is None:
                    parse_fail_count += 1
                    continue
                mol = Chem.RemoveHs(mol)

                # ── Cation-first matching (4→3→2→1) ─────────────────
                detected_head = classify_head_type("", _cfg.HEAD_SMARTS, mol=mol)
                neutral_match = detected_head is None
                if detected_head is None:
                    for hid in [4, 3, 2, 1]:
                        pat = neutral_smarts_mols.get(hid)
                        if pat is not None and mol.HasSubstructMatch(pat):
                            detected_head = hid
                            neutral_match = True
                            break
                if detected_head is None:
                    smarts_skip_count += 1
                    continue

                # ── Protonate if found via neutral SMARTS ───────────
                if neutral_match:
                    if formal_net_charge(mol) != 0 or has_preexisting_cationic_center(mol):
                        continue
                    pat = neutral_smarts_mols.get(detected_head)
                    match = mol.GetSubstructMatch(pat)
                    if not match:
                        continue
                    mol_rw = Chem.RWMol(mol)
                    n_atom = mol_rw.GetAtomWithIdx(match[0])
                    n_atom.SetFormalCharge(1)
                    try:
                        Chem.SanitizeMol(mol_rw)
                    except Exception:
                        protonation_fail += 1
                        continue
                    if not is_charge_one_candidate(mol_rw):
                        protonation_fail += 1
                        continue
                    canonical_full = Chem.MolToSmiles(mol_rw, canonical=True)
                    if not is_mono_salt(
                        canonical_full, _cfg.HEAD_SMARTS, _cfg.MAX_N_PLUS
                    ):
                        protonation_fail += 1
                        continue
                else:
                    canonical_full = Chem.MolToSmiles(mol, canonical=True)

                # ── Counterion filter + dedup on cation form ─────────
                if not _is_allowed_counterion(canonical_full):
                    continue
                cation_smiles = strip_counterions(canonical_full)
                if cation_smiles in seen_smiles:
                    continue
                seen_smiles.add(cation_smiles)
                results.append({
                    "smiles": cation_smiles,
                    "MW": mw_val,
                    "head": detected_head,
                    "source": "ChemSpider",
                    "salt_smiles": make_chloride_salt_smiles(cation_smiles),
                })
                if len(results) >= max_molecules:
                    break
        except Exception as e:
            logger.debug("ChemSpider batch detail %d: %s", i, e)
            continue
        time.sleep(0.5)

    df = pd.DataFrame(results) if results else pd.DataFrame()
    logger.info("ChemSpider search: found %d molecules (MW skip %d, parse fail %d, "
               "SMARTS skip %d, protonation fail %d)",
               len(df), mw_skip_count, parse_fail_count,
               smarts_skip_count, protonation_fail)
    return df


def build_fragment_library(cfg: Config) -> pd.DataFrame:
    """Build a diverse library by attaching R-groups to head core templates.

    Each head type has exactly one substitution site ([*] dummy atom).
    Optional CH₂ spacers (0/1/2) are inserted between the head and R-group
    to increase MW and create more realistic bridge structures.

    Head 4 (biguanidinium) uses two templates to cover both protonation sites.
    """
    molecules = []
    spacers = getattr(cfg, 'FRAGMENT_SPACER_LENGTHS', [0])
    spacer_smiles = {0: "", 1: "C", 2: "CC", 3: "CCC"}

    # Collect templates per head (including extra resonance forms)
    templates = {}
    for head_id in [1, 2, 3, 4]:
        core = cfg.HEAD_CORE_TEMPLATES.get(head_id, "")
        temps = [core] if core and '[*]' in core else []
        for extra in cfg.HEAD_CORE_TEMPLATES_EXTRA.get(head_id, []):
            if extra and '[*]' in extra:
                temps.append(extra)
        templates[head_id] = temps

    # Generic R-groups (all heads)
    seen_r = set()
    generic_r = []
    for category, r_list in cfg.R_GROUPS.items():
        for r_smiles in r_list:
            if r_smiles not in seen_r:
                seen_r.add(r_smiles)
                generic_r.append(r_smiles)

    # Head3-specific R-groups (broader than head4 — allows COOH/SO3H/phenolic OH)
    guanidine_r = []
    if hasattr(cfg, 'R_GROUPS_GUANIDINIUM'):
        for category, r_list in cfg.R_GROUPS_GUANIDINIUM.items():
            for r_smiles in r_list:
                if r_smiles not in seen_r:
                    seen_r.add(r_smiles)
                    guanidine_r.append(r_smiles)
        if guanidine_r:
            logger.info("Fragment guanidine-specific R-groups: %d", len(guanidine_r))

    # Head4-specific R-groups (avoids proton transfer groups — COOH/SO3H/OH)
    biguanide_r = []
    if hasattr(cfg, 'R_GROUPS_BIGUANIDE'):
        for category, r_list in cfg.R_GROUPS_BIGUANIDE.items():
            for r_smiles in r_list:
                if r_smiles not in seen_r:
                    seen_r.add(r_smiles)
                    biguanide_r.append(r_smiles)
        if biguanide_r:
            logger.info("Fragment biguanide-specific R-groups: %d", len(biguanide_r))

    def _attach(r_pool, head_id):
        for r_smiles in r_pool:
            for core in templates[head_id]:
                for sp in spacers:
                    bridge = spacer_smiles.get(sp, "")
                    core_with_spacer = core.replace("[*]", f"[*]{bridge}" if bridge else "[*]")
                    mol_smiles = core_with_spacer.replace("[*]", r_smiles)
                    src_tag = f"generated_fragment"
                    molecules.append({
                        "smiles": mol_smiles,
                        "head": head_id,
                        "source": src_tag,
                    })

    # Heads 1-2: generic R-groups only
    for head_id in [1, 2]:
        _attach(generic_r, head_id)

    # Head 3: generic + guanidine-specific (additive)
    _attach(generic_r + guanidine_r, 3)

    # Head 4: generic + biguanide-specific (additive)
    _attach(generic_r + biguanide_r, 4)

    logger.info("Raw generated: %d molecules before validation", len(molecules))

    # Validate: canonicalize, head-type verify, mono-salt, MW, dedup
    valid = []
    for mol_info in molecules:
        canonical = normalize_smiles(mol_info["smiles"])
        if canonical is None:
            continue
        mol = parse_smiles_quiet(canonical)
        if mol is None:
            continue
        mol = Chem.RemoveHs(mol)
        mw = Descriptors.MolWt(mol)
        mw_min = cfg.MW_MIN if cfg is not None else 50
        mw_max = cfg.MW_MAX if cfg is not None else 600
        if mw < mw_min or mw > mw_max:
            continue

        detected_head = classify_head_type(canonical, cfg.HEAD_SMARTS)
        if detected_head is None or detected_head != mol_info["head"]:
            continue

        if not is_mono_salt(canonical, cfg.HEAD_SMARTS, cfg.MAX_N_PLUS):
            continue

        mol_info["smiles"] = canonical
        mol_info["head"] = detected_head
        mol_info["MW"] = mw
        mol_info["salt_smiles"] = make_chloride_salt_smiles(canonical)
        valid.append(mol_info)

    df = pd.DataFrame(valid) if valid else pd.DataFrame()
    if len(df) > 0:
        df = df.drop_duplicates(subset=["smiles"])

    # Cap per head type (supports int or Dict[int,int])
    if len(df) > 0:
        capped = []
        max_per_head = cfg.GENERATED_MAX_PER_HEAD
        for h in [1, 2, 3, 4]:
            h_df = df[df["head"] == h]
            limit = max_per_head.get(h, max_per_head) if isinstance(max_per_head, dict) else max_per_head
            if len(h_df) > limit:
                h_df = h_df.sample(limit, random_state=cfg.RANDOM_STATE)
            capped.append(h_df)
        df = pd.concat(capped, ignore_index=True)

    logger.info("Fragment library: %d valid molecules", len(df))
    for h in [1, 2, 3, 4]:
        n = (df["head"] == h).sum() if len(df) > 0 else 0
        logger.info("  Head %d: %d molecules", h, n)
    return df


def load_existing_molecules(csv_path: str, cfg: Config) -> pd.DataFrame:
    """Load existing molecules from CSV (with .xlsx fallback)."""
    try:
        df = pd.read_csv(csv_path, encoding=cfg.CSV_ENCODING)
    except (UnicodeDecodeError, pd.errors.ParserError):
        logger.info("CSV parse failed, trying Excel format...")
        df = pd.read_excel(csv_path, engine="openpyxl")
    logger.info("Loaded %d molecules from %s", len(df), csv_path)

    # Normalize SMILES
    df["canonical_smiles"] = df[cfg.SMILES_COL].apply(normalize_smiles)
    # Remove invalid SMILES
    df = df.dropna(subset=["canonical_smiles"])

    # Classify head type if not already present
    if cfg.HEAD_COL in df.columns:
        df["head_type"] = df[cfg.HEAD_COL]
    else:
        df["head_type"] = df["canonical_smiles"].apply(
            lambda s: classify_head_type(s, cfg.HEAD_SMARTS))

    # Add source
    df["source"] = "existing"

    logger.info("After normalization: %d valid molecules", len(df))
    for h in [1, 2, 3, 4]:
        n = (df["head_type"] == h).sum()
        logger.info("  Head %d (%s): %d", h, cfg.HEAD_MAP.get(h, "?"), n)

    return df


# ── Counterion filtering ────────────────────────────────────────────────────
# Two complementary checks share a common disallowed-counterion detector:
#   _has_disallowed_counterion: substring match (loose, catches sulfate etc.)
#   _is_allowed_counterion:     exact bracket match (strict, for [X-]/[X+] pairs)
_ALLOWED_HALIDE_ANIONS = {'[Cl-]', '[Br-]', '[I-]'}
_DISALLOWED_ANION_PATTERNS = [
    '[F-]',
    '[O-]S(=O)(=O)[O-]',     # sulfate
    '[O-][N+]([O-])=O',      # nitrate
    '[O-]C(=O)',              # carboxylate
    '[O-]P',                  # phosphate
]


def _has_disallowed_counterion(smiles: str) -> bool:
    """Return True if the SMILES contains a counterion other than Cl⁻, Br⁻, I⁻.

    Uses substring matching (loose): catches sulfate/nitrate/carboxylate/phosphate
    patterns even when written as part of a larger fragment.
    """
    if '.' not in smiles:
        return False
    for p in smiles.split('.'):
        p = p.strip()
        if p in _ALLOWED_HALIDE_ANIONS:
            continue
        for pat in _DISALLOWED_ANION_PATTERNS:
            if pat in p:
                return True
    return False


def _is_allowed_counterion(smiles: str) -> bool:
    """Return True if SMILES has only Cl⁻, Br⁻, I⁻ counterions (or none at all).

    Uses exact bracket matching (strict) — rejects any `[X-]`/`[X+]` pair
    that is not an allowed halide.  Used at search time to filter molecules
    BEFORE stripping counterions.
    """
    if '.' not in smiles:
        return True  # no counterion → fine (might be a free base)
    for p in smiles.split('.'):
        p = p.strip()
        if not p:
            continue
        if p in _ALLOWED_HALIDE_ANIONS:
            continue  # allowed halide
        # Any other counterion → reject
        # Check if this part looks like a counterion (starts with [ and ends with -])
        if p.startswith("[") and (p.endswith("-]") or p.endswith("+]")):
            if p not in _ALLOWED_HALIDE_ANIONS:
                return False
    return True


def build_virtual_library(cfg: Config,
                          include_pubchem: bool = True,
                          include_chemspider: bool = True,
                          include_generated: bool = True,
                          include_model_generated: bool = True,
                          existing_df: Optional[pd.DataFrame] = None,
                          validation_audit_path: str | None = None,
                          validation_summary_path: str | None = None,
                          ) -> pd.DataFrame:
    """
    Build virtual library from multiple sources.

    Sources: PubChem, ChemSpider, Fragment Library, MoLlama.
    PubChem uses fastsubstructure API; ChemSpider uses element filter + local SMARTS matching.
    Both source caches are manual-refresh only and never expire by age.
    """
    all_molecules = []

    # Source 1: PubChem (from JSON cache — use download_library.py to populate)
    pc_cache_path = str(source_cache_path("pubchem_filtered.json"))
    pc_cached, pc_info = load_json_cache(pc_cache_path)
    if pc_cached is not None and len(pc_cached) > 0:
        # Authoritatively tag source — don't trust the cached field.  Older
        # caches were written with json.dump (NaN→non-standard `NaN` literal),
        # so some rows had source=NaN and silently collapsed to "unknown".
        pc_cached["source"] = "PubChem"
        logger.info("PubChem: %s - loaded %d molecules from cache", pc_info, len(pc_cached))
        all_molecules.append(pc_cached)
    elif include_pubchem:
        logger.warning("PubChem: cache not found - run download_library.py first")

    # Source 2: ChemSpider (from JSON cache)
    cs_cache_path = str(source_cache_path("chemspider_filtered.json"))
    cs_cached, cs_info = load_json_cache(cs_cache_path)
    if cs_cached is not None and len(cs_cached) > 0:
        cs_cached["source"] = "ChemSpider"
        logger.info("ChemSpider: %s - loaded %d molecules from cache", cs_info, len(cs_cached))
        all_molecules.append(cs_cached)
    elif include_chemspider and cfg.CHEMSPIDER_API_KEY:
        logger.warning("ChemSpider: cache not found - run download_library.py first")

    # Source 3: Fragment-based generated library
    if include_generated:
        gen_df = build_fragment_library(cfg)
        if len(gen_df) > 0:
            all_molecules.append(gen_df)

    if not all_molecules:
        logger.error("No molecule sources available!")
        return pd.DataFrame()

    pool_df = pd.concat(all_molecules, ignore_index=True)

    # Deduplicate
    if "smiles" in pool_df.columns:
        pool_df = pool_df.drop_duplicates(subset=["smiles"])
    elif "SMILES" in pool_df.columns:
        pool_df = pool_df.rename(columns={"SMILES": "smiles"})
        pool_df = pool_df.drop_duplicates(subset=["smiles"])

    # Normalize SMILES
    if "smiles" not in pool_df.columns:
        logger.error("No 'smiles' column in pool!")
        if not all_molecules:
            return pd.DataFrame()
        pool_df = pd.concat(all_molecules, ignore_index=True)

    pool_df["canonical_smiles"] = pool_df["smiles"].apply(normalize_smiles)
    pool_df = pool_df.dropna(subset=["canonical_smiles"])

    # Cross-source dedup: remove duplicate SMILES across all sources
    before_dedup = len(pool_df)
    pool_df = pool_df.drop_duplicates(subset=["canonical_smiles"])
    n_dup = before_dedup - len(pool_df)
    if n_dup > 0:
        logger.info("Cross-source dedup: removed %d duplicate SMILES", n_dup)

    # Validate molecules
    pool_df = pool_df[pool_df["canonical_smiles"].apply(
        lambda s: validate_molecule(s, cfg.MW_MIN, cfg.MW_MAX))]

    # Filter out molecules with non-organic atoms (metals, etc.)
    before_org = len(pool_df)
    pool_df = pool_df[pool_df["canonical_smiles"].apply(is_organic)]
    n_org_removed = before_org - len(pool_df)
    if n_org_removed > 0:
        logger.info("Non-organic filter: removed %d molecules (metals/heteroatoms)", n_org_removed)

    # Re-verify head type
    pool_df["head_type"] = pool_df["canonical_smiles"].apply(
        lambda s: classify_head_type(s, cfg.HEAD_SMARTS))
    pool_df = pool_df.dropna(subset=["head_type"])
    pool_df["head_type"] = pool_df["head_type"].astype(int)

    # Filter API results: keep only Cl⁻, Br⁻, I⁻ counterions
    if cfg.FILTER_PUBCHEM_COUNTERION:
        before_cl = len(pool_df)
        api_mask = pool_df["source"].isin(["PubChem", "ChemSpider"])
        if api_mask.any():
            bad_ci = pool_df.loc[api_mask, "canonical_smiles"].apply(_has_disallowed_counterion)
            if "smiles" in pool_df.columns:
                bad_ci2 = pool_df.loc[api_mask, "smiles"].apply(_has_disallowed_counterion)
                bad_ci = bad_ci | bad_ci2
            pool_df = pool_df[~(api_mask & bad_ci)]
            n_removed_cl = before_cl - len(pool_df)
            if n_removed_cl > 0:
                logger.info("Counterion filter (only Cl⁻/Br⁻/I⁻): removed %d API-sourced molecules", n_removed_cl)

    # Salt constraint: 1–%d head groups per molecule
    before_mono = len(pool_df)
    pool_df["is_mono"] = pool_df["canonical_smiles"].apply(
        lambda s: is_mono_salt(s, cfg.HEAD_SMARTS, cfg.MAX_N_PLUS))
    pool_df = pool_df[pool_df["is_mono"]].drop(columns=["is_mono"])
    n_removed = before_mono - len(pool_df)
    if n_removed > 0:
        logger.info("Salt filter (1–%d N+): removed %d molecules (>%d head groups)",
                    cfg.MAX_N_PLUS, n_removed, cfg.MAX_N_PLUS)

    # Source 4: MoLlama generative model
    if include_model_generated and getattr(cfg, 'MOLLAMA_ENABLED', False):
        # MoLlama molecules loaded from cache (generated by generate_library.py)
        existing_smiles_set = set()
        if existing_df is not None and "canonical_smiles" in existing_df.columns:
            existing_smiles_set = set(existing_df["canonical_smiles"].tolist())
        mollama_cache = str(source_cache_path("mollama_generated.json"))
        if os.path.isfile(mollama_cache):
            try:
                with open(mollama_cache, "r", encoding="utf-8") as f:
                    mollama_records = json.load(f)
                if mollama_records:
                    mollama_df = pd.DataFrame(mollama_records)
                    mollama_df = mollama_df[~mollama_df["canonical_smiles"].isin(existing_smiles_set)]
                    pool_df = pd.concat([pool_df, mollama_df], ignore_index=True)
                    logger.info("MoLlama: loaded %d molecules from cache", len(mollama_df))
            except Exception as e:
                logger.warning("MoLlama cache load failed: %s", e)
        else:
            logger.warning("MoLlama cache not found at %s — run generate_library.py first",
                           mollama_cache)

        # R-group transplant (head2/3/4 assembled from MoLlama head1 R-groups)
        rgroup_cache = str(source_cache_path("rgroup_generated.json"))
        if os.path.isfile(rgroup_cache):
            try:
                import json as _json
                with open(rgroup_cache, "r", encoding="utf-8") as f:
                    rgroup_records = _json.load(f)
                if rgroup_records:
                    rgroup_df = pd.DataFrame(rgroup_records)
                    rgroup_df = rgroup_df[~rgroup_df["canonical_smiles"].isin(existing_smiles_set)]
                    pool_df = pd.concat([pool_df, rgroup_df], ignore_index=True)
                    logger.info("R-group transplant: loaded %d molecules from cache",
                                len(rgroup_df))
            except Exception as e:
                logger.warning("R-group transplant cache load failed: %s", e)

    # Every source, including cached MoLlama and R-group records, must pass the
    # shared pre-computation validator after all sources have been loaded.
    # A full rebuild writes the persistent integrity audit. Prediction runs
    # may instead provide their own output paths, keeping each run auditable
    # without overwriting the maintained library-level record.
    final_audit_path = (
        validation_audit_path
        if validation_audit_path is not None
        else (
            str(DATA_ROOT / "integrity" / "virtual_library_validation_audit.csv")
            if existing_df is None else None
        )
    )
    final_summary_path = (
        validation_summary_path
        if validation_summary_path is not None
        else (
            str(DATA_ROOT / "integrity" / "virtual_library_validation_summary.json")
            if existing_df is None else None
        )
    )
    pool_df, validation_audit_rows = _apply_final_structure_validation(
        pool_df,
        cfg,
        audit_path=final_audit_path,
    )
    if final_summary_path is not None:
        _write_final_structure_validation_summary(
            validation_audit_rows,
            final_summary_path,
        )
        logger.info("Final structure validation summary: %s", final_summary_path)

    # Experimental calibration molecules are not virtual-pool candidates. They
    # define the highest-priority identity set, so an equal mol_id is removed
    # from every source before any source-priority survivor is selected.
    experimental_ids = _load_experimental_molecule_ids(cfg)
    experimental_overlap_rows: list[dict] = []
    pool_df, overlap_rows = _exclude_experimental_overlaps(
        pool_df,
        experimental_ids,
    )
    experimental_overlap_rows.extend(overlap_rows)

    # Keep previously validated pool molecules even when a refreshed API query
    # no longer returns them.  This is append-only reconciliation, not trust in
    # old invalid data: retained rows pass the same current validation above.
    old_pool = None
    current_pool_path = str(virtual_library_path())
    if existing_df is None and os.path.isfile(current_pool_path):
        try:
            old_pool = pd.read_csv(current_pool_path, encoding="utf-8-sig")
            if "canonical_smiles" in old_pool.columns:
                old_pool["canonical_smiles"] = old_pool["canonical_smiles"].apply(
                    normalize_smiles
                )
                old_pool = old_pool.dropna(subset=["canonical_smiles"])
                old_pool["canonical_smiles"] = old_pool["canonical_smiles"].apply(
                    canonical_identity_smiles
                )
                old_pool = old_pool[old_pool["canonical_smiles"].apply(
                    lambda s: validate_molecule(s, cfg.MW_MIN, cfg.MW_MAX))]
                old_pool = old_pool[old_pool["canonical_smiles"].apply(is_organic)]
                old_pool["head_type"] = old_pool["canonical_smiles"].apply(
                    lambda s: classify_head_type(s, cfg.HEAD_SMARTS))
                old_pool = old_pool.dropna(subset=["head_type"])
                old_pool = old_pool[old_pool["canonical_smiles"].apply(
                    lambda s: is_mono_salt(
                        s, cfg.HEAD_SMARTS, cfg.MAX_N_PLUS))]
                old_pool["mol_id"] = old_pool["canonical_smiles"].apply(molecule_id)
                old_pool, overlap_rows = _exclude_experimental_overlaps(
                    old_pool,
                    experimental_ids,
                )
                experimental_overlap_rows.extend(overlap_rows)
                current = set(pool_df["canonical_smiles"])
                retained = old_pool[
                    ~old_pool["canonical_smiles"].isin(current)
                ]
                if len(retained):
                    pool_df = pd.concat([pool_df, retained], ignore_index=True)
                    logger.info(
                        "Append-only reconciliation: retained %d validated old molecules",
                        len(retained),
                    )
        except Exception as exc:
            logger.warning("Failed to reconcile current pool: %s", exc)

    if existing_df is None:
        _write_experimental_overlap_audit(
            experimental_overlap_rows,
            str(DATA_ROOT / "integrity" / "experimental_overlap_exclusions.csv"),
        )

    # Add chloride salt SMILES if missing
    if "salt_smiles" not in pool_df.columns:
        pool_df["salt_smiles"] = pool_df["canonical_smiles"].apply(make_chloride_salt_smiles)

    # Exclude existing molecules
    if existing_df is not None and len(existing_df) > 0:
        existing_smiles = set(existing_df["canonical_smiles"].tolist())
        pool_df = pool_df[~pool_df["canonical_smiles"].isin(existing_smiles)]

    # Add InChIKey for dedup
    pool_df["InChIKey"] = pool_df["canonical_smiles"].apply(_inchi_key_or_none)

    # ── Priority-aware final dedup ────────────────────────────────────
    # When the same molecule appears in multiple sources, keep the one from
    # the highest-priority source.  Priority: PubChem > ChemSpider >
    # Fragment > MoLlama/rgroup_transplant.  rgroup_transplant is grouped
    # with MoLlama because its R-groups originate from MoLlama generation.
    _SOURCE_PRIORITY = {
        "PubChem": 0, "ChemSpider": 1, "generated_fragment": 2,
        "MoLlama": 3, "rgroup_transplant": 3,
    }
    # Normalise the source column: collapse NaN and the stray string "nan"
    # (left by older caches that wrote a non-standard `NaN` JSON literal)
    # down to "unknown".  PubChem/ChemSpider rows are already retagged
    # authoritatively at load time above, so any leftover "unknown" here is
    # a genuine gap rather than a corrupted API record.
    pool_df["source"] = pool_df["source"].astype(str)
    pool_df["source"] = pool_df["source"].replace({"nan": "unknown", "None": "unknown"})
    n_unknown = int((pool_df["source"] == "unknown").sum())
    if n_unknown > 0:
        logger.warning("Source column: %d rows tagged 'unknown' (no recognised source)",
                       n_unknown)
    pool_df["_priority"] = pool_df["source"].map(lambda s: _SOURCE_PRIORITY.get(s, 9))
    # Stable sort keeps intra-source order, then keep="first" wins the tie.
    pool_df = pool_df.sort_values("_priority", kind="stable")
    before_dedup = len(pool_df)
    pool_df = pool_df.drop_duplicates(subset=["InChIKey"], keep="first")
    n_priority_dedup = before_dedup - len(pool_df)
    if n_priority_dedup > 0:
        logger.info("Priority dedup (InChIKey): removed %d cross-source duplicates",
                    n_priority_dedup)
    pool_df = pool_df.drop(columns=["_priority"]).reset_index(drop=True)
    # The mandatory final structure gate already wrote the authoritative m2
    # identity, and append-only retained rows are normalized before merging.
    # Re-canonicalizing every survivor here repeated the most expensive Python
    # identity path for roughly 20K rows.  Only fill genuinely missing IDs.
    if "mol_id" not in pool_df.columns:
        pool_df["mol_id"] = ""
    missing_mol_id = pool_df["mol_id"].isna() | pool_df["mol_id"].astype(str).eq("")
    if missing_mol_id.any():
        pool_df.loc[missing_mol_id, "mol_id"] = pool_df.loc[
            missing_mol_id, "canonical_smiles"
        ].apply(molecule_id)
    logger.info(
        "Final stable identities: reused=%d computed=%d",
        int((~missing_mol_id).sum()), int(missing_mol_id.sum()),
    )
    excluded_ids = _load_permanent_exclusion_ids()
    if excluded_ids:
        before_exclusion = len(pool_df)
        pool_df = pool_df.loc[
            ~pool_df["mol_id"].astype(str).isin(excluded_ids)
        ].reset_index(drop=True)
        logger.info(
            "Permanent repair exclusions: removed %d virtual identities",
            before_exclusion - len(pool_df),
        )
    if pool_df["mol_id"].duplicated().any():
        duplicates = pool_df.loc[pool_df["mol_id"].duplicated(False), "mol_id"].tolist()
        raise RuntimeError(f"Stable molecule ID collision or duplicate: {duplicates[:5]}")

    # Persist full virtual library to data/state/virtual_library.csv.
    # Only when existing_df is None (compute_pool_xtb path) so the CSV
    # always reflects the complete library, not a run-specific subset
    # that excludes training molecules (run_pipeline passes existing_df).
    if existing_df is None:
        _pool_csv = str(virtual_library_path())
        os.makedirs(os.path.dirname(_pool_csv), exist_ok=True)
        try:
            pool_df[["mol_id", "canonical_smiles", "source", "head_type",
                     "salt_smiles", "InChIKey"]].to_csv(
                _pool_csv, index=False, encoding="utf-8-sig")
            logger.info("Pool saved: %s (%d molecules)", _pool_csv, len(pool_df))
        except Exception as e:
            logger.warning("Failed to save virtual_library.csv: %s", e)

    # ── xTB properties loaded by feature_extraction via shared cache ──
    # The standalone compute_pool_xtb.py script pre-computes xTB for all
    # pool molecules.  feature_extraction reads the shared cache to avoid
    # redundant computation during transform().

    logger.info("Virtual library: %d molecules total", len(pool_df))
    for h in [1, 2, 3, 4]:
        n = (pool_df["head_type"] == h).sum()
        logger.info("  Head %d (%s): %d", h, cfg.HEAD_MAP.get(h, "?"), n)
    source_counts = pool_df["source"].value_counts()
    for src, cnt in source_counts.items():
        logger.info("  Source '%s': %d", src, cnt)

    return pool_df
