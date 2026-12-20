# -*- coding: utf-8 -*-
"""Commercial-library import, provenance lookup, and recommendation-time merge.

This module deliberately contains no quantum properties.  Commercial products
remain a separate source list; raw xTB/Multiwfn data belongs only in the shared
quantum cache and is joined by ``mol_id`` at computation or prediction time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ..paths import (
    PROJECT_ROOT,
    commercial_catalog_records_path,
    commercial_import_manifest_path,
    commercial_molecules_path,
    commercial_qc_path,
)
from .molecule_identity import canonical_identity_smiles, molecule_id


MOLECULE_REQUIRED_COLUMNS = ("mol_id", "canonical_smiles", "head_type")
CATALOG_REQUIRED_COLUMNS = ("mol_id", "eligibility_status", "source_cas", "vendor")
_QUANTUM_PREFIXES = ("xtb_", "mwfn_", "d3d", "props", "molden")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    if "mol_id" in frame.columns:
        # An all-empty CSV column is otherwise inferred as float64. Pandas then
        # rejects a later stable-ID string assignment even when only one row is
        # being retargeted.
        frame["mol_id"] = frame["mol_id"].astype("string")
    return frame


def _mol_id_mask(frame: pd.DataFrame, value: str) -> pd.Series:
    if "mol_id" not in frame.columns:
        raise ValueError("Commercial table is missing mol_id")
    return frame["mol_id"].astype("string").eq(str(value)).fillna(False)


def _assert_no_quantum_columns(frame: pd.DataFrame, label: str) -> None:
    bad = [
        column for column in frame.columns
        if column.lower().startswith(_QUANTUM_PREFIXES)
    ]
    if bad:
        raise ValueError(f"{label} must not contain quantum-property columns: {bad}")


def _validate_molecules(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in MOLECULE_REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Commercial molecule table missing columns: {missing}")
    _assert_no_quantum_columns(frame, "Commercial molecule table")
    clean = frame.copy()
    clean["canonical_smiles"] = clean["canonical_smiles"].astype(str).map(canonical_identity_smiles)
    clean["mol_id"] = clean["mol_id"].astype(str)
    expected = clean["canonical_smiles"].map(molecule_id)
    mismatch = clean["mol_id"] != expected
    if mismatch.any():
        sample = clean.loc[mismatch, ["mol_id", "canonical_smiles"]].head(3).to_dict("records")
        raise ValueError(f"Commercial mol_id/SMILES mismatch: {sample}")
    clean["head_type"] = pd.to_numeric(clean["head_type"], errors="raise").astype(int)
    if not clean["head_type"].isin([1, 2, 3, 4]).all():
        raise ValueError("Commercial molecule table contains unsupported head_type")
    if clean["mol_id"].duplicated().any():
        raise ValueError("Commercial molecule table must be unique by mol_id")
    return clean.sort_values("mol_id", kind="stable").reset_index(drop=True)


def _validate_catalog(frame: pd.DataFrame, known_mol_ids: set[str]) -> pd.DataFrame:
    missing = [column for column in CATALOG_REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Commercial catalog table missing columns: {missing}")
    _assert_no_quantum_columns(frame, "Commercial catalog table")
    clean = frame.copy()
    eligible = clean["eligibility_status"].eq("eligible")
    linked = clean.loc[eligible, "mol_id"].dropna().astype(str)
    unknown = set(linked) - known_mol_ids
    if unknown:
        raise ValueError(f"Eligible catalog rows reference unknown mol_id: {sorted(unknown)[:3]}")
    return clean


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8")
    os.replace(temporary, path)


def _atomic_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def import_commercial_library(
    *,
    molecules_csv: str | Path,
    catalog_csv: str | Path,
    qc_csv: str | Path,
    validation_json: str | Path | None = None,
    execute: bool = False,
) -> dict:
    """Validate and import a supplier library without copying quantum data."""
    molecules_source = Path(molecules_csv)
    catalog_source = Path(catalog_csv)
    qc_source = Path(qc_csv)
    molecules = _validate_molecules(_read_csv(molecules_source))
    catalog = _validate_catalog(_read_csv(catalog_source), set(molecules["mol_id"]))
    qc = _read_csv(qc_source)
    _assert_no_quantum_columns(qc, "Commercial QC table")
    source_files = [molecules_source, catalog_source, qc_source]
    if validation_json is not None:
        validation_path = Path(validation_json)
        if not validation_path.is_file():
            raise FileNotFoundError(validation_path)
        source_files.append(validation_path)
    eligible_count = int(catalog["eligibility_status"].eq("eligible").sum())
    result = {
        "execute": bool(execute),
        "molecules": int(len(molecules)),
        "eligible_catalog_records": eligible_count,
        "destination": str(commercial_molecules_path()),
    }
    if not execute:
        return result
    manifest = {
        "schema_version": "commercial_library_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "quantum_properties": "not_stored",
        "molecule_count": int(len(molecules)),
        "eligible_catalog_record_count": eligible_count,
        "source_files": [
            {"path": str(path.resolve()), "sha256": _sha256(path), "bytes": path.stat().st_size}
            for path in source_files
        ],
    }
    _atomic_csv(molecules, commercial_molecules_path())
    _atomic_csv(catalog, commercial_catalog_records_path())
    _atomic_csv(qc, commercial_qc_path())
    _atomic_json(manifest, commercial_import_manifest_path())
    return result


def certified_library_tables():
    """Read library membership independently of supplier records and model outputs."""
    from ..training_certification import load_training_certification

    from ..paths import candidate_certification_root
    snapshot = load_training_certification(root=candidate_certification_root())
    fields = ["mol_id", "canonical_smiles", "head_type", "source"]
    members = {"virtual": [], "commercial": []}
    for record in snapshot.records:
        if record.get("identity_status") != "certified":
            continue
        for kind in set(record["library_membership"].split("|")) & members.keys():
            members[kind].append({field: record[field] for field in fields})
    tables = {kind: pd.DataFrame(rows, columns=fields) for kind, rows in members.items()}
    return tables, {"source": "certified", "scan_id": snapshot.scan_id,
                    "manifest_sha256": snapshot.manifest_sha256,
                    "counts": {k: len(v) for k, v in tables.items()}}


def load_commercial_molecules() -> pd.DataFrame:
    """Load the managed, deduplicated commercial candidate list."""
    return _validate_molecules(_read_csv(commercial_molecules_path()))


def require_commercial_library() -> None:
    """Require the managed commercial identity and product-provenance tables."""
    missing = [
        path
        for path in (commercial_molecules_path(), commercial_catalog_records_path())
        if not path.is_file()
    ]
    if missing:
        formatted = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(
            "Managed commercial library is incomplete. Missing: "
            f"{formatted}. Import the normalized supplier export with "
            "python -m pool_bo.generation.commercial_library "
            "--molecules <molecules.csv> --catalog <catalog.csv> "
            "--qc <qc.csv> --execute"
        )


def load_recommendable_commercial_molecules() -> pd.DataFrame:
    """Return identities with at least one currently purchasable product row."""
    require_commercial_library()
    molecules = load_commercial_molecules()
    catalog = _validate_catalog(_read_csv(commercial_catalog_records_path()), set(molecules["mol_id"]))
    eligible_ids = set(catalog.loc[
        catalog["eligibility_status"].eq("eligible"), "mol_id"
    ].dropna().astype(str))
    return molecules.loc[molecules["mol_id"].astype(str).isin(eligible_ids)].copy()


def preflight_commercial_identity_repairs(
    repairs: Iterable[tuple[str, str]],
) -> dict[str, int]:
    """Validate every commercial Level-2 identity link before quantum work."""
    planned = [(str(old_id), str(new_id)) for old_id, new_id in repairs]
    summary = {
        "planned": len(planned),
        "same_identity": sum(old_id == new_id for old_id, new_id in planned),
        "retarget": sum(old_id != new_id for old_id, new_id in planned),
        "resumed": 0,
    }
    if not planned:
        return summary

    require_commercial_library()
    molecules = load_commercial_molecules()
    molecule_ids = set(molecules["mol_id"].astype(str))
    catalog = _validate_catalog(
        _read_csv(commercial_catalog_records_path()),
        molecule_ids,
    )
    catalog_ids = set(catalog["mol_id"].dropna().astype(str))
    if commercial_qc_path().is_file():
        qc = _read_csv(commercial_qc_path())
        _assert_no_quantum_columns(qc, "Commercial QC table")

    errors: list[str] = []
    for old_id, new_id in planned:
        if old_id in molecule_ids:
            linked_id = old_id
        elif new_id in molecule_ids:
            # Resume after a source-table update that preceded a registry
            # checkpoint in an earlier interrupted run.
            linked_id = new_id
            summary["resumed"] += 1
        else:
            errors.append(f"missing molecule identity old={old_id} target={new_id}")
            continue
        if linked_id not in catalog_ids:
            errors.append(f"missing catalog provenance mol_id={linked_id}")
    if errors:
        raise ValueError(
            "Commercial Level 2 preflight failed: " + "; ".join(errors[:10])
        )
    return summary


def repair_commercial_identity(
    old_mol_id: str,
    *,
    canonical_smiles: str,
    head_type: int,
) -> bool:
    """Retarget commercial provenance after a verified Level-2 repair.

    The original CAS, vendor, product code, and supplier salt description stay
    intact. Only the computational parent identity and its links change.
    Returns ``False`` when the old identity is not commercial.
    """
    require_commercial_library()
    molecules = load_commercial_molecules()
    old_mol_id = str(old_mol_id)
    matches = _mol_id_mask(molecules, old_mol_id)
    canonical = canonical_identity_smiles(canonical_smiles)
    new_mol_id = molecule_id(canonical)
    if not matches.any():
        # A resumed repair may find that the source-table transaction completed
        # before the registry checkpoint was written.
        return bool(molecules["mol_id"].astype(str).eq(new_mol_id).any())

    current = molecules.loc[matches].iloc[0]
    if (
        new_mol_id == old_mol_id
        and str(current["canonical_smiles"]) == canonical
        and int(current["head_type"]) == int(head_type)
    ):
        # Most Level-2 rows recompute properties without changing identity.
        # Avoid rewriting three provenance tables for a true no-op.
        return True

    catalog = _validate_catalog(
        _read_csv(commercial_catalog_records_path()),
        set(molecules["mol_id"].astype(str)),
    )
    qc = (
        _read_csv(commercial_qc_path())
        if commercial_qc_path().is_file()
        else pd.DataFrame()
    )
    _assert_no_quantum_columns(qc, "Commercial QC table")
    target_exists = _mol_id_mask(molecules, new_mol_id)
    catalog_matches = _mol_id_mask(catalog, old_mol_id)
    if catalog_matches.any():
        catalog.loc[catalog_matches, "mol_id"] = new_mol_id
        if "head_type" in catalog.columns:
            catalog.loc[catalog_matches, "head_type"] = int(head_type)
    if "mol_id" in qc.columns:
        qc_matches = _mol_id_mask(qc, old_mol_id)
        if qc_matches.any():
            qc.loc[qc_matches, "mol_id"] = new_mol_id
            if "head_type" in qc.columns:
                qc.loc[qc_matches, "head_type"] = int(head_type)
    if target_exists.any() and new_mol_id != old_mol_id:
        molecules = molecules.loc[~matches].copy()
    else:
        molecules.loc[matches, "mol_id"] = new_mol_id
        molecules.loc[matches, "canonical_smiles"] = canonical
        molecules.loc[matches, "head_type"] = int(head_type)
    molecules = _validate_molecules(
        molecules.drop_duplicates("mol_id", keep="first")
    )
    catalog = _validate_catalog(catalog, set(molecules["mol_id"].astype(str)))
    _atomic_csv(molecules, commercial_molecules_path())
    _atomic_csv(catalog, commercial_catalog_records_path())
    if not qc.empty:
        _atomic_csv(qc, commercial_qc_path())
    return True


def exclude_commercial_molecules(mol_ids: set[str] | list[str]) -> int:
    """Preserve provenance while making permanently excluded products ineligible."""
    require_commercial_library()
    requested = {str(value) for value in mol_ids}
    if not requested:
        return 0
    catalog = _read_csv(commercial_catalog_records_path())
    mask = (
        catalog["mol_id"].astype(str).isin(requested)
        & catalog["eligibility_status"].eq("eligible")
    )
    count = int(mask.sum())
    if count:
        catalog.loc[mask, "eligibility_status"] = "excluded_quantum_repair"
        _atomic_csv(catalog, commercial_catalog_records_path())
    return count


def merge_recommendation_candidates(
    virtual_df: pd.DataFrame,
    *,
    excluded_mol_ids: set[str] | None = None,
    commercial: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Merge virtual and commercial candidates, retaining commercial duplicates.

    The returned candidate frame carries only identity/origin fields.  Product
    records stay in the catalog table and are written as a separate provenance
    sidecar for a recommendation run.
    """
    required = {"mol_id", "canonical_smiles", "head_type"}
    missing = required - set(virtual_df.columns)
    if missing:
        raise ValueError(f"Virtual candidate table missing columns: {sorted(missing)}")
    if commercial is None:
        commercial = load_recommendable_commercial_molecules()
    excluded = {str(value) for value in (excluded_mol_ids or set())}
    virtual = virtual_df.copy()
    virtual = virtual[~virtual["mol_id"].astype(str).isin(excluded)].copy()
    virtual_ids = set(virtual["mol_id"].astype(str))
    commercial_ids = set(commercial["mol_id"].astype(str))
    overlap = sorted(virtual_ids & commercial_ids)
    virtual = virtual[[column for column in ["mol_id", "canonical_smiles", "head_type", "source"] if column in virtual.columns]].copy()
    if "source" not in virtual.columns:
        virtual["source"] = "virtual"
    else:
        virtual["source"] = virtual["source"].fillna("virtual")
    virtual["candidate_origin"] = "virtual"
    virtual["commercial_available"] = False
    virtual["virtual_overlap"] = False
    commercial = commercial[["mol_id", "canonical_smiles", "head_type"]].copy()
    commercial["source"] = "Commercial"
    commercial["candidate_origin"] = "commercial"
    commercial["commercial_available"] = True
    commercial["virtual_overlap"] = commercial["mol_id"].astype(str).isin(virtual_ids)
    combined = pd.concat([commercial, virtual], ignore_index=True)
    combined["_priority"] = combined["candidate_origin"].map({"commercial": 0, "virtual": 1})
    combined = combined.sort_values(["_priority", "mol_id"], kind="stable")
    merged = combined.drop_duplicates("mol_id", keep="first").drop(columns="_priority").reset_index(drop=True)
    audit = pd.DataFrame({"mol_id": overlap, "selected_origin": "commercial", "suppressed_origin": "virtual"})
    return merged, audit


def _published_product_records() -> pd.DataFrame:
    """Read the product records attached to the published recommendations."""
    root = PROJECT_ROOT / "release"
    manifest_path = root / "manifests" / "release_manifest.json"
    if not manifest_path.is_file():
        return pd.DataFrame(columns=CATALOG_REQUIRED_COLUMNS)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = [item for item in manifest["assets"]
               if item["path"].endswith("/commercial_recommendation_sources.csv")]
    if not entries:
        return pd.DataFrame(columns=CATALOG_REQUIRED_COLUMNS)
    if len(entries) != 1:
        raise ValueError("Expected one published commercial source table")
    item = entries[0]
    source = (root / item["path"]).resolve()
    if not source.is_relative_to((root / "recommendations").resolve()) or _sha256(source) != item["sha256"]:
        raise ValueError("Invalid published commercial source table")
    return pd.read_csv(source, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def write_recommendation_commercial_sources(
    recommendations: pd.DataFrame, output_dir: str | Path, *, certified: bool = False,
) -> Path:
    """Write product-level commercial provenance for recommended mol_ids."""
    if "mol_id" not in recommendations.columns:
        raise ValueError("Recommendation table lacks mol_id")
    path = Path(output_dir) / "commercial_recommendation_sources.csv"
    selected = set(recommendations["mol_id"].dropna().astype(str))
    if commercial_catalog_records_path().is_file():
        catalog = _read_csv(commercial_catalog_records_path())
        catalog = catalog.loc[catalog["eligibility_status"].eq("eligible")]
    elif certified:
        catalog = _published_product_records()
    else:
        _atomic_csv(pd.DataFrame(columns=CATALOG_REQUIRED_COLUMNS), path)
        return path
    rows = catalog.loc[catalog["mol_id"].isin(selected)]
    columns = [
        column for column in (
            "mol_id", "vendor", "vendor_product_code", "source_cas",
            "source_name_en", "source_name_cn", "supplier_smiles", "form_rule",
        ) if column in rows.columns
    ]
    _atomic_csv(rows.reindex(columns=columns), path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Import a normalized commercial molecule library")
    parser.add_argument("--molecules", required=True, help="Deduplicated commercial molecule CSV")
    parser.add_argument("--catalog", required=True, help="Commercial product/provenance CSV")
    parser.add_argument("--qc", required=True, help="Commercial QC CSV")
    parser.add_argument("--validation", default=None, help="Optional source validation JSON")
    parser.add_argument("--execute", action="store_true", help="Write the managed commercial library")
    args = parser.parse_args()
    result = import_commercial_library(
        molecules_csv=args.molecules,
        catalog_csv=args.catalog,
        qc_csv=args.qc,
        validation_json=args.validation,
        execute=args.execute,
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
