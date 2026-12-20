# -*- coding: utf-8 -*-
"""
Standalone xTB property pre-computation for virtual library molecules.

Computes xTB GFN2 + Multiwfn properties for every molecule in the virtual
library and caches them to the shared raw-quantum SQLite cache. Molecules that were
already processed by pool_bo.calibration.calibrate are reused without
recomputation.

Run independently before the main pipeline:
    python -m pool_bo.generation.compute_pool_xtb --virtual

Supports incremental updates — only computes molecules not already in the cache.
Use --force to re-compute the selected list without clearing the shared cache.
"""

import argparse
import gc
import logging
import os
import sys
import time
from datetime import datetime

import numpy as np
import torch

from ..paths import atom_refs_dir, runtime_log_dir, virtual_library_path

logger = logging.getLogger(__name__)

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ATOM_REFS_DIR = str(atom_refs_dir())

_MWFN_TASK_PREFIXES = {
    "ESP": ("mwfn_ESP_",),
    "ALIE": ("mwfn_ALIE_",),
    "VolPol": ("mwfn_Vol_", "mwfn_Pol_"),
    "ADCH": ("mwfn_ADCH_",),
    "Fukui": ("mwfn_f_plus_", "mwfn_f_minus_", "mwfn_f_zero_", "mwfn_Dualf_"),
}
_MWFN_TASK_MIN_KEYS = {
    "ESP": 4,
    "ALIE": 3,
    "VolPol": 8,
    "ADCH": 2,
    "Fukui": 4,
}


def _requires_virtual_library_build(
    pool_exists: bool,
    *,
    rebuild_library: bool,
    csv_only: bool,
) -> bool:
    """Return whether this invocation must rebuild the managed virtual list.

    ``--force`` deliberately does not appear here: recalculation consumes the
    current virtual candidate list unless the caller explicitly requests a
    source refresh.  ``--csv-only`` is an explicit list-refresh command and
    therefore always writes a newly reconciled ``virtual_library.csv``.
    """
    return not pool_exists or rebuild_library or csv_only


def _setup_logging():
    log_dir = str(runtime_log_dir())
    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, f"compute_pool_xtb_{ts}.log")
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    for h in list(root_logger.handlers):
        root_logger.removeHandler(h)
    for h in [
        logging.FileHandler(log_path, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ]:
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        root_logger.addHandler(h)
    return log_path


def calculate_raw_quantum(
    smi: str,
    head_type: int,
    mol_id: str | int,
    metadata_out: dict | None = None,
    xtb_pool_dir: str | os.PathLike | None = None,
    struct_pool_dir: str | os.PathLike | None = None,
    stage_callback=None,
) -> tuple[dict, dict]:
    """Compute xTB + Multiwfn for one molecule.

    The optional artifact roots are used only by the reusable quantum sandbox;
    the formal CLI keeps the existing project output roots by default.
    """
    from rdkit import Chem
    from ..quantum.xtb_properties import (
        generate_relaxed_conformers,
        optimize_from_conformers,
        compute_xtb_molden_temperature_scan,
        _match_head_tail_indices,
    )
    from ..quantum.multiwfn_descriptors import (
        build_volpol_metadata,
        compute_multiwfn_extended,
    )
    from ..quantum.fragment_descriptors import normalize_fragment_descriptors
    from ..paths import calculation_structures_dir, calculation_xtb_dir
    from .quantum_cache import calculation_signature
    if metadata_out is not None:
        metadata_out["calculation_signature"] = calculation_signature()
    xtb_pool_dir = str(xtb_pool_dir or calculation_xtb_dir())
    struct_pool_dir = str(struct_pool_dir or calculation_structures_dir())
    from .molecule_identity import (
        is_molecule_id,
        molecule_id as derive_molecule_id,
        structure_path,
        xtb_output_dir,
    )

    if not is_molecule_id(mol_id):
        mol_id = derive_molecule_id(smi)
    save_dir = str(xtb_output_dir(xtb_pool_dir, mol_id))

    if stage_callback:
        stage_callback('conformers')
    mols = generate_relaxed_conformers(
        smi, charge=1, n_conf=1000, aimnet2_keep_ratio=1.0,
        rmsd_dedup=0.3, tfd_threshold=0.1, n_screen=8,
        head_type=head_type)
    if not mols:
        logger.warning("  [%s] no conformers: %s", mol_id, smi[:60])
        return {"status": "failed", "reason": "no_conformers"}, {}

    if stage_callback:
        stage_callback('xtb')
    mol_opt, props, d3d = optimize_from_conformers(
        mols, charge=1, method="gfn2", solvent="dmf",
        n_screen=8, head_type=head_type, save_dir=save_dir)
    if not props or mol_opt is None:
        logger.warning("  [%s] xTB failed: %s", mol_id, smi[:60])
        return {"status": "failed", "reason": "xtb_failed"}, {}

    if metadata_out is not None:
        metadata_out["electronic_properties"] = {
            "method": "GFN2-xTB", "solvation": "ALPB(DMF)", "charge": 1,
            "coordinates": "angstrom", "population_source": "optimized_charges_wbo",
            "dipole": "centroid_full_debye", "wbo_threshold": 0.1,
        }

    try:
        molden_path, molden_metadata = compute_xtb_molden_temperature_scan(
            mol_opt,
            charge=1,
            save_dir=save_dir,
            start_temperature=300,
            minimum_temperature=0,
            temperature_step=20,
        )
        if metadata_out is not None:
            metadata_out["molden"] = molden_metadata
        if not molden_path or not os.path.isfile(molden_path):
            reason = molden_metadata.get(
                "reason", "bounded Molden temperature scan failed"
            )
            logger.warning("  Molden [%s] failed: %s", mol_id, reason)
            return {
                "status": "failed",
                "reason": f"molden_temperature_scan:{reason}",
            }, {}
        if head_type <= 0:
            return {
                "status": "failed",
                "reason": "Multiwfn requires a supported cationic head",
            }, {}

        mol_h = Chem.RWMol(mol_opt)
        mol_h.UpdatePropertyCache(strict=False)
        mol_h = Chem.AddHs(mol_h)
        task_diagnostics = {}
        if stage_callback:
            stage_callback('multiwfn')
        mwfn_props = compute_multiwfn_extended(
            mol_h=mol_h,
            molden_path=molden_path,
            head_type=head_type,
            atom_refs_dir=_ATOM_REFS_DIR,
            diagnostics=task_diagnostics,
        )
        if metadata_out is not None:
            metadata_out["multiwfn"] = task_diagnostics

        incomplete = []
        for task, prefixes in _MWFN_TASK_PREFIXES.items():
            values = [
                value for key, value in mwfn_props.items()
                if key.startswith(prefixes)
                and isinstance(value, (int, float))
                and np.isfinite(value)
            ]
            if len(values) < _MWFN_TASK_MIN_KEYS[task]:
                diagnostic = task_diagnostics.get(task, {})
                incomplete.append(
                    f"{task}:{diagnostic.get('reason') or 'incomplete result'}"
                )
        if incomplete:
            reason = ";".join(incomplete)
            logger.warning("  Multiwfn [%s] failed: %s", mol_id, reason)
            return {
                "status": "failed",
                "reason": f"multiwfn:{reason}",
            }, {}
        element_set = {atom.GetSymbol() for atom in mol_h.GetAtoms()}
        molden_metadata["volpol_metadata"] = build_volpol_metadata(element_set)
        props.update(mwfn_props)
    except Exception as e:
        logger.warning("  Multiwfn [%s] failed: %s", mol_id, e)
        return {
            "status": "failed",
            "reason": f"molden_or_multiwfn_exception:{e}",
        }, {}

    head_set, tail_set = _match_head_tail_indices(mol_h, head_type)
    props = normalize_fragment_descriptors(
        props,
        head_atom_count=len(head_set),
        tail_atom_count=len(tail_set),
    )
    if metadata_out is not None:
        metadata_out["fragment_partition"] = {
            "schema": "head_tail_fraction_v2",
            "head_atom_count": len(head_set),
            "tail_atom_count": len(tail_set),
            "tail_present": bool(tail_set),
        }

    os.makedirs(struct_pool_dir, exist_ok=True)
    xyz_path = structure_path(struct_pool_dir, mol_id)
    conf = mol_opt.GetConformer()
    atoms = list(mol_opt.GetAtoms())
    lines = [str(len(atoms)), f"mol={mol_id} xTB GFN2 optimized"]
    for atom in atoms:
        p = conf.GetAtomPosition(atom.GetIdx())
        lines.append(f"{atom.GetSymbol():<3} {p.x:.17g} {p.y:.17g} {p.z:.17g}")
    with open(xyz_path, "w", encoding="ascii") as handle:
        handle.write("\n".join(lines) + "\n")

    return props, d3d


def main():
    log_path = _setup_logging()

    from ..config import Config
    from .build_library import build_virtual_library
    from .quantum_cache import SharedQuantumCache
    from .shared_quantum_calculation_service import SharedQuantumCalculationService

    parser = argparse.ArgumentParser(
        description="Pre-compute xTB properties for virtual or commercial library molecules")
    parser.add_argument(
        "--force",
        action="store_true",
        help=("Re-compute the selected list without clearing the shared cache or "
              "rebuilding the virtual library"),
    )
    parser.add_argument("--limit", type=int, default=0,
                        help=("Maximum new results to add or recompute "
                              "(0 = all; cache hits do not count)"))
    parser.add_argument(
        "--csv-only",
        action="store_true",
        help=("Rebuild and write virtual_library.csv only, then exit without "
              "xTB/Multiwfn calculation"),
    )
    parser.add_argument(
        "--rebuild-library",
        action="store_true",
        help="Rebuild and append-reconcile virtual_library.csv without clearing shared cache",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Retry only selected molecules with a shared-cache failure tombstone",
    )
    library_mode = parser.add_mutually_exclusive_group(required=True)
    library_mode.add_argument(
        "--virtual",
        action="store_true",
        help="Compute the managed virtual candidate list",
    )
    library_mode.add_argument(
        "--commercial",
        action="store_true",
        help=("Compute the managed commercial candidate list. This does not modify "
              "virtual_library.csv and shares the raw quantum cache with the virtual library."),
    )
    args = parser.parse_args()

    cfg = Config()
    if args.force:
        logger.info(
            "--force: recomputing selected candidates without clearing the shared cache"
        )
    logger.info("=== Selecting calculation candidates ===")
    # Prefer reading the pre-built list.  --force only changes cache handling;
    # it must not change the candidate universe.  Only canonical_smiles and
    # head_type are consumed below, both present in the managed CSV.
    _pool_csv = str(virtual_library_path())
    from ..paths import commercial_molecules_path, candidate_certification_root
    selected = commercial_molecules_path() if args.commercial else virtual_library_path()
    if (not selected.is_file() and not args.rebuild_library and not args.csv_only
            and (candidate_certification_root() / "latest.json").is_file()):
        from .commercial_library import certified_library_tables
        tables, _ = certified_library_tables()
        pool_df = tables["commercial" if args.commercial else "virtual"]
    elif args.commercial:
        from .commercial_library import load_commercial_molecules
        pool_df = load_commercial_molecules()
        logger.info("Commercial library: %d unique molecules", len(pool_df))
    elif not _requires_virtual_library_build(
        os.path.isfile(_pool_csv),
        rebuild_library=args.rebuild_library,
        csv_only=args.csv_only,
    ):
        import pandas as pd
        logger.info("Loading pool from %s", _pool_csv)
        pool_df = pd.read_csv(_pool_csv, encoding="utf-8-sig")
        logger.info("Virtual library: %d molecules", len(pool_df))
    else:
        pool_df = build_virtual_library(
            cfg,
            include_pubchem=True,
            include_chemspider=True,
            include_generated=True,
            existing_df=None,
        )
        # build_virtual_library persists data/state/virtual_library.csv when existing_df=None
        logger.info("Virtual library: %d molecules", len(pool_df))

    if args.csv_only:
        if args.commercial:
            logger.info("--csv-only: validated managed commercial list (%d molecules) - done.", len(pool_df))
        else:
            logger.info("--csv-only: virtual_library.csv written (%d molecules) - done.", len(pool_df))
        return
    candidate_rows = pool_df[["canonical_smiles", "head_type", "mol_id"]].to_dict("records")
    service = SharedQuantumCalculationService()
    plan = service.plan(
        candidate_rows,
        force=args.force,
        retry_failed=args.retry_failed,
    )
    t0 = time.time()
    last_gc_computed = 0
    last_report_stored = 0
    logger.info(
        "Shared quantum baseline: complete=%d/%d (cache=%d tomb=%d to_calculate=%d)",
        plan.valid_cached, plan.unique, plan.valid_cached, plan.tombstoned,
        plan.to_calculate,
    )

    def _progress(stats, candidate):
        nonlocal last_gc_computed, last_report_stored
        if (
            stats.computed % 3 == 0
            and stats.computed > 0
            and stats.computed != last_gc_computed
        ):
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            last_gc_computed = stats.computed
        if stats.stored > last_report_stored:
            elapsed = time.time() - t0
            rate = stats.new_results / max(elapsed, 1)
            logger.info(
                "Shared quantum result: complete=%d/%d written=%d cached=%d tomb=%d fail=%d rate=%.1f/min; current=%s",
                plan.valid_cached + stats.new_results, stats.unique, stats.stored,
                stats.cached,
                stats.tombstoned, stats.failed, rate * 60,
                candidate.mol_id,
            )
            last_report_stored = stats.stored

    stats = service.calculate(
        candidate_rows,
        calculator=calculate_raw_quantum,
        force=args.force,
        retry_failed=args.retry_failed,
        limit=args.limit,
        progress_callback=_progress,
    )
    t1 = time.time()

    logger.info("=" * 60)
    logger.info("Shared quantum calculation complete")
    logger.info("  Requested / unique: %d / %d", stats.requested, stats.unique)
    logger.info("  Cached (existing): %d", stats.cached)
    logger.info("  Tombstoned:         %d", stats.tombstoned)
    logger.info("  Newly computed:     %d", stats.computed)
    logger.info("  Failed:             %d", stats.failed)
    logger.info("  Total shared cache: %d entries", SharedQuantumCache().count())
    logger.info("  Time:              %.0f min", (t1 - t0) / 60)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
