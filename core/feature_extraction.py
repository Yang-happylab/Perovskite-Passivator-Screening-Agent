# -*- coding: utf-8 -*-
"""
Raw Mordred, RDKit, and shared-quantum descriptor extraction.

Filtering, imputation, scaling, PCA, and model fitting belong to the saved
adaptive-PCA preprocessing contract, not this raw extraction boundary.
"""

import logging
import contextlib
import hashlib
import json
import os
import pickle
import sys
import time
import threading
import warnings
from math import ceil
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, rdMolDescriptors, AllChem
from rdkit import RDLogger
RDLogger.logger().setLevel(RDLogger.ERROR)
try:
    RDLogger._MutexAcquire()
    RDLogger.DisableLog('rdApp.error')
    RDLogger._MutexRelease()
except Exception:
    pass
from ..config import Config
from ..calibration.contracts import calibration_values_from_asset
from ..paths import calibration_asset_path, descriptor_cache_dir
from .descriptor_cache import RawDescriptorCache

logger = logging.getLogger(__name__)

np.seterr(over="ignore", under="ignore")


def load_active_xtb_dft_calibration(cfg: Config) -> dict:
    """Load the active xTB/DFT calibration assets for feature generation.

    Descriptor generation is the single application point for this correction.
    Both the compact electronic-property calibration and the extended Multiwfn
    calibration are merged so every caller of :class:`FeatureExtractor` gets
    the same DFT-equivalent feature definition.
    """
    if not getattr(cfg, "USE_XTB_CALIBRATION", False):
        return {}

    primary_path = getattr(cfg, "XTB_CALIBRATION_PATH", "") or str(
        calibration_asset_path("xtb_calibration.pkl")
    )
    calibration_paths = (
        (primary_path, "electronic"),
        (str(calibration_asset_path("calibration_extended.pkl")), "extended"),
    )
    calibration: dict = {}
    for path, expected_scope in calibration_paths:
        if not path or not os.path.isfile(path):
            continue
        try:
            with open(path, "rb") as handle:
                payload = pickle.load(handle)
        except (OSError, pickle.UnpicklingError, EOFError) as error:
            raise RuntimeError(
                f"Could not load xTB/DFT calibration asset {path}: {error}"
            ) from error
        try:
            values = calibration_values_from_asset(
                payload,
                source=path,
                expected_scope=expected_scope,
            )
        except ValueError as error:
            raise RuntimeError(str(error)) from error
        calibration.update(values)
    return calibration

try:
    import mordred as _mordred_package
    from mordred import Calculator as MordredCalculator, descriptors as mordred_descriptors
    MORDRED_AVAILABLE = True
    _MORDRED_VERSION = str(getattr(_mordred_package, "__version__", "unknown"))
except ImportError:
    MORDRED_AVAILABLE = False
    _MORDRED_VERSION = "unavailable"
    logger.warning("Mordred not installed. Install with: pip install mordred")

try:
    from rdkit.Chem.EState import EState as _EStateMod
    _ESTATE_AVAILABLE = True
except ImportError:
    _ESTATE_AVAILABLE = False


# Each thread owns a calculator: Mordred's mutable dependency cache must never
# be shared across molecules evaluated concurrently. Batches still use loky.
_MORDRED_LOCAL = threading.local()
_QUANTUM_ENTRY_UNSET = object()


def _file_signature(path: str) -> dict:
    if not path or not os.path.exists(path):
        return {"path": path or "", "exists": False}
    try:
        st = os.stat(path)
        return {
            "path": os.path.abspath(path),
            "exists": True,
            "mtime_ns": int(st.st_mtime_ns),
            "size": int(st.st_size),
        }
    except OSError:
        return {"path": path, "exists": False}


def _stable_hash(payload) -> str:
    blob = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _mordred_source_fingerprint(smiles: str, mol_3d=None) -> str:
    """Fingerprint the actual Mordred input without changing its stable slot."""
    payload: dict = {"smiles": str(smiles), "mode": "2d"}
    if mol_3d is not None:
        payload["mode"] = "3d"
        payload["atomic_numbers"] = [
            int(atom.GetAtomicNum()) for atom in mol_3d.GetAtoms()
        ]
        if mol_3d.GetNumConformers() > 0:
            conformer = mol_3d.GetConformer()
            payload["coordinates"] = [
                [
                    round(float(conformer.GetAtomPosition(index).x), 8),
                    round(float(conformer.GetAtomPosition(index).y), 8),
                    round(float(conformer.GetAtomPosition(index).z), 8),
                ]
                for index in range(mol_3d.GetNumAtoms())
            ]
        else:
            payload["coordinates"] = "missing"
    return _stable_hash(payload)


@contextlib.contextmanager
def _quiet_c_stderr():
    """Temporarily silence noisy C/C++ extension stderr output."""
    try:
        sys.stderr.flush()
        old_fd = os.dup(2)
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull_fd, 2)
        os.close(devnull_fd)
    except Exception:
        yield
        return
    try:
        yield
    finally:
        try:
            sys.stderr.flush()
            os.dup2(old_fd, 2)
            os.close(old_fd)
        except Exception:
            pass


def _get_mordred_calc():
    # Calculator mutates its dependency cache during every molecule call.
    # Process isolation alone does not protect concurrent service threads.
    calc = getattr(_MORDRED_LOCAL, "calculator", None)
    if calc is None and MORDRED_AVAILABLE:
        calc = MordredCalculator(mordred_descriptors)
        _MORDRED_LOCAL.calculator = calc
    return calc


def _get_3d_mol(smi: str, seed: int = 42):
    """Generate a low-energy 3D conformer via ETKDGv3 + MMFF94.

    Returns an RDKit Mol with 3D coordinates (hydrogens removed) suitable for
    Mordred 3D descriptors.  Returns None if embedding fails.

    Fast enough to run inline during descriptor extraction (~0.1 s/mol).
    """
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.numThreads = 0
    if AllChem.EmbedMolecule(mol, params) != 0:
        return None
    with _quiet_c_stderr():
        try:
            AllChem.MMFFOptimizeMolecule(mol)
        except Exception:
            pass
    mol = Chem.RemoveHs(mol)
    return mol


def _xyz_to_3d_mol(smi: str, xyz_path: str):
    """Build 3D RDKit mol from canonical SMILES (bond topology) + xTB XYZ (coordinates).

    Atom order in the XYZ file must match the order produced by
    Chem.MolFromSmiles(smi) + Chem.AddHs() — which is the case for molecules
    saved via optimize_from_conformers / calibrate.py.

    Only the first N_heavy atom coordinates are read from XYZ (RDKit canonical
    order places heavy atoms before hydrogens).  The returned mol has NO
    explicit hydrogens — Mordred's Calculator expects implicit H.

    Returns RDKit Mol (without hydrogens, with 3D conformer) on success,
    None on failure.
    """
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    n_heavy = mol.GetNumAtoms()

    try:
        with open(xyz_path, 'r') as f:
            lines = f.readlines()
        n_xyz = int(lines[0].strip())

        # Match only heavy atoms (RDKit canonical order: heavy first → H last)
        mol_symbols = [a.GetSymbol() for a in mol.GetAtoms()]
        xyz_symbols = [line.split()[0] for line in lines[2:2 + n_heavy]]
        if mol_symbols != xyz_symbols:
            logger.debug("XYZ symbol mismatch for %s", smi[:60])
            return None

        conf = Chem.Conformer(n_heavy)
        for i, line in enumerate(lines[2:2 + n_heavy]):
            parts = line.split()
            x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
            conf.SetAtomPosition(i, (x, y, z))
        mol.AddConformer(conf)
    except Exception as e:
        logger.debug("Failed to read XYZ for %s: %s", smi[:60], e)
        return None

    return mol


def _mordred_one(obj) -> dict:
    """Compute Mordred descriptors for a SMILES string or pre-built RDKit mol.

    When passed a SMILES string, builds a 2D mol (no hydrogens).
    When passed an RDKit Mol (with 3D coords), uses it directly — enabling
    Mordred's 3D descriptors (autocorrelation, MoRSE, WHIM, GETAWAY, etc.).
    """
    calc = _get_mordred_calc()
    if calc is None:
        return {}
    if isinstance(obj, str):
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(obj)
        if mol is None:
            return {}
        mol = Chem.RemoveHs(mol)
    else:
        mol = obj
    try:
        result = calc(mol)
    except Exception as e:
        smi_label = obj if isinstance(obj, str) else Chem.MolToSmiles(obj)
        logger.debug("Mordred failed for %s: %s", str(smi_label)[:60], e)
        return {}
    d = {}
    for desc in calc.descriptors:
        try:
            val = result[desc]
            if val is None:
                d[str(desc)] = np.nan
                continue
            try:
                d[str(desc)] = float(val)
            except (TypeError, ValueError):
                d[str(desc)] = np.nan
        except Exception:
            d[str(desc)] = np.nan
    return d


def _mordred_chunk_worker(inputs: list) -> list[dict]:
    """Compute one deterministic chunk with single-threaded native kernels."""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        with rdBase.BlockLogs():
            return [_mordred_one(obj) for obj in inputs]
    with threadpool_limits(limits=1), rdBase.BlockLogs():
        return [_mordred_one(obj) for obj in inputs]


def compute_mordred_batch(smiles_list: List[str],
                           n_jobs: int = 12,
                           batch_parallel_threshold: int = 64,
                           mols_3d: Optional[List] = None) -> pd.DataFrame:
    """Compute Mordred descriptors for a batch of molecules.

    Parallelised with bounded joblib processes when the batch is large enough
    to justify the overhead.  Work is sent in deterministic chunks so the
    1826-column result does not pay one IPC round trip per molecule.

    Args:
        smiles_list: SMILES strings.
        n_jobs: bounded process count. A negative value is capped at 12.
        batch_parallel_threshold: batches smaller than this run serially.
        mols_3d: optional list of pre-built RDKit Mol objects (same length
            as smiles_list), one per molecule.  When provided, Mordred computes
            3D descriptors using these coordinates; entries may be None for
            molecules where 3D embedding failed (2D-only fallback).
    """
    if not MORDRED_AVAILABLE:
        raise ImportError("Mordred is required. Install with: pip install mordred")

    if mols_3d is not None and len(mols_3d) == len(smiles_list):
        inputs = [mol if mol is not None else smi
                  for smi, mol in zip(smiles_list, mols_3d)]
    else:
        inputs = list(smiles_list)

    requested_workers = 12 if int(n_jobs) < 0 else int(n_jobs)
    workers = max(1, min(requested_workers, os.cpu_count() or 1, len(inputs) or 1))
    with _quiet_c_stderr():
        if len(inputs) < batch_parallel_threshold or workers == 1:
            rows = [_mordred_one(obj) for obj in inputs]
        else:
            try:
                from joblib import Parallel, delayed
                chunk_size = max(8, ceil(len(inputs) / (workers * 8)))
                chunks = [
                    inputs[start:start + chunk_size]
                    for start in range(0, len(inputs), chunk_size)
                ]
                logger.info(
                    "Mordred process pool: molecules=%d workers=%d chunks=%d",
                    len(inputs), workers, len(chunks),
                )
                parts = Parallel(
                    n_jobs=workers,
                    backend="loky",
                    batch_size=1,
                )(delayed(_mordred_chunk_worker)(chunk) for chunk in chunks)
                rows = [row for part in parts for row in part]
            except Exception as e:
                logger.warning("Mordred process pool failed (%s) - falling back to serial", e)
                rows = [_mordred_one(obj) for obj in inputs]

    df = pd.DataFrame(rows)
    n_3d = sum(1 for obj in inputs if not isinstance(obj, str))
    if n_3d > 0:
        logger.info("Mordred computed: %d molecules (%d with 3D coords), %d raw descriptors",
                    len(rows), n_3d, df.shape[1])
    else:
        logger.info("Mordred computed: %d molecules, %d raw descriptors",
                    len(rows), df.shape[1])
    return df


def compute_rdkit_2d_descriptors(smiles_list: List[str]) -> pd.DataFrame:
    """Fallback: compute RDKit 2D descriptors when Mordred is unavailable."""
    desc_list = [desc[0] for desc in Descriptors.descList]
    rows = []
    with _quiet_c_stderr():
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                rows.append({d: np.nan for d in desc_list})
                continue
            mol = Chem.RemoveHs(mol)
            d = {}
            for name, func in Descriptors.descList:
                try:
                    d[name] = func(mol)
                except Exception:
                    d[name] = np.nan
            rows.append(d)
    df = pd.DataFrame(rows)
    logger.info("RDKit 2D descriptors: %d molecules, %d descriptors",
                len(rows), df.shape[1])
    return df


def compute_rdkit_supplementary(smiles_list: List[str],
                                 head_types: Optional[np.ndarray] = None,
                                 cfg: Optional[Config] = None,
                                 quantum_overrides: Optional[List[Optional[dict]]] = None) -> pd.DataFrame:
    """Compute RDKit 2D supplementary descriptors.

    These supplement Mordred by adding electronic structure proxies,
    drug-likeness metrics, and custom cation volume descriptors.

    All column names prefixed with 'SUP_' to avoid collision with Mordred.

    Args:
        smiles_list: SMILES strings (already normalised, no explicit H)
        head_types:  Optional array of head type codes (1-4); enables VC/VT.
        quantum_overrides: Optional in-memory raw quantum records aligned with
            ``smiles_list``.  When supplied, no shared-cache lookup is made.
            This is reserved for non-persistent screening paths.
    """
    if quantum_overrides is not None and len(quantum_overrides) != len(smiles_list):
        raise ValueError("quantum_overrides must align one-to-one with smiles_list")
    # ── Covalent volumes for VC/VT (Å³) ──────────────────────────────
    _COV_RADII = {1:0.31, 5:0.84, 6:0.76, 7:0.71, 8:0.66, 9:0.57,
                  14:1.11, 15:1.07, 16:1.05, 17:1.02, 35:1.20, 53:1.39}

    def _covalent_volume(anum: int) -> float:
        r = _COV_RADII.get(anum, 0.76)
        return (4.0 / 3.0) * np.pi * r ** 3

    def _get_head_atom_indices(mol, head_type: int):
        """Return set of atom indices belonging to the cation head group."""
        from ..config import Config
        from ..generation.smiles_utils import get_cationic_head_matches
        head_smarts = getattr(cfg, "HEAD_SMARTS", None) if cfg is not None else None
        if head_smarts is None:
            head_smarts = Config().HEAD_SMARTS
        matches = get_cationic_head_matches(mol, head_smarts, head_type)
        if not matches:
            return set()
        # All atoms that participate in any SMARTS match
        head_set = set()
        for m in matches:
            head_set.update(m)
        return head_set
    rows = []
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            rows.append({})
            continue
        mol = Chem.RemoveHs(mol)
        d = {}

        # ── Group 1: Gasteiger charge statistics ──────────────────────
        try:
            AllChem.ComputeGasteigerCharges(mol)
            charges, heavy_charges = [], []
            n_charges, c_charges, o_charges = [], [], []
            for atom in mol.GetAtoms():
                try:
                    c = float(atom.GetDoubleProp('_GasteigerCharge'))
                    if np.isfinite(c):
                        charges.append(c)
                        anum = atom.GetAtomicNum()
                        if anum > 1:
                            heavy_charges.append(c)
                            if anum == 7:
                                n_charges.append(c)
                            elif anum == 6:
                                c_charges.append(c)
                            elif anum == 8:
                                o_charges.append(c)
                except (KeyError, ValueError):
                    pass

            if charges:
                d['SUP_charge_mean'] = float(np.mean(charges))
                d['SUP_charge_std'] = float(np.std(charges))
                d['SUP_charge_min'] = float(np.min(charges))
                d['SUP_charge_max'] = float(np.max(charges))
                d['SUP_charge_range'] = float(np.max(charges) - np.min(charges))
                d['SUP_charge_neg_frac'] = float(sum(1 for c in charges if c < 0) / len(charges))
            if heavy_charges:
                d['SUP_heavy_charge_mean'] = float(np.mean(heavy_charges))
                d['SUP_heavy_charge_std'] = float(np.std(heavy_charges))
                d['SUP_heavy_charge_min'] = float(np.min(heavy_charges))
                d['SUP_heavy_charge_max'] = float(np.max(heavy_charges))
                d['SUP_heavy_charge_range'] = float(np.max(heavy_charges) - np.min(heavy_charges))
            if n_charges:
                d['SUP_N_charge_mean'] = float(np.mean(n_charges))
                d['SUP_N_charge_std'] = float(np.std(n_charges))
                d['SUP_N_charge_min'] = float(np.min(n_charges))
                d['SUP_N_charge_max'] = float(np.max(n_charges))
            if c_charges:
                d['SUP_C_charge_mean'] = float(np.mean(c_charges))
                d['SUP_C_charge_std'] = float(np.std(c_charges))
                d['SUP_C_charge_min'] = float(np.min(c_charges))
                d['SUP_C_charge_max'] = float(np.max(c_charges))
            if o_charges:
                d['SUP_O_charge_mean'] = float(np.mean(o_charges))
                d['SUP_O_charge_min'] = float(np.min(o_charges))
                d['SUP_O_charge_max'] = float(np.max(o_charges))
        except Exception as _e:
            logger.debug("RDKit supplementary descriptor group failed for %s: %s",
                         smi[:40], _e)

        # ── Group 2: Crippen logP/MR decomposition ───────────────────
        try:
            crippen_logp, crippen_mr = rdMolDescriptors.CalcCrippenDescriptors(mol)
            d['SUP_Crippen_logP'] = crippen_logp
            d['SUP_Crippen_MR'] = crippen_mr
        except Exception as _e:
            logger.debug("RDKit supplementary descriptor group failed for %s: %s",
                         smi[:40], _e)

        # ── Group 3: BCUT2D eigenvalues ───────────────────────────────
        try:
            bcut = rdMolDescriptors.BCUT2D(mol)
            bcut_names = ['SUP_BCUT2D_MWHI', 'SUP_BCUT2D_MWLOW', 'SUP_BCUT2D_CHGHI',
                           'SUP_BCUT2D_CHGLO', 'SUP_BCUT2D_LOGPHI', 'SUP_BCUT2D_LOGPLOW',
                           'SUP_BCUT2D_MRHI', 'SUP_BCUT2D_MRLOW']
            for name, val in zip(bcut_names, bcut):
                d[name] = float(val)
        except Exception as _e:
            logger.debug("RDKit supplementary descriptor group failed for %s: %s",
                         smi[:40], _e)

        # ── Group 4: EState index summaries ────────────────────────────
        if _ESTATE_AVAILABLE:
            try:
                estate_indices = _EStateMod.EStateIndices(mol)
                if estate_indices:
                    d['SUP_EState_sum'] = float(sum(estate_indices))
                    d['SUP_EState_mean'] = float(np.mean(estate_indices))
                    d['SUP_EState_std'] = float(np.std(estate_indices))
                    d['SUP_EState_min'] = float(min(estate_indices))
                    d['SUP_EState_max'] = float(max(estate_indices))
                    d['SUP_EState_range'] = float(max(estate_indices) - min(estate_indices))
            except Exception:
                pass

        # ── Group 5: VSA descriptors from rdMolDescriptors ─────────────
        for calc_fn, prefix in [
            (rdMolDescriptors.PEOE_VSA_, 'SUP_PEOE_VSA'),
            (rdMolDescriptors.SlogP_VSA_, 'SUP_SlogP_VSA'),
            (rdMolDescriptors.SMR_VSA_, 'SUP_SMR_VSA'),
        ]:
            try:
                vsa_vals = calc_fn(mol)
                for j, v in enumerate(vsa_vals):
                    d[f'{prefix}{j+1}'] = float(v)
                d[f'{prefix}_total'] = float(sum(vsa_vals))
            except Exception:
                pass

# ── Group 6: Additional molecular-level descriptors ────────────
        for name, func in [
            ('SUP_NumValenceElectrons', Descriptors.NumValenceElectrons),
            ('SUP_NumRadicalElectrons', Descriptors.NumRadicalElectrons),
            ('SUP_FractionCSP3', Descriptors.FractionCSP3),
            ('SUP_HeavyAtomMolWt', Descriptors.HeavyAtomMolWt),
            ('SUP_TPSA', Descriptors.TPSA),
            ('SUP_MolLogP', Descriptors.MolLogP),
            ('SUP_MolMR', Descriptors.MolMR),
            ('SUP_NumHAcceptors', Descriptors.NumHAcceptors),
            ('SUP_NumHDonors', Descriptors.NumHDonors),
            ('SUP_NumAromaticRings', Descriptors.NumAromaticRings),
            ('SUP_NumAliphaticRings', Descriptors.NumAliphaticRings),
            ('SUP_RingCount', Descriptors.RingCount),
            ('SUP_NumRotatableBonds', Descriptors.NumRotatableBonds),
        ]:
            try:
                d[name] = func(mol)
            except Exception:
                d[name] = np.nan

        # ── Group 7: Constitutional / shape descriptors ────────────
        for name, func in [
            ('SUP_HeavyAtomCount', Descriptors.HeavyAtomCount),
            ('SUP_NHOHCount', Descriptors.NHOHCount),
            ('SUP_NOCount', Descriptors.NOCount),
            ('SUP_NumHeteroatoms', Descriptors.NumHeteroatoms),
            ('SUP_NumSaturatedRings', Descriptors.NumSaturatedRings),
            ('SUP_NumSaturatedHeterocycles', Descriptors.NumSaturatedHeterocycles),
            ('SUP_NumSaturatedCarbocycles', Descriptors.NumSaturatedCarbocycles),
            ('SUP_NumAromaticHeterocycles', Descriptors.NumAromaticHeterocycles),
            ('SUP_NumAromaticCarbocycles', Descriptors.NumAromaticCarbocycles),
            ('SUP_LabuteASA', Descriptors.LabuteASA),
            ('SUP_MaxEStateIndex', Descriptors.MaxEStateIndex),
            ('SUP_MinEStateIndex', Descriptors.MinEStateIndex),
            ('SUP_MaxAbsEStateIndex', Descriptors.MaxAbsEStateIndex),
            ('SUP_MinAbsEStateIndex', Descriptors.MinAbsEStateIndex),
            ('SUP_BalabanJ', Descriptors.BalabanJ),
            ('SUP_BertzCT', Descriptors.BertzCT),
        ]:
            try:
                d[name] = func(mol)
            except Exception:
                d[name] = np.nan

        # ── Group 8: 3D conformer generation + xTB optimization ────
        # Primary path: xTB geometry optimization (replaces AIMNet2+MMFF for 3D)
        # Shared cache: if raw quantum properties are pre-computed, load directly.
        # Fallback: AIMNet2 full optimization → MMFF94 → 3D descriptors
        mol_3d_built = False
        mol_no_h = mol
        xtb_ok = False

        if quantum_overrides is not None:
            cached = quantum_overrides[i]
            if not isinstance(cached, dict) or not cached:
                raise ValueError(f"Missing in-memory quantum override at row {i}")
        elif cfg is not None and getattr(cfg, 'USE_XTB_PROPERTIES', False):
            from ..generation.quantum_cache import lookup as xtb_cache_lookup
            cached = xtb_cache_lookup(smi)
            if not isinstance(cached, dict) or cached.get("status") == "failed":
                raise RuntimeError(
                    "Missing complete shared quantum result for "
                    f"{smi}. Populate it through the source list's shared "
                    "calculation entry before descriptor extraction. For an "
                    "experimental molecule run python -m "
                    "pool_bo.generation.experimental_library --ensure-quantum "
                    "--execute."
                )

        if quantum_overrides is not None or (
                cfg is not None and getattr(cfg, 'USE_XTB_PROPERTIES', False)):
            if cached:
                d.update(cached.get("d3d", {}))
                for key, val in cached.get("props", {}).items():
                    if isinstance(val, (int, float)) and np.isfinite(val):
                        d[f"SUP_{key}"] = float(val)
                xtb_ok = True
                mol_3d_built = True
                # 3D data came from either the formal shared cache or an
                # explicit in-memory screening record.  In both cases the
                # geometry descriptors are already present, so no fallback
                # embedding or quantum calculation is allowed here.

        if not mol_3d_built:
            # Fallback: ETKDG + AIMNet2/MMFF optimization
            try:
                mol = Chem.AddHs(mol)
                cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=20, randomSeed=42))
                if not cids:
                    AllChem.EmbedMolecule(mol, randomSeed=42)
                mol_3d_built = mol.GetNumConformers() > 0
            except Exception:
                pass
            if not mol_3d_built:
                try:
                    mol = Chem.AddHs(mol_no_h)
                    AllChem.EmbedMolecule(mol, useRandomCoords=True, randomSeed=42)
                    mol_3d_built = mol.GetNumConformers() > 0
                except Exception:
                    pass
            if mol_3d_built:
                try:
                    from ..quantum.aimnet2_opt import optimize_conformers_with_aimnet2
                    mol_aim = optimize_conformers_with_aimnet2(
                        mol, charge=1, device="cuda", max_steps=200, fmax=0.02)
                    if mol_aim is not None:
                        mol = mol_aim
                    else:
                        raise RuntimeError("AIMNet2 returned None")
                except Exception:
                    try:
                        AllChem.MMFFOptimizeMolecule(mol)
                    except Exception:
                        pass

        if not xtb_ok:
            try:
                mol = Chem.RemoveHs(mol)
            except Exception:
                pass

            if mol.GetNumConformers() > 0:
                for name, func in [
                    ('SUP_Asphericity', rdMolDescriptors.CalcAsphericity),
                    ('SUP_Eccentricity', rdMolDescriptors.CalcEccentricity),
                    ('SUP_RadiusOfGyration', rdMolDescriptors.CalcRadiusOfGyration),
                    ('SUP_InertialShapeFactor', rdMolDescriptors.CalcInertialShapeFactor),
                ]:
                    try:
                        d[name] = func(mol)
                    except Exception:
                        d[name] = np.nan

            if mol.GetNumConformers() > 0:
                try:
                    pmi1 = rdMolDescriptors.CalcPMI1(mol)
                    pmi2 = rdMolDescriptors.CalcPMI2(mol)
                    pmi3 = rdMolDescriptors.CalcPMI3(mol)
                    d['SUP_PMI1'] = pmi1
                    d['SUP_PMI2'] = pmi2
                    d['SUP_PMI3'] = pmi3
                    d['SUP_NPR1'] = rdMolDescriptors.CalcNPR1(mol)
                    d['SUP_NPR2'] = rdMolDescriptors.CalcNPR2(mol)
                    pmi_sum = max(pmi1 + pmi2 + pmi3, 1e-10)
                    d['SUP_PMI_ratio12'] = pmi1 / max(pmi2, 1e-10)
                    d['SUP_PMI_ratio13'] = pmi1 / max(pmi3, 1e-10)
                    d['SUP_PMI_ratio23'] = pmi2 / max(pmi3, 1e-10)
                    d['SUP_PMI_spherocity'] = 3.0 * min(pmi1, pmi2, pmi3) / pmi_sum
                    try:
                        d['SUP_MolVolume'] = AllChem.ComputeMolVolume(mol)
                    except Exception:
                        pass
                except Exception:
                    pass

            if mol.GetNumConformers() > 0:
                try:
                    conf = mol.GetConformer()
                    coords = np.array([list(conf.GetAtomPosition(a.GetIdx())) for a in mol.GetAtoms()])
                    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
                    d['SUP_3D_max_pair_dist'] = float(dmat.max())
                    don_idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() in (7, 8)]
                    acc_idx = [a.GetIdx() for a in mol.GetAtoms()
                               if a.GetAtomicNum() in (7, 8) and a.GetTotalNumHs(includeNeighbors=True) > 0]
                    if don_idx and acc_idx:
                        da_dists = []
                        for di in don_idx:
                            for ai in acc_idx:
                                if di != ai:
                                    da_dists.append(float(np.linalg.norm(coords[di] - coords[ai])))
                        if da_dists:
                            d['SUP_3D_donor_acceptor_dist_mean'] = float(np.mean(da_dists))
                            d['SUP_3D_donor_acceptor_dist_std'] = float(np.std(da_dists))
                            d['SUP_3D_donor_acceptor_dist_min'] = float(min(da_dists))
                    nplus_idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 7
                                 and a.GetFormalCharge() > 0]
                    cl_idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 17]
                    if nplus_idx and cl_idx:
                        d['SUP_3D_Nplus_Cl_dist'] = float(np.linalg.norm(coords[nplus_idx[0]] - coords[cl_idx[0]]))
                except Exception:
                    pass

        for name, func in [
            ('SUP_NumSpiroAtoms', rdMolDescriptors.CalcNumSpiroAtoms),
            ('SUP_NumBridgeheadAtoms', rdMolDescriptors.CalcNumBridgeheadAtoms),
            ('SUP_NumAmideBonds', rdMolDescriptors.CalcNumAmideBonds),
            ('SUP_NumHeterocycles', rdMolDescriptors.CalcNumHeterocycles),
            ('SUP_NumLipinskiHBA', rdMolDescriptors.CalcNumLipinskiHBA),
            ('SUP_NumLipinskiHBD', rdMolDescriptors.CalcNumLipinskiHBD),
        ]:
            try:
                d[name] = func(mol)
            except Exception:
                d[name] = np.nan

        # ── Group 9: QED (drug-likeness) ──────────────────────────
        try:
            from rdkit.Chem.QED import qed as _qed_func
            d['SUP_QED'] = _qed_func(mol)
        except Exception as _e:
            logger.debug("RDKit supplementary descriptor group failed for %s: %s",
                         smi[:40], _e)

        # ── Group 10: Dipole moment estimate (Gasteiger × 2D coords)
        try:
            conf = mol.GetConformer()
            dip = np.zeros(3)
            for atom in mol.GetAtoms():
                try:
                    q = float(atom.GetDoubleProp('_GasteigerCharge'))
                    if not np.isfinite(q):
                        continue
                    p = conf.GetAtomPosition(atom.GetIdx())
                    dip += q * np.array([p.x, p.y, p.z])
                except (KeyError, ValueError):
                    continue
            d['SUP_dipole_2d'] = float(np.linalg.norm(dip))
        except Exception as _e:
            logger.debug("RDKit supplementary descriptor group failed for %s: %s",
                         smi[:40], _e)

        # ── Group 11: Cation head / tail volume (VC / VT) ──────────
        if head_types is not None:
            ht = int(head_types[i])
            head_atoms = _get_head_atom_indices(mol, ht)
            if head_atoms:
                vc, vt = 0.0, 0.0
                for atom in mol.GetAtoms():
                    anum = atom.GetAtomicNum()
                    if anum == 17:  # ignore chloride anion
                        continue
                    vol = _covalent_volume(anum)
                    if atom.GetIdx() in head_atoms:
                        vc += vol
                    else:
                        vt += vol
                d['SUP_cation_head_volume'] = vc
                d['SUP_cation_tail_volume'] = vt

        rows.append(d)

    df = pd.DataFrame(rows)
    logger.info("RDKit supplementary descriptors: %d molecules, %d descriptors",
                len(rows), df.shape[1])
    return df


def _parallel_rdkit_supplementary_if_safe(
    smiles_list: List[str],
    head_types: np.ndarray,
    cfg: Config,
    quantum_entries: Optional[List[Optional[dict]]] = None,
) -> pd.DataFrame:
    """Compute cached-xTB supplementary features in deterministic thread batches.

    When xTB properties are enabled, every molecule must already have a shared
    raw-quantum result. Cached inputs are safe to process in parallel; a cache
    miss fails visibly in ``compute_rdkit_supplementary`` and never starts an
    on-demand quantum calculation.
    """
    n_items = len(smiles_list)
    requested_workers = int(getattr(cfg, "FEATURE_N_JOBS", -1))
    workers = min(8, os.cpu_count() or 1) if requested_workers < 0 else requested_workers
    workers = max(1, min(workers, n_items))
    min_batch = int(getattr(cfg, "SUPPLEMENTARY_PARALLEL_MIN_BATCH", 128))

    if quantum_entries is not None and len(quantum_entries) != n_items:
        raise ValueError("quantum_entries must align one-to-one with smiles_list")

    if n_items < min_batch or workers == 1 or not getattr(cfg, "USE_XTB_PROPERTIES", False):
        return compute_rdkit_supplementary(
            smiles_list,
            head_types=head_types,
            cfg=cfg,
            quantum_overrides=quantum_entries,
        )

    resolved_entries = quantum_entries
    if resolved_entries is None:
        try:
            from ..generation.quantum_cache import lookup as xtb_cache_lookup
            resolved_entries = [xtb_cache_lookup(smi) for smi in smiles_list]
        except Exception:
            resolved_entries = None
    cached_ready = (
        resolved_entries is not None
        and all(entry is not None for entry in resolved_entries)
    )
    if not cached_ready:
        logger.info(
            "RDKit supplementary kept serial: at least one molecule has no xTB cache entry"
        )
        return compute_rdkit_supplementary(smiles_list, head_types=head_types, cfg=cfg)

    from joblib import Parallel, delayed

    batch_size = (n_items + workers - 1) // workers
    batches = [
        (
            smiles_list[start:start + batch_size],
            head_types[start:start + batch_size],
            resolved_entries[start:start + batch_size],
        )
        for start in range(0, n_items, batch_size)
    ]
    logger.info(
        "RDKit supplementary: %d in-memory quantum records in %d thread batches",
        n_items, len(batches),
    )
    parts = Parallel(n_jobs=len(batches), prefer="threads")(
        delayed(compute_rdkit_supplementary)(
            batch_smiles,
            head_types=batch_heads,
            cfg=cfg,
            quantum_overrides=batch_entries,
        )
        for batch_smiles, batch_heads, batch_entries in batches
    )
    return pd.concat(parts, ignore_index=True)


class FeatureExtractor:
    """Extract raw named descriptors and apply current xTB/DFT projection."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._xtb_calibration = load_active_xtb_dft_calibration(cfg)
        self._descriptor_cache_dir = str(descriptor_cache_dir())
        self._raw_descriptor_cache: RawDescriptorCache | None = None
        self._raw_descriptor_cache_root = ""
        if self._xtb_calibration:
            logger.info(
                "Loaded xTB/DFT feature calibration: %d entries",
                len(self._xtb_calibration),
            )

    def set_xtb_calibration(self, calibration: dict):
        """Set the current label-keyed xTB-to-DFT affine corrections."""
        self._xtb_calibration = calibration

    def _apply_xtb_calibration_to_df(self, supp_df: pd.DataFrame) -> pd.DataFrame:
        """Apply xTB→DFT correction to SUP_* columns.

        Calibration is keyed by descriptor label (for example ``ESP_Vbar`` or
        ``HOMO``) and is applied at the single descriptor-projection boundary.
        """
        if self._xtb_calibration is None:
            return supp_df
        t0 = time.perf_counter()
        df = supp_df.copy()
        n_corrected = 0
        for label, params in self._xtb_calibration.items():
            if not params.get("calibrated", False):
                continue
            a, b = params["a"], params["b"]
            # Try multiple column name patterns
            for col_candidate in (f"SUP_xtb_{label}", f"SUP_mwfn_{label}", f"SUP_{label}"):
                if col_candidate in df.columns:
                    # Batched NumPy/Pandas arithmetic avoids one Python lambda
                    # call per molecule.  For a full 20K pool this is faster
                    # and safer than process-level parallelism for a tiny
                    # affine projection.
                    values = pd.to_numeric(df[col_candidate], errors="coerce")
                    df[col_candidate] = values * float(a) + float(b)
                    n_corrected += 1
                    break
        if n_corrected > 0:
            logger.info(
                "xTB/DFT calibration applied: %d columns, %d molecules, %.3fs (vectorized)",
                n_corrected,
                len(df),
                time.perf_counter() - t0,
            )
        return df

    def _descriptor_cache_namespace(self) -> dict:
        """Return the structure-only Mordred cache contract.

        This compatibility name intentionally excludes head definitions, xTB
        settings, and DFT calibration.  None of those inputs can alter a raw
        Mordred row.
        """
        return {
            "version": 7,
            "contract": "mordred_or_rdkit_raw_v3_thread_isolated_recomputed",
            "backend": "mordred" if MORDRED_AVAILABLE else "rdkit_2d_fallback",
            "mordred_version": _MORDRED_VERSION,
            "rdkit_version": str(rdBase.rdkitVersion),
        }

    def _mordred_cache_scope(self) -> str:
        return "mordred:" + _stable_hash(self._descriptor_cache_namespace())[:24]

    def _mordred_cache_key(
        self,
        smiles: str,
        head_type: int | None = None,
        *,
        input_mode: str = "2d",
    ) -> str:
        del head_type  # Raw Mordred values do not depend on the cation head label.
        return _stable_hash({
            "namespace": self._descriptor_cache_namespace(),
            "smiles": str(smiles),
            "input_mode": str(input_mode),
        })

    def _mordred_cache_path(
        self,
        smiles: str,
        head_type: int | None = None,
        *,
        input_mode: str = "2d",
    ) -> str:
        digest = self._mordred_cache_key(
            smiles, head_type, input_mode=input_mode,
        )
        return os.path.join(
            self._descriptor_cache_dir, "mordred", digest[:2], f"{digest}.pkl"
        )

    def _quantum_feature_signature(self, smiles: str, entry=_QUANTUM_ENTRY_UNSET) -> str:
        """Return a content hash for the current xTB/Multiwfn feature record."""
        if not getattr(self.cfg, "USE_XTB_PROPERTIES", False):
            return "xtb_disabled"
        if entry is _QUANTUM_ENTRY_UNSET:
            try:
                from ..generation.quantum_cache import lookup as xtb_cache_lookup
                entry = xtb_cache_lookup(smiles)
            except Exception:
                entry = None
        if not entry:
            return "xtb_unavailable"
        return _stable_hash({
            "head_type": entry.get("head_type", entry.get("head")),
            "status": entry.get("status"),
            "props": entry.get("props", {}),
            "d3d": entry.get("d3d", {}),
        })

    def _quantum_protocol_signature(self, entry=_QUANTUM_ENTRY_UNSET) -> str:
        """Return the raw quantum protocol identity, never a DFT-fit identity."""
        if not getattr(self.cfg, "USE_XTB_PROPERTIES", False):
            return "xtb_disabled"
        if isinstance(entry, dict) and entry.get("quantum_signature"):
            return str(entry["quantum_signature"])
        from ..generation.quantum_cache import current_quantum_signature
        return current_quantum_signature()

    def _supplementary_cache_namespace(self, quantum_protocol: str) -> dict:
        return {
            "version": 2,
            "contract": "rdkit_supplementary_raw_v2_stable_slot",
            "rdkit_version": str(rdBase.rdkitVersion),
            "use_xtb": bool(getattr(self.cfg, "USE_XTB_PROPERTIES", False)),
            "head_smarts": getattr(self.cfg, "HEAD_SMARTS", {}),
            "quantum_protocol": str(quantum_protocol),
        }

    def _supplementary_cache_scope(self, quantum_protocol: str) -> str:
        namespace = self._supplementary_cache_namespace(quantum_protocol)
        return "supplementary:" + _stable_hash(namespace)[:24]

    def _supplementary_cache_key(self, smiles: str, head_type: int,
                                 quantum_protocol: str) -> str:
        return _stable_hash({
            "namespace": self._supplementary_cache_namespace(quantum_protocol),
            "smiles": str(smiles),
            "head_type": int(head_type),
        })

    def _legacy_supplementary_cache_key_v1(
        self,
        smiles: str,
        head_type: int,
        quantum_feature_signature: str,
    ) -> str:
        return _stable_hash({
            "namespace": {
                "version": 1,
                "contract": "rdkit_supplementary_raw_v1",
                "use_xtb": bool(getattr(self.cfg, "USE_XTB_PROPERTIES", False)),
                "xtb_method": getattr(self.cfg, "XTB_METHOD", ""),
                "head_smarts": getattr(self.cfg, "HEAD_SMARTS", {}),
                "quantum_signature": str(quantum_feature_signature),
            },
            "smiles": str(smiles),
            "head_type": int(head_type),
        })

    def _supplementary_cache_path(self, smiles: str, head_type: int,
                                  quantum_protocol: str) -> str:
        digest = self._supplementary_cache_key(
            smiles, head_type, quantum_protocol,
        )
        return os.path.join(
            self._descriptor_cache_dir,
            "supplementary",
            digest[:2],
            f"{digest}.pkl",
        )

    def _legacy_supplementary_cache_path_v1(
        self,
        smiles: str,
        head_type: int,
        quantum_feature_signature: str,
    ) -> str:
        digest = self._legacy_supplementary_cache_key_v1(
            smiles, head_type, quantum_feature_signature,
        )
        return os.path.join(
            self._descriptor_cache_dir,
            "supplementary",
            digest[:2],
            f"{digest}.pkl",
        )

    def _get_raw_descriptor_cache(self) -> RawDescriptorCache:
        root = os.path.abspath(self._descriptor_cache_dir)
        if self._raw_descriptor_cache is None or self._raw_descriptor_cache_root != root:
            self._raw_descriptor_cache = RawDescriptorCache(
                root,
                io_workers=int(getattr(self.cfg, "DESCRIPTOR_CACHE_IO_WORKERS", 8)),
            )
            self._raw_descriptor_cache_root = root
        return self._raw_descriptor_cache

    @staticmethod
    def _load_cached_block(path: str):
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except FileNotFoundError:
            return None
        except Exception as e:
            logger.debug("Descriptor cache read failed for %s: %s", path, e)
            return None

    @staticmethod
    def _store_cached_block(path: str, row: dict) -> None:
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                pickle.dump(row, f, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as e:
            logger.debug("Descriptor cache write failed for %s: %s", path, e)

    def _extract_raw_descriptors(
        self,
        smiles_list: List[str],
        head_types: np.ndarray,
        mols_3d: Optional[List] = None,
        quantum_entries: Optional[List[Optional[dict]]] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Extract raw feature blocks with batched cache and quantum access.

        ``quantum_entries`` is an optional list already aligned to the input
        molecules.  Passing it avoids both the readiness lookup and the later
        supplementary-feature lookup opening SQLite once per molecule.
        """
        head_types = np.asarray(head_types, dtype=int)
        n_items = len(smiles_list)
        if len(head_types) != n_items:
            raise ValueError("head_types must align one-to-one with smiles_list")
        if mols_3d is not None and len(mols_3d) != n_items:
            raise ValueError("mols_3d must align one-to-one with smiles_list")
        if quantum_entries is not None and len(quantum_entries) != n_items:
            raise ValueError("quantum_entries must align one-to-one with smiles_list")

        use_cache = bool(getattr(self.cfg, "FEATURE_CACHE_ENABLED", True))
        mordred_keys: list[str] = []
        mordred_fingerprints: list[str] = []
        supp_keys: list[str] = []
        supp_fingerprints: list[str] = []
        supp_protocols: list[str] = []
        supp_alias_keys: list[str] = []
        supp_legacy_paths: list[str] = []
        for i, smi in enumerate(smiles_list):
            head_type = int(head_types[i])
            mol_3d = mols_3d[i] if mols_3d is not None else None
            input_mode = "3d" if mol_3d is not None else "2d"
            mordred_keys.append(
                self._mordred_cache_key(
                    smi, head_type, input_mode=input_mode,
                )
            )
            mordred_fingerprints.append(
                _mordred_source_fingerprint(smi, mol_3d)
            )
            quantum_entry = (
                quantum_entries[i]
                if quantum_entries is not None
                else _QUANTUM_ENTRY_UNSET
            )
            quantum_fingerprint = self._quantum_feature_signature(
                smi, entry=quantum_entry,
            )
            quantum_protocol = self._quantum_protocol_signature(quantum_entry)
            supp_protocols.append(quantum_protocol)
            supp_fingerprints.append(quantum_fingerprint)
            supp_keys.append(
                self._supplementary_cache_key(
                    smi, head_type, quantum_protocol,
                )
            )
            supp_alias_keys.append(
                self._legacy_supplementary_cache_key_v1(
                    smi, head_type, quantum_fingerprint,
                )
            )
            supp_legacy_paths.append(
                self._legacy_supplementary_cache_path_v1(
                    smi, head_type, quantum_fingerprint,
                )
            )

        distinct_protocols = sorted(set(supp_protocols))
        if len(distinct_protocols) > 1:
            raise ValueError(
                "Descriptor extraction cannot mix raw quantum protocols in one batch"
            )
        active_quantum_protocol = (
            distinct_protocols[0]
            if distinct_protocols
            else self._quantum_protocol_signature()
        )
        mordred_scope = self._mordred_cache_scope()
        supp_scope = self._supplementary_cache_scope(active_quantum_protocol)

        if use_cache:
            cache = self._get_raw_descriptor_cache()
            cache_lookup_started = time.perf_counter()
            logger.info(
                "Descriptor cache batch lookup started: molecules=%d schema=v3 stable slots",
                n_items,
            )
            mordred_rows = cache.load_many(
                "mordred",
                mordred_keys,
                source_fingerprints=mordred_fingerprints,
                contract_scope=mordred_scope,
            )
            supp_rows = cache.load_many(
                "supplementary",
                supp_keys,
                source_fingerprints=supp_fingerprints,
                contract_scope=supp_scope,
                alias_keys=supp_alias_keys,
                legacy_paths=supp_legacy_paths,
            )
            logger.info(
                "Descriptor cache batch lookup completed: molecules=%d elapsed=%.3fs",
                n_items,
                time.perf_counter() - cache_lookup_started,
            )
        else:
            cache = None
            mordred_rows = [None] * n_items
            supp_rows = [None] * n_items

        mordred_missing = [i for i, row in enumerate(mordred_rows) if row is None]
        supp_missing = [i for i, row in enumerate(supp_rows) if row is None]

        if mordred_missing:
            miss_smiles = [smiles_list[i] for i in mordred_missing]
            # Build 3D mols for Mordred 3D descriptors
            if mols_3d is not None:
                _miss_mols_3d = [mols_3d[i] for i in mordred_missing]
            else:
                _miss_mols_3d = None  # 2D-only fast path by default
            with _quiet_c_stderr():
                desc_miss = self.extract_mordred_or_rdkit(miss_smiles, mols_3d=_miss_mols_3d)
            computed_rows: list[dict] = []
            for j, pos in enumerate(mordred_missing):
                row = desc_miss.iloc[j].to_dict()
                mordred_rows[pos] = row
                computed_rows.append(row)
            if cache is not None:
                cache.store_many(
                    "mordred",
                    [mordred_keys[pos] for pos in mordred_missing],
                    computed_rows,
                    source_fingerprints=[
                        mordred_fingerprints[pos] for pos in mordred_missing
                    ],
                    contract_scope=mordred_scope,
                )

        if supp_missing:
            miss_smiles = [smiles_list[i] for i in supp_missing]
            miss_heads = head_types[supp_missing]
            miss_quantum_entries = (
                [quantum_entries[i] for i in supp_missing]
                if quantum_entries is not None
                else None
            )
            with _quiet_c_stderr():
                supp_miss = _parallel_rdkit_supplementary_if_safe(
                    miss_smiles,
                    head_types=miss_heads,
                    cfg=self.cfg,
                    quantum_entries=miss_quantum_entries,
                )
            computed_rows = []
            for j, pos in enumerate(supp_missing):
                row = supp_miss.iloc[j].to_dict()
                supp_rows[pos] = row
                computed_rows.append(row)
            if cache is not None:
                cache.store_many(
                    "supplementary",
                    [supp_keys[pos] for pos in supp_missing],
                    computed_rows,
                    source_fingerprints=[
                        supp_fingerprints[pos] for pos in supp_missing
                    ],
                    contract_scope=supp_scope,
                )

        if use_cache:
            logger.info(
                "Descriptor cache: Mordred %d hit / %d miss; supplementary %d hit / %d miss",
                len(smiles_list) - len(mordred_missing), len(mordred_missing),
                len(smiles_list) - len(supp_missing), len(supp_missing),
            )

        desc_df = pd.DataFrame(mordred_rows)
        raw_supp_df = pd.DataFrame(supp_rows)
        # Keep the persistent cache independent from DFT/xTB calibration.  This
        # is deliberately after all cache reads: only this inexpensive in-memory
        # projection changes when calibration assets are updated.
        supp_df = self._apply_xtb_calibration_to_df(raw_supp_df)
        return desc_df, supp_df

    def extract_raw_descriptors_from_memory(
        self,
        smiles_list: List[str],
        head_types: np.ndarray,
        quantum_entries: List[dict],
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Build model inputs from explicit non-persistent quantum records.

        This method intentionally bypasses both descriptor-cache persistence
        and ``shared_quantum_cache.sqlite``.  It exists for bounded screening
        services whose raw quantum fields and geometry descriptors live only
        for the duration of the request.
        """
        if len(smiles_list) != len(quantum_entries):
            raise ValueError("quantum_entries must align one-to-one with smiles_list")
        head_types = np.asarray(head_types, dtype=int)
        if len(head_types) != len(smiles_list):
            raise ValueError("head_types must align one-to-one with smiles_list")
        with _quiet_c_stderr():
            desc_df = self.extract_mordred_or_rdkit(smiles_list, mols_3d=None)
            raw_supp_df = compute_rdkit_supplementary(
                smiles_list,
                head_types=head_types,
                cfg=self.cfg,
                quantum_overrides=quantum_entries,
            )
        return desc_df, self._apply_xtb_calibration_to_df(raw_supp_df)

    def extract_mordred_or_rdkit(self, smiles_list: List[str],
                                    mols_3d: Optional[List] = None) -> pd.DataFrame:
        """Compute descriptors using Mordred if available, else RDKit.

        When mols_3d is provided (list of RDKit Mol objects, same length as
        smiles_list), Mordred uses the 3D coordinates to compute 3D descriptors
        (autocorrelation, MoRSE, WHIM, GETAWAY, etc.).  MOLS_3d entries may be
        None for molecules where embedding failed (2D-only fallback).
        """
        if MORDRED_AVAILABLE:
            n_jobs = getattr(
                self.cfg,
                "MORDRED_PROCESS_WORKERS",
                getattr(self.cfg, "FEATURE_N_JOBS", 12),
            )
            return compute_mordred_batch(smiles_list, n_jobs=n_jobs, mols_3d=mols_3d)
        else:
            logger.warning("Mordred unavailable, using RDKit 2D descriptors as fallback")
            return compute_rdkit_2d_descriptors(smiles_list)
