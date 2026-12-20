# -*- coding: utf-8 -*-
"""
AIMNet2-based conformer generation and geometry optimization.

Replaces MMFF94 optimization with neural network potential (DFT accuracy).
Uses ASE L-BFGS for relaxation. Falls back to MMFF94 on any failure.

Usage:
    from pool_bo.aimnet2_opt import optimize_with_aimnet2
    mol_opt, energy = optimize_with_aimnet2(mol, charge=1)
""" 

import logging

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem

logger = logging.getLogger(__name__)

_AIMNET2_AVAILABLE = False
_CALCULATOR = None  # cached global calculator (GPU-loaded once)

try:
    from ase import Atoms
    from ase.optimize import LBFGS
    _ASE_AVAILABLE = True
except ImportError:
    _ASE_AVAILABLE = False
    logger.warning("ASE not installed. AIMNet2 optimization unavailable.")


def _get_calculator(device: str = "cuda"):
    """Lazily load AIMNet2 calculator (GPU singleton)."""
    global _CALCULATOR, _AIMNET2_AVAILABLE
    if _CALCULATOR is not None:
        return _CALCULATOR
    try:
        from aimnet2calc.aimnet2ase import AIMNet2ASE
        _CALCULATOR = AIMNet2ASE("aimnet2")
        _AIMNET2_AVAILABLE = True
        logger.info("AIMNet2 calculator loaded (device: %s)", device)
        return _CALCULATOR
    except ImportError:
        _AIMNET2_AVAILABLE = False
        logger.warning("aimnet2calc not installed. AIMNet2 optimization unavailable.")
        return None
    except Exception as e:
        _AIMNET2_AVAILABLE = False
        logger.warning("Failed to load AIMNet2: %s", e)
        return None


def rdkit_to_ase(mol: Chem.Mol, charge: int = 1, mult: int = 1) -> Atoms:
    """Convert RDKit molecule with conformer to ASE Atoms."""
    conf = mol.GetConformer()
    n_atoms = mol.GetNumAtoms()
    symbols = []
    positions = []
    for i in range(n_atoms):
        atom = mol.GetAtomWithIdx(i)
        symbols.append(atom.GetSymbol())
        pos = conf.GetAtomPosition(i)
        positions.append([pos.x, pos.y, pos.z])
    atoms = Atoms(symbols=symbols, positions=positions)
    return atoms


def ase_to_rdkit(atoms: Atoms, template_mol: Chem.Mol) -> Chem.Mol:
    """Update RDKit molecule conformer from ASE Atoms positions."""
    positions = atoms.get_positions()
    mol = Chem.RWMol(template_mol)
    conf = mol.GetConformer()
    for i in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(i, positions[i].tolist())
    return mol.GetMol()


def optimize_with_aimnet2(
    mol: Chem.Mol,
    charge: int = 1,
    device: str = "cuda",
    max_steps: int = 200,
    fmax: float = 0.02,
    return_energy: bool = False,
):
    """Optimize RDKit molecule geometry with AIMNet2 + L-BFGS.

    Args:
        mol: RDKit molecule with at least one conformer.
        charge: Total molecular charge (1 for all our cations).
        device: "cuda" or "cpu".
        max_steps: Max L-BFGS iterations.
        fmax: Force convergence threshold (eV/Å).
        return_energy: If True, return (mol, energy_ev). Else return None on failure.

    Returns:
        Optimized RDKit mol with updated conformer positions, or
        None if optimization failed and return_energy is False.
        If return_energy is True, returns (mol_opt, energy_ev) on success,
        (None, None) on failure.
    """
    global _AIMNET2_AVAILABLE
    if not _ASE_AVAILABLE:
        logger.debug("ASE not available, skipping AIMNet2 optimization")
        return (None, None) if return_energy else None
    calc = _get_calculator(device)
    if not _AIMNET2_AVAILABLE or calc is None:
        return (None, None) if return_energy else None

    try:
        atoms = rdkit_to_ase(mol, charge=charge)
        atoms.calc = calc
        opt = LBFGS(atoms, logfile=None)
        with torch.no_grad():
            opt.run(fmax=fmax, steps=max_steps)

        # Verify convergence
        forces = atoms.get_forces()
        fmax_actual = np.sqrt((forces ** 2).sum(axis=1)).max()
        if fmax_actual > fmax * 5:
            logger.debug("AIMNet2 optimization did not converge: fmax=%.3f > %.3f",
                        fmax_actual, fmax * 5)
            if not return_energy:
                return None
            return (None, None)

        mol_opt = ase_to_rdkit(atoms, mol)
        energy = float(atoms.get_potential_energy()) if return_energy else None
        return (mol_opt, energy) if return_energy else mol_opt

    except Exception as e:
        logger.debug("AIMNet2 optimization failed: %s", e)
        return (None, None) if return_energy else None


def optimize_conformers_with_aimnet2(
    mol: Chem.Mol,
    charge: int = 1,
    device: str = "cuda",
    max_steps: int = 200,
    fmax: float = 0.02,
):
    """Optimize ALL conformers with AIMNet2, return the lowest-energy one.

    Args:
        mol: RDKit molecule with one or more conformers (e.g. from EmbedMultipleConfs).
        charge: Total molecular charge.
        device: "cuda" or "cpu".
        max_steps: Max L-BFGS iterations per conformer.
        fmax: Force convergence threshold.

    Returns:
        Optimized RDKit mol with best conformer, or None on failure.
    """
    n_confs = mol.GetNumConformers()
    if n_confs == 0:
        return None

    best_mol = None
    best_energy = float("inf")

    for cid in range(min(n_confs, 5)):  # optimize at most 5 conformers
        mol_single = Chem.Mol(mol)
        mol_single.RemoveAllConformers()
        mol_single.AddConformer(mol.GetConformer(cid), assignId=True)

        result = optimize_with_aimnet2(
            mol_single, charge=charge, device=device,
            max_steps=max_steps, fmax=fmax, return_energy=True)
        mol_opt, energy = result
        if mol_opt is not None and energy is not None and energy < best_energy:
            best_energy = energy
            best_mol = mol_opt

    return best_mol


def _aimnet2_chunk(mols, charge, n_atoms, numbers_np, base):
    """Evaluate AIMNet2 energy for a single batch chunk (≤ chunk_size conformers)."""
    coords_list = []
    for mol in mols:
        conf = mol.GetConformer()
        pos = np.array([list(conf.GetAtomPosition(i)) for i in range(n_atoms)], dtype=np.float32)
        coords_list.append(pos)

    coords = torch.as_tensor(np.stack(coords_list), device=base.device)
    B = coords.shape[0]
    numbers = torch.as_tensor(numbers_np, device=base.device).unsqueeze(0).expand(B, -1)
    charge_t = torch.full((B,), float(charge), dtype=torch.float32, device=base.device)
    mult_t = torch.ones(B, dtype=torch.float32, device=base.device)

    try:
        result = base({'coord': coords, 'numbers': numbers,
                       'charge': charge_t, 'mult': mult_t})
        energy = result['energy'].detach().cpu().numpy()
        del coords, numbers, charge_t, mult_t, result
        torch.cuda.empty_cache()
        return energy.ravel()
    except Exception as e:
        logger.debug("Batch AIMNet2 energy failed: %s", e)
        del coords, numbers, charge_t, mult_t
        torch.cuda.empty_cache()
        return np.full(len(mols), np.inf)


def batch_aimnet2_energies(mols: list, charge: int = 1,
                           chunk_size: int = 0) -> np.ndarray:
    """Evaluate AIMNet2 energy for multiple conformers of the SAME molecule.

    Automatically chunks large batches to avoid GPU OOM on smaller VRAM cards.
    Chunk size can be overridden via config (AIMNET2_BATCH_CHUNK_SIZE).

    Args:
        mols: list of RDKit Mol objects, same molecule, different conformers.
              Each must have exactly one conformer with the same number of atoms.
        charge: total molecular charge (1 for cations).
        chunk_size: max conformers per GPU call. 0 = auto-detect from config,
                    negative = no chunking (full batch).

    Returns:
        np.ndarray of shape (len(mols),) with energy in eV per conformer.
        np.inf for any conformer that fails.
    """
    calc = _get_calculator("cuda")
    if not _AIMNET2_AVAILABLE or calc is None:
        return np.full(len(mols), np.inf)

    if not mols:
        return np.array([])

    # Read chunk size from config if not explicitly provided
    if chunk_size == 0:
        try:
            from ..config import Config
            chunk_size = Config().AIMNET2_BATCH_CHUNK_SIZE
        except Exception:
            chunk_size = 0  # fall through to no chunking

    n_atoms = mols[0].GetNumAtoms()
    numbers_np = np.array([mols[0].GetAtomWithIdx(i).GetAtomicNum()
                          for i in range(n_atoms)], dtype=np.int64)
    base = calc.base_calc

    if chunk_size <= 0 or len(mols) <= chunk_size:
        return _aimnet2_chunk(mols, charge, n_atoms, numbers_np, base)

    # Chunked inference for large batches
    energies = []
    for i in range(0, len(mols), chunk_size):
        chunk = mols[i:i + chunk_size]
        e = _aimnet2_chunk(chunk, charge, n_atoms, numbers_np, base)
        energies.append(e)
    return np.concatenate(energies)
