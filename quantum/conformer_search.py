# -*- coding: utf-8 -*-
"""
Conformer utilities: head-group torsion enumeration, C-N rotamer enumeration,
and TFD+RMSD two-level clustering.

Used by generate_relaxed_conformers() in xtb_properties.py for the
batch AIMNet2 energy → TFD/RMSD clustering pipeline.
"""

import logging

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign, TorsionFingerprints

logger = logging.getLogger(__name__)

_DEFAULT_SEEDS = [42, 142, 242, 342]


def _pick_substituent(atom, exclude_idx):
    """Pick the best substituent atom for a torsion quartet.

    Prefers H (light, most rotatable), then non-H atoms.
    Returns atom index or None.
    """
    hs = [n.GetIdx() for n in atom.GetNeighbors()
          if n.GetIdx() != exclude_idx and n.GetAtomicNum() == 1]
    if hs:
        return hs[0]
    others = [n.GetIdx() for n in atom.GetNeighbors()
              if n.GetIdx() != exclude_idx]
    return others[0] if others else None


def _enumerate_cn_rotamers(mol_h, angles=(180, 90)):
    """Generate conformers by rotating ALL C-N bonds (single + partial double).

    For each existing conformer and each C-N bond (any bond type between
    C and N), creates new conformers by rotating the X-C-N-Y dihedral
    by each specified angle.  Works for both single and conjugated
    (partial double) C-N bonds — the latter are especially important
    for guanidinium and biguanidinium where π-conjugation creates
    rotational barriers that ETKDG cannot cross.

    Conformers are processed in parallel via ThreadPoolExecutor:
    each thread gets a local copy of mol_h with a subset of conformers,
    runs the enumeration independently, and returns new conformer
    positions.  The main thread appends all results sequentially.

    Args:
        mol_h: RDKit Mol with explicit H and multiple conformers.
        angles: tuple of rotation angles in degrees (e.g. (180, 90)).

    Returns:
        mol_h (mutated in place) with appended conformers.
    """
    from concurrent.futures import ThreadPoolExecutor

    # Find all C-N bonds (topology lookup, shared across all conformers)
    cn_bonds = []
    for bond in mol_h.GetBonds():
        a1, a2 = bond.GetBeginAtom(), bond.GetEndAtom()
        if {a1.GetAtomicNum(), a2.GetAtomicNum()} == {6, 7}:
            c_atom = a1 if a1.GetAtomicNum() == 6 else a2
            n_atom = a2 if a1.GetAtomicNum() == 6 else a1
            x_idx = _pick_substituent(c_atom, n_atom.GetIdx())
            y_idx = _pick_substituent(n_atom, c_atom.GetIdx())
            if x_idx is not None and y_idx is not None:
                cn_bonds.append((x_idx, c_atom.GetIdx(), n_atom.GetIdx(), y_idx))

    if not cn_bonds:
        return mol_h

    n_existing = mol_h.GetNumConformers()
    n_threads = min(4, n_existing)

    # ── Worker function (runs in thread) ──
    def _enum_batch(cid_range):
        """Enumerate from conformers in cid_range; return list of new Conformer objects."""
        local_mol = Chem.RWMol(mol_h)
        local_mol.RemoveAllConformers()
        for cid in cid_range:
            local_mol.AddConformer(mol_h.GetConformer(cid), assignId=True)

        # Enumerate on local mol
        n_before = len(cid_range)
        for local_cid in range(n_before):
            for x, c, n, y in cn_bonds:
                for angle in angles:
                    if angle == 0:
                        continue
                    try:
                        conf = local_mol.GetConformer(local_cid)
                        current = AllChem.GetDihedralDeg(conf, x, c, n, y)
                        new_angle = current + angle
                        local_mol.AddConformer(conf, assignId=True)
                        new_cid = local_mol.GetNumConformers() - 1
                        AllChem.SetDihedralDeg(local_mol.GetConformer(new_cid),
                                               x, c, n, y, new_angle)
                    except Exception:
                        pass

        # Return new Conformer objects (indices >= n_before)
        return [local_mol.GetConformer(cid)
                for cid in range(n_before, local_mol.GetNumConformers())]

    # ── Split conformer indices into batches ──
    chunk_size = max(1, n_existing // n_threads)
    batches = []
    for i in range(0, n_existing, chunk_size):
        batches.append(list(range(i, min(i + chunk_size, n_existing))))

    # ── Parallel enumeration ──
    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        futures = [ex.submit(_enum_batch, batch) for batch in batches]
        for fut in futures:  # preserve submission order for reproducibility
            for conf in fut.result():
                mol_h.AddConformer(conf, assignId=True)

    return mol_h

# SMARTS for identifying key torsions to enumerate (head 3 guanidinium, head 4 biguanidinium)
# Atom indices in the match define the torsion quartet to rotate
_HEAD_TORSION_SMARTS = {
    # Guanidinium: rotate the two N-C bonds around the central C
    # SMARTS: N-C(=NH2+)-N, torsion: rotate each N substituent around its N-C bond
    3: [
        # Nα-C(=NH2+) bond: rotate Nα substituent (atoms: H-Nα-C-Nβ)
        ("[H][NH1+0,N+]-[C](=[N+])-[N]", (0, 1, 3, None)),
        # C-Nβ bond: rotate Nβ substituent (atoms: Nα-C-Nβ-H)
        ("[N]-[C](=[N+])-[NH1+0,N+][H]", (0, 1, 2, 3)),
    ],
    # Biguanidinium: rotate bridge N and terminal NH2 groups
    # SMARTS: N-C(=N)-N-C(=N)-N, torsion: flip the two halves
    4: [
        # Bridge N-C bond (first half): atoms C1-Nbridge-C2-Nterm2
        ("[NH1+0]-[C](=[NH1+0])-[NH1+0]-[C](=[NH1+0])-[NH1+0]", (0, 1, 2, 3)),
        # Bridge N-C bond (second half)
        ("[NH1+0]-[C](=[NH1+0])-[NH1+0]-[C](=[NH1+0])-[NH1+0]", (1, 2, 3, 4)),
    ],
}


def _detect_head_type(mol_no_h: Chem.Mol, smiles: str) -> int:
    """Detect the highest-priority cationic head with shared rules."""
    from ..config import Config
    from ..generation.smiles_utils import classify_head_type

    mol_for_match = Chem.MolFromSmiles(smiles)
    if mol_for_match is None:
        mol_for_match = mol_no_h
    return int(
        classify_head_type("", Config().HEAD_SMARTS, mol=mol_for_match) or 0
    )


def _enumerate_head_torsions(mol_h: Chem.Mol, head_type: int) -> Chem.Mol:
    """Inject conformers with flipped key head-group torsions.

    For guanidinium/biguanidinium, certain dihedral rotations around
    conjugated C-N bonds have high barriers (~10-20 kcal/mol) that
    ETKDG/AIMNet2 cannot cross.  We explicitly flip these dihedrals
    to explore the other side of the conjugated plane.

    Args:
        mol_h: RDKit Mol with multiple conformers and explicit H.
        head_type: 1-4.

    Returns:
        Same mol_h (mutated in place) with new conformers appended.
    """
    if head_type not in _HEAD_TORSION_SMARTS:
        return mol_h

    tfd_specs = _HEAD_TORSION_SMARTS[head_type]

    n_existing = mol_h.GetNumConformers()
    for cid in range(n_existing):
        for smarts, (i0, i1, i2, i3) in tfd_specs:
            try:
                pat = Chem.MolFromSmarts(smarts)
                if pat is None:
                    continue
                matches = mol_h.GetSubstructMatches(pat, uniquify=False)
                if not matches:
                    continue
                match = matches[0]  # use first match
                if len(match) < 4:
                    continue

                a0, a1, a2 = int(match[i0]), int(match[i1]), int(match[i2])

                # i3 may be None (choose any H on the terminal atom)
                if i3 is not None and i3 < len(match):
                    a3 = int(match[i3])
                else:
                    # Pick the first terminal H attached to a2
                    terminal_hs = [n.GetIdx() for n in mol_h.GetAtomWithIdx(a2).GetNeighbors()
                                   if n.GetAtomicNum() == 1]
                    if not terminal_hs:
                        continue
                    a3 = terminal_hs[0]

                # Create flipped version
                conf = mol_h.GetConformer(cid)
                current_angle = AllChem.GetDihedralDeg(conf, a0, a1, a2, a3)
                new_angle = current_angle + 180.0

                mol_h.AddConformer(conf, assignId=True)
                new_cid = mol_h.GetNumConformers() - 1
                AllChem.SetDihedralDeg(mol_h.GetConformer(new_cid), a0, a1, a2, a3, new_angle)
            except Exception:
                pass

    return mol_h


def _cluster_tfd_rmsd(
    mols_and_energies: list,
    tfd_threshold: float = 0.1,
    rmsd_threshold: float = 0.3,
) -> list:
    """Two-level clustering: TFD (torsion states) then RMSD (geometry).

    TFD separates conformers with different torsion patterns.
    RMSD removes near-duplicates within each torsion family.
    Both greedily keep the lowest-energy conformer per cluster.

    Returns deduplicated list of (mol, energy) tuples.
    """
    n = len(mols_and_energies)
    if n <= 1:
        return mols_and_energies

    # Sort by energy (lowest first)
    indexed = sorted(enumerate(mols_and_energies),
                     key=lambda x: x[1][1] if x[1][1] is not None else float("inf"))

    # Pre-compute heavy-atom-only mols for RMSD
    heavy_mols = []
    for _, (mol, _) in indexed:
        mol_no_h = Chem.RemoveHs(Chem.Mol(mol))
        heavy_mols.append(mol_no_h)

    # Greedy clustering: two-level check (TFD first, then RMSD)
    cluster_centroids = []  # list of rank (index into indexed / heavy_mols)
    cluster_members = {}     # centroid_orig_idx → [member orig indices]

    for rank, (orig_idx, (mol, energy)) in enumerate(indexed):
        added = False
        mol_heavy = heavy_mols[rank]  # pre-computed, reuse for TFD and RMSD
        for centroid_rank in cluster_centroids:
            c_mol = indexed[centroid_rank][1][0]
            c_heavy = heavy_mols[centroid_rank]  # O(1) lookup

            # TFD check: torsion fingerprint deviation
            try:
                tfd = TorsionFingerprints.GetTFDBetweenConformers(
                    mol_heavy, [0], [c_heavy.GetConformer().GetId()]
                )[0]
            except Exception:
                tfd = float("inf")

            if tfd > tfd_threshold:
                continue

            # RMSD check: geometry similarity within same torsion family
            try:
                rmsd = rdMolAlign.GetBestRMS(mol_heavy, c_heavy)
            except Exception:
                rmsd = float("inf")

            if rmsd < rmsd_threshold:
                centroid_orig_idx = indexed[centroid_rank][0]
                if centroid_orig_idx not in cluster_members:
                    cluster_members[centroid_orig_idx] = [orig_idx]
                else:
                    cluster_members[centroid_orig_idx].append(orig_idx)
                added = True
                break

        if not added:
            cluster_centroids.append(rank)  # store rank, not orig_idx

    result = [indexed[r][1] for r in sorted(cluster_centroids)]

    logger.info("TFD+RMSD clustering: %d → %d (TFD=%.2f, RMSD=%.2f Å)",
                n, len(result), tfd_threshold, rmsd_threshold)

    return result
