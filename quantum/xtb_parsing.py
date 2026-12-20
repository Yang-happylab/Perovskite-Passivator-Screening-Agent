# -*- coding: utf-8 -*-
"""Parse xTB and Multiwfn standard output and auxiliary files."""

import logging
import math
import re
from collections.abc import Iterable, Sequence

import numpy as np

logger = logging.getLogger(__name__)


# ── xTB stdout orbital-table parsing ────────────────────────────────────────

_ORBITAL_TABLE_RE = re.compile(
    r"#\s+Occupation\s+Energy/Eh\s+Energy/eV\n(.*?)(?=\n\s*\n|\Z)",
    re.DOTALL,
)
_ORBITAL_LINE_RE = re.compile(
    r"\s*(\d+)\s+(\d+\.\d+)?\s+([-\d\.]+)\s+([-\d\.]+)\s*(?:\(.*?\))?"
)

# Frontier quantities in the native orbital table.
STDOUT_ORBITAL_KEYS = frozenset({
    "xtb_HOMO", "xtb_LUMO", "xtb_Gap",
    "xtb_HOMO_m1", "xtb_HOMO_m2",
    "xtb_LUMO_p1", "xtb_LUMO_p2",
    "xtb_Fermi", "xtb_Electrophilicity",
})


def parse_orbital_eigenvalues_from_stdout(stdout_text: str) -> dict:
    """Parse HOMO/LUMO/frontier eigenvalues from the xTB stdout orbital table.

    xTB 6.7.1 prints a final orbital table like::

             #    Occupation            Energy/Eh            Energy/eV
      -------------------------------------------------------------
             7        2.0000           -0.4999822             -13.6052 (HOMO)
             8                         -0.0738827              -2.0105 (LUMO)

    Returns a dict with xtb_HOMO, xtb_LUMO, xtb_Gap, xtb_Fermi,
    xtb_Electrophilicity, and (where available) HOMO-1/-2 and LUMO+1/+2.
    Empty dict if the table is missing or unparseable.
    """
    tables = list(_ORBITAL_TABLE_RE.finditer(stdout_text))
    if not tables:
        return {}

    block = tables[-1].group(1)
    energies_ev = []
    occupations = []
    for line in block.splitlines():
        m = _ORBITAL_LINE_RE.match(line)
        if not m:
            continue
        try:
            occ_str = m.group(2)
            occ = float(occ_str) if occ_str else 0.0
            ev = float(m.group(4))
            energies_ev.append(ev)
            occupations.append(occ)
        except (ValueError, IndexError):
            continue

    if not energies_ev:
        return {}

    energies_ev = np.array(energies_ev, dtype=float)
    occupations = np.array(occupations, dtype=float)
    occ_mask = occupations > 0.5
    occ_e = np.sort(energies_ev[occ_mask])[::-1]
    unocc_e = np.sort(energies_ev[~occ_mask])

    if len(occ_e) == 0 or len(unocc_e) == 0:
        return {}

    result = {
        "xtb_HOMO": float(occ_e[0]),
        "xtb_LUMO": float(unocc_e[0]),
    }
    for rank, key in [(2, "xtb_HOMO_m1"), (3, "xtb_HOMO_m2")]:
        if len(occ_e) >= rank:
            result[key] = float(occ_e[rank - 1])
    for rank, key in [(2, "xtb_LUMO_p1"), (3, "xtb_LUMO_p2")]:
        if len(unocc_e) >= rank:
            result[key] = float(unocc_e[rank - 1])

    homo, lumo = result["xtb_HOMO"], result["xtb_LUMO"]
    gap = lumo - homo
    result["xtb_Gap"] = float(gap)
    result["xtb_Fermi"] = float(-(homo + lumo) / 2)
    eta, chi = gap / 2, -(homo + lumo) / 2
    if abs(eta) > 1e-12:
        result["xtb_Electrophilicity"] = float(chi * chi / (2 * eta))
    return result


# ── xTB stdout scalar properties ────────────────────────────────────────────

_TOTAL_ENERGY_RE = re.compile(r"\|\s*TOTAL ENERGY\s+([-\d\.]+)\s+Eh")
_GAP_RE = re.compile(r"\|\s*HOMO-LUMO\s+GAP\s+([-\d\.]+)\s+eV")
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?"
_FULL_DIPOLE = re.compile(
    rf"^[ \t]*full:[ \t]+(?:{_NUMBER}[ \t]+){{3}}({_NUMBER})[ \t]*\r?$",
    re.MULTILINE | re.IGNORECASE,
)


def parse_xtb_scalars_from_stdout(stdout_text: str) -> dict:
    """Read the last total energy (Eh), gap (eV) and full dipole magnitude (D)."""
    props = {}
    for pattern, key in ((_TOTAL_ENERGY_RE, "xtb_Energy"), (_GAP_RE, "xtb_Gap")):
        values = pattern.findall(stdout_text)
        if values:
            value = float(values[-1])
            if math.isfinite(value):
                props[key] = value
    # The three Cartesian components are in atomic units. The fourth
    # number on the full row already includes the atomic dipoles, in Debye.
    blocks = re.split(r"(?im)^[ \t]*molecular dipole:[ \t]*\r?$", stdout_text)
    if len(blocks) > 1:
        match = _FULL_DIPOLE.search("\n".join(blocks[-1].splitlines()[:6]))
        if match:
            value = float(match[1].lower().replace("d", "e"))
            if math.isfinite(value) and value >= 0:
                props["xtb_Dipole"] = value
    return props


def require_xtb_run(stdout: str, solvent: str, *, optimized: bool = False) -> None:
    """Verify the protocol reported by the executable before accepting values."""
    model = re.findall(r"(?im)Solvation model:\s*(\S+)", stdout)
    names = re.findall(r"(?im)^[ \t]*Solvent[ \t]+(\S+)[ \t]*\r?$", stdout)
    requested = (solvent or "none").strip().lower()
    if requested != "none":
        if not model or not names or any(v.lower() != "alpb" for v in model) or any(
            name.lower() != requested for name in names
        ):
            raise ValueError(f"xTB did not confirm ALPB({requested})")
    elif model or names:
        raise ValueError("Solvation was active for a gas-phase xTB calculation")
    if optimized and "GEOMETRY OPTIMIZATION CONVERGED" not in stdout.upper():
        raise ValueError("Missing xTB geometry convergence")
    if not _TOTAL_ENERGY_RE.search(stdout):
        raise ValueError("Missing xTB total energy")


# ── xTB auxiliary files (charges, wbo, xyz) ─────────────────────────────────

def parse_charges_from_file(charges_path: str) -> list:
    """Parse the xTB 'charges' file → list of Mulliken charges (one per atom)."""
    vals = []
    try:
        with open(charges_path, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    vals.append(float(line))
    except Exception as e:
        logger.debug("charges parse failed (%s): %s", charges_path, e)
        return []
    return vals


NH_WBO_FIELDS = ("xtb_WBO_NH_sum", "xtb_WBO_NH_avg")
# xTB 6.7.1 src/main/property.F90 writes only WBOs strictly above 0.1.
_WBO_FILE_THRESHOLD = 0.1


def _summarize_wbo_pairs(
    pairs: Iterable[tuple[int, int, float]], atom_symbols: Sequence[str], *, include_nh: bool,
) -> dict[str, float]:
    symbols = tuple(symbol.capitalize() for symbol in atom_symbols)
    n_atoms = len(symbols)
    cn_vals = []
    nh_vals = []
    for i, j, value in pairs:
        if not (0 <= i < n_atoms and 0 <= j < n_atoms) or i == j:
            continue
        if not math.isfinite(value) or value <= _WBO_FILE_THRESHOLD:
            continue
        elements = {symbols[i], symbols[j]}
        if elements == {"C", "N"}:
            cn_vals.append(value)
        elif include_nh and elements == {"N", "H"}:
            nh_vals.append(value)

    result = {}
    if cn_vals:
        result["xtb_WBO_CN_sum"] = float(np.sum(cn_vals))
        result["xtb_WBO_CN_avg"] = float(np.mean(cn_vals))
    if nh_vals:
        result["xtb_WBO_NH_sum"] = float(np.sum(nh_vals))
        result["xtb_WBO_NH_avg"] = float(np.mean(nh_vals))
    return result


def parse_wbo_from_file(wbo_path: str, atom_symbols: Sequence[str]) -> dict[str, float]:
    """Summarize the sparse xTB WBO file using symbols in its XYZ order."""
    pairs: dict[tuple[int, int], float] = {}
    n_atoms = len(atom_symbols)
    try:
        with open(wbo_path, "r", encoding="ascii") as handle:
            for line in handle:
                parts = line.split()
                if not parts:
                    continue
                i_text, j_text, value_text = parts
                i = int(i_text) - 1
                j = int(j_text) - 1
                value = float(value_text.replace("D", "E").replace("d", "e"))
                if not (0 <= i < n_atoms and 0 <= j < n_atoms) or i == j:
                    raise ValueError("WBO atom index does not match XYZ order")
                if not math.isfinite(value) or value <= 0.0:
                    raise ValueError("WBO entry is nonfinite or nonpositive")
                pair = (min(i, j), max(i, j))
                if pairs.setdefault(pair, value) != value:
                    raise ValueError("WBO file has conflicting values for an atom pair")
    except (OSError, ValueError) as error:
        logger.debug("wbo parse failed (%s): %s", wbo_path, error)
        return {}
    values = ((i, j, value) for (i, j), value in pairs.items())
    return _summarize_wbo_pairs(values, atom_symbols, include_nh=True)


def summarize_wbo_matrix(
    wbo: np.ndarray, atom_symbols: Sequence[str], *, include_nh: bool = False,
) -> dict[str, float]:
    """Summarize the xTB API matrix in the exact atom order passed to xTB."""
    try:
        matrix = np.asarray(wbo, dtype=np.float64)
    except (TypeError, ValueError):
        return {}
    n_atoms = len(atom_symbols)
    if matrix.shape != (n_atoms, n_atoms):
        return {}
    pairs = (
        (i, j, matrix[i, j])
        for i in range(n_atoms)
        for j in range(i + 1, n_atoms)
    )
    return _summarize_wbo_pairs(pairs, atom_symbols, include_nh=include_nh)


def read_xyz_symbols(xyz_path: str) -> list:
    """Read atom symbols (in file order) from an XYZ file."""
    symbols = []
    try:
        with open(xyz_path, "r") as f:
            lines = f.readlines()
        n = int(lines[0].strip())
        for line in lines[2:2 + n]:
            s = line.strip().split()[0]
            symbols.append(s)
    except Exception as e:
        logger.debug("xyz read failed (%s): %s", xyz_path, e)
    return symbols
