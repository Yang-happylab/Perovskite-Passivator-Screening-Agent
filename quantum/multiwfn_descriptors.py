# -*- coding: utf-8 -*-
"""
Multiwfn descriptor extraction from xTB molden files.

Runs 5 Multiwfn analyses on a single xTB-optimized geometry via molden.input,
extracts per-atom and global electronic structure descriptors, then aggregates
by head/tail fragment using SMARTS-based atom mapping.

Analysis modules:
    [2] ESP extrema          → 11 global properties  (F)
    [3] ALIE                 → 3 global properties   (G)
    [4] Atom vol + polariz.  → 8 properties, 4 per fragment (head/tail)
    [5] ADCH charges         → 4 per-fragment properties  (H)
    [6] CDFT Fukui (OW)      → 8 per-fragment properties  (K)

Total: 34 Multiwfn-derived properties integrated into the combined dict.

Usage:
    from pool_bo.multiwfn_descriptors import compute_multiwfn_extended
    props = compute_multiwfn_extended(mol_opt, molden_path, head_type, atom_refs_dir)
    # props has keys mwfn_ESP_*, mwfn_ALIE_*, mwfn_Vol_*, etc.
"""

import logging
import os
import re
import subprocess
import tempfile
import threading
from pathlib import Path

import numpy as np
from rdkit import Chem

from ..paths import (
    atom_refs_dir,
    multiwfn_candidates,
    multiwfn_lib_dir,
    multiwfn_settings_path,
)
from .fragment_descriptors import (
    VOLPOL_DESCRIPTOR_KEYS,
    normalize_fragment_descriptors,
)

logger = logging.getLogger(__name__)
_RUN_STATE = threading.local()


def get_last_multiwfn_error() -> str:
    """Return the last runner error in the current thread."""

    return str(getattr(_RUN_STATE, "error", "") or "")


def _set_last_multiwfn_error(reason: str = "") -> None:
    _RUN_STATE.error = str(reason or "")

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Multiwfn EXE paths ────────────────────────────────────────────────────
_MULTIWFN_EXE = ""
_MULTIWFN_PLATFORM = ""  # "linux" or "win"
_MULTIWFN_ENV = {}       # extra env vars when running the binary

for _candidate in multiwfn_candidates():
    _c = str(_candidate)
    if os.path.isfile(_c):
        _MULTIWFN_EXE = _c
        _MULTIWFN_PLATFORM = "win" if _c.lower().endswith(".exe") else "linux"
        _MULTIWFN_LINUX_BIN_DIR = os.path.dirname(os.path.abspath(_c))
        _lib_dir = multiwfn_lib_dir(_c)
        _MULTIWFN_LINUX_LIB_DIR = str(_lib_dir) if _lib_dir else ""
        _settings_path = multiwfn_settings_path()
        _settings_dir = (
            str(_settings_path.parent)
            if _settings_path.is_file()
            else _MULTIWFN_LINUX_BIN_DIR
        )
        _MULTIWFN_ENV = {
            "Multiwfnpath": _settings_dir,
            "OMP_STACKSIZE": "400M",
            "KMP_STACKSIZE": "400M",
        }
        if _MULTIWFN_PLATFORM == "linux" and os.path.isdir(_MULTIWFN_LINUX_LIB_DIR):
            _MULTIWFN_ENV.setdefault("LD_LIBRARY_PATH", "")
            if _MULTIWFN_ENV["LD_LIBRARY_PATH"]:
                _MULTIWFN_ENV["LD_LIBRARY_PATH"] += ":" + _MULTIWFN_LINUX_LIB_DIR
            else:
                _MULTIWFN_ENV["LD_LIBRARY_PATH"] = _MULTIWFN_LINUX_LIB_DIR
        break

# Prefer Linux-native location to avoid 9P/NTFS overhead for I/O-heavy VolPol
_DEFAULT_ATOM_REFS_DIR = str(atom_refs_dir())

VOLPOL_REFERENCE_MODE = "present_elements_only_v1"
VOLPOL_TIMEOUT_SECONDS = 360
VOLPOL_ELEMENT_ORDER = (
    "H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I",
)
def ordered_volpol_elements(elements: "set[str]") -> list[str]:
    """Return the exact atom-reference order accepted by Multiwfn VolPol."""
    if not elements:
        raise ValueError("VolPol requires the molecule element set")
    unsupported = set(elements) - set(VOLPOL_ELEMENT_ORDER)
    if unsupported:
        raise ValueError(
            "No configured VolPol atom refs for: " + ",".join(sorted(unsupported))
        )
    return [elem for elem in VOLPOL_ELEMENT_ORDER if elem in elements]


def build_volpol_metadata(elements: "set[str]") -> dict:
    """Build auditable provenance for a successful present-element calculation."""
    return {
        "reference_mode": VOLPOL_REFERENCE_MODE,
        "reference_elements": ordered_volpol_elements(elements),
        "timeout_seconds": VOLPOL_TIMEOUT_SECONDS,
    }


def _wsl_to_win_path(wsl_path: str) -> str:
    """Convert WSL path to Windows path for the Multiwfn Windows binary.
    For Linux binary, returns the path unchanged."""
    if _MULTIWFN_PLATFORM == "linux":
        return wsl_path
    if os.name == "nt":
        return wsl_path
    try:
        return subprocess.check_output(["wslpath", "-w", wsl_path], text=True).strip()
    except Exception:
        if wsl_path.startswith("/mnt/"):
            parts = wsl_path[5:].split("/", 1)
            if len(parts) == 2:
                return f"{parts[0].upper()}:\\{parts[1].replace('/', '\\\\')}"
        return wsl_path


def _write_multiwfn_commands(commands: list[str], path: str):
    """Write Multiwfn commands to a file. Uses CRLF for Windows binary, LF for Linux."""
    newline = "\r\n" if _MULTIWFN_PLATFORM == "win" else "\n"
    with open(path, "w", newline=newline) as f:
        for cmd in commands:
            f.write(cmd + newline)


def _run_multiwfn(molden_win_path: str, commands: list[str],
                   timeout: int = 60) -> str:
    """Run Multiwfn with given commands, return stdout text (decoded GBK or UTF-8).

    This is the shared process boundary used by the formal
    xTB -> Molden -> Multiwfn calculation route. Uses Popen + communicate()
    so that a timed-out child is explicitly killed, preventing orphaned
    Multiwfn processes from piling up and oversubscribing all CPU cores.
    """
    _set_last_multiwfn_error()
    if not _MULTIWFN_EXE:
        logger.debug("Multiwfn binary not found")
        _set_last_multiwfn_error("Multiwfn binary not found")
        return ""

    try:
        newline_mode = "\r\n" if _MULTIWFN_PLATFORM == "win" else "\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt",
                                         delete=False, newline=newline_mode) as f:
            f.write("\n")
            for cmd in commands:
                f.write(cmd + "\n")
            cmd_file = f.name

        env = os.environ.copy()
        if _MULTIWFN_ENV:
            env.update(_MULTIWFN_ENV)

        argv = [_MULTIWFN_EXE, molden_win_path]
        if _MULTIWFN_PLATFORM == "linux":
            # Keep the main process stack consistent with the DFT calibration
            # runner.  This wrapper changes only the spawned Multiwfn process;
            # it is safe when several independent calculations are threaded.
            argv = [
                "/bin/sh",
                "-c",
                'ulimit -s unlimited 2>/dev/null; exec "$@"',
                "pool_bo-multiwfn",
                *argv,
            ]

        proc = subprocess.Popen(
            argv,
            stdin=open(cmd_file, "r"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            logger.warning("Multiwfn timed out after %ds - killing PID %d", timeout, proc.pid)
            _set_last_multiwfn_error(f"timeout after {timeout}s")
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                logger.warning("Multiwfn PID %d ignored SIGTERM - SIGKILL", proc.pid)
                proc.kill()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    logger.error("Multiwfn PID %d survived SIGKILL - zombie", proc.pid)
            os.unlink(cmd_file)
            return ""
        finally:
            # cmd_file is cleaned up here for the success path; TimeoutExpired
            # branch handles its own cleanup to avoid double-unlink.
            if os.path.exists(cmd_file):
                try:
                    os.unlink(cmd_file)
                except Exception:
                    pass

        if proc.returncode:
            stderr_encoding = (
                "gbk" if _MULTIWFN_PLATFORM == "win" else "utf-8"
            )
            stderr_text = (stderr or b"").decode(
                stderr_encoding, errors="replace"
            ).strip()
            detail = stderr_text[-500:] if stderr_text else "no stderr"
            _set_last_multiwfn_error(
                f"exit code {proc.returncode}: {detail}"
            )
            return ""
        if not stdout:
            _set_last_multiwfn_error("empty stdout")
            return ""

        # Multiwfn Windows binary outputs GBK; Linux binary outputs UTF-8
        encodings = ("gbk", "utf-8", "latin-1") if _MULTIWFN_PLATFORM == "win" else ("utf-8", "gbk", "latin-1")
        for enc in encodings:
            try:
                return stdout.decode(enc)
            except (UnicodeDecodeError, LookupError):
                continue
        return stdout.decode("utf-8", errors="replace")

    except Exception as e:
        logger.debug("Multiwfn run failed: %s", e)
        _set_last_multiwfn_error(f"{type(e).__name__}: {e}")
        return ""


# ──────────────────────────────────────────────────────────────────────────────
# [2] ESP extrema — 11 properties
# ──────────────────────────────────────────────────────────────────────────────

def _parse_esp_extrema(stdout: str) -> dict:
    """Parse ESP extrema from Multiwfn function 12→0 stdout."""
    d = {}
    if not stdout:
        return d

    m = re.search(r"Minimal value:\s*([\-\d\.]+)\s*kcal/mol", stdout)
    if m:
        d["mwfn_ESP_Vs_min"] = float(m.group(1))

    m = re.search(r"Maximal value:\s*([\-\d\.]+)\s*kcal/mol", stdout)
    if m:
        d["mwfn_ESP_Vs_max"] = float(m.group(1))

    m = re.search(r"Overall average value:\s*[\d\.]+\s*a\.u\.\s*\(\s*([\-\d\.]+)\s*kcal/mol\)", stdout)
    if m:
        d["mwfn_ESP_Vbar"] = float(m.group(1))

    m = re.search(r"Overall variance \(sigma\^2_tot\):\s*([\-\d\.]+)\s*a\.u\.\^2\s*\(\s*([\-\d\.]+)\s*\(kcal/mol\)\^2\)", stdout)
    if m:
        d["mwfn_ESP_sigma2_tot"] = float(m.group(2))

    m = re.search(r"Positive variance:\s*([\-\d\.]+)\s*a\.u\.\^2\s*\(\s*([\-\d\.]+)\s*\(kcal/mol\)\^2\)", stdout)
    if m:
        d["mwfn_ESP_sigma2_plus"] = float(m.group(2))

    m = re.search(r"Negative variance:\s*([\-\d\.]+)\s*a\.u\.\^2\s*\(\s*([\-\d\.]+)\s*\(kcal/mol\)\^2\)", stdout)
    if m:
        d["mwfn_ESP_sigma2_minus"] = float(m.group(2))

    m = re.search(r"Balance of charges \(nu\):\s*([\-\d\.]+)", stdout)
    if m:
        d["mwfn_ESP_nu"] = float(m.group(1))

    m = re.search(r"Molecular polarity index \(MPI\):\s*([\-\d\.]+)\s*eV", stdout)
    if m:
        d["mwfn_ESP_Pi"] = float(m.group(1))

    # Surface areas
    m = re.search(r"Surface area of positive region:\s*([\d\.]+)\s*Bohr\^2", stdout)
    if m:
        d["mwfn_ESP_S_plus"] = float(m.group(1))
    m = re.search(r"Surface area of negative region:\s*([\d\.]+)\s*Bohr\^2", stdout)
    if m:
        d["mwfn_ESP_S_minus"] = float(m.group(1))
    if d.get("mwfn_ESP_S_plus") and d.get("mwfn_ESP_S_minus"):
        total = d["mwfn_ESP_S_plus"] + d["mwfn_ESP_S_minus"]
        if total > 1e-10:
            d["mwfn_ESP_S_plus_ratio"] = d["mwfn_ESP_S_plus"] / total

    return d


def run_multiwfn_esp(molden_win_path: str) -> dict:
    """ESP extrema (F12→0)."""
    return _parse_esp_extrema(_run_multiwfn(molden_win_path, ["12", "0", "-1", "-1", "q"], timeout=360))


# ──────────────────────────────────────────────────────────────────────────────
# [3] ALIE — 3 properties
# ──────────────────────────────────────────────────────────────────────────────

def _parse_alie(stdout: str) -> dict:
    d = {}
    if not stdout:
        return d
    m = re.search(r"Minimal value:\s*([\-\d\.]+)\s*eV", stdout)
    if m:
        d["mwfn_ALIE_Is_min"] = float(m.group(1))
    m = re.search(r"Maximal value:\s*([\-\d\.]+)\s*eV", stdout)
    if m:
        d["mwfn_ALIE_Is_max"] = float(m.group(1))
    # For both ALIE average labels, the first parenthesized value is in eV.
    m = re.search(
        r"(?:Overall\s+)?Average value:\s*[\d\.]+\s*a\.u\.\s*"
        r"\(\s*([\-\d\.]+)\s*eV",
        stdout,
        re.IGNORECASE,
    )
    if m:
        d["mwfn_ALIE_Ibar"] = float(m.group(1))
    return d


def run_multiwfn_alie(molden_win_path: str) -> dict:
    """ALIE (F12→2→2→0)."""
    return _parse_alie(_run_multiwfn(molden_win_path, ["12", "2", "2", "0", "-1", "-1", "-1", "q"], timeout=360))


# ──────────────────────────────────────────────────────────────────────────────
# [4] Atom volume + polarizability — 8 properties (head/tail sums)
# ──────────────────────────────────────────────────────────────────────────────

def _parse_atom_vol_pol(stdout: str, head_set: set, tail_set: set) -> dict:
    """Parse per-atom volume (Bohr³) and polarizability (a.u.) from F15→13.

    Output format per atom:
      Atom    1(C )  Effective V:    22.566  Free V:    14.779 a.u.  Ratio: 1.527
      ...
        1(C ):  17.253 a.u.  Contribution: 29.92 %  (Ref. data:  11.300 a.u.)
    """
    d = {}
    if not stdout:
        return d

    vol_map = {}
    for m in re.finditer(
        r"Atom\s+(\d+)\(\s*(\w+)\s*\)\s+Effective V:\s*([\d\.]+)\s+Free V:\s*([\d\.]+)\s+a\.u\.\s+Ratio:\s*([\d\.]+)",
        stdout):
        at_idx = int(m.group(1)) - 1
        vol_map[at_idx] = float(m.group(3))

    pol_map = {}
    for m in re.finditer(
        r"(\d+)\(\s*(\w+)\s*\):\s*([\d\.]+)\s+a\.u\.\s+Contribution:",
        stdout):
        at_idx = int(m.group(1)) - 1
        pol_map[at_idx] = float(m.group(3))

    if vol_map:
        head_vols = [v for i, v in vol_map.items() if i in head_set]
        tail_vols = [v for i, v in vol_map.items() if i in tail_set]
        if head_vols:
            d["mwfn_Vol_head"] = float(np.sum(head_vols))
        if tail_vols:
            d["mwfn_Vol_tail"] = float(np.sum(tail_vols))
        d["mwfn_Vol_total"] = float(np.sum(list(vol_map.values())))

    if pol_map:
        head_pols = [v for i, v in pol_map.items() if i in head_set]
        tail_pols = [v for i, v in pol_map.items() if i in tail_set]
        if head_pols:
            d["mwfn_Pol_head"] = float(np.sum(head_pols))
        if tail_pols:
            d["mwfn_Pol_tail"] = float(np.sum(tail_pols))
        d["mwfn_Pol_total"] = float(np.sum(list(pol_map.values())))

    if head_set:
        d = normalize_fragment_descriptors(
            d,
            head_atom_count=len(head_set),
            tail_atom_count=len(tail_set),
        )
    return d


def run_multiwfn_atom_vol_pol(
    molden_win_path: str,
    head_set: set,
    tail_set: set,
    atom_refs_dir: str = "",
    elements: "set[str] | None" = None,
) -> dict:
    """Atom volume + polarizability using refs for present elements only."""
    if not atom_refs_dir:
        atom_refs_dir = _DEFAULT_ATOM_REFS_DIR
    reference_elements = ordered_volpol_elements(elements)

    commands = ["15", "-1", "3", "13"]
    for elem in reference_elements:
        ref_path = os.path.join(atom_refs_dir, f"{elem}.molden")
        if not os.path.isfile(ref_path):
            raise FileNotFoundError(f"VolPol atom ref not found: {ref_path}")
        commands.append(_wsl_to_win_path(ref_path))
    commands.extend(["0", "q"])

    stdout = _run_multiwfn(
        molden_win_path,
        commands,
        timeout=VOLPOL_TIMEOUT_SECONDS,
    )
    return _parse_atom_vol_pol(stdout, head_set, tail_set)


# ──────────────────────────────────────────────────────────────────────────────
# [5] ADCH charges — 4 per-fragment properties
# ──────────────────────────────────────────────────────────────────────────────

def _parse_adch(stdout: str, head_set: set, tail_set: set) -> dict:
    """Parse ADCH per-atom charges from F7→11→1 stdout.

    Format:
      Atom    1(C ):     0.00106034
    """
    d = {}
    if not stdout:
        return d

    charge_map = {}
    for m in re.finditer(r"(\d+)\(\s*\w+\s*\)\s*:\s*([\-\d\.]+)", stdout):
        at_idx = int(m.group(1)) - 1
        charge_map[at_idx] = float(m.group(2))

    if charge_map:
        head_vals = [v for i, v in charge_map.items() if i in head_set]
        tail_vals = [v for i, v in charge_map.items() if i in tail_set]
        if head_vals:
            d["mwfn_ADCH_head_sum"] = float(np.sum(head_vals))
            d["mwfn_ADCH_head_max"] = float(np.max(head_vals))
        if tail_vals:
            d["mwfn_ADCH_tail_sum"] = float(np.sum(tail_vals))
            d["mwfn_ADCH_tail_min"] = float(np.min(tail_vals))

    return d


def run_multiwfn_adch(molden_win_path: str, head_set: set, tail_set: set) -> dict:
    """ADCH charges (F7→11→1→n→0→q)."""
    stdout = _run_multiwfn(molden_win_path, ["7", "11", "1", "n", "0", "q"])
    return _parse_adch(stdout, head_set, tail_set)


# ──────────────────────────────────────────────────────────────────────────────
# [6] CDFT Fukui (orbital-weighted condensed) — 8 per-fragment properties
# ──────────────────────────────────────────────────────────────────────────────

def _parse_fukui_ow(stdout: str, head_set: set, tail_set: set) -> dict:
    """Parse condensed OW Fukui functions from F22→6→0 stdout.

    Format:
      Atom index       OW f+          OW f-          OW f0          OW DD
         1(C )        0.47924        0.12199        0.30062        0.35725
    """
    d = {}
    if not stdout:
        return d

    f_plus_map, f_minus_map, f_zero_map, dualf_map = {}, {}, {}, {}
    table_started = False
    for line in stdout.splitlines():
        line_s = line.strip()
        if "Atom index" in line_s and "OW f+" in line_s:
            table_started = True
            continue
        if table_started and line_s.startswith("Sum of"):
            break
        if table_started:
            parts = line_s.split()
            nparts = len(parts)
            if nparts >= 5:
                try:
                    at_idx = int(parts[0].split("(")[0]) - 1
                    has_symbol_paren = (nparts >= 2 and parts[1] == ")")
                    offset = 2 if has_symbol_paren else 1
                    if nparts >= offset + 3:
                        f_plus_map[at_idx] = float(parts[offset])
                        f_minus_map[at_idx] = float(parts[offset + 1])
                        f_zero_map[at_idx] = float(parts[offset + 2])
                        dualf_map[at_idx] = float(parts[offset + 3])
                except (ValueError, IndexError):
                    continue

    # Head max stats
    h_fp = [v for i, v in f_plus_map.items() if i in head_set]
    h_fm = [v for i, v in f_minus_map.items() if i in head_set]
    h_fz = [v for i, v in f_zero_map.items() if i in head_set]
    h_dd = [v for i, v in dualf_map.items() if i in head_set]
    t_fp = [v for i, v in f_plus_map.items() if i in tail_set]
    t_dd = [v for i, v in dualf_map.items() if i in tail_set]

    if h_fp:
        d["mwfn_f_plus_head_max"] = float(np.max(h_fp))
        d["mwfn_f_plus_head_sum"] = float(np.sum(h_fp))
    if h_fm:
        d["mwfn_f_minus_head_max"] = float(np.min(h_fm))  # most negative
        d["mwfn_f_minus_head_sum"] = float(np.sum(h_fm))
    if h_fz:
        d["mwfn_f_zero_head_max"] = float(np.max(h_fz))
    if h_dd:
        d["mwfn_Dualf_head_max"] = float(np.max(np.abs(h_dd)))
    if t_fp:
        d["mwfn_f_plus_tail_max"] = float(np.max(t_fp))
    if t_dd:
        d["mwfn_Dualf_tail_max"] = float(np.max(np.abs(t_dd)))

    return d


def run_multiwfn_fukui(molden_win_path: str, head_set: set, tail_set: set) -> dict:
    """CDFT Fukui (F22→6→0→q)."""
    stdout = _run_multiwfn(molden_win_path, ["22", "6", "0", "q"], timeout=360)
    return _parse_fukui_ow(stdout, head_set, tail_set)


# ──────────────────────────────────────────────────────────────────────────────
# Master integration
# ──────────────────────────────────────────────────────────────────────────────

def compute_multiwfn_extended(
    mol_h: "Chem.Mol | None" = None,
    molden_path: str = "",
    head_type: int = 0,
    atom_refs_dir: str = "",
    head_set: "set | None" = None,
    tail_set: "set | None" = None,
    diagnostics: "dict | None" = None,
) -> dict:
    """Run all 5 Multiwfn analyses on a molden file, aggregate per-fragment.

    Args:
        mol_h: RDKit Mol with explicit H (used to derive head/tail sets if not given).
        molden_path: Path to molden.input (WSL path; auto-converted to Windows for binary).
        head_type: 1-4. Used to derive head/tail sets if head_set not given.
        atom_refs_dir: Path to directory with <E>.molden xTB atom reference files.
        head_set: Pre-computed set of head atom indices (0-based). If None, derived.
        tail_set: Pre-computed set of tail atom indices (0-based). If None, derived.
        diagnostics: Optional mutable dict populated with one status record per
            Multiwfn task.

    Returns:
        dict with up to 34 mwfn_* keys. Empty dict if Multiwfn not available.
    """
    if not _MULTIWFN_EXE or not molden_path or not os.path.isfile(molden_path):
        return {}

    if head_set is None and mol_h is not None and head_type > 0:
        from .xtb_properties import _match_head_tail_indices
        head_set, tail_set = _match_head_tail_indices(mol_h, head_type)
    if head_set is None:
        head_set = set()
    if tail_set is None:
        tail_set = set()

    if not atom_refs_dir:
        atom_refs_dir = _DEFAULT_ATOM_REFS_DIR

    molden_win = _wsl_to_win_path(os.path.abspath(molden_path))

    # Sequential execution: Multiwfn's internal OpenMP (nthreads=settings.ini)
    # already saturates all CPU cores. Concurrent Multiwfn instances cause
    # destructive thread contention — wall-clock time worsens by 2-4x.
    # The Linux-native binary + cached atom_refs on ext4 already give ~40%
    # speedup vs the Windows binary for sequential Multiwfn analyses.
    props = {}

    def record(task: str, values: dict) -> None:
        if diagnostics is not None:
            diagnostics[task] = {
                "status": "ok" if values else "failed",
                "reason": "" if values else (
                    get_last_multiwfn_error() or "empty parsed result"
                ),
                "key_count": len(values),
            }

    # [2] ESP
    esp = run_multiwfn_esp(molden_win)
    record("ESP", esp)
    if esp:
        props.update(esp)

    # [3] ALIE
    alie = run_multiwfn_alie(molden_win)
    record("ALIE", alie)
    if alie:
        props.update(alie)

    # [4] Atom volume + polarizability
    elements = {atom.GetSymbol() for atom in mol_h.GetAtoms()} if mol_h is not None else None
    avp = run_multiwfn_atom_vol_pol(
        molden_win, head_set, tail_set, atom_refs_dir, elements=elements
    )
    record("VolPol", avp)
    if avp:
        props.update(avp)

    # [5] ADCH
    adch = run_multiwfn_adch(molden_win, head_set, tail_set)
    record("ADCH", adch)
    if adch:
        props.update(adch)

    # [6] Fukui
    fukui = run_multiwfn_fukui(molden_win, head_set, tail_set)
    record("Fukui", fukui)
    if fukui:
        props.update(fukui)

    if head_set:
        props = normalize_fragment_descriptors(
            props,
            head_atom_count=len(head_set),
            tail_atom_count=len(tail_set),
        )
    return props
