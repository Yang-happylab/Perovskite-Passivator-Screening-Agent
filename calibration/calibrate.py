# -*- coding: utf-8 -*-
"""
xTB→DFT 全描述符校准。

通过统一共享计算服务提取已注册 DFT 分子的 xTB GFN2 + Multiwfn 性质，
并自动调用 DFT Multiwfn 生成缺失的 ESP/ADCH/VolPol 参考输出文件，
然后对齐 xTB ⇄ DFT 数据，训练每个描述符的 Huber 稳健回归校准模型。

使用方法：
    python -m pool_bo.calibration.calibrate                 # 完整校准 (xTB + DFT + 拟合 + 画图)
    python -m pool_bo.calibration.calibrate --force-dft-multiwfn  # 重提全部 DFT Multiwfn 后校准
    python -m pool_bo.calibration.calibrate --plot-only     # 仅从缓存重画校准图 (跳过所有计算)

添加新 DFT 参考只需要两步：
    1. 用 calibration.dft_library prepare 创建 <mol_id>/identity.json
    2. 将 p_def2tzvp.fchk 和 Gaussian 结果放入该 <mol_id> 目录
    然后重跑 calibrate.py。校正集合由实际可用的 DFT mol_id 决定。

输出：
    outputs/quantum/shared/{xtb,structures}/<mol_id>  唯一原始量化产物
    data/state/shared_quantum_cache.sqlite            唯一原始量化缓存
    data/state/calibration/                           DFT 修正模型和对齐报告
"""

import logging
import os
import pickle
import re
import subprocess
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.linear_model import HuberRegressor, LinearRegression

from ..paths import (
    atom_fchk_dir,
    calibration_asset_path,
    calibration_state_dir,
    dft_3d_descriptors_path,
    dft_properties_path,
    multiwfn_candidates,
    multiwfn_lib_dir,
    multiwfn_settings_path,
    runtime_log_dir,
)
from .dft_library import (
    DftIdentityRecord,
    load_dft_records,
    normalize_dft_identity,
)
from .contracts import (
    ALIGNED_MAPPING_CONTRACT_COLUMN,
    DFT_ATOM_MAPPING_CONTRACT,
    build_calibration_asset,
    calibration_values_from_asset,
)
from .dft_atom_mapping import (
    DftAtomMapping,
    audit_dft_atom_mappings,
    read_fchk_geometry,
)
from .extract_dft import extract_records

logger = logging.getLogger(__name__)

# ── Paths ────────────────────────────────────────────────────────────────────
_DFT_CSV = str(dft_properties_path())

_OUT_CALIB_DIR = str(calibration_state_dir())

_CALIB_PATH = str(calibration_asset_path("xtb_calibration.pkl"))
_EXT_CALIB_PATH = str(calibration_asset_path("calibration_extended.pkl"))
_ALIGNED_CSV = str(calibration_asset_path("xtb_dft_aligned.csv"))
_XTB_CSV = str(calibration_asset_path("xtb_multiwfn_props.csv"))
_UNMATCHED_CSV = str(calibration_asset_path("xtb_dft_unmatched.csv"))
_REPORT_CSV = str(calibration_asset_path("calibration_extended_report.csv"))
_DFT_ATOM_MAPPING_AUDIT = str(
    calibration_asset_path("dft_atom_mapping_audit.csv")
)

_HA_TO_EV = 27.211386245988
_CORR_THRESH = 0.5
_CV_R2_THRESH = 0.2


# ── xTB stdout parsing (delegated to quantum.xtb_parsing) ────────────────────
from ..quantum.xtb_parsing import (
    parse_charges_from_file as _parse_charges_from_file,
    parse_wbo_from_file as _parse_wbo_from_file,
)
from ..quantum.multiwfn_descriptors import (
    VOLPOL_ELEMENT_ORDER,
    ordered_volpol_elements,
)


# ── DFT Multiwfn parsing from existing stdout ─────────────────────────────────

def _parse_esp_stdout(text: str) -> dict:
    d = {}
    for pat, key in [
        (r"Minimal value:\s*([-\d\.]+)\s*kcal/mol", "dft_ESP_Vs_min"),
        (r"Maximal value:\s*([-\d\.]+)\s*kcal/mol", "dft_ESP_Vs_max"),
        (r"Overall average value:\s*[\d\.]+\s*a\.u\.\s*\(\s*([-\d\.]+)\s*kcal/mol\)", "dft_ESP_Vbar"),
        (r"Overall variance \(sigma\^2_tot\):\s*[\d\.]+\s*a\.u\.\^2\s*\(\s*([-\d\.]+)\s*\(kcal/mol\)\^2\)", "dft_ESP_sigma2_tot"),
        (r"Positive variance:\s*[\d\.]+\s*a\.u\.\^2\s*\(\s*([-\d\.]+)\s*\(kcal/mol\)\^2\)", "dft_ESP_sigma2_plus"),
        (r"Negative variance:\s*[\d\.]+\s*a\.u\.\^2\s*\(\s*([-\d\.]+)\s*\(kcal/mol\)\^2\)", "dft_ESP_sigma2_minus"),
        (r"Balance of charges \(nu\):\s*([-\d\.]+)", "dft_ESP_nu"),
        (r"Molecular polarity index \(MPI\):\s*([-\d\.]+)\s*eV", "dft_ESP_Pi"),
        (r"Overall surface area:\s*([\d\.]+)\s*Bohr\^2", "dft_ESP_S_total"),
        (r"Positive surface area:\s*([\d\.]+)\s*Bohr\^2", "dft_ESP_S_plus"),
        (r"Negative surface area:\s*([\d\.]+)\s*Bohr\^2", "dft_ESP_S_minus"),
    ]:
        m = re.search(pat, text)
        if m:
            d[key] = float(m.group(1))
    s_plus, s_total = d.get("dft_ESP_S_plus", 0), d.get("dft_ESP_S_total", 0)
    if s_total > 1e-10:
        d["dft_ESP_S_plus_ratio"] = s_plus / s_total
    return d


def _parse_adch(text: str) -> dict:
    return {int(m.group(1)) - 1: float(m.group(2))
            for m in re.finditer(r"(\d+)\(\s*\w+\s*\)\s*:\s*([-\d\.]+)", text)}


def _parse_volpol(text: str):
    vol = {int(m.group(1)) - 1: float(m.group(2))
           for m in re.finditer(r"Atom\s+(\d+)\(\s*\w+\s*\)\s+Effective V:\s*([\d\.]+)\s+Free V:\s*([\d\.]+)\s+a\.u\.\s+Ratio:\s*([\d\.]+)", text)}
    pol = {int(m.group(1)) - 1: float(m.group(3))
           for m in re.finditer(r"(\d+)\(\s*(\w+)\s*\):\s*([\d\.]+)\s+a\.u\.\s+Contribution:", text)}
    return vol, pol


def _agg(per_atom: dict, head_set: set, tail_set: set, prefix: str) -> dict:
    d = {}
    h_vals = [v for i, v in per_atom.items() if i in head_set]
    t_vals = [v for i, v in per_atom.items() if i in tail_set]
    all_vals = list(per_atom.values())
    if all_vals:
        d[f"{prefix}_total"] = float(np.sum(all_vals))
    if h_vals:
        d[f"{prefix}_head"] = float(np.sum(h_vals))
        d[f"{prefix}_head_max"] = float(np.max(h_vals))
    if t_vals:
        d[f"{prefix}_tail"] = float(np.sum(t_vals))
        d[f"{prefix}_tail_max"] = float(np.max(t_vals))
    elif h_vals and not tail_set:
        d[f"{prefix}_tail"] = 0.0
        d[f"{prefix}_tail_max"] = 0.0
    if h_vals and all_vals and abs(sum(all_vals)) > 1e-10:
        d[f"{prefix}_head_fraction"] = (
            d[f"{prefix}_head"] / d[f"{prefix}_total"]
        )
    return d


def _agg_adch(per_atom: dict, head_set: set, tail_set: set) -> dict:
    """Aggregate DFT ADCH with the same head-max/tail-min contract as xTB."""
    d = {}
    h_vals = [value for index, value in per_atom.items() if index in head_set]
    t_vals = [value for index, value in per_atom.items() if index in tail_set]
    if h_vals:
        d["dft_ADCH_head"] = float(np.sum(h_vals))
        d["dft_ADCH_head_max"] = float(np.max(h_vals))
    if t_vals:
        d["dft_ADCH_tail"] = float(np.sum(t_vals))
        d["dft_ADCH_tail_min"] = float(np.min(t_vals))
    elif h_vals and not tail_set:
        d["dft_ADCH_tail"] = 0.0
        d["dft_ADCH_tail_min"] = 0.0
    return d


# ── DFT Multiwfn 批量自动生成 ──────────────────────────────────────────────────

_ATOM_FCHK_DIR = str(atom_fchk_dir())

# Auto-detect Multiwfn: prefer Linux native (no WSL interop), fall back to Windows
_MULTIWFN_EXE = ""
_MULTIWFN_PLATFORM = ""
_MULTIWFN_ENV = {}

for _candidate in multiwfn_candidates():
    _c = str(_candidate)
    if os.path.isfile(_c):
        _MULTIWFN_EXE = _c
        _MULTIWFN_PLATFORM = "win" if _c.lower().endswith(".exe") else "linux"
        _lin_bin_dir = os.path.dirname(os.path.abspath(_c))
        _resolved_lib_dir = multiwfn_lib_dir(_c)
        _lin_lib_dir = str(_resolved_lib_dir) if _resolved_lib_dir else ""
        _resolved_settings = multiwfn_settings_path()
        _settings_dir = (
            str(_resolved_settings.parent)
            if _resolved_settings.is_file()
            else _lin_bin_dir
        )
        # Multiwfn's Linux build commonly uses Intel OpenMP, whose per-thread
        # stack is controlled by KMP_STACKSIZE rather than OMP_STACKSIZE.
        _MULTIWFN_ENV = {
            "Multiwfnpath": _settings_dir,
            "OMP_STACKSIZE": "400M",
            "KMP_STACKSIZE": "400M",
        }
        if _MULTIWFN_PLATFORM == "linux" and os.path.isdir(_lin_lib_dir):
            _MULTIWFN_ENV.setdefault("LD_LIBRARY_PATH", "")
            _MULTIWFN_ENV["LD_LIBRARY_PATH"] = (_MULTIWFN_ENV["LD_LIBRARY_PATH"] + ":" if _MULTIWFN_ENV["LD_LIBRARY_PATH"] else "") + _lin_lib_dir
        break

_FCHK_NAME = "p_def2tzvp.fchk"
_XYZ_NAME = "final_structure.xyz"
_TIMEOUT = 1800

_ATOM_FCHK_MULTIPLICITIES = {
    "H": 2,
    "B": 2,
    "C": 3,
    "N": 4,
    "O": 3,
    "F": 2,
    "Si": 3,
    "P": 4,
    "S": 3,
    "Cl": 2,
    "Br": 2,
    "I": 2,
}

_ESP_REQUIRED_KEYS = {
    "dft_ESP_Vs_min",
    "dft_ESP_Vs_max",
    "dft_ESP_Vbar",
    "dft_ESP_sigma2_tot",
    "dft_ESP_sigma2_plus",
    "dft_ESP_sigma2_minus",
    "dft_ESP_nu",
    "dft_ESP_Pi",
}


def _fchk_integer(text: str, label: str) -> int:
    match = re.search(
        rf"^{re.escape(label)}\s+I\s+(-?\d+)\s*$",
        text,
        flags=re.MULTILINE,
    )
    if not match:
        raise ValueError(f"missing {label}")
    return int(match.group(1))


def _validate_atom_fchk_file(path: str, element: str) -> None:
    with open(path, "r", encoding="ascii", errors="replace") as handle:
        text = handle.read()
    lines = text.splitlines()
    if len(lines) < 2:
        raise ValueError("truncated header")
    method = lines[1].upper()
    if "UB3LYP" not in method or "DEF2TZVP" not in method:
        raise ValueError("expected UB3LYP/def2TZVP")
    if _fchk_integer(text, "Number of atoms") != 1:
        raise ValueError("reference is not a single atom")
    if _fchk_integer(text, "Charge") != 0:
        raise ValueError("reference atom is not neutral")
    expected_multiplicity = _ATOM_FCHK_MULTIPLICITIES[element]
    if _fchk_integer(text, "Multiplicity") != expected_multiplicity:
        raise ValueError(
            f"expected multiplicity {expected_multiplicity}"
        )
    atomic_number_match = re.search(
        r"^Atomic numbers\s+I\s+N=\s*1\s*$\n\s*(\d+)",
        text,
        flags=re.MULTILINE,
    )
    if not atomic_number_match:
        raise ValueError("missing one-atom Atomic numbers field")
    expected_atomic_number = Chem.GetPeriodicTable().GetAtomicNumber(element)
    if int(atomic_number_match.group(1)) != expected_atomic_number:
        raise ValueError(f"atomic number does not match {element}")


def validate_atom_fchk_library(
    elements: set[str] | None = None,
    atom_dir: str | None = None,
) -> dict[str, str]:
    """Validate and return current DFT free-atom references in required order."""
    directory = atom_dir or _ATOM_FCHK_DIR
    required = (
        list(VOLPOL_ELEMENT_ORDER)
        if elements is None
        else ordered_volpol_elements(elements)
    )
    errors = []
    paths = {}
    for element in required:
        path = os.path.join(directory, f"{element}.fchk")
        if not os.path.isfile(path):
            errors.append(f"{element}:missing:{path}")
            continue
        try:
            _validate_atom_fchk_file(path, element)
        except ValueError as exc:
            errors.append(f"{element}:{exc}")
            continue
        paths[element] = path
    if errors:
        raise ValueError(
            "Invalid DFT atom-fchk reference library: " + "; ".join(errors)
        )
    return paths


def _read_multiwfn_output(path: str) -> str:
    if not os.path.isfile(path):
        return ""
    with open(path, "rb") as handle:
        raw = handle.read()
    for encoding in ("utf-8", "gbk"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _dft_multiwfn_output_complete(
    task: str,
    path: str,
    expected_atoms: int,
    *,
    fchk_path: str | None = None,
) -> bool:
    """Use parsed atom/field coverage, never file existence, as cache evidence."""
    if (
        fchk_path
        and os.path.isfile(fchk_path)
        and os.path.isfile(path)
        and os.stat(path).st_mtime_ns < os.stat(fchk_path).st_mtime_ns
    ):
        return False
    text = _read_multiwfn_output(path)
    if not text or expected_atoms < 1:
        return False
    expected_indices = set(range(expected_atoms))
    if task == "esp":
        return _ESP_REQUIRED_KEYS.issubset(_parse_esp_stdout(text))
    if task == "adch":
        return set(_parse_adch(text)) == expected_indices
    if task == "volpol":
        volumes, polarizabilities = _parse_volpol(text)
        return (
            set(volumes) == expected_indices
            and set(polarizabilities) == expected_indices
        )
    raise ValueError(f"Unknown DFT Multiwfn task: {task}")


def _wsl_to_win(wsl_path: str) -> str:
    """Convert WSL path to Windows path. No-op for Linux Multiwfn binary."""
    if _MULTIWFN_PLATFORM == "linux":
        return wsl_path
    if os.name == "nt":
        return wsl_path
    try:
        import subprocess as _sp
        return _sp.check_output(["wslpath", "-w", wsl_path], text=True).strip()
    except Exception:
        if wsl_path.startswith("/mnt/"):
            parts = wsl_path[5:].split("/", 1)
            if len(parts) == 2:
                return f"{parts[0].upper()}:\\{parts[1].replace('/', '\\\\')}"
        return wsl_path


def _ensure_dft_multiwfn_output(
    *,
    task: str,
    label: str,
    path: str,
    expected_atoms: int,
    fchk_path: str,
    command_builder,
    force: bool = False,
) -> str:
    is_complete = _dft_multiwfn_output_complete(
        task,
        path,
        expected_atoms,
        fchk_path=fchk_path,
    )
    if is_complete and not force:
        return "cached"
    if force:
        logger.info("  %s forced recompute", label)
    elif os.path.isfile(path):
        logger.info("  %s cache incomplete; recomputing", label)
    else:
        logger.info("  %s ...", label)
    commands = command_builder()
    candidate_path = f"{path}.candidate.{os.getpid()}"
    try:
        if not _run_multiwfn_redirected(fchk_path, commands, candidate_path):
            return "failed"
        if not _dft_multiwfn_output_complete(
            task,
            candidate_path,
            expected_atoms,
            fchk_path=fchk_path,
        ):
            logger.warning(
                "  %s result is incomplete after Multiwfn; old output retained",
                label,
            )
            return "failed"
        os.replace(candidate_path, path)
        return "written"
    finally:
        if os.path.isfile(candidate_path):
            os.unlink(candidate_path)


def _run_dft_multiwfn_one(
    mol_dir: str,
    mol_id: str,
    *,
    force: bool = False,
) -> dict:
    """Ensure complete ESP, ADCH and VolPol outputs for one DFT identity."""

    fchk_path = os.path.join(mol_dir, _FCHK_NAME)
    if not os.path.isfile(fchk_path):
        logger.warning("  DFT [%s] %s 不存在, 跳过", mol_id, _FCHK_NAME)
        return {
            "mol_id": mol_id,
            "esp": "failed",
            "adch": "failed",
            "volpol": "failed",
        }

    fchk = read_fchk_geometry(fchk_path)
    symbols = list(fchk.symbols)
    expected_atoms = fchk.atom_count
    fchk_win = _wsl_to_win(os.path.abspath(fchk_path))

    esp_out = os.path.join(mol_dir, "esp_extrema_stdout.txt")
    adch_out = os.path.join(mol_dir, "adch_charge_stdout.txt")
    volpol_out = os.path.join(mol_dir, "atom_volume_stdout.txt")

    def volpol_commands() -> list[str]:
        reference_paths = validate_atom_fchk_library(set(symbols))
        commands = ["", "15", "-1", "3", "13"]
        commands.extend(
            _wsl_to_win(os.path.abspath(reference_paths[element]))
            for element in ordered_volpol_elements(set(symbols))
        )
        commands.extend(["0", "q"])
        return commands

    return {
        "mol_id": mol_id,
        "esp": _ensure_dft_multiwfn_output(
            task="esp",
            label=f"DFT [{mol_id}] ESP extrema",
            path=esp_out,
            expected_atoms=expected_atoms,
            fchk_path=fchk_win,
            command_builder=lambda: ["", "12", "0", "-1", "-1", "q"],
            force=force,
        ),
        "adch": _ensure_dft_multiwfn_output(
            task="adch",
            label=f"DFT [{mol_id}] ADCH charge",
            path=adch_out,
            expected_atoms=expected_atoms,
            fchk_path=fchk_win,
            command_builder=lambda: ["", "7", "11", "1", "n", "0", "q"],
            force=force,
        ),
        "volpol": _ensure_dft_multiwfn_output(
            task="volpol",
            label=f"DFT [{mol_id}] atom volume + polarizability",
            path=volpol_out,
            expected_atoms=expected_atoms,
            fchk_path=fchk_win,
            command_builder=volpol_commands,
            force=force,
        ),
    }


def _run_multiwfn_redirected(fchk_win: str, commands: list, out_path: str) -> bool:
    """运行 Multiwfn 并将 stdout 重定向到文件。

    使用 shell 重定向 (< input / > output / 2> stderr), 与原有批处理脚本一致。
    """
    if not os.path.isfile(_MULTIWFN_EXE):
        logger.warning("  Multiwfn 二进制不存在: %s", _MULTIWFN_EXE)
        return False

    import tempfile, shutil

    encoding = "gbk" if _MULTIWFN_PLATFORM == "win" else "utf-8"
    tmpdir = tempfile.mkdtemp(prefix="dft_mwfn_")
    try:
        input_path = os.path.join(tmpdir, "commands.txt")
        stderr_path = os.path.join(tmpdir, "stderr.txt")
        text = "\n".join(commands) + "\n"
        with open(input_path, "w", encoding=encoding, newline="\n") as f:
            f.write(text)

        cmd = (
            f'"{_MULTIWFN_EXE}" "{fchk_win}"'
            f' < "{input_path}"'
            f' > "{out_path}"'
            f' 2> "{stderr_path}"'
        )
        if _MULTIWFN_PLATFORM == "linux":
            # Intel Fortran may allocate the VolPol integration workspace on
            # the process main stack.  The common Linux soft limit (8 MiB)
            # causes a reproducible exit-code-174 segmentation fault for some
            # otherwise valid DFT wavefunctions.  Raise only this child shell's
            # soft limit; no persistent user or system setting is changed.
            cmd = "ulimit -s unlimited 2>/dev/null; " + cmd
        try:
            env = os.environ.copy()
            if _MULTIWFN_ENV:
                env.update(_MULTIWFN_ENV)
            proc = subprocess.run(cmd, cwd=tmpdir, shell=True,
                                   timeout=_TIMEOUT, capture_output=False,
                                   env=env)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            logger.warning("  Multiwfn 超时 (>%ds)", _TIMEOUT)
            return False

        if rc != 0:
            logger.warning("  Multiwfn 返回码 %d → 检查 stderr", rc)
            if os.path.isfile(stderr_path):
                with open(stderr_path, "r", encoding=encoding, errors="replace") as f:
                    stderr_text = f.read().strip()
                if stderr_text:
                    for line in stderr_text.splitlines()[-8:]:
                        logger.warning("    Multiwfn stderr: %s", line)
            if os.path.isfile(out_path):
                stdout_text = _read_multiwfn_output(out_path).strip()
                if stdout_text:
                    for line in stdout_text.splitlines()[-8:]:
                        logger.warning("    Multiwfn stdout: %s", line)
            return False
        if os.path.isfile(out_path):
            return os.path.getsize(out_path) > 100
        return False

    except Exception as e:
        logger.warning("  Multiwfn 运行失败: %s", e)
        return False
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _run_dft_multiwfn_batch(
    records: list[DftIdentityRecord],
    *,
    force: bool = False,
) -> dict:
    """对一批 DFT 分子目录运行 Multiwfn，补全缺失的 ESP/ADCH/VolPol 输出。

    Returns: {task: {cached: n, written: n, failed: n}}
    """
    stats = {
        task: {"cached": 0, "written": 0, "failed": 0}
        for task in ("esp", "adch", "volpol")
    }
    n_total = len(records)

    if not os.path.isfile(_MULTIWFN_EXE):
        logger.warning("Multiwfn 二进制不可用 → 跳过 DFT Multiwfn 自动化")
        return stats

    logger.info("=== DFT Multiwfn 批量自动生成 (%d 个分子目录) ===", n_total)

    for i, record in enumerate(records, 1):
        mid = record.mol_id
        mol_dir = str(record.directory)
        if not os.path.isdir(mol_dir):
            continue
        fchk_path = os.path.join(mol_dir, _FCHK_NAME)
        if not os.path.isfile(fchk_path):
            continue

        logger.info("[%d/%d] mol_id=%s", i, n_total, mid)
        r = _run_dft_multiwfn_one(mol_dir, mid, force=force)

        for key in ("esp", "adch", "volpol"):
            stats[key][r[key]] += 1

    for task in ("esp", "adch", "volpol"):
        task_stats = stats[task]
        logger.info(
            "DFT Multiwfn %s: complete=%d/%d new=%d cached=%d fail=%d",
            task,
            task_stats["cached"] + task_stats["written"],
            n_total,
            task_stats["written"],
            task_stats["cached"],
            task_stats["failed"],
        )
    return stats


def audit_dft_multiwfn_outputs(
    records: list[DftIdentityRecord],
) -> dict[str, dict[str, object]]:
    """Read-only per-atom completeness audit for the DFT Multiwfn corpus."""

    filenames = {
        "esp": "esp_extrema_stdout.txt",
        "adch": "adch_charge_stdout.txt",
        "volpol": "atom_volume_stdout.txt",
    }
    coverage: dict[str, dict[str, object]] = {
        task: {"complete": 0, "incomplete_mol_ids": []}
        for task in filenames
    }
    for record in records:
        fchk_path = str(record.directory / _FCHK_NAME)
        expected_atoms = read_fchk_geometry(
            fchk_path
        ).atom_count
        for task, filename in filenames.items():
            output_path = str(record.directory / filename)
            if _dft_multiwfn_output_complete(
                task,
                output_path,
                expected_atoms,
                fchk_path=fchk_path,
            ):
                coverage[task]["complete"] += 1
            else:
                coverage[task]["incomplete_mol_ids"].append(record.mol_id)
    return coverage


def parse_dft_multiwfn(
    record: DftIdentityRecord,
    mapping: DftAtomMapping,
) -> dict:
    """Aggregate per-atom Multiwfn values in verified fchk atom order."""

    if mapping.mol_id != record.mol_id:
        raise ValueError(
            f"DFT atom mapping identity mismatch: {mapping.mol_id} != {record.mol_id}"
        )
    mol_id = record.mol_id
    mol_dir = str(record.directory)
    expected_atoms = read_fchk_geometry(
        record.directory / _FCHK_NAME
    ).atom_count
    fchk_path = str(record.directory / _FCHK_NAME)
    head_set = set(mapping.head_indices)
    tail_set = set(mapping.tail_indices)
    if head_set & tail_set or head_set | tail_set != set(range(expected_atoms)):
        raise ValueError(f"Incomplete DFT atom partition: {mol_id}")
    row = {}
    for fname, parser in [("esp_extrema_stdout.txt", _parse_esp_stdout)]:
        path = os.path.join(mol_dir, fname)
        if not _dft_multiwfn_output_complete(
            "esp", path, expected_atoms, fchk_path=fchk_path
        ):
            raise RuntimeError(f"Incomplete DFT ESP output: {mol_id}")
        row.update(parser(_read_multiwfn_output(path)))

    adch_path = os.path.join(mol_dir, "adch_charge_stdout.txt")
    if not _dft_multiwfn_output_complete(
        "adch", adch_path, expected_atoms, fchk_path=fchk_path
    ):
        raise RuntimeError(f"Incomplete DFT ADCH output: {mol_id}")
    row.update(
        _agg_adch(
            _parse_adch(_read_multiwfn_output(adch_path)),
            head_set,
            tail_set,
        )
    )

    vp_path = os.path.join(mol_dir, "atom_volume_stdout.txt")
    if not _dft_multiwfn_output_complete(
        "volpol", vp_path, expected_atoms, fchk_path=fchk_path
    ):
        raise RuntimeError(f"Incomplete DFT VolPol output: {mol_id}")
    vol, pol = _parse_volpol(_read_multiwfn_output(vp_path))
    row.update(_agg(vol, head_set, tail_set, "dft_Vol"))
    row.update(_agg(pol, head_set, tail_set, "dft_Pol"))
    return row


# ── Descriptor mapping for calibration ────────────────────────────────────────

def _descriptor_pairs():
    return [
        ("mwfn_ESP_Vs_min", "dft_ESP_Vs_min", "ESP_Vs_min"),
        ("mwfn_ESP_Vs_max", "dft_ESP_Vs_max", "ESP_Vs_max"),
        ("mwfn_ESP_Vbar", "dft_ESP_Vbar", "ESP_Vbar"),
        ("mwfn_ESP_sigma2_tot", "dft_ESP_sigma2_tot", "ESP_sigma2_tot"),
        ("mwfn_ESP_sigma2_plus", "dft_ESP_sigma2_plus", "ESP_sigma2_plus"),
        ("mwfn_ESP_sigma2_minus", "dft_ESP_sigma2_minus", "ESP_sigma2_minus"),
        ("mwfn_ESP_nu", "dft_ESP_nu", "ESP_nu"),
        ("mwfn_ESP_Pi", "dft_ESP_Pi", "ESP_Pi"),
        ("mwfn_Vol_total", "dft_Vol_total", "Vol_total"),
        ("mwfn_Vol_head", "dft_Vol_head", "Vol_head"),
        ("mwfn_Vol_tail", "dft_Vol_tail", "Vol_tail"),
        ("mwfn_Vol_head_fraction", "dft_Vol_head_fraction", "Vol_head_fraction"),
        ("mwfn_Pol_total", "dft_Pol_total", "Pol_total"),
        ("mwfn_Pol_head", "dft_Pol_head", "Pol_head"),
        ("mwfn_Pol_tail", "dft_Pol_tail", "Pol_tail"),
        ("mwfn_Pol_head_fraction", "dft_Pol_head_fraction", "Pol_head_fraction"),
        ("mwfn_ADCH_head_sum", "dft_ADCH_head", "ADCH_head_sum"),
        ("mwfn_ADCH_head_max", "dft_ADCH_head_max", "ADCH_head_max"),
        ("mwfn_ADCH_tail_sum", "dft_ADCH_tail", "ADCH_tail_sum"),
        ("mwfn_ADCH_tail_min", "dft_ADCH_tail_min", "ADCH_tail_min"),
        ("xtb_HOMO", "homo_ev", "HOMO"),
        ("xtb_LUMO", "lumo_ev", "LUMO"),
        ("xtb_Gap", "gap_ev", "Gap"),
        ("xtb_Dipole", "dipole_debye", "Dipole"),
        ("xtb_Energy", "scf_energy_ha", "Energy"),
    ]


def _calibrate_one(x_vals, y_vals, min_samples=10):
    x, y = np.array(x_vals, float), np.array(y_vals, float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    n = len(x)
    result = {"n": n, "calibrated": False, "a": 1.0, "b": 0.0, "r": 0.0, "r2_cv": 0.0}
    if n < min_samples:
        return result
    r = float(np.corrcoef(x, y)[0, 1]) if n >= 3 else 0.0
    result["r"] = r
    if abs(r) < _CORR_THRESH:
        return result
    x2d = x.reshape(-1, 1)
    try:
        huber = HuberRegressor(epsilon=1.35, max_iter=200).fit(x2d, y)
        a, b = float(huber.coef_[0]), float(huber.intercept_)
    except Exception:
        lr = LinearRegression().fit(x2d, y)
        a, b = float(lr.coef_[0]), float(lr.intercept_)
    result["a"], result["b"] = a, b
    try:
        preds = np.zeros(n)
        for i in range(n):
            x_train = np.delete(x2d, i, axis=0)
            y_train = np.delete(y, i)
            try:
                m = HuberRegressor(epsilon=1.35, max_iter=200).fit(x_train, y_train)
            except Exception:
                m = LinearRegression().fit(x_train, y_train)
            preds[i] = m.predict(x2d[i:i+1])[0]
        ss_res = np.sum((y - preds) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        result["r2_cv"] = float(1 - ss_res / ss_tot) if ss_tot > 1e-10 else 0.0
    except Exception:
        result["r2_cv"] = 0.0
    if result["r2_cv"] >= _CV_R2_THRESH:
        result["calibrated"] = True
    return result


def normalize_aligned_fragment_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Upgrade an aligned xTB/DFT table to bounded head-fraction fields."""
    result = frame.copy()
    for namespace in ("mwfn", "dft"):
        for stem in ("Vol", "Pol"):
            head = f"{namespace}_{stem}_head"
            tail = f"{namespace}_{stem}_tail"
            total = f"{namespace}_{stem}_total"
            fraction = f"{namespace}_{stem}_head_fraction"
            ratio = f"{namespace}_{stem}_ratio"
            if head in result and total in result:
                h = pd.to_numeric(result[head], errors="coerce")
                t = pd.to_numeric(result[total], errors="coerce")
                result[fraction] = h / t.where(t.abs() > 1e-12)
                if tail in result:
                    empty = h.notna() & t.notna() & np.isclose(h, t, rtol=1e-6, atol=1e-6)
                    result.loc[empty & result[tail].isna(), tail] = 0.0
            if ratio in result:
                result = result.drop(columns=[ratio])
    return result


def validate_aligned_identity_contract(frame: pd.DataFrame) -> pd.DataFrame:
    """Reject calibration tables with experimental or noncanonical identifiers before fitting."""

    forbidden = [column for column in ("ID", "experimental_id") if column in frame]
    if forbidden:
        raise ValueError(
            "Aligned calibration data contains experimental identity columns: "
            + ", ".join(forbidden)
            + ". Rebuild calibration from mol_id-keyed DFT directories."
        )
    required = (
        "mol_id",
        "canonical_smiles",
        "head_type",
        ALIGNED_MAPPING_CONTRACT_COLUMN,
    )
    missing = [column for column in required if column not in frame]
    if missing:
        raise ValueError(
            "Aligned calibration data is missing mol_id identity columns: "
            + ", ".join(missing)
        )
    result = frame.copy()
    if result["mol_id"].isna().any() or result["mol_id"].duplicated().any():
        raise ValueError("Aligned calibration mol_id values must be non-empty and unique")
    observed_mapping_contracts = {
        str(value)
        for value in result[ALIGNED_MAPPING_CONTRACT_COLUMN].dropna().unique()
    }
    if observed_mapping_contracts != {DFT_ATOM_MAPPING_CONTRACT}:
        raise ValueError(
            "Aligned calibration data does not use the current fchk atom-mapping "
            f"contract: observed={sorted(observed_mapping_contracts)}, "
            f"expected={DFT_ATOM_MAPPING_CONTRACT}. Run full calibration."
        )
    for index, row in result.loc[:, ["mol_id", "canonical_smiles", "head_type"]].iterrows():
        stable_id, canonical, head_type = normalize_dft_identity(
            str(row["canonical_smiles"]),
            head_type=int(row["head_type"]),
        )
        if str(row["mol_id"]) != stable_id:
            raise ValueError(
                f"Aligned calibration mol_id mismatch at row {index}: "
                f"{row['mol_id']} != {stable_id}"
            )
        result.at[index, "canonical_smiles"] = canonical
        result.at[index, "head_type"] = head_type
    return result


def fit_calibration_from_aligned(
    aligned: pd.DataFrame,
    *,
    write_assets: bool = True,
    write_plots: bool = True,
) -> dict:
    """Fit DFT corrections from an existing aligned table without quantum work."""
    aligned = validate_aligned_identity_contract(aligned)
    aligned = normalize_aligned_fragment_columns(aligned)
    calibration = {}
    report = []
    for xtb_key, dft_key, label in _descriptor_pairs():
        if xtb_key not in aligned.columns or dft_key not in aligned.columns:
            report.append({"label": label, "n": 0, "r": 0, "r2_cv": 0, "calibrated": False})
            continue
        fitted = _calibrate_one(aligned[xtb_key].values, aligned[dft_key].values)
        calibration[label] = {
            "a": fitted["a"], "b": fitted["b"], "r": fitted["r"],
            "r2_cv": fitted["r2_cv"], "n": fitted["n"],
            "calibrated": fitted["calibrated"],
        }
        report.append({
            "label": label, "xtb_key": xtb_key, "dft_key": dft_key,
            "n": fitted["n"], "r": round(fitted["r"], 4),
            "r2_cv": round(fitted["r2_cv"], 4), "a": round(fitted["a"], 4),
            "b": round(fitted["b"], 4), "calibrated": fitted["calibrated"],
        })
    if write_assets:
        _write_dataframe_atomic(aligned, _ALIGNED_CSV)
        electronic = {
            key: value for key, value in calibration.items()
            if key in ["HOMO", "LUMO", "Gap", "Dipole", "Energy"]
        }
        _write_pickle_atomic(
            build_calibration_asset(electronic, scope="electronic"),
            _CALIB_PATH,
        )
        _write_pickle_atomic(
            build_calibration_asset(calibration, scope="extended"),
            _EXT_CALIB_PATH,
        )
        _write_dataframe_atomic(pd.DataFrame(report), _REPORT_CSV)
    n_calibrated = sum(1 for row in report if row["calibrated"])
    logger.info("Done. %d/%d descriptors calibrated", n_calibrated, len(report))
    for row in sorted(report, key=lambda item: -abs(item.get("r", 0))):
        flag = "[CAL]" if row["calibrated"] else "[---]"
        logger.info(
            "  %s %s: r=%.3f  r2_cv=%.3f  n=%d",
            flag, row["label"], row["r"], row["r2_cv"], row["n"],
        )
    if write_plots:
        _regenerate_calibration_plots(aligned, report, calibration)
    return calibration


# ── Main ──

def _setup_logging():
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = str(runtime_log_dir())
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"calibrate_{ts}.log")
    os.makedirs(_OUT_CALIB_DIR, exist_ok=True)
    log = logging.getLogger()
    log.setLevel(logging.INFO)
    log.handlers.clear()
    for h in [logging.FileHandler(log_path, encoding="utf-8"),
              logging.StreamHandler(sys.stdout)]:
        h.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        log.addHandler(h)
    return log_path


def _write_dataframe_atomic(frame: pd.DataFrame, destination: str) -> None:
    """Atomically replace one maintained CSV after complete serialization."""

    temporary = f"{destination}.tmp.{os.getpid()}"
    try:
        frame.to_csv(temporary, index=False, encoding="utf-8-sig")
        os.replace(temporary, destination)
    finally:
        if os.path.isfile(temporary):
            os.unlink(temporary)


def _write_pickle_atomic(payload: dict, destination: str) -> None:
    """Atomically replace one versioned calibration pickle."""

    temporary = f"{destination}.tmp.{os.getpid()}"
    try:
        with open(temporary, "wb") as handle:
            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary, destination)
    finally:
        if os.path.isfile(temporary):
            os.unlink(temporary)


def main(
    plot_only: bool = False,
    force_quantum: bool = False,
    force_dft_multiwfn: bool = False,
    refit_only: bool = False,
    required_mol_ids: list[str] | None = None,
    retry_failed: bool = False,
    preflight_only: bool = False,
):
    _setup_logging()
    os.makedirs(_OUT_CALIB_DIR, exist_ok=True)

    if plot_only:
        # ── Plot-only mode: reload cached aligned CSV + report, skip all xTB/DFT work ──
        if not os.path.isfile(_ALIGNED_CSV):
            logger.error("Aligned data not found: %s — run full calibration first.", _ALIGNED_CSV)
            return None
        if not os.path.isfile(_REPORT_CSV):
            logger.error("Calibration report not found: %s — run full calibration first.", _REPORT_CSV)
            return None

        logger.info("=== Plot-only mode: reloading cached calibration artifacts ===")
        aligned = validate_aligned_identity_contract(
            pd.read_csv(_ALIGNED_CSV, encoding="utf-8-sig")
        )
        report = pd.read_csv(_REPORT_CSV, encoding="utf-8-sig").to_dict(orient="records")
        # Normalize numeric fields read back from CSV (may be numpy types or str)
        for r in report:
            for k in ("r", "r2_cv", "a", "b"):
                if k in r and r[k] != "" and r[k] is not None:
                    try:
                        r[k] = float(r[k])
                    except (ValueError, TypeError):
                        r[k] = 0.0
            for k in ("n",):
                if k in r and r[k] != "" and r[k] is not None:
                    try:
                        r[k] = int(r[k])
                    except (ValueError, TypeError):
                        r[k] = 0
            r["calibrated"] = bool(r.get("calibrated", False))

        calibration = None
        if os.path.isfile(_EXT_CALIB_PATH):
            try:
                with open(_EXT_CALIB_PATH, "rb") as f:
                    calibration = calibration_values_from_asset(
                        pickle.load(f),
                        source=_EXT_CALIB_PATH,
                        expected_scope="extended",
                    )
            except Exception as e:
                logger.warning("Failed to load %s (%s) — using report a/b values.", _EXT_CALIB_PATH, e)
                calibration = None

        logger.info("Loaded aligned (%d molecules) + report (%d descriptors).",
                    len(aligned), len(report))
        _regenerate_calibration_plots(aligned, report, calibration)
        return calibration

    if refit_only:
        if not os.path.isfile(_ALIGNED_CSV):
            raise FileNotFoundError(
                f"Aligned calibration table is missing: {_ALIGNED_CSV}"
            )
        logger.info("=== Refit-only mode: no xTB, Multiwfn, or DFT execution ===")
        aligned = validate_aligned_identity_contract(
            pd.read_csv(_ALIGNED_CSV, encoding="utf-8-sig")
        )
        return fit_calibration_from_aligned(aligned)

    from ..generation.compute_pool_xtb import calculate_raw_quantum
    from ..generation.quantum_cache import SharedQuantumCache
    from ..generation.shared_quantum_calculation_service import (
        SharedQuantumCalculationService,
    )
    records = load_dft_records()
    if not records:
        raise RuntimeError("No registered mol_id-keyed DFT results were found")
    required = {str(value) for value in (required_mol_ids or [])}
    missing_required = sorted(required - {record.mol_id for record in records})
    if missing_required:
        raise FileNotFoundError(
            "Required DFT identities are missing: "
            + ", ".join(missing_required[:20])
        )
    missing_dft_files: list[str] = []
    required_files = (_FCHK_NAME, "job.log", _XYZ_NAME)
    for record in records:
        missing = [name for name in required_files if not (record.directory / name).is_file()]
        if missing:
            missing_dft_files.append(f"{record.mol_id}({','.join(missing)})")
    if missing_dft_files:
        raise FileNotFoundError(
            "DFT preflight failed before shared xTB calculation: "
            + "; ".join(missing_dft_files[:20])
        )
    atom_references = validate_atom_fchk_library()
    logger.info(
        "DFT atom-fchk library: %d elements -> %s",
        len(atom_references),
        _ATOM_FCHK_DIR,
    )
    logger.info("Calibration DFT corpus: %d unique mol_id records", len(records))
    atom_mappings, mapping_rows = audit_dft_atom_mappings(records)
    mapping_audit = pd.DataFrame(mapping_rows).sort_values("mol_id")
    mapping_errors = mapping_audit.loc[mapping_audit["status"].eq("error")]
    mapped_rows = [row for row in mapping_rows if row.get("status") == "mapped"]
    method_counts = {
        str(method): int(count)
        for method, count in pd.Series(
            [row.get("method", "") for row in mapped_rows],
            dtype="string",
        ).value_counts().items()
    }
    direct_mismatches = sum(
        not bool(row.get("direct_smiles_index_match")) for row in mapped_rows
    )
    logger.info(
        "DFT fchk atom mapping: mapped=%d/%d errors=%d direct-order-mismatch=%d methods=%s",
        len(atom_mappings),
        len(records),
        len(mapping_errors),
        direct_mismatches,
        method_counts,
    )
    if not preflight_only:
        _write_dataframe_atomic(mapping_audit, _DFT_ATOM_MAPPING_AUDIT)
        logger.info("DFT atom-mapping audit: %s", _DFT_ATOM_MAPPING_AUDIT)
    if not mapping_errors.empty:
        details = "; ".join(
            f"{row.mol_id}: {row.reason}"
            for row in mapping_errors.head(20).itertuples(index=False)
        )
        raise RuntimeError(
            "DFT fchk atom mapping failed before shared xTB calculation: "
            + details
        )
    dft_multiwfn_coverage = audit_dft_multiwfn_outputs(records)
    logger.info(
        "DFT Multiwfn baseline: esp=%d/%d adch=%d/%d volpol=%d/%d",
        dft_multiwfn_coverage["esp"]["complete"],
        len(records),
        dft_multiwfn_coverage["adch"]["complete"],
        len(records),
        dft_multiwfn_coverage["volpol"]["complete"],
        len(records),
    )
    for task, values in dft_multiwfn_coverage.items():
        incomplete_ids = values["incomplete_mol_ids"]
        if incomplete_ids:
            logger.warning(
                "DFT Multiwfn %s incomplete: %d; first=%s",
                task,
                len(incomplete_ids),
                ",".join(incomplete_ids[:10]),
            )

    candidates = [record.quantum_candidate() for record in records]
    service = SharedQuantumCalculationService()
    plan = service.plan(
        candidates,
        force=force_quantum,
        retry_failed=retry_failed,
    )
    logger.info(
        "Shared quantum baseline: complete=%d/%d tomb=%d to_calculate=%d",
        plan.valid_cached,
        plan.unique,
        plan.tombstoned,
        plan.to_calculate,
    )
    if preflight_only:
        logger.info("Preflight only: no xTB, AIMNet2, Multiwfn, or DFT work executed")
        return {
            "dft_records": len(records),
            "valid_cached": plan.valid_cached,
            "tombstoned": plan.tombstoned,
            "to_calculate": plan.to_calculate,
            "dft_multiwfn_complete": {
                task: values["complete"]
                for task, values in dft_multiwfn_coverage.items()
            },
            "dft_atom_mapping": {
                "mapped": len(atom_mappings),
                "errors": len(mapping_errors),
                "direct_order_mismatch": direct_mismatches,
                "methods": method_counts,
            },
        }
    service.calculate(
        candidates,
        calculator=calculate_raw_quantum,
        force=force_quantum,
        retry_failed=retry_failed,
    )

    cache = SharedQuantumCache()
    xtb_rows = []
    unmatched_rows: list[dict] = []
    for record in records:
        entry = cache.lookup(record.canonical_smiles)
        if not isinstance(entry, dict) or entry.get("status") == "failed":
            unmatched_rows.append({
                "mol_id": record.mol_id,
                "canonical_smiles": record.canonical_smiles,
                "head_type": record.head_type,
                "status": "failed" if isinstance(entry, dict) else "missing",
                "reason": (
                    str(entry.get("reason", "failed shared quantum result"))
                    if isinstance(entry, dict)
                    else "shared quantum result is missing after calculation"
                ),
            })
            continue
        xtb_rows.append({
            "mol_id": record.mol_id,
            "canonical_smiles": record.canonical_smiles,
            "head_type": record.head_type,
            **entry.get("props", {}),
        })
    pd.DataFrame(
        unmatched_rows,
        columns=["mol_id", "canonical_smiles", "head_type", "status", "reason"],
    ).to_csv(_UNMATCHED_CSV, index=False, encoding="utf-8-sig")
    if unmatched_rows:
        logger.warning(
            "DFT/xTB unmatched after calculation: %d records; audit=%s",
            len(unmatched_rows),
            _UNMATCHED_CSV,
        )
    if not xtb_rows:
        raise RuntimeError("No DFT identities have a complete shared xTB result")

    xtb_df = pd.DataFrame(xtb_rows).sort_values("mol_id")
    xtb_df.to_csv(_XTB_CSV, index=False, encoding="utf-8-sig")
    logger.info("xTB: %d mol_id records -> %s", len(xtb_df), _XTB_CSV)

    dft_multiwfn_stats = _run_dft_multiwfn_batch(
        records,
        force=force_dft_multiwfn,
    )
    failed_dft_tasks = {
        task: values["failed"]
        for task, values in dft_multiwfn_stats.items()
        if values["failed"]
    }
    if failed_dft_tasks:
        raise RuntimeError(
            "DFT Multiwfn corpus is incomplete; calibration was not fitted: "
            + ", ".join(
                f"{task}={count}"
                for task, count in sorted(failed_dft_tasks.items())
            )
        )

    dft_rows = []
    for record in records:
        row_dft = {
            "mol_id": record.mol_id,
            "canonical_smiles": record.canonical_smiles,
            "head_type": record.head_type,
        }
        row_dft.update(
            parse_dft_multiwfn(record, atom_mappings[record.mol_id])
        )
        dft_rows.append(row_dft)

    dft_multiwfn = pd.DataFrame(dft_rows).sort_values("mol_id")
    dft_eprop = extract_records(records, strict=True).sort_values("mol_id")
    dft_eprop.to_csv(_DFT_CSV, index=False, encoding="utf-8-sig")
    identity_columns = ["mol_id", "canonical_smiles", "head_type"]
    electronic_columns = {
        "homo_ev", "homo_ha", "lumo_ev", "lumo_ha", "gap_ev",
        "scf_energy_ha", "dipole_debye", "dipole_x", "dipole_y", "dipole_z",
    }
    dft_3d_columns = identity_columns + [
        column
        for column in dft_eprop.columns
        if column not in set(identity_columns) | electronic_columns
    ]
    dft_eprop.loc[:, dft_3d_columns].to_csv(
        dft_3d_descriptors_path(),
        index=False,
        encoding="utf-8-sig",
    )
    eprop_columns = ["mol_id"] + [
        column for column in dft_eprop.columns if column in electronic_columns
    ]
    dft_df = dft_multiwfn.merge(
        dft_eprop.loc[:, eprop_columns],
        on="mol_id",
        how="inner",
        validate="one_to_one",
    )
    logger.info("DFT Multiwfn: %d molecules", len(dft_df))

    dft_payload = dft_df.drop(columns=["canonical_smiles", "head_type"])
    aligned = xtb_df.merge(
        dft_payload,
        on="mol_id",
        how="inner",
        validate="one_to_one",
    )
    if len(aligned) != len(xtb_df):
        raise RuntimeError(
            f"mol_id alignment is incomplete: aligned={len(aligned)}, xTB={len(xtb_df)}"
        )
    aligned[ALIGNED_MAPPING_CONTRACT_COLUMN] = DFT_ATOM_MAPPING_CONTRACT
    aligned = validate_aligned_identity_contract(aligned)
    _write_dataframe_atomic(aligned, _ALIGNED_CSV)
    logger.info("Aligned by mol_id: %d molecules -> %s", len(aligned), _ALIGNED_CSV)

    return fit_calibration_from_aligned(aligned)


def _regenerate_calibration_plots(aligned: pd.DataFrame, report: list,
                                   calibration: dict = None):
    """(Re)draw xTB→DFT calibration scatter plots from aligned data + report.

    Reads no cached files and performs no recomputation — uses only the
    in-memory aligned DataFrame and the calibration report. When called via
    ``--plot-only``, both are loaded from disk by ``main(plot_only=True)``.

    Args:
        aligned: DataFrame with xTB + DFT columns per molecule (saved as
                 xtb_dft_aligned.csv by main()).
        report: list of per-descriptor dicts (label, xtb_key, dft_key,
                a, b, r, r2_cv, n, calibrated) — saved as
                calibration_extended_report.csv by main().
        calibration: optional calibration dict (label → {a, b, ...}); if None,
                     a/b are read from the report rows directly.
    """
    try:
        from ..core.visualize import plot_calibration_scatter
        from ..config import Config as _CalibCfg
    except Exception as e:
        logger.warning("Calibration plotting skipped (import failed): %s", e)
        return

    _calib_cfg = _CalibCfg()
    _plot_dir = os.path.join(_OUT_CALIB_DIR, "calibration_plots")
    os.makedirs(_plot_dir, exist_ok=True)
    n_plotted = 0
    for r in report:
        if not r.get("calibrated"):
            continue
        xtb_key = r.get("xtb_key")
        dft_key = r.get("dft_key")
        label = r["label"]
        if not xtb_key or not dft_key:
            continue
        if xtb_key not in aligned.columns or dft_key not in aligned.columns:
            continue
        x_raw = aligned[xtb_key].values.astype(float)
        y_dft = aligned[dft_key].values.astype(float)
        mask = np.isfinite(x_raw) & np.isfinite(y_dft)
        if mask.sum() < 3:
            continue
        x_raw, y_dft = x_raw[mask], y_dft[mask]
        # a/b come from the calibration dict (post-merge values) when available;
        # otherwise fall back to the rounded values stored in the report row.
        if calibration is not None and label in calibration:
            a = float(calibration[label]["a"])
            b = float(calibration[label]["b"])
        else:
            a = float(r.get("a", 1.0))
            b = float(r.get("b", 0.0))
        x_cal = a * x_raw + b
        metrics = {"r": r["r"], "r2_cv": r["r2_cv"], "a": a, "b": b,
                   "n": int(r["n"])}
        save_path = os.path.join(_plot_dir, f"calib_{label}.png")
        try:
            plot_calibration_scatter(x_raw, x_cal, y_dft, label,
                                      metrics, save_path, _calib_cfg)
            n_plotted += 1
        except Exception as e:
            logger.warning("Calibration plot failed for %s: %s", label, e)
    logger.info("Calibration plots: %d descriptors plotted → %s", n_plotted, _plot_dir)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="xTB→DFT calibration")
    parser.add_argument("--plot-only", action="store_true",
                        help="Skip xTB/DFT recomputation; reload cached aligned CSV + "
                             "report and regenerate calibration_plots/ only")
    parser.add_argument(
        "--force-quantum",
        action="store_true",
        help="Recompute shared raw quantum entries for the selected DFT mol_id set",
    )
    parser.add_argument(
        "--force-dft-multiwfn",
        action="store_true",
        help="Regenerate DFT ESP/ADCH/VolPol outputs before fitting",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Retry failed shared-cache tombstones in the selected DFT mol_id set",
    )
    parser.add_argument(
        "--mol-id",
        action="append",
        default=[],
        help=(
            "Require a mol_id to exist in the full calibration corpus; may be "
            "repeated or comma-separated"
        ),
    )
    parser.add_argument(
        "--refit-only",
        action="store_true",
        help="Refit calibration assets from xtb_dft_aligned.csv without quantum work",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Validate DFT files and report shared-cache coverage without calculation",
    )
    args = parser.parse_args()
    if sum(bool(value) for value in (args.plot_only, args.refit_only, args.preflight)) > 1:
        parser.error("--plot-only, --refit-only, and --preflight are mutually exclusive")
    if (args.plot_only or args.refit_only) and (
        args.force_quantum
        or args.force_dft_multiwfn
        or args.retry_failed
        or args.mol_id
    ):
        parser.error(
            "--force-quantum, --force-dft-multiwfn, --retry-failed, and "
            "--mol-id require full calibration"
        )
    if args.preflight and (
        args.force_quantum or args.force_dft_multiwfn or args.retry_failed
    ):
        parser.error(
            "--force-quantum, --force-dft-multiwfn, and --retry-failed "
            "cannot be used with --preflight"
        )
    required_mol_ids = [
        value.strip()
        for group in args.mol_id
        for value in group.split(",")
        if value.strip()
    ]
    main(
        plot_only=args.plot_only,
        force_quantum=args.force_quantum,
        force_dft_multiwfn=args.force_dft_multiwfn,
        refit_only=args.refit_only,
        required_mol_ids=required_mol_ids or None,
        retry_failed=args.retry_failed,
        preflight_only=args.preflight,
    )
