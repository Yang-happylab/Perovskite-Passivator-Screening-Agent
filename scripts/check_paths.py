"""Print portable pool_bo path resolution without running calculations."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))

from pool_bo.paths import (
    DATA_ROOT,
    PROJECT_ROOT,
    atom_fchk_dir,
    atom_refs_dir,
    dft_root,
    multiwfn_candidates,
    multiwfn_lib_dir,
    multiwfn_settings_path,
    runtime_log_dir,
    three_dmol_js_path,
    xtb_candidates,
)


def _show(label: str, path: Path, required: bool = False) -> None:
    exists = path.exists()
    state = "[PASS]" if exists or not required else "[FAIL]"
    print(f"{state} {label}: {path} exists={str(exists).lower()}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Print portable pool_bo path resolution without running calculations."
    )
    parser.parse_args(argv)
    _show("project_root", PROJECT_ROOT, required=True)
    print(f"[PASS] module_entry_parent: {PROJECT_ROOT.parent}")
    print("[PASS] module_entry_command: python -m pool_bo.<module>")
    _show("data_root", DATA_ROOT, required=True)
    _show("runtime_log_dir", runtime_log_dir())
    _show("dft_root", dft_root())
    _show("atom_fchk_dir", atom_fchk_dir())
    _show("atom_refs_dir", atom_refs_dir(), required=True)
    _show("multiwfn_settings", multiwfn_settings_path())
    _show("3dmol_js", three_dmol_js_path())

    multiwfn = next(
        (path for path in multiwfn_candidates() if path.is_file()),
        None,
    )
    if multiwfn:
        _show("multiwfn_exe", multiwfn, required=True)
        lib_dir = multiwfn_lib_dir(multiwfn)
        if lib_dir:
            _show("multiwfn_lib_dir", lib_dir)
    else:
        print("[FAIL] multiwfn_exe: not found; set MULTIWFN_EXE")

    xtb_on_path = shutil.which("xtb")
    xtb = (
        Path(xtb_on_path).resolve()
        if xtb_on_path else next(
            (path for path in xtb_candidates() if path.is_file()),
            None,
        )
    )
    if xtb:
        _show("xtb_exe", xtb, required=True)
    else:
        print("[FAIL] xtb_exe: not found; set XTB_EXE or activate BO_env")

    print("[PASS] project paths resolve from the repository root")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
