# -*- coding: utf-8 -*-
"""
DFT-xTB 3D structure comparison viewer

Display optimized xTB GFN2 and DFT B3LYP/def2-SVP structures side by side.
Each molecule is rendered as paired 3Dmol.js views.

Usage:
    python -m pool_bo.scripts.dft_xtb_structure_viewer
    python -m pool_bo.scripts.dft_xtb_structure_viewer --mol-id m2_xxx,m2_yyy
    python -m pool_bo.scripts.dft_xtb_structure_viewer --audit-only
"""

import argparse
import base64
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

from pool_bo.calibration.dft_library import load_dft_records
from pool_bo.generation.molecule_identity import is_molecule_id, structure_path
from pool_bo.generation.quantum_cache import SharedQuantumCache
from pool_bo.paths import (
    versioned_output,
    PROJECT_ROOT,
    shared_quantum_structures_dir,
    three_dmol_js_path,
    viewer_output_root,
)
from pool_bo.quantum.atom_mapping import (
    plain_connectivity_graph as _plain_connectivity_graph,
    reference_connectivity_graph as _reference_connectivity_graph,
    reference_to_geometry_matches as _reference_to_xyz_matches,
)


# UI configuration
BATCH_SIZE = 6
WINDOW_WIDTH = 1600
WINDOW_HEIGHT = 1000
VIEWER_HEIGHT = 300
WINDOW_TITLE = "xTB vs DFT 3D Structure Comparison"

# 3Dmol.js source
LOCAL_3DMOL_JS_PATH = str(three_dmol_js_path())
USE_LOCAL_3DMOL_JS = Path(LOCAL_3DMOL_JS_PATH).is_file()


def _configure_webengine_environment() -> bool:
    """Use Chromium software compositing by default on Linux/WSL."""
    if not sys.platform.startswith("linux"):
        return False
    if os.environ.get("POOL_BO_GUI_FORCE_SOFTWARE_RENDERING", "1") == "0":
        return False
    os.environ["QT_OPENGL"] = "software"
    os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
    flags = os.environ.get("QTWEBENGINE_CHROMIUM_FLAGS", "")
    for flag in ("--disable-gpu", "--disable-gpu-compositing"):
        if flag not in flags.split():
            flags = f"{flags} {flag}".strip()
    os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = flags
    return True


_configure_webengine_environment()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=WINDOW_TITLE)
    parser.add_argument(
        "--mol-id",
        type=str,
        default="",
        help="Comma-separated mol_id values (default: all registered DFT results)",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Validate current DFT/shared-cache structure pairs and write CSV without opening Qt",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Versioned viewer report directory (default: outputs/viewers/dft_xtb/run_vN)",
    )
    return parser


if "-h" in sys.argv or "--help" in sys.argv:
    _build_parser().parse_args()

QT_IMPORT_ERROR: Exception | None = None
try:
    from PyQt5.QtCore import QUrl, Qt
    from PyQt5.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QGridLayout, QPushButton, QLabel, QMessageBox, QFrame, QSizePolicy,
        QCheckBox, QLineEdit,
    )
    from PyQt5.QtWebEngineWidgets import QWebEngineView

    FRAME_STYLED_PANEL = QFrame.StyledPanel
    TEXT_RICH = Qt.RichText
    ALIGN_CENTER = Qt.AlignCenter
    SIZE_EXPANDING = QSizePolicy.Expanding
    app_exec = lambda app: app.exec_()
except ImportError as pyqt5_exc:
    try:
        from PyQt6.QtCore import QUrl, Qt
        from PyQt6.QtWidgets import (
            QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
            QGridLayout, QPushButton, QLabel, QMessageBox, QFrame, QSizePolicy,
            QCheckBox, QLineEdit,
        )
        from PyQt6.QtWebEngineWidgets import QWebEngineView

        FRAME_STYLED_PANEL = QFrame.Shape.StyledPanel
        TEXT_RICH = Qt.TextFormat.RichText
        ALIGN_CENTER = Qt.AlignmentFlag.AlignCenter
        SIZE_EXPANDING = QSizePolicy.Policy.Expanding
        app_exec = lambda app: app.exec()
    except ImportError as pyqt6_exc:
        QT_IMPORT_ERROR = pyqt6_exc
        QFrame = object
        QMainWindow = object


# Data loading

def _read_xyz(path: str | Path) -> tuple[list[str], np.ndarray]:
    source = Path(path)
    lines = source.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 2:
        raise ValueError(f"XYZ is incomplete: {source}")
    n = int(lines[0].strip())
    if n < 1 or len(lines) < n + 2:
        raise ValueError(f"XYZ atom count is invalid: {source}")
    symbols, positions = [], []
    for line in lines[2:2 + n]:
        p = line.strip().split()
        if len(p) < 4:
            raise ValueError(f"XYZ atom line is incomplete: {source}")
        symbols.append(p[0])
        positions.append([float(p[1]), float(p[2]), float(p[3])])
    coordinates = np.asarray(positions, dtype=float)
    if not np.isfinite(coordinates).all():
        raise ValueError(f"XYZ contains non-finite coordinates: {source}")
    return symbols, coordinates


def _compute_rmsd(pos_a, pos_b, symbols):
    """Kabsch-aligned heavy-atom RMSD."""
    if np.shape(pos_a) != np.shape(pos_b) or len(symbols) != len(pos_a):
        raise ValueError("RMSD inputs have inconsistent shapes")
    amap = {"H": 1, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9,
            "Si": 14, "P": 15, "S": 16, "Cl": 17, "Br": 35, "I": 53}
    numbers = np.array([amap.get(s, 0) for s in symbols], dtype=int)
    mask = numbers > 1
    if mask.sum() < 2:
        return float("nan")
    a, b = pos_a[mask], pos_b[mask]
    ca, cb = a.mean(0), b.mean(0)
    ac, bc = a - ca, b - cb
    u, _singular, vt = np.linalg.svd(bc.T @ ac)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    aligned = bc @ rotation
    return float(np.sqrt(np.mean(np.sum((ac - aligned) ** 2, axis=1))))


def _topology_mapped_rmsd(
    canonical_smiles: str,
    symbols_a: list[str],
    positions_a: np.ndarray,
    symbols_b: list[str],
    positions_b: np.ndarray,
) -> tuple[float, int]:
    """Return minimum heavy-atom RMSD over deterministic graph mappings."""

    heavy_a = [index for index, symbol in enumerate(symbols_a) if symbol != "H"]
    heavy_b = [index for index, symbol in enumerate(symbols_b) if symbol != "H"]
    elements_a = sorted(symbols_a[index] for index in heavy_a)
    elements_b = sorted(symbols_b[index] for index in heavy_b)
    if elements_a != elements_b:
        raise ValueError("atom_composition_mismatch")
    matches_a = _reference_to_xyz_matches(
        canonical_smiles, symbols_a, positions_a
    )
    matches_b = _reference_to_xyz_matches(
        canonical_smiles, symbols_b, positions_b
    )
    if not matches_a or not matches_b:
        raise ValueError("connectivity_mapping_failed")
    heavy_positions_a = positions_a[heavy_a]
    heavy_positions_b = positions_b[heavy_b]
    # The xTB structure normally retains canonical SMILES atom order. If it
    # does not, its first deterministic graph match is still sufficient; all
    # DFT automorphisms are searched against that fixed reference ordering.
    reference_a = heavy_positions_a[list(matches_a[0])]
    best = float("inf")
    for mapping in matches_b:
        candidate_b = heavy_positions_b[list(mapping)]
        value = _compute_rmsd(
            reference_a,
            candidate_b,
            ["C"] * len(reference_a),
        )
        best = min(best, value)
    if not np.isfinite(best):
        raise ValueError("connectivity_mapping_failed")
    return best, len(matches_b)


def _parse_mol_ids(value: str) -> set[str] | None:
    selected = {part.strip() for part in value.split(",") if part.strip()}
    if not selected:
        return None
    invalid = sorted(stable_id for stable_id in selected if not is_molecule_id(stable_id))
    if invalid:
        raise ValueError("Non-current mol_id values: " + ", ".join(invalid))
    return selected


def _xyz_text(mol_id: str, method: str, symbols: list[str], positions: np.ndarray) -> str:
    rows = [f"{len(symbols)}", f"mol_id={mol_id} {method}"]
    rows.extend(
        f"{symbol} {point[0]:.6f} {point[1]:.6f} {point[2]:.6f}"
        for symbol, point in zip(symbols, positions)
    )
    return "\n".join(rows)


def load_comparisons(
    selected_mol_ids: set[str] | None = None,
    *,
    cache: SharedQuantumCache | None = None,
) -> tuple[list[dict], list[dict]]:
    """Load strictly identity-matched DFT/xTB pairs and a complete audit."""

    records = load_dft_records(required_mol_ids=selected_mol_ids)
    cache = cache or SharedQuantumCache()
    cache_rows = cache.entries_by_mol_ids({record.mol_id for record in records})
    comparisons: list[dict] = []
    audit: list[dict] = []
    for record in records:
        mol_id = record.mol_id
        xtb_path = structure_path(shared_quantum_structures_dir(), mol_id)
        dft_path = record.directory / "final_structure.xyz"
        row = {
            "mol_id": mol_id,
            "canonical_smiles": record.canonical_smiles,
            "head_type": record.head_type,
            "status": "unavailable",
            "reason": "",
            "xtb_path": str(xtb_path),
            "dft_path": str(dft_path),
            "rmsd": "",
            "atom_mapping": "",
        }
        cache_entry = cache_rows.get(mol_id)
        if cache_entry is None:
            row["reason"] = "missing_current_shared_cache_entry"
            audit.append(row)
            continue
        if cache_entry.get("status") == "failed":
            row["reason"] = "shared_cache_tombstone"
            audit.append(row)
            continue
        if (
            cache_entry.get("canonical_smiles") != record.canonical_smiles
            or int(cache_entry.get("head_type", 0)) != record.head_type
        ):
            row["status"] = "error"
            row["reason"] = "dft_shared_cache_identity_mismatch"
            audit.append(row)
            continue
        if not xtb_path.is_file():
            row["reason"] = "missing_shared_xtb_structure"
            audit.append(row)
            continue
        if not dft_path.is_file():
            row["reason"] = "missing_dft_final_structure"
            audit.append(row)
            continue
        try:
            syms_x, pos_x = _read_xyz(xtb_path)
            syms_d, pos_d = _read_xyz(dft_path)
            rmsd, mapping_count = _topology_mapped_rmsd(
                record.canonical_smiles,
                syms_x,
                pos_x,
                syms_d,
                pos_d,
            )
            mapping_mode = (
                "same_symbol_order" if syms_x == syms_d else "reordered_symbols"
            )
            row["atom_mapping"] = (
                f"connectivity_isomorphism:{mapping_mode}:{mapping_count}"
            )
            if not np.isfinite(rmsd):
                row["status"] = "error"
                row["reason"] = "insufficient_heavy_atoms"
                audit.append(row)
                continue

            comparisons.append({
                "mol_id": mol_id,
                "rmsd": rmsd,
                "xyz_xtb": _xyz_text(mol_id, "xTB GFN2", syms_x, pos_x),
                "xyz_dft": _xyz_text(mol_id, "DFT B3LYP/def2-SVP", syms_d, pos_d),
                "xtb_path": str(xtb_path),
                "dft_path": str(dft_path),
            })
            row["status"] = "ready"
            row["rmsd"] = f"{rmsd:.10g}"
            audit.append(row)
        except Exception as exc:
            row["status"] = "error"
            row["reason"] = f"structure_read_or_alignment_failure:{exc}"
            audit.append(row)

    comparisons.sort(key=lambda x: x["mol_id"])
    audit.sort(key=lambda x: x["mol_id"])
    return comparisons, audit


def write_comparison_audit(rows: list[dict], output_dir: Path | None = None) -> Path:
    if output_dir is not None:
        destination = output_dir.resolve()
        destination.mkdir(parents=True, exist_ok=False)
    else:
        destination = versioned_output(viewer_output_root() / "dft_xtb")
    path = destination / "structure_comparison_audit.csv"
    fields = [
        "mol_id", "canonical_smiles", "head_type", "status", "reason",
        "xtb_path", "dft_path", "rmsd", "atom_mapping",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


# 3Dmol HTML helpers

def _3dmol_script_tag() -> str:
    """Return an offline-first 3Dmol script tag for QtWebEngine."""
    if USE_LOCAL_3DMOL_JS:
        try:
            # ``Path.as_uri`` handles both Windows drive paths and WSL paths;
            # hand-built ``file:///`` URLs are incorrect for one of them.
            source_uri = Path(LOCAL_3DMOL_JS_PATH).resolve().as_uri()
            return f'<script src="{source_uri}" onerror="window._3dmolLoadError=true"></script>'
        except (OSError, ValueError):
            pass
    return '<script src="https://3dmol.org/build/3Dmol-min.js" onerror="window._3dmolLoadError=true"></script>'


def _build_dual_molecule_html(title, xyz_left, xyz_right, left_label, right_label):
    """Build HTML with two 3Dmol viewers side-by-side in one card."""
    xyz_l_json = json.dumps(xyz_left, ensure_ascii=False)
    xyz_r_json = json.dumps(xyz_right, ensure_ascii=False)
    script_tag = _3dmol_script_tag()

    html = f"""
    <!DOCTYPE html>
    <html lang="zh-CN">
    <head>
        <meta charset="utf-8">
        {script_tag}
        <style>
            * {{ box-sizing: border-box; }}
            html, body {{
                margin: 0; padding: 0; width: 100%; height: 100%;
                overflow: hidden; background: white;
                font-family: Arial, sans-serif;
            }}
            .dual-container {{
                display: flex; flex-direction: row;
                width: 100%; height: 100%; gap: 0;
            }}
            .viewer-half {{
                flex: 1; position: relative; height: 100%;
                border-right: 1px solid #eee;  /* Divider */
            }}
            .viewer-half:last-child {{
                border-right: none;
            }}
            .viewer-label {{
                position: absolute; top: 4px; left: 8px; z-index: 10;
                font-size: 12px; font-weight: bold; padding: 2px 8px;
                border-radius: 4px; pointer-events: none;
            }}
            .label-left {{ background: rgba(70,130,180,0.85); color: white; }}
            .label-right {{ background: rgba(205,133,63,0.85); color: white; }}
            .viewer-3d {{
                width: 100%; height: 100%; display: block;
            }}
            .viewer-error {{
                position: absolute; inset: 42% 8px auto 8px; z-index: 20;
                padding: 10px 12px; border: 1px solid #e1a7a7;
                border-radius: 6px; background: #fff5f5; color: #8a1c1c;
                font-size: 13px; text-align: center;
            }}
        </style>
    </head>
    <body>
        <div class="dual-container">
            <div class="viewer-half">
                <div class="viewer-label label-left">{left_label}</div>
                <div id="viewer-left" class="viewer-3d"></div>
            </div>
            <div class="viewer-half">
                <div class="viewer-label label-right">{right_label}</div>
                <div id="viewer-right" class="viewer-3d"></div>
            </div>
        </div>
        <div id="viewer-error" class="viewer-error" hidden></div>

        <script>
            window._viewersReady = false;
            window._viewers = [];
            if (typeof window._3dmolLoadError === "undefined") window._3dmolLoadError = false;

            function showViewerError(message) {{
                const errorEl = document.getElementById("viewer-error");
                if (!errorEl) return;
                errorEl.textContent = message;
                errorEl.hidden = false;
            }}

            function initViewers() {{
                const leftEl = document.getElementById("viewer-left");
                const rightEl = document.getElementById("viewer-right");

                if (window._3dmolLoadError || typeof window.$3Dmol === "undefined") {{
                    showViewerError("3Dmol.js could not be loaded. The local vendor asset or network source is unavailable.");
                    return;
                }}

                function build(idx, el, xyzData) {{
                    const v = window.$3Dmol.createViewer(el, {{
                        backgroundColor: "white"
                    }});
                    v.addModel(xyzData, "xyz");
                    v.setStyle({{}}, {{stick: {{colorscheme: "Jmol"}}, sphere: {{scale: 0.25, colorscheme: "Jmol"}}}});
                    v.zoomTo();
                    v.render();
                    return v;
                }}

                try {{
                    window._viewers = [
                        build(0, leftEl, {xyz_l_json}),
                        build(1, rightEl, {xyz_r_json}),
                    ];
                    window._viewersReady = true;
                }} catch(e) {{
                    console.error(e);
                    showViewerError("3D structure rendering failed: " + (e.message || e));
                }}
            }}

            function rotateViewers() {{
                if (!window._viewersReady) return;
                window._viewers.forEach(function(v) {{
                    v.spin("y", 0.3);
                }});
            }}

            window.addEventListener("load", function() {{
                setTimeout(function() {{
                    initViewers();
                    setTimeout(rotateViewers, 300);
                }}, 200);
            }});
        </script>
    </body>
    </html>
    """
    return html


# Compare card

class CompareCard(QFrame):
    def __init__(self, comp, viewer_height=VIEWER_HEIGHT):
        super().__init__()
        self.comp = comp
        self.viewer_height = viewer_height

        self.setFrameShape(FRAME_STYLED_PANEL)
        self.setObjectName("CompareCard")
        self.setStyleSheet("""
            QFrame#CompareCard {
                background: white;
                border: 1px solid #d9d9d9;
                border-radius: 10px;
            }
        """)

        layout = QVBoxLayout()
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(4)
        self.setLayout(layout)

        # Title
        rmsd = comp["rmsd"]
        if rmsd < 0.5:
            cat, color = "[excellent]", "#228B22"
        elif rmsd < 1.0:
            cat, color = "[good]", "#B8860B"
        elif rmsd < 2.0:
            cat, color = "[deviation]", "#CD853F"
        else:
            cat, color = "[poor]", "#B22222"

        title = QLabel()
        title.setText(
            f'<b style="font-size:14px">mol_id {comp["mol_id"]}</b>&nbsp;&nbsp;'
            f'<span style="font-size:14px;color:{color}">RMSD: {rmsd:.4f} A  {cat}</span>'
        )
        title.setTextFormat(TEXT_RICH)
        title.setAlignment(ALIGN_CENTER)
        title.setStyleSheet("padding: 4px;")
        layout.addWidget(title)

        # Dual 3D viewer
        self.webview = QWebEngineView()
        settings = self.webview.settings()
        attributes = getattr(type(settings), "WebAttribute", type(settings))
        local_files = getattr(attributes, "LocalContentCanAccessFileUrls", None)
        if local_files is not None:
            settings.setAttribute(local_files, True)
        self.webview.setMinimumHeight(self.viewer_height)
        self.webview.setSizePolicy(SIZE_EXPANDING, SIZE_EXPANDING)
        layout.addWidget(self.webview, stretch=1)

        self.load_molecule()

    def load_molecule(self):
        html = _build_dual_molecule_html(
            f"mol_id {self.comp['mol_id']}",
            self.comp["xyz_dft"],
            self.comp["xyz_xtb"],
            "DFT  B3LYP/def2-SVP",
            "xTB  GFN2",
        )
        # Give local 3Dmol.js a file origin. Without a base URL QtWebEngine
        # treats setHtml content as about:blank and may block local scripts.
        self.webview.setHtml(html, QUrl.fromLocalFile(str(PROJECT_ROOT)))


# Main window

class CompareViewer(QMainWindow):
    def __init__(self, comparisons, output_dir: Path):
        super().__init__()
        self.all = comparisons
        self.output_dir = output_dir
        self.filtered = list(comparisons)
        self.batches = self._chunk(self.filtered, BATCH_SIZE)
        self.batch_idx = 0

        self.setWindowTitle(WINDOW_TITLE)
        self.resize(WINDOW_WIDTH, WINDOW_HEIGHT)

        self.central = QWidget()
        self.setCentralWidget(self.central)
        self.main_layout = QVBoxLayout()
        self.main_layout.setContentsMargins(12, 12, 12, 12)
        self.main_layout.setSpacing(10)
        self.central.setLayout(self.main_layout)

        self._build_top_bar()
        self._build_grid()
        self._update_batch()

    def _chunk(self, lst, n):
        return [lst[i:i + n] for i in range(0, len(lst), n)]

    def _build_top_bar(self):
        bar = QHBoxLayout()

        bar.addWidget(QLabel("mol_id search:"))
        self.id_input = QLineEdit()
        self.id_input.setPlaceholderText("Comma-separated; leave blank for all")
        self.id_input.setFixedWidth(200)
        self.id_input.returnPressed.connect(self._on_filter)
        bar.addWidget(self.id_input)
        bar.addSpacing(16)

        self.cb_excellent = QCheckBox("<0.5 A excellent")
        self.cb_good = QCheckBox("0.5-1.0 A good")
        self.cb_poor = QCheckBox("1.0-2.0 A deviation")
        self.cb_bad = QCheckBox(">2.0 A poor")
        for cb in [self.cb_excellent, self.cb_good, self.cb_poor, self.cb_bad]:
            cb.setChecked(True)
            cb.stateChanged.connect(self._on_filter)
        bar.addWidget(self.cb_excellent)
        bar.addWidget(self.cb_good)
        bar.addWidget(self.cb_poor)
        bar.addWidget(self.cb_bad)
        bar.addStretch()

        self.btn_prev = QPushButton("Previous batch")
        self.btn_next = QPushButton("Next batch")
        self.save_btn = QPushButton("Export current batch screenshots")
        self.info_label = QLabel("")
        self.info_label.setStyleSheet("font-size: 14px; color: #333;")

        self.btn_prev.clicked.connect(self._nav_prev)
        self.btn_next.clicked.connect(self._nav_next)
        self.save_btn.clicked.connect(self._export_png)

        bar.addWidget(self.info_label)
        bar.addSpacing(8)
        bar.addWidget(self.btn_prev)
        bar.addWidget(self.btn_next)
        bar.addWidget(self.save_btn)
        self.main_layout.addLayout(bar)

    def _build_grid(self):
        self.grid_container = QWidget()
        self.grid_layout = QGridLayout()
        self.grid_layout.setContentsMargins(0, 0, 0, 0)
        self.grid_layout.setHorizontalSpacing(12)
        self.grid_layout.setVerticalSpacing(12)
        self.grid_container.setLayout(self.grid_layout)
        self.main_layout.addWidget(self.grid_container, stretch=1)

    def _clear_grid(self):
        self.current_cards = []
        while self.grid_layout.count():
            item = self.grid_layout.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()

    def _on_filter(self):
        wanted_ids = None
        txt = self.id_input.text().strip()
        if txt:
            try:
                wanted_ids = _parse_mol_ids(txt)
            except ValueError as exc:
                QMessageBox.warning(self, "Invalid mol_id format", str(exc))
                return

        cat_wanted = set()
        if self.cb_excellent.isChecked():
            cat_wanted.add("e")
        if self.cb_good.isChecked():
            cat_wanted.add("g")
        if self.cb_poor.isChecked():
            cat_wanted.add("p")
        if self.cb_bad.isChecked():
            cat_wanted.add("b")

        def _cat(r):
            if r < 0.5: return "e"
            if r < 1.0: return "g"
            if r < 2.0: return "p"
            return "b"

        self.filtered = []
        for c in self.all:
            if wanted_ids is not None and c["mol_id"] not in wanted_ids:
                continue
            if _cat(c["rmsd"]) not in cat_wanted:
                continue
            self.filtered.append(c)

        self.batches = self._chunk(self.filtered, BATCH_SIZE)
        self.batch_idx = 0

        stats = ""
        if self.filtered:
            vals = [c["rmsd"] for c in self.filtered if not np.isnan(c["rmsd"])]
            if vals:
                stats = f"  avg RMSD={np.mean(vals):.3f} A  median={np.median(vals):.3f} A"
        self.info_label.setText(f"Showing {len(self.filtered)}/{len(self.all)} molecules{stats}")

        self._update_batch()

    def _nav_prev(self):
        if self.batch_idx > 0:
            self.batch_idx -= 1
            self._update_batch()

    def _nav_next(self):
        if self.batch_idx + 1 < len(self.batches):
            self.batch_idx += 1
            self._update_batch()

    def _update_batch(self):
        self._clear_grid()
        total = len(self.batches)

        if total == 0:
            self.btn_prev.setEnabled(False)
            self.btn_next.setEnabled(False)
            self.save_btn.setEnabled(False)
            return

        batch = self.batches[self.batch_idx]
        cols = min(3, len(batch))

        for i, comp in enumerate(batch):
            row = i // cols
            col = i % cols
            card = CompareCard(comp, viewer_height=VIEWER_HEIGHT)
            self.current_cards.append(card)
            self.grid_layout.addWidget(card, row, col)

        self.btn_prev.setEnabled(self.batch_idx > 0)
        self.btn_next.setEnabled(self.batch_idx + 1 < total)
        self.save_btn.setEnabled(True)

    def _export_png(self):
        if not self.current_cards:
            QMessageBox.information(self, "No molecules", "There are no molecules to export.")
            return
        self.save_btn.setEnabled(False)
        self.save_btn.setText("Exporting...")
        self._export_idx = 0
        self._export_success = []
        self._export_fail = []
        self._export_next()

    def _export_next(self):
        if self._export_idx >= len(self.current_cards):
            self.save_btn.setEnabled(True)
            self.save_btn.setText("Export current batch screenshots")
            msg = f"Export complete. Succeeded: {len(self._export_success)}, failed: {len(self._export_fail)}"
            QMessageBox.information(self, "Export result", msg)
            return

        card = self.current_cards[self._export_idx]
        card_id = card.comp["mol_id"]

        def _callback(data_uri):
            try:
                if data_uri and isinstance(data_uri, str) and data_uri.startswith("data:image/png;base64,"):
                    b64 = data_uri.split(",", 1)[1]
                    screenshots = self.output_dir / "screenshots"
                    screenshots.mkdir(parents=True, exist_ok=True)
                    path = screenshots / f"{card_id}_compare.png"
                    path.write_bytes(base64.b64decode(b64))
                    self._export_success.append(str(path))
                else:
                    self._export_fail.append(str(card_id))
            except Exception:
                self._export_fail.append(str(card_id))
            self._export_idx += 1
            self._export_next()

        card.webview.page().runJavaScript("""
            (function() {
                if (window._viewersReady && window._viewers && window._viewers.length >= 2) {
                    return window._viewers[1].pngURI();
                }
                return null;
            })();
        """, _callback)


# Main

def main() -> int:
    args = _build_parser().parse_args()
    try:
        selected = _parse_mol_ids(args.mol_id)
        comparisons, audit = load_comparisons(selected)
    except Exception as exc:
        print(f"[FAIL] DFT-xTB comparison input validation failed: {exc}")
        return 1
    try:
        audit_path = write_comparison_audit(audit, args.output_dir)
    except FileExistsError as exc:
        print(f"[FAIL] Refusing to overwrite viewer output directory: {exc}")
        return 1
    output_dir = audit_path.parent
    ready = sum(row["status"] == "ready" for row in audit)
    unavailable = sum(row["status"] == "unavailable" for row in audit)
    errors = sum(row["status"] == "error" for row in audit)
    print(
        f"DFT-xTB pairs: ready={ready} unavailable={unavailable} errors={errors} "
        f"registered={len(audit)}"
    )
    print(f"Audit: {audit_path}")
    if args.audit_only:
        return 1 if errors else 0
    if not comparisons:
        print(
            "No identity-matched structures are ready. Inspect the audit, then use "
            "the normal shared quantum calculation or repair workflow for missing results."
        )
        return 1
    if QT_IMPORT_ERROR is not None:
        print(
            "[FAIL] PyQt5 or PyQt6 with QtWebEngine is required for the GUI: "
            + str(QT_IMPORT_ERROR)
        )
        return 1

    rmsds = [c["rmsd"] for c in comparisons if not np.isnan(c["rmsd"])]
    print(
        f"Loaded {len(comparisons)} molecules | RMSD mean={np.mean(rmsds):.4f} "
        f"median={np.median(rmsds):.4f} range={np.min(rmsds):.4f}-{np.max(rmsds):.4f}"
    )

    app = QApplication(sys.argv)
    viewer = CompareViewer(comparisons, output_dir)
    viewer.show()
    return int(app_exec(app))


if __name__ == "__main__":
    raise SystemExit(main())
