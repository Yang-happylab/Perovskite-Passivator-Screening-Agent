"""Lightweight Qt UI for validated single-cation fast prediction.

The editor is optional: manual SMILES remains supported.  Both paths go
through ``validate_candidate_smiles`` and prediction is always delegated to
the existing cache-first ``FastPredictionService.predict_auto`` route.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import traceback
from dataclasses import dataclass
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ...generation.structure_validator import StructureValidationResult, validate_candidate_smiles


MODULE_DIR = Path(__file__).resolve().parent
WEB_DIR = MODULE_DIR / "web"
WARMUP_SMILES = "C[N+](C)(C)C"
REQUEST_TIMEOUT_SECONDS = 30.0


@dataclass(frozen=True)
class QtBinding:
    name: str
    QtCore: Any
    QtWidgets: Any
    QtWebChannel: Any
    QtWebEngineWidgets: Any


def configure_webengine_environment() -> bool:
    """Force a stable software WebEngine renderer for WSLg by default.

    Qt WebEngine's Chromium process can abort when WSLg exposes a display but
    cannot create an EGL/DRI GPU context. Ketcher needs normal 2D rendering,
    not WebGL, so software compositing is the safer default. Set
    ``POOL_BO_GUI_FORCE_SOFTWARE_RENDERING=0`` to opt out on a known-good WSL
    GPU setup. This must run before importing a Qt WebEngine binding.
    """
    if not sys.platform.startswith("linux"):
        return False
    if os.environ.get("POOL_BO_GUI_FORCE_SOFTWARE_RENDERING", "1") == "0":
        return False
    os.environ["QT_OPENGL"] = "software"
    os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
    os.environ["QT_QUICK_BACKEND"] = "software"
    flags = os.environ.get("QTWEBENGINE_CHROMIUM_FLAGS", "")
    required = ("--disable-gpu", "--disable-gpu-compositing")
    for flag in required:
        if flag not in flags.split():
            flags = f"{flags} {flag}".strip()
    os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = flags
    return True


def configure_view_software_renderer(view: Any) -> None:
    """Disable optional GPU-only WebEngine features after the view exists."""
    settings = view.settings()
    attributes = getattr(type(settings), "WebAttribute", type(settings))
    for name in ("Accelerated2dCanvasEnabled", "WebGLEnabled"):
        attribute = getattr(attributes, name, None)
        if attribute is not None:
            settings.setAttribute(attribute, False)


def bundled_asset_errors() -> list[str]:
    manifest_path = WEB_DIR / "asset_manifest.json"
    shell_path = WEB_DIR / "editor_shell.html"
    errors: list[str] = []
    if not manifest_path.is_file():
        errors.append(f"missing asset manifest: {manifest_path}")
        return errors
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"invalid asset manifest: {exc}")
        return errors
    entrypoint = WEB_DIR / str(manifest.get("entrypoint", ""))
    if not shell_path.is_file():
        errors.append(f"missing editor shell: {shell_path}")
    if not entrypoint.is_file():
        errors.append(f"missing Ketcher entrypoint: {entrypoint}")
    if not (entrypoint.parent / "static" / "js").is_dir():
        errors.append("Ketcher JavaScript assets are missing")
    if not (WEB_DIR / "THIRD_PARTY_NOTICES.md").is_file():
        errors.append("missing Ketcher third-party notice")
    license_dir = WEB_DIR / "vendor" / "ketcher"
    if not (license_dir / "LICENSE").is_file() or not (license_dir / "NOTICE").is_file():
        errors.append("missing Ketcher LICENSE or NOTICE")
    return errors


def validate_input(smiles: str) -> StructureValidationResult:
    """Use the shared repair-aligned gate without starting prediction models."""
    return validate_candidate_smiles(smiles.strip(), source="single_molecule_gui")


def accepted_smiles(result: StructureValidationResult) -> str:
    return result.corrected_smiles or result.canonical_smiles


def format_validation(result: StructureValidationResult) -> str:
    if result.status not in {"accepted", "repaired"}:
        return "\n".join([
            "[FAIL] Structure rejected",
            f"Rule: {result.rule}",
            f"Reason: {result.reason}",
            f"Raw SMILES: {result.raw_smiles}",
        ])
    lines = [
        "[PASS] Structure accepted" if result.status == "accepted" else "[PASS] Structure repaired and accepted",
        f"Raw SMILES: {result.raw_smiles}",
        f"Canonical cation SMILES: {accepted_smiles(result)}",
        f"mol_id: {result.mol_id}",
        f"Cation head type: {result.head_type}",
        f"Validation rule: {result.rule}",
    ]
    if result.reason:
        lines.append(f"Note: {result.reason}")
    return "\n".join(lines)


def format_prediction(result: dict[str, Any]) -> str:
    predictions = result.get("predictions", {})
    input_info = result.get("input", {})
    provenance = result.get("provenance", {})
    timings = result.get("timings", {})
    lines = [
        "[PASS] Prediction completed",
        f"Route: {result.get('route', 'unknown')}",
        f"Prediction level: {provenance.get('prediction_level', 'unknown')}",
        f"Screening only: {result.get('screening_only')}",
        f"Canonical cation SMILES: {input_info.get('canonical_cation_smiles', '')}",
        f"mol_id: {input_info.get('mol_id', '')}",
        f"Cation head type: {input_info.get('head_type', '')}",
    ]
    for target in ("Strength", "Stability_AUC"):
        record = predictions.get(target, {})
        if record:
            lines.append(f"{target}: {record.get('mean', 'n/a')}")
            if "sigma" in record:
                lines.append(f"{target} sigma: {record['sigma']}")
    ad = predictions.get("applicability_domain", {})
    if ad:
        lines.append(
            "Applicability domain: "
            f"{ad.get('risk_level', 'unknown')} "
            f"(distance ratio {ad.get('distance_ratio', 'n/a')})"
        )
    cache_lookup = result.get("cache_lookup")
    if cache_lookup:
        lines.append(f"Shared cache lookup: {cache_lookup.get('status', 'unknown')}")
    if "total_seconds" in timings:
        lines.append(f"Total time (s): {timings['total_seconds']:.3f}")
    geometry = result.get("geometry", {})
    if geometry:
        lines.append(f"Geometry: {geometry.get('source', 'unknown')}")
    for warning in result.get("warnings", []):
        lines.append(f"Warning: {warning}")
    return "\n".join(lines)


class LocalAssetServer:
    """Serve bundled WASM/JS through loopback instead of fragile file URLs."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.server: ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None

    def start(self) -> str:
        root = self.root

        class Handler(SimpleHTTPRequestHandler):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, directory=str(root), **kwargs)

            def log_message(self, _format: str, *_args: Any) -> None:
                return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        host, port = self.server.server_address[:2]
        return f"http://{host}:{port}/editor_shell.html"

    def close(self) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None
        if self.thread is not None:
            self.thread.join(timeout=2.0)
            self.thread = None


def load_qt() -> QtBinding:
    errors: list[str] = []
    try:
        from PyQt5 import QtCore, QtWebChannel, QtWebEngineWidgets, QtWidgets
        return QtBinding("PyQt5", QtCore, QtWidgets, QtWebChannel, QtWebEngineWidgets)
    except ImportError as exc:
        errors.append(f"PyQt5: {exc}")
    try:
        from PyQt6 import QtCore, QtWebChannel, QtWebEngineWidgets, QtWidgets
        return QtBinding("PyQt6", QtCore, QtWidgets, QtWebChannel, QtWebEngineWidgets)
    except ImportError as exc:
        errors.append(f"PyQt6: {exc}")
    raise RuntimeError("Qt WebEngine is unavailable (" + "; ".join(errors) + ")")


def _exec_dialog(dialog: Any) -> int:
    return dialog.exec() if hasattr(dialog, "exec") else dialog.exec_()


def build_editor_bridge(qt: QtBinding) -> type[Any]:
    class EditorBridge(qt.QtCore.QObject):
        ready = qt.QtCore.pyqtSignal(str)
        exported = qt.QtCore.pyqtSignal(str, str)
        failure = qt.QtCore.pyqtSignal(str, str)

        @qt.QtCore.pyqtSlot(str)
        def editorReady(self, version: str) -> None:
            self.ready.emit(version)

        @qt.QtCore.pyqtSlot(str, str)
        def smilesExported(self, request_id: str, smiles: str) -> None:
            self.exported.emit(request_id, smiles)

        @qt.QtCore.pyqtSlot(str, str)
        def editorError(self, request_id: str, message: str) -> None:
            self.failure.emit(request_id, message)

    return EditorBridge


def build_window(qt: QtBinding, editor_url: str):
    EditorBridge = build_editor_bridge(qt)

    class SketchDialog(qt.QtWidgets.QDialog):
        def __init__(self, initial_smiles: str, parent: Any = None) -> None:
            super().__init__(parent)
            self.setWindowTitle("Draw cation structure")
            self.resize(1120, 760)
            self.returned_smiles = ""
            self._ready = False
            self._initial_smiles = initial_smiles
            self._request_id = "editor_export"
            layout = qt.QtWidgets.QVBoxLayout(self)
            self.status = qt.QtWidgets.QLabel("Starting local Ketcher editor...")
            layout.addWidget(self.status)
            self.view = qt.QtWebEngineWidgets.QWebEngineView(self)
            configure_view_software_renderer(self.view)
            layout.addWidget(self.view, 1)
            buttons = qt.QtWidgets.QDialogButtonBox(self)
            box_type = qt.QtWidgets.QDialogButtonBox
            action_role = (
                box_type.ActionRole
                if hasattr(box_type, "ActionRole")
                else box_type.ButtonRole.ActionRole
            )
            cancel_button = (
                box_type.Cancel
                if hasattr(box_type, "Cancel")
                else box_type.StandardButton.Cancel
            )
            self.use_button = buttons.addButton("Use structure", action_role)
            buttons.addButton(cancel_button)
            self.use_button.setEnabled(False)
            layout.addWidget(buttons)
            self.bridge = EditorBridge(self)
            self.channel = qt.QtWebChannel.QWebChannel(self.view.page())
            self.channel.registerObject("editorBridge", self.bridge)
            self.view.page().setWebChannel(self.channel)
            self.bridge.ready.connect(self._on_ready)
            self.bridge.exported.connect(self._on_exported)
            self.bridge.failure.connect(self._on_error)
            self.use_button.clicked.connect(self._export_smiles)
            buttons.rejected.connect(self.reject)
            self.view.setUrl(qt.QtCore.QUrl(editor_url))

        def _run_js(self, script: str) -> None:
            self.view.page().runJavaScript(script)

        def _on_ready(self, version: str) -> None:
            self._ready = True
            self.use_button.setEnabled(True)
            self.status.setText(f"Ketcher {version} ready. Draw one +1 cation, then choose Use structure.")
            encoded = json.dumps(self._initial_smiles)
            self._run_js(f"window.poolBoEditor.setMolecule({encoded});")

        def _export_smiles(self) -> None:
            if self._ready:
                self.use_button.setEnabled(False)
                self._run_js(f"window.poolBoEditor.exportSmiles({json.dumps(self._request_id)});")

        def _on_exported(self, request_id: str, smiles: str) -> None:
            if request_id == self._request_id:
                self.returned_smiles = smiles
                self.accept()

        def _on_error(self, _request_id: str, message: str) -> None:
            self.status.setText(f"[FAIL] Editor error: {message}")
            self.use_button.setEnabled(self._ready)

    class MainWindow(qt.QtWidgets.QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle("pool_bo single-cation prediction")
            self.resize(980, 730)
            self._request_id = 0
            self._service_ready = False
            self.service: Any = None
            central = qt.QtWidgets.QWidget(self)
            layout = qt.QtWidgets.QVBoxLayout(central)
            layout.addWidget(qt.QtWidgets.QLabel(
                "Enter a salt SMILES directly, or draw a cation. Input is validated before prediction."
            ))
            self.smiles = qt.QtWidgets.QPlainTextEdit()
            self.smiles.setPlaceholderText("Example: C[N+](C)(C)C or C[N+](C)(C)C.[Cl-]")
            self.smiles.setMaximumHeight(82)
            layout.addWidget(self.smiles)
            button_row = qt.QtWidgets.QHBoxLayout()
            self.draw_button = qt.QtWidgets.QPushButton("Draw structure")
            self.check_button = qt.QtWidgets.QPushButton("Check and normalize")
            self.predict_button = qt.QtWidgets.QPushButton("Fast prediction")
            self.predict_button.setEnabled(False)
            button_row.addWidget(self.draw_button)
            button_row.addWidget(self.check_button)
            button_row.addWidget(self.predict_button)
            button_row.addStretch(1)
            layout.addLayout(button_row)
            self.status = qt.QtWidgets.QLabel("Starting prediction service warmup...")
            layout.addWidget(self.status)
            self.report = qt.QtWidgets.QPlainTextEdit()
            self.report.setReadOnly(True)
            layout.addWidget(self.report, 1)
            self.setCentralWidget(central)

            self.draw_button.clicked.connect(self._open_editor)
            self.check_button.clicked.connect(self._check_input)
            self.predict_button.clicked.connect(self._predict)
            self.smiles.textChanged.connect(self._invalidate_check)
            # Native CUDA/Qt WebEngine work is unsafe across a QThread on
            # some WSLg stacks. The warm request is short and runs serially
            # in the Qt main thread after the first paint instead.
            qt.QtCore.QTimer.singleShot(100, self._warmup_service)

        def _invalidate_check(self) -> None:
            if self._service_ready:
                self.status.setText("Input changed. Check it before prediction.")
                self.predict_button.setEnabled(False)

        def _open_editor(self) -> None:
            dialog = SketchDialog(self.smiles.toPlainText().strip(), self)
            if _exec_dialog(dialog) and dialog.returned_smiles.strip():
                self.smiles.setPlainText(dialog.returned_smiles.strip())
                self._check_input()

        def _check_input(self) -> StructureValidationResult | None:
            raw = self.smiles.toPlainText().strip()
            if not raw:
                self.report.setPlainText("[FAIL] Enter or draw a SMILES first.")
                self.predict_button.setEnabled(False)
                return None
            result = validate_input(raw)
            self.report.setPlainText(format_validation(result))
            allowed = result.status in {"accepted", "repaired"}
            self.predict_button.setEnabled(allowed and self._service_ready)
            self.status.setText("Structure is valid." if allowed else "Structure rejected; prediction was not started.")
            return result

        def _on_ready(self) -> None:
            self._service_ready = True
            self.status.setText("Prediction service ready. Check an input, then predict.")

        def _warmup_service(self) -> None:
            self.status.setText("Loading final model, AIMNet2, and Uni-Mol2...")
            qt.QtWidgets.QApplication.processEvents()
            try:
                from ...unimol2_predictor.fast_prediction import FastPredictionService

                self.service = FastPredictionService()
                self.service.warmup_execution(
                    WARMUP_SMILES, timeout_seconds=60.0,
                )
            except Exception:
                self._on_failed(-1, traceback.format_exc())
                return
            self._on_ready()

        def _predict(self) -> None:
            validation = self._check_input()
            if validation is None or validation.status not in {"accepted", "repaired"}:
                return
            self._request_id += 1
            self.predict_button.setEnabled(False)
            self.status.setText("Predicting through the cache-first route...")
            qt.QtWidgets.QApplication.processEvents()
            if self.service is None:
                self._on_failed(self._request_id, "Prediction service is not ready")
                return
            try:
                result = self.service.predict_auto(
                    self.smiles.toPlainText().strip(),
                    timeout_seconds=REQUEST_TIMEOUT_SECONDS,
                )
            except Exception:
                self._on_failed(self._request_id, traceback.format_exc())
                return
            self._on_completed(self._request_id, result)

        def _on_completed(self, request_id: int, result: dict[str, Any]) -> None:
            if request_id != self._request_id:
                return
            self.report.setPlainText(format_prediction(result))
            route = result.get("route", "unknown")
            self.status.setText(f"Prediction complete: {route}")
            self.predict_button.setEnabled(self._service_ready)

        def _on_failed(self, request_id: int, detail: str) -> None:
            if request_id not in {-1, self._request_id}:
                return
            self.report.setPlainText("[FAIL] Prediction service error\n\n" + detail)
            self.status.setText("Prediction failed. See details below.")
            if request_id == -1:
                self._service_ready = False
            else:
                self.predict_button.setEnabled(self._service_ready)

    return MainWindow


def check_environment() -> int:
    software_renderer = configure_webengine_environment()
    errors = bundled_asset_errors()
    if errors:
        for error in errors:
            print(f"[FAIL] {error}")
        return 1
    try:
        qt = load_qt()
    except RuntimeError as exc:
        print(f"[FAIL] {exc}")
        return 1
    print(f"[PASS] Bundled Ketcher assets verified: {WEB_DIR}")
    print(f"[PASS] Qt WebEngine binding available: {qt.name}")
    if software_renderer:
        print("[PASS] WSL WebEngine software rendering is enabled.")
    if sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        print("[FAIL] No DISPLAY or WAYLAND_DISPLAY; run the GUI on Windows or under WSLg/X11.")
        return 2
    print("[PASS] GUI display environment is available or not required by this platform.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Visual single-cation fast prediction UI")
    parser.add_argument("--check", action="store_true", help="verify local GUI prerequisites only")
    args = parser.parse_args(argv)
    if args.check:
        return check_environment()
    if bundled_asset_errors():
        return check_environment()
    if sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        print("[FAIL] No DISPLAY or WAYLAND_DISPLAY; run the GUI on Windows or under WSLg/X11.")
        return 2
    software_renderer = configure_webengine_environment()
    try:
        qt = load_qt()
    except RuntimeError as exc:
        print(f"[FAIL] {exc}")
        return 1
    server = LocalAssetServer(WEB_DIR)
    try:
        editor_url = server.start()
        application = qt.QtWidgets.QApplication.instance() or qt.QtWidgets.QApplication(sys.argv)
        MainWindow = build_window(qt, editor_url)
        window = MainWindow()
        if software_renderer:
            window.status.setText("WSL software renderer enabled. Starting prediction service warmup...")
        window.show()
        return application.exec() if hasattr(application, "exec") else application.exec_()
    finally:
        server.close()


if __name__ == "__main__":
    raise SystemExit(main())
