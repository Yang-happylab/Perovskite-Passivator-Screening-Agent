"""Canonical import boundary for the third-party ``unimol_tools`` package.

``unimol_tools==0.1.6`` chooses ``<current working directory>/logs`` when it
is first imported. Project code must import it through this module so that its
file handler is initialized under the sole runtime-log root, ``outputs/logs``.
"""

from __future__ import annotations

import importlib
import logging
import os
import sys
import threading
from pathlib import Path
from types import ModuleType

from pool_bo.paths import runtime_log_dir


_IMPORT_LOCK = threading.RLock()


class _UniMolToolsDeviceNoiseFilter(logging.Filter):
    """Suppress per-call device messages emitted by unimol_tools 0.1.6."""

    _GPU_COUNT_PREFIX = "Number of GPUs available: "

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno != logging.INFO:
            return True
        message = record.getMessage()
        if message == "Using single GPU.":
            return False
        if message.startswith(self._GPU_COUNT_PREFIX):
            count = message[len(self._GPU_COUNT_PREFIX):]
            if count.isdigit():
                return False
        return True


def _configure_unimol_tools_logging() -> None:
    """Install the narrow third-party noise filter exactly once."""
    third_party_logger = logging.getLogger("Uni-Mol Tools")
    if not any(
        isinstance(item, _UniMolToolsDeviceNoiseFilter)
        for item in third_party_logger.filters
    ):
        third_party_logger.addFilter(_UniMolToolsDeviceNoiseFilter())


def import_unimol_tools() -> ModuleType:
    """Import ``unimol_tools`` with its working directory pinned to outputs.

    The working-directory change is bounded by a process-local import lock and
    occurs only for the package's first import. The original directory is
    restored even when the third-party import fails.
    """
    with _IMPORT_LOCK:
        existing = sys.modules.get("unimol_tools")
        if existing is not None:
            _configure_unimol_tools_logging()
            return existing

        log_dir = runtime_log_dir()
        if log_dir.name != "logs":
            raise RuntimeError(
                f"runtime_log_dir must end in 'logs': {log_dir}"
            )
        log_dir.mkdir(parents=True, exist_ok=True)
        import_cwd = log_dir.parent
        original_cwd = Path.cwd()
        try:
            os.chdir(import_cwd)
            package = importlib.import_module("unimol_tools")
            _configure_unimol_tools_logging()
            return package
        finally:
            os.chdir(original_cwd)


def import_unimol_tools_module(module_name: str) -> ModuleType:
    """Import one official submodule after canonical root initialization."""
    if not module_name.startswith("unimol_tools."):
        raise ValueError(
            f"not an unimol_tools submodule: {module_name!r}"
        )
    import_unimol_tools()
    return importlib.import_module(module_name)
