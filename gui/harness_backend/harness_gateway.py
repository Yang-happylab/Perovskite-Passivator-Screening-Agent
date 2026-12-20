"""Fixed, confirmation-gated executor for the first read-only Harness actions.

The gateway accepts only a locally issued ``ExecutionTicket``, revalidates it,
resolves it to one local argv template, and checks protected project-state
metadata before and after the process. It deliberately has no generic command,
path, flag, or environment input.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from ...paths import PROJECT_ROOT
from .action_registry import (
    ACTION_REGISTRY,
    ActionSpec,
    ActionValidation,
    ExecutionTicket,
    validate_execution_ticket,
)


READ_ONLY_GATEWAY_SCHEMA = "pool_bo_read_only_gateway_v1"
_OUTPUT_LIMIT = 24000
_WRITER_TOKENS = (
    "pool_bo.core.train_model",
    "pool_bo.core.run_pipeline",
    "pool_bo.generation.compute_pool_xtb",
    "pool_bo.generation.generate_library",
    "pool_bo.generation.rgroup_transplant",
    "pool_bo.generation.commercial_library",
    "pool_bo.scripts.repair_dataset",
    "pool_bo.calibration.calibrate",
    "pool_bo.unimol2_predictor.multitask_train",
    "pool_bo.unimol2_predictor.cache_builder",
    "pool_bo.unimol2_predictor.fullpool_inference",
    "pool_bo.generation.train_mollama",
)


ReadOnlyActionTemplate = ActionSpec
READ_ONLY_ACTIONS: dict[str, ReadOnlyActionTemplate] = ACTION_REGISTRY


@dataclass(frozen=True)
class ProtectedStateEntry:
    path: str
    size: int
    mtime_ns: int
    sha256: str | None


@dataclass(frozen=True)
class ReadOnlyExecution:
    schema: str
    ticket_id: str
    action_id: str
    argv: tuple[str, ...]
    state_version: str
    state_before: tuple[ProtectedStateEntry, ...]
    state_after: tuple[ProtectedStateEntry, ...]
    changed_paths: tuple[str, ...]
    exit_code: int | None
    terminal_status: str
    stdout: str
    stderr: str
    duration_seconds: float
    verification: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_read_only_action(ticket: Any) -> tuple[ActionValidation, ReadOnlyActionTemplate | None]:
    """Revalidate a local execution ticket and return its fixed template."""

    validation = validate_execution_ticket(ticket)
    if not validation.accepted:
        return validation, None
    return validation, READ_ONLY_ACTIONS.get(validation.action_id or "")


def _protected_roots(project_root: Path) -> tuple[Path, ...]:
    return (
        project_root / "data" / "state" / "shared_quantum_cache.sqlite",
        project_root / "data" / "state" / "calculation",
        project_root / "data" / "state" / "virtual_library.csv",
        project_root / "data" / "state" / "commercial",
        project_root / "data" / "state" / "calibration",
        project_root / "data" / "state" / "repair_certification",
        project_root / "release",
        project_root / "outputs" / "models",
        project_root / "outputs" / "predictions",
    )


def _entry(path: Path, project_root: Path) -> ProtectedStateEntry:
    stat = path.stat()
    digest: str | None = None
    if path.is_file() and stat.st_size <= 1_000_000:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return ProtectedStateEntry(
        path=path.relative_to(project_root).as_posix(),
        size=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        sha256=digest,
    )


def snapshot_protected_state(project_root: Path = PROJECT_ROOT) -> tuple[ProtectedStateEntry, ...]:
    """Return metadata fingerprints for assets a read-only action must not alter."""

    entries: list[ProtectedStateEntry] = []
    for root in _protected_roots(project_root):
        if not root.exists():
            continue
        if root.is_file():
            entries.append(_entry(root, project_root))
            continue
        for path in sorted(item for item in root.rglob("*") if item.is_file()):
            entries.append(_entry(path, project_root))
    return tuple(entries)


def _changed_paths(
    before: tuple[ProtectedStateEntry, ...], after: tuple[ProtectedStateEntry, ...]
) -> tuple[str, ...]:
    left = {item.path: item for item in before}
    right = {item.path: item for item in after}
    return tuple(sorted(path for path in left.keys() | right.keys() if left.get(path) != right.get(path)))


def _trim_output(value: str) -> str:
    if len(value) <= _OUTPUT_LIMIT:
        return value
    return value[:_OUTPUT_LIMIT] + "\n[TRUNCATED]"


def active_project_writer_processes(proc_root: Path = Path("/proc")) -> tuple[str, ...]:
    """Best-effort Linux/WSL preflight for known active project writer commands."""

    if not proc_root.is_dir():
        return ()
    writers: list[str] = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            command = entry.joinpath("cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace").strip()
        except OSError:
            continue
        if command and any(token in command for token in _WRITER_TOKENS):
            writers.append(f"pid={entry.name} {command[:300]}")
    return tuple(sorted(writers))


def execute_read_only_action(
    ticket: Any,
    *,
    project_root: Path = PROJECT_ROOT,
    python_executable: str | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    writer_detector: Callable[[], tuple[str, ...]] = active_project_writer_processes,
) -> ReadOnlyExecution:
    """Execute one exact local read-only template and verify protected state."""

    validation, template = resolve_read_only_action(ticket)
    if template is None:
        return ReadOnlyExecution(
            schema=READ_ONLY_GATEWAY_SCHEMA,
            ticket_id=ticket.ticket_id if isinstance(ticket, ExecutionTicket) else "",
            action_id=validation.action_id or "",
            argv=(),
            state_version=validation.state_version,
            state_before=(),
            state_after=(),
            changed_paths=(),
            exit_code=None,
            terminal_status="rejected",
            stdout="",
            stderr="",
            duration_seconds=0.0,
            verification="Rejected locally before command resolution: " + validation.message,
        )

    executable = python_executable or sys.executable
    argv = (executable, "-m", template.module, *template.argv)
    active_writers = writer_detector()
    if active_writers:
        return ReadOnlyExecution(
            schema=READ_ONLY_GATEWAY_SCHEMA,
            ticket_id=ticket.ticket_id,
            action_id=template.action_id,
            argv=argv,
            state_version=validation.state_version,
            state_before=(),
            state_after=(),
            changed_paths=(),
            exit_code=None,
            terminal_status="writer_active",
            stdout="",
            stderr="",
            duration_seconds=0.0,
            verification="A project writer is active; retry only after it exits: " + " | ".join(active_writers[:3]),
        )
    before = snapshot_protected_state(project_root)
    started = time.monotonic()
    exit_code: int | None = None
    stdout = ""
    stderr = ""
    terminal_status = "completed"
    try:
        completed = runner(
            list(argv),
            cwd=str(project_root.parent),
            shell=False,
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=template.timeout_seconds,
        )
        exit_code = int(completed.returncode)
        stdout = _trim_output(completed.stdout or "")
        stderr = _trim_output(completed.stderr or "")
        if exit_code != 0:
            terminal_status = "failed"
    except subprocess.TimeoutExpired as exc:
        terminal_status = "timeout"
        stdout = _trim_output((exc.stdout or "") if isinstance(exc.stdout, str) else "")
        stderr = _trim_output((exc.stderr or "") if isinstance(exc.stderr, str) else "")
    except OSError as exc:
        terminal_status = "launch_error"
        stderr = str(exc)
    duration = time.monotonic() - started
    after = snapshot_protected_state(project_root)
    changed = _changed_paths(before, after)
    if changed:
        terminal_status = "state_mutation_detected"
        verification = "Protected project state changed: " + ", ".join(changed[:12])
    elif terminal_status == "completed":
        verification = "Exit code 0 and protected project-state fingerprints are unchanged."
    else:
        verification = "Protected project-state fingerprints are unchanged; inspect captured process output."
    return ReadOnlyExecution(
        schema=READ_ONLY_GATEWAY_SCHEMA,
        ticket_id=ticket.ticket_id,
        action_id=template.action_id,
        argv=argv,
        state_version=validation.state_version,
        state_before=before,
        state_after=after,
        changed_paths=changed,
        exit_code=exit_code,
        terminal_status=terminal_status,
        stdout=stdout,
        stderr=stderr,
        duration_seconds=duration,
        verification=verification,
    )
