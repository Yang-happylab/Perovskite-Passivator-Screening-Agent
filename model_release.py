"""Small shared release-card helpers for locally versioned model artifacts.

This is deliberately not a model registry.  A release is one JSON card beside
the model family and a ``latest.json`` pointer.  The card records the two
useful content checksums (data and artifact), a human-readable contract, and
the three release checks used by both MoLlama and Uni-Mol2.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from .paths import output_path


RELEASE_SCHEMA = "model_release_v1"


class ReleaseError(RuntimeError):
    """Raised when a requested local model release is unavailable or invalid."""


def model_root(model: str) -> Path:
    if not model or "/" in model or "\\" in model:
        raise ReleaseError("model name must be a simple directory name")
    return output_path(f"models/{model}")


def _safe_version(version: str) -> str:
    if not version or version in {".", ".."} or "/" in version or "\\" in version:
        raise ReleaseError("version must be a simple non-empty name")
    return version


def _release_dir(model: str) -> Path:
    return model_root(model) / "releases"


def release_card_path(model: str, version: str) -> Path:
    return _release_dir(model) / f"{_safe_version(version)}.json"


def latest_path(model: str) -> Path:
    return model_root(model) / "latest.json"


def _sha256_file_tree(path: Path) -> str:
    """Hash one file or a small artifact tree deterministically."""
    if not path.exists():
        raise ReleaseError(f"artifact does not exist: {path}")
    digest = hashlib.sha256()
    files: Iterable[Path]
    if path.is_file():
        files = [path]
        root = path.parent
    else:
        root = path
        # POSIX-relative string order preserves Linux release hashes on Windows.
        files = sorted(
            (item for item in path.rglob("*") if item.is_file()),
            key=lambda item: item.relative_to(root).as_posix(),
        )
    for item in files:
        digest.update(item.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(item.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _atomic_json(path: Path, value: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(path)


def create_release(
    *,
    model: str,
    version: str,
    artifact_path: Path,
    data_count: int,
    data_sha256: str,
    contract: str,
    base_model: str,
    metrics: Optional[Dict[str, Any]] = None,
    smoke: str = "pass",
    allow_existing: bool = False,
) -> Dict[str, Any]:
    """Write one immutable release card after data, artifact, and smoke checks."""
    version = _safe_version(version)
    root = model_root(model)
    artifact_path = artifact_path.resolve()
    try:
        relative_artifact = artifact_path.relative_to(root.resolve()).as_posix()
    except ValueError as error:
        raise ReleaseError("artifact must stay under its model root") from error
    if data_count < 0 or not isinstance(data_sha256, str) or not data_sha256:
        raise ReleaseError("release requires a non-negative data count and data checksum")
    if not contract or not base_model:
        raise ReleaseError("release requires contract and base_model")

    card_path = release_card_path(model, version)
    if card_path.exists():
        if not allow_existing:
            raise ReleaseError(f"release already exists: {model}/{version}")
        return verify_release(model, version)

    card = {
        "schema": RELEASE_SCHEMA,
        "model": model,
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "base_model": base_model,
        "data": {"count": int(data_count), "sha256": data_sha256},
        "contract": contract,
        "artifact": {
            "path": relative_artifact,
            "sha256": _sha256_file_tree(artifact_path),
        },
        "metrics": metrics or {},
        "checks": {"data": "pass", "artifact": "pass", "smoke": smoke},
        "status": "ready",
    }
    if smoke != "pass":
        raise ReleaseError("a release may be created only after its smoke check passes")
    _atomic_json(card_path, card)
    _atomic_json(latest_path(model), {"schema": RELEASE_SCHEMA, "version": version})
    return card


def verify_release(model: str, version: str) -> Dict[str, Any]:
    card_path = release_card_path(model, version)
    if not card_path.exists():
        raise ReleaseError(f"release not found: {model}/{version}")
    try:
        card = json.loads(card_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ReleaseError(f"release card is unreadable: {card_path}") from error
    if card.get("schema") != RELEASE_SCHEMA or card.get("model") != model:
        raise ReleaseError(f"release card has the wrong schema or model: {card_path}")
    if card.get("version") != version or card.get("status") != "ready":
        raise ReleaseError(f"release is not ready: {model}/{version}")
    checks = card.get("checks", {})
    if any(checks.get(name) != "pass" for name in ("data", "artifact", "smoke")):
        raise ReleaseError(f"release checks are incomplete: {model}/{version}")
    artifact = card.get("artifact", {})
    artifact_path = (model_root(model) / str(artifact.get("path", ""))).resolve()
    if not artifact_path.exists() or _sha256_file_tree(artifact_path) != artifact.get("sha256"):
        raise ReleaseError(f"artifact checksum mismatch: {model}/{version}")
    return card


def resolve_release(model: str, version: Optional[str] = None) -> Dict[str, Any]:
    """Resolve a named release or the most recently verified release."""
    if version:
        return verify_release(model, _safe_version(version))
    pointer = latest_path(model)
    if pointer.exists():
        try:
            pointed = json.loads(pointer.read_text(encoding="utf-8")).get("version")
            if isinstance(pointed, str):
                return verify_release(model, pointed)
        except (OSError, json.JSONDecodeError, ReleaseError):
            pass
    candidates = []
    for card_path in _release_dir(model).glob("*.json") if _release_dir(model).exists() else []:
        try:
            card = json.loads(card_path.read_text(encoding="utf-8"))
            candidates.append((str(card.get("created_at", "")), str(card.get("version", ""))))
        except (OSError, json.JSONDecodeError):
            continue
    for _, candidate in sorted(candidates, reverse=True):
        try:
            return verify_release(model, candidate)
        except ReleaseError:
            continue
    raise ReleaseError(f"no verified release is available for {model}")


def resolve_artifact_path(model: str, version: Optional[str] = None) -> Path:
    card = resolve_release(model, version)
    return (model_root(model) / card["artifact"]["path"]).resolve()


def list_releases(model: str) -> list[Dict[str, Any]]:
    if not _release_dir(model).exists():
        return []
    releases = []
    for card_path in sorted(_release_dir(model).glob("*.json")):
        try:
            releases.append(verify_release(model, card_path.stem))
        except ReleaseError:
            continue
    return sorted(releases, key=lambda item: str(item.get("created_at", "")), reverse=True)


def main(argv: Optional[list[str]] = None) -> int:
    """Inspect the same local release interface for MoLlama and Uni-Mol2."""
    import argparse

    parser = argparse.ArgumentParser(description="Local model release inspector")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("list", "resolve", "verify"):
        command = subparsers.add_parser(name)
        command.add_argument("--model", required=True, choices=("mollama", "unimol2"))
        command.add_argument("--version", default=None,
                             help="Named version; omit only for list or latest resolution")
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            result: Any = list_releases(args.model)
        elif args.command == "verify":
            if not args.version:
                parser.error("verify requires --version")
            result = verify_release(args.model, args.version)
        else:
            result = resolve_release(args.model, args.version)
    except ReleaseError as error:
        print(f"[FAIL] {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
