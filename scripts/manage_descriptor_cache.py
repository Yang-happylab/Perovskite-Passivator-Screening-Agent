"""Report and explicitly compact the single raw-descriptor cache.

The report command is read-only. Cleanup discards untrusted Mordred pickles.
It imports valid supplementary pickles, verifies the imported row, and then
removes that duplicate file. Retired top-level combined pickles are not
read by active code and are removed only under ``cleanup --execute``.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from pool_bo.config import Config
from pool_bo.core.descriptor_cache import RawDescriptorCache
from pool_bo.core.feature_extraction import FeatureExtractor
from pool_bo.paths import descriptor_cache_dir


_HEX_DIGITS = frozenset("0123456789abcdef")
_MIGRATION_BATCH = 256


@dataclass(frozen=True)
class LegacyPickle:
    path: Path
    size: int


def _is_hex_name(name: str) -> bool:
    value = name.lower()
    return len(value) == 2 and set(value) <= _HEX_DIGITS


def _is_hex_bucket(path: Path) -> bool:
    return path.is_dir() and _is_hex_name(path.name)


def _bucket_pickles(parent: Path) -> list[LegacyPickle]:
    if not parent.is_dir():
        return []
    files: list[LegacyPickle] = []
    with os.scandir(parent) as parent_entries:
        buckets = sorted(
            (
                entry
                for entry in parent_entries
                if _is_hex_name(entry.name) and entry.is_dir(follow_symlinks=False)
            ),
            key=lambda entry: entry.name,
        )
    for bucket in buckets:
        with os.scandir(bucket.path) as bucket_entries:
            for entry in bucket_entries:
                if not entry.name.endswith(".pkl") or not entry.is_file(
                    follow_symlinks=False
                ):
                    continue
                try:
                    size = int(entry.stat(follow_symlinks=False).st_size)
                except OSError:
                    continue
                files.append(LegacyPickle(Path(entry.path), size))
    files.sort(key=lambda item: str(item.path))
    return files


def collect_legacy_pickles(root: Path) -> dict[str, list[LegacyPickle]]:
    """Collect untrusted Mordred, migratable supplementary, and combined files."""
    return {
        "mordred": _bucket_pickles(root / "mordred"),
        "supplementary": _bucket_pickles(root / "supplementary"),
        "retired_combined": _bucket_pickles(root),
    }


def _file_summary(files: list[LegacyPickle]) -> dict[str, int]:
    return {
        "count": len(files),
        "bytes": sum(item.size for item in files),
    }


def inspect_sqlite(path: Path) -> dict:
    """Inspect an existing descriptor SQLite without initializing or writing it."""
    if not path.is_file():
        return {
            "exists": False,
            "bytes": 0,
            "schema_version": "missing",
            "integrity": "missing",
            "rows": [],
            "alias_count": 0,
            "free_bytes": 0,
        }
    uri = path.resolve().as_uri() + "?mode=ro"
    connection = sqlite3.connect(uri, uri=True, timeout=30)
    try:
        connection.execute("PRAGMA query_only=ON")
        integrity_rows = connection.execute("PRAGMA quick_check").fetchall()
        integrity = "; ".join(str(row[0]) for row in integrity_rows)
        metadata_table = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' "
            "AND name='descriptor_cache_metadata'"
        ).fetchone()
        if metadata_table:
            row = connection.execute(
                "SELECT value FROM descriptor_cache_metadata "
                "WHERE key='schema_version'"
            ).fetchone()
            schema_version = str(row[0]) if row else "unknown"
        else:
            schema_version = "unknown"
        columns = {
            str(row[1])
            for row in connection.execute("PRAGMA table_info(descriptor_rows)")
        }
        if "contract_scope" in columns:
            rows = connection.execute(
                "SELECT kind, contract_scope, COUNT(*), SUM(LENGTH(payload)) "
                "FROM descriptor_rows GROUP BY kind, contract_scope "
                "ORDER BY kind, contract_scope"
            ).fetchall()
        else:
            rows = [
                (kind, "legacy_v2", count, payload_bytes)
                for kind, count, payload_bytes in connection.execute(
                    "SELECT kind, COUNT(*), SUM(LENGTH(payload)) "
                    "FROM descriptor_rows GROUP BY kind ORDER BY kind"
                ).fetchall()
            ]
        aliases_table = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' "
            "AND name='descriptor_cache_aliases'"
        ).fetchone()
        alias_count = int(connection.execute(
            "SELECT COUNT(*) FROM descriptor_cache_aliases"
        ).fetchone()[0]) if aliases_table else 0
        page_size = int(connection.execute("PRAGMA page_size").fetchone()[0])
        free_pages = int(connection.execute("PRAGMA freelist_count").fetchone()[0])
    finally:
        connection.close()
    return {
        "exists": True,
        "bytes": path.stat().st_size,
        "schema_version": schema_version,
        "integrity": integrity,
        "rows": [
            {
                "kind": str(kind),
                "contract_scope": str(scope),
                "count": int(count),
                "payload_bytes": int(payload_bytes or 0),
            }
            for kind, scope, count, payload_bytes in rows
        ],
        "alias_count": alias_count,
        "free_bytes": page_size * free_pages,
    }


def build_report(root: Path) -> dict:
    layouts = collect_legacy_pickles(root)
    return {
        "root": str(root.resolve()),
        "sqlite": inspect_sqlite(root / "raw_descriptor_cache.sqlite"),
        "legacy": {
            name: _file_summary(paths)
            for name, paths in layouts.items()
        },
    }


def _remove_empty_buckets(root: Path) -> None:
    candidates = [root, root / "mordred", root / "supplementary"]
    for parent in candidates:
        if not parent.is_dir():
            continue
        for bucket in sorted(
            (path for path in parent.iterdir() if _is_hex_bucket(path)),
            reverse=True,
        ):
            try:
                bucket.rmdir()
            except OSError:
                pass


def _active_contract_scopes() -> set[str]:
    cfg = Config()
    cfg.USE_XTB_CALIBRATION = False
    extractor = FeatureExtractor(cfg)
    protocol = extractor._quantum_protocol_signature()
    return {
        extractor._mordred_cache_scope(),
        extractor._supplementary_cache_scope(protocol),
    }


def _prune_redundant_rows(path: Path) -> dict[str, int | bool]:
    active_scopes = sorted(_active_contract_scopes())
    connection = sqlite3.connect(path, timeout=60)
    try:
        if connection.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise RuntimeError("Descriptor SQLite quick_check failed before pruning")
        free_pages_before = int(
            connection.execute("PRAGMA freelist_count").fetchone()[0]
        )
        with connection:
            promoted = int(connection.execute(
                """SELECT COUNT(*) FROM descriptor_rows AS old
                   WHERE old.contract_scope='legacy_v2'
                     AND EXISTS (
                         SELECT 1 FROM descriptor_cache_aliases AS aliases
                         JOIN descriptor_rows AS current
                           ON current.kind=aliases.kind
                          AND current.cache_key=aliases.cache_key
                        WHERE aliases.kind=old.kind
                          AND aliases.alias_key=old.cache_key
                     )"""
            ).fetchone()[0])
            connection.execute(
                """DELETE FROM descriptor_rows
                   WHERE contract_scope='legacy_v2'
                     AND EXISTS (
                         SELECT 1 FROM descriptor_cache_aliases AS aliases
                         JOIN descriptor_rows AS current
                           ON current.kind=aliases.kind
                          AND current.cache_key=aliases.cache_key
                        WHERE aliases.kind=descriptor_rows.kind
                          AND aliases.alias_key=descriptor_rows.cache_key
                     )"""
            )
            placeholders = ",".join("?" for _ in active_scopes)
            obsolete = int(connection.execute(
                f"""SELECT COUNT(*) FROM descriptor_rows
                     WHERE contract_scope NOT IN ({placeholders})
                       AND (kind='mordred' OR contract_scope NOT IN ('legacy_v2', 'unscoped_v3'))""",
                active_scopes,
            ).fetchone()[0])
            connection.execute(
                f"""DELETE FROM descriptor_rows
                     WHERE contract_scope NOT IN ({placeholders})
                       AND (kind='mordred' OR contract_scope NOT IN ('legacy_v2', 'unscoped_v3'))""",
                active_scopes,
            )
            dangling_aliases = int(connection.execute(
                """SELECT COUNT(*) FROM descriptor_cache_aliases AS aliases
                   WHERE NOT EXISTS (
                       SELECT 1 FROM descriptor_rows AS current
                       WHERE current.kind=aliases.kind
                         AND current.cache_key=aliases.cache_key
                   )"""
            ).fetchone()[0])
            connection.execute(
                """DELETE FROM descriptor_cache_aliases
                   WHERE NOT EXISTS (
                       SELECT 1 FROM descriptor_rows AS current
                       WHERE current.kind=descriptor_cache_aliases.kind
                         AND current.cache_key=descriptor_cache_aliases.cache_key
                   )"""
            )
        vacuum_performed = bool(
            promoted or obsolete or dangling_aliases or free_pages_before
        )
        if vacuum_performed:
            connection.execute("VACUUM")
        if connection.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise RuntimeError("Descriptor SQLite quick_check failed after VACUUM")
    finally:
        connection.close()
    return {
        "promoted_legacy_rows_pruned": promoted,
        "obsolete_contract_rows_pruned": obsolete,
        "dangling_aliases_pruned": dangling_aliases,
        "vacuum_performed": vacuum_performed,
    }


def cleanup_descriptor_cache(root: Path, *, execute: bool) -> dict:
    """Discard untrusted Mordred, migrate supplementary, and compact SQLite."""
    before = build_report(root)
    if not execute:
        return {"executed": False, "before": before}
    sqlite_info = before["sqlite"]
    if sqlite_info["exists"] and sqlite_info["integrity"] != "ok":
        raise RuntimeError(
            "Descriptor SQLite quick_check failed; cleanup did not start"
        )

    cache = RawDescriptorCache(root)
    layouts = collect_legacy_pickles(root)
    removed_split_count = 0
    removed_split_bytes = 0
    for kind in ("mordred", "supplementary"):
        files = layouts[kind]
        if kind == "mordred":
            # Historical Calculator races cannot be repaired by alias checks.
            # These disposable payloads must be recomputed under contract v7.
            for item in files:
                if item.path.is_file():
                    item.path.unlink()
                    removed_split_count += 1
                    removed_split_bytes += item.size
            continue
        for start in range(0, len(files), _MIGRATION_BATCH):
            chunk = files[start:start + _MIGRATION_BATCH]
            keys = [item.path.stem for item in chunk]
            verified_aliases = cache.verified_alias_keys(kind, keys)
            remaining: list[LegacyPickle] = []
            for item in chunk:
                if item.path.stem not in verified_aliases:
                    remaining.append(item)
                    continue
                try:
                    item.path.unlink()
                except FileNotFoundError:
                    continue
                removed_split_count += 1
                removed_split_bytes += item.size
            if not remaining:
                continue
            remaining_keys = [item.path.stem for item in remaining]
            rows = cache.load_many(
                kind,
                remaining_keys,
                contract_scope="legacy_v2",
                legacy_paths=[str(item.path) for item in remaining],
            )
            verified_rows = cache.load_many(kind, remaining_keys)
            for item, row, verified in zip(remaining, rows, verified_rows):
                path = item.path
                if row is None or verified is None or not path.is_file():
                    continue
                path.unlink()
                removed_split_count += 1
                removed_split_bytes += item.size

    removed_combined_count = 0
    removed_combined_bytes = 0
    for item in layouts["retired_combined"]:
        path = item.path
        if not path.is_file():
            continue
        path.unlink()
        removed_combined_count += 1
        removed_combined_bytes += item.size
    _remove_empty_buckets(root)

    pruned = _prune_redundant_rows(cache.path)
    return {
        "executed": True,
        "before": before,
        "removed_split_count": removed_split_count,
        "removed_split_bytes": removed_split_bytes,
        "removed_combined_count": removed_combined_count,
        "removed_combined_bytes": removed_combined_bytes,
        **pruned,
        "after": build_report(root),
    }


def _format_bytes(value: int) -> str:
    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024.0 or unit == "TiB":
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} TiB"


def print_report(report: dict) -> None:
    print(f"Descriptor cache root: {report['root']}")
    sqlite_info = report["sqlite"]
    print(
        "SQLite: "
        f"exists={sqlite_info['exists']} "
        f"size={_format_bytes(sqlite_info['bytes'])} "
        f"free={_format_bytes(sqlite_info['free_bytes'])} "
        f"schema={sqlite_info['schema_version']} "
        f"quick_check={sqlite_info['integrity']}"
    )
    for row in sqlite_info["rows"]:
        print(
            "SQLite rows: "
            f"kind={row['kind']} scope={row['contract_scope']} "
            f"count={row['count']} payload={_format_bytes(row['payload_bytes'])}"
        )
    print(f"SQLite aliases: {sqlite_info['alias_count']}")
    for name, values in report["legacy"].items():
        print(
            f"Split cache {name}: count={values['count']} "
            f"size={_format_bytes(values['bytes'])}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Report or compact the single incremental descriptor cache",
    )
    parser.add_argument("command", choices=["report", "cleanup"])
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Apply split-file deletion, stale-scope pruning, and SQLite VACUUM",
    )
    args = parser.parse_args()
    root = descriptor_cache_dir()
    if args.command == "report":
        print_report(build_report(root))
        return
    result = cleanup_descriptor_cache(root, execute=args.execute)
    print_report(result["before"])
    if not result["executed"]:
        print("[DRY-RUN] Stop active descriptor users, then re-run with --execute")
        return
    print(
        "[DONE] Removed split cache files: "
        f"{result['removed_split_count']} "
        f"({_format_bytes(result['removed_split_bytes'])})"
    )
    print(
        "[DONE] Removed retired combined files: "
        f"{result['removed_combined_count']} "
        f"({_format_bytes(result['removed_combined_bytes'])})"
    )
    print(
        "[DONE] Pruned SQLite rows: "
        f"promoted_legacy={result['promoted_legacy_rows_pruned']} "
        f"obsolete_contract={result['obsolete_contract_rows_pruned']} "
        f"dangling_aliases={result['dangling_aliases_pruned']} "
        f"vacuum={result['vacuum_performed']}"
    )
    print_report(result["after"])


if __name__ == "__main__":
    main()
