# -*- coding: utf-8 -*-
"""Batched storage for uncorrected raw descriptor rows.

The cache has one durable SQLite file.  Each current descriptor contract uses
one stable slot per molecular input; a changed source fingerprint overwrites
that slot instead of appending another content-addressed copy.  Supplementary rows support
pickle and SQLite aliases. Mordred rows require a matching source fingerprint.
"""

from __future__ import annotations

import logging
import pickle
import sqlite3
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence


logger = logging.getLogger(__name__)

_SCHEMA_VERSION = "raw_descriptor_cache_sqlite_v3_stable_slots"
_V2_SCHEMA_VERSION = "raw_descriptor_cache_sqlite_v2_zlib"
_V1_SCHEMA_VERSION = "raw_descriptor_cache_sqlite_v1"
_UNSCOPED_CONTRACT = "unscoped_v3"
_PAYLOAD_PREFIX = b"PBDZ1"
_SQLITE_VARIABLE_BATCH = 900
_CODEC_BATCH = 256


def _load_legacy_pickle(path: str) -> dict | None:
    try:
        with open(path, "rb") as handle:
            row = pickle.load(handle)
    except (FileNotFoundError, EOFError, OSError, pickle.UnpicklingError):
        return None
    return row if isinstance(row, dict) else None


def _encode_row(row: dict) -> bytes:
    raw = pickle.dumps(row, protocol=pickle.HIGHEST_PROTOCOL)
    return _PAYLOAD_PREFIX + zlib.compress(raw, level=1)


def _decode_row(payload: bytes) -> dict | None:
    try:
        raw = bytes(payload)
        if raw.startswith(_PAYLOAD_PREFIX):
            raw = zlib.decompress(raw[len(_PAYLOAD_PREFIX):])
        row = pickle.loads(raw)
    except (EOFError, OSError, TypeError, ValueError, zlib.error, pickle.UnpicklingError):
        return None
    return row if isinstance(row, dict) else None


def _compress_existing_payload(payload: bytes) -> bytes | None:
    raw = bytes(payload)
    if raw.startswith(_PAYLOAD_PREFIX):
        return None
    return _PAYLOAD_PREFIX + zlib.compress(raw, level=1)


class RawDescriptorCache:
    """Versioned, batched cache for raw Mordred and supplementary rows."""

    def __init__(self, root: str | Path, *, io_workers: int = 8):
        self.root = Path(root)
        self.path = self.root / "raw_descriptor_cache.sqlite"
        self.io_workers = max(1, int(io_workers))

    def _connect(self) -> sqlite3.Connection:
        self.root.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=60)
        connection.execute("PRAGMA synchronous=NORMAL")
        connection.execute("PRAGMA temp_store=MEMORY")
        connection.execute("PRAGMA cache_size=-65536")
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS descriptor_rows (
                kind TEXT NOT NULL,
                cache_key TEXT NOT NULL,
                contract_scope TEXT NOT NULL DEFAULT 'legacy_v2',
                source_fingerprint TEXT NOT NULL DEFAULT '',
                payload BLOB NOT NULL,
                PRIMARY KEY (kind, cache_key)
            ) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS descriptor_cache_aliases (
                kind TEXT NOT NULL,
                alias_key TEXT NOT NULL,
                cache_key TEXT NOT NULL,
                PRIMARY KEY (kind, alias_key)
            ) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS descriptor_cache_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )
        stored = connection.execute(
            "SELECT value FROM descriptor_cache_metadata WHERE key='schema_version'"
        ).fetchone()
        stored_version = str(stored[0]) if stored is not None else ""
        if stored_version == _V1_SCHEMA_VERSION:
            self._migrate_v1_payloads(connection)
            stored_version = _V2_SCHEMA_VERSION
        if stored_version in ("", _V2_SCHEMA_VERSION, _SCHEMA_VERSION):
            self._ensure_v3_columns(connection)
        else:
            connection.close()
            raise RuntimeError(
                "Unsupported raw descriptor cache schema: "
                f"{stored_version} != {_SCHEMA_VERSION}. Delete data/cache/descriptors/."
            )
        connection.execute(
            """INSERT INTO descriptor_cache_metadata(key, value)
               VALUES ('schema_version', ?)
               ON CONFLICT(key) DO UPDATE SET value=excluded.value""",
            (_SCHEMA_VERSION,),
        )
        connection.commit()
        return connection

    @staticmethod
    def _ensure_v3_columns(connection: sqlite3.Connection) -> None:
        """Add stable-slot metadata without copying the payload table."""
        columns = {
            str(row[1])
            for row in connection.execute("PRAGMA table_info(descriptor_rows)")
        }
        if "contract_scope" not in columns:
            connection.execute(
                "ALTER TABLE descriptor_rows ADD COLUMN "
                "contract_scope TEXT NOT NULL DEFAULT 'legacy_v2'"
            )
        if "source_fingerprint" not in columns:
            connection.execute(
                "ALTER TABLE descriptor_rows ADD COLUMN "
                "source_fingerprint TEXT NOT NULL DEFAULT ''"
            )

    def _migrate_v1_payloads(self, connection: sqlite3.Connection) -> None:
        """Compress raw blobs in place and retain pickle recovery."""
        total = int(connection.execute(
            "SELECT COUNT(*) FROM descriptor_rows"
        ).fetchone()[0])
        logger.info(
            "Raw descriptor cache compression migration: rows=%d codec=zlib-1",
            total,
        )
        last_kind = ""
        last_key = ""
        migrated = 0
        connection.execute("BEGIN IMMEDIATE")
        with ThreadPoolExecutor(
            max_workers=self.io_workers,
            thread_name_prefix="descriptor-cache-migrate",
        ) as executor:
            while True:
                rows = connection.execute(
                    """SELECT kind, cache_key, payload
                         FROM descriptor_rows
                         WHERE kind > ? OR (kind = ? AND cache_key > ?)
                         ORDER BY kind, cache_key
                         LIMIT ?""",
                    (last_kind, last_kind, last_key, _CODEC_BATCH),
                ).fetchall()
                if not rows:
                    break
                encoded = list(executor.map(
                    _compress_existing_payload,
                    (payload for _kind, _cache_key, payload in rows),
                ))
                updates = [
                    (sqlite3.Binary(payload), kind, cache_key)
                    for (kind, cache_key, _old_payload), payload in zip(rows, encoded)
                    if payload is not None
                ]
                if updates:
                    connection.executemany(
                        """UPDATE descriptor_rows SET payload=?
                           WHERE kind=? AND cache_key=?""",
                        updates,
                    )
                last_kind, last_key = str(rows[-1][0]), str(rows[-1][1])
                migrated += len(rows)
                if migrated % (20 * _CODEC_BATCH) == 0 or migrated == total:
                    logger.info(
                        "Raw descriptor cache compression migration: %d/%d rows",
                        migrated, total,
                    )
        connection.execute(
            """INSERT INTO descriptor_cache_metadata(key, value)
               VALUES ('schema_version', ?)
               ON CONFLICT(key) DO UPDATE SET value=excluded.value""",
            (_V2_SCHEMA_VERSION,),
        )
        connection.commit()
        logger.info(
            "Raw descriptor cache compression migration complete: rows=%d",
            migrated,
        )

    def load_many(
        self,
        kind: str,
        cache_keys: Sequence[str],
        *,
        source_fingerprints: Sequence[str] | None = None,
        contract_scope: str = _UNSCOPED_CONTRACT,
        alias_keys: Sequence[str | None] | None = None,
        legacy_paths: Sequence[str] | None = None,
    ) -> list[dict | None]:
        """Return aligned valid rows and promote input aliases in one batch.

        ``cache_keys`` are stable slots.  When fingerprints are supplied, a
        direct hit is valid only if its stored source fingerprint still
        matches.  ``alias_keys`` and ``legacy_paths`` are migration-only
        fallbacks; a hit is promoted into the stable slot and recorded so later
        maintenance can prove that the old representation is redundant.
        """
        keys = [str(key) for key in cache_keys]
        if not keys:
            return []
        n_items = len(keys)
        if source_fingerprints is None:
            fingerprints: list[str] | None = None
        else:
            if len(source_fingerprints) != n_items:
                raise ValueError(
                    "source_fingerprints must align one-to-one with cache_keys"
                )
            fingerprints = [str(value) for value in source_fingerprints]
        if alias_keys is None:
            aliases: list[str | None] = [None] * n_items
        else:
            if len(alias_keys) != n_items:
                raise ValueError("alias_keys must align one-to-one with cache_keys")
            aliases = [str(value) if value else None for value in alias_keys]
        if legacy_paths is not None and len(legacy_paths) != n_items:
            raise ValueError("legacy_paths must align one-to-one with cache_keys")

        # Historical Mordred rows may contain descriptors from other molecules.
        # Identity keys and source fingerprints cannot certify their contents.
        # Never re-label an old SQLite/pickle payload as freshly recomputed.
        if kind == "mordred":
            aliases = [None] * n_items
            legacy_paths = None

        expected_by_key: dict[str, str] = {}
        if fingerprints is not None:
            for key, fingerprint in zip(keys, fingerprints):
                previous = expected_by_key.setdefault(key, fingerprint)
                if previous != fingerprint:
                    raise ValueError(
                        "One stable cache slot received conflicting source fingerprints"
                    )

        def _read_keys(
            connection: sqlite3.Connection,
            executor: ThreadPoolExecutor,
            requested_keys: Sequence[str],
        ) -> tuple[dict[str, tuple[str, dict]], set[str]]:
            decoded: dict[str, tuple[str, dict]] = {}
            present: set[str] = set()
            unique_keys = sorted(set(requested_keys))
            for start in range(0, len(unique_keys), _SQLITE_VARIABLE_BATCH):
                chunk = unique_keys[start:start + _SQLITE_VARIABLE_BATCH]
                placeholders = ",".join("?" for _ in chunk)
                scope_filter = " AND contract_scope=?" if kind == "mordred" else ""
                parameters = [kind, *chunk]
                if kind == "mordred":
                    parameters.append(contract_scope)
                rows = connection.execute(
                    f"""SELECT cache_key, source_fingerprint, payload
                        FROM descriptor_rows
                        WHERE kind=? AND cache_key IN ({placeholders}){scope_filter}""",
                    parameters,
                ).fetchall()
                values = executor.map(
                    _decode_row,
                    (payload for _cache_key, _fingerprint, payload in rows),
                )
                for (cache_key, fingerprint, _payload), value in zip(rows, values):
                    present.add(str(cache_key))
                    if value is not None:
                        decoded[str(cache_key)] = (str(fingerprint), value)
            return decoded, present

        loaded: dict[str, dict] = {}
        promotions: dict[str, tuple[dict, str, str | None]] = {}
        database_promotions: dict[str, tuple[str, str]] = {}
        database_replacements: dict[str, tuple[str, str]] = {}
        connection = self._connect()
        try:
            with ThreadPoolExecutor(
                max_workers=self.io_workers,
                thread_name_prefix="descriptor-cache-codec",
            ) as executor:
                direct_rows, direct_present = _read_keys(
                    connection, executor, keys,
                )
                missing_indexes: list[int] = []
                for index, key in enumerate(keys):
                    expected = (
                        fingerprints[index] if fingerprints is not None else None
                    )
                    direct = direct_rows.get(key)
                    if direct is not None and (
                        expected is None or direct[0] == expected
                    ):
                        loaded[key] = direct[1]
                    else:
                        missing_indexes.append(index)

                # Stable slots dominate the hot path. Query v2 aliases only
                # for actual stable-slot misses so a fully warm run does not
                # read or decode two copies of every molecule.
                requested_aliases = [
                    aliases[index]
                    for index in missing_indexes
                    if aliases[index] and aliases[index] != keys[index]
                ]
                alias_rows, _alias_present = _read_keys(
                    connection, executor, requested_aliases,
                )
                for index in missing_indexes:
                    key = keys[index]
                    alias = aliases[index]
                    if not alias or alias == key or alias not in alias_rows:
                        continue
                    expected = (
                        fingerprints[index]
                        if fingerprints is not None
                        else alias_rows[alias][0]
                    )
                    row = alias_rows[alias][1]
                    loaded[key] = row
                    destination = (
                        database_replacements
                        if key in direct_present
                        else database_promotions
                    )
                    destination.setdefault(key, (expected, alias))

                if database_promotions or database_replacements:
                    # Move a v2 row to its stable key in place. Updating the
                    # WITHOUT ROWID primary key may rearrange SQLite pages but
                    # never stores a second payload copy, which keeps the
                    # one-cache migration bounded even for 20K+ molecules.
                    with connection:
                        connection.executemany(
                            """UPDATE descriptor_rows
                               SET cache_key=?, contract_scope=?,
                                   source_fingerprint=?
                               WHERE kind=? AND cache_key=?""",
                            (
                                (target, contract_scope, fingerprint, kind, alias)
                                for target, (fingerprint, alias)
                                in database_promotions.items()
                            ),
                        )
                        connection.executemany(
                            """UPDATE descriptor_rows
                               SET contract_scope=?, source_fingerprint=?,
                                   payload=(
                                       SELECT source.payload
                                       FROM descriptor_rows AS source
                                       WHERE source.kind=?
                                         AND source.cache_key=?
                                   )
                               WHERE kind=? AND cache_key=?""",
                            (
                                (
                                    contract_scope,
                                    fingerprint,
                                    kind,
                                    alias,
                                    kind,
                                    target,
                                )
                                for target, (fingerprint, alias)
                                in database_replacements.items()
                            ),
                        )
                        connection.executemany(
                            "DELETE FROM descriptor_rows "
                            "WHERE kind=? AND cache_key=?",
                            (
                                (kind, alias)
                                for _target, (_fingerprint, alias)
                                in database_replacements.items()
                            ),
                        )
                        connection.executemany(
                            """INSERT INTO descriptor_cache_aliases(
                                   kind, alias_key, cache_key
                               ) VALUES (?, ?, ?)
                               ON CONFLICT(kind, alias_key) DO UPDATE SET
                                 cache_key=excluded.cache_key""",
                            (
                                (kind, alias, target)
                                for target, (_fingerprint, alias)
                                in {
                                    **database_promotions,
                                    **database_replacements,
                                }.items()
                            ),
                        )
        finally:
            connection.close()

        if database_promotions or database_replacements:
            logger.info(
                "Raw descriptor cache moved %d and refreshed %d imported %s rows",
                len(database_promotions),
                len(database_replacements),
                kind,
            )

        if legacy_paths is not None:
            legacy_candidates: dict[str, tuple[str, str | None, str]] = {}
            for index, (key, path, alias) in enumerate(
                zip(keys, legacy_paths, aliases)
            ):
                if key in loaded or key in legacy_candidates:
                    continue
                expected = fingerprints[index] if fingerprints is not None else ""
                legacy_candidates[key] = (str(path), alias, expected)
            if legacy_candidates:
                legacy_keys = list(legacy_candidates)
                workers = min(self.io_workers, len(legacy_keys))
                with ThreadPoolExecutor(
                    max_workers=workers,
                    thread_name_prefix="descriptor-cache-read",
                ) as executor:
                    legacy_rows = list(executor.map(
                        _load_legacy_pickle,
                        (legacy_candidates[key][0] for key in legacy_keys),
                    ))
                for key, row in zip(legacy_keys, legacy_rows):
                    if row is None:
                        continue
                    loaded[key] = row
                    _path, alias, expected = legacy_candidates[key]
                    promotions.setdefault(key, (row, expected, alias))

        if promotions:
            promoted_keys = list(promotions)
            self.store_many(
                kind,
                promoted_keys,
                [promotions[key][0] for key in promoted_keys],
                source_fingerprints=[promotions[key][1] for key in promoted_keys],
                contract_scope=contract_scope,
                aliases=[promotions[key][2] for key in promoted_keys],
            )
            logger.info(
                "Raw descriptor cache promoted %d imported %s rows to stable slots",
                len(promoted_keys),
                kind,
            )

        return [loaded.get(key) for key in keys]

    def store_many(
        self,
        kind: str,
        cache_keys: Sequence[str],
        rows: Sequence[dict],
        *,
        source_fingerprints: Sequence[str] | None = None,
        contract_scope: str = _UNSCOPED_CONTRACT,
        aliases: Sequence[str | None] | None = None,
    ) -> None:
        """Upsert a complete batch into stable slots in one transaction."""
        if len(cache_keys) != len(rows):
            raise ValueError("cache_keys and rows must have equal length")
        if not cache_keys:
            return
        if source_fingerprints is None:
            fingerprints = [""] * len(cache_keys)
        else:
            if len(source_fingerprints) != len(cache_keys):
                raise ValueError(
                    "source_fingerprints must align one-to-one with cache_keys"
                )
            fingerprints = [str(value) for value in source_fingerprints]
        if aliases is None:
            alias_values: list[str | None] = [None] * len(cache_keys)
        else:
            if len(aliases) != len(cache_keys):
                raise ValueError("aliases must align one-to-one with cache_keys")
            alias_values = [str(value) if value else None for value in aliases]
        scope = str(contract_scope or _UNSCOPED_CONTRACT)
        connection = self._connect()
        try:
            with connection:
                with ThreadPoolExecutor(
                    max_workers=self.io_workers,
                    thread_name_prefix="descriptor-cache-codec",
                ) as executor:
                    for start in range(0, len(rows), _CODEC_BATCH):
                        row_chunk = list(rows[start:start + _CODEC_BATCH])
                        key_chunk = cache_keys[start:start + _CODEC_BATCH]
                        fingerprint_chunk = fingerprints[start:start + _CODEC_BATCH]
                        payloads = list(executor.map(_encode_row, row_chunk))
                        connection.executemany(
                            """INSERT INTO descriptor_rows(
                                   kind, cache_key, contract_scope,
                                   source_fingerprint, payload
                               ) VALUES (?, ?, ?, ?, ?)
                               ON CONFLICT(kind, cache_key) DO UPDATE SET
                                 contract_scope=excluded.contract_scope,
                                 source_fingerprint=excluded.source_fingerprint,
                                 payload=excluded.payload""",
                            (
                                (
                                    str(kind),
                                    str(cache_key),
                                    scope,
                                    str(fingerprint),
                                    sqlite3.Binary(payload),
                                )
                                for cache_key, fingerprint, payload in zip(
                                    key_chunk, fingerprint_chunk, payloads
                                )
                            ),
                        )
                alias_rows = [
                    (str(kind), alias, str(cache_key))
                    for cache_key, alias in zip(cache_keys, alias_values)
                    if alias and alias != str(cache_key)
                ]
                if alias_rows:
                    connection.executemany(
                        """INSERT INTO descriptor_cache_aliases(
                               kind, alias_key, cache_key
                           ) VALUES (?, ?, ?)
                           ON CONFLICT(kind, alias_key) DO UPDATE SET
                             cache_key=excluded.cache_key""",
                        alias_rows,
                    )
        finally:
            connection.close()

    def verified_alias_keys(
        self,
        kind: str,
        alias_keys: Sequence[str],
    ) -> set[str]:
        """Return aliases whose recorded stable target has a decodable row."""
        requested = sorted({str(key) for key in alias_keys})
        if not requested:
            return set()
        verified: set[str] = set()
        connection = self._connect()
        try:
            with ThreadPoolExecutor(
                max_workers=self.io_workers,
                thread_name_prefix="descriptor-cache-codec",
            ) as executor:
                for start in range(0, len(requested), _SQLITE_VARIABLE_BATCH):
                    chunk = requested[start:start + _SQLITE_VARIABLE_BATCH]
                    placeholders = ",".join("?" for _ in chunk)
                    rows = connection.execute(
                        f"""SELECT aliases.alias_key, current.payload
                            FROM descriptor_cache_aliases AS aliases
                            JOIN descriptor_rows AS current
                              ON current.kind=aliases.kind
                             AND current.cache_key=aliases.cache_key
                            WHERE aliases.kind=?
                              AND aliases.alias_key IN ({placeholders})""",
                        [kind, *chunk],
                    ).fetchall()
                    values = executor.map(
                        _decode_row,
                        (payload for _alias, payload in rows),
                    )
                    for (alias, _payload), value in zip(rows, values):
                        if value is not None:
                            verified.add(str(alias))
        finally:
            connection.close()
        return verified
