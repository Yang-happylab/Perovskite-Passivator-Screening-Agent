# -*- coding: utf-8 -*-
"""Source-independent raw quantum cache.

The cache stores only molecular identity, quantum protocol identity, raw
properties, and calculation metadata.  It intentionally has no vendor, CAS,
price, product, library-origin, calibration, or BO-prediction columns.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from functools import lru_cache
from typing import Iterator

from ..paths import (
    shared_quantum_cache_path,
    shared_quantum_structures_dir,
    shared_quantum_xtb_dir,
)
from .molecule_identity import canonical_identity_smiles, molecule_id
from ..paths import FIXED_QUANTUM, NATIVE_QUANTUM, calculation_cache_path, training_certification_root
from .molecule_identity import IDENTITY_CONTRACT, IDENTITY_VERSION
from ..quantum.fragment_descriptors import (
    FRAGMENT_DESCRIPTOR_SCHEMA,
    normalize_fragment_descriptors_for_smiles,
)
from ..quantum.property_quality import (
    QuantumPropertyValidationError,
    quantum_property_issue,
)


_SCHEMA_VERSION = "raw_quantum_cache_v2"
_FORBIDDEN_COMMERCIAL_TOKENS = ("vendor", "supplier", "cas", "price", "product")
_SIGNATURE_CONTRACT = {
    "identity": IDENTITY_CONTRACT,
    "charge": 1,
    "spin": 0,
    "conformer_policy": "etkdg_aimnet2_rotamer_v1",
    "xtb": "gfn2_dmf_vtight",
    "multiwfn": "extended_descriptor_contract_v2",
    "descriptor_schema": FRAGMENT_DESCRIPTOR_SCHEMA,
}


@lru_cache(maxsize=1)
def _fixed_signature(root: Path) -> str:
    """Pin the verified, geometry-specific protocol for this process."""
    from ..training_certification import load_training_certification
    snapshot = load_training_certification(root=root)
    signature = str(snapshot.manifest.get("quantum_signature", ""))
    if (not signature.startswith("qf_") or len(signature) != 27
            or any(ch not in "0123456789abcdef" for ch in signature[3:])):
        raise ValueError("Fixed-geometry screening requires a certified qf_ snapshot")
    return signature


def current_quantum_signature() -> str:
    if FIXED_QUANTUM:
        return _fixed_signature(training_certification_root())
    return _protocol_signature(NATIVE_QUANTUM)


def calculation_signature() -> str:
    return _protocol_signature(True)


def _protocol_signature(native: bool) -> str:
    """Return a deterministic identifier for the raw quantum protocol contract."""
    contract = dict(_SIGNATURE_CONTRACT)
    if native:
        contract.update({
            "conformer_policy": "etkdg_aimnet2_native_alpb_top8",
            "xtb": "gfn2_alpb_dmf_angstrom_vtight",
            "population": "optimization_charges_sparse_wbo_gt_0.1",
            "dipole": "all_atom_centroid_full_debye",
        })
    payload = json.dumps(contract, sort_keys=True, separators=(",", ":"))
    prefix = "q3_" if native else "q2_"
    return prefix + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _finite_mapping(values: dict | None) -> dict:
    result = {}
    for key, value in (values or {}).items():
        key_text = str(key)
        if any(token in key_text.lower() for token in _FORBIDDEN_COMMERCIAL_TOKENS):
            raise ValueError(f"Commercial field is not valid in raw quantum cache: {key_text}")
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)) and math.isfinite(value):
            result[key_text] = value
    return result


def _calculation_metadata(values: dict | None) -> dict | None:
    if values is None:
        return None
    for key in values:
        key_text = str(key)
        if any(token in key_text.lower() for token in _FORBIDDEN_COMMERCIAL_TOKENS):
            raise ValueError(f"Commercial field is not valid in raw quantum cache: {key_text}")
    return dict(values)


class SharedQuantumCache:
    """The sole writable raw-quantum cache, indexed by identity and protocol."""

    def __init__(self, path: str | Path | None = None, *, native=False):
        self.path = Path(path) if path is not None else shared_quantum_cache_path()
        self.signature = calculation_signature() if native else current_quantum_signature()
        self.calculations = None
        if not native and not NATIVE_QUANTUM and self.path == shared_quantum_cache_path():
            self.calculations = SharedQuantumCache(calculation_cache_path(), native=True)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open a write connection and initialize the writable schema."""
        if FIXED_QUANTUM and self.path.resolve() == shared_quantum_cache_path().resolve():
            raise ValueError("The fixed-geometry quantum snapshot is read-only")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=30)
        try:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA foreign_keys=ON")
            self._initialize(connection)
            yield connection
            connection.commit()
        finally:
            connection.close()

    @contextmanager
    def _read_connect(self) -> Iterator[sqlite3.Connection]:
        """Open the existing cache without DDL, metadata writes, or commits."""
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        uri = self.path.resolve().as_uri() + "?mode=ro"
        connection = sqlite3.connect(uri, uri=True, timeout=30)
        try:
            connection.execute("PRAGMA query_only=ON")
            connection.execute("PRAGMA foreign_keys=ON")
            yield connection
        finally:
            connection.close()

    def _initialize(self, connection: sqlite3.Connection) -> None:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS quantum_results (
                mol_id TEXT NOT NULL,
                quantum_signature TEXT NOT NULL,
                canonical_smiles TEXT NOT NULL,
                head_type INTEGER NOT NULL,
                status TEXT NOT NULL,
                reason TEXT,
                props_json TEXT,
                d3d_json TEXT,
                molden_metadata_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (mol_id, quantum_signature)
            );
            CREATE INDEX IF NOT EXISTS idx_quantum_results_smiles_signature
              ON quantum_results (canonical_smiles, quantum_signature);
            CREATE TABLE IF NOT EXISTS cache_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )
        metadata = {
            "schema_version": _SCHEMA_VERSION,
            "identity_version": IDENTITY_VERSION,
            "identity_contract": IDENTITY_CONTRACT,
            "fragment_descriptor_schema": FRAGMENT_DESCRIPTOR_SCHEMA,
            "active_quantum_signature": self.signature,
        }
        connection.executemany(
            """INSERT INTO cache_metadata(key, value) VALUES (?, ?)
               ON CONFLICT(key) DO UPDATE SET value=excluded.value""",
            sorted(metadata.items()),
        )

    def lookup(self, smiles: str, *, signature: str | None = None) -> dict | None:
        if self.calculations is not None and signature is None:
            return self.lookup(smiles, signature=self.signature) or self.calculations.lookup(smiles)
        canonical = canonical_identity_smiles(smiles)
        mol_id = molecule_id(canonical)
        signature = signature or self.signature
        if not self.path.is_file():
            return None
        with self._read_connect() as connection:
            row = connection.execute(
                """SELECT head_type, status, reason, props_json, d3d_json, molden_metadata_json
                   FROM quantum_results WHERE mol_id=? AND quantum_signature=?""",
                (mol_id, signature),
            ).fetchone()
        if row is None:
            return None
        head_type, status, reason, props_json, d3d_json, molden_json = row
        entry = {
            "mol_id": mol_id,
            "head_type": int(head_type),
            "quantum_signature": signature,
        }
        if status == "failed":
            return entry | {"status": "failed", "reason": reason or "unknown"}
        entry["props"] = json.loads(props_json or "{}")
        entry["d3d"] = json.loads(d3d_json or "{}")
        if molden_json:
            entry["molden_metadata"] = json.loads(molden_json)
        return entry

    def entries(
        self,
        *,
        signature: str | None = None,
        include_timestamps: bool = False,
    ) -> Iterator[tuple[str, dict]]:
        """Yield canonical-SMILES records for one quantum protocol.

        This is intended for integrity tools and controlled exports. Normal
        prediction code should use ``lookup`` so it cannot accidentally load a
        second source-specific cache.
        """
        signature = signature or self.signature
        if not self.path.is_file():
            return
        with self._read_connect() as connection:
            rows = connection.execute(
                """SELECT mol_id, canonical_smiles, head_type, status, reason,
                          props_json, d3d_json, molden_metadata_json,
                          created_at, updated_at
                   FROM quantum_results WHERE quantum_signature=?
                   ORDER BY mol_id""",
                (signature,),
            ).fetchall()
        for (
            mol_id,
            canonical,
            head_type,
            status,
            reason,
            props_json,
            d3d_json,
            molden_json,
            created_at,
            updated_at,
        ) in rows:
            entry = {
                "mol_id": mol_id,
                "head_type": int(head_type),
                "quantum_signature": signature,
            }
            if include_timestamps:
                entry.update({
                    "created_at": str(created_at),
                    "updated_at": str(updated_at),
                })
            if status == "failed":
                entry.update({"status": "failed", "reason": reason or "unknown"})
            else:
                entry.update({
                    "props": json.loads(props_json or "{}"),
                    "d3d": json.loads(d3d_json or "{}"),
                })
                if molden_json:
                    entry["molden_metadata"] = json.loads(molden_json)
            yield canonical, entry

    def entries_by_mol_ids(
        self,
        mol_ids: set[str] | list[str] | tuple[str, ...],
        *,
        signature: str | None = None,
    ) -> dict[str, dict]:
        """Return selected records keyed by ``mol_id`` without a JSON projection.

        This is the bounded-read interface for consumers such as Uni-Mol2 that
        need a cohort rather than the entire raw-quantum corpus.
        """
        requested = sorted({str(value) for value in mol_ids if str(value)})
        if not requested:
            return {}
        if self.calculations is not None and signature is None:
            found = self.entries_by_mol_ids(requested, signature=self.signature)
            missing = set(requested).difference(found)
            if missing:
                found.update(self.calculations.entries_by_mol_ids(missing))
            return found
        signature = signature or self.signature
        if not self.path.is_file():
            return {}
        result: dict[str, dict] = {}
        # SQLite defaults to 999 bound variables. Keep a margin for the
        # signature parameter and preserve deterministic batch behaviour.
        with self._read_connect() as connection:
            for start in range(0, len(requested), 900):
                chunk = requested[start:start + 900]
                placeholders = ",".join("?" for _ in chunk)
                rows = connection.execute(
                    f"""SELECT mol_id, canonical_smiles, head_type, status, reason,
                               props_json, d3d_json, molden_metadata_json
                         FROM quantum_results
                         WHERE quantum_signature=? AND mol_id IN ({placeholders})""",
                    [signature, *chunk],
                ).fetchall()
                for mol_id, canonical, head_type, status, reason, props_json, d3d_json, molden_json in rows:
                    entry = {
                        "mol_id": mol_id,
                        "canonical_smiles": str(canonical),
                        "head_type": int(head_type),
                        "quantum_signature": signature,
                    }
                    if status == "failed":
                        entry.update({"status": "failed", "reason": reason or "unknown"})
                    else:
                        entry.update({
                            "props": json.loads(props_json or "{}"),
                            "d3d": json.loads(d3d_json or "{}"),
                        })
                        if molden_json:
                            entry["molden_metadata"] = json.loads(molden_json)
                    result[str(mol_id)] = entry
        return result

    def referenced_mol_ids(self, *, signature: str | None = None) -> set[str]:
        signature = signature or self.signature
        if not self.path.is_file():
            return set()
        with self._read_connect() as connection:
            rows = connection.execute(
                "SELECT mol_id FROM quantum_results WHERE quantum_signature=?",
                (signature,),
            ).fetchall()
        return {str(row[0]) for row in rows}

    def store(
        self,
        smiles: str,
        *,
        head_type: int,
        mol_id: str | None,
        props: dict,
        d3d: dict,
        molden_metadata: dict | None = None,
        signature: str | None = None,
    ) -> None:
        if self.calculations is not None and (
            signature == self.calculations.signature
            or (molden_metadata or {}).get("calculation_signature") == self.calculations.signature
        ):
            self.calculations.store(
                smiles, head_type=head_type, mol_id=mol_id, props=props, d3d=d3d,
                molden_metadata=molden_metadata,
            )
            return
        with self._connect() as connection:
            self._store_connection(
                connection, smiles, head_type=head_type, mol_id=mol_id, props=props,
                d3d=d3d, molden_metadata=molden_metadata, signature=signature,
            )

    def _store_connection(
        self, connection: sqlite3.Connection,
        smiles: str,
        *,
        head_type: int,
        mol_id: str | None,
        props: dict,
        d3d: dict,
        molden_metadata: dict | None,
        signature: str | None,
        status: str | None = None,
        reason: str | None = None,
    ) -> None:
        canonical = canonical_identity_smiles(smiles)
        expected_id = molecule_id(canonical)
        if mol_id is not None and str(mol_id) != expected_id:
            raise ValueError(f"mol_id does not match SMILES: {mol_id} != {expected_id}")
        signature = signature or self.signature
        now = datetime.now(timezone.utc).isoformat()
        failed = status == "failed" or (
            status is None and isinstance(props, dict) and props.get("status") == "failed"
        )
        status = "failed" if failed else "complete"
        reason = (
            reason or props.get("reason", "unknown")
            if failed else None
        )
        normalized_props = props
        if not failed:
            normalized_props = normalize_fragment_descriptors_for_smiles(
                props,
                smiles=canonical,
                head_type=int(head_type),
            )
            issue = quantum_property_issue(normalized_props)
            if issue is not None:
                raise QuantumPropertyValidationError(
                    f"Invalid raw quantum properties for {expected_id}: {issue}"
                )
        connection.execute(
            """INSERT INTO quantum_results (
                mol_id, quantum_signature, canonical_smiles, head_type, status, reason,
                props_json, d3d_json, molden_metadata_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(mol_id, quantum_signature) DO UPDATE SET
                canonical_smiles=excluded.canonical_smiles,
                head_type=excluded.head_type,
                status=excluded.status,
                reason=excluded.reason,
                props_json=excluded.props_json,
                d3d_json=excluded.d3d_json,
                molden_metadata_json=excluded.molden_metadata_json,
                updated_at=excluded.updated_at""",
            (
                expected_id, signature, canonical, int(head_type), status, reason,
                json.dumps(_finite_mapping(normalized_props), sort_keys=True),
                json.dumps(_finite_mapping(d3d), sort_keys=True),
                json.dumps(_calculation_metadata(molden_metadata), sort_keys=True) if molden_metadata else None,
                now, now,
            ),
        )

    def count(self, *, signature: str | None = None) -> int:
        signature = signature or self.signature
        if not self.path.is_file():
            return 0
        with self._read_connect() as connection:
            return int(connection.execute(
                "SELECT COUNT(*) FROM quantum_results WHERE quantum_signature=?", (signature,)
            ).fetchone()[0])

    def backup_to(self, destination: str | Path) -> Path:
        """Create a consistent, recoverable SQLite snapshot of this cache."""
        target = Path(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite cache snapshot: {target}")
        with self._read_connect() as source:
            with sqlite3.connect(target) as backup:
                source.backup(backup)
        return target

    def replace_entries(
        self,
        entries: dict[str, dict],
        *,
        signature: str | None = None,
        remove_missing: bool = False,
    ) -> None:
        """Persist a controlled in-memory repair snapshot atomically.

        The repair coordinator writes only source-independent raw quantum
        fields and metadata. It may intentionally remove records deleted from
        the verified snapshot, but it cannot add supplier or BO fields.
        """
        signature = signature or self.signature
        normalized: dict[str, tuple[str, dict]] = {}
        for smiles, entry in entries.items():
            if not isinstance(entry, dict):
                continue
            canonical = canonical_identity_smiles(smiles)
            mol_id = molecule_id(canonical)
            stored = entry.get("mol_id")
            if stored is not None and str(stored) != mol_id:
                raise ValueError(f"mol_id does not match SMILES: {stored} != {mol_id}")
            if mol_id in normalized:
                raise ValueError(f"Duplicate mol_id in repair snapshot: {mol_id}")
            normalized[mol_id] = (canonical, entry)

        with self._connect() as connection:
            for mol_id, (canonical, entry) in normalized.items():
                metadata = entry.get("molden_metadata")
                metadata = dict(metadata) if isinstance(metadata, dict) else {}
                volpol_metadata = entry.get("volpol_metadata")
                if isinstance(volpol_metadata, dict):
                    metadata["volpol_metadata"] = dict(volpol_metadata)
                if entry.get("status") == "failed":
                    self._store_connection(
                        connection,
                        canonical,
                        head_type=int(entry.get("head_type", entry.get("head", 0))),
                        mol_id=mol_id,
                        props={"status": "failed", "reason": entry.get("reason", "unknown")},
                        d3d={},
                        molden_metadata=metadata or None,
                        signature=signature,
                        status="failed",
                        reason=str(entry.get("reason", "unknown")),
                    )
                    continue
                self._store_connection(
                    connection,
                    canonical,
                    head_type=int(entry.get("head_type", entry.get("head", 0))),
                    mol_id=mol_id,
                    props=entry.get("props", {}) if isinstance(entry.get("props"), dict) else {},
                    d3d=entry.get("d3d", {}) if isinstance(entry.get("d3d"), dict) else {},
                    molden_metadata=metadata or None,
                    signature=signature,
                )
            if remove_missing:
                existing_rows = connection.execute(
                    "SELECT mol_id FROM quantum_results WHERE quantum_signature=?",
                    (signature,),
                ).fetchall()
                stale = sorted({str(row[0]) for row in existing_rows} - set(normalized))
                for start in range(0, len(stale), 900):
                    chunk = stale[start:start + 900]
                    placeholders = ",".join("?" for _ in chunk)
                    connection.execute(
                        f"DELETE FROM quantum_results WHERE quantum_signature=? AND mol_id IN ({placeholders})",
                        [signature, *chunk],
                    )

_PREDICTION_REQUIRED_PREFIXES = (
    ("xtb_Energy", "xtb_HOMO", "xtb_Gap"),
    ("mwfn_ESP_",),
    ("mwfn_ALIE_",),
    ("mwfn_Vol_", "mwfn_Pol_"),
    ("mwfn_ADCH_",),
    ("mwfn_f_plus_", "mwfn_f_minus_", "mwfn_f_zero_", "mwfn_Dualf_"),
    ("mwfn_Vol_head_fraction", "mwfn_Pol_head_fraction"),
    (
        "fragment_head_atom_count",
        "fragment_tail_atom_count",
        "fragment_tail_present",
    ),
)


def is_prediction_ready(entry: dict | None) -> bool:
    """Return whether a shared-cache entry satisfies the model input contract."""
    if not isinstance(entry, dict) or entry.get("status") == "failed":
        return False
    props = entry.get("props")
    d3d = entry.get("d3d")
    if not isinstance(props, dict) or not isinstance(d3d, dict):
        return False
    if quantum_property_issue(props) is not None:
        return False
    keys = set(props) | set(d3d)
    return all(
        all(any(key.startswith(prefix) for key in keys) for prefix in group)
        for group in _PREDICTION_REQUIRED_PREFIXES
    )


def lookup(smiles: str, *, signature: str | None = None) -> dict | None:
    """Look up one identity in the sole shared cache."""
    return SharedQuantumCache().lookup(smiles, signature=signature)


def store(
    smiles: str,
    head_type: int,
    mol_id: str | None,
    props: dict,
    d3d: dict,
    *,
    molden_metadata: dict | None = None,
    signature: str | None = None,
) -> None:
    """Persist a raw calculation result without source or price metadata."""
    SharedQuantumCache().store(
        smiles,
        head_type=head_type,
        mol_id=mol_id,
        props=props,
        d3d=d3d,
        molden_metadata=molden_metadata,
        signature=signature,
    )


def get_cache_path() -> str:
    return str(shared_quantum_cache_path())


def get_xtb_dir() -> str:
    return str(shared_quantum_xtb_dir())


def get_structures_dir() -> str:
    return str(shared_quantum_structures_dir())
