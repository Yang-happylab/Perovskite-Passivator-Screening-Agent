"""Source-independent calculation service for the shared raw quantum cache.

Candidate lists provide only ``canonical_smiles``, ``head_type`` and optional
``mol_id``.  This service owns identity validation, cache policy, failure
tombstones, raw calculation persistence, and result accounting.  It has no
knowledge of virtual, commercial, supplier, price, or recommendation fields.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

from ..quantum.property_quality import (
    QuantumPropertyValidationError,
    quantum_property_issue,
)
from .molecule_identity import canonical_identity_smiles, molecule_id
from .quantum_cache import SharedQuantumCache


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class QuantumCandidate:
    """A source-free request for one +1 molecular quantum calculation."""

    canonical_smiles: str
    head_type: int
    mol_id: str | None = None

    def normalized(self) -> "QuantumCandidate":
        canonical = canonical_identity_smiles(self.canonical_smiles)
        expected_id = molecule_id(canonical)
        if self.mol_id is not None and str(self.mol_id) != expected_id:
            raise ValueError(f"mol_id does not match canonical_smiles: {self.mol_id} != {expected_id}")
        if int(self.head_type) not in (1, 2, 3, 4):
            raise ValueError(f"Unsupported head_type for quantum calculation: {self.head_type}")
        return QuantumCandidate(canonical, int(self.head_type), expected_id)


@dataclass
class QuantumCalculationStats:
    requested: int = 0
    unique: int = 0
    processed: int = 0
    cached: int = 0
    tombstoned: int = 0
    computed: int = 0
    failed: int = 0
    stored: int = 0
    excluded: int = 0

    @property
    def new_results(self) -> int:
        return self.computed


Calculator = Callable[..., tuple[dict, dict]]


@dataclass(frozen=True)
class QuantumCalculationPlan:
    """Read-only cache baseline for one normalized candidate list."""

    requested: int
    unique: int
    valid_cached: int
    tombstoned: int
    to_calculate: int
    excluded: int = 0


class SharedQuantumCalculationService:
    """Execute one uniform raw-quantum policy for every candidate list."""

    def __init__(self, cache: SharedQuantumCache | None = None):
        self.cache = cache or SharedQuantumCache()

    def _cached_for_reuse(self, smiles: str) -> dict | None:
        entry = self.cache.lookup(smiles)
        props = entry.get("props") if entry is not None else None
        if isinstance(props, dict) and quantum_property_issue(props) is not None:
            return None
        return entry

    @staticmethod
    def normalize_candidates(rows: Iterable[Mapping | QuantumCandidate], *, issues=None) -> list[QuantumCandidate]:
        """Validate identities before deduplication. Reject conflicting groups as a unit."""
        unique: dict[str, QuantumCandidate] = {}
        indices = {}
        conflicts = set()

        def reject(i, reason):
            if issues is None:
                raise ValueError(reason)
            issues.append((i, reason))
            logger.warning("Quantum request %d excluded: %s", i, reason)

        for i, row in enumerate(rows, 1):
            try:
                candidate = row if isinstance(row, QuantumCandidate) else QuantumCandidate(
                    canonical_smiles=str(row["canonical_smiles"]),
                    head_type=int(row["head_type"]),
                    mol_id=str(row["mol_id"]).strip() if row.get("mol_id") else None,
                )
                candidate = candidate.normalized()
            except (KeyError, ValueError, TypeError, RuntimeError, OverflowError) as exc:
                reject(i, str(exc))
                continue
            key = str(candidate.mol_id)
            indices.setdefault(key, []).append(i)
            if unique.setdefault(key, candidate) != candidate:
                conflicts.add(key)
        for key in sorted(conflicts):
            del unique[key]
            for i in indices[key]:
                reject(i, f"Conflicting calculation request for {key}")
        if not unique and issues:
            raise ValueError("No unambiguous quantum calculation requests")
        return list(unique.values())

    def plan(
        self,
        rows: Iterable[Mapping | QuantumCandidate],
        *,
        force: bool = False,
        retry_failed: bool = False,
    ) -> QuantumCalculationPlan:
        """Summarize cache state without changing the cache or running quantum work."""
        raw_rows = list(rows)
        issues = []
        candidates = self.normalize_candidates(raw_rows, issues=issues)
        valid_cached = 0
        tombstoned = 0
        to_calculate = 0
        for candidate in candidates:
            cached = self._cached_for_reuse(candidate.canonical_smiles)
            retry_tombstone = bool(
                retry_failed and cached is not None and cached.get("status") == "failed"
            )
            if cached is not None and not force and not retry_tombstone:
                if cached.get("status") == "failed":
                    tombstoned += 1
                else:
                    valid_cached += 1
            else:
                to_calculate += 1
        return QuantumCalculationPlan(
            requested=len(raw_rows),
            unique=len(candidates),
            valid_cached=valid_cached,
            tombstoned=tombstoned,
            to_calculate=to_calculate, excluded=len(issues),
        )

    def run_repair_calculation(
        self,
        *,
        canonical_smiles: str,
        head_type: int,
        mol_id: str | None,
        calculator: Calculator,
    ) -> tuple[QuantumCandidate, dict, dict, dict]:
        """Run one normalized repair request without persisting its result.

        Repair coordinates a multi-file transaction: after a verified Level-2
        result it may need to update a virtual identity, commercial provenance,
        and the shared cache together. It therefore owns the final commit,
        while this service remains the single source of identity validation and
        source-free calculator invocation for both library types.
        """
        candidate = QuantumCandidate(
            canonical_smiles=canonical_smiles,
            head_type=head_type,
            mol_id=mol_id,
        ).normalized()
        metadata: dict = {}
        props, d3d = calculator(
            candidate.canonical_smiles,
            candidate.head_type,
            str(candidate.mol_id),
            metadata_out=metadata,
        )
        return candidate, props, d3d, metadata

    def calculate(
        self,
        rows: Iterable[Mapping | QuantumCandidate],
        *,
        calculator: Calculator,
        force: bool = False,
        retry_failed: bool = False,
        limit: int = 0,
        progress_callback: Callable[[QuantumCalculationStats, QuantumCandidate], None] | None = None,
    ) -> QuantumCalculationStats:
        """Apply the shared cache policy and persist every raw result once.

        ``force`` is identity-scoped: it recomputes only supplied candidates and
        never clears results belonging to another list.
        """
        raw_rows = list(rows)
        issues = []
        candidates = self.normalize_candidates(raw_rows, issues=issues)
        stats = QuantumCalculationStats(requested=len(raw_rows), unique=len(candidates), excluded=len(issues))
        for candidate in candidates:
            if limit > 0 and stats.new_results >= limit:
                break
            cached = self._cached_for_reuse(candidate.canonical_smiles)
            retry_tombstone = bool(
                retry_failed and cached is not None and cached.get("status") == "failed"
            )
            if cached is not None and not force and not retry_tombstone:
                if cached.get("status") == "failed" and not retry_failed:
                    stats.tombstoned += 1
                else:
                    stats.cached += 1
            else:
                metadata: dict = {}
                try:
                    props, d3d = calculator(
                        candidate.canonical_smiles,
                        candidate.head_type,
                        str(candidate.mol_id),
                        metadata_out=metadata,
                    )
                except Exception as exc:
                    stats.failed += 1
                    logger.error("Shared quantum calculation failed for %s: %s", candidate.mol_id, exc)
                else:
                    if props and d3d:
                        try:
                            self.cache.store(
                                candidate.canonical_smiles,
                                head_type=candidate.head_type,
                                mol_id=candidate.mol_id,
                                props=props,
                                d3d=d3d,
                                molden_metadata=metadata,
                            )
                        except QuantumPropertyValidationError as exc:
                            stats.failed += 1
                            logger.error("%s", exc)
                        else:
                            stats.computed += 1
                            stats.stored += 1
                    elif isinstance(props, dict) and props.get("status") == "failed":
                        self.cache.store(
                            candidate.canonical_smiles,
                            head_type=candidate.head_type,
                            mol_id=candidate.mol_id,
                            props=props,
                            d3d={},
                            molden_metadata=metadata or None,
                        )
                        stats.tombstoned += 1
                        stats.stored += 1
                    else:
                        stats.failed += 1
            stats.processed += 1
            if progress_callback is not None:
                progress_callback(stats, candidate)
        return stats
