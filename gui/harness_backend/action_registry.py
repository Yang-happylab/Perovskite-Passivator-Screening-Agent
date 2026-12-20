"""Minimal typed action registry and local execution-ticket boundary.

The external planner may describe one action, but only this local module can
normalize that proposal and issue an executable ticket.  Tickets contain no
model-provided command, module, path, environment variable, or confirmation
decision.  The first registry intentionally exposes only five read-only
actions.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Callable


ACTION_REGISTRY_SCHEMA = "pool_bo_action_registry_v1"
PLANNER_PROPOSAL_SCHEMA = "pool_bo_planner_proposal_v1"
EXECUTION_TICKET_SCHEMA = "pool_bo_execution_ticket_v1"
DEFAULT_TICKET_TTL_SECONDS = 600
PLANNER_PROPOSAL_FIELDS = frozenset(("action_id", "arguments", "reason"))
LOCAL_TICKET_SOURCES = frozenset(("api", "button"))

JsonScalar = str | int | float | bool | None


@dataclass(frozen=True)
class ArgumentRule:
    name: str
    required: bool = False
    apply_default: bool = False
    default: JsonScalar = None
    allowed_values: tuple[JsonScalar, ...] = ()
    error_code: str = "invalid_argument_value"
    error_message: str = "Argument value is outside the local action contract."


@dataclass(frozen=True)
class ActionSpec:
    action_id: str
    title: str
    policy_class: str
    argument_rules: tuple[ArgumentRule, ...]
    module: str
    argv: tuple[str, ...]
    timeout_seconds: int
    reason: str
    contract_version: str = "read_only_v1"

    @property
    def allowed_arguments(self) -> tuple[str, ...]:
        return tuple(rule.name for rule in self.argument_rules)


@dataclass(frozen=True)
class ActionValidation:
    accepted: bool
    code: str
    action_id: str | None
    title: str | None
    policy_class: str | None
    state_version: str
    normalized_arguments: tuple[tuple[str, JsonScalar], ...]
    message: str

    def arguments_dict(self) -> dict[str, JsonScalar]:
        return dict(self.normalized_arguments)


@dataclass(frozen=True)
class PlannerProposal:
    schema: str
    action_id: str
    arguments: tuple[tuple[str, JsonScalar], ...]
    reason: str

    def arguments_dict(self) -> dict[str, JsonScalar]:
        return dict(self.arguments)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "action_id": self.action_id,
            "arguments": self.arguments_dict(),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ExecutionTicket:
    schema: str
    ticket_id: str
    source: str
    action_id: str
    arguments: tuple[tuple[str, JsonScalar], ...]
    reason: str
    policy_class: str
    action_contract_version: str
    state_version: str
    proposal_sha256: str
    created_at: str
    expires_at: str

    def arguments_dict(self) -> dict[str, JsonScalar]:
        return dict(self.arguments)

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["arguments"] = self.arguments_dict()
        return value


ACTION_REGISTRY: dict[str, ActionSpec] = {
    "check_paths": ActionSpec(
        "check_paths",
        "Check portable project paths",
        "read_only",
        (),
        "pool_bo.scripts.check_paths",
        (),
        60,
        "Inspect project and external-resource path resolution without calculation.",
    ),
    "check_model_interfaces": ActionSpec(
        "check_model_interfaces",
        "Check model interfaces",
        "read_only",
        (),
        "pool_bo.scripts.check_model_interfaces",
        (),
        120,
        "Check current model contracts before a dependent workflow is considered.",
    ),
    "verify_shared_quantum_cache": ActionSpec(
        "verify_shared_quantum_cache",
        "Verify shared quantum cache",
        "read_only",
        (),
        "pool_bo.scripts.verify_shared_quantum_cache",
        (),
        180,
        "Inspect cache completion and tombstones without a repair or calculation.",
    ),
    "verify_stable_molecule_ids": ActionSpec(
        "verify_stable_molecule_ids",
        "Verify stable molecule identities",
        "read_only",
        (),
        "pool_bo.scripts.verify_stable_molecule_ids",
        (),
        300,
        "Inspect managed-list, cache, and artifact identity consistency without writes.",
    ),
    "run_pipeline": ActionSpec(
        "run_pipeline",
        "Preflight full-pool recommendation pipeline",
        "read_only",
        (
            ArgumentRule(
                "preflight_only",
                required=True,
                allowed_values=(True,),
                error_code="preflight_required",
                error_message="Only run_pipeline with preflight_only=true is enabled.",
            ),
            ArgumentRule(
                "model_dir",
                apply_default=True,
                default="latest",
                allowed_values=("latest",),
                error_code="invalid_model_selector",
                error_message="Only model_dir=latest is enabled for this read-only preflight.",
            ),
        ),
        "pool_bo.core.run_pipeline",
        ("--model-dir", "latest", "--preflight-only"),
        300,
        "Check current model and data compatibility before a formal full-pool run is considered.",
    ),
}


def _registry_payload() -> dict[str, Any]:
    return {
        "schema": ACTION_REGISTRY_SCHEMA,
        "actions": [asdict(ACTION_REGISTRY[key]) for key in sorted(ACTION_REGISTRY)],
    }


def action_registry_state_version() -> str:
    """Return a deterministic binding for the complete local action contract."""

    encoded = json.dumps(
        _registry_payload(), ensure_ascii=True, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _same_scalar(left: JsonScalar, right: JsonScalar) -> bool:
    return type(left) is type(right) and left == right


def _allowed_scalar(value: JsonScalar, allowed: tuple[JsonScalar, ...]) -> bool:
    return any(_same_scalar(value, candidate) for candidate in allowed)


def _validation(
    accepted: bool,
    code: str,
    action_id: str | None,
    spec: ActionSpec | None,
    normalized_arguments: tuple[tuple[str, JsonScalar], ...],
    message: str,
) -> ActionValidation:
    return ActionValidation(
        accepted=accepted,
        code=code,
        action_id=action_id,
        title=spec.title if spec is not None else None,
        policy_class=spec.policy_class if spec is not None else None,
        state_version=action_registry_state_version(),
        normalized_arguments=normalized_arguments,
        message=message,
    )


def validate_action_request(action_id: Any, arguments: Any) -> ActionValidation:
    """Validate and normalize one action without accepting any execution text."""

    if action_id is None:
        return _validation(
            False,
            "no_action",
            None,
            None,
            (),
            "The planner did not propose an executable action.",
        )
    if not isinstance(action_id, str) or not action_id.strip():
        return _validation(
            False,
            "invalid_action_id",
            None,
            None,
            (),
            "action_id must be a non-empty string or null.",
        )
    normalized_id = action_id.strip()
    spec = ACTION_REGISTRY.get(normalized_id)
    if spec is None:
        return _validation(
            False,
            "not_in_action_registry",
            normalized_id,
            None,
            (),
            "This action has no enabled local adapter.",
        )
    if not isinstance(arguments, dict):
        return _validation(
            False,
            "invalid_arguments",
            normalized_id,
            spec,
            (),
            "arguments must be an object.",
        )
    unknown = sorted(set(arguments) - set(spec.allowed_arguments))
    if unknown:
        return _validation(
            False,
            "unknown_argument",
            normalized_id,
            spec,
            (),
            "Unknown arguments are not permitted: " + ", ".join(unknown),
        )

    normalized: dict[str, JsonScalar] = {}
    for rule in spec.argument_rules:
        if rule.name not in arguments:
            if rule.required:
                return _validation(
                    False,
                    rule.error_code,
                    normalized_id,
                    spec,
                    (),
                    rule.error_message,
                )
            if rule.apply_default:
                normalized[rule.name] = rule.default
            continue
        value = arguments[rule.name]
        if isinstance(value, (dict, list, tuple, set)):
            return _validation(
                False,
                rule.error_code,
                normalized_id,
                spec,
                (),
                rule.error_message,
            )
        if rule.allowed_values and not _allowed_scalar(value, rule.allowed_values):
            return _validation(
                False,
                rule.error_code,
                normalized_id,
                spec,
                (),
                rule.error_message,
            )
        normalized[rule.name] = value

    normalized_items = tuple(sorted(normalized.items()))
    return _validation(
        True,
        "action_validated",
        normalized_id,
        spec,
        normalized_items,
        spec.reason,
    )


def _ticket_decision(
    accepted: bool,
    code: str,
    action_id: str | None,
    spec: ActionSpec | None,
    message: str,
    *,
    state_version: str | None = None,
) -> ActionValidation:
    value = _validation(accepted, code, action_id, spec, (), message)
    if state_version is None or state_version == value.state_version:
        return value
    return ActionValidation(
        accepted=value.accepted,
        code=value.code,
        action_id=value.action_id,
        title=value.title,
        policy_class=value.policy_class,
        state_version=state_version,
        normalized_arguments=value.normalized_arguments,
        message=value.message,
    )


def _proposal_digest(action_id: str, arguments: dict[str, JsonScalar], reason: str) -> str:
    payload = {
        "schema": PLANNER_PROPOSAL_SCHEMA,
        "action_id": action_id,
        "arguments": arguments,
        "reason": reason,
    }
    encoded = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def issue_execution_ticket(
    proposed: Any,
    *,
    source: str,
    now: datetime | None = None,
    ttl_seconds: int = DEFAULT_TICKET_TTL_SECONDS,
    ticket_id_factory: Callable[[], str] | None = None,
) -> tuple[ActionValidation, ExecutionTicket | None]:
    """Strictly parse a planner proposal and issue one local short-lived ticket."""

    state_version = action_registry_state_version()
    if source not in LOCAL_TICKET_SOURCES:
        return (
            _ticket_decision(
                False,
                "invalid_ticket_source",
                None,
                None,
                "Ticket source must be assigned locally as api or button.",
            ),
            None,
        )
    if not isinstance(proposed, dict):
        return (
            _ticket_decision(False, "invalid_proposal", None, None, "Proposal must be an object."),
            None,
        )
    unknown_fields = sorted(set(proposed) - PLANNER_PROPOSAL_FIELDS)
    if unknown_fields:
        return (
            _ticket_decision(
                False,
                "unknown_proposal_field",
                proposed.get("action_id") if isinstance(proposed.get("action_id"), str) else None,
                None,
                "Unknown proposal fields are not permitted: " + ", ".join(unknown_fields),
            ),
            None,
        )
    missing_fields = sorted(PLANNER_PROPOSAL_FIELDS - set(proposed))
    if missing_fields:
        return (
            _ticket_decision(
                False,
                "missing_proposal_field",
                proposed.get("action_id") if isinstance(proposed.get("action_id"), str) else None,
                None,
                "Required proposal fields are missing: " + ", ".join(missing_fields),
            ),
            None,
        )
    reason = proposed.get("reason")
    if proposed.get("action_id") is None and isinstance(reason, str) and len(reason.strip()) <= 500:
        if not isinstance(proposed.get("arguments"), dict) or proposed["arguments"]:
            return (
                _ticket_decision(False, "invalid_arguments", None, None,
                                 "A no-action proposal requires empty arguments."),
                None,
            )
        return validate_action_request(None, {}), None
    if not isinstance(reason, str) or not reason.strip() or len(reason.strip()) > 500:
        return (
            _ticket_decision(
                False,
                "invalid_reason",
                proposed.get("action_id") if isinstance(proposed.get("action_id"), str) else None,
                None,
                "reason must be a non-empty string of at most 500 characters.",
            ),
            None,
        )
    action_validation = validate_action_request(proposed.get("action_id"), proposed.get("arguments"))
    if not action_validation.accepted:
        return action_validation, None
    if ttl_seconds < 1 or ttl_seconds > 3600:
        return (
            _ticket_decision(
                False,
                "invalid_ticket_ttl",
                action_validation.action_id,
                ACTION_REGISTRY.get(action_validation.action_id or ""),
                "Ticket lifetime must be between 1 and 3600 seconds.",
            ),
            None,
        )

    action_id = action_validation.action_id or ""
    spec = ACTION_REGISTRY[action_id]
    normalized_arguments = action_validation.arguments_dict()
    proposal = PlannerProposal(
        schema=PLANNER_PROPOSAL_SCHEMA,
        action_id=action_id,
        arguments=action_validation.normalized_arguments,
        reason=reason.strip(),
    )
    issued_at = (now or datetime.now(UTC)).astimezone(UTC)
    ticket_id = (ticket_id_factory or (lambda: str(uuid.uuid4())))()
    try:
        uuid.UUID(ticket_id)
    except (ValueError, AttributeError, TypeError):
        return (
            _ticket_decision(
                False,
                "invalid_ticket_id",
                action_id,
                spec,
                "The local ticket identifier is invalid.",
            ),
            None,
        )
    ticket = ExecutionTicket(
        schema=EXECUTION_TICKET_SCHEMA,
        ticket_id=ticket_id,
        source=source,
        action_id=action_id,
        arguments=proposal.arguments,
        reason=proposal.reason,
        policy_class=spec.policy_class,
        action_contract_version=spec.contract_version,
        state_version=state_version,
        proposal_sha256=_proposal_digest(action_id, normalized_arguments, proposal.reason),
        created_at=issued_at.isoformat(timespec="seconds"),
        expires_at=(issued_at + timedelta(seconds=ttl_seconds)).isoformat(timespec="seconds"),
    )
    return action_validation, ticket


def _parse_ticket_time(value: str) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(UTC)


def validate_execution_ticket(
    ticket: Any,
    *,
    now: datetime | None = None,
    current_state_version: str | None = None,
) -> ActionValidation:
    """Revalidate a local ticket immediately before resolving an argv template."""

    live_state = current_state_version or action_registry_state_version()
    if not isinstance(ticket, ExecutionTicket):
        return _ticket_decision(
            False,
            "invalid_ticket",
            None,
            None,
            "The Gateway accepts only a locally issued ExecutionTicket.",
            state_version=live_state,
        )
    spec = ACTION_REGISTRY.get(ticket.action_id)
    if ticket.schema != EXECUTION_TICKET_SCHEMA:
        return _ticket_decision(
            False, "invalid_ticket_schema", ticket.action_id, spec, "Execution ticket schema is invalid.", state_version=live_state
        )
    if ticket.source not in LOCAL_TICKET_SOURCES:
        return _ticket_decision(
            False, "invalid_ticket_source", ticket.action_id, spec, "Execution ticket source is invalid.", state_version=live_state
        )
    try:
        uuid.UUID(ticket.ticket_id)
    except (ValueError, AttributeError, TypeError):
        return _ticket_decision(
            False, "invalid_ticket_id", ticket.action_id, spec, "Execution ticket identifier is invalid.", state_version=live_state
        )
    if ticket.state_version != live_state:
        return _ticket_decision(
            False,
            "stale_ticket",
            ticket.action_id,
            spec,
            "The local action contract changed after this ticket was issued.",
            state_version=live_state,
        )
    if spec is None:
        return _ticket_decision(
            False, "not_in_action_registry", ticket.action_id, None, "This action no longer has an enabled local adapter.", state_version=live_state
        )
    if ticket.policy_class != spec.policy_class or ticket.action_contract_version != spec.contract_version:
        return _ticket_decision(
            False,
            "ticket_contract_mismatch",
            ticket.action_id,
            spec,
            "Execution ticket policy or adapter contract no longer matches the registry.",
            state_version=live_state,
        )
    created_at = _parse_ticket_time(ticket.created_at)
    expires_at = _parse_ticket_time(ticket.expires_at)
    current_time = (now or datetime.now(UTC)).astimezone(UTC)
    if created_at is None or expires_at is None or expires_at <= created_at:
        return _ticket_decision(
            False, "invalid_ticket_time", ticket.action_id, spec, "Execution ticket timestamps are invalid.", state_version=live_state
        )
    if current_time >= expires_at:
        return _ticket_decision(
            False, "ticket_expired", ticket.action_id, spec, "Execution ticket expired; request a fresh local ticket.", state_version=live_state
        )
    action_validation = validate_action_request(ticket.action_id, ticket.arguments_dict())
    if not action_validation.accepted:
        return _ticket_decision(
            False,
            "ticket_arguments_invalid",
            ticket.action_id,
            spec,
            action_validation.message,
            state_version=live_state,
        )
    if action_validation.normalized_arguments != ticket.arguments:
        return _ticket_decision(
            False,
            "ticket_arguments_not_normalized",
            ticket.action_id,
            spec,
            "Execution ticket arguments are not in canonical local form.",
            state_version=live_state,
        )
    expected_digest = _proposal_digest(ticket.action_id, ticket.arguments_dict(), ticket.reason)
    if ticket.proposal_sha256 != expected_digest:
        return _ticket_decision(
            False,
            "ticket_digest_mismatch",
            ticket.action_id,
            spec,
            "Execution ticket content changed after local issuance.",
            state_version=live_state,
        )
    return ActionValidation(
        accepted=True,
        code="ticket_validated",
        action_id=ticket.action_id,
        title=spec.title,
        policy_class=spec.policy_class,
        state_version=live_state,
        normalized_arguments=ticket.arguments,
        message=spec.reason,
    )
