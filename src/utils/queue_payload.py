from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, model_validator

from src.schemas import DreamType, ReconcilerType, ResolvedConfiguration

# Queue mechanics, not task data: the deriver stores a per-work-unit transient
# failure count under this key so a retry budget survives work-unit reclaim.
# Every payload model below forbids extras, so anything that reads a raw
# QueueItem.payload must strip this key before validating. Lives here rather
# than in the deriver because both the writer (queue_manager) and the stripper
# (consumer) need it, and queue_manager imports consumer.
RETRY_ATTEMPTS_PAYLOAD_KEY = "_retry_attempts"


class BasePayload(BaseModel):
    """Base payload with common fields."""

    model_config = ConfigDict(extra="forbid")  # pyright: ignore[reportUnannotatedClassAttribute]


class RepresentationPayload(BasePayload):
    """Payload for representation tasks."""

    task_type: Literal["representation"] = "representation"
    session_name: str
    content: str
    observers: list[str]
    observed: str
    created_at: datetime
    configuration: ResolvedConfiguration


class RepresentationPayloads(BasePayload):
    """Payload for a batch of representation tasks."""

    payloads: list[RepresentationPayload]


class SummaryPayload(BasePayload):
    """Payload for summary tasks."""

    task_type: Literal["summary"] = "summary"
    session_name: str
    message_seq_in_session: int
    configuration: ResolvedConfiguration
    # Optional for backward compatibility with older queue items
    message_public_id: str | None = None


class WebhookPayload(BasePayload):
    """Payload for webhook delivery tasks."""

    task_type: Literal["webhook"] = "webhook"
    event_type: str
    data: dict[str, Any]


class DreamPayload(BasePayload):
    """Payload for dream tasks."""

    task_type: Literal["dream"] = "dream"
    dream_type: DreamType
    observer: str
    observed: str
    # The session whose configuration the dream runs under. With
    # session_scoped, also the only session its message search reads; without,
    # it reads every session its explicit conclusions came from. Scheduled
    # dreams take the newest session for configuration only; a dream requested
    # for a session stays in it. True by default, so a payload queued before
    # the field existed runs as it was queued.
    session_name: str | None = None
    session_scoped: bool = True
    # scheduling context captured at schedule time so the
    # eventual DreamRunEvent can attribute the cycle back to *why* it was
    # scheduled (which threshold tripped) and *what* governed when it fired
    # (idle delay vs. immediate vs. min-hours gate). Defaults preserve
    # backward compat for any in-flight payloads from older producers.
    trigger_reason: str | None = None
    delay_reason: str | None = None
    documents_since_last_dream_at_schedule: int | None = None
    document_threshold: int | None = None
    # card_refresh only: when True the existing peer card is NOT injected into
    # the specialist prompt and the card is rebuilt solely from observations
    # currently in the collection (used after removals, where the old card may
    # contain facts whose support was deleted).
    rebuild: bool = False


class ScopeBackfillPayload(BasePayload):
    """Payload for scope backfill tasks (session added to a scope, DEV-1999).

    workspace_name lives in the QueueItem's dedicated column, mirroring the
    other task payloads.
    """

    task_type: Literal["scope_backfill"] = "scope_backfill"
    scope_peer: str
    session_name: str


class ScopeRemovalPayload(BasePayload):
    """Payload for scope removal reconciliation tasks (session removed from a scope)."""

    task_type: Literal["scope_removal"] = "scope_removal"
    scope_peer: str
    session_name: str


class OrganizePayload(BasePayload):
    """Payload for organize tasks: refresh the suggestions about a workspace's imports.

    workspace_name lives in the QueueItem's dedicated column; there is nothing
    else to say: the organizer reads the workspace as it is when it runs.
    """

    task_type: Literal["organize"] = "organize"


class DeletionPayload(BasePayload):
    """Payload for deletion tasks."""

    task_type: Literal["deletion"] = "deletion"
    deletion_type: Literal["session", "observation", "workspace"]
    resource_id: str
    confined_to_session: bool = False
    """Set when a session-scoped key asked for a session delete. The delete then
    leaves conclusions stored outside the session alone, whatever has come to rest
    on it since the request was checked."""


class ReconcilerPayload(BasePayload):
    """Payload for reconciler tasks (vector sync, queue cleanup, self-healing)."""

    task_type: Literal["reconciler"] = "reconciler"
    reconciler_type: ReconcilerType
    backfill_name: str | None = None

    @model_validator(mode="after")
    def _backfill_name_matches_type(self) -> "ReconcilerPayload":
        if (self.reconciler_type == ReconcilerType.BACKFILL) != (
            self.backfill_name is not None
        ):
            raise ValueError("backfill_name is required exactly for backfill tasks")
        return self


def create_webhook_payload(
    event_type: str,
    data: dict[str, Any],
) -> dict[str, Any]:
    """Create a webhook payload."""
    return WebhookPayload(event_type=event_type, data=data).model_dump(
        mode="json", exclude_none=True
    )


def create_dream_payload(
    dream_type: DreamType,
    *,
    observer: str,
    observed: str,
    session_name: str | None = None,
    session_scoped: bool = True,
    trigger_reason: str | None = None,
    delay_reason: str | None = None,
    documents_since_last_dream_at_schedule: int | None = None,
    document_threshold: int | None = None,
    rebuild: bool = False,
) -> dict[str, Any]:
    """Create a dream payload.

    `session_scoped` is written only when False. A deriver worker still on a
    build without the field rejects an unknown key (`extra="forbid"`), so a
    payload that does not need it leaves it out and runs there too.
    """
    payload = DreamPayload(
        dream_type=dream_type,
        observer=observer,
        observed=observed,
        session_name=session_name,
        session_scoped=session_scoped,
        trigger_reason=trigger_reason,
        delay_reason=delay_reason,
        documents_since_last_dream_at_schedule=documents_since_last_dream_at_schedule,
        document_threshold=document_threshold,
        rebuild=rebuild,
    ).model_dump(mode="json", exclude_none=True)
    if payload["session_scoped"]:
        del payload["session_scoped"]
    return payload


def create_scope_task_payload(
    task_type: Literal["scope_backfill", "scope_removal"],
    *,
    scope_peer: str,
    session_name: str,
) -> dict[str, Any]:
    """Create a scope backfill / removal payload."""
    if task_type == "scope_backfill":
        return ScopeBackfillPayload(
            scope_peer=scope_peer, session_name=session_name
        ).model_dump(mode="json", exclude_none=True)
    return ScopeRemovalPayload(
        scope_peer=scope_peer, session_name=session_name
    ).model_dump(mode="json", exclude_none=True)


def create_organize_payload() -> dict[str, Any]:
    """Create an organize payload."""
    return OrganizePayload().model_dump(mode="json", exclude_none=True)


def create_deletion_payload(
    deletion_type: Literal["session", "observation", "workspace"],
    resource_id: str,
    confined_to_session: bool = False,
) -> dict[str, Any]:
    """Create a deletion payload."""
    payload = DeletionPayload(
        deletion_type=deletion_type,
        resource_id=resource_id,
        confined_to_session=confined_to_session,
    ).model_dump(mode="json", exclude_none=True)
    # Only a session key's delete carries the flag, so every other delete still
    # parses on a worker that predates it (payloads forbid unknown fields).
    if not confined_to_session:
        del payload["confined_to_session"]
    return payload


def create_payload(
    message: dict[str, Any],
    configuration: ResolvedConfiguration,
    task_type: Literal["representation", "summary"],
    message_seq_in_session: int | None = None,
    *,
    observers: list[str] | None = None,
    observed: str | None = None,
) -> dict[str, Any]:
    """
    Create a processed payload from a message for queue processing.

    Note: workspace_name and message_id are no longer included in the returned payload
    as they are now stored in dedicated columns on the queue table. The caller is
    responsible for extracting and passing these values separately.

    Args:
        message: The original message dictionary
        task_type: Type of task ('representation' or 'summary')
        message_seq_in_session: Required for summary tasks, must be None for representation
        observers: List of observer peer names (required for representation tasks)
        observed: Name of the observed peer (*always* the peer who sent the message) (required for representation tasks)


    Returns:
        Processed payload dictionary ready for queue processing (without workspace_name and message_id)

    Raises:
        ValueError: If the payload doesn't match the expected schema
    """
    workspace_name = message.get("workspace_name")
    session_name = message.get("session_name")
    message_id = message.get("message_id")

    if not isinstance(workspace_name, str):
        raise TypeError("Workspace name must be a string")

    if not isinstance(session_name, str):
        raise TypeError("Session name must be a string")

    if not isinstance(message_id, int):
        raise TypeError("Message ID must be an integer")

    # Create the appropriate payload type based on task_type
    try:
        if task_type == "representation":
            content = message.get("content")
            created_at = message.get("created_at")

            if not isinstance(content, str):
                raise TypeError("Message content must be a string")

            if not isinstance(created_at, datetime):
                raise TypeError("created_at must be a datetime object")

            if observers is None or len(observers) == 0:
                raise ValueError("observers is required for representation tasks")

            if observed is None:
                raise ValueError("observed is required for representation tasks")

            validated_payload = RepresentationPayload(
                content=content,
                session_name=session_name,
                created_at=created_at,
                observers=observers,
                observed=observed,
                configuration=configuration,
            )
        elif task_type == "summary":
            if message_seq_in_session is None:
                raise ValueError("message_seq_in_session is required for summary tasks")
            message_public_id = message.get("message_public_id")
            if message_public_id is not None and (
                not isinstance(message_public_id, str) or not message_public_id.strip()
            ):
                raise ValueError(
                    "message_public_id must be a non-empty string if provided"
                )

            validated_payload = SummaryPayload(
                session_name=session_name,
                message_seq_in_session=message_seq_in_session,
                configuration=configuration,
                message_public_id=message_public_id,
            )

        # Convert back to dict for compatibility with JSON serialization
        # mode='json' ensures datetime is converted to ISO string
        payload = validated_payload.model_dump(mode="json", exclude_none=True)

    except Exception as e:
        raise ValueError(f"Failed to create valid payload: {str(e)}") from e

    return payload
