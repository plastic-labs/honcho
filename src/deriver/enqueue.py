import asyncio
import logging
from collections.abc import Awaitable, Callable
from itertools import batched
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, ValidationError
from sqlalchemy import exists, func, insert, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from src import crud, models, schemas
from src.config import settings
from src.crud.ingest_dry_run import end_dry_run, still_the_workspace
from src.crud.peer_card import AUTOMATIC_REBUILD_REASONS, CARD_CLEARED_BY_DELETION
from src.crud.write_receipt import stage_write_receipt
from src.dependencies import service_db, tracked_db
from src.dreamer.dream_scheduler import get_dream_scheduler
from src.exceptions import ValidationException
from src.models import QueueItem
from src.schemas import MessageConfiguration, ResolvedConfiguration
from src.utils.config_helpers import get_configuration
from src.utils.queue_payload import (
    create_deletion_payload,
    create_dream_payload,
    create_organize_payload,
    create_payload,
    create_scope_task_payload,
)
from src.utils.retryable_errors import is_retryable_error
from src.utils.work_unit import (
    construct_work_unit_key,
    tenant_id_for_work_unit_key,
)

logger = logging.getLogger(__name__)

_ConfigT = TypeVar("_ConfigT", bound=BaseModel)

# Caps the queue writes one process runs at once, so a burst of enqueues
# cannot take every pooled DB connection from request handlers.
_ENQUEUE_DB_SLOTS = asyncio.Semaphore(
    max(1, (settings.DB.POOL_SIZE + settings.DB.MAX_OVERFLOW) // 4)
)


T = TypeVar("T")


class _WorkspaceReplaced(Exception):
    """The workspace was deleted and created again since its dry run was ended."""


async def enqueue(payload: list[dict[str, Any]], *, tenant_id: str | None) -> None:
    """
    Add one session's messages to the deriver queue, in a transaction of its own.

    For messages that are already committed. Failures are logged, not raised.
    The message routes don't use this: they stage the queue rows with
    ``stage_enqueue`` in the transaction that inserts the messages.

    Args:
        payload: List of message payload dictionaries
        tenant_id: The tenant the messages belong to, captured by the caller
            while its request was still bound to it; None when MULTI_TENANT
            is off
    """
    await cancel_dreams_for_activity(payload, tenant_id=tenant_id)

    # region ai
    # Per-tenant work: the payload is a single session's messages (one workspace +
    # session, below), so the session/workspace/peer resolution in handle_session
    # must be RLS-scoped to the caller's tenant, not run on the cross-tenant service
    # session. The tenant arrives as an argument rather than from the ambient
    # tenant_context, since a caller outside the request may run after its
    # binding is gone. The queue table has no RLS, so the insert is fine on this
    # session too.
    # endregion
    async with (
        _ENQUEUE_DB_SLOTS,
        tracked_db("message_enqueue", tenant_id=tenant_id) as db_session,
    ):
        try:
            workspace_name = payload[0].get("workspace_name") if payload else None
            # A message written through the regular routes ends an auto
            # workspace's dry run, before its memory work is queued.
            workspace_id: str | None = None
            if workspace_name:
                workspace_id = await end_dry_run(db_session, workspace_name)
                if workspace_id is None:
                    # Deleted since the messages were written: they went with it.
                    return

            async def stage() -> None:
                if (
                    workspace_name
                    and workspace_id is not None
                    and not await still_the_workspace(
                        db_session, workspace_name, workspace_id
                    )
                ):
                    # Deleted and created again since: these messages went with it.
                    raise _WorkspaceReplaced
                await stage_enqueue(db_session, payload)

            try:
                await commit_with_retry(db_session, stage)
            except _WorkspaceReplaced:
                await db_session.rollback()
                logger.info(
                    "Not queuing messages for %s: the workspace was replaced",
                    workspace_name,
                )
        except Exception as e:
            # Reached only after commit_with_retry has exhausted its
            # transient-error retries; enqueue stays fire-and-forget by
            # contract, so the failure surfaces here rather than to a caller.
            logger.exception("Failed to enqueue message(s)!")
            if settings.SENTRY.ENABLED:
                import sentry_sdk

                sentry_sdk.capture_exception(e)


async def stage_enqueue(
    db_session: AsyncSession,
    payload: list[dict[str, Any]],
    *,
    session: models.Session | None = None,
) -> str | None:
    """Insert the queue rows for one session's messages in the caller's transaction.

    Also inserts the write receipt that tracks their work (crud.write_receipt),
    before the queue rows. Does not commit. A caller whose transaction created
    the session passes it as ``session``: looking it up would cache the
    uncommitted row, and the cached copy would outlive a rollback.

    Returns:
        The receipt id, or None for an empty payload.

    Raises:
        ValidationException: If the payload names no session or workspace
        ResourceNotFoundException: If the session doesn't exist or is inactive
    """
    if not payload:
        return None
    workspace_name = payload[0]["workspace_name"]
    session_name = payload[0]["session_name"]
    if session_name is None or workspace_name is None:
        raise ValidationException("Session and workspace are required")
    if session is None:
        session = await crud.get_session(db_session, session_name, workspace_name)

    queue_records = await handle_session(
        db_session, payload, workspace_name, session_name, session=session
    )
    receipt_id = await stage_write_receipt(
        db_session,
        workspace_name=workspace_name,
        session_id=session.id,
        queue_records=queue_records,
    )
    await insert_queue_records_in_transaction(db_session, queue_records)
    return receipt_id


async def cancel_dreams_for_activity(
    payload: list[dict[str, Any]], *, tenant_id: str | None
) -> None:
    """Cancel pending dreams about the peers who just wrote. Run after the commit."""
    # This cancels dreams for all collections where observed=peer_name, which covers
    # both self-observation and peer-to-peer observation cases.
    dream_scheduler = get_dream_scheduler()
    if not dream_scheduler or not payload:
        return
    cancelled_dreams: set[str] = set()
    for message in payload:
        workspace_name = message.get("workspace_name")
        peer_name = message.get("peer_name")
        if workspace_name and peer_name:
            cancelled = await dream_scheduler.cancel_dreams_for_observed(
                workspace_name, peer_name, tenant_id=tenant_id
            )
            cancelled_dreams.update(cancelled)

    if cancelled_dreams:
        logger.info(
            f"Cancelled {len(cancelled_dreams)} pending dreams due to new activity"
        )


async def commit_with_retry(
    db_session: AsyncSession,
    stage: Callable[[], Awaitable[T]],
    *,
    retryable: Callable[[BaseException], bool] = is_retryable_error,
) -> T:
    """Run ``stage`` and commit, rerunning the whole transaction on a transient failure.

    Returns what the successful ``stage`` returned.
    """
    # region ai
    # The bounded retry covers transient failures (deadlock, serialization,
    # lost connection): without it, a deadlock-victim enqueue is swallowed by
    # the caller's catch-all and the batch is silently never derived. A retry
    # rolls back and reruns every write ``stage`` makes, so ``stage`` must hold
    # the transaction's writes, not just the last one.
    # endregion
    last_attempt = 2
    for attempt in range(last_attempt + 1):
        try:
            result = await stage()
            await db_session.commit()
            return result
        except Exception as exc:
            await db_session.rollback()
            if attempt == last_attempt or not retryable(exc):
                raise
            await asyncio.sleep(0.1 * (attempt + 1))
    raise AssertionError("unreachable")


async def _insert_queue_records(
    db_session: AsyncSession, queue_records: list[dict[str, Any]]
) -> None:
    """Insert a stamped, key-sorted batch of queue records in the caller's transaction."""
    # region ai
    # Sorted by work_unit_key so the insert trigger's batch upserts acquire
    # row locks in canonical key order — the same order the claim's lock step
    # and the statement-trigger recomputes use — making trigger-vs-claim
    # deadlock by lock-order inversion impossible.
    # endregion
    records = sorted(
        _stamp_tenant_id(queue_records), key=lambda record: record["work_unit_key"]
    )
    # Sets no lock_timeout of its own. In ``enqueue`` the message is already
    # committed, so giving up would lose its derivation. In the message routes
    # the transaction's lock_timeout applies, and giving up fails the whole write.
    await db_session.execute(insert(QueueItem).returning(QueueItem), records)


async def insert_queue_records_in_transaction(
    db_session: AsyncSession, queue_records: list[dict[str, Any]]
) -> None:
    """Insert a batch of queue records in the caller's transaction.

    For a caller outside this module that commits the queue work together with
    other writes and retries the whole transaction itself (the ingest enqueuer).
    """
    if queue_records:
        await _insert_queue_records(db_session, queue_records)


def _stamp_tenant_id(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Set each queue record's tenant_id from its work_unit_key's tenant prefix."""
    # region ai
    # queue.tenant_id is the fair-scheduling column the claim path partitions on;
    # deriving it from the already-namespaced key keeps the column and the key
    # prefix identical by construction at every insert site. Flag-off keys (and
    # the tenant-less reconciler) have no prefix, so the column stays NULL — the
    # tenant-less lane.
    # endregion
    for record in records:
        record["tenant_id"] = tenant_id_for_work_unit_key(record["work_unit_key"])
        if settings.MULTI_TENANT and record["tenant_id"] is None:
            # region ai
            # Looks unreachable and is deliberately defensive: tenant-scoped
            # types raise at key construction before reaching here, so this
            # guards the invariant only against a future record builder that
            # skips construct_work_unit_key.
            # endregion
            raise ValueError(
                f"queue record for task_type {record['task_type']!r} carries "
                + "no tenant under MULTI_TENANT"
            )
    return records


async def handle_session(
    db_session: AsyncSession,
    payload: list[dict[str, Any]],
    workspace_name: str,
    session_name: str,
    *,
    session: models.Session | None = None,
) -> list[dict[str, Any]]:
    """
    Handle enqueueing for normal session cases, creating appropriate queue items based on configurations.

    Args:
        db_session: The database session
        payload: List of message payloads
        workspace_name: Name of the workspace
        session_name: Name of the session
        session: The session, when the caller's transaction already has it;
            otherwise it is looked up

    Returns:
        List of queue records to insert
    """
    if session is None:
        session = await crud.get_session(db_session, session_name, workspace_name)

    # Fetch workspace for configuration resolution. Read from the database: the
    # caller's transaction may have created it, and a cached copy of an
    # uncommitted row would outlive a rollback.
    workspace = await crud.get_workspace_uncached(db_session, workspace_name)

    # Resolve summary configuration with hierarchical fallback
    session_level_configuration = get_configuration(None, session, workspace)

    peers_with_configuration = await get_peers_with_configuration(
        db_session, workspace_name, session_name
    )

    queue_records: list[dict[str, Any]] = []

    for message in payload:
        message_config: MessageConfiguration | None = message.get("configuration")
        if message_config is not None:
            message_level_configuration = get_configuration(
                message_config, session, workspace
            )
        else:
            message_level_configuration = session_level_configuration
        queue_records.extend(
            await generate_queue_records(
                db_session,
                message,
                peers_with_configuration,
                session.id,
                message_level_configuration,
            )
        )
    return queue_records


async def get_peers_with_configuration(
    db_session: AsyncSession, workspace_name: str, session_name: str
) -> dict[str, list[dict[str, Any]]]:
    """
    Retrieve peers with their configurations for a given session.

    Args:
        db_session: The database session
        workspace_name: Name of the workspace
        session_name: Name of the session

    Returns:
        Dictionary mapping peer names to their configurations
    """
    configuration_query = await crud.get_session_peer_configuration(
        workspace_name=workspace_name, session_name=session_name
    )
    peers_with_configuration_result = await db_session.execute(configuration_query)
    peers_with_configuration_list = peers_with_configuration_result.all()
    return {
        row.peer_name: [
            row.peer_configuration,
            row.session_peer_configuration,
            row.is_active,
        ]
        for row in peers_with_configuration_list
    }


def create_representation_record(
    message: dict[str, Any],
    conf: ResolvedConfiguration,
    session_id: str | None = None,
    *,
    observers: list[str],
    observed: str,
) -> dict[str, Any]:
    """
    Create a queue record for representation task.

    Args:
        message: The message payload
        conf: Resolved configuration for this particular message
        session_id: Optional session ID
        observers: List of observer peer names
        observed: Name of the sender

    Returns:
        Queue record dictionary with workspace_name and message_id as separate fields
    """
    workspace_name = message.get("workspace_name")
    message_id = message.get("message_id")

    if not isinstance(workspace_name, str):
        raise TypeError("workspace_name is required and must be a string")
    if not isinstance(message_id, int):
        raise TypeError("message_id is required and must be an integer")

    processed_payload: dict[str, Any] = create_payload(
        message=message,
        configuration=conf,
        task_type="representation",
        observers=observers,
        observed=observed,
    )
    return {
        "work_unit_key": construct_work_unit_key(workspace_name, processed_payload),
        "payload": processed_payload,
        "session_id": session_id,
        "task_type": "representation",
        "workspace_name": workspace_name,
        "message_id": message_id,
    }


def create_summary_record(
    message: dict[str, Any],
    configuration: ResolvedConfiguration,
    session_id: str,
    message_seq_in_session: int,
) -> dict[str, Any]:
    """
    Create a queue record for summary task.

    Args:
        message: The message payload
        session_id: Session ID
        message_seq_in_session: The sequence number of the message in the session

    Returns:
        Queue record dictionary with workspace_name and message_id as separate fields
    """
    workspace_name = message.get("workspace_name")
    message_id = message.get("message_id")

    if not isinstance(workspace_name, str):
        raise ValueError("workspace_name is required and must be a string")
    if not isinstance(message_id, int):
        raise ValueError("message_id is required and must be an integer")

    processed_payload = create_payload(
        message=message,
        configuration=configuration,
        task_type="summary",
        message_seq_in_session=message_seq_in_session,
    )
    return {
        "work_unit_key": construct_work_unit_key(workspace_name, processed_payload),
        "payload": processed_payload,
        "session_id": session_id,
        "task_type": "summary",
        "workspace_name": workspace_name,
        "message_id": message_id,
    }


def _parse_config_leniently(
    model: type[_ConfigT], raw: Any, observed: str
) -> _ConfigT | None:
    """Parse a stored free-form configuration, treating a malformed one as unset.

    Peer and session-peer configuration are stored as arbitrary JSON, so a row can
    hold a value the schema rejects. This runs inside the message write
    transaction, where raising would fail every write by that peer; fall back to
    the default (observe) and log instead.
    """
    try:
        return model(**raw)
    except (ValidationError, TypeError):
        logger.warning(
            "Ignoring malformed stored configuration for peer %s; using defaults",
            observed,
        )
        return None


def get_effective_observe_me(
    observed: str, peers_with_configuration: dict[str, list[dict[str, Any]]]
) -> bool:
    """
    Determine the effective observe_me setting for a sender, considering session and peer configurations.

    Args:
        observed: Name of the sender
        peers_with_configuration: Dictionary of peer configurations

    Returns:
        True if observe_me is enabled, False otherwise
    """
    # If the sender is not in peers_with_configuration, they left after sending a message.
    # We'll use the default behavior of observing the sender by instantiating the default
    # peer-level and session-level configs.
    configuration: list[Any] = peers_with_configuration.get(observed, [{}, {}])
    sender_session_peer_config = (
        _parse_config_leniently(schemas.SessionPeerConfig, configuration[1], observed)
        if configuration[1]
        else None
    )
    sender_peer_config = (
        _parse_config_leniently(schemas.PeerConfig, configuration[0], observed)
        if configuration[0]
        else None
    ) or schemas.PeerConfig()

    # Session peer config takes precedence if it exists and has observe_me set
    if sender_session_peer_config and sender_session_peer_config.observe_me is not None:
        return sender_session_peer_config.observe_me

    # Otherwise use peer config
    return (
        sender_peer_config.observe_me
        if sender_peer_config.observe_me is not None
        else True
    )


async def generate_queue_records(
    db_session: AsyncSession,
    message: dict[str, Any],
    peers_with_configuration: dict[str, list[dict[str, Any]]],
    session_id: str,
    conf: ResolvedConfiguration,
) -> list[dict[str, Any]]:
    """
    Process a single message and generate queue records based on configurations.

    Args:
        db_session: The database session
        message: The message payload
        peers_with_configuration: Dictionary of peer configurations
        session_id: Session ID
        configuration: Resolved configuration for this particular message

    Returns:
        List of queue records for this message
    """
    observed = message["peer_name"]
    message_id: int = message["message_id"]

    # Prefer the sequence captured during message creation; fallback only if missing
    message_seq_in_session = int(message.get("seq_in_session") or 0)
    if message_seq_in_session <= 0:
        message_seq_in_session = await crud.get_message_seq_in_session(
            db_session,
            workspace_name=message["workspace_name"],
            session_name=message["session_name"],
            message_id=message_id,
        )

    records: list[dict[str, Any]] = []

    if conf.summary.enabled and (
        message_seq_in_session % conf.summary.messages_per_short_summary == 0
        or message_seq_in_session % conf.summary.messages_per_long_summary == 0
    ):
        records.append(
            create_summary_record(
                message,
                configuration=conf,
                session_id=session_id,
                message_seq_in_session=message_seq_in_session,
            )
        )

    # Check if the sender should be observed based on peer configuration
    should_observe = get_effective_observe_me(observed, peers_with_configuration)

    if not conf.reasoning.enabled:
        return records

    # Collect all observers into a single list
    observers: list[str] = []

    if should_observe:
        # Self-observation: the sender observes themselves
        observers.append(observed)

        # Other peers who want to observe
        for peer_name, peer_conf in peers_with_configuration.items():
            if peer_name == observed:
                continue

            # If the observer peer has left the session, skip them
            if not peer_conf[2]:
                continue

            session_peer_config = (
                schemas.SessionPeerConfig(**peer_conf[1]) if peer_conf[1] else None
            )

            if session_peer_config is None or not session_peer_config.observe_others:
                continue

            observers.append(peer_name)

    # Create a single record with all observers (if any)
    if observers:
        records.append(
            create_representation_record(
                message,
                conf,
                observed=observed,
                observers=observers,
                session_id=session_id,
            )
        )

    logger.debug(
        "message %s from %s created %s queue items with %s observers",
        message_id,
        observed,
        len(records),
        len(observers),
    )

    return records


def create_dream_record(
    workspace_name: str,
    *,
    observer: str,
    observed: str,
    dream_type: schemas.DreamType,
    session_name: str | None = None,
    session_scoped: bool = True,
    trigger_reason: str | None = None,
    delay_reason: str | None = None,
    documents_since_last_dream_at_schedule: int | None = None,
    document_threshold: int | None = None,
    rebuild: bool = False,
) -> dict[str, Any]:
    """
    Create a queue record for a dream task.

    Args:
        workspace_name: Name of the workspace
        observer: Name of the observer peer
        observed: Name of the observed peer
        dream_type: Type of dream to execute
        session_name: The session whose configuration the dream runs under
        session_scoped: Whether message search stays in `session_name`
        trigger_reason: what tripped the schedule
        delay_reason: what governed when it fires
        documents_since_last_dream_at_schedule: count snapshot at schedule time
        document_threshold: DOCUMENT_THRESHOLD snapshot at schedule time
        rebuild: card_refresh only — rebuild the card without the prior card

    Returns:
        Queue record dictionary with workspace_name and other fields
    """
    dream_payload = create_dream_payload(
        dream_type,
        observer=observer,
        observed=observed,
        session_name=session_name,
        session_scoped=session_scoped,
        trigger_reason=trigger_reason,
        delay_reason=delay_reason,
        documents_since_last_dream_at_schedule=documents_since_last_dream_at_schedule,
        document_threshold=document_threshold,
        rebuild=rebuild,
    )

    return {
        "work_unit_key": construct_work_unit_key(workspace_name, dream_payload),
        "payload": dream_payload,
        "session_id": None,
        "task_type": "dream",
        "workspace_name": workspace_name,
        "message_id": None,
    }


# Rows per INSERT, well under Postgres's parameter limit.
_CARD_REBUILD_BATCH = 1000


async def insert_card_rebuilds(
    db_session: AsyncSession,
    workspace_name: str,
    pairs: list[tuple[str, str]],
    *,
    trigger_reason: str = CARD_CLEARED_BY_DELETION,
) -> None:
    """Queue a rebuild of each (observer, observed) card, in the caller's transaction.

    Skips a card that already has a `card_refresh` queued or running; once that is
    processed, `crud.requeue_card_rebuild` queues the rebuild if it is still needed.
    """
    records = [
        create_dream_record(
            workspace_name,
            observer=observer,
            observed=observed,
            dream_type=schemas.DreamType.CARD_REFRESH,
            trigger_reason=trigger_reason,
            rebuild=True,
        )
        for observer, observed in pairs
    ]
    # The key order `_insert_queue_records` inserts in, for the same reason.
    records = sorted(
        _stamp_tenant_id(records), key=lambda record: record["work_unit_key"]
    )
    for batch in batched(records, _CARD_REBUILD_BATCH, strict=False):
        await db_session.execute(
            pg_insert(QueueItem)
            .values(list(batch))
            .on_conflict_do_nothing(
                index_elements=[QueueItem.work_unit_key],
                # The predicate of `uq_queue_dream_pending_work_unit_key`.
                index_where=text("task_type = 'dream' AND processed = false"),
            )
        )


async def enqueue_dream(
    workspace_name: str,
    observer: str,
    observed: str,
    dream_type: schemas.DreamType,
    session_name: str | None = None,
    session_scoped: bool = True,
    trigger_reason: str | None = None,
    delay_reason: str | None = None,
    documents_since_last_dream_at_schedule: int | None = None,
    document_threshold: int | None = None,
    rebuild: bool = False,
    expected_workspace_id: str | None = None,
) -> None:
    """
    Enqueue a dream task for immediate processing by the deriver.

    Does not touch collection.internal_metadata["dream"] — both guard fields
    are written atomically in process_dream on successful completion.

    Deduplication: If a dream with the same work_unit_key is already in-progress
    (has an ActiveQueueSession) or pending in the queue, the enqueue is skipped.
    The work unit key includes the dream type, so e.g. a card_refresh dream
    never collides with a pending omni dream for the same collection. A dream asked
    for while an automatic card rebuild is pending takes over its queue row: the
    rebuild alone would be skipped if the card no longer needed it.

    Args:
        workspace_name: Name of the workspace
        observer: Name of the observer peer
        observed: Name of the observed peer
        dream_type: Type of dream to execute
        session_name: The session whose configuration the dream runs under
        session_scoped: Whether message search stays in `session_name`. A
            dream asked for one session does; the schedulers, which take the
            newest session only for configuration, pass False
        rebuild: card_refresh only — rebuild the card without the prior card
        expected_workspace_id: The workspace the caller saw (`end_dry_run`);
            the dream isn't queued if the workspace has been deleted and
            created again since
    """
    # region ai
    # Per-tenant work, like message_enqueue: reject_scope_observed matches peers by
    # (workspace, name), which is unique only within a tenant, so on the RLS-bypass
    # service session it would read every tenant's same-named peers (and, unable to
    # seek the tenant_id-leading index, scan them all). Every caller has a tenant
    # bound (request, deriver work unit, backlog/dream scheduler); the queue table
    # has no RLS, so the insert is fine here too.
    # endregion
    async with tracked_db("dream_enqueue") as db_session:
        if expected_workspace_id is not None and not await still_the_workspace(
            db_session, workspace_name, expected_workspace_id
        ):
            logger.info(
                "Not queuing a dream for %s: the workspace was replaced", workspace_name
            )
            return
        # Authoritative scope check, in the same transaction as the queue insert.
        # A route-level precheck cannot be relied on: it runs in its own session,
        # and a *missing* reserved name passes it (nothing has flagged that peer
        # yet) — so the dream would be enqueued and the scope created before the
        # worker picked it up, letting the Dreamer run with a real scope as
        # observed. A scope as `observer` stays allowed: consolidating scoped
        # collections is exactly what the Dreamer does.
        await crud.reject_scope_observed(
            db_session,
            workspace_name,
            [observed],
            action=(
                "No representation is formed of a scope, so a scope cannot be the"
                " observed peer of a dream."
            ),
        )
        try:
            dream_record = create_dream_record(
                workspace_name,
                observer=observer,
                observed=observed,
                dream_type=dream_type,
                session_name=session_name,
                session_scoped=session_scoped,
                trigger_reason=trigger_reason,
                delay_reason=delay_reason,
                documents_since_last_dream_at_schedule=documents_since_last_dream_at_schedule,
                document_threshold=document_threshold,
                rebuild=rebuild,
            )

            work_unit_key = dream_record["work_unit_key"]

            in_progress_check = select(
                exists(
                    select(models.ActiveQueueSession.id).where(
                        models.ActiveQueueSession.work_unit_key == work_unit_key
                    )
                )
            )
            is_in_progress = await db_session.scalar(in_progress_check)

            if is_in_progress:
                logger.debug(
                    "Skipping dream enqueue - already in progress: %s/%s/%s (type: %s)",
                    workspace_name,
                    observer,
                    observed,
                    dream_type.value,
                )
                return

            pending = (
                await db_session.execute(
                    select(QueueItem.id, QueueItem.payload)
                    .where(
                        QueueItem.work_unit_key == work_unit_key,
                        QueueItem.processed == False,  # noqa: E712
                    )
                    .limit(1)
                )
            ).one_or_none()

            if pending is not None:
                if (
                    dream_type == schemas.DreamType.CARD_REFRESH
                    and pending.payload.get("trigger_reason")
                    in AUTOMATIC_REBUILD_REASONS
                ):
                    # `run_card_refresh_dream` still rebuilds a card that needs it.
                    await db_session.execute(
                        update(QueueItem)
                        .where(QueueItem.id == pending.id)
                        .where(QueueItem.processed == False)  # noqa: E712
                        .values(payload=dream_record["payload"])
                    )
                    await db_session.commit()
                logger.debug(
                    "Dream already pending in queue: %s/%s/%s (type: %s)",
                    workspace_name,
                    observer,
                    observed,
                    dream_type.value,
                )
                return

            stmt = insert(QueueItem).returning(QueueItem)
            await db_session.execute(stmt, _stamp_tenant_id([dream_record]))
            await db_session.commit()

            logger.info(
                "Enqueued dream task for %s/%s/%s (type: %s)",
                workspace_name,
                observer,
                observed,
                dream_type.value,
            )

        except IntegrityError:
            logger.debug(
                "Dream already enqueued by another process: %s/%s/%s (type: %s)",
                workspace_name,
                observer,
                observed,
                dream_type.value,
            )
        except Exception as e:
            logger.exception("Failed to enqueue dream task!")
            if settings.SENTRY.ENABLED:
                import sentry_sdk

                sentry_sdk.capture_exception(e)
            raise


def create_scope_task_record(
    workspace_name: str,
    *,
    task_type: Literal["scope_backfill", "scope_removal"],
    scope_peer: str,
    session_name: str,
) -> dict[str, Any]:
    """
    Create a queue record for a scope backfill / removal task (DEV-1999).

    Args:
        workspace_name: Name of the workspace
        task_type: "scope_backfill" or "scope_removal"
        scope_peer: Prefixed name of the peer backing the scope
        session_name: Name of the session whose membership changed

    Returns:
        Queue record dictionary ready for insertion into the queue
    """
    payload = create_scope_task_payload(
        task_type, scope_peer=scope_peer, session_name=session_name
    )
    return {
        "work_unit_key": construct_work_unit_key(workspace_name, payload),
        "payload": payload,
        "session_id": None,
        "task_type": task_type,
        "workspace_name": workspace_name,
        "message_id": None,
    }


async def insert_scope_task(
    db_session: AsyncSession,
    workspace_name: str,
    *,
    task_type: Literal["scope_backfill", "scope_removal"],
    scope_peer: str,
    session_name: str,
) -> bool:
    """
    Insert a scope backfill / removal task in the caller's transaction.

    Deduplicates on the session: if the work unit already holds an unprocessed
    task for this session, nothing is inserted — the handlers are idempotent,
    and a task that has not started reads the membership when it runs, so it
    covers this change. The work unit key alone does not identify the session:
    one scope_removal work unit holds the removals of every session in its
    scope.

    A task stays unprocessed until its worker acknowledges it, which is after
    its handler commits. A membership change that lands between the two is
    deduplicated against a task that has already read the membership, and gets
    no reconciliation.

    For backfill tasks, the scope peer's per-session status entry is written
    to "pending" alongside the queue insert, so the status surface never claims
    a job exists that was never enqueued (or vice versa).

    Does not commit. A caller that commits this with the membership change it
    reconciles can never end up with one and not the other. After committing a
    backfill task, the caller invalidates the scope peer cache.

    Returns:
        Whether a task was inserted
    """
    record = create_scope_task_record(
        workspace_name,
        task_type=task_type,
        scope_peer=scope_peer,
        session_name=session_name,
    )
    work_unit_key = record["work_unit_key"]

    is_pending = await db_session.scalar(
        select(
            exists(
                select(QueueItem.id).where(
                    QueueItem.work_unit_key == work_unit_key,
                    QueueItem.processed == False,  # noqa: E712
                    # With the workspace, the session predicate matches the
                    # partial index ix_queue_pending_session_name, so the probe
                    # does not read every pending row of a deep scope unit.
                    QueueItem.workspace_name == workspace_name,
                    QueueItem.payload["session_name"].astext == session_name,
                )
            )
        )
    )
    if is_pending:
        logger.debug(
            "%s for session %s already pending in queue: %s",
            task_type,
            session_name,
            work_unit_key,
        )
        return False

    await db_session.execute(
        insert(QueueItem).returning(QueueItem), _stamp_tenant_id([record])
    )

    if task_type == "scope_backfill":
        await crud.update_scope_backfill_status(
            db_session,
            workspace_name,
            scope_peer,
            session_name,
            state="pending",
        )
    return True


async def _enqueue_scope_task(
    workspace_name: str,
    *,
    task_type: Literal["scope_backfill", "scope_removal"],
    scope_peer: str,
    session_name: str,
) -> None:
    """
    Enqueue a scope backfill / removal task in its own transaction.

    See ``insert_scope_task`` for the deduplication and backfill-status rules.
    """
    # ai: tracked_db for the same reason as enqueue_dream — update_scope_backfill_status writes the peer by (workspace, name), which on the service session would hit every tenant's same-named scope peer
    async with tracked_db("scope_task_enqueue") as db_session:
        try:
            inserted = await insert_scope_task(
                db_session,
                workspace_name,
                task_type=task_type,
                scope_peer=scope_peer,
                session_name=session_name,
            )
            if not inserted:
                return
            await db_session.commit()
            await crud.invalidate_scope_peer_cache(workspace_name, scope_peer)

            logger.info(
                "Enqueued %s task for %s/%s/%s",
                task_type,
                workspace_name,
                scope_peer,
                session_name,
            )

        except Exception as e:
            logger.exception("Failed to enqueue %s task!", task_type)
            if settings.SENTRY.ENABLED:
                import sentry_sdk

                sentry_sdk.capture_exception(e)
            raise


async def enqueue_scope_backfill(
    workspace_name: str,
    *,
    scope_peer: str,
    session_name: str,
) -> None:
    """
    Enqueue a backfill-by-copy task for a session newly added to a scope.

    Only call this for sessions that already have messages — fresh sessions
    need nothing (the deriver fan-out covers everything ingested after the
    membership change).
    """
    await _enqueue_scope_task(
        workspace_name,
        task_type="scope_backfill",
        scope_peer=scope_peer,
        session_name=session_name,
    )


async def enqueue_scope_removal(
    workspace_name: str,
    *,
    scope_peer: str,
    session_name: str,
) -> None:
    """Enqueue a removal reconciliation task for a session removed from a scope."""
    await _enqueue_scope_task(
        workspace_name,
        task_type="scope_removal",
        scope_peer=scope_peer,
        session_name=session_name,
    )


def create_deletion_record(
    workspace_name: str,
    deletion_type: Literal["session", "observation", "workspace"],
    resource_id: str,
) -> dict[str, Any]:
    """
    Create a queue record for a deletion task.

    Args:
        workspace_name: Name of the workspace
        deletion_type: Type of resource to delete ("session" or "observation")
        resource_id: ID of the resource to delete

    Returns:
        Queue record dictionary for insertion into the queue
    """
    deletion_payload = create_deletion_payload(
        deletion_type=deletion_type,
        resource_id=resource_id,
    )

    return {
        "work_unit_key": construct_work_unit_key(workspace_name, deletion_payload),
        "payload": deletion_payload,
        "session_id": None,
        "task_type": "deletion",
        "workspace_name": workspace_name,
        "message_id": None,
    }


async def enqueue_deletion(
    workspace_name: str,
    deletion_type: Literal["session", "observation", "workspace"],
    resource_id: str,
    db_session: AsyncSession | None = None,
) -> None:
    """
    Enqueue a deletion task for processing by the deriver.

    This function adds a deletion task to the queue for asynchronous processing.
    The deletion will be handled by the queue consumer with retry support.

    Args:
        workspace_name: Name of the workspace
        deletion_type: Type of resource to delete ("session" or "observation")
        resource_id: ID of the resource to delete
        db_session: Optional database session. If provided, uses this session
            instead of creating a new one. The caller is responsible for committing.
    """

    async def _do_enqueue(session: AsyncSession, should_commit: bool) -> None:
        deletion_record = create_deletion_record(
            workspace_name,
            deletion_type,
            resource_id,
        )

        stmt = insert(QueueItem).returning(QueueItem)
        await session.execute(stmt, _stamp_tenant_id([deletion_record]))

        if should_commit:
            await session.commit()

        logger.info(
            "Enqueued deletion task: type=%s, resource_id=%s, workspace=%s",
            deletion_type,
            resource_id,
            workspace_name,
        )

    try:
        if db_session is not None:
            # Use the provided session - caller is responsible for committing
            await _do_enqueue(db_session, should_commit=False)
        else:
            # Create a new session and commit
            async with service_db("deletion_enqueue") as new_session:
                await _do_enqueue(new_session, should_commit=True)

    except Exception as e:
        logger.exception("Failed to enqueue deletion task!")
        if settings.SENTRY.ENABLED:
            import sentry_sdk

            sentry_sdk.capture_exception(e)
        raise


async def insert_organize_task(db_session: AsyncSession, workspace_name: str) -> bool:
    """Queue a refresh of the workspace's suggestions, in the caller's transaction.

    One refresh waiting is enough: the organizer reads the workspace as it is
    when it runs, so a second request while one is waiting adds nothing. A
    refresh already running doesn't count: it may have read the workspace
    before the change this request is about, so one more is queued behind it.
    A running refresh's item stays unprocessed until it finishes, so "waiting"
    is one unprocessed item with no refresh running, or two with one running.

    Does not commit.

    Returns:
        Whether a task was inserted
    """
    payload = create_organize_payload()
    work_unit_key = construct_work_unit_key(workspace_name, payload)
    # Running first, then the count: a refresh that finishes in between leaves
    # a lower count, so this errs toward queueing one more, never toward none.
    running = await db_session.scalar(
        select(
            exists(
                select(models.ActiveQueueSession.id).where(
                    models.ActiveQueueSession.work_unit_key == work_unit_key
                )
            )
        )
    )
    unprocessed = await db_session.scalar(
        select(func.count(QueueItem.id)).where(
            QueueItem.work_unit_key == work_unit_key,
            QueueItem.processed == False,  # noqa: E712
        )
    )
    if (unprocessed or 0) >= (2 if running else 1):
        return False
    record = {
        "work_unit_key": work_unit_key,
        "payload": payload,
        "session_id": None,
        "task_type": "organize",
        "workspace_name": workspace_name,
        "message_id": None,
    }
    await db_session.execute(insert(QueueItem), _stamp_tenant_id([record]))
    return True
