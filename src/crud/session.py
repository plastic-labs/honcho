"""CRUD helpers for sessions and session-related relationship data."""

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from logging import getLogger
from typing import Any
from typing import cast as typing_cast

from cashews import NOT_NONE
from nanoid import generate as generate_nanoid
from sqlalchemy import (
    Select,
    and_,
    case,
    cast,
    delete,
    exists,
    func,
    insert,
    or_,
    select,
    tuple_,
    update,
)
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import CursorResult
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import make_transient_to_detached
from sqlalchemy.types import BigInteger, Boolean

from src import models, schemas
from src.cache.client import (
    cache,
    cache_key_namespace,
    cache_prefix_namespace,
    fallback_on_cache_error,
    safe_cache_delete,
    safe_cache_set,
)
from src.config import settings
from src.crud.collection import invalidate_collection_cache
from src.crud.deletion_plan import (
    lock_session_conclusions,
    session_derived_conclusion_ids,
    soft_delete_conclusions,
)
from src.crud.deriver import (
    active_queue_session_match,
    delete_queue_items_and_claims,
)
from src.crud.dream_history import (
    delete_session_history,
    erase_conclusion_history,
)
from src.crud.ingest_fence import take_session_fences, take_workspace_fence
from src.crud.lifecycle import (
    live_message_row,
    live_session_peer_row,
    live_session_row,
)
from src.crud.write_receipt import erase_deleted_session_receipts
from src.exceptions import (
    AuthenticationException,
    ConflictException,
    ObserverException,
    ResourceNotFoundException,
    ValidationException,
)
from src.telemetry.events import SessionCreatedEvent, emit
from src.utils.filter import apply_filter
from src.utils.path_params import schema_from_path
from src.utils.scopes import is_scope_peer, scope_peer_name
from src.utils.types import GetOrCreateResult
from src.vector_store import get_external_vector_store

from .peer import (
    get_or_create_peers,
    get_peer,
    reject_scope_peers,
    scope_peer_clause,
    scope_peer_names,
)
from .scope import (
    SCOPE_MEMBERSHIP_CONFIG,
    get_or_create_scopes,
    session_in_no_scope_clause,
    session_in_scope_clause,
)
from .workspace import get_or_create_workspace

logger = getLogger(__name__)


@dataclass
class SessionDeletionResult:
    """Result of a session deletion including cascade counts."""

    messages_deleted: int
    conclusions_deleted: int


SESSION_CACHE_KEY_TEMPLATE = "v2:workspace:{workspace_name}:session:{session_name}"
SESSION_LOCK_PREFIX = f"{cache_prefix_namespace()}:lock:v2"


def session_cache_key(workspace_name: str, session_name: str) -> str:
    """Generate cache key for session."""
    return (
        cache_key_namespace()
        + ":"
        + SESSION_CACHE_KEY_TEMPLATE.format(
            workspace_name=workspace_name,
            session_name=session_name,
        )
    )


@fallback_on_cache_error
@cache(
    key=SESSION_CACHE_KEY_TEMPLATE,
    ttl=f"{settings.CACHE.DEFAULT_TTL_SECONDS}s",
    prefix=cache_prefix_namespace(),
    condition=NOT_NONE,
    protected=False,  # in-flight task keys omit the tenant prefix the backend middleware adds
)
@cache.locked(
    key=SESSION_CACHE_KEY_TEMPLATE,
    ttl=f"{settings.CACHE.DEFAULT_LOCK_TTL_SECONDS}s",
    prefix=SESSION_LOCK_PREFIX,
    check_interval=settings.CACHE.LOCK_WAIT_CHECK_INTERVAL_SECONDS,
)
async def _fetch_session(
    db: AsyncSession,
    workspace_name: str,
    session_name: str,
) -> dict[str, Any] | None:
    """Fetch a session from the database and return as a plain dict for safe caching."""
    obj = await db.scalar(
        select(models.Session)
        .where(models.Session.workspace_name == workspace_name)
        .where(models.Session.name == session_name)
        .where(live_session_row())
    )
    if obj is None:
        return None
    return {
        "id": obj.id,
        "name": obj.name,
        "workspace_name": obj.workspace_name,
        "is_active": obj.is_active,
        "h_metadata": obj.h_metadata,
        "internal_metadata": obj.internal_metadata,
        "configuration": obj.configuration,
        "created_at": obj.created_at,
    }


def _reject_resolved_scope_peers(peers: list[models.Peer]) -> None:
    """Reject scope peers among rows already resolved for a membership upsert.

    The route-level guards check names *before* peers are resolved, which leaves a
    check-then-upsert window: if a scope is created concurrently between that
    check and the upsert below, the generic path would attach the now-flagged
    scope peer with a default ``SessionPeerConfig()``, clobbering its
    ``observe_others=True/observe_me=False`` membership config. This runs on the
    resolved rows inside the same transaction as the upsert, so there is no
    window and no extra query.

    Raises:
        ValidationException: If any resolved peer is a scope.
    """
    offenders = sorted(
        p.name for p in peers if is_scope_peer(p.name, p.internal_metadata)
    )
    if offenders:
        raise ValidationException(
            f"Peer name(s) {offenders} are scopes."
            + " Scope membership is managed via the scopes routes."
        )


def count_observers_in_config(
    peer_configs: Mapping[str, schemas.SessionPeerConfig],
) -> int:
    """
    Count the number of peers that will be observing others based on their configurations.

    Args:
        peer_configs: Dictionary of peer names to their session configurations

    Returns:
        Number of peers that will be observing others
    """
    return sum(1 for config in peer_configs.values() if config.observe_others)


async def get_sessions(
    workspace_name: str,
    filters: dict[str, Any] | None = None,
    reverse: bool = False,
    scope_name: str | None = None,
    in_no_scope: bool = False,
) -> Select[tuple[models.Session]]:
    """
    Get all active sessions in a workspace.

    Args:
        workspace_name: Name of the workspace
        filters: Optional filters to apply to the query
        reverse: If True, order by created_at descending; if False, ascending
        scope_name: Only sessions that are active members of this unprefixed
            scope. Callers check the scope exists (``get_scope_or_raise``).
        in_no_scope: Only sessions that are not an active member of any scope

    Returns:
        Select statement for Session objects
    """
    stmt = (
        select(models.Session)
        .where(models.Session.tenant_id == models.scoped_tenant_id())
        .where(models.Session.workspace_name == workspace_name)
        .where(models.Session.is_active == True)  # noqa: E712
        .where(live_session_row())
    )

    if scope_name is not None:
        stmt = stmt.where(session_in_scope_clause(scope_name))
    elif in_no_scope:
        stmt = stmt.where(session_in_no_scope_clause(workspace_name))

    stmt = apply_filter(stmt, models.Session, filters)

    if reverse:
        return stmt.order_by(models.Session.created_at.desc(), models.Session.id.desc())
    return stmt.order_by(models.Session.created_at.asc(), models.Session.id.asc())


async def get_or_create_session(
    db: AsyncSession,
    session: schemas.SessionCreate,
    workspace_name: str,
    *,
    acting_peer: str | None = None,
    acting_scope: str | None = None,
    _retry: bool = False,
) -> GetOrCreateResult[models.Session]:
    """
    Get an active session in a workspace or create it if it does not exist.

    If the session already exists, provided metadata replaces the current
    metadata, provided configuration keys are merged into the existing
    configuration, and any provided peers are ensured to be members of the
    session. If the session does not exist, the workspace and peers are created
    as needed before the session is created.

    Changes are staged in the caller's transaction. The caller commits, then
    calls ``post_commit()`` on the result to update caches, emit the creation
    event and enqueue any scope backfill.

    Args:
        db: Database session
        session: Session creation payload, including optional metadata,
            configuration, and session-peer configuration
        workspace_name: Name of the workspace
        acting_peer: Peer a peer-scoped caller acts as. An existing session is
            then only returned to an active member, and its metadata and
            configuration are left untouched.
        acting_scope: Scope a restricted caller acts within. Only fresh sessions
            may be enrolled; existing sessions must already be active members,
            and their metadata, configuration, and peers are left untouched.
        _retry: Whether to retry after a concurrent create conflict

    Returns:
        GetOrCreateResult containing the session, whether it was created, and
        the work to run after the caller commits

    Raises:
        ValueError: If session.name is empty
        ResourceNotFoundException: If the named session exists but is inactive
        AuthenticationException: If ``acting_peer`` or ``acting_scope`` is not
            a member of the existing session, or tries to change its metadata
            or configuration (or, for ``acting_scope``, its peers)
        ObserverException: If adding peers would exceed the observer limit
        ConflictException: If concurrent creation prevents fetching or creating
            the session
    """

    if not session.name:
        raise ValueError("Session name must be provided")

    session_data = await _fetch_session(db, workspace_name, session.name)

    # Reconstruct and merge cached dict into session if it exists
    honcho_session: models.Session | None = None
    if session_data is not None:
        obj = models.Session(**models.with_cached_tenant(session_data))
        make_transient_to_detached(obj)
        honcho_session = await db.merge(obj, load=False)

        # Reject operations on inactive sessions (marked for deletion)
        if not honcho_session.is_active:
            raise ResourceNotFoundException(
                f"Session {session.name} not found in workspace {workspace_name}"
            )

    # Track if we need to update cache and if session was created
    needs_cache_update = False
    created = False
    ws_result = None
    peers_result = None

    # Check if session already exists
    if honcho_session is None:
        if session.peer_names:
            # Count peers that will be observing others
            observer_count = count_observers_in_config(session.peer_names)
            if observer_count > settings.SESSION_OBSERVERS_LIMIT:
                raise ObserverException(session.name, observer_count)

        # Get or create workspace to ensure it exists
        ws_result = await get_or_create_workspace(
            db,
            schema_from_path(schemas.WorkspaceCreate, "workspace_id", workspace_name),
        )

        # Create honcho session
        honcho_session = models.Session(
            workspace_name=workspace_name,
            name=session.name,
            h_metadata=session.metadata or {},
            configuration=session.configuration.model_dump(exclude_none=True)
            if session.configuration
            else {},
        )
        try:
            async with db.begin_nested():
                db.add(honcho_session)
            needs_cache_update = True
            created = True

        except IntegrityError:
            logger.debug(
                "Race condition detected for session: %s, retrying get", session.name
            )
            if _retry:
                raise ConflictException(
                    f"Unable to create or get session: {session.name}"
                ) from None
            return await get_or_create_session(
                db,
                session,
                workspace_name,
                acting_peer=acting_peer,
                acting_scope=acting_scope,
                _retry=True,
            )
    else:
        if acting_scope is not None:
            if not await is_peer_in_session(
                db, workspace_name, session.name, scope_peer_name(acting_scope)
            ):
                raise AuthenticationException("JWT not permissioned for this resource")
            # Edits go through the dedicated session routes, which scope keys
            # cannot reach; adding peers would also grant them member read.
            if (
                session.metadata is not None
                or session.configuration is not None
                or session.peer_names
            ):
                raise AuthenticationException(
                    "Scope-scoped keys cannot modify an existing session"
                )
            # Never upsert this membership: a removal after the check must not
            # be undone by create-or-get, nor trigger a new backfill.
            session.scopes = None
        # Checked here rather than in the handler so a session created between
        # the handler's check and this read cannot be joined or modified.
        if acting_peer is not None:
            if not await is_peer_in_session(
                db, workspace_name, session.name, acting_peer
            ):
                raise AuthenticationException("JWT not permissioned for this resource")
            if session.metadata is not None or session.configuration is not None:
                raise AuthenticationException(
                    "Peer-scoped keys cannot modify an existing session"
                )
            # The membership upsert is skipped below, so a join time sent here
            # would be dropped while the request still succeeded. Refuse it:
            # changing a join time goes through the session peers routes.
            if any(
                config.joined_at is not None
                for config in (session.peer_names or {}).values()
            ):
                raise AuthenticationException(
                    "Peer-scoped keys cannot change join time on an existing session"
                )
            # The caller is already a member, so the only effect of naming
            # itself would be the upsert's rejoin (it clears ``left_at``), which
            # would undo a removal committed since the check above. Skip it.
            session.peer_names = None

        # Update existing session with metadata and feature flags if provided
        if (
            session.metadata is not None
            and honcho_session.h_metadata != session.metadata
        ):
            honcho_session.h_metadata = session.metadata
            needs_cache_update = True
        if session.configuration is not None:
            # Merge configuration instead of replacing to preserve existing keys
            existing_config = (honcho_session.configuration or {}).copy()
            incoming_config = session.configuration.model_dump(exclude_none=True)
            merged_config = {**existing_config, **incoming_config}
            if honcho_session.configuration != merged_config:
                honcho_session.configuration = merged_config
                needs_cache_update = True

    # Add all peers to session
    if session.peer_names:
        peers_result = await get_or_create_peers(
            db,
            workspace_name=workspace_name,
            workspace_ensured=True,
            peers=[
                schemas.PeerSpec(name=peer_name) for peer_name in session.peer_names
            ],
        )
        _reject_resolved_scope_peers(peers_result.resource)
        await _get_or_add_peers_to_session(
            db,
            workspace_name=workspace_name,
            session_name=session.name,
            peer_names=session.peer_names,
            fetch_after_upsert=False,
        )

    # Add the session to any requested scopes: create-or-get each scope peer
    # and record an observer membership (observe_others=true, observe_me=false).
    # If the session already has messages, a backfill task is enqueued after
    # commit (below) so its existing documents are copied into the scope.
    scopes_result = None
    if session.scopes:
        scopes_result = await get_or_create_scopes(
            db,
            workspace_name=workspace_name,
            workspace_ensured=True,
            scopes=[
                schemas.ScopeCreate(name=scope_name) for scope_name in session.scopes
            ],
        )
        await _get_or_add_peers_to_session(
            db,
            workspace_name=workspace_name,
            session_name=session.name,
            peer_names={
                scope_peer_name(scope_name): SCOPE_MEMBERSHIP_CONFIG
                for scope_name in session.scopes
            },
            fetch_after_upsert=False,
        )

    session_name = session.name
    scopes = list(session.scopes or [])

    async def on_commit() -> None:
        await _after_session_commit(
            db,
            honcho_session,
            workspace_name=workspace_name,
            session_name=session_name,
            scopes=scopes,
            created=created,
            needs_cache_update=needs_cache_update,
            deferred=[ws_result, peers_result, scopes_result],
        )

    return GetOrCreateResult(honcho_session, created=created, on_commit=on_commit)


async def _after_session_commit(
    db: AsyncSession,
    honcho_session: models.Session,
    *,
    workspace_name: str,
    session_name: str,
    scopes: list[str],
    created: bool,
    needs_cache_update: bool,
    deferred: list[GetOrCreateResult[Any] | None],
) -> None:
    """Run what ``get_or_create_session`` defers until its caller has committed."""
    # Run deferred cache operations from workspace/peer/scope creation
    for result in deferred:
        if result is not None:
            await result.post_commit()
    if created:
        emit(
            SessionCreatedEvent(
                workspace_name=workspace_name, session_name=session_name
            )
        )

    # Backfill: a pre-existing session added to scopes at
    # create-or-get time may already have messages; those need a
    # backfill-by-copy task per scope. Fresh sessions need nothing.
    if scopes:
        has_messages = await db.scalar(
            select(
                exists(
                    select(models.Message.id)
                    .where(models.Message.workspace_name == workspace_name)
                    .where(models.Message.session_name == session_name)
                )
            )
        )
        # ai: end the read's transaction so this session's connection returns to the pool before each enqueue checks out its own; holding both can deadlock a saturated pool
        await db.commit()
        if has_messages:
            # Imported lazily: src.deriver.enqueue imports crud at module level.
            from src.deriver.enqueue import enqueue_scope_backfill

            for scope_name in scopes:
                await enqueue_scope_backfill(
                    workspace_name,
                    scope_peer=scope_peer_name(scope_name),
                    session_name=session_name,
                )

    # Only update cache if session data changed or was newly created
    if needs_cache_update:
        cache_key = session_cache_key(workspace_name, session_name)
        await safe_cache_set(
            cache_key,
            {
                "id": honcho_session.id,
                "name": honcho_session.name,
                "workspace_name": honcho_session.workspace_name,
                "is_active": honcho_session.is_active,
                "h_metadata": honcho_session.h_metadata,
                "internal_metadata": honcho_session.internal_metadata,
                "configuration": honcho_session.configuration,
                "created_at": honcho_session.created_at,
            },
            expire=settings.CACHE.DEFAULT_TTL_SECONDS,
        )
        logger.debug(
            "Session %s cache updated in workspace %s", session_name, workspace_name
        )


async def get_session(
    db: AsyncSession,
    session_name: str,
    workspace_name: str,
    *,
    include_inactive: bool = False,
) -> models.Session:
    """
    Get a session in a workspace.

    Args:
        db: Database session
        session_name: Name of the session
        workspace_name: Name of the workspace
        include_inactive: If True, return sessions even if they are marked for deletion.
            This should only be used for internal operations like the deletion task.

    Returns:
        The session

    Raises:
        ResourceNotFoundException: If the session does not exist or is inactive
    """
    data = await _fetch_session(db, workspace_name, session_name)

    if data is None:
        raise ResourceNotFoundException(
            f"Session {session_name} not found in workspace {workspace_name}"
        )

    # Check if session is active (unless include_inactive is True)
    # Check on the dict before constructing the ORM object
    if not include_inactive and not data["is_active"]:
        raise ResourceNotFoundException(
            f"Session {session_name} not found in workspace {workspace_name}"
        )

    # Reconstruct ORM object from cached dict and merge into session
    obj = models.Session(**models.with_cached_tenant(data))
    make_transient_to_detached(obj)
    session = await db.merge(obj, load=False)

    return session


async def update_session(
    db: AsyncSession,
    session: schemas.SessionUpdate,
    workspace_name: str,
    session_name: str,
) -> models.Session:
    """
    Get or create a session, then apply metadata and configuration updates.

    Provided metadata replaces the current metadata when present. Provided
    configuration keys are merged into the existing configuration instead of
    replacing it wholesale.

    Args:
        db: Database session
        session: Session update schema
        workspace_name: Name of the workspace
        session_name: Name of the session

    Returns:
        The updated session

    Raises:
        ResourceNotFoundException: If the named session exists but is inactive
        ConflictException: If concurrent creation prevents fetching or creating
            the session
    """
    session_result = await get_or_create_session(
        db,
        schema_from_path(schemas.SessionCreate, "session_id", session_name),
        workspace_name=workspace_name,
    )
    await db.commit()
    await session_result.post_commit()
    honcho_session: models.Session = session_result.resource

    # Track if anything changed
    needs_update = False

    if session.metadata is not None and honcho_session.h_metadata != session.metadata:
        honcho_session.h_metadata = session.metadata
        needs_update = True

    if session.configuration is not None:
        # Merge configuration instead of replacing to preserve existing keys
        base_config = (honcho_session.configuration or {}).copy()
        merged_config = {
            **base_config,
            **session.configuration.model_dump(exclude_none=True),
        }
        if honcho_session.configuration != merged_config:
            honcho_session.configuration = merged_config
            needs_update = True

    if not needs_update:
        logger.debug(
            "Session %s unchanged in workspace %s, skipping update",
            session_name,
            workspace_name,
        )
        return honcho_session

    await db.commit()

    # Only invalidate if we actually updated
    cache_key = session_cache_key(workspace_name, session_name)
    await safe_cache_delete(cache_key)

    logger.debug("Session %s updated successfully", session_name)
    return honcho_session


async def _batch_delete_matching(
    db: AsyncSession,
    model: Any,
    filter_conditions: list[Any],
    batch_size: int = 5000,
) -> int:
    """
    Delete records in batches that match the given filter conditions.

    Args:
        db: Database session
        model: SQLAlchemy model class
        filter_conditions: List of SQLAlchemy filter conditions
        batch_size: Number of records to delete per batch

    Returns:
        Total number of records deleted
    """
    total_deleted = 0
    # The full key: tenant_id leads the composite PKs, so its first column
    # alone matches every row of the tenant.
    primary_key = model.__table__.primary_key.columns.values()

    while True:
        # select_from names the model, thus the tenant predicate hook adds
        # tenant_id to the subquery too. The table columns alone do not.
        subquery = (
            select(*primary_key)
            .select_from(model)
            .where(and_(*filter_conditions))
            .limit(batch_size)
        )
        delete_stmt = delete(model).where(tuple_(*primary_key).in_(subquery))
        delete_result = typing_cast(CursorResult[Any], await db.execute(delete_stmt))
        batch_deleted = delete_result.rowcount or 0
        total_deleted += batch_deleted

        if batch_deleted == 0:
            break

    return total_deleted


async def delete_session(
    db: AsyncSession,
    workspace_name: str,
    session_name: str,
    confined_to_session: bool = False,
) -> SessionDeletionResult:
    """
    Delete a session and all associated data (hard delete).

    This performs cascading deletes for all session-related data including:
    - Active queue sessions
    - Queue items
    - Message embeddings (batched)
    - Documents (theory-of-mind data, batched)
    - Documents elsewhere that cite the session's messages or derive from any of
      these (soft-deleted; the reconciler removes them and their vectors)
    - Representation History copies of the removed conclusions
    - Messages (batched)
    - Session peer associations
    - The session itself

    Args:
        db: Database session
        workspace_name: Name of the workspace
        session_name: Name of the session
        confined_to_session: Leave conclusions stored outside the session alone.
            Set when a session-scoped key asked for the delete: its scope does not
            cover them, and they may have come to rest on the session since the
            route checked.

    Returns:
        SessionDeletionResult containing cascade counts

    Raises:
        ResourceNotFoundException: If the session does not exist
    """
    honcho_session = await get_session(
        db, session_name, workspace_name, include_inactive=True
    )
    session_id = honcho_session.id

    # External-store vectors to delete once the rows are committed: deleting
    # them inside the transaction would hold its locks across network calls,
    # and lose live vectors if the transaction then rolled back.
    external_vector_store = get_external_vector_store()
    message_vectors: tuple[str, list[str]] | None = None
    document_vectors: dict[str, list[str]] = {}

    # Perform cascading deletes in order
    # Order is important to avoid foreign key constraint violations
    try:
        # The ingest fence first, before any row lock: an ingest transaction
        # writing to this session finishes first, and none starts until this
        # deletion commits, so the ingest rows deleted below are all of them.
        await take_workspace_fence(db, workspace_name, mode="shared")
        await take_session_fences(db, workspace_name, [session_name])

        # Queue items, then the claim rows on their work units (the helper
        # carries the lock order). session_id is globally unique in practice;
        # the helper also pins the queue rows to the ambient tenant, and the
        # claim match is flag-aware and tenant-pinned (rationale on each helper).
        await delete_queue_items_and_claims(
            db,
            [[models.QueueItem.session_id == honcho_session.id]],
            active_queue_session_match(workspace_name, session_name),
        )

        # The session's ingest records and the bindings that point at it. These
        # tables have no foreign keys (src/models.py), so nothing else removes
        # them; they go after the queue sweep, matching the ingest enqueuer's
        # queue-then-ingest-rows order.
        tenant_id = models.scoped_tenant_id()
        await db.execute(
            delete(models.IngestRecord).where(
                models.IngestRecord.tenant_id == tenant_id,
                models.IngestRecord.workspace_name == workspace_name,
                models.IngestRecord.session_name == session_name,
            )
        )
        await db.execute(
            delete(models.IngestSessionBinding).where(
                models.IngestSessionBinding.tenant_id == tenant_id,
                models.IngestSessionBinding.workspace_name == workspace_name,
                models.IngestSessionBinding.session_name == session_name,
            )
        )

        # Vector IDs are {message_id}_{chunk_index}, where chunk_index is the 0-based
        # position of the chunk within its message. Only the message id and the chunk
        # count are needed to rebuild the IDs we delete from the external store
        embedding_result = await db.execute(
            select(
                models.MessageEmbedding.message_id,
                func.count().label("chunk_count"),
            )
            .where(
                models.MessageEmbedding.session_name == session_name,
                models.MessageEmbedding.workspace_name == workspace_name,
            )
            .group_by(models.MessageEmbedding.message_id)
        )
        message_chunk_counts = embedding_result.all()

        # Only delete from external vector store if one exists
        if external_vector_store is not None and message_chunk_counts:
            vector_ids: list[str] = [
                f"{message_id}_{chunk_idx}"
                for message_id, chunk_count in message_chunk_counts
                for chunk_idx in range(chunk_count)
            ]
            # Best effort, like the delete itself after the commit
            try:
                namespace = await external_vector_store.get_vector_namespace(
                    "message", workspace_name
                )
                message_vectors = (namespace, vector_ids)
            except Exception as e:
                # Log warning but continue - workspace deletion will clean up eventually
                logger.warning(
                    f"Failed to delete message vectors for session {session_name}: {e}"
                )

        # Delete MessageEmbedding entries in batches
        await _batch_delete_matching(
            db,
            models.MessageEmbedding,
            [
                models.MessageEmbedding.session_name == session_name,
                models.MessageEmbedding.workspace_name == workspace_name,
            ],
            batch_size=5000,
        )

        # Fetch all Document records to get IDs and namespaces
        doc_result = await db.execute(
            select(
                models.Document.id,
                models.Document.observer,
                models.Document.observed,
            ).where(
                models.Document.tenant_id == models.scoped_tenant_id(),
                models.Document.session_name == session_name,
                models.Document.workspace_name == workspace_name,
            )
        )
        documents = doc_result.all()

        # Only delete from external vector store if one exists
        if external_vector_store is not None and documents:
            # Group document IDs by namespace (observer/observed)
            for doc in documents:
                namespace = await external_vector_store.get_vector_namespace(
                    "document",
                    workspace_name,
                    doc.observer,
                    doc.observed,
                )
                document_vectors.setdefault(namespace, []).append(doc.id)

        # Delete SessionPeer associations before the documents. A scope_removal
        # task locks the scope's membership row and then updates this session's
        # documents; taking the same rows in the opposite order here could
        # deadlock against it. Nothing references session_peers, so this is
        # safe ahead of the rows below, and all of it commits together.
        await db.execute(
            delete(models.SessionPeer).where(
                models.SessionPeer.session_name == session_name,
                models.SessionPeer.tenant_id == models.scoped_tenant_id(),
                models.SessionPeer.workspace_name == workspace_name,
            )
        )

        # Conclusions elsewhere that rest on this session's. Chosen before the
        # deletes below, which cascade away the links they are found by.
        derived_ids = (
            []
            if confined_to_session
            else await session_derived_conclusion_ids(db, workspace_name, session_name)
        )
        await lock_session_conclusions(db, workspace_name, session_name, derived_ids)
        derived_deleted = await soft_delete_conclusions(db, workspace_name, derived_ids)

        # Delete Document entries associated with this session in batches
        conclusions_deleted = await _batch_delete_matching(
            db,
            models.Document,
            [
                models.Document.tenant_id == models.scoped_tenant_id(),
                models.Document.session_name == session_name,
                models.Document.workspace_name == workspace_name,
            ],
            batch_size=5000,
        )

        # Delete Message entries in batches
        messages_deleted = await _batch_delete_matching(
            db,
            models.Message,
            [
                models.Message.session_name == session_name,
                models.Message.workspace_name == workspace_name,
            ],
            batch_size=5000,
        )

        # Representation History copies of conclusions this session produced
        # go with the conclusions themselves. After the documents: a dream that
        # was removing one of them holds its row until it commits the copy, so
        # the document delete above waits for that commit and this one sees it.
        # After the messages and before the session row, the order workspace
        # deletion takes them in. The derived conclusions' copies go first: that
        # erase locks dream runs, which come before the changes under them.
        await erase_conclusion_history(db, workspace_name, derived_ids)
        await delete_session_history(db, workspace_name, session_name)

        # Finally, delete the session itself
        await db.delete(honcho_session)
        await db.commit()

        # Invalidate session cache
        await safe_cache_delete(session_cache_key(workspace_name, session_name))
        for observer, observed in {(row[1], row[2]) for row in derived_deleted}:
            await invalidate_collection_cache(workspace_name, observer, observed)

        logger.debug("Session %s and all associated data deleted", session_name)
    except Exception as e:
        logger.error("Failed to delete session %s: %s", session_name, e)
        await db.rollback()
        raise e

    # After the commit, in transactions of their own (see the helper). Best
    # effort: the session is gone either way, and the queue cleanup erases a
    # receipt left unerased.
    try:
        await erase_deleted_session_receipts(
            db, workspace_name=workspace_name, session_ids=[session_id]
        )
    except Exception:
        await db.rollback()
        logger.warning(
            "Failed to erase the write receipts of deleted session %s",
            session_name,
            exc_info=True,
        )

    if external_vector_store is not None:
        if message_vectors is not None:
            namespace, vector_ids = message_vectors
            try:
                await external_vector_store.delete_many(namespace, vector_ids)
                logger.debug(
                    f"Deleted {len(vector_ids)} message vectors for session {session_name}"
                )
            except Exception as e:
                # Log warning but continue - workspace deletion will clean up eventually
                logger.warning(
                    f"Failed to delete message vectors for session {session_name}: {e}"
                )
        for namespace, doc_ids in document_vectors.items():
            try:
                await external_vector_store.delete_many(namespace, doc_ids)
                logger.debug(
                    f"Deleted {len(doc_ids)} document vectors from {namespace}"
                )
            except Exception as e:
                # Log warning but continue - workspace deletion will clean up eventually
                logger.warning(
                    f"Failed to delete document vectors from {namespace}: {e}"
                )

    return SessionDeletionResult(
        messages_deleted=messages_deleted,
        conclusions_deleted=conclusions_deleted + len(derived_deleted),
    )


async def clone_session(
    db: AsyncSession,
    workspace_name: str,
    original_session_name: str,
    cutoff_message_id: str | None = None,
) -> models.Session:
    """
    Clone a session and its data. If cutoff_message_id is provided,
    only clone messages up to and including that message.

    The following data is copied to the new session:
    - Session metadata
    - Session configuration
    - All messages (or up to cutoff_message_id) with their content, metadata, and peer associations
    - Session-peer associations with their configurations (observe_me, observe_others)

    The new session gets a unique ID (nanoid) and fresh timestamps.

    Args:
        db: SQLAlchemy session
        workspace_name: Name of the workspace the target session is in
        original_session_name: Name of the session to clone
        cutoff_message_id: Optional ID of the last message to include in the clone

    Returns:
        The newly created session
    """
    # Get the original session (must be active)
    stmt = (
        select(models.Session)
        .where(models.Session.workspace_name == workspace_name)
        .where(models.Session.name == original_session_name)
        .where(models.Session.is_active == True)  # noqa: E712
    )
    result = await db.execute(stmt)
    original_session = result.scalar_one_or_none()
    if original_session is None:
        raise ResourceNotFoundException("Original session not found")

    # If cutoff_message_id is provided, verify it belongs to the session
    cutoff_message = None
    if cutoff_message_id is not None:
        stmt = select(models.Message).where(
            models.Message.workspace_name == workspace_name,
            models.Message.public_id == cutoff_message_id,
            models.Message.session_name == original_session_name,
            live_message_row(),
        )
        cutoff_message = await db.scalar(stmt)
        if not cutoff_message:
            raise ValueError(
                "Message not found or doesn't belong to the specified session"
            )

    # Create new session
    new_session = models.Session(
        workspace_name=workspace_name,
        name=generate_nanoid(),
        h_metadata=original_session.h_metadata,
        configuration=original_session.configuration,
    )
    db.add(new_session)
    await db.flush()  # Flush to get the new session ID

    # Build query for messages to clone. Session names are only unique within a
    # workspace, so every lookup by session name must also filter on workspace.
    stmt = select(models.Message).where(
        models.Message.workspace_name == workspace_name,
        models.Message.session_name == original_session_name,
        live_message_row(),
    )
    if cutoff_message_id is not None and cutoff_message is not None:
        stmt = stmt.where(models.Message.id <= cast(cutoff_message.id, BigInteger))
    stmt = stmt.order_by(models.Message.id)

    # Fetch messages to clone
    messages_to_clone_scalars = await db.scalars(stmt)
    messages_to_clone = messages_to_clone_scalars.all()

    if messages_to_clone:
        # Prepare bulk insert data
        new_messages = [
            {
                "session_name": new_session.name,
                "content": message.content,
                "h_metadata": message.h_metadata,
                "workspace_name": workspace_name,
                "peer_name": message.peer_name,
                "token_count": message.token_count,
                "seq_in_session": message.seq_in_session,
            }
            for message in messages_to_clone
        ]

        insert_stmt = insert(models.Message).returning(models.Message)
        await db.execute(insert_stmt, new_messages)

    # Clone peers from original session to new session (including their configurations)
    stmt = select(models.SessionPeer).where(
        models.SessionPeer.tenant_id == models.scoped_tenant_id(),
        models.SessionPeer.workspace_name == workspace_name,
        models.SessionPeer.session_name == original_session_name,
    )
    result = await db.execute(stmt)
    session_peers = result.scalars().all()
    for session_peer in session_peers:
        new_session_peer = models.SessionPeer(
            session_name=new_session.name,
            peer_name=session_peer.peer_name,
            workspace_name=workspace_name,
            configuration=session_peer.configuration,
        )
        db.add(new_session_peer)

    await db.commit()
    emit(
        SessionCreatedEvent(
            workspace_name=workspace_name, session_name=new_session.name
        )
    )
    logger.debug("Session %s cloned successfully", original_session_name)

    # Cache will be populated on next read - read-through pattern
    return new_session


async def _lock_session_membership(
    db: AsyncSession, workspace_name: str, session_name: str
) -> None:
    """Serialize membership replaces and removes of one session until commit.

    A replace takes row locks on ``session_peers`` in two phases over different
    rows: it ends the memberships it does not name, then upserts the ones it
    does. Two replaces with disjoint peer sets, or a replace and a remove of rows
    it both ends and upserts, therefore lock in opposite orders and deadlock;
    ordering either phase cannot help. Both callers take this lock before any
    row lock in their transaction, so it never waits while holding one, and no
    other path takes it.

    Adding members doesn't take it. An add that writes only members who aren't
    active has no cycle with a replace. An add that rewrites an active member
    can cycle with one: an explicit ``joined_at`` for a member who is already
    active rewrites that row, and so does an add whose read of the current
    members is stale (a third writer rejoined one of them in between).

    A transaction-scoped advisory lock rather than a lock on the ``sessions``
    row: session and workspace deletion delete ``session_peers`` before the
    ``sessions`` row, and workspace deletion runs over active sessions, so a
    replace that locked the session row first would invert that order. That
    reason rests on deletion locking the ``sessions`` row last.

    Keyed on the tenant as well, since advisory locks are database-wide; the
    key is a stable hash, and a collision only serializes two unrelated
    sessions. Raises under ``MULTI_TENANT`` with no tenant bound, like every
    tenant-scoped read.
    """
    key = _session_membership_lock_key(workspace_name, session_name)
    await db.execute(select(func.pg_advisory_xact_lock(cast(key, BigInteger))))


async def lock_session_memberships(
    db: AsyncSession, workspace_name: str, session_names: Iterable[str]
) -> None:
    """Take the membership lock of each session, in sorted order.

    For a path outside this module that ends and adds memberships of sessions
    in one transaction; like the replace and the remove, it must take these
    before any row lock.
    """
    for session_name in sorted(set(session_names)):
        await _lock_session_membership(db, workspace_name, session_name)


async def count_session_observers(
    db: AsyncSession, workspace_name: str, session_name: str
) -> int:
    """The session's active members that observe others, scopes not counted.

    Scope memberships carry observe_others=True but don't count against
    `SESSION_OBSERVERS_LIMIT`: the limit bounds per-observer deriver fan-out for
    real peers, and a scope costs document rows, not LLM calls.
    """
    return (
        await db.scalar(
            select(func.count()).where(
                models.SessionPeer.session_name == session_name,
                models.SessionPeer.tenant_id == models.scoped_tenant_id(),
                models.SessionPeer.workspace_name == workspace_name,
                models.SessionPeer.left_at.is_(None),  # Only active peers
                models.SessionPeer.configuration["observe_others"].astext.cast(
                    Boolean
                ),  # Only observers
                ~exists(
                    select(models.Peer.id)
                    .where(models.Peer.workspace_name == workspace_name)
                    .where(models.Peer.name == models.SessionPeer.peer_name)
                    .where(scope_peer_clause())
                    .correlate(models.SessionPeer)
                ),
            )
        )
        or 0
    )


def _session_membership_lock_key(workspace_name: str, session_name: str) -> int:
    """The signed 64-bit advisory key for one session's membership lock."""
    name = json.dumps(
        ["session-membership", models.scoped_tenant_id(), workspace_name, session_name]
    )
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], signed=True)


async def _require_active_session(
    db: AsyncSession, workspace_name: str, session_name: str
) -> None:
    """Raise unless the session exists, isn't marked for deletion, and neither it
    nor its workspace is tombstoned (what ``get_session`` checks, uncached).

    Called by a replace or remove right after it takes the membership lock. It
    reads the database rather than the cache, so a write that waited on the lock
    sees a deletion committed meanwhile and writes nothing. Waiting is also why
    these writes end memberships at ``statement_timestamp()`` rather than
    ``now()``: ``now()`` is when the transaction began, which can be before a
    rejoin it waited on, so the membership would end before it started.
    """
    session = await db.scalar(
        select(models.Session)
        .where(models.Session.workspace_name == workspace_name)
        .where(models.Session.name == session_name)
        .where(models.Session.is_active == True)  # noqa: E712
        .where(live_session_row())
    )
    if session is None:
        raise ResourceNotFoundException(
            f"Session {session_name} not found in workspace {workspace_name}"
        )


async def remove_peers_from_session(
    db: AsyncSession,
    workspace_name: str,
    session_name: str,
    peer_names: set[str],
    *,
    _allow_scope_peers: bool = False,
) -> bool:
    """
    Remove specified peers from a session.

    Args:
        db: Database session
        workspace_name: Name of the workspace
        session_name: Name of the session
        peer_names: Set of peer names to remove from the session
        _allow_scope_peers: Internal. Set only by the scopes facade, which ends
            scope membership through this same path and must not be blocked by
            the guard below.

    Returns:
        True if peers were removed successfully

    Raises:
        ResourceNotFoundException: If the session does not exist
        ValidationException: If any named peer is a scope
    """
    await _lock_session_membership(db, workspace_name, session_name)
    await _require_active_session(db, workspace_name, session_name)

    # Scope membership is ended through the scopes routes, which also reconcile
    # the scope's copies. Rejected up front for a clear 422 rather than a silent
    # no-op — but this check alone is only advisory: under READ COMMITTED a scope
    # can be created between it and the UPDATE below.
    if not _allow_scope_peers:
        await reject_scope_peers(
            db,
            workspace_name,
            peer_names,
            action="Scope membership is managed via the scopes routes.",
        )

    # Soft delete specified session peers by setting left_at timestamp
    update_stmt = (
        update(models.SessionPeer)
        .where(
            models.SessionPeer.session_name == session_name,
            models.SessionPeer.tenant_id == models.scoped_tenant_id(),
            models.SessionPeer.workspace_name == workspace_name,
            models.SessionPeer.peer_name.in_(peer_names),
            models.SessionPeer.left_at.is_(None),  # Only update active peers
        )
        # The statement's time, not the transaction's: see _require_active_session.
        .values(left_at=func.statement_timestamp())
    )
    if not _allow_scope_peers:
        # Closes the window the advisory check above cannot: the exclusion is
        # evaluated by Postgres as part of the UPDATE, so a scope committed after
        # that check still cannot be detached here. Correlated rather than a join
        # so the statement stays a plain UPDATE.
        update_stmt = update_stmt.where(
            ~exists(
                select(models.Peer.id)
                .where(models.Peer.workspace_name == workspace_name)
                .where(models.Peer.name == models.SessionPeer.peer_name)
                .where(scope_peer_clause())
                .correlate(models.SessionPeer)
            )
        )
    await db.execute(update_stmt)

    await db.commit()
    return True


async def get_peers_from_session(
    workspace_name: str,
    session_name: str,
) -> Select[tuple[models.Peer]]:
    """
    Get all peers from a session.

    Args:
        db: Database session
        workspace_name: Name of the workspace
        session_name: Name of the session

    Scope peers are excluded: a scope's membership is the facade's internal
    observer wiring, and this is the generic peer surface. Listing them here
    would show a caller a peer named ``scope.<name>`` with ``observe_others``
    set, which is exactly the mechanic the facade exists to hide. Mirrors the
    ``kind``-less default of ``crud.peer.get_peers``; the scopes routes expose
    membership from the other direction.

    Returns:
        Paginated list of Peer objects in the session
    """
    # Get all active peers in the session (where left_at is NULL)
    return (
        select(models.Peer)
        .join(
            models.SessionPeer,
            and_(
                models.Peer.name == models.SessionPeer.peer_name,
                models.Peer.workspace_name == models.SessionPeer.workspace_name,
            ),
        )
        .where(models.SessionPeer.tenant_id == models.scoped_tenant_id())
        .where(models.SessionPeer.session_name == session_name)
        .where(models.Peer.workspace_name == workspace_name)
        .where(models.SessionPeer.left_at.is_(None))  # Only active peers
        .where(live_session_peer_row())
        # models.Peer is already in the FROM via the join above, so the clause
        # composes directly — no correlated exists() as in the SessionPeer-only
        # UPDATE statements elsewhere in this module.
        .where(~scope_peer_clause())
        # ai: pagination needs a total order; the unique id breaks joined_at ties
        .order_by(models.SessionPeer.joined_at.asc(), models.Peer.id.asc())
    )


async def is_peer_in_session(
    db: AsyncSession,
    workspace_name: str,
    session_name: str,
    peer_name: str,
) -> bool:
    """Return whether a peer is an active member of a session.

    Active membership means a `SessionPeer` row exists with `left_at IS NULL`.
    Used by the auth layer to grant a peer-scoped key read access to the
    sessions that peer belongs to.

    Args:
        db: Database session
        workspace_name: Name of the workspace
        session_name: Name of the session
        peer_name: Name of the peer

    Returns:
        True if the peer is currently a member of the session.
    """
    result = await db.scalar(
        select(models.SessionPeer.peer_name)
        .where(models.SessionPeer.tenant_id == models.scoped_tenant_id())
        .where(models.SessionPeer.workspace_name == workspace_name)
        .where(models.SessionPeer.session_name == session_name)
        .where(models.SessionPeer.peer_name == peer_name)
        .where(models.SessionPeer.left_at.is_(None))
        .where(live_session_peer_row())
        .limit(1)
    )
    return result is not None


async def get_session_peer_configuration(
    workspace_name: str,
    session_name: str,
) -> Select[tuple[str, dict[str, Any], dict[str, Any], bool]]:
    """
    Get configuration from both SessionPeer and Peer tables for all peers in a session.
    NOTE: does not filter for active peers. Will return peers that have left the session.

    Args:
        workspace_name: Name of the workspace
        session_name: Name of the session

    Returns:
        Select statement returning peer_name, peer_configuration, session_peer_configuration,
        and a boolean indicating if the peer is currently in the session
    """
    stmt: Select[tuple[str, dict[str, Any], dict[str, Any], bool]] = (
        select(
            models.Peer.name.label("peer_name"),
            models.Peer.configuration.label("peer_configuration"),
            models.SessionPeer.configuration.label("session_peer_configuration"),
            (models.SessionPeer.left_at.is_(None)).label("is_active"),
        )
        .join(
            models.SessionPeer,
            and_(
                models.Peer.tenant_id == models.SessionPeer.tenant_id,
                models.Peer.name == models.SessionPeer.peer_name,
                models.Peer.workspace_name == models.SessionPeer.workspace_name,
            ),
        )
        .where(live_session_peer_row())
        .where(models.SessionPeer.session_name == session_name)
        .where(models.Peer.workspace_name == workspace_name)
        .where(models.SessionPeer.tenant_id == models.scoped_tenant_id())
        .where(models.SessionPeer.workspace_name == workspace_name)
    )

    return stmt


async def set_peers_for_session(
    db: AsyncSession,
    workspace_name: str,
    session_name: str,
    peer_names: Mapping[str, schemas.SessionPeerConfig],
) -> list[models.SessionPeer]:
    """
    Replace a session's ordinary peer set with ``peer_names``.

    Active members keep their joined_at but take the incoming configuration:
    this is a replace, so the caller's map is the desired end state. Departed
    members rejoin with the incoming configuration. Scope memberships are
    preserved.

    Args:
        db: Database session
        workspace_name: Name of the workspace
        session_name: Name of the session
        peer_names: Mapping of peer names to session-level configuration

    Returns:
        List of SessionPeer objects for all peers in the session

    Raises:
        ResourceNotFoundException: If the session does not exist
        ObserverException: If the resulting peer set would exceed the observer
            limit
    """
    # No observer pre-check here: an already-active membership keeps its stored
    # configuration, so the incoming map is not what lands. Counting it would
    # reject a request that lowers the observer count as often as one that raises
    # it. _get_or_add_peers_to_session enforces the limit on the resulting rows.

    # Before the soft delete below: the replace's two write phases cannot be
    # ordered against another replace or remove of this session, only serialized.
    await _lock_session_membership(db, workspace_name, session_name)

    await _require_active_session(db, workspace_name, session_name)

    # Soft delete every *ordinary* active membership not in the incoming map.
    # Scope memberships are deliberately preserved: this route replaces the peers
    # the caller names, and a caller detaches a scope by simply *omitting* it from
    # an otherwise valid replacement map — never naming it, so no request-level
    # guard can see it. Without the exclusion a plain replacement silently
    # bypasses the facade that owns scope membership and its removal
    # reconciliation. Being part of the UPDATE, this holds regardless of the
    # request body or concurrent scope creation.
    update_stmt = (
        update(models.SessionPeer)
        .where(
            models.SessionPeer.session_name == session_name,
            models.SessionPeer.tenant_id == models.scoped_tenant_id(),
            models.SessionPeer.workspace_name == workspace_name,
            models.SessionPeer.left_at.is_(None),  # Only update active peers
            models.SessionPeer.peer_name.notin_(peer_names.keys()),
            ~exists(
                select(models.Peer.id)
                .where(models.Peer.workspace_name == workspace_name)
                .where(models.Peer.name == models.SessionPeer.peer_name)
                .where(scope_peer_clause())
                .correlate(models.SessionPeer)
            ),
        )
        # The statement's time, not the transaction's: see _require_active_session.
        .values(left_at=func.statement_timestamp())
    )
    await db.execute(update_stmt)

    # Get or create peers
    peers_result = await get_or_create_peers(
        db,
        workspace_name=workspace_name,
        peers=[schemas.PeerSpec(name=peer_name) for peer_name in peer_names],
    )
    _reject_resolved_scope_peers(peers_result.resource)

    # Add new peers to session. This route replaces the session's peer set, so the
    # incoming configuration is authoritative even for an already-active member.
    peers = await _get_or_add_peers_to_session(
        db,
        workspace_name=workspace_name,
        session_name=session_name,
        peer_names=peer_names,
        replace_config=True,
    )

    await db.commit()
    await peers_result.post_commit()
    return peers


async def upsert_session_peers(
    db: AsyncSession,
    workspace_name: str,
    session_name: str,
    peer_names: Mapping[str, schemas.SessionPeerConfig],
    *,
    fetch_after_upsert: bool = True,
) -> list[models.SessionPeer]:
    """Public wrapper around the session-peer membership upsert.

    Exists for other crud modules (currently the scopes facade in
    ``src/crud/scope.py``) that manage memberships directly, bypassing the
    route-level scope-peer guardrails. See ``_get_or_add_peers_to_session``
    for semantics.
    """
    return await _get_or_add_peers_to_session(
        db,
        workspace_name=workspace_name,
        session_name=session_name,
        peer_names=peer_names,
        fetch_after_upsert=fetch_after_upsert,
    )


async def _get_or_add_peers_to_session(
    db: AsyncSession,
    workspace_name: str,
    session_name: str,
    peer_names: Mapping[str, schemas.SessionPeerConfig],
    *,
    fetch_after_upsert: bool = True,
    replace_config: bool = False,
) -> list[models.SessionPeer]:
    """
    Upsert session-peer memberships for a session and optionally fetch the
    active memberships afterward.

    New peers are inserted, peers that previously left the session are rejoined,
    and already-active peers keep their existing joined_at unless the incoming
    configuration carries one, which always lands.

    An already-active peer also keeps its stored configuration unless
    ``replace_config`` is set: an add must not overwrite configuration it was
    never asked about, while a replace states the desired end state.

    The observer limit is checked against the rows the upsert actually produced,
    not against the incoming map, since under the add semantics the incoming map
    is not necessarily what lands.

    Args:
        db: Database session
        workspace_name: Name of the workspace
        session_name: Name of the session
        peer_names: Mapping of peer names to session-level configuration
        fetch_after_upsert: If True, query and return the active session peers
            after the upsert. If False, skip that read and return an empty list.
        replace_config: If True, an already-active membership takes the incoming
            configuration instead of keeping its stored one. Set by replace-style
            callers; leave False for add-style callers.

    Returns:
        Active SessionPeer objects after the upsert, or an empty list when the
        post-upsert fetch is skipped

    Raises:
        ObserverException: If the resulting active peer set would exceed the
            observer limit
    """
    # On an add, read before writing and write only the peers that are new or
    # rejoining: an active row would come out of the upsert unchanged, but
    # ON CONFLICT DO UPDATE still locks and rewrites it, so clients re-adding the
    # same peers to a session would queue on each other's row locks for nothing.
    # Skipping an active row on a stale read orders this add before a concurrent
    # removal; anything the read missed is still handled by the upsert below.
    # A replace writes every row: two replaces that each skipped the rows they
    # left unchanged could interleave into a state neither asked for.
    # A caller-supplied joined_at always lands, even on an active membership:
    # it is how an import backdates the peer_perspective window.
    explicit_joined_at = {
        peer_name: configuration.joined_at
        for peer_name, configuration in peer_names.items()
        if isinstance(configuration, schemas.SessionPeerConfigInput)
        and configuration.joined_at is not None
    }
    existing = (
        {
            row.peer_name: row
            for row in await db.execute(
                select(
                    models.SessionPeer.peer_name,
                    models.SessionPeer.left_at,
                    models.SessionPeer.configuration,
                ).where(
                    models.SessionPeer.session_name == session_name,
                    models.SessionPeer.tenant_id == models.scoped_tenant_id(),
                    models.SessionPeer.workspace_name == workspace_name,
                    models.SessionPeer.peer_name.in_(peer_names),
                )
            )
        }
        if peer_names and not replace_config
        else {}
    )
    # Sorted so concurrent upserts lock overlapping rows in the same order.
    peer_names = {
        peer_name: configuration
        for peer_name, configuration in sorted(peer_names.items())
        if replace_config
        or peer_name in explicit_joined_at
        or (row := existing.get(peer_name)) is None
        or row.left_at is not None
    }

    # Nothing to write: just return existing active session peers
    if not peer_names:
        if not fetch_after_upsert:
            return []
        select_stmt = select(models.SessionPeer).where(
            models.SessionPeer.session_name == session_name,
            models.SessionPeer.tenant_id == models.scoped_tenant_id(),
            models.SessionPeer.workspace_name == workspace_name,
            models.SessionPeer.left_at.is_(None),  # Only active peers
        )
        result = await db.execute(select_stmt)
        return list(result.scalars().all())

    # Scope memberships carry observe_others=True but do not count against the
    # limit. The limit bounds per-observer deriver fan-out for real peers; a scope
    # costs document rows, not LLM calls, and counting them would
    # cap scopes-per-session at SESSION_OBSERVERS_LIMIT and surface as an
    # observer-shaped 400 through a facade that hides observers entirely.
    # Resolved up front because the limit check below gates on whether this
    # request asks for a *non-scope* observer.
    scopes_being_added = await scope_peer_names(db, workspace_name, peer_names.keys())

    # Use upsert to handle both new peers and rejoining peers
    stmt = pg_insert(models.SessionPeer).values(
        [
            {
                "session_name": session_name,
                "peer_name": peer_name,
                "workspace_name": workspace_name,
                "joined_at": explicit_joined_at.get(peer_name, func.now()),
                "left_at": None,
                "configuration": configuration.model_dump(),
            }
            for peer_name, configuration in peer_names.items()
        ]
    )

    # On conflict, rejoin departed peers. Unless the caller supplied one,
    # joined_at survives on an active membership -- advancing it would move the
    # peer_perspective search window past messages the peer was present for
    # (issue #940).
    #
    # Configuration depends on the caller's semantics. An add ("ensure this peer
    # is here") must not silently overwrite a config it never asked about, so an
    # active membership keeps its stored one. A replace ("these are the session's
    # peers, configured thus") states a desired end state, so the incoming config
    # wins -- otherwise PUT /peers could never change the configuration of a peer
    # already in the session.
    stmt = stmt.on_conflict_do_update(
        # region ai
        # tenant_id leads the composite PK, so it must be in the conflict
        # target — otherwise there is no matching unique constraint.
        # endregion
        index_elements=["tenant_id", "session_name", "peer_name", "workspace_name"],
        set_={
            "joined_at": case(
                (
                    or_(
                        models.SessionPeer.left_at.is_not(None),
                        models.SessionPeer.peer_name.in_(list(explicit_joined_at)),
                    ),
                    stmt.excluded.joined_at,
                ),
                else_=models.SessionPeer.joined_at,
            ),
            "left_at": None,
            "configuration": stmt.excluded.configuration
            if replace_config
            else case(
                (models.SessionPeer.left_at.is_not(None), stmt.excluded.configuration),
                else_=models.SessionPeer.configuration,
            ),
        },
    )
    await db.execute(stmt)

    # Enforce the observer limit on the resulting rows rather than predicting them.
    # Under add semantics an already-active membership keeps its stored
    # configuration (see the CASE above), so the incoming config is not what lands
    # and cannot be counted: predicting from it silently undercounts preserved
    # observers and lets a session grow past the limit indefinitely by re-sending
    # its current observers at a lower config alongside new ones. Counting after
    # the upsert is correct under both configuration semantics and cannot desync
    # from those branches. Raising here rolls the upsert back: ObserverException
    # is never caught, and both get_db and tracked_db roll back on exception.
    #
    # Gated on the request actually writing a non-scope observer so that a
    # session already over the limit keeps behaving as it does today: it can
    # still take non-observers, scope attachments and no-op re-adds, and only a
    # request that would make it worse is rejected.
    if any(
        config.observe_others
        for peer_name, config in peer_names.items()
        if peer_name not in scopes_being_added
    ):
        observer_count = await count_session_observers(db, workspace_name, session_name)
        if observer_count > settings.SESSION_OBSERVERS_LIMIT:
            raise ObserverException(session_name, observer_count)

    if not fetch_after_upsert:
        return []

    # Return all active session peers after the upsert
    select_stmt = select(models.SessionPeer).where(
        models.SessionPeer.session_name == session_name,
        models.SessionPeer.tenant_id == models.scoped_tenant_id(),
        models.SessionPeer.workspace_name == workspace_name,
        models.SessionPeer.left_at.is_(None),  # Only active peers
    )
    result = await db.execute(select_stmt)
    return list(result.scalars().all())


async def get_peer_config(
    db: AsyncSession,
    workspace_name: str,
    session_name: str,
    peer_id: str,
) -> schemas.SessionPeerConfig:
    """
    Get the configuration for a peer in a session.


    Args:
        db: Database session
        workspace_name: Name of the workspace
        session_name: Name of the session
        peer_id: Name of the peer


    Returns:
        Configuration for the peer

    Raises:
        ResourceNotFoundException: If the session or peer does not exist
        ValidationException: If the peer is a scope
    """
    # A scope's membership config belongs to the facade, not the caller — the
    # write path refuses it in set_peer_config below, and reading it back is the
    # same internal wiring by another route. Checked on the resolved row, so a
    # legacy peer merely occupying the reserved name keeps working.
    _reject_resolved_scope_peers([await get_peer(db, workspace_name, peer_id)])

    # Get row from session_peer table
    stmt = select(models.SessionPeer).where(
        models.SessionPeer.tenant_id == models.scoped_tenant_id(),
        models.SessionPeer.workspace_name == workspace_name,
        models.SessionPeer.session_name == session_name,
        models.SessionPeer.peer_name == peer_id,
        live_session_peer_row(),
    )
    result = await db.execute(stmt)
    session_peer = result.scalar_one_or_none()

    if session_peer is None:
        raise ResourceNotFoundException(
            f"Session peer {peer_id} not found in session {session_name} in workspace {workspace_name}"
        )

    return schemas.SessionPeerConfig(**session_peer.configuration)


async def set_peer_config(
    db: AsyncSession,
    workspace_name: str,
    session_name: str,
    peer_name: str,
    config: schemas.SessionPeerConfig,
) -> None:
    """
    Set the configuration for a specific peer in a session.

    Args:
        db: Database session
        workspace_name: Name of the workspace
        session_name: Name of the session
        peer_name: Name of the peer
        config: The peer configuration to set

    Raises:
        ObserverException: If the update would exceed the observer limit
        ValidationException: If the peer is a scope
    """
    # First, get the session and peer to ensure they exist
    await get_session(db, session_name, workspace_name)
    peer = await get_peer(db, workspace_name, peer_name)

    # A scope's membership config is the facade's, not the caller's: setting
    # observe_others=false silently stops all fan-out into the scope, and
    # observe_me=true makes Honcho form a representation *of* a scope, which
    # never happens by design. Checked on the row just resolved above, so there
    # is no check-then-use window and no extra query.
    _reject_resolved_scope_peers([peer])

    # Check if a SessionPeer entry already exists
    stmt = (
        select(models.SessionPeer)
        .where(models.SessionPeer.session_name == session_name)
        .where(models.SessionPeer.peer_name == peer_name)
        .where(models.SessionPeer.tenant_id == models.scoped_tenant_id())
        .where(models.SessionPeer.workspace_name == workspace_name)
    )
    result = await db.execute(stmt)
    session_peer = result.scalar_one_or_none()

    # Check if this update would exceed observer limits
    if config.observe_others:
        # Check if peer is already an observer
        is_currently_observer = (
            session_peer.configuration.get("observe_others", False)
            if session_peer and session_peer.configuration
            else False
        )

        # Only need to check limit if peer is becoming a new observer
        if not is_currently_observer:
            # Use a single efficient query to count existing observers
            existing_observers_stmt = select(func.count()).where(
                models.SessionPeer.session_name == session_name,
                models.SessionPeer.tenant_id == models.scoped_tenant_id(),
                models.SessionPeer.workspace_name == workspace_name,
                models.SessionPeer.left_at.is_(None),  # Only active peers
                models.SessionPeer.peer_name
                != peer_name,  # Exclude the peer being updated
                models.SessionPeer.configuration["observe_others"].astext.cast(
                    Boolean
                ),  # Only observers
            )
            result = await db.execute(existing_observers_stmt)
            observer_count = result.scalar() or 0

            # Add one for this peer becoming an observer
            observer_count += 1

            if observer_count > settings.SESSION_OBSERVERS_LIMIT:
                raise ObserverException(session_name, observer_count)

    update_data = config.model_dump(exclude_none=True)

    if session_peer:
        # Update existing configuration
        if session_peer.configuration:
            # Create a new dictionary and update it to ensure SQLAlchemy tracks the change
            new_config = session_peer.configuration.copy()
            new_config.update(update_data)
            session_peer.configuration = new_config
        else:
            session_peer.configuration = update_data
    else:
        # Create a new SessionPeer entry
        session_peer = models.SessionPeer(
            session_name=session_name,
            peer_name=peer_name,
            workspace_name=workspace_name,
            configuration=update_data,
        )
        db.add(session_peer)

    if (
        isinstance(config, schemas.SessionPeerConfigInput)
        and config.joined_at is not None
    ):
        session_peer.joined_at = config.joined_at

    await db.commit()
