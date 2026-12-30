"""CRUD helpers for workspace records and workspace deletion checks."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from logging import getLogger
from typing import Any

from cashews import NOT_NONE
from sqlalchemy import Select, delete, func, select, true
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import make_transient_to_detached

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
from src.crud.deriver import (
    active_queue_session_match,
    delete_queue_items_and_claims,
)
from src.crud.dream_history import delete_workspace_history
from src.crud.ingest_fence import take_workspace_fence
from src.crud.lifecycle import (
    live_message_row,
    live_peer_row,
    live_session_row,
    live_workspace_row,
)
from src.crud.write_receipt import erase_deleted_session_receipts
from src.exceptions import (
    ConflictException,
    DisabledException,
    ResourceNotFoundException,
)
from src.telemetry.events import WorkspaceCreatedEvent, emit
from src.utils.filter import apply_filter
from src.utils.path_params import schema_from_path
from src.utils.search import bound_search_statement
from src.utils.types import GetOrCreateResult
from src.vector_store import get_external_vector_store

logger = getLogger(__name__)


@dataclass
class WorkspaceDeletionResult:
    """Result of a workspace deletion including cascade counts."""

    workspace: schemas.Workspace
    peers_deleted: int
    sessions_deleted: int
    messages_deleted: int
    conclusions_deleted: int


# region ai
# Keep v2 (and the same on the session/peer/collection templates, which share
# this prefix so delete_workspace's delete_match still sweeps them): the cached
# dicts deliberately match the previous release's, without tenant_id, which
# models.with_cached_tenant restores on read. A version bump would split the
# cache between releases during a rolling deploy, so neither would clear the
# other's entries on write.
# endregion
WORKSPACE_CACHE_KEY_TEMPLATE = "v2:workspace:{workspace_name}"
WORKSPACE_LOCK_PREFIX = f"{cache_prefix_namespace()}:lock:v2"


# auto_enabled_at has its own entry, under the workspace key so delete_workspace's
# delete_match clears it too. Putting it in the workspace entry would change that
# entry's format: a release whose model has no auto_enabled_at couldn't rebuild
# it, and an entry that release wrote would read as auto off. The entry is keyed
# by the workspace's immutable id as well as its name: the flag never changes
# within one workspace's life, so an entry needs no invalidation, and one a
# read filled for a deleted workspace can't answer for a new workspace that
# reuses the name.
WORKSPACE_AUTO_CACHE_KEY_TEMPLATE = (
    WORKSPACE_CACHE_KEY_TEMPLATE + ":auto:{workspace_id}"
)


def _cached_row(workspace: models.Workspace) -> dict[str, Any]:
    """A workspace as the dict the workspace cache stores."""
    return {
        "id": workspace.id,
        "name": workspace.name,
        "h_metadata": workspace.h_metadata,
        "internal_metadata": workspace.internal_metadata,
        "configuration": workspace.configuration,
        "created_at": workspace.created_at,
    }


@fallback_on_cache_error
@cache(
    key=WORKSPACE_AUTO_CACHE_KEY_TEMPLATE,
    ttl=f"{settings.CACHE.DEFAULT_TTL_SECONDS}s",
    prefix=cache_prefix_namespace(),
    condition=NOT_NONE,
    protected=False,  # in-flight task keys omit the tenant prefix the backend middleware adds
)
async def _fetch_auto_enabled_at(
    db: AsyncSession, workspace_name: str, workspace_id: str
) -> dict[str, Any] | None:
    """`{"auto_enabled_at": ...}` for the workspace, or None if there's none."""
    row = (
        await db.execute(
            select(models.Workspace.auto_enabled_at).where(
                models.Workspace.tenant_id == models.scoped_tenant_id(),
                models.Workspace.name == workspace_name,
                models.Workspace.id == workspace_id,
                live_workspace_row(),
            )
        )
    ).first()
    return None if row is None else {"auto_enabled_at": row[0]}


async def _from_cached_row(db: AsyncSession, data: dict[str, Any]) -> models.Workspace:
    """Rebuild a workspace from its cached dict, detached, ready to merge."""
    auto = await _fetch_auto_enabled_at(db, data["name"], data["id"])
    obj = models.Workspace(
        **models.with_cached_tenant(data),
        auto_enabled_at=auto["auto_enabled_at"] if auto else None,
    )
    make_transient_to_detached(obj)
    return obj


def workspace_cache_key(workspace_name: str) -> str:
    """Generate cache key for workspace."""
    return (
        cache_key_namespace()
        + ":"
        + WORKSPACE_CACHE_KEY_TEMPLATE.format(workspace_name=workspace_name)
    )


@fallback_on_cache_error
@cache(
    key=WORKSPACE_CACHE_KEY_TEMPLATE,
    ttl=f"{settings.CACHE.DEFAULT_TTL_SECONDS}s",
    prefix=cache_prefix_namespace(),
    condition=NOT_NONE,
    protected=False,  # in-flight task keys omit the tenant prefix the backend middleware adds
)
@cache.locked(
    key=WORKSPACE_CACHE_KEY_TEMPLATE,
    ttl=f"{settings.CACHE.DEFAULT_LOCK_TTL_SECONDS}s",
    prefix=WORKSPACE_LOCK_PREFIX,
    check_interval=settings.CACHE.LOCK_WAIT_CHECK_INTERVAL_SECONDS,
)
async def _fetch_workspace(
    db: AsyncSession, workspace_name: str
) -> dict[str, Any] | None:
    """Fetch a workspace as a plain dict, served from cache when present."""
    return await _select_workspace(db, workspace_name)


async def _select_workspace(
    db: AsyncSession, workspace_name: str
) -> dict[str, Any] | None:
    """Read a workspace straight from the database, bypassing the cache."""
    obj = await db.scalar(
        select(models.Workspace).where(
            models.Workspace.name == workspace_name, live_workspace_row()
        )
    )
    if obj is None:
        return None
    return _cached_row(obj)


async def _existing_workspace_result(
    db: AsyncSession, data: dict[str, Any], *, auto: bool = False
) -> GetOrCreateResult[models.Workspace]:
    """Reconstruct a workspace from its fetched dict and merge it into the session.

    Raises:
        ConflictException: `auto` was asked for and the workspace isn't auto. A
            workspace is auto only if it was created that way.
    """
    existing_workspace = await db.merge(await _from_cached_row(db, data), load=False)
    if auto and existing_workspace.auto_enabled_at is None:
        raise ConflictException(
            f"Workspace {existing_workspace.name} exists and isn't an auto"
            + " workspace. A workspace is auto only if it is created with"
            + " auto: true; use a new workspace name."
        )
    return GetOrCreateResult(existing_workspace, created=False)


async def get_or_create_workspace(
    db: AsyncSession,
    workspace: schemas.WorkspaceCreate,
) -> GetOrCreateResult[models.Workspace]:
    """
    Get an existing workspace or create a new one if it doesn't exist.

    Args:
        db: Database session
        workspace: Workspace creation schema

    Returns:
        GetOrCreateResult containing the workspace and whether it was created

    Raises:
        ConflictException: If we fail to get or create the workspace, or
            `auto` is asked for on an existing workspace that isn't auto
        DisabledException: a new workspace is asked for as `auto` and auto
            workspaces are off
    """

    if not workspace.name:
        raise ValueError("Workspace name must be provided")
    # Check if workspace already exists
    data = await _fetch_workspace(db, workspace.name)
    if data is not None:
        logger.debug("Found existing workspace: %s", workspace.name)
        return await _existing_workspace_result(db, data, auto=workspace.auto)

    # Workspace doesn't exist, create a new one. Only creating one auto is
    # refused when the setting is off: SDK clients made with `auto=True` send it
    # on every ensure-workspace call, and an existing auto workspace must keep
    # answering them.
    if workspace.auto and not settings.EXPERIMENTAL.is_on("auto_workspaces"):
        raise DisabledException(
            "Auto workspaces are off on this server. They're experimental: a"
            + " self-hosted server turns them on with EXPERIMENTAL_AUTO_WORKSPACES_ENABLED=true."
        )
    honcho_workspace = models.Workspace(
        name=workspace.name,
        h_metadata=workspace.metadata,
        configuration=workspace.configuration.model_dump(exclude_none=True),
        auto_enabled_at=datetime.now(UTC) if workspace.auto else None,
    )
    try:
        async with db.begin_nested():
            db.add(honcho_workspace)
        logger.debug("Workspace created successfully: %s", workspace.name)

        # Capture cache data eagerly so the closure holds a plain dict, not the ORM object
        _cache_key = workspace_cache_key(workspace.name)
        _cache_data = _cached_row(honcho_workspace)

        async def _after_commit():
            await safe_cache_set(
                _cache_key,
                _cache_data,
                expire=settings.CACHE.DEFAULT_TTL_SECONDS,
            )
            emit(WorkspaceCreatedEvent(workspace_name=workspace.name))

        return GetOrCreateResult(
            honcho_workspace, created=True, on_commit=_after_commit
        )
    except IntegrityError:
        # The unique violation means another transaction created the row, so
        # read it straight from the database. The cached `_fetch_workspace` can
        # answer None here without querying, which used to turn the lost race
        # into a 409.
        data = await _select_workspace(db, workspace.name)
        if data is None:
            raise ConflictException(
                f"Unable to create or get workspace: {workspace.name}"
            ) from None
        return await _existing_workspace_result(db, data, auto=workspace.auto)


async def get_all_workspaces(
    filters: dict[str, Any] | None = None,
    reverse: bool = False,
) -> Select[tuple[models.Workspace]]:
    """
    Get all workspaces.

    Args:
        filters: Filter the workspaces by a dictionary of metadata
        reverse: Whether to reverse the default creation order
    """
    stmt = select(models.Workspace).where(live_workspace_row())
    stmt = apply_filter(stmt, models.Workspace, filters)
    if reverse:
        stmt = stmt.order_by(
            models.Workspace.created_at.desc(), models.Workspace.id.desc()
        )
    else:
        stmt = stmt.order_by(
            models.Workspace.created_at.asc(), models.Workspace.id.asc()
        )
    return stmt


async def get_workspace_uncached(
    db: AsyncSession, workspace_name: str
) -> models.Workspace:
    """Get an existing workspace straight from the database, never the cache.

    For a transaction that may have created the workspace: a cached copy of an
    uncommitted row would outlive a rollback.

    Raises:
        ResourceNotFoundException: If the workspace does not exist
    """
    workspace = await db.scalar(
        select(models.Workspace).where(
            models.Workspace.name == workspace_name, live_workspace_row()
        )
    )
    if workspace is None:
        raise ResourceNotFoundException(f"Workspace {workspace_name} not found")
    return workspace


async def get_workspace(
    db: AsyncSession,
    workspace_name: str,
) -> models.Workspace:
    """
    Get an existing workspace.

    Args:
        db: Database session
        workspace_name: Name of the workspace

    Returns:
        The workspace if found or created

    Raises:
        ResourceNotFoundException: If the workspace does not exist
    """
    data = await _fetch_workspace(db, workspace_name)

    if data is None:
        raise ResourceNotFoundException(f"Workspace {workspace_name} not found")

    # Reconstruct ORM object from cached dict and merge into session
    existing_workspace = await db.merge(await _from_cached_row(db, data), load=False)

    return existing_workspace


async def update_workspace(
    db: AsyncSession, workspace_name: str, workspace: schemas.WorkspaceUpdate
) -> models.Workspace:
    """
    Get or create a workspace, then apply metadata and configuration updates.

    Provided metadata and configuration objects replace their current values.
    An empty configuration clears explicit workspace settings; omitted or null
    fields leave the corresponding values unchanged.

    Args:
        db: Database session
        workspace_name: Name of the workspace
        workspace: Workspace update schema

    Returns:
        The updated workspace

    Raises:
        ConflictException: If concurrent creation prevents fetching or creating
            the workspace
    """
    ws_result = await get_or_create_workspace(
        db,
        schema_from_path(
            schemas.WorkspaceCreate,
            "workspace_id",
            workspace_name,
            metadata=workspace.metadata or {},  # Provide empty dict if metadata is None
        ),
    )
    honcho_workspace: models.Workspace = ws_result.resource

    # Track if anything changed
    needs_update = False

    if (
        workspace.metadata is not None
        and honcho_workspace.h_metadata != workspace.metadata
    ):
        honcho_workspace.h_metadata = workspace.metadata
        needs_update = True

    if workspace.configuration is not None:
        configuration = workspace.configuration.model_dump(exclude_none=True)
        if honcho_workspace.configuration != configuration:
            honcho_workspace.configuration = configuration
            needs_update = True

    # Early exit if unchanged
    if not needs_update:
        await db.commit()
        await ws_result.post_commit()
        logger.debug("Workspace %s unchanged, skipping update", workspace_name)
        return honcho_workspace

    await db.commit()
    await ws_result.post_commit()

    # Only invalidate if we actually updated
    cache_key = workspace_cache_key(workspace_name)
    await safe_cache_delete(cache_key)

    logger.debug("Workspace with id %s updated successfully", honcho_workspace.id)
    return honcho_workspace


async def check_no_active_sessions(db: AsyncSession, workspace_name: str) -> None:
    """
    Verify that a workspace has no active sessions.

    Args:
        db: Database session
        workspace_name: Name of the workspace

    Raises:
        ConflictException: If active sessions exist in the workspace
    """
    # The subquery selects an entity column, thus the tenant predicate hook
    # (models._add_tenant_predicate) adds tenant_id to it. A bare exists() has
    # no entity.
    has_active_sessions: bool = bool(
        await db.scalar(
            select(
                select(models.Session.id)
                .where(
                    models.Session.workspace_name == workspace_name,
                    models.Session.is_active == True,  # noqa: E712
                )
                .exists()
            )
        )
    )
    if has_active_sessions:
        raise ConflictException(
            f"Cannot delete workspace '{workspace_name}': active session(s) remain. Delete all sessions first."
        )


async def delete_workspace(
    db: AsyncSession, workspace_name: str
) -> WorkspaceDeletionResult:
    """
    Delete a workspace.

    Args:
        db: Database session
        workspace_name: Name of the workspace

    Returns:
        WorkspaceDeletionResult containing a snapshot of the deleted workspace
        and cascade counts for deleted resources
    """
    logger.warning("Deleting workspace %s", workspace_name)
    stmt = select(models.Workspace).where(models.Workspace.name == workspace_name)
    result = await db.execute(stmt)
    honcho_workspace = result.scalar_one_or_none()

    if honcho_workspace is None:
        logger.warning("Workspace %s not found", workspace_name)
        raise ResourceNotFoundException()

    # NOTE: No active session check here — that gate lives in the router.
    # This crud method is called by the background worker, where a session
    # could have been created after the user's request was accepted (202).
    # The deletion should proceed and cascade-delete any new sessions.

    # Create a snapshot of the workspace data before deletion
    workspace_snapshot = schemas.Workspace(
        name=honcho_workspace.name,
        id=honcho_workspace.id,
        h_metadata=honcho_workspace.h_metadata,
        configuration=honcho_workspace.configuration,
        created_at=honcho_workspace.created_at,
    )

    # Count resources before deletion for telemetry. A count(*) names its model
    # in select_from, thus the tenant predicate hook adds tenant_id to it.
    peers_count = int(
        await db.scalar(
            select(func.count(models.Peer.id)).where(
                models.Peer.workspace_name == workspace_name
            )
        )
        or 0
    )
    sessions_count = int(
        await db.scalar(
            select(func.count())
            .select_from(models.Session)
            .where(models.Session.workspace_name == workspace_name)
        )
        or 0
    )
    messages_count = int(
        await db.scalar(
            select(func.count())
            .select_from(models.Message)
            .where(models.Message.workspace_name == workspace_name)
        )
        or 0
    )
    conclusions_count = int(
        await db.scalar(
            select(func.count(models.Document.id)).where(
                models.Document.workspace_name == workspace_name
            )
        )
        or 0
    )

    # order is important here.
    # delete queue items referencing this workspace first
    # then the active queue sessions on their work units (using work_unit_key parsing)

    # then embeddings
    # then documents
    # then collections
    # then messages

    # then webhook endpoints
    # then dream history
    # then session_peers
    # then sessions
    # then peers
    # then workspace

    try:
        # The ingest fence first, exclusive, before any row lock: every ingest
        # transaction in this workspace finishes first, and none starts until this
        # deletion commits, so the ingest rows deleted below are all of them.
        await take_workspace_fence(db, workspace_name, mode="exclusive")

        # Queue items, then the claim rows on their work units (the helper
        # carries the lock order). workspace_name is only unique per tenant
        # (every tenant has a "default" workspace) and queue is deliberately
        # not under RLS (see _RLS_REQUIRED_TABLES), so the helper pins the
        # queue rows to the ambient tenant, flag-aware; the claim match is
        # flag-aware and tenant-pinned too (rationale on each helper).
        #
        # The second delete catches queue items that reference messages in
        # this workspace (handles race condition where deriver creates new
        # queue items). messages is under RLS, so that subquery is already
        # tenant-scoped, but message ids are unique only within a tenant, so
        # the tenant pin applies there as well.
        message_ids_subquery = select(models.Message.id).where(
            models.Message.workspace_name == workspace_name
        )
        await delete_queue_items_and_claims(
            db,
            [
                [models.QueueItem.workspace_name == workspace_name],
                [models.QueueItem.message_id.in_(message_ids_subquery)],
            ],
            active_queue_session_match(workspace_name),
        )

        # The workspace's ingest records and bindings. These tables have no
        # foreign keys (src/models.py), so nothing else removes them; they go
        # after the queue sweep, matching the ingest enqueuer's
        # queue-then-ingest-rows order.
        tenant_id = models.scoped_tenant_id()
        for ingest_model in (
            models.IngestRecord,
            models.IngestSessionBinding,
            models.IngestPeerBinding,
            models.IngestSuggestion,
            models.IngestDecision,
            models.IngestSyncState,
            models.IngestDerivedSource,
        ):
            await db.execute(
                delete(ingest_model).where(
                    ingest_model.tenant_id == tenant_id,
                    ingest_model.workspace_name == workspace_name,
                )
            )

        # Get all collections for this workspace to delete their vector namespaces
        collections_result = await db.execute(
            select(models.Collection).where(
                models.Collection.workspace_name == workspace_name
            )
        )
        collections = collections_result.scalars().all()

        await db.execute(
            delete(models.MessageEmbedding).where(
                models.MessageEmbedding.workspace_name == workspace_name
            )
        )
        # Memberships before documents, in the order a scope_removal task
        # takes them; see delete_session.
        await db.execute(
            delete(models.SessionPeer).where(
                models.SessionPeer.tenant_id == models.scoped_tenant_id(),
                models.SessionPeer.workspace_name == workspace_name,
            )
        )
        await db.execute(
            delete(models.Document).where(
                models.Document.workspace_name == workspace_name
            )
        )
        await db.execute(
            delete(models.Collection).where(
                models.Collection.workspace_name == workspace_name
            )
        )
        await db.execute(
            delete(models.Message).where(
                models.Message.workspace_name == workspace_name
            )
        )

        await db.execute(
            delete(models.WebhookEndpoint).where(
                models.WebhookEndpoint.workspace_name == workspace_name
            )
        )
        await db.execute(
            delete(models.Peer).where(models.Peer.workspace_name == workspace_name)
        )
        # After the documents and peers: a dream locks the document or peer it
        # changes before its run. Before the sessions: session deletion takes
        # its history before its session row.
        await delete_workspace_history(db, workspace_name)
        await db.execute(
            delete(models.Session).where(
                models.Session.workspace_name == workspace_name
            )
        )
        await db.delete(honcho_workspace)
        await db.commit()

        # After the commit, in transactions of their own (see the helper). Best
        # effort: the workspace is gone either way, and the queue cleanup erases
        # a receipt left unerased.
        try:
            await erase_deleted_session_receipts(db, workspace_name=workspace_name)
        except Exception:
            await db.rollback()
            logger.warning(
                "Failed to erase the write receipts of deleted workspace %s",
                workspace_name,
                exc_info=True,
            )

        # Delete vector store namespaces for this workspace
        external_vector_store = get_external_vector_store()

        # Delete message embeddings namespace for this workspace
        if external_vector_store:
            message_namespace = await external_vector_store.get_vector_namespace(
                "message", workspace_name
            )
            try:
                await external_vector_store.delete_namespace(message_namespace)
                logger.debug(
                    "Deleted message embeddings namespace %s for workspace %s",
                    message_namespace,
                    workspace_name,
                )
            except Exception as e:
                logger.warning(
                    "Failed to delete message embeddings namespace %s: %s",
                    message_namespace,
                    e,
                )

            # Delete document embeddings namespaces for each collection
            for collection in collections:
                doc_namespace = await external_vector_store.get_vector_namespace(
                    "document",
                    workspace_name,
                    collection.observer,
                    collection.observed,
                )
                try:
                    await external_vector_store.delete_namespace(doc_namespace)
                    logger.debug(
                        "Deleted document namespace %s for collection %s/%s",
                        doc_namespace,
                        collection.observer,
                        collection.observed,
                    )
                except Exception as e:
                    logger.warning(
                        "Failed to delete document namespace %s: %s",
                        doc_namespace,
                        e,
                    )

        cache_key = workspace_cache_key(workspace_name)
        workspace_pattern = f"{cache_key}*"
        await cache.delete_match(workspace_pattern)

        logger.debug("Workspace %s deleted", workspace_name)
    except Exception:
        logger.exception(
            "Failed to delete workspace %s",
            workspace_name,
        )
        await db.rollback()
        raise

    return WorkspaceDeletionResult(
        workspace=workspace_snapshot,
        peers_deleted=peers_count,
        sessions_deleted=sessions_count,
        messages_deleted=messages_count,
        conclusions_deleted=conclusions_count,
    )


@dataclass
class WorkspaceStats:
    """Workspace-level aggregate statistics."""

    peer_count: int
    session_count: int
    message_count: int
    oldest_message_at: datetime | None
    newest_message_at: datetime | None


@dataclass
class ActivePeer:
    """A peer with activity metrics."""

    name: str
    message_count: int
    last_message_at: datetime | None


async def get_workspace_stats(
    db: AsyncSession,
    workspace_name: str,
    session_names: Sequence[str] | None = None,
) -> WorkspaceStats:
    """Get aggregate statistics for a workspace.

    Scope peers are excluded from ``peer_count``. When ``session_names`` is
    provided, counts are restricted to that allowlist (empty → zeros).
    """
    from src.crud.peer import scope_peer_clause

    if session_names is not None and not session_names:
        return WorkspaceStats(
            peer_count=0,
            session_count=0,
            message_count=0,
            oldest_message_at=None,
            newest_message_at=None,
        )

    msg_filters = [models.Message.workspace_name == workspace_name, live_message_row()]
    if session_names is not None:
        msg_filters.append(models.Message.session_name.in_(session_names))
        peer_count = int(
            await db.scalar(
                select(func.count(func.distinct(models.Message.peer_name)))
                .select_from(models.Message)
                .join(
                    models.Peer,
                    (models.Peer.workspace_name == models.Message.workspace_name)
                    & (models.Peer.name == models.Message.peer_name),
                )
                .where(*msg_filters, live_peer_row(), ~scope_peer_clause())
            )
            or 0
        )
        session_count = int(
            await db.scalar(
                select(func.count())
                .select_from(models.Session)
                .where(
                    models.Session.workspace_name == workspace_name,
                    models.Session.name.in_(session_names),
                    live_session_row(),
                )
            )
            or 0
        )
    else:
        peer_count = int(
            await db.scalar(
                select(func.count(models.Peer.id)).where(
                    models.Peer.workspace_name == workspace_name,
                    live_peer_row(),
                    ~scope_peer_clause(),
                )
            )
            or 0
        )
        session_count = int(
            await db.scalar(
                select(func.count())
                .select_from(models.Session)
                .where(
                    models.Session.workspace_name == workspace_name,
                    live_session_row(),
                )
            )
            or 0
        )

    # region ai
    # count(*), not count(id): id is not in ix_messages_peer_lookup, so counting
    # it forces a heap fetch per row. Under MULTI_TENANT (RLS supplies the
    # leading tenant_id), count(*) lets the (tenant_id, workspace_name,
    # peer_name, created_at) index answer count/min/max on its own when no
    # session allowlist applies, with heap visits only for pages not yet
    # all-visible. Same result: id is NOT NULL.
    # endregion
    msg_row = (
        await db.execute(
            select(
                func.count(),
                func.min(models.Message.created_at),
                func.max(models.Message.created_at),
            ).where(*msg_filters)
        )
    ).one()
    message_count = int(msg_row[0] or 0)
    oldest_message_at = msg_row[1]
    newest_message_at = msg_row[2]

    return WorkspaceStats(
        peer_count=peer_count,
        session_count=session_count,
        message_count=message_count,
        oldest_message_at=oldest_message_at,
        newest_message_at=newest_message_at,
    )


# Activity window for get_active_peers. Bounds the per-peer aggregation
# (which runs on the workspace-chat request path) so it never scans a large
# workspace's full message history; peers idle longer than this still appear
# via the Peer outer join, with zero count and no last-active date.
ACTIVE_PEER_WINDOW_DAYS = 90


async def get_active_peers(
    db: AsyncSession,
    workspace_name: str,
    limit: int = 20,
    sort_by: str = "recent_activity",
    session_names: Sequence[str] | None = None,
) -> list[ActivePeer]:
    """Get the most active peers in a workspace.

    Activity is measured over the trailing ACTIVE_PEER_WINDOW_DAYS days.
    Scope peers are excluded. When ``session_names`` is provided, only peers
    with messages in that allowlist are returned (empty → no peers).
    """
    from src.crud.peer import scope_peer_clause

    if limit <= 0:
        return []
    if session_names is not None and not session_names:
        return []
    limit = min(limit, 50)

    window_start = datetime.now(UTC) - timedelta(days=ACTIVE_PEER_WINDOW_DAYS)

    msg_filters = [
        models.Message.workspace_name == workspace_name,
        models.Message.created_at >= window_start,
        live_message_row(),
    ]
    if session_names is not None:
        msg_filters.append(models.Message.session_name.in_(session_names))

    # Messages per peer within the activity window, computed once. MATERIALIZED
    # keeps Postgres from running the aggregation again for every peer row: on a
    # workspace the planner has no statistics for (a new tenant or workspace),
    # it estimates one peer, puts the aggregation on the inner side of a nested
    # loop, and reruns it once per peer, which is quadratic in the workspace.
    subq = (
        select(
            models.Message.peer_name,
            func.count().label("msg_count"),
            func.max(models.Message.created_at).label("last_msg_at"),
        )
        .where(*msg_filters)
        .group_by(models.Message.peer_name)
        .cte("peer_activity")
        .prefix_with("MATERIALIZED")
    )

    columns = (
        models.Peer.name,
        func.coalesce(subq.c.msg_count, 0).label("msg_count"),
        subq.c.last_msg_at,
    )
    if session_names is not None:
        stmt = (
            select(*columns)
            .join(subq, models.Peer.name == subq.c.peer_name)
            .where(
                models.Peer.workspace_name == workspace_name,
                live_peer_row(),
                ~scope_peer_clause(),
            )
        )
    else:
        stmt = (
            select(*columns)
            .outerjoin(subq, models.Peer.name == subq.c.peer_name)
            .where(
                models.Peer.workspace_name == workspace_name,
                live_peer_row(),
                ~scope_peer_clause(),
            )
        )

    # Peer name as secondary key so ties (notably all-NULL activity in young
    # workspaces) return a stable order across calls.
    if sort_by == "message_count":
        stmt = stmt.order_by(
            func.coalesce(subq.c.msg_count, 0).desc(), models.Peer.name
        )
    else:
        # Default: recent_activity — peers with most recent messages first
        stmt = stmt.order_by(subq.c.last_msg_at.desc().nulls_last(), models.Peer.name)

    stmt = stmt.limit(limit)

    rows = (await db.execute(stmt)).all()
    return [
        ActivePeer(
            name=row[0],
            message_count=int(row[1]),
            last_message_at=row[2],
        )
        for row in rows
    ]


@dataclass
class RecentActivity:
    """A session or peer with the time of its latest message."""

    name: str
    last_message_at: datetime | None


@dataclass
class ScopeActivity:
    """Recent activity in a session allowlist. See get_scope_activity."""

    session_count: int
    sessions: list[RecentActivity]
    peers: list[RecentActivity]


# How many of the workspace's newest messages get_recent_peers reads first. They
# nearly always come from enough peers to fill the list.
RECENT_PEERS_MESSAGES = 5_000

# How many messages get_scope_activity reads from the end of every scoped session to
# date it. More than one, because callers set message times: a message written last
# can be an old one.
SCOPE_ACTIVITY_DATING_MESSAGES = 10

# How many of the most recently active scoped sessions get_scope_activity reads
# peers from, and how many messages it reads from the end of each.
SCOPE_ACTIVITY_PEER_SESSIONS = 20
SCOPE_ACTIVITY_MESSAGES_PER_SESSION = 50


def _most_recent(
    last_by_name: Mapping[str, datetime | None], limit: int
) -> list[RecentActivity]:
    """Most recent first, then by name; names with no time sort last."""
    ordered = sorted(
        last_by_name.items(),
        key=lambda item: (
            item[1] is None,
            -item[1].timestamp() if item[1] is not None else 0.0,
            item[0],
        ),
    )
    return [RecentActivity(name, last) for name, last in ordered[: max(limit, 0)]]


async def get_recent_peers(
    db: AsyncSession, workspace_name: str, *, limit: int
) -> list[RecentActivity]:
    """The most recently active peers of a workspace, for the workspace-chat prefetch.

    Never aggregates over the workspace's messages, so a large workspace doesn't
    slow it down:

    1. The authors of the newest RECENT_PEERS_MESSAGES messages, read in time order
       from ix_messages_tenant_workspace_recent.
    2. Only if those are fewer than ``limit`` peers, the newest message of every
       peer, one backward probe of ix_messages_peer_lookup each. This cost grows
       with the number of peers.

    Tombstoned peers and scope peers are excluded. Peers with no messages come last.
    """
    from src.crud.peer import scope_peer_clause

    if limit <= 0:
        return []

    peers = select(models.Peer.name).where(
        models.Peer.tenant_id == models.scoped_tenant_id(),
        models.Peer.workspace_name == workspace_name,
        live_peer_row(),
        ~scope_peer_clause(),
    )
    newest = (
        select(models.Message.peer_name, models.Message.created_at)
        .where(
            models.Message.tenant_id == models.scoped_tenant_id(),
            models.Message.workspace_name == workspace_name,
            live_message_row(),
        )
        .order_by(models.Message.created_at.desc())
        .limit(RECENT_PEERS_MESSAGES)
        .subquery("newest")
    )
    # MATERIALIZED for the reason given in get_active_peers: one read of the
    # messages, not one per peer.
    authors = (
        select(newest.c.peer_name, func.max(newest.c.created_at).label("last"))
        .group_by(newest.c.peer_name)
        .cte("authors")
        .prefix_with("MATERIALIZED")
    )
    rows = (
        await db.execute(
            peers.add_columns(authors.c.last)
            .join(authors, authors.c.peer_name == models.Peer.name)
            .order_by(authors.c.last.desc(), models.Peer.name)
            .limit(limit)
        )
    ).all()

    if len(rows) < limit:
        last = (
            select(models.Message.created_at)
            .where(
                models.Message.tenant_id == models.Peer.tenant_id,
                models.Message.workspace_name == workspace_name,
                models.Message.peer_name == models.Peer.name,
                live_message_row(),
            )
            .order_by(models.Message.created_at.desc())
            .limit(1)
            .correlate(models.Peer)
            .scalar_subquery()
            .label("last")
        )
        await bound_search_statement(db)
        rows = (
            await db.execute(
                peers.add_columns(last)
                .order_by(last.desc().nulls_last(), models.Peer.name)
                .limit(limit)
            )
        ).all()

    return [RecentActivity(name, at) for name, at in rows]


async def get_scope_activity(
    db: AsyncSession,
    workspace_name: str,
    session_names: Sequence[str],
    *,
    session_limit: int,
    peer_limit: int,
    peer_sessions: int = SCOPE_ACTIVITY_PEER_SESSIONS,
    messages_per_session: int = SCOPE_ACTIVITY_MESSAGES_PER_SESSION,
) -> ScopeActivity:
    """The most recently active sessions and peers of a session allowlist.

    Never aggregates over the allowlist's messages, which is what made the
    workspace-chat prefetch slow under a large scope. Instead:

    1. One backward probe of uq_messages_tenant_id_ws_session_seq per live
       session reads its last SCOPE_ACTIVITY_DATING_MESSAGES messages, so the
       cost grows with the number of sessions. The newest ``created_at`` among
       them dates and ranks the session.
    2. Peers come from the last ``messages_per_session`` messages of the
       ``peer_sessions`` most recently active sessions. This is a sample: a
       peer active only in older sessions, or behind a longer run of messages
       from other peers, is not listed.

    Peers are found through messages, not session membership, because a
    message author need not be a session member. Tombstoned peers and scope
    peers are excluded.

    "Last" follows ``seq_in_session``, which is write order: ordering by it lets
    uq_messages_tenant_id_ws_session_seq answer each probe with a backward scan
    that stops at the limit. Callers set ``created_at``, so the two can differ:
    a backfill that ends a session with SCOPE_ACTIVITY_DATING_MESSAGES or more
    old messages still makes the session look old.
    """
    from src.crud.peer import scope_peer_clause

    if not session_names:
        return ScopeActivity(session_count=0, sessions=[], peers=[])

    def tail(
        session_name: Any, tenant_id: Any, limit: int
    ) -> Select[tuple[str, datetime]]:
        # Session and workspace liveness hold through the session filter;
        # only the message's own tombstone is checked per row.
        return (
            select(models.Message.peer_name, models.Message.created_at)
            .where(
                models.Message.tenant_id == tenant_id,
                models.Message.workspace_name == workspace_name,
                models.Message.session_name == session_name,
                models.Message.deleted_at.is_(None),
            )
            .order_by(models.Message.seq_in_session.desc())
            .limit(limit)
        )

    session_tail = (
        tail(
            models.Session.name,
            models.Session.tenant_id,
            SCOPE_ACTIVITY_DATING_MESSAGES,
        )
        .correlate(models.Session)
        .subquery("session_tail")
    )
    latest = select(func.max(session_tail.c.created_at)).scalar_subquery()
    session_rows = (
        await db.execute(
            select(models.Session.name, latest).where(
                models.Session.tenant_id == models.scoped_tenant_id(),
                models.Session.workspace_name == workspace_name,
                models.Session.name.in_(session_names),
                live_session_row(),
            )
        )
    ).all()
    session_last: dict[str, datetime | None] = {name: at for name, at in session_rows}

    active = [
        s.name
        for s in _most_recent(session_last, peer_sessions)
        if s.last_message_at is not None
    ]
    peer_last: dict[str, datetime | None] = {}
    if active and peer_limit > 0:
        recent_sessions = (
            select(models.Session.tenant_id, models.Session.name)
            .where(
                models.Session.tenant_id == models.scoped_tenant_id(),
                models.Session.workspace_name == workspace_name,
                models.Session.name.in_(active),
            )
            .subquery("recent_sessions")
        )
        recent = tail(
            recent_sessions.c.name, recent_sessions.c.tenant_id, messages_per_session
        ).lateral("recent")
        await bound_search_statement(db)
        peer_rows = (
            await db.execute(
                select(models.Peer.name, func.max(recent.c.created_at))
                .select_from(recent_sessions)
                .join(recent, true())
                .join(
                    models.Peer,
                    (models.Peer.tenant_id == recent_sessions.c.tenant_id)
                    & (models.Peer.workspace_name == workspace_name)
                    & (models.Peer.name == recent.c.peer_name),
                )
                .where(live_peer_row(), ~scope_peer_clause())
                .group_by(models.Peer.name)
            )
        ).all()
        peer_last = {name: at for name, at in peer_rows}

    return ScopeActivity(
        session_count=len(session_last),
        sessions=_most_recent(session_last, session_limit),
        peers=_most_recent(peer_last, peer_limit),
    )
