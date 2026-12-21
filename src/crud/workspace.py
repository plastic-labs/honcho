"""CRUD helpers for workspace records and workspace deletion checks."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from logging import getLogger
from typing import Any

from sqlalchemy import Select, delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from src import models, schemas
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


async def _fetch_workspace(
    db: AsyncSession, workspace_name: str
) -> models.Workspace | None:
    """Read a live workspace by name."""
    return await db.scalar(
        select(models.Workspace).where(
            models.Workspace.name == workspace_name, live_workspace_row()
        )
    )


def _existing_workspace_result(
    existing_workspace: models.Workspace, *, auto: bool = False
) -> GetOrCreateResult[models.Workspace]:
    """The get-or-create result for a workspace that already exists.

    Raises:
        ConflictException: `auto` was asked for and the workspace isn't auto. A
            workspace is auto only if it was created that way.
    """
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
    existing = await _fetch_workspace(db, workspace.name)
    if existing is not None:
        logger.debug("Found existing workspace: %s", workspace.name)
        return _existing_workspace_result(existing, auto=workspace.auto)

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

        async def _after_commit():
            emit(WorkspaceCreatedEvent(workspace_name=workspace.name))

        return GetOrCreateResult(
            honcho_workspace, created=True, on_commit=_after_commit
        )
    except IntegrityError:
        # The unique violation means another transaction created the row.
        existing = await _fetch_workspace(db, workspace.name)
        if existing is None:
            raise ConflictException(
                f"Unable to create or get workspace: {workspace.name}"
            ) from None
        return _existing_workspace_result(existing, auto=workspace.auto)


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
    workspace = await _fetch_workspace(db, workspace_name)
    if workspace is None:
        raise ResourceNotFoundException(f"Workspace {workspace_name} not found")
    return workspace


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
