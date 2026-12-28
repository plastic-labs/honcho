"""FastAPI routes for session resources and session-scoped operations."""

import logging
from contextlib import suppress
from time import perf_counter

from fastapi import APIRouter, Body, Depends, Path, Query, Response
from fastapi.responses import JSONResponse
from fastapi_pagination.bases import AbstractParams
from sqlalchemy.ext.asyncio import AsyncSession

from src import config, crud, schemas
from src.cache.client import safe_cache_delete
from src.crud.message import get_peer_session_names
from src.crud.session import session_cache_key
from src.dependencies import DeletionDryRun, db, read_db
from src.deriver.enqueue import enqueue_deletion
from src.embedding_client import embedding_client
from src.exceptions import (
    AuthenticationException,
    DeletionPreviewTimeoutError,
    ResourceNotFoundException,
    ValidationException,
)
from src.security import JWTParams, require_auth
from src.telemetry.events import EmbeddingCallPurpose, GetContextEvent, emit
from src.utils import summarizer
from src.utils.filter import normalize_session_allowlist
from src.utils.pagination import (
    CursorPage,
    Page,
    paginate_offset_or_cursor,
    pagination_params,
)
from src.utils.representation import Representation
from src.utils.search import search
from src.utils.tokens import estimate_tokens
from src.utils.types import embedding_call_purpose

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/workspaces/{workspace_id}/sessions",
    tags=["sessions"],
)

# Guidance appended to guardrail errors when a scope peer is passed to the
# generic session-peer surface. Scope membership is managed only through the
# scopes facade so the observer mechanics stay internal.
_SCOPES_ROUTE_GUIDANCE = (
    "Scope membership is managed via the scopes routes "
    "(/v3/workspaces/{workspace_id}/scopes/{scope_id}/sessions) or the `scopes` "
    "field at session creation."
)


async def _get_working_representation_task(
    db: AsyncSession,
    workspace_id: str,
    last_message: str | None,
    *,
    observer: str,
    observed: str,
    session_allowlist: list[str] | None,
    search_top_k: int | None,
    search_max_distance: float | None,
    include_most_derived: bool,
    max_observations: int | None,
    embedding: list[float] | None = None,
) -> Representation:
    """
    Get working representation using an externally-provided DB session.

    Args:
        db: Database session to use for queries
        workspace_id: The workspace identifier
        last_message: Optional last message for semantic query
        observer: Name of the observer peer
        observed: Name of the observed peer
        session_allowlist: Optional session allowlist to filter by
        search_top_k: Number of semantic-search-retrieved observations to include in the representation
        search_max_distance: Maximum distance to search for semantically relevant observations
        include_most_derived: Whether to include the most derived observations in the representation
        max_observations: Maximum number of observations to include in the representation
        embedding: Pre-computed embedding for the semantic query

    Returns:
        The working representation
    """
    return await crud.get_working_representation(
        workspace_name=workspace_id,
        db=db,
        observer=observer,
        observed=observed,
        session_allowlist=session_allowlist,
        include_semantic_query=last_message,
        semantic_search_top_k=search_top_k,
        semantic_search_max_distance=search_max_distance,
        include_most_derived=include_most_derived,
        embedding=embedding,
        max_observations=max_observations
        if max_observations is not None
        else config.settings.DERIVER.WORKING_REPRESENTATION_MAX_OBSERVATIONS,
        parent_category="api",
        embedding_purpose=EmbeddingCallPurpose.SESSION_CONTEXT_SEARCH,
    )


async def _get_peer_card_task(
    db: AsyncSession,
    workspace_id: str,
    *,
    observer: str,
    observed: str,
) -> list[str] | None:
    """
    Get peer card using an externally-provided DB session.

    Args:
        db: Database session to use for queries
        workspace_id: The workspace identifier
        observer: Name of the observer peer
        observed: Name of the observed peer

    Returns:
        The peer card or None if not found
    """
    return await crud.get_peer_card(
        db,
        workspace_name=workspace_id,
        observer=observer,
        observed=observed,
    )


async def _get_session_context_task(
    db: AsyncSession,
    workspace_id: str,
    session_id: str,
    token_limit: int,
    include_summary: bool,
) -> tuple[schemas.Summary | None, list[schemas.Message]]:
    """
    Get session context

    Args:
        db: Database session to use for queries
        workspace_id: The workspace identifier
        session_id: The session identifier
        token_limit: Maximum tokens for the context
        include_summary: Whether to include summary if available

    Returns:
        Tuple of (summary, messages)
    """
    summary, messages = await summarizer.get_session_context(
        db,
        workspace_name=workspace_id,
        session_name=session_id,
        token_limit=token_limit,
        include_summary=include_summary,
    )
    # Convert SQLAlchemy models to Pydantic schemas while session is active
    message_schemas = [schemas.Message.model_validate(msg) for msg in messages]
    return summary, message_schemas


async def _get_both_summaries_task(
    db: AsyncSession,
    workspace_id: str,
    session_id: str,
) -> tuple[schemas.Summary | None, schemas.Summary | None]:
    """
    Fetch both short and long summaries.

    Returns:
        Tuple of (short_summary, long_summary) as Pydantic schemas.
    """
    short_raw, long_raw = await summarizer.get_both_summaries(
        db, workspace_name=workspace_id, session_name=session_id
    )
    short = summarizer.to_schema_summary(short_raw) if short_raw else None
    long = summarizer.to_schema_summary(long_raw) if long_raw else None
    return short, long


async def _get_messages_for_context_task(
    db: AsyncSession,
    workspace_id: str,
    session_id: str,
    start_id: int,
    token_limit: int,
) -> list[schemas.Message]:
    """
    Fetch messages for context.

    Args:
        db: Database session to use for queries
        workspace_id: The workspace identifier
        session_id: The session identifier
        start_id: Internal message PK to start from (messages after summary coverage)
        token_limit: Maximum tokens for the messages

    Returns:
        List of messages as Pydantic schemas
    """
    if token_limit <= 0:
        return []
    messages = await crud.get_messages_id_range(
        db,
        workspace_id,
        session_id,
        start_id=start_id,
        token_limit=token_limit,
    )
    return [schemas.Message.model_validate(msg) for msg in messages]


def _select_summary_for_context(
    short_summary: schemas.Summary | None,
    long_summary: schemas.Summary | None,
    token_limit: int,
    include_summary: bool,
) -> tuple[schemas.Summary | None, int, int]:
    """
    Pick the best summary that fits within the token budget using 40/60 allocation.

    Args:
        short_summary: The short summary, or None
        long_summary: The long summary, or None
        token_limit: Total token budget for summary + messages
        include_summary: Whether summaries should be considered

    Returns:
        Tuple of (chosen_summary, messages_start_id, messages_token_budget)
    """
    if not include_summary or token_limit <= 0:
        return None, 0, max(token_limit, 0)

    summary_budget = int(token_limit * 0.4)

    long_len = long_summary.token_count if long_summary else 0
    short_len = short_summary.token_count if short_summary else 0

    if long_summary and long_len <= summary_budget and long_len > short_len:
        return (
            long_summary,
            long_summary.message_id,
            token_limit - long_len,
        )
    if short_summary and short_len <= summary_budget and short_len > 0:
        return (
            short_summary,
            short_summary.message_id,
            token_limit - short_len,
        )

    if short_summary or long_summary:
        # A summary exists but none fits. The caller sees `summary: null`, which
        # is indistinguishable from "this session has no summary", so say so.
        # `token_limit` here is already net of the representation and peer card,
        # which is usually why the budget is smaller than the request suggests.
        logger.info(
            "Summary dropped: budget %s too small (short=%s, long=%s, limit=%s)",
            summary_budget,
            short_len or None,
            long_len or None,
            token_limit,
        )

    return None, 0, token_limit


@router.post(
    "/list",
    response_model=Page[schemas.Session] | CursorPage[schemas.Session],
    dependencies=[Depends(require_auth(workspace_name="workspace_id"))],
)
async def get_sessions(
    workspace_id: str = Path(...),
    options: schemas.WorkspaceSessionGet | None = Body(
        None, description="Filtering and pagination options for the sessions list"
    ),
    reverse: bool = Query(False, description="Whether to reverse the order of results"),
    include_scopes: bool = Query(
        False,
        description="Whether to include each session's active scope names as `scopes`",
    ),
    params: AbstractParams = Depends(pagination_params),
    db: AsyncSession = read_db,
):
    """Get all Sessions for a Workspace, paginated with optional filters.

    Pass `scope` to list only a scope's member sessions (404 if the scope does
    not exist), or `in_no_scope` to list only sessions that are in no scope.
    """
    filter_param = None

    if options and hasattr(options, "filters") and options.filters:
        filter_param = options.filters
        if filter_param == {}:  # Explicitly check for empty dict
            filter_param = None

    scope_name = options.scope if options else None
    if scope_name is not None:
        await crud.get_scope_or_raise(db, workspace_id, scope_name)

    page = await paginate_offset_or_cursor(
        db,
        await crud.get_sessions(
            workspace_name=workspace_id,
            filters=filter_param,
            reverse=reverse,
            scope_name=scope_name,
            in_no_scope=options.in_no_scope if options else False,
        ),
        params,
    )

    if include_scopes:
        scopes = await crud.get_session_scopes(
            db, workspace_id, [session.name for session in page.items]
        )
        page.items = [
            schemas.Session.model_validate(session).model_copy(
                update={"scopes": scopes[session.name]}
            )
            for session in page.items
        ]
    return page


@router.post(
    "",
    response_model=schemas.Session,
)
async def get_or_create_session(
    response: Response,
    workspace_id: str = Path(...),
    session: schemas.SessionCreate = Body(
        ..., description="Session creation parameters"
    ),
    jwt_params: JWTParams = Depends(
        require_auth(
            workspace_name="workspace_id", allow_scope=True, authorize_body=True
        )
    ),
    db: AsyncSession = db,
):
    """
    Get a Session by ID or create a new Session with the given ID.

    If Session ID is provided as a parameter, it verifies the Session is in the Workspace.
    Otherwise, it uses the session_id from the JWT for verification.
    """
    # Verify JWT has access to the requested resource
    if not jwt_params.ad and jwt_params.w is not None and jwt_params.w != workspace_id:
        raise AuthenticationException("Unauthorized access to resource")

    # Use session from JWT if not provided in query
    if session.name:
        if (
            not jwt_params.ad
            and jwt_params.s is not None
            and jwt_params.s != session.name
        ):
            raise AuthenticationException("Unauthorized access to resource")
    else:
        if not jwt_params.s:
            raise AuthenticationException(
                "Session ID not found in query parameter or JWT"
            )
        session.name = jwt_params.s

    # The `scopes` field does what the scopes routes do — create scope peers and
    # attach memberships — so it needs their authorization: workspace-level or
    # admin only. Checked here rather than through `require_auth(...)` because
    # that closure only resolves path and query params, never the body, so a
    # declarative gate cannot see this field.
    if jwt_params.sc is not None:
        if session.scopes is not None and session.scopes != [jwt_params.sc]:
            raise AuthenticationException("JWT not permissioned for these scopes")
        session.scopes = [jwt_params.sc]
    elif session.scopes and not (
        jwt_params.ad or (jwt_params.p is None and jwt_params.s is None)
    ):
        raise AuthenticationException("Scope membership requires a workspace-level key")

    # Scope peers may not be added through the generic peers mapping; use the
    # `scopes` field (which handles scope-peer creation and observer config).
    if session.peer_names:
        await crud.reject_scope_peers(
            db, workspace_id, session.peer_names.keys(), action=_SCOPES_ROUTE_GUIDANCE
        )

    # A peer-scoped key may only add its own peer. Membership grants read access
    # to the session (`allow_member_read`), so naming another peer, or joining a
    # session the caller is not already in, would hand out that access; the
    # latter is enforced inside the CRUD call via `acting_peer`.
    acting_peer = None if jwt_params.ad else jwt_params.p
    if acting_peer is not None and set(session.peer_names or {}) - {acting_peer}:
        raise AuthenticationException("Unauthorized access to resource")

    # Handle session creation with proper error handling
    try:
        result = await crud.get_or_create_session(
            db,
            workspace_name=workspace_id,
            session=session,
            acting_peer=acting_peer,
            acting_scope=jwt_params.sc,
        )
        await db.commit()
        await result.post_commit()
        response.status_code = 201 if result.created else 200
        return result.resource
    except ValueError as e:
        logger.warning(f"Failed to get or create session {session.name}: {str(e)}")
        raise ValidationException(str(e)) from e


@router.put(
    "/{session_id}",
    response_model=schemas.Session,
    dependencies=[
        Depends(require_auth(workspace_name="workspace_id", session_name="session_id"))
    ],
)
async def update_session(
    workspace_id: str = Path(...),
    session_id: str = Path(...),
    session: schemas.SessionUpdate = Body(
        ..., description="Updated session parameters"
    ),
    db: AsyncSession = db,
):
    """Update a Session's metadata and/or configuration."""
    try:
        updated_session = await crud.update_session(
            db, workspace_name=workspace_id, session_name=session_id, session=session
        )
        return updated_session
    except ValueError as e:
        logger.warning(f"Failed to update session {session_id}: {str(e)}")
        raise ResourceNotFoundException("Session not found") from e


@router.delete(
    "/{session_id}",
    status_code=202,
    responses={200: {"model": schemas.DeletionPreview, "description": "Dry run"}},
)
async def delete_session(
    workspace_id: str = Path(...),
    session_id: str = Path(...),
    dry_run: DeletionDryRun = False,
    jwt_params: JWTParams = Depends(
        require_auth(workspace_name="workspace_id", session_name="session_id")
    ),
    db: AsyncSession = db,
):
    """
    Delete a Session, its messages, and the conclusions drawn from them, including
    conclusions stored elsewhere that were derived from those.

    The Session is marked as inactive immediately and returns 202 Accepted. The actual
    deletion of all related data happens asynchronously via the queue with retry support.

    This action cannot be undone.

    With `dry_run=true`, nothing is deleted and the response counts what would be.

    A key scoped to this session may delete it only while no conclusion outside the
    session rests on it. Past that the delete reaches the rest of the workspace's
    memory, so it takes a workspace or admin key, with or without `dry_run`.
    """
    if dry_run or jwt_params.s is not None:
        await crud.get_session(db, session_id, workspace_id)
        try:
            preview = await crud.preview_session_deletion(db, workspace_id, session_id)
        except DeletionPreviewTimeoutError:
            if dry_run:
                raise
            # The queued delete holds a session key to its own session whatever
            # the preview would have said, so a slow count need not refuse it.
            # The timeout aborted the transaction; nothing was written in it yet.
            await db.rollback()
            preview = None
        if (
            preview is not None
            and jwt_params.s is not None
            and preview.would_delete.conclusions.derived
        ):
            raise AuthenticationException(
                "Deleting this session reaches conclusions outside it and requires a workspace-level key"
            )
        if dry_run and preview is not None:
            return JSONResponse(preview.model_dump(mode="json", exclude_none=True))

    try:
        # Mark session as inactive immediately (fast operation)
        session = await crud.get_session(db, session_id, workspace_id)
        session.is_active = False

        # Enqueue deletion task for processing with retry support
        # Pass db session so it's all in one transaction
        await enqueue_deletion(
            workspace_name=workspace_id,
            deletion_type="session",
            resource_id=session_id,
            db_session=db,
            confined_to_session=jwt_params.s is not None,
        )

        await db.commit()

        await safe_cache_delete(session_cache_key(workspace_id, session_id))

        logger.debug("Session %s marked as inactive, deletion enqueued", session_id)
        return {"message": "Session deleted successfully"}
    except ValueError as e:
        logger.warning(f"Failed to delete session {session_id}: {str(e)}")
        raise ResourceNotFoundException("Session not found") from e


@router.post(
    "/{session_id}/clone",
    response_model=schemas.Session,
    status_code=201,
    dependencies=[
        Depends(require_auth(workspace_name="workspace_id", session_name="session_id"))
    ],
)
async def clone_session(
    workspace_id: str = Path(...),
    session_id: str = Path(...),
    message_id: str | None = Query(
        None, description="Message ID to cut off the clone at"
    ),
    db: AsyncSession = db,
):
    """Clone a Session, optionally up to a specific message ID."""
    try:
        # TODO: Update crud.clone_session to work with new paradigm
        cloned_session = await crud.clone_session(
            db,
            workspace_name=workspace_id,
            original_session_name=session_id,
            cutoff_message_id=message_id,
        )
        logger.debug("Session %s cloned successfully", session_id)
        return cloned_session
    except ValueError as e:
        logger.warning(f"Failed to clone session {session_id}: {str(e)}")
        raise ResourceNotFoundException("Session not found") from e


@router.post(
    "/{session_id}/peers",
    response_model=schemas.Session,
    dependencies=[
        Depends(require_auth(workspace_name="workspace_id", session_name="session_id"))
    ],
)
async def add_peers_to_session(
    workspace_id: str = Path(...),
    session_id: str = Path(...),
    peers: dict[str, schemas.SessionPeerConfigInput] = Body(
        ...,
        description="List of peer IDs (with session-level configuration) to add to the session",
    ),
    db: AsyncSession = db,
):
    """Add Peers to a Session. If a Peer does not yet exist, it will be created automatically.

    Scope peers cannot be added here; scope membership is managed via the scopes routes.
    """
    await crud.reject_scope_peers(
        db, workspace_id, peers.keys(), action=_SCOPES_ROUTE_GUIDANCE
    )
    try:
        result = await crud.get_or_create_session(
            db,
            session=schemas.SessionCreate(
                name=session_id,
                peers=peers,
            ),
            workspace_name=workspace_id,
        )
        await db.commit()
        await result.post_commit()
        return result.resource
    except ValueError as e:
        logger.warning(f"Failed to add peers to session {session_id}: {str(e)}")
        raise ResourceNotFoundException("Session not found") from e


@router.put(
    "/{session_id}/peers",
    response_model=schemas.Session,
    dependencies=[
        Depends(require_auth(workspace_name="workspace_id", session_name="session_id"))
    ],
)
async def set_session_peers(
    workspace_id: str = Path(...),
    session_id: str = Path(...),
    peers: dict[str, schemas.SessionPeerConfigInput] = Body(
        ...,
        description="List of peer IDs (with session-level configuration) to set for the session",
    ),
    db: AsyncSession = db,
):
    """
    Set the Peers in a Session. If a Peer does not yet exist, it will be created automatically.

    This will fully replace the current set of Peers in the Session.

    Scope peers cannot be set here; scope membership is managed via the scopes routes.
    """
    await crud.reject_scope_peers(
        db, workspace_id, peers.keys(), action=_SCOPES_ROUTE_GUIDANCE
    )
    try:
        await crud.set_peers_for_session(
            db,
            workspace_name=workspace_id,
            session_name=session_id,
            peer_names=peers,
        )
        # Get the session to return
        result = await crud.get_or_create_session(
            db,
            session=schemas.SessionCreate(name=session_id),
            workspace_name=workspace_id,
        )
        await db.commit()
        await result.post_commit()
        logger.debug("Set peers for session %s successfully", session_id)
        return result.resource
    except ValueError as e:
        logger.warning(f"Failed to set peers for session {session_id}: {str(e)}")
        raise ResourceNotFoundException("Failed to set peers for session") from e


@router.delete(
    "/{session_id}/peers",
    response_model=schemas.Session,
    dependencies=[
        Depends(require_auth(workspace_name="workspace_id", session_name="session_id"))
    ],
)
async def remove_peers_from_session(
    workspace_id: str = Path(...),
    session_id: str = Path(...),
    peers: list[str] = Body(
        ..., description="List of peer IDs to remove from the session"
    ),
    db: AsyncSession = db,
):
    """Remove Peers by ID from a Session.

    Scope peers cannot be removed here; scope membership is managed via the scopes routes.
    """
    await crud.reject_scope_peers(
        db, workspace_id, peers, action=_SCOPES_ROUTE_GUIDANCE
    )
    try:
        await crud.remove_peers_from_session(
            db,
            workspace_name=workspace_id,
            session_name=session_id,
            peer_names=set(peers),
        )
        # Get the session to return
        result = await crud.get_or_create_session(
            db,
            session=schemas.SessionCreate(name=session_id),
            workspace_name=workspace_id,
        )
        await db.commit()
        await result.post_commit()
        logger.debug("Removed peers from session %s successfully", session_id)
        return result.resource
    except ValueError as e:
        logger.warning(f"Failed to remove peers from session {session_id}: {str(e)}")
        raise ResourceNotFoundException("Session not found") from e


@router.get(
    "/{session_id}/peers/{peer_id}/config",
    response_model=schemas.SessionPeerConfig,
)
async def get_peer_config(
    workspace_id: str = Path(...),
    session_id: str = Path(...),
    peer_id: str = Path(...),
    jwt_params: JWTParams = Depends(
        require_auth(
            workspace_name="workspace_id",
            session_name="session_id",
            allow_member_read=True,
        )
    ),
    db: AsyncSession = read_db,
):
    """Get the configuration for a Peer in a Session.

    Member-read lets a peer-scoped key reach this route, but a peer may only
    read its own per-session config — not a co-member's. Workspace/admin and
    session-scoped tokens (which already span the whole session) are unaffected.
    """
    if jwt_params.p is not None and jwt_params.p != peer_id:
        raise AuthenticationException("JWT not permissioned for this resource")
    return await crud.get_peer_config(
        db,
        workspace_name=workspace_id,
        session_name=session_id,
        peer_id=peer_id,
    )


@router.put(
    "/{session_id}/peers/{peer_id}/config",
    status_code=204,
    response_model=None,
    dependencies=[
        Depends(require_auth(workspace_name="workspace_id", session_name="session_id"))
    ],
)
async def set_peer_config(
    workspace_id: str = Path(...),
    session_id: str = Path(...),
    peer_id: str = Path(...),
    config: schemas.SessionPeerConfigInput = Body(
        ..., description="New peer configuration"
    ),
    db: AsyncSession = db,
):
    """Set the configuration for a Peer in a Session."""
    try:
        await crud.set_peer_config(
            db,
            workspace_name=workspace_id,
            session_name=session_id,
            peer_name=peer_id,
            config=config,
        )
        logger.debug(
            "Set peer config for %s in session %s successfully", peer_id, session_id
        )
    except ValueError as e:
        logger.warning(
            f"Failed to set peer config for {peer_id} in session {session_id}: {str(e)}"
        )
        raise ResourceNotFoundException("Session not found") from e


@router.get(
    "/{session_id}/peers",
    response_model=Page[schemas.Peer] | CursorPage[schemas.Peer],
    dependencies=[
        Depends(
            require_auth(
                workspace_name="workspace_id",
                session_name="session_id",
                allow_member_read=True,
            )
        )
    ],
)
async def get_session_peers(
    workspace_id: str = Path(...),
    session_id: str = Path(...),
    params: AbstractParams = Depends(pagination_params),
    db: AsyncSession = read_db,
):
    """Get all Peers in a Session. Results are paginated."""
    try:
        peers_query = await crud.get_peers_from_session(
            workspace_name=workspace_id, session_name=session_id
        )
        return await paginate_offset_or_cursor(db, peers_query, params)
    except ValueError as e:
        logger.warning(f"Failed to get peers from session {session_id}: {str(e)}")
        raise ResourceNotFoundException("Session not found") from e


@router.get(
    "/{session_id}/receipts/{receipt_id}",
    response_model=schemas.WriteReceipt,
    dependencies=[
        Depends(
            require_auth(
                workspace_name="workspace_id",
                session_name="session_id",
                allow_member_read=True,
                allow_scope=True,
            )
        )
    ],
)
async def get_receipt(
    workspace_id: str = Path(...),
    session_id: str = Path(...),
    receipt_id: str = Path(..., max_length=64),
    db: AsyncSession = read_db,
):
    """Get the write receipt of a message write: what its background work
    covers, and how each part ended.

    A write's response carries the receipt's id on each message it created
    (`receipt_id`). `status` is `pending` until every part of the work has
    ended, then `applied`, or `failed` if any part failed; `applied` means
    stored, not necessarily searchable yet. A receipt of a deleted session
    reads `erased`. Receipts are deleted some days after their write
    (`DERIVER_RECEIPT_RETENTION_SECONDS`), and then read as 404.
    """
    return await crud.get_receipt(
        db,
        workspace_name=workspace_id,
        session_name=session_id,
        receipt_id=receipt_id,
    )


@router.get(
    "/{session_id}/context",
    response_model=schemas.SessionContext,
)
async def get_session_context(
    workspace_id: str = Path(...),
    session_id: str = Path(...),
    jwt_params: JWTParams = Depends(
        require_auth(
            workspace_name="workspace_id",
            session_name="session_id",
            allow_member_read=True,
            allow_scope=True,
        )
    ),
    db: AsyncSession = read_db,
    tokens: int | None = Query(
        None,
        le=config.settings.GET_CONTEXT_MAX_TOKENS,
        description=f"Number of tokens to use for the context. Includes summary if set to true. Includes representation and peer card if they are included in the response. If not provided, the context will be exhaustive (within {config.settings.GET_CONTEXT_MAX_TOKENS} tokens)",
    ),
    *,
    search_query: str | None = Query(
        None,
        description="A query string used to fetch semantically relevant conclusions",
    ),
    include_summary: bool = Query(
        default=True,
        description="Whether or not to include a summary *if* one is available for the session",
        alias="summary",
    ),
    peer_target: str | None = Query(
        None,
        description="The target of the perspective. If given without `peer_perspective`, will get the Honcho-level representation and peer card for this peer. If given with `peer_perspective`, will get the representation and card for this peer *from the perspective of that peer*.",
    ),
    peer_perspective: str | None = Query(
        None,
        description="A peer to get context for. If given, response will attempt to include representation and card from the perspective of that peer. Must be provided with `peer_target`.",
    ),
    scope: str | None = Query(
        None,
        description="An (unprefixed) scope name to use as the perspective source: the representation and peer card of `peer_target` are read from the scope's observations instead of the global (or `peer_perspective`) view. Must be provided with `peer_target`; mutually exclusive with `peer_perspective`. Requires a workspace- or admin-level key.",
    ),
    sessions: list[str] | None = Query(
        None,
        description=(
            "Optional allowlist of session IDs confining the representation of "
            "`peer_target` to those sessions. This session must be one of them. "
            "Recall is restricted to conclusions stated directly in the allowed "
            "sessions — conclusions synthesized across sessions are excluded, "
            "since their provenance cannot be proven to sit inside the allowlist "
            "— and the peer card is omitted for the same reason. Mutually "
            "exclusive with `scope` and `limit_to_session`. A peer-scoped key "
            "must be an active member of every session named. The 1,000-session "
            "cap shared with the recall endpoints applies but is not reachable "
            "here: these are repeated query parameters, so a long list exceeds "
            "the request-line limit of the server or any proxy in front of it "
            "(a 414/431, not a 422) at a few hundred entries. Use a named "
            "`scope` for large or reusable session sets."
        ),
    ),
    limit_to_session: bool = Query(
        default=False,
        description="Whether to limit the representation to the session (as opposed to everything known about the target peer). Narrows recall the same way `sessions` does, so the same restrictions apply: explicit-only conclusions, and the peer card is omitted because it carries no per-session provenance.",
    ),
    search_top_k: int | None = Query(
        None,
        ge=1,
        le=100,
        description="Only used if `search_query` is provided. The number of semantic-search-retrieved conclusions to include in the representation",
    ),
    search_max_distance: float | None = Query(
        None,
        ge=0.0,
        le=1.0,
        description="Only used if `search_query` is provided. The maximum distance to search for semantically relevant conclusions",
    ),
    include_most_frequent: bool = Query(
        default=False,
        description="Only used if `search_query` is provided. Whether to include the most frequent conclusions in the representation",
    ),
    max_conclusions: int | None = Query(
        None,
        ge=1,
        le=100,
        description="Only used if `search_query` is provided. The maximum number of conclusions to include in the representation",
    ),
):
    """
    Produce a context object from the Session. The caller provides an optional token limit which the entire context must fit into.
    If not provided, the context will be exhaustive (within configured max tokens). To do this, we allocate 40% of the token limit
    to the summary, and 60% to recent messages -- as many as can fit. Note that the summary will usually take up less space than
    this. If the caller does not want a summary, we allocate all the tokens to recent messages.
    """
    if jwt_params.sc is not None:
        if (
            (scope is not None and scope != jwt_params.sc)
            or peer_perspective
            or sessions is not None
            or limit_to_session
        ):
            raise AuthenticationException("JWT not permissioned for this perspective")
        # A message-only context needs no perspective. When a target is requested,
        # both its representation and card must come from the token's scope.
        scope = jwt_params.sc if peer_target else None
    token_limit = (
        tokens if tokens is not None else config.settings.GET_CONTEXT_MAX_TOKENS
    )
    context_started = perf_counter()

    if peer_perspective and not peer_target:
        raise ValidationException(
            "peer_target must be provided if peer_perspective is provided"
        )

    # peer_target is the *observed* peer, and no representation or card is ever
    # formed of a scope. Strict variant: an observed position that creates
    # nothing, so a reserved name which does not exist yet must be refused too.
    if peer_target is not None:
        await crud.reject_scope_observed(
            db,
            workspace_id,
            [peer_target],
            action=(
                "No representation is formed of a scope, so a scope cannot be a"
                " context target."
            ),
        )

    # peer_perspective is an observer position, where a scope is mechanically
    # legitimate — but `scope` below is the supported way to ask for a scope's
    # perspective, and routing through it is what keeps the observer mechanics
    # hidden. Flag-based (not prefix-based) so a legacy peer merely occupying the
    # reserved name keeps working, same as everywhere else.
    if peer_perspective is not None:
        await crud.reject_scope_peers(
            db,
            workspace_id,
            [peer_perspective],
            action="Use the `scope` parameter instead.",
        )

    if scope is not None:
        if peer_perspective:
            raise ValidationException(
                "`scope` and `peer_perspective` are mutually exclusive"
            )
        if not peer_target:
            raise ValidationException(
                "peer_target must be provided if scope is provided"
            )
        # A scope's perspective spans sessions beyond this one, so scoped reads
        # require a workspace- or admin-level key. 401, matching every other
        # scope surface (see _validate_scope_option in routers/peers.py).
        if jwt_params.p is not None or jwt_params.s is not None:
            raise AuthenticationException(
                "`scope` requires a workspace- or admin-level key"
            )

    # The session allowlist confines the representation to a set of sessions this
    # one belongs to. `scope` already determines what can be seen and
    # `limit_to_session` already pins the set to this session alone, so both are
    # contradictions rather than further narrowings — refused rather than given a
    # silent precedence order.
    session_allowlist: list[str] | None = None
    if sessions is not None:
        if scope is not None:
            raise ValidationException("`sessions` and `scope` are mutually exclusive")
        if limit_to_session:
            raise ValidationException(
                "`sessions` and `limit_to_session` are mutually exclusive"
            )
        if not peer_target:
            # The allowlist only reaches the representation, and there is no
            # representation without a target. Refused rather than accepted and
            # silently ignored, which would read as a scoped context.
            raise ValidationException(
                "peer_target must be provided if sessions is provided"
            )
        # `must_include` keeps the allowlist from contradicting the route's own
        # session: this session's messages and summary are always part of the
        # response, so an allowlist excluding it would describe a context that
        # cannot be assembled.
        session_allowlist = normalize_session_allowlist(
            sessions, field="sessions", must_include=session_id
        )
        # A peer-scoped key may only name sessions its peer belongs to. Mirrors
        # the chat route's gate (see routers/peers.py), including `active_only`,
        # so both answer the same question for a peer that has left a session.
        # Reuses the handler's session rather than opening its own: this is a
        # DB-only read and the handler already holds a connection.
        if jwt_params.p is not None:
            member_sessions = set(
                await get_peer_session_names(
                    db, workspace_id, jwt_params.p, active_only=True
                )
            )
            if not set(session_allowlist) <= member_sessions:
                raise AuthenticationException("JWT not permissioned for this resource")

    if not peer_target:
        # No representation or card needed
        summary, messages = await _get_session_context_task(
            db, workspace_id, session_id, token_limit, include_summary
        )
        response = schemas.SessionContext(
            name=session_id,
            messages=messages,
            summary=summary,
        )
        emit(
            GetContextEvent(
                workspace_name=workspace_id,
                context_scope="session",
                session_name=session_id,
                tokens_requested=tokens,
                message_count=len(messages),
                has_summary=summary is not None,
                search_query_provided=search_query is not None,
                search_top_k=search_top_k,
                search_max_distance=search_max_distance,
                include_most_frequent=include_most_frequent,
                max_conclusions=max_conclusions,
                include_summary=include_summary,
                limit_to_session=limit_to_session,
                total_duration_ms=(perf_counter() - context_started) * 1000,
            )
        )
        return response

    observer = peer_perspective or peer_target
    observed = peer_target

    # Member-read lets a peer-scoped key reach this route, but membership grants
    # access to the *session*, not to a co-member's representation or peer card.
    # The observer is whose knowledge is being read, so a peer-scoped key may only
    # read from its own perspective — mirroring
    # `POST /peers/{peer_id}/representation`, where require_auth pins the observer
    # to the path peer and any `target` is that observer's own view. A bare
    # `peer_target` naming another peer is the omniscient view of them, which is
    # nobody's own perspective, so it is refused too. Workspace/admin and
    # session-scoped tokens are unaffected.
    if jwt_params.p is not None and jwt_params.p != observer:
        raise AuthenticationException("JWT not permissioned for this resource")

    # A scope swaps the perspective source: the scope peer becomes the
    # observer for both the working representation and the peer card, so the
    # scoped collection and scoped card are read instead of the global ones.
    if scope is not None:
        [observer] = await crud.resolve_scope_peers(db, workspace_id, [scope])

    # Pre-compute embedding outside the DB session (best-effort)
    embedding: list[float] | None = None
    if search_query:
        # Return any connection the checks above checked out (scope resolution,
        # allowlist membership) before the external call. The session stays
        # usable: its next query checks out a fresh connection.
        await db.close()
        with (
            suppress(Exception),
            embedding_call_purpose(
                EmbeddingCallPurpose.SESSION_CONTEXT_SEARCH.value,
                workspace_name=workspace_id,
                parent_category="api",
            ),
        ):
            # Truncate oversized user queries instead of dropping semantic
            # search; embed() stays strict so agent queries still fail.
            search_query = embedding_client.truncate_to_token_limit(search_query)
            embedding = await embedding_client.embed(search_query)

    # The allowlist recall must respect, whichever way the caller expressed it.
    # `sessions` and `limit_to_session` are mutually exclusive (422 above), so at
    # most one of these is set. `session_allowlist` is never an empty list here —
    # `must_include=session_id` guarantees at least this session — so the
    # None-check is the only distinction that matters.
    effective_allowlist = (
        session_allowlist
        if session_allowlist is not None
        else ([session_id] if limit_to_session else None)
    )

    # Sequential calls on shared DB session
    representation = await _get_working_representation_task(
        db,
        workspace_id,
        # Semantic search only with an embedding; otherwise the downstream
        # fallback would re-embed while holding this request's DB session.
        search_query if embedding is not None else None,
        observer=observer,
        observed=observed,
        session_allowlist=effective_allowlist,
        search_top_k=search_top_k,
        search_max_distance=search_max_distance,
        include_most_derived=include_most_frequent,
        max_observations=max_conclusions,
        embedding=embedding,
    )
    # A peer card is keyed by (workspace, observer, observed) with no session
    # dimension (crud/peer_card.py), so it is synthesized from everything the
    # observer has ever seen and cannot be narrowed to an allowlist. Returning it
    # would leak exactly what the allowlist exists to exclude, so it is dropped —
    # the same fail-closed reasoning that limits allowlisted conclusion recall to
    # ALLOWLIST_SAFE_LEVELS.
    #
    # Gated on the *effective* allowlist, not on `sessions` alone:
    # `limit_to_session=true` narrows recall identically, so carving out only the
    # newer parameter would leave a control that one parameter swap defeats.
    # `scope` needs no carve-out at all — it swaps the observer to the scope peer
    # above, so the card read below is the scope's own.
    #
    # POST /peers/{id}/chat still injects an unscoped card under an allowlist
    # (src/dialectic/chat.py) — tracked in DEV-2201, not fixed here.
    card = (
        None
        if effective_allowlist is not None
        else await _get_peer_card_task(
            db, workspace_id, observer=observer, observed=observed
        )
    )
    short_summary, long_summary = await _get_both_summaries_task(
        db, workspace_id, session_id
    )

    # Adjust token budget after accounting for representation + card tokens
    adjusted_limit = (
        token_limit - estimate_tokens(str(representation)) - estimate_tokens(card)
    )

    # Pick best summary with 40/60 allocation against the adjusted budget
    summary, messages_start_id, messages_budget = _select_summary_for_context(
        short_summary, long_summary, adjusted_limit, include_summary
    )

    # Fetch messages with the correct start_id and budget
    messages = await _get_messages_for_context_task(
        db, workspace_id, session_id, messages_start_id, messages_budget
    )

    response = schemas.SessionContext(
        name=session_id,
        messages=messages,
        summary=summary,
        peer_representation=representation.format_as_markdown(),
        peer_card=card,
    )
    emit(
        GetContextEvent(
            workspace_name=workspace_id,
            context_scope="session",
            session_name=session_id,
            peer_name=observer,
            target_name=observed,
            tokens_requested=tokens,
            message_count=len(messages),
            has_summary=summary is not None,
            has_representation=bool(response.peer_representation),
            has_peer_card=card is not None,
            search_query_provided=search_query is not None,
            search_top_k=search_top_k,
            search_max_distance=search_max_distance,
            include_most_frequent=include_most_frequent,
            max_conclusions=max_conclusions,
            include_summary=include_summary,
            limit_to_session=limit_to_session,
            peer_perspective_provided=peer_perspective is not None,
            total_duration_ms=(perf_counter() - context_started) * 1000,
        )
    )
    return response


@router.get(
    "/{session_id}/summaries",
    response_model=schemas.SessionSummaries,
    dependencies=[
        Depends(
            require_auth(
                workspace_name="workspace_id",
                session_name="session_id",
                allow_member_read=True,
                allow_scope=True,
            )
        )
    ],
)
async def get_session_summaries(
    workspace_id: str = Path(...),
    session_id: str = Path(...),
    db: AsyncSession = read_db,
) -> schemas.SessionSummaries:
    """
    Get available summaries for a Session.

    Returns both short and long summaries if available, including metadata like
    the message ID they cover up to, creation timestamp, and token count.
    """
    # Reuse the logic from get_context to get both summaries
    short_summary, long_summary = await summarizer.get_both_summaries(
        db,
        workspace_name=workspace_id,
        session_name=session_id,
    )

    # Convert the internal Summary TypedDict to our Pydantic schema
    short_summary_schema = None
    if short_summary:
        short_summary_schema = summarizer.to_schema_summary(short_summary)

    long_summary_schema = None
    if long_summary:
        long_summary_schema = summarizer.to_schema_summary(long_summary)

    return schemas.SessionSummaries(
        name=session_id,
        short_summary=short_summary_schema,
        long_summary=long_summary_schema,
    )


@router.post(
    "/{session_id}/search",
    response_model=list[schemas.Message],
    dependencies=[
        Depends(
            require_auth(
                workspace_name="workspace_id",
                session_name="session_id",
                allow_member_read=True,
                allow_scope=True,
            )
        )
    ],
)
async def search_session(
    workspace_id: str = Path(...),
    session_id: str = Path(...),
    body: schemas.MessageSearchOptions = Body(
        ..., description="Message search parameters"
    ),
):
    """
    Search a Session with optional filters. Use `limit` to control the number of results returned.
    """
    # take user-provided filter and add workspace_id and session_id to it
    filters = body.filters or {}
    filters["workspace_id"] = workspace_id
    filters["session_id"] = session_id
    return await search(
        body.query,
        filters=filters,
        limit=body.limit,
    )
