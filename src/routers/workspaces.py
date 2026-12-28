"""FastAPI routes for workspace resources and workspace-scoped operations."""

import asyncio
import logging
from datetime import UTC, datetime

from fastapi import APIRouter, Body, Depends, HTTPException, Path, Query, Response
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi_pagination.bases import AbstractParams
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from src import crud, models, schemas
from src.config import settings
from src.crud.ingest_dry_run import end_dry_run
from src.crud.message import get_peer_session_names
from src.crud.outline import get_outline_rows
from src.dependencies import db, deletion_dry_run, read_db, tracked_db
from src.deriver.enqueue import enqueue_deletion, enqueue_dream
from src.dialectic.chat import workspace_chat, workspace_chat_stream
from src.exceptions import (
    AuthenticationException,
    ConflictException,
    ValidationException,
)
from src.security import JWTParams, require_auth
from src.telemetry import prometheus_metrics
from src.utils.evidence import EvidenceAccumulator
from src.utils.filter import MAX_SESSION_ALLOWLIST_ENTRIES
from src.utils.outline import (
    OutlineRows,
    build_default_outline,
    build_full_outline,
)
from src.utils.pagination import (
    CursorPage,
    Page,
    paginate_offset_or_cursor,
    pagination_params,
)
from src.utils.schema_conversion import json_response_schema_to_pydantic
from src.utils.scopes import validate_scope_read_option
from src.utils.search import search
from src.utils.sse import format_dialectic_sse_stream

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/workspaces",
    tags=["workspaces"],
)


@router.post(
    "",
    response_model=schemas.Workspace,
    responses={
        409: {
            "model": schemas.ErrorResponse,
            "description": "`auto: true` was sent for an existing workspace that"
            + " isn't an auto workspace",
        },
        405: {
            "model": schemas.ErrorResponse,
            "description": "`auto: true` was sent and auto workspaces are off on"
            + " this server",
        },
    },
)
async def get_or_create_workspace(
    response: Response,
    workspace: schemas.WorkspaceCreate = Body(
        ..., description="Workspace creation parameters"
    ),
    jwt_params: JWTParams = Depends(require_auth()),
    db: AsyncSession = db,
):
    """
    Get a Workspace by ID.

    If workspace_id is provided as a query parameter, it uses that (must match JWT workspace_id).
    Otherwise, it uses the workspace_id from the JWT.

    `auto: true` creates an auto workspace, which the ingest API writes to. Only
    a new workspace can be made auto, and only on a server that turns auto
    workspaces on (`EXPERIMENTAL_AUTO_WORKSPACES_ENABLED`).
    """
    # If workspace_id provided in query, check if it matches jwt or user is admin
    if workspace.name:
        if not jwt_params.ad and jwt_params.w != workspace.name:
            raise AuthenticationException("Unauthorized access to resource")
    else:
        # Use workspace_id from JWT
        if not jwt_params.w:
            raise AuthenticationException(
                "Workspace ID not found in query parameter or JWT"
            )
        workspace.name = jwt_params.w

    result = await crud.get_or_create_workspace(db, workspace=workspace)
    await db.commit()
    await result.post_commit()
    response.status_code = 201 if result.created else 200
    return result.resource


@router.post(
    "/list",
    response_model=Page[schemas.Workspace] | CursorPage[schemas.Workspace],
    dependencies=[Depends(require_auth(admin=True))],
)
async def get_all_workspaces(
    options: schemas.WorkspaceGet | None = Body(
        None, description="Filtering and pagination options for the workspaces list"
    ),
    reverse: bool = Query(False, description="Whether to reverse the order of results"),
    params: AbstractParams = Depends(pagination_params),
    db: AsyncSession = read_db,
):
    """Get all Workspaces, paginated with optional filters."""
    filter_param = None
    if options and hasattr(options, "filters"):
        filter_param = options.filters
        if filter_param == {}:
            filter_param = None

    return await paginate_offset_or_cursor(
        db,
        await crud.get_all_workspaces(filters=filter_param, reverse=reverse),
        params,
    )


@router.put(
    "/{workspace_id}",
    response_model=schemas.Workspace,
    dependencies=[Depends(require_auth(workspace_name="workspace_id"))],
)
async def update_workspace(
    workspace_id: str = Path(...),
    workspace: schemas.WorkspaceUpdate = Body(
        ..., description="Updated workspace parameters"
    ),
    db: AsyncSession = db,
):
    """Replace supplied Workspace metadata and/or configuration.

    An empty configuration object clears explicit settings. Omitted or null fields
    remain unchanged.
    """
    # ResourceNotFoundException will be caught by global handler if workspace not found
    honcho_workspace = await crud.update_workspace(
        db, workspace_name=workspace_id, workspace=workspace
    )
    return honcho_workspace


@router.delete(
    "/{workspace_id}",
    status_code=202,
    responses={
        200: {"model": schemas.DeletionPreview, "description": "Dry run"},
        409: {
            "model": schemas.ErrorResponse | schemas.DeletionConflictPreview,
            "description": "Active sessions remain. A dry run's body also carries `preview`",
        },
    },
    dependencies=[Depends(require_auth(workspace_name="workspace_id"))],
)
async def delete_workspace(
    workspace_id: str = Path(...),
    dry_run: bool = Depends(deletion_dry_run),
    db: AsyncSession = db,
):
    """
    Delete a Workspace. This accepts the deletion request and processes it in the background,
    permanently deleting all peers, messages, conclusions, and other resources associated
    with the workspace.

    Returns 409 Conflict if the workspace contains active sessions.
    Delete all sessions first, then delete the workspace.

    This action cannot be undone.

    With `dry_run=true`, nothing is deleted and the response counts what would be.
    While active sessions remain that is still a 409, with the counts in `preview`.
    """
    # Verify workspace exists
    await crud.get_workspace(db, workspace_name=workspace_id)

    if dry_run:
        conflict: ConflictException | None = None
        try:
            await crud.check_no_active_sessions(db, workspace_name=workspace_id)
        except ConflictException as e:
            conflict = e
        preview = await crud.preview_workspace_deletion(db, workspace_id)
        if conflict is not None:
            body = schemas.DeletionConflictPreview(
                detail=conflict.detail, preview=preview
            )
            return JSONResponse(
                body.model_dump(mode="json", exclude_none=True), status_code=409
            )
        return JSONResponse(preview.model_dump(mode="json", exclude_none=True))

    # Check for active sessions before accepting
    await crud.check_no_active_sessions(db, workspace_name=workspace_id)

    # Enqueue for background deletion
    await enqueue_deletion(workspace_id, "workspace", workspace_id, db_session=db)
    await db.commit()

    return {"message": "Workspace deletion accepted"}


@router.post(
    "/{workspace_id}/search",
    response_model=list[schemas.Message],
    dependencies=[Depends(require_auth(workspace_name="workspace_id"))],
)
async def search_workspace(
    workspace_id: str = Path(...),
    body: schemas.WorkspaceMessageSearchOptions = Body(
        ..., description="Message search parameters"
    ),
):
    """
    Search messages in a Workspace using optional filters. Use `limit` to control the number of
    results returned.

    Pass `scope` to restrict the search to a scope's member sessions. A scope
    with no member sessions returns no results (fail-closed).
    """
    # take user-provided filter and add workspace_id to it
    filters = body.filters or {}
    if body.scope is not None:
        if "session_id" in filters:
            raise ValidationException(
                "`scope` and a 'session_id' filter are mutually exclusive"
            )
        async with tracked_db(
            "workspaces.search.resolve_scope", read_only=True
        ) as scope_db:
            [scope_peer] = await crud.resolve_scope_peers(
                scope_db, workspace_id, [body.scope]
            )
            scope_sessions = await get_peer_session_names(
                scope_db, workspace_id, scope_peer
            )
        if not scope_sessions:
            # A scope with no member sessions matches nothing, not everything.
            no_results: list[models.Message] = []
            return no_results
        filters["session_id"] = {"in": scope_sessions}
    filters["workspace_id"] = workspace_id
    return await search(body.query, filters=filters, limit=body.limit)


@router.get(
    "/{workspace_id}/queue/status",
    response_model=schemas.QueueStatus,
    dependencies=[Depends(require_auth(workspace_name="workspace_id"))],
)
async def get_queue_status(
    workspace_id: str = Path(...),
    observer_id: str | None = Query(
        None, description="Optional observer ID to filter by"
    ),
    sender_id: str | None = Query(None, description="Optional sender ID to filter by"),
    session_id: str | None = Query(
        None, description="Optional session ID to filter by"
    ),
    db: AsyncSession = read_db,
):
    """
    Get the processing queue status for a Workspace, optionally scoped to an observer, sender,
    and/or session.

    Only tracks user-facing task types (representation, summary, dream).
    Internal infrastructure tasks (reconciler, webhook, deletion) are excluded.
    Note: completed counts reflect items since the last periodic queue cleanup,
    not lifetime totals.
    """
    try:
        return await crud.get_queue_status(
            db,
            workspace_name=workspace_id,
            session_name=session_id,
            observer=observer_id,
            observed=sender_id,
        )
    except ValueError as e:
        logger.warning(f"Invalid request parameters: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e)) from e


def _outline_json(workspace_id: str, rows: OutlineRows, now: datetime, full: bool):
    build = build_full_outline if full else build_default_outline
    return build(workspace_id, rows, now).model_dump_json()


@router.get(
    "/{workspace_id}/outline",
    response_model=schemas.WorkspaceOutline,
    dependencies=[Depends(require_auth(workspace_name="workspace_id"))],
)
async def get_workspace_outline(
    workspace_id: str = Path(...),
    full: bool = Query(
        False,
        description="Return every peer, scope and session, with every participant and"
        + " exact times, instead of the most recent ones that fit in a prompt. A"
        + " workspace with more than 100,000 of them in total is refused with a 422.",
    ),
):
    """
    Get an outline of a workspace: a short text map of who and what is in it.

    `content` is ready to put in an agent's prompt. It lists the most recently active
    peers, scopes and sessions in about 500 tokens, and counts the rest. The same rows
    are returned as data. An outline holds IDs, counts and times, never message
    content, and is made without an LLM call.

    It names everyone in the workspace, so it needs a workspace or admin key, and an
    agent that talks to your end users shouldn't be given it.
    """
    now = datetime.now(UTC)
    async with tracked_db("workspace_outline", read_only=True) as db:
        rows = await get_outline_rows(db, workspace_id, now=now, full=full)
    # A full outline can be several megabytes, so it is built off the event loop and
    # sent as it is, without FastAPI validating and encoding it again.
    body = await asyncio.to_thread(_outline_json, workspace_id, rows, now, full)
    return Response(body, media_type="application/json")


@router.post(
    "/{workspace_id}/schedule_dream",
    status_code=204,
    dependencies=[Depends(require_auth(workspace_name="workspace_id"))],
)
async def schedule_dream(
    workspace_id: str = Path(...),
    request: schemas.ScheduleDreamRequest = Body(
        ..., description="Dream scheduling parameters"
    ),
):
    """
    Manually schedule a dream task for a specific collection.

    This endpoint bypasses all automatic dream conditions (document threshold,
    minimum hours between dreams) and schedules the dream task for a future execution.

    Currently this endpoint only supports scheduling immediate dreams. In the future,
    users may pass a cron-style expression to schedule dreams at specific times.
    """
    # Check if dreams are enabled
    if not settings.DREAM.ENABLED:
        raise HTTPException(
            status_code=400,
            detail="Dreams are not enabled in the system configuration",
        )

    # Default observed to observer if not provided
    observer = request.observer
    observed = request.observed if request.observed is not None else request.observer
    dream_type = request.dream_type

    # The authoritative observed-position check lives in enqueue_dream, in the same
    # transaction as the queue insert. Nothing expensive happens before it here, so
    # no early duplicate is needed.

    # A dream scheduled by hand ends an auto workspace's dry run before it's
    # queued. The scope check runs first here, so a refused dream doesn't end
    # it; enqueue_dream checks again with the insert (a peer flagged as a scope
    # in between has ended the dry run for nothing, which is harmless).
    async with tracked_db("dream_dry_run") as dry_run_db:
        await crud.reject_scope_observed(
            dry_run_db,
            workspace_id,
            [observed],
            action=(
                "No representation is formed of a scope, so a scope cannot be the"
                " observed peer of a dream."
            ),
        )
        seen_workspace_id = await end_dry_run(dry_run_db, workspace_id)

    await enqueue_dream(
        workspace_id,
        observer=observer,
        observed=observed,
        dream_type=dream_type,
        session_name=request.session_id,
        rebuild=request.rebuild,
        # Manual route — explicit sentinels for the DreamRunEvent
        # scheduling-context fields. Auto-schedule threads concrete
        # threshold/delay reasons (see src/dreamer/dream_scheduler.py);
        # without these, manual dreams arrive with both null and break
        # analytics joins on `trigger_reason`.
        trigger_reason="manual",
        delay_reason="immediate",
        expected_workspace_id=seen_workspace_id,
    )

    logger.info(
        "Manually scheduled dream: %s for %s/%s/%s (session: %s)",
        dream_type.value,
        workspace_id,
        observer,
        observed,
        request.session_id,
    )


@router.post(
    "/{workspace_id}/chat",
    summary="Workspace Chat",
    responses={
        200: {
            "content": {
                "application/json": {
                    "schema": schemas.DialecticResponse.model_json_schema()
                },
                "text/event-stream": {},
            },
        },
    },
)
async def chat(
    workspace_id: str = Path(...),
    options: schemas.WorkspaceChatOptions = Body(...),
    jwt_params: JWTParams = Depends(require_auth(workspace_name="workspace_id")),
):
    """Query the entire workspace using natural language. Runs the Dialectic agent over every peer in the workspace rather than a single (observer, observed) pair: there is no anchor peer and no `target`.

    Pass `session_id` to narrow message tools to one session, or `scope` to restrict recall to the union of the named scopes' member sessions (always an allowlist, even for a single name; a scope with no member sessions recalls nothing). `session_id` and `scope` are mutually exclusive.

    Set `stream: true` to receive the answer as a `text/event-stream` of `{"delta": {"content": ...}, "done": false}` chunks terminated by `{"done": true}`. Requires a workspace- or admin-level key.
    """
    session_allowlist: list[str] | None = None
    if options.scope is not None:
        validate_scope_read_option(
            filters=None,
            session_id=options.session_id,
            jwt_params=jwt_params,
        )
        names = [options.scope] if isinstance(options.scope, str) else options.scope
        async with tracked_db(
            "workspaces.chat.resolve_scope", read_only=True
        ) as scope_db:
            session_allowlist = await crud.resolve_scope_session_union(
                scope_db, workspace_id, names
            )
        if len(session_allowlist) > MAX_SESSION_ALLOWLIST_ENTRIES:
            raise ValidationException(
                "The scopes' combined membership exceeds the maximum of "
                + f"{MAX_SESSION_ALLOWLIST_ENTRIES} sessions per request"
            )

    response_model: type[BaseModel] | None = None
    if options.response_format is not None:
        try:
            response_model = json_response_schema_to_pydantic(options.response_format)
        except ValueError as e:
            raise ValidationException(f"Invalid response_format: {e}") from None

    if settings.METRICS.ENABLED:
        prometheus_metrics.record_dialectic_call(
            workspace_name=workspace_id,
            reasoning_level=options.reasoning_level,
        )

    evidence = EvidenceAccumulator() if options.include_evidence else None

    if options.stream:
        return StreamingResponse(
            format_dialectic_sse_stream(
                workspace_chat_stream(
                    workspace_name=workspace_id,
                    session_name=options.session_id,
                    query=options.query,
                    reasoning_level=options.reasoning_level,
                    response_model=response_model,
                    session_allowlist=session_allowlist,
                    evidence=evidence,
                    as_of=options.as_of,
                ),
                evidence,
            ),
            media_type="text/event-stream",
        )

    response = await workspace_chat(
        workspace_name=workspace_id,
        session_name=options.session_id,
        query=options.query,
        reasoning_level=options.reasoning_level,
        response_model=response_model,
        session_allowlist=session_allowlist,
        evidence=evidence,
        as_of=options.as_of,
    )
    return schemas.DialecticResponse(
        content=response if response else None,
        evidence=evidence.build() if evidence is not None else None,
    )
