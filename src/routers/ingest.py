"""The ingest route: source records in, messages out, mapped and deduplicated.

`POST /v3/workspaces/{workspace_id}/ingest` takes up to 100 records and answers
one outcome per record. The write runs in src/crud/ingest.py; this module
authorizes it, retries it on transient lock failures, and does the post-commit
work the message route does (events, metrics, immediate embedding), then queues
the new records' derivation (src/deriver/ingest_enqueue.py).

`POST /v3/workspaces/{workspace_id}/ingest/derive` releases records ingested with
`derive: "later"` and queues them the same way.
"""

import datetime
import logging
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable
from functools import partial
from typing import Any, TypeVar

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Body,
    Depends,
    HTTPException,
    Path,
    Query,
)
from fastapi_pagination.bases import AbstractParams
from sqlalchemy import func, select
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession

from src import models, schemas
from src.cache.client import safe_cache_delete
from src.config import settings
from src.crud.ingest import (
    IngestRaced,
    after_commit,
    batch_fingerprint,
    batch_sources,
    count_deferred,
    in_dry_run_now,
    ingest_batch,
    release_deferred,
    remember_unwritten_initial_batch,
)
from src.crud.ingest_decisions import decisions_query, record_account
from src.crud.ingest_decisions import to_schema as decision_schema
from src.crud.ingest_dry_run import SourceKey, read_dry_run, workspace_sources
from src.crud.ingest_estimate import first_import, organizer_linked, pace
from src.crud.ingest_hold import (
    HoldOutcome,
    after_release,
    announce_messages,
    discard_people,
    release_people,
)
from src.crud.ingest_link import link_directly, reset_import, unlink_account
from src.crud.ingest_refresh import queue_refresh
from src.crud.ingest_status import (
    get_ingest_status,
    peers_query,
    require_auto_workspace,
    require_auto_workspaces_enabled,
    session_summaries,
    sessions_query,
)
from src.crud.ingest_suggestions import (
    accept_suggestion,
    current_peers,
    dismiss_suggestion,
    excluded_subjects,
    kept_peers,
    suggestions_query,
    to_schema,
    undo_suggestion,
)
from src.crud.ingest_sync import (
    forget_sync_state,
    get_sync_state,
    list_sync_states,
    save_sync_state,
)
from src.crud.peer import peer_cache_key
from src.crud.session import session_cache_key
from src.dependencies import db, read_db, tracked_db
from src.deriver.ingest_enqueue import enqueue_session
from src.dreamer.dream_scheduler import get_dream_scheduler
from src.exceptions import ResourceNotFoundException, ValidationException
from src.reconciler.embed_now import embed_task_gate
from src.security import require_auth
from src.telemetry import prometheus_metrics
from src.utils.pagination import (
    CursorPage,
    Page,
    paginate_offset_or_cursor,
    pagination_params,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/workspaces/{workspace_id}/ingest",
    tags=["ingest"],
    responses={
        405: {
            "model": schemas.ErrorResponse,
            "description": "Auto workspaces are off on this server",
        }
    },
)

# Deadlock, serialization failure, lock not available (lock_timeout).
_RETRYABLE_SQLSTATES = frozenset({"40P01", "40001", "55P03"})
_ATTEMPTS = 3

_T = TypeVar("_T")


def _sqlstate(error: DBAPIError) -> str | None:
    original = getattr(error, "orig", None)
    return getattr(original, "sqlstate", None) or getattr(original, "pgcode", None)


async def _remember_unwritten_batch(
    db: AsyncSession,
    workspace_name: str,
    batch: schemas.IngestBatch,
    sources: frozenset[SourceKey],
) -> None:
    """Note a failed derive-now batch that began in the dry run.

    It may have ended the dry run before failing, with nothing of it stored:
    its retry should still be the initial import, not a batch after the dry
    run whose new accounts are held. A failure here is logged; the batch's own
    error is the one to report.
    """
    await db.rollback()
    try:
        async with tracked_db("ingest_unwritten_batch") as note_db:
            await remember_unwritten_initial_batch(
                note_db, workspace_name, batch_fingerprint(batch), sources
            )
    except Exception:
        logger.exception(
            "Couldn't note the failed batch that ended workspace %s's dry run",
            workspace_name,
        )


async def _with_retries(
    db: AsyncSession, workspace_name: str, write: Callable[[], Awaitable[_T]]
) -> _T:
    """Run a write transaction, retrying it whole on transient lock failures.

    Raises:
        HTTPException: 503 once the retries are spent; nothing was committed.
    """
    for attempt in range(1, _ATTEMPTS + 1):
        try:
            return await write()
        except DBAPIError as error:
            await db.rollback()
            if _sqlstate(error) not in _RETRYABLE_SQLSTATES:
                raise
            reason = _sqlstate(error)
        except IngestRaced:
            await db.rollback()
            reason = "a concurrent batch or reset changed what it read"
        logger.info(
            "Ingest attempt %d/%d in workspace %s hit contention (%s)",
            attempt,
            _ATTEMPTS,
            workspace_name,
            reason,
        )
    raise HTTPException(
        status_code=503,
        detail="Ingest could not finish because of lock contention; nothing was"
        + " written. Resend the same request.",
        headers={"Retry-After": "1"},
    )


async def _enqueue(
    db: AsyncSession, workspace_name: str, session_names: Iterable[str]
) -> set[str]:
    """Queue the sessions' pending records now; return the sessions fully queued.

    A session whose fence is held (another batch or a deletion on it) or whose
    enqueue fails keeps its records `pending`, and the reconciler's sweep queues
    them; the records' own transaction has committed either way.
    """
    queued: set[str] = set()
    for session_name in sorted(set(session_names)):
        try:
            enqueued = await enqueue_session(db, workspace_name, session_name)
        except Exception:
            await db.rollback()
            logger.exception(
                "Couldn't enqueue ingested records for %s/%s; the sweep will",
                workspace_name,
                session_name,
            )
            continue
        if not enqueued.skipped:
            queued.add(session_name)
    return queued


def _record_outcomes(results: list[schemas.IngestRecordResult]) -> None:
    counts = Counter((result.outcome, result.reason or "") for result in results)
    for (outcome, reason), count in counts.items():
        prometheus_metrics.record_ingest_records(
            outcome=outcome, reason=reason, count=count
        )


async def _cancel_dreams(workspace_name: str, authors: set[str]) -> None:
    """Cancel the authors' pending dreams: they're active again. Best-effort."""
    scheduler = get_dream_scheduler()
    if scheduler is None:
        return
    for peer_name in sorted(authors):
        try:
            await scheduler.cancel_dreams_for_observed(workspace_name, peer_name)
        except Exception:
            logger.exception(
                "Couldn't cancel pending dreams for %s in %s", peer_name, workspace_name
            )


@router.post(
    "",
    response_model=schemas.IngestResponse,
    dependencies=[Depends(require_auth(workspace_name="workspace_id"))],
    responses={
        404: {"model": schemas.ErrorResponse, "description": "Workspace not found"},
        409: {
            "model": schemas.ErrorResponse,
            "description": "The workspace isn't an auto workspace",
        },
        503: {
            "model": schemas.ErrorResponse,
            "description": "Contention outlasted the retries; nothing was written."
            + " Resending the same batch is safe.",
        },
    },
)
async def ingest(
    background_tasks: BackgroundTasks,
    workspace_id: str = Path(..., description="ID of the workspace"),
    batch: schemas.IngestBatch = Body(..., description="The records to ingest"),
    db: AsyncSession = db,
) -> schemas.IngestResponse:
    """Ingest source records as messages.

    Honcho maps each record to a session and peers from its source context and
    deduplicates it on its source identity (`source_id`, or a hash of its
    content), so resending a batch is always safe. The response has one outcome
    per record, in request order: `created`, `duplicate`, or `rejected` with a
    reason. The workspace must be an auto workspace (created with `auto: true`).
    Only workspace and admin keys may ingest: one batch can create sessions and
    peers anywhere in the workspace.

    Experimental: ingest may change or stop working without notice.
    """
    require_auto_workspaces_enabled()
    # Read once, so a retry after the first attempt ended its sources' dry runs
    # still treats this batch's accounts as their initial import.
    began_in_dry_run = await in_dry_run_now(db, workspace_id, batch_sources(batch))
    try:
        outcome = await _with_retries(
            db,
            workspace_id,
            lambda: ingest_batch(
                db, workspace_id, batch, began_in_dry_run=began_in_dry_run
            ),
        )
    except Exception:
        if began_in_dry_run and batch.derive == "now":
            await _remember_unwritten_batch(db, workspace_id, batch, began_in_dry_run)
        raise

    await after_commit(workspace_id, outcome)
    await _cancel_dreams(workspace_id, outcome.authors)
    queued: set[str] = set()
    if outcome.derive == "now":
        queued = await _enqueue(db, workspace_id, outcome.created_messages)
    # Everything pending in a fully queued session is queued now, including a
    # duplicate of a record this batch or an earlier one left pending.
    results = [
        result.model_copy(update={"derivation": "queued"})
        if result.derivation == "pending" and result.session_id in queued
        else result
        for result in outcome.results
    ]
    if settings.METRICS.ENABLED:
        _record_outcomes(results)

    announce_messages(
        workspace_id, outcome.created_messages, outcome.created_token_counts
    )
    for message_ids in outcome.created_messages.values():
        # Embed immediately so ingested messages are searchable within seconds;
        # the reconciler is the fallback, as on the message route. Deferred
        # messages have no embedding rows until they're released.
        if settings.EMBED_MESSAGES and outcome.derive == "now":
            embed_task_gate.try_schedule(background_tasks, message_ids)

    return schemas.IngestResponse(records=results)


@router.post(
    "/derive",
    response_model=schemas.IngestDeriveResponse,
    dependencies=[Depends(require_auth(workspace_name="workspace_id"))],
    responses={
        404: {"model": schemas.ErrorResponse, "description": "Workspace not found"},
        503: {
            "model": schemas.ErrorResponse,
            "description": "Contention outlasted the retries; nothing was released."
            + " Calling again is safe.",
        },
    },
)
async def derive(
    workspace_id: str = Path(..., description="ID of the workspace"),
    body: schemas.IngestDeriveRequest | None = Body(default=None),
    db: AsyncSession = db,
) -> schemas.IngestDeriveResponse:
    """Derive records that were ingested with `derive: "later"`.

    Each call releases up to 1,000 deferred records, a session at a time, and
    queues their derivation. Call again until `remaining` is 0. The body, when
    given, narrows what is released and counted: one source's sessions, whole,
    and records stored before a time. A derive with `source` ends the dry run of
    that source's instances (that one with `source_instance`); one without ends
    every source's. Configuration and observers are resolved when a record is
    queued, not when it was ingested. Only workspace and admin keys may call it.

    Experimental: ingest may change or stop working without notice.
    """
    require_auto_workspaces_enabled()
    filters = (body or schemas.IngestDeriveRequest()).model_dump()
    released = await _with_retries(
        db, workspace_id, lambda: release_deferred(db, workspace_id, **filters)
    )
    await _enqueue(db, workspace_id, released.sessions)
    remaining = await count_deferred(db, workspace_id, **filters)
    await db.commit()
    return schemas.IngestDeriveResponse(pending=released.pending, remaining=remaining)


@router.get(
    "/status",
    response_model=schemas.IngestStatus,
    dependencies=[Depends(require_auth(workspace_name="workspace_id"))],
    responses={
        404: {"model": schemas.ErrorResponse, "description": "Workspace not found"},
        409: {"model": schemas.ErrorResponse, "description": "Not an auto workspace"},
    },
)
async def status(
    workspace_id: str = Path(..., description="ID of the workspace"),
    db: AsyncSession = read_db,
) -> schemas.IngestStatus:
    """What the workspace's imports produced, for review before deriving.

    Records by derivation state, the tokens still deferred, and how many peers
    and sessions the records map to, with how many of each are not modeled.
    Only workspace and admin keys may call it.

    Experimental: ingest may change or stop working without notice.
    """
    workspace = await require_auto_workspace(db, workspace_id)
    return await get_ingest_status(db, workspace)


@router.get(
    "/estimate",
    response_model=schemas.IngestEstimate,
    dependencies=[Depends(require_auth(workspace_name="workspace_id"))],
    responses={
        404: {"model": schemas.ErrorResponse, "description": "Workspace not found"},
        409: {"model": schemas.ErrorResponse, "description": "Not an auto workspace"},
    },
)
async def estimate(
    workspace_id: str = Path(..., description="ID of the workspace"),
    days: list[int] = Query(
        default=[7, 30],
        description="Pace windows in days, 1 to 365, at most 4",
    ),
    source: str | None = Query(
        default=None,
        description="Only this source: its pace, and the first import of the"
        + " sessions deriving it would release",
    ),
    source_instance: str | None = Query(
        default=None, description="With `source`: only this instance of it"
    ),
    db: AsyncSession = read_db,
) -> schemas.IngestEstimate:
    """The tokens the workspace's imports will derive, per source instance.

    `first_import`: the deferred records that will be derived. `pace`: tokens
    per month at the pace of each window, by the messages' own times; a window
    ends at the source's newest message. Only what the deriver will model is
    counted, and these are the tokens hosted Honcho bills for ingestion. Only
    workspace and admin keys may call it.

    Experimental: ingest may change or stop working without notice.
    """
    windows = sorted(set(days))
    if not windows or len(windows) > 4 or not all(1 <= d <= 365 for d in windows):
        raise ValidationException("days takes 1 to 4 windows, each 1 to 365")
    if source_instance is not None and source is None:
        raise ValidationException("source_instance needs source")
    workspace = await require_auto_workspace(db, workspace_id)
    as_of = await db.scalar(select(func.statement_timestamp()))
    assert as_of is not None
    first = await first_import(
        db, workspace, as_of=as_of, source=source, source_instance=source_instance
    )
    paced = await pace(
        db, workspace, days=windows, source=source, source_instance=source_instance
    )
    dry_run = await read_dry_run(db, workspace_id)
    if dry_run is None:
        raise ResourceNotFoundException(f"Workspace {workspace_id} not found")
    # Whether the derive this estimate is for would end a dry run: of the
    # source's instances with `source`, else of every source, unseen ones too.
    ends_a_dry_run = (
        any(
            dry_run.on(*key)
            for key in await workspace_sources(
                db, workspace_id, source, source_instance
            )
        )
        if source is not None
        else dry_run.auto and dry_run.derived_at is None
    )
    linked = await organizer_linked(db, workspace_id)
    sources: list[schemas.IngestEstimateSource] = []
    for key in sorted({*first, *paced}, key=lambda k: (k.source, k.source_instance)):
        totals = first.get(key)
        sources.append(
            schemas.IngestEstimateSource(
                source=key.source,
                source_instance=key.source_instance,
                first_import=schemas.IngestEstimateTotals(
                    records=totals.records if totals else 0,
                    tokens=totals.tokens if totals else 0,
                ),
                pace=[schemas.IngestEstimatePace(**vars(p)) for p in paced.get(key, [])]
                or [
                    schemas.IngestEstimatePace(
                        days=d,
                        window_end=None,
                        covered_days=0.0,
                        partial=True,
                        records=0,
                        tokens=0,
                        tokens_per_month=0,
                    )
                    for d in windows
                ],
                dry_run=dry_run.on(key.source, key.source_instance),
                organizer_linked=linked.get(key, 0),
            )
        )
    return schemas.IngestEstimate(
        sources=sources,
        total=schemas.IngestEstimateTotal(
            first_import=schemas.IngestEstimateTotals(
                records=sum(s.first_import.records for s in sources),
                tokens=sum(s.first_import.tokens for s in sources),
            ),
            pace=[
                schemas.IngestEstimateTotalPace(
                    days=d,
                    tokens_per_month=sum(s.pace[i].tokens_per_month for s in sources),
                )
                for i, d in enumerate(windows)
            ],
        ),
        as_of=as_of,
        dry_run=ends_a_dry_run,
    )


@router.get(
    "/peers",
    response_model=Page[schemas.IngestPeer] | CursorPage[schemas.IngestPeer],
    dependencies=[Depends(require_auth(workspace_name="workspace_id"))],
    responses={
        404: {"model": schemas.ErrorResponse, "description": "Workspace not found"},
        409: {"model": schemas.ErrorResponse, "description": "Not an auto workspace"},
    },
)
async def peers(
    workspace_id: str = Path(..., description="ID of the workspace"),
    since: datetime.datetime | None = Query(
        None,
        description="Count only records whose message is from this time on, by the"
        + " message's own time, and rank by that count",
    ),
    until: datetime.datetime | None = Query(
        None,
        description="Count only records whose message is from before this time",
    ),
    held: bool = Query(False, description="Only peers with records held for review"),
    params: AbstractParams = Depends(pagination_params),
    db: AsyncSession = read_db,
):
    """The peers created for imported accounts, most records first.

    Each lists its accounts (source, ID and display name), how many records
    they wrote, how many are held for review and since when, and whether the
    peer is modeled. With `since` or `until`, `messages` counts the records in
    that window and the list is ranked by it; peers with none there are listed
    with 0. With `held`, only the peers with held records are listed. Only
    workspace and admin keys may call it.
    Experimental: ingest may change or stop working without notice.

    """
    # A time without an offset is UTC.
    since = since.replace(tzinfo=datetime.UTC) if since and not since.tzinfo else since
    until = until.replace(tzinfo=datetime.UTC) if until and not until.tzinfo else until
    if since is not None and until is not None and since >= until:
        raise ValidationException("since must be before until")
    await require_auto_workspace(db, workspace_id)
    # Rows, not entities: there is nothing to deduplicate, and the accounts
    # column holds JSON, which can't be hashed.
    return await paginate_offset_or_cursor(
        db,
        peers_query(workspace_id, since=since, until=until, held=held),
        params,
        unique=False,
    )


@router.get(
    "/sessions",
    response_model=Page[schemas.IngestSessionSummary]
    | CursorPage[schemas.IngestSessionSummary],
    dependencies=[Depends(require_auth(workspace_name="workspace_id"))],
    responses={
        404: {"model": schemas.ErrorResponse, "description": "Workspace not found"},
        409: {"model": schemas.ErrorResponse, "description": "Not an auto workspace"},
    },
)
async def sessions(
    workspace_id: str = Path(..., description="ID of the workspace"),
    params: AbstractParams = Depends(pagination_params),
    db: AsyncSession = read_db,
):
    """The sessions created for imported containers, most records first.

    Each gives its container's display name and source, how many records it
    holds, and whether reasoning is on for it. Only workspace and admin keys may
    call it.
    Experimental: ingest may change or stop working without notice.

    """
    workspace = await require_auto_workspace(db, workspace_id)
    # Rows, not entities: there is nothing to deduplicate, and their JSON
    # columns can't be hashed. `modeled` is resolved per row as the deriver
    # resolves a session's reasoning setting.
    return await paginate_offset_or_cursor(
        db,
        sessions_query(workspace_id),
        params,
        unique=False,
        transformer=partial(session_summaries, workspace=workspace),
    )


_LINK_RESPONSES: dict[int | str, dict[str, Any]] = {
    404: {"model": schemas.ErrorResponse, "description": "Workspace or peer not found"},
    409: {
        "model": schemas.ErrorResponse,
        "description": "Not an auto workspace, or the peers involved already have"
        + " imported messages: reset the import first",
    },
    503: {
        "model": schemas.ErrorResponse,
        "description": "Contention outlasted the retries; nothing changed. Calling"
        + " again is safe.",
    },
}


@router.post(
    "/link",
    response_model=schemas.IngestLinkResult,
    dependencies=[Depends(require_auth(workspace_name="workspace_id"))],
    responses=_LINK_RESPONSES,
)
async def link(
    workspace_id: str = Path(..., description="ID of the workspace"),
    body: schemas.IngestLink = Body(...),
    db: AsyncSession = db,
) -> schemas.IngestLinkResult:
    """Link imported peers into one.

    Every account of the other peers maps to the first from now on, so every
    later import puts their records on one person. While every source of
    their accounts is in its dry run, the records already stored move too: the
    kept peer becomes their author and takes the merged peers' places in
    sessions (`moved_records`, `sessions`). Once the dry run of any of those
    sources has ended nothing already imported moves:
    the peers being merged must have no imported messages, so reset the
    import (`POST /ingest/reset`), link, then import again. Either way,
    nothing may have been derived about them. Logged in
    `GET /ingest/decisions`. Only workspace and admin keys may call it.

    Experimental: ingest may change or stop working without notice.
    """
    await require_auto_workspace(db, workspace_id)
    released: list[HoldOutcome] = []

    async def attempt() -> schemas.IngestLinkResult:
        released.clear()
        return await link_directly(db, workspace_id, body.peers, released=released)

    result = await _with_retries(db, workspace_id, attempt)
    await db.commit()
    for name in body.peers:
        await safe_cache_delete(peer_cache_key(workspace_id, name))
    for name in result.sessions:
        await safe_cache_delete(session_cache_key(workspace_id, name))
    await after_release(db, workspace_id, released)
    return result


@router.post(
    "/unlink",
    response_model=schemas.IngestUnlinkResult,
    dependencies=[Depends(require_auth(workspace_name="workspace_id"))],
    responses=_LINK_RESPONSES,
)
async def unlink(
    workspace_id: str = Path(..., description="ID of the workspace"),
    body: schemas.IngestUnlink = Body(...),
    db: AsyncSession = db,
) -> schemas.IngestUnlinkResult:
    """Take a linked account back out.

    The account maps to the peer it was linked from again. During the dry
    run its stored records go back to that peer, who rejoins their
    sessions; once the dry run has ended, its records must not be imported
    yet: reset the import first. Logged in `GET /ingest/decisions`. Only
    workspace and admin keys may call it.

    Experimental: ingest may change or stop working without notice.
    """
    await require_auto_workspace(db, workspace_id)
    result = await _with_retries(
        db,
        workspace_id,
        lambda: unlink_account(db, workspace_id, body.peer, body.account),
    )
    await db.commit()
    for name in (body.peer, result.peer_id):
        await safe_cache_delete(peer_cache_key(workspace_id, name))
    for name in result.sessions:
        await safe_cache_delete(session_cache_key(workspace_id, name))
    return result


_HOLD_RESPONSES: dict[int | str, dict[str, Any]] = {
    404: {"model": schemas.ErrorResponse, "description": "Workspace not found"},
    409: {
        "model": schemas.ErrorResponse,
        "description": "Not an auto workspace, or a peer has nothing held",
    },
    503: {
        "model": schemas.ErrorResponse,
        "description": "Contention outlasted the retries; nothing changed. Calling"
        + " again is safe.",
    },
}


@router.post(
    "/release",
    response_model=schemas.IngestHoldResult,
    dependencies=[Depends(require_auth(workspace_name="workspace_id"))],
    responses=_HOLD_RESPONSES,
)
async def release(
    workspace_id: str = Path(..., description="ID of the workspace"),
    body: schemas.IngestPeers = Body(...),
    db: AsyncSession = db,
) -> schemas.IngestHoldResult:
    """Release peers whose accounts were held for review.

    After the dry run, records from an account the workspace hadn't seen wait,
    unwritten, until someone decides who it is. Releasing writes them as
    messages by the peer, in their sessions, and queues their derivation;
    the peer joins the sessions of the records it took part in. To put a held
    account on a peer who already exists, link them instead
    (`POST /ingest/link`). Logged in `GET /ingest/decisions`. Only workspace
    and admin keys may call it.

    Experimental: ingest may change or stop working without notice.
    """
    await require_auto_workspace(db, workspace_id)
    outcome = await _with_retries(
        db, workspace_id, lambda: release_people(db, workspace_id, body.peers)
    )
    await db.commit()
    await after_release(db, workspace_id, [outcome])
    return schemas.IngestHoldResult(peers=outcome.peers, records=outcome.records)


@router.post(
    "/discard",
    response_model=schemas.IngestHoldResult,
    dependencies=[Depends(require_auth(workspace_name="workspace_id"))],
    responses=_HOLD_RESPONSES,
)
async def discard(
    workspace_id: str = Path(..., description="ID of the workspace"),
    body: schemas.IngestPeers = Body(...),
    db: AsyncSession = db,
) -> schemas.IngestHoldResult:
    """Discard peers whose accounts were held for review.

    Their held records are dropped, with nothing kept, and every later record
    from those accounts is dropped as it arrives. Logged in
    `GET /ingest/decisions`. Only workspace and admin keys may call it.

    Experimental: ingest may change or stop working without notice.
    """
    await require_auto_workspace(db, workspace_id)
    outcome = await _with_retries(
        db, workspace_id, lambda: discard_people(db, workspace_id, body.peers)
    )
    await db.commit()
    for name in outcome.peers:
        await safe_cache_delete(peer_cache_key(workspace_id, name))
    return schemas.IngestHoldResult(peers=outcome.peers, records=outcome.records)


@router.post(
    "/reset",
    response_model=schemas.IngestResetResponse,
    status_code=202,
    dependencies=[Depends(require_auth(workspace_name="workspace_id"))],
    responses=_LINK_RESPONSES,
)
async def reset(
    workspace_id: str = Path(..., description="ID of the workspace"),
    db: AsyncSession = db,
) -> schemas.IngestResetResponse:
    """Delete every session holding imported records, to import again.

    Each session is marked inactive at once and deleted in the background, as
    `DELETE /sessions/{id}` does, with its messages, memberships and ingest
    records. Peers, their configuration and links stay; a session's own
    configuration goes with it. `GET /ingest/status` counts only active
    sessions, so it shows the reset straight away. Only workspace and admin
    keys may call it.

    Experimental: ingest may change or stop working without notice.
    """
    await require_auto_workspace(db, workspace_id)
    sessions = await _with_retries(
        db, workspace_id, lambda: reset_import(db, workspace_id)
    )
    await db.commit()
    for name in sessions:
        await safe_cache_delete(session_cache_key(workspace_id, name))
    return schemas.IngestResetResponse(sessions=sessions)


# ---------------------------------------------------------------------------
# Sync states
# ---------------------------------------------------------------------------

_SYNC_RESPONSES: dict[int | str, dict[str, Any]] = {
    404: {
        "model": schemas.ErrorResponse,
        "description": "Workspace not found, or no state saved for the source",
    },
    409: {
        "model": schemas.ErrorResponse,
        "description": "Not an auto workspace, or the state changed since the"
        + " revision the connector read",
    },
}

_SOURCE = Path(
    ...,
    max_length=64,
    pattern=schemas.RESOURCE_NAME_PATTERN,
    description="The source, e.g. `discord`",
)
_SOURCE_INSTANCE = Path(
    ...,
    max_length=128,
    pattern=schemas.RESOURCE_NAME_PATTERN,
    description="The server, team or account inside the source",
)


def _sync_state(state: models.IngestSyncState) -> schemas.IngestSyncState:
    return schemas.IngestSyncState(
        source=state.source,
        source_instance=state.source_instance,
        last_synced_at=state.last_synced_at,
        last_record_at=state.last_record_at,
        error=state.error,
        position=state.position,
        revision=state.revision,
    )


@router.get(
    "/sync",
    response_model=list[schemas.IngestSyncSource],
    dependencies=[Depends(require_auth(workspace_name="workspace_id"))],
    responses=_SYNC_RESPONSES,
)
async def list_sync(
    workspace_id: str = Path(..., description="ID of the workspace"),
    db: AsyncSession = read_db,
) -> list[schemas.IngestSyncSource]:
    """The sources connectors follow in this workspace, with each one's last sync.

    Only workspace and admin keys may call it.

    Experimental: ingest may change or stop working without notice.
    """
    await require_auto_workspace(db, workspace_id)
    return [
        schemas.IngestSyncSource(
            source=state.source,
            source_instance=state.source_instance,
            last_synced_at=state.last_synced_at,
            last_record_at=state.last_record_at,
            error=state.error,
        )
        for state in await list_sync_states(db, workspace_id)
    ]


@router.get(
    "/sync/{source}/{source_instance}",
    response_model=schemas.IngestSyncState,
    dependencies=[Depends(require_auth(workspace_name="workspace_id"))],
    responses=_SYNC_RESPONSES,
)
async def get_sync(
    workspace_id: str = Path(..., description="ID of the workspace"),
    source: str = _SOURCE,
    source_instance: str = _SOURCE_INSTANCE,
    db: AsyncSession = read_db,
) -> schemas.IngestSyncState:
    """Where the connector following a source has got to: its saved position.

    A connector reads it when it starts, to carry on from there; 404 means read
    the source from the start. Only workspace and admin keys may call it.

    Experimental: ingest may change or stop working without notice.
    """
    await require_auto_workspace(db, workspace_id)
    state = await get_sync_state(db, workspace_id, source, source_instance)
    if state is None:
        raise ResourceNotFoundException(
            f"No sync state saved for {source}/{source_instance}"
        )
    return _sync_state(state)


@router.put(
    "/sync/{source}/{source_instance}",
    response_model=schemas.IngestSyncState,
    dependencies=[Depends(require_auth(workspace_name="workspace_id"))],
    responses=_SYNC_RESPONSES,
)
async def save_sync(
    workspace_id: str = Path(..., description="ID of the workspace"),
    source: str = _SOURCE,
    source_instance: str = _SOURCE_INSTANCE,
    body: schemas.IngestSyncStateSave = Body(...),
    db: AsyncSession = db,
) -> schemas.IngestSyncState:
    """Save where the connector following a source has got to.

    Pass the `revision` you read to save only if nothing else has saved since:
    a second runner on the same source, or a reset that forgot the state, makes
    it a 409. The response has the new revision. Only workspace and admin keys
    may call it.

    Experimental: ingest may change or stop working without notice.
    """
    require_auto_workspaces_enabled()
    state = await save_sync_state(
        db,
        workspace_id,
        source,
        source_instance,
        position=body.position,
        expected_revision=body.revision,
        last_record_at=body.last_record_at,
        error=body.error,
    )
    return _sync_state(state)


@router.delete(
    "/sync/{source}/{source_instance}",
    response_model=schemas.IngestSyncForgotten,
    dependencies=[Depends(require_auth(workspace_name="workspace_id"))],
    responses=_SYNC_RESPONSES,
)
async def forget_sync(
    workspace_id: str = Path(..., description="ID of the workspace"),
    source: str = _SOURCE,
    source_instance: str = _SOURCE_INSTANCE,
    db: AsyncSession = db,
) -> schemas.IngestSyncForgotten:
    """Forget a source's sync state, so its connector reads it from the start.

    Only workspace and admin keys may call it.

    Experimental: ingest may change or stop working without notice.
    """
    await require_auto_workspace(db, workspace_id)
    return schemas.IngestSyncForgotten(
        forgotten=await forget_sync_state(db, workspace_id, source, source_instance)
    )


# ---------------------------------------------------------------------------
# Suggested links
# ---------------------------------------------------------------------------

_SUGGESTION_RESPONSES: dict[int | str, dict[str, Any]] = {
    404: {
        "model": schemas.ErrorResponse,
        "description": "Workspace, suggestion, or its account or session not found",
    },
    409: {
        "model": schemas.ErrorResponse,
        "description": "Not an auto workspace; the suggestion was already decided the"
        + " other way; the peers have imported messages (reset the import first);"
        + " or a bot's peer holds other accounts too",
    },
    422: {
        "model": schemas.ErrorResponse,
        "description": "`keep` given for a suggestion that links no one",
    },
    503: _LINK_RESPONSES[503],
}


@router.post(
    "/suggestions/refresh",
    response_model=schemas.IngestSuggestionsRefresh,
    status_code=202,
    dependencies=[Depends(require_auth(workspace_name="workspace_id"))],
    responses={
        404: {"model": schemas.ErrorResponse, "description": "Workspace not found"},
        409: {"model": schemas.ErrorResponse, "description": "Not an auto workspace"},
    },
)
async def refresh_suggestions(
    workspace_id: str = Path(..., description="ID of the workspace"),
    db: AsyncSession = db,
) -> schemas.IngestSuggestionsRefresh:
    """Queue a refresh of the suggested links between the workspace's accounts.

    The refresh runs in the background and reads the imports as they are when
    it runs: `GET /ingest/status` says `refreshing` until it's done. It adds new
    suggestions and updates open ones; it never reopens one a person accepted or
    dismissed. A refresh also runs on its own a few minutes after ingest last
    changed the workspace's records (`ORGANIZER_AUTO_REFRESH`); ask for one to
    see the result sooner, and before a reset: the evidence comes from the
    imported records. Only workspace and admin keys may call it.

    Experimental: ingest may change or stop working without notice.
    """
    await require_auto_workspace(db, workspace_id)
    queued = await queue_refresh(db, workspace_id)
    await db.commit()
    return schemas.IngestSuggestionsRefresh(queued=queued)


@router.get(
    "/suggestions",
    response_model=Page[schemas.IngestSuggestion]
    | CursorPage[schemas.IngestSuggestion],
    dependencies=[Depends(require_auth(workspace_name="workspace_id"))],
    responses={
        404: {"model": schemas.ErrorResponse, "description": "Workspace not found"},
        409: {"model": schemas.ErrorResponse, "description": "Not an auto workspace"},
    },
)
async def list_suggestions(
    workspace_id: str = Path(..., description="ID of the workspace"),
    status: str = Query(
        "open",
        pattern="^(open|applied|accepted|dismissed|all)$",
        description="Only suggestions in this state, or `all`",
    ),
    confidence: str | None = Query(
        None, pattern="^(high|low)$", description="Only `high` or only `low`"
    ),
    stage: str | None = Query(
        None,
        pattern="^(rules|model)$",
        description="Only suggestions this stage made: `rules` or `model`",
    ),
    kind: str | None = Query(
        None,
        pattern="^(same_peer|bot|noisy_session)$",
        description="Only this kind: `same_peer`, `bot` or `noisy_session`",
    ),
    include_linked: bool = Query(
        False,
        description="Also list open `same_peer` suggestions whose accounts are"
        + " already one peer, which leave nothing to decide",
    ),
    params: AbstractParams = Depends(pagination_params),
    db: AsyncSession = read_db,
):
    """What the organizer noticed about the imports, strongest first, with the evidence.

    A `same_peer` suggestion names two accounts that look like one person,
    as they were when it was made, the peer each maps to now (`linked` once
    they're one), and the person accepting it would keep (`keeps`). A `bot`
    one names an account that looks like a bot its source didn't flag, and a
    `noisy_session` one a session whose records come mostly from bots
    (`excluded` once they're no longer modeled). During the dry run the
    organizer applies a `high` `same_peer` suggestion on its own (`applied`)
    unless the workspace's `organizer.apply` is false; nothing else changes
    until a suggestion is accepted. An open `same_peer` suggestion whose
    accounts are already one peer, through other links, is left out unless
    `include_linked` is true, and isn't counted in the status: an unlink that
    splits them brings it back. The evidence can reveal that two accounts
    are one person, so only workspace and admin keys may call it.

    Experimental: ingest may change or stop working without notice.
    """
    workspace = await require_auto_workspace(db, workspace_id)

    async def resolve(
        rows: list[models.IngestSuggestion],
    ) -> list[schemas.IngestSuggestion]:
        subjects = {a["subject"] for row in rows for a in row.accounts}
        peers = await current_peers(db, workspace_id, subjects)
        excluded = await excluded_subjects(db, workspace, rows)
        keeps = await kept_peers(db, workspace_id, rows, peers)
        return [to_schema(row, peers, excluded, keeps.get(row.id)) for row in rows]

    return await paginate_offset_or_cursor(
        db,
        suggestions_query(
            workspace_id,
            status=None if status == "all" else status,
            confidence=confidence,
            stage=stage,
            kind=kind,
            include_linked=include_linked,
        ),
        params,
        transformer=resolve,
    )


@router.post(
    "/suggestions/{suggestion_id}/accept",
    response_model=schemas.IngestSuggestionAccepted,
    dependencies=[Depends(require_auth(workspace_name="workspace_id"))],
    responses=_SUGGESTION_RESPONSES,
)
async def accept(
    workspace_id: str = Path(..., description="ID of the workspace"),
    suggestion_id: str = Path(..., description="ID of the suggestion"),
    body: schemas.IngestSuggestionAccept = Body(
        default_factory=schemas.IngestSuggestionAccept
    ),
    db: AsyncSession = db,
) -> schemas.IngestSuggestionAccepted:
    """Accept a suggestion.

    A `same_peer` suggestion is `POST /ingest/link` for its two peers,
    keeping the one in its `keeps` (or `keep`): during the dry run their
    stored records move, and after it the import must be reset first, as for
    a link. Accepting a pair that is already one person just marks it
    accepted, which is how a person confirms a suggestion the organizer
    applied. A `bot` suggestion turns `observe_me` off
    for the account's peer, refused when that peer holds other accounts
    too; a `noisy_session` one turns reasoning off for the session. Both apply
    to records derived from then on, as excluding them by hand does. Only
    workspace and admin keys may call it.

    Experimental: ingest may change or stop working without notice.
    """
    await require_auto_workspace(db, workspace_id)
    released: list[HoldOutcome] = []

    async def attempt() -> tuple[
        models.IngestSuggestion, schemas.IngestLinkResult | None
    ]:
        released.clear()
        return await accept_suggestion(
            db, workspace_id, suggestion_id, body.keep, released=released
        )

    row, link_result = await _with_retries(db, workspace_id, attempt)
    # Read again: a retry's rollback expired what was read before it.
    workspace = await require_auto_workspace(db, workspace_id)
    peers = await current_peers(db, workspace_id, [a["subject"] for a in row.accounts])
    accepted = to_schema(row, peers, await excluded_subjects(db, workspace, [row]))
    await db.commit()
    if row.kind == "noisy_session":
        await safe_cache_delete(session_cache_key(workspace_id, row.subject_key))
    else:
        touched = {*peers.values()}
        if row.kind == "same_peer":
            touched.update(a["subject"] for a in row.accounts)
        if link_result is not None:
            touched.update((link_result.peer_id, *link_result.merged))
            for name in link_result.sessions:
                await safe_cache_delete(session_cache_key(workspace_id, name))
        for name in touched:
            await safe_cache_delete(peer_cache_key(workspace_id, name))
    await after_release(db, workspace_id, released)
    return schemas.IngestSuggestionAccepted(suggestion=accepted, link=link_result)


@router.post(
    "/suggestions/{suggestion_id}/dismiss",
    response_model=schemas.IngestSuggestion,
    dependencies=[Depends(require_auth(workspace_name="workspace_id"))],
    responses=_SUGGESTION_RESPONSES,
)
async def dismiss(
    workspace_id: str = Path(..., description="ID of the workspace"),
    suggestion_id: str = Path(..., description="ID of the suggestion"),
    db: AsyncSession = db,
) -> schemas.IngestSuggestion:
    """Dismiss a suggestion: nothing changes, and a refresh won't bring it back.

    The organizer never applies a dismissed suggestion. One it already applied
    is taken back with `POST /ingest/suggestions/{id}/undo` instead. Only
    workspace and admin keys may call it.

    Experimental: ingest may change or stop working without notice.
    """
    await require_auto_workspace(db, workspace_id)
    row = await _with_retries(
        db, workspace_id, lambda: dismiss_suggestion(db, workspace_id, suggestion_id)
    )
    # Read again: a retry's rollback expired what was read before it.
    workspace = await require_auto_workspace(db, workspace_id)
    peers = await current_peers(db, workspace_id, [a["subject"] for a in row.accounts])
    dismissed = to_schema(row, peers, await excluded_subjects(db, workspace, [row]))
    await db.commit()
    return dismissed


@router.post(
    "/suggestions/{suggestion_id}/undo",
    response_model=schemas.IngestSuggestionUndone,
    dependencies=[Depends(require_auth(workspace_name="workspace_id"))],
    responses=_SUGGESTION_RESPONSES,
)
async def undo(
    workspace_id: str = Path(..., description="ID of the workspace"),
    suggestion_id: str = Path(..., description="ID of the suggestion"),
    db: AsyncSession = db,
) -> schemas.IngestSuggestionUndone:
    """Take back the link an applied or accepted `same_peer` suggestion made.

    Only during the dry run. Every account the link moved goes back to the
    peer it was on before, with its stored records and its places in
    sessions; one unlinked by hand since stays where it is. The suggestion
    becomes `dismissed`, so the organizer never applies it again.
    Logged in `GET /ingest/decisions`. Only workspace and admin keys may call
    it.

    Experimental: ingest may change or stop working without notice.
    """
    await require_auto_workspace(db, workspace_id)
    row, unlinked = await _with_retries(
        db, workspace_id, lambda: undo_suggestion(db, workspace_id, suggestion_id)
    )
    # Read again: a retry's rollback expired what was read before it.
    workspace = await require_auto_workspace(db, workspace_id)
    peers = await current_peers(db, workspace_id, [a["subject"] for a in row.accounts])
    undone = to_schema(row, peers, await excluded_subjects(db, workspace, [row]))
    await db.commit()
    for name in {*peers.values(), *(u.peer_id for u in unlinked)}:
        await safe_cache_delete(peer_cache_key(workspace_id, name))
    for name in {s for u in unlinked for s in u.sessions}:
        await safe_cache_delete(session_cache_key(workspace_id, name))
    return schemas.IngestSuggestionUndone(suggestion=undone, unlinked=unlinked)


@router.get(
    "/decisions",
    response_model=Page[schemas.IngestDecision] | CursorPage[schemas.IngestDecision],
    dependencies=[Depends(require_auth(workspace_name="workspace_id"))],
    responses={
        404: {
            "model": schemas.ErrorResponse,
            "description": "Workspace or record not found",
        },
        409: {"model": schemas.ErrorResponse, "description": "Not an auto workspace"},
    },
)
async def list_decisions(
    workspace_id: str = Path(..., description="ID of the workspace"),
    peer_id: str | None = Query(
        None,
        max_length=512,
        description="Only decisions about this peer: kept, merged, or the"
        + " peer one of its accounts mapped to when decided",
    ),
    record_id: str | None = Query(
        None,
        max_length=64,
        description="Only decisions about the account that wrote this record:"
        + " why the record is on the peer it is",
    ),
    params: AbstractParams = Depends(pagination_params),
    db: AsyncSession = read_db,
):
    """Who decided who is who, and why: the workspace's decision log, newest first.

    Every suggestion the organizer applied, and every one a person accepted,
    dismissed or undid, with the suggestion's evidence as it was then; every
    suggestion a refresh promoted to `high` or dropped (to `low`, withdrawn, or
    an applied link taken back because its accounts talk to each other); and
    every link and unlink a peer made directly. Like the suggestions, it can
    reveal that two accounts are one person, so only workspace and admin keys
    may call it.

    Experimental: ingest may change or stop working without notice.
    """
    await require_auto_workspace(db, workspace_id)
    account = (
        await record_account(db, workspace_id, record_id)
        if record_id is not None
        else None
    )

    async def resolve(
        rows: list[models.IngestDecision],
    ) -> list[schemas.IngestDecision]:
        return [decision_schema(row) for row in rows]

    return await paginate_offset_or_cursor(
        db,
        decisions_query(workspace_id, peer_name=peer_id, account=account),
        params,
        transformer=resolve,
    )
