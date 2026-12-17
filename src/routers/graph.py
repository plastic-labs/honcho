import asyncio
import contextlib
import datetime
import hashlib
import json
import logging
import time
from collections.abc import AsyncGenerator
from typing import cast

from fastapi import APIRouter, Body, Depends, Header, Path, Query
from fastapi.responses import JSONResponse, Response
from sqlalchemy.ext.asyncio import AsyncSession

from src.config import settings
from src.crud.graph import (
    GraphColumns,
    GraphSlice,
    build_graph_columns,
    get_graph_overview,
    get_graph_rows,
    get_graph_text,
    graph_exceeds,
    graph_too_large,
    require_graph_names,
)
from src.dependencies import read_db, tracked_db
from src.exceptions import ValidationException
from src.security import require_auth
from src.telemetry import prometheus_metrics
from src.utils.graph_arrow import MEDIA_TYPE, encode_graph
from src.utils.types import DocumentLevel

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/workspaces/{workspace_id}/graph",
    tags=["graph"],
    dependencies=[Depends(require_auth(workspace_name="workspace_id"))],
)


@router.get("/overview")
async def graph_overview(
    workspace_id: str = Path(...),
    days: bool = Query(
        False,
        description="Also return, for each perspective, its conclusions per UTC day "
        + "as [day, explicit, derived] rows. Only days with a conclusion are listed.",
    ),
    include_scopes: bool = Query(
        False,
        description="Also list perspectives whose observer is a scope. They are left "
        + "out by default, as scope peers are from the peer list.",
    ),
    db: AsyncSession = read_db,
):
    """Perspectives and conclusion counts for a workspace graph. Experimental.

    `conclusions` is what a graph that names no observer holds and what its limit
    counts: every live conclusion except those in scope perspectives, which it
    never counts, even when include_scopes lists them.
    """
    await require_graph_names(db, workspace_id, ())
    overview = await get_graph_overview(db, workspace_id, days, include_scopes)
    return {
        "workspace": overview.workspace,
        "conclusions": overview.conclusions,
        # the most conclusions GET /graph returns in one graph
        "max_conclusions": settings.GRAPH.MAX_CONCLUSIONS,
        "perspectives": [
            {
                "observer": p.observer,
                "observed": p.observed,
                "conclusions": p.conclusions,
                "total_kind": "exact",
                "derived": p.derived,
                "newest_at": p.newest_at.isoformat() if p.newest_at else None,
            }
            | (
                {}
                if p.days is None
                else {
                    "days": [
                        [day.isoformat(), explicit, derived]
                        for day, explicit, derived in p.days
                    ]
                }
            )
            for p in overview.perspectives
        ],
    }


def etag_matches(if_none_match: str | None, etag: str) -> bool:
    """Weak comparison against an If-None-Match list, as RFC 9110 13.1.2 asks."""
    if if_none_match is None:
        return False
    if if_none_match.strip() == "*":
        return True
    opaque = etag.removeprefix("W/")
    return any(
        tag.strip().removeprefix("W/") == opaque for tag in if_none_match.split(",")
    )


class GraphBusy(Exception):
    """Too many requests already wait for a graph build in this process."""

    def __init__(self, waiting: int):
        super().__init__(f"{waiting} graph requests are already waiting")
        self.waiting: int = waiting


# What one graph build is taken to last when telling a refused caller how long to
# wait. A build of 140,000 conclusions took about 1.9 s on staging.
BUILD_SECONDS = 2
RETRY_AFTER_MAX = 30


def retry_after(waiting: int) -> int:
    """Seconds until the build under way and those waiting for it should be done."""
    return min(RETRY_AFTER_MAX, BUILD_SECONDS * (waiting + 1))


class BuildSlot:
    """One graph build at a time in this process, and a bound on how many wait.

    A build holds about 1 KB per conclusion, so one at a time keeps the process
    inside its memory limit. The slot is per process, so shared-pool tenants share it.
    """

    def __init__(self) -> None:
        self._slot: asyncio.Semaphore = asyncio.Semaphore(1)
        self.waiting: int = 0

    @contextlib.asynccontextmanager
    async def claim(self, max_waiting: int) -> AsyncGenerator[None]:
        """Hold the slot, waiting for it when at most max_waiting others already do.

        Raises:
            GraphBusy: If max_waiting requests are already waiting.
        """
        # a free slot is taken without yielding to the loop, so it never counts
        if self._slot.locked():
            if self.waiting >= max_waiting:
                raise GraphBusy(self.waiting)
            self.waiting += 1
            try:
                await self._slot.acquire()
            finally:
                # also runs when the wait is cancelled, as when the caller goes away
                self.waiting -= 1
        else:
            await self._slot.acquire()
        try:
            yield
        finally:
            self._slot.release()


_build_slot = BuildSlot()


def _perspectives(values: list[str] | None) -> list[tuple[str, str]]:
    """Read each perspective value, a JSON array of an observer and an observed.

    A peer name has no reserved character to split on, so the pair is JSON.
    """
    pairs: list[tuple[str, str]] = []
    for value in values or ():
        try:
            pair: object = json.loads(value)
        except ValueError:
            pair = None
        if (
            not isinstance(pair, list)
            or len(cast("list[object]", pair)) != 2
            or not all(
                isinstance(name, str) and name for name in cast("list[object]", pair)
            )
        ):
            raise ValidationException(
                'Each perspective must be a JSON array of two peer names, such as ["alice","bob"].'
            )
        observer, observed = cast("list[str]", pair)
        pairs.append((observer, observed))
    return pairs


def _utc(moment: datetime.datetime | None) -> datetime.datetime | None:
    # the filters read a time with no offset as UTC, and so does this
    if moment is not None and moment.tzinfo is None:
        return moment.replace(tzinfo=datetime.UTC)
    return moment


_EPOCH = datetime.datetime(1970, 1, 1, tzinfo=datetime.UTC)


def described(cols: GraphColumns) -> dict[str, str]:
    """Headers that say what the graph holds, so a caller that asked for part of
    one can tell which part came back without decoding the body."""
    headers = {"Graph-Conclusions": str(len(cols.ids))}
    if cols.ids:
        # the columns are ordered by creation time
        first, last = cols.created_us[0], cols.created_us[-1]
        headers["Graph-Created-First"] = (
            _EPOCH + datetime.timedelta(microseconds=first)
        ).isoformat()
        headers["Graph-Created-Last"] = (
            _EPOCH + datetime.timedelta(microseconds=last)
        ).isoformat()
    return headers


def _encode(cols: GraphColumns) -> tuple[bytes, str]:
    body = encode_graph(cols)
    return body, '"' + hashlib.sha256(body).hexdigest()[:32] + '"'


@router.get(
    "",
    response_class=Response,
    responses={
        200: {
            "description": "The graph as an Arrow IPC stream.",
            "content": {MEDIA_TYPE: {"schema": {"type": "string", "format": "binary"}}},
        },
        304: {"description": "The graph matches the If-None-Match ETag."},
        429: {
            "description": "Too many graph requests are already waiting in this "
            + "process. Retry-After says how many seconds to wait.",
        },
    },
)
async def graph(
    workspace_id: str = Path(...),
    observer: str | None = Query(None),
    observed: str | None = Query(None),
    perspective: list[str] | None = Query(
        None,
        description="Several perspectives in one graph. Each value is a JSON array "
        + 'of an observer and an observed, such as ["alice","bob"]. Repeat the '
        + "parameter for several. Not allowed together with observer or observed.",
    ),
    session: list[str] | None = Query(
        None,
        description="Only conclusions saved under one of these sessions. "
        + "Repeat the parameter for several. A conclusion with no session never matches.",
    ),
    level: list[DocumentLevel] | None = Query(
        None,
        description="Only conclusions of these levels. Repeat the parameter for several.",
    ),
    created_after: datetime.datetime | None = Query(
        None,
        description="Only conclusions created at or after this ISO 8601 time. "
        + "A time with no offset is read as UTC.",
    ),
    created_before: datetime.datetime | None = Query(
        None,
        description="Only conclusions created before this ISO 8601 time, which is "
        + "itself left out. A time with no offset is read as UTC.",
    ),
    newest: int | None = Query(
        None,
        ge=1,
        description="Return only the newest conclusions, at most this many, and "
        + "never refuse the graph for its size. At most GRAPH_MAX_CONCLUSIONS.",
    ),
    if_none_match: str | None = Header(None),
):
    """Structure-only conclusion graph as an Arrow IPC stream. Experimental."""
    limit = settings.GRAPH.MAX_CONCLUSIONS
    if newest is not None and newest > limit:
        raise ValidationException(f"newest can be at most {limit:,}.")
    pairs = _perspectives(perspective)
    if pairs and (observer is not None or observed is not None):
        raise ValidationException(
            "Send perspective, or observer and observed, not both."
        )
    created_after, created_before = _utc(created_after), _utc(created_before)
    if (
        created_after is not None
        and created_before is not None
        and created_after >= created_before
    ):
        raise ValidationException("created_after must be earlier than created_before.")
    only = GraphSlice(
        perspectives=pairs,
        sessions=session or (),
        levels=level or (),
        created_after=created_after,
        created_before=created_before,
    )
    names = (observer, observed, *(name for pair in pairs for name in pair))
    started = time.perf_counter()
    async with tracked_db("graph", read_only=True) as db:
        await require_graph_names(db, workspace_id, names, session)
        # newest cuts the graph to size, so only a request without it can be refused
        if newest is None and await graph_exceeds(
            db, workspace_id, observer, observed, limit, only
        ):
            prometheus_metrics.record_graph_refused()
            raise graph_too_large(limit)
    probed = time.perf_counter()
    try:
        async with _build_slot.claim(settings.GRAPH.MAX_WAITING):
            claimed = time.perf_counter()
            # the connection goes back to the pool before the CPU work below
            async with tracked_db("graph", read_only=True) as db:
                rows = await get_graph_rows(
                    db, workspace_id, observer, observed, limit, only, newest
                )
            queried = time.perf_counter()
            try:
                # the thread keeps the loop from blocking outright, but the build holds the
                # GIL, so other requests on this process mostly wait until it finishes
                cols = await asyncio.to_thread(build_graph_columns, rows, limit)
            except ValidationException:
                prometheus_metrics.record_graph_refused()
                raise
            # the rows are the largest object; free them before encoding
            del rows
            built = time.perf_counter()
            body, etag = await asyncio.to_thread(_encode, cols)
            encoded = time.perf_counter()
    except GraphBusy as busy:
        prometheus_metrics.record_graph_busy()
        seconds = retry_after(busy.waiting)
        return JSONResponse(
            status_code=429,
            content={
                "detail": "Too many graphs are waiting to be built. "
                + f"Try again in {seconds} seconds."
            },
            headers={"Retry-After": str(seconds)},
        )
    stages = {
        "probe": probed - started,
        "wait": claimed - probed,
        "db": queried - claimed,
        "build": built - queried,
        "encode": encoded - built,
    }
    prometheus_metrics.record_graph_built(conclusions=len(cols.ids), stages=stages)
    timing = ", ".join(
        f"{stage};dur={seconds * 1000:.1f}" for stage, seconds in stages.items()
    )
    headers = {
        "ETag": etag,
        "Cache-Control": "private, no-cache",
        "Server-Timing": timing,
        **described(cols),
    }
    logger.info(
        "Built a conclusion graph: %d conclusions, %d links, %d bytes (%s)",
        len(cols.ids),
        len(cols.source_targets),
        len(body),
        timing,
    )
    if etag_matches(if_none_match, etag):
        return Response(status_code=304, headers=headers)
    return Response(content=body, media_type=MEDIA_TYPE, headers=headers)


TEXT_MAX_IDS = 20_000


@router.post("/text")
async def graph_text(
    workspace_id: str = Path(...),
    ids: list[str] = Body(..., embed=True, max_length=TEXT_MAX_IDS),
    db: AsyncSession = read_db,
):
    """Text, session and cited messages for a batch of conclusion ids. Experimental."""
    await require_graph_names(db, workspace_id, ())
    rows = await get_graph_text(db, workspace_id, ids)
    return {
        "items": [
            {"id": i, "content": c, "session_id": s, "source_message_ids": m}
            for i, c, s, m in rows
        ]
    }
