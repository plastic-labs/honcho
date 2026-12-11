import asyncio
import contextlib
import datetime
import hashlib
import json
import logging
import time
from collections.abc import AsyncGenerator, Sequence
from typing import Any, cast

from fastapi import APIRouter, Body, Depends, Header, Path, Query
from fastapi.responses import JSONResponse, Response
from sqlalchemy.ext.asyncio import AsyncSession

from src.config import settings
from src.crud.graph import (
    FINGERPRINT_VERSION,
    GraphColumns,
    GraphFingerprint,
    GraphSlice,
    build_graph_columns,
    get_graph_fingerprint,
    get_graph_overview,
    get_graph_rows,
    get_graph_text,
    graph_exceeds,
    graph_too_large,
    require_graph_names,
    take_fingerprint,
)
from src.dependencies import read_db, tracked_db
from src.exceptions import ValidationException
from src.security import require_auth
from src.telemetry import prometheus_metrics
from src.utils.graph_arrow import FORMAT_VERSION, MEDIA_TYPE, encode_graph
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
    db: AsyncSession = read_db,
):
    """Perspectives and conclusion counts for a workspace graph. Experimental."""
    await require_graph_names(db, workspace_id, ())
    overview = await get_graph_overview(db, workspace_id, days)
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


def described(fingerprint: GraphFingerprint) -> dict[str, str]:
    """Headers that say what the graph holds, so a caller that asked for part of
    one can tell which part came back without decoding the body."""
    headers = {"Graph-Conclusions": str(fingerprint.conclusions)}
    if fingerprint.first_us is not None and fingerprint.last_us is not None:
        headers["Graph-Created-First"] = (
            _EPOCH + datetime.timedelta(microseconds=fingerprint.first_us)
        ).isoformat()
        headers["Graph-Created-Last"] = (
            _EPOCH + datetime.timedelta(microseconds=fingerprint.last_us)
        ).isoformat()
    return headers


def etag_of(fingerprint: GraphFingerprint, request: str) -> str:
    """The graph's ETag: its rows' fingerprint, the request, and both versions.

    The body is a function of the rows the statement returns and of the Arrow
    format, so this changes whenever the body would.
    """
    text = "|".join(
        (
            FINGERPRINT_VERSION,
            FORMAT_VERSION,
            str(fingerprint.rows),
            str(fingerprint.high),
            str(fingerprint.low),
            request,
        )
    )
    return '"' + hashlib.sha256(text.encode()).hexdigest()[:32] + '"'


def _build(
    rows: Sequence[Sequence[Any]], limit: int
) -> tuple[GraphColumns, GraphFingerprint]:
    return build_graph_columns(rows, limit), take_fingerprint(rows)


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
    # what the request asked for, so two requests never share an ETag by accident
    asked = json.dumps(
        [
            observer,
            observed,
            pairs,
            session,
            level,
            created_after.isoformat() if created_after else None,
            created_before.isoformat() if created_before else None,
            newest,
        ]
    )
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
        if if_none_match is not None:
            # Postgres sums the fingerprint of the rows, so an unchanged graph is
            # confirmed with no row fetched, no build and no wait for the slot
            known = await get_graph_fingerprint(
                db, workspace_id, observer, observed, limit, only, newest
            )
            etag = etag_of(known, asked)
            if etag_matches(if_none_match, etag):
                prometheus_metrics.record_graph_unchanged()
                checked = time.perf_counter()
                return Response(
                    status_code=304,
                    headers={
                        "ETag": etag,
                        "Cache-Control": "private, no-cache",
                        "Server-Timing": f"probe;dur={(probed - started) * 1000:.1f}, "
                        + f"fingerprint;dur={(checked - probed) * 1000:.1f}",
                        **described(known),
                    },
                )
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
                cols, fingerprint = await asyncio.to_thread(_build, rows, limit)
            except ValidationException:
                prometheus_metrics.record_graph_refused()
                raise
            # the rows are the largest object; free them before encoding
            del rows
            built = time.perf_counter()
            body = await asyncio.to_thread(encode_graph, cols)
            etag = etag_of(fingerprint, asked)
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
        **described(fingerprint),
    }
    logger.info(
        "Built a conclusion graph: %d conclusions, %d links, %d bytes (%s)",
        len(cols.ids),
        len(cols.source_targets),
        len(body),
        timing,
    )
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
