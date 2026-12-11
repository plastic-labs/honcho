from array import array
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from itertools import accumulate
from operator import itemgetter
from typing import Any

from sqlalchemy import (
    BigInteger,
    CompoundSelect,
    Select,
    and_,
    any_,
    bindparam,
    case,
    cast,
    extract,
    func,
    literal,
    literal_column,
    null,
    or_,
    select,
    union_all,
)
from sqlalchemy.dialects.postgresql import ARRAY, TEXT, aggregate_order_by
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased
from sqlalchemy.sql import ColumnElement

from src import models
from src.crud.lifecycle import (
    live_document_row,
    live_peer_row,
    live_session_row,
    live_workspace_row,
)
from src.crud.peer import scope_peer_clause
from src.deriver.scope_backfill import COPIED_FROM_KEY
from src.exceptions import ResourceNotFoundException, ValidationException

# Row kinds of the graph statement.
ROW_NODE, ROW_LINK, ROW_MISSING, ROW_SCOPE = 0, 1, 2, 3
# The row that fingerprints the others. The graph statement itself has none.
ROW_FINGERPRINT = 4

# Classes of a source that is not a conclusion in the response.
OUTSIDE, DELETED, UNKNOWN = 0, 1, 2

LINEAGE_NOT_APPLICABLE = "not_applicable"
LINEAGE_COMPLETE = "complete"
LINEAGE_PARTIAL = "partial"
LINEAGE_UNKNOWN = "unknown"


@dataclass
class PerspectiveSummary:
    observer: str
    observed: str
    conclusions: int
    derived: int
    newest_at: datetime | None
    # (UTC day, explicit, derived) for each day with a conclusion, oldest first;
    # None when the days were not asked for
    days: list[tuple[date, int, int]] | None = None


@dataclass
class GraphOverview:
    workspace: str
    conclusions: int
    perspectives: list[PerspectiveSummary]


# Changes when the way a graph's rows are fingerprinted changes
FINGERPRINT_VERSION = "1"


@dataclass(frozen=True)
class GraphFingerprint:
    """What identifies the rows of one graph statement, and what its headers need.

    rows, high and low change whenever any row the graph is built from changes:
    the count of rows, and the sums of two 64-bit hashes of each row.
    """

    rows: int
    high: int
    low: int
    conclusions: int
    first_us: int | None
    last_us: int | None


@dataclass(frozen=True)
class GraphSlice:
    """What narrows a graph besides observer and observed. Empty means no narrowing."""

    # (observer, observed) pairs; a conclusion of any one of them is kept
    perspectives: Sequence[tuple[str, str]] = ()
    sessions: Sequence[str] = ()
    levels: Sequence[str] = ()
    # created_after is inclusive and created_before exclusive, so [a, b) and [b, c)
    # share no conclusion and miss none
    created_after: datetime | None = None
    created_before: datetime | None = None


@dataclass
class GraphColumns:
    """One entry per conclusion, ordered by creation time, then ID."""

    ids: list[str] = field(default_factory=list)
    levels: list[str] = field(default_factory=list)
    observers: list[str] = field(default_factory=list)
    observeds: list[str] = field(default_factory=list)
    observer_kinds: list[str] = field(default_factory=list)
    sessions: list[str | None] = field(default_factory=list)
    created_us: array[int] = field(default_factory=lambda: array("q"))
    times_derived: array[int] = field(default_factory=lambda: array("I"))
    lineage: list[str] = field(default_factory=list)
    unresolved_outside: array[int] = field(default_factory=lambda: array("I"))
    unresolved_deleted: array[int] = field(default_factory=lambda: array("I"))
    unresolved_unknown: array[int] = field(default_factory=lambda: array("I"))
    is_copy: list[bool] = field(default_factory=list)
    copied_from: list[int | None] = field(default_factory=list)
    source_offsets: array[int] = field(default_factory=lambda: array("i", [0]))
    source_targets: array[int] = field(default_factory=lambda: array("I"))


async def require_graph_names(
    db: AsyncSession,
    workspace_name: str,
    peer_names: Iterable[str | None],
    session_names: Sequence[str] | None = None,
) -> None:
    """Raise ResourceNotFoundException for a missing workspace, peer or session."""
    W, P, S = models.Workspace, models.Peer, models.Session
    tenant = models.scoped_tenant_id()
    workspace = await db.scalar(
        select(W.name).where(
            W.tenant_id == tenant, W.name == workspace_name, live_workspace_row()
        )
    )
    if workspace is None:
        raise ResourceNotFoundException(f"Workspace {workspace_name} not found")
    wanted = sorted({name for name in peer_names if name is not None})
    if wanted:
        found = set(
            await db.scalars(
                select(P.name).where(
                    P.tenant_id == tenant,
                    P.workspace_name == workspace_name,
                    P.name.in_(wanted),
                    live_peer_row(),
                )
            )
        )
        for name in wanted:
            if name not in found:
                raise ResourceNotFoundException(
                    f"Peer {name} not found in workspace {workspace_name}"
                )
    wanted = sorted(set(session_names or ()))
    if not wanted:
        return
    found = set(
        await db.scalars(
            select(S.name).where(
                S.tenant_id == tenant,
                S.workspace_name == workspace_name,
                S.name.in_(wanted),
                live_session_row(),
            )
        )
    )
    for name in wanted:
        if name not in found:
            raise ResourceNotFoundException(
                f"Session {name} not found in workspace {workspace_name}"
            )


async def get_graph_overview(
    db: AsyncSession, workspace_name: str, days: bool = False
) -> GraphOverview:
    """Conclusion counts per perspective, largest first, and per UTC day when asked."""
    D = models.Document
    n = func.count()
    derived = func.count().filter(D.level != "explicit")
    newest = func.max(D.created_at)
    if not days:
        rows = (
            await db.execute(
                select(
                    D.observer,
                    D.observed,
                    n.label("n"),
                    derived.label("derived"),
                    newest.label("newest"),
                )
                .where(live_document_row(workspace_name))
                .group_by(D.observer, D.observed)
                .order_by(n.desc(), D.observer, D.observed)
            )
        ).all()
        perspectives = [
            PerspectiveSummary(
                observer=r.observer,
                observed=r.observed,
                conclusions=r.n,
                derived=r.derived,
                newest_at=r.newest,
            )
            for r in rows
        ]
    else:
        # one scan, grouped a level finer: the totals are summed from the days
        # a literal, not a bound value: the day must be the same expression in the
        # select list, GROUP BY and ORDER BY
        day = func.date(func.timezone(literal_column("'UTC'"), D.created_at))
        rows = (
            await db.execute(
                select(
                    D.observer,
                    D.observed,
                    day.label("day"),
                    n.label("n"),
                    derived.label("derived"),
                    newest.label("newest"),
                )
                .where(live_document_row(workspace_name))
                .group_by(D.observer, D.observed, day)
                # the perspective order of the plain overview, decided by the
                # database so that ties sort the same way in both
                .order_by(
                    func.sum(n).over(partition_by=(D.observer, D.observed)).desc(),
                    D.observer,
                    D.observed,
                    day,
                )
            )
        ).all()
        perspectives = summarize_days(
            (r.observer, r.observed, r.day, r.n, r.derived, r.newest) for r in rows
        )
    return GraphOverview(
        workspace=workspace_name,
        conclusions=sum(p.conclusions for p in perspectives),
        perspectives=perspectives,
    )


def summarize_days(
    rows: Iterable[tuple[str, str, date, int, int, datetime | None]],
) -> list[PerspectiveSummary]:
    """Fold (observer, observed, day, count, derived, newest) rows into perspectives.

    The perspectives keep the order their first rows came in, and a perspective's
    days the order of its rows.
    """
    by_pair: dict[tuple[str, str], PerspectiveSummary] = {}
    for observer, observed, day, count, derived, newest in rows:
        p = by_pair.get((observer, observed))
        if p is None:
            p = by_pair[(observer, observed)] = PerspectiveSummary(
                observer=observer,
                observed=observed,
                conclusions=0,
                derived=0,
                newest_at=None,
                days=[],
            )
        p.conclusions += count
        p.derived += derived
        if newest is not None and (p.newest_at is None or newest > p.newest_at):
            p.newest_at = newest
        if p.days is not None:
            p.days.append((day, count - derived, derived))
    return list(by_pair.values())


def _one_pair(
    observer: str | None, observed: str | None, only: GraphSlice
) -> tuple[str, str] | None:
    """The perspective a request names, when it names exactly one."""
    if observer is not None and observed is not None:
        return (observer, observed)
    pairs = list(dict.fromkeys(only.perspectives))
    return pairs[0] if len(pairs) == 1 else None


def _narrowed(
    D: Any,
    observer: str | None,
    observed: str | None,
    only: GraphSlice,
    pair: tuple[str, str] | None,
) -> list[ColumnElement[bool]]:
    """What a request asks for, apart from liveness. D is Document or an alias."""
    conds: list[ColumnElement[bool]] = []
    if pair is not None:
        conds += [D.observer == pair[0], D.observed == pair[1]]
    else:
        if observer is not None:
            conds.append(D.observer == observer)
        if observed is not None:
            conds.append(D.observed == observed)
        pairs = list(dict.fromkeys(only.perspectives))
        if pairs:
            conds.append(
                or_(*(and_(D.observer == o, D.observed == d) for o, d in pairs))
            )
    # a conclusion saved without a session matches no session filter
    if only.sessions:
        conds.append(D.session_name.in_(only.sessions))
    if only.levels:
        conds.append(D.level.in_(only.levels))
    if only.created_after is not None:
        conds.append(D.created_at >= only.created_after)
    if only.created_before is not None:
        conds.append(D.created_at < only.created_before)
    return conds


def _live(
    workspace_name: str,
    observer: str | None,
    observed: str | None,
    only: GraphSlice | None = None,
) -> list[ColumnElement[bool]]:
    # the conclusions list's liveness: hides rows under deleted peers and sessions
    only = only or GraphSlice()
    pair = _one_pair(observer, observed, only)
    if pair is not None:
        # one pair is checked inside the liveness filter, in index order
        return [
            live_document_row(workspace_name, peer_pair=pair),
            *_narrowed(models.Document, None, None, _without_pairs(only), None),
        ]
    return [
        live_document_row(workspace_name),
        *_narrowed(models.Document, observer, observed, only, None),
    ]


def _without_pairs(only: GraphSlice) -> GraphSlice:
    return GraphSlice(
        sessions=only.sessions,
        levels=only.levels,
        created_after=only.created_after,
        created_before=only.created_before,
    )


def _node_columns(D: Any) -> list[Any]:
    return [
        D.id,
        D.observer,
        D.observed,
        D.level,
        D.session_name,
        D.internal_metadata[COPIED_FROM_KEY].astext.label("copied_from"),
        (extract("epoch", D.created_at) * 1_000_000)
        .cast(BigInteger)
        .label("created_us"),
        D.times_derived,
        D.internal_metadata.has_key(COPIED_FROM_KEY).label("is_copy"),
    ]


def _newest(
    workspace_name: str,
    observer: str | None,
    observed: str | None,
    only: GraphSlice,
    newest: int,
) -> Select[Any]:
    """The newest conclusions, read newest first from an index until enough are live.

    The liveness filter sits outside the ordered read on purpose. Postgres takes
    each of its three NOT IN subqueries to keep half the rows, so with them beside
    the ORDER BY it expects an eighth of the workspace to pass, concludes a large
    LIMIT needs every row anyway, and sorts the whole workspace. Inside `recent`
    are only conditions it estimates well, in the order of
    ix_documents_workspace_recent (tenant_id, workspace_name, created_at, id
    WHERE deleted_at IS NULL). OFFSET 0 keeps Postgres from merging the two levels.
    """
    D = models.Document
    pair = _one_pair(observer, observed, only)
    recent = (
        select(
            D.tenant_id,
            D.workspace_name,
            D.id,
            D.observer,
            D.observed,
            D.level,
            D.session_name,
            D.internal_metadata,
            D.created_at,
            D.times_derived,
            D.deleted_at,
        )
        .where(
            D.tenant_id == models.scoped_tenant_id(),
            D.workspace_name == workspace_name,
            D.deleted_at.is_(None),
            *_narrowed(D, observer, observed, only, pair),
        )
        # ties on created_at break on the ID, so the cut falls at a row
        .order_by(D.created_at.desc(), D.id.desc())
        .offset(literal_column("0"))
        .subquery("recent")
    )
    R = aliased(D, recent, adapt_on_names=True)
    return (
        select(*_node_columns(R))
        .where(live_document_row(workspace_name, R, peer_pair=pair))
        .order_by(R.created_at.desc(), R.id.desc())
        .limit(newest)
    )


def _graph_statement(
    workspace_name: str,
    observer: str | None,
    observed: str | None,
    limit: int,
    only: GraphSlice | None = None,
    newest: int | None = None,
) -> CompoundSelect[Any]:
    D, S = models.Document, models.DocumentSource
    tenant = models.scoped_tenant_id()

    if newest is None:
        # one row past the limit tells build_graph_columns the graph is too large
        picked = (
            select(*_node_columns(D))
            .where(*_live(workspace_name, observer, observed, only))
            .limit(limit + 1)
        )
    else:
        picked = _newest(
            workspace_name, observer, observed, only or GraphSlice(), newest
        )
    n = picked.cte("n").prefix_with("MATERIALIZED")
    links = (
        select(S.derived_id, S.position, S.source_id)
        .select_from(n)
        .join(S, S.derived_id == n.c.id)
        # n is tenant-bound; constants on S prune partitions and allow a hash join
        .where(S.tenant_id == tenant, S.workspace_name == workspace_name)
        .cte("l")
    )
    missing = (
        select(links.c.source_id)
        .where(~select(n.c.id).where(n.c.id == links.c.source_id).exists())
        .distinct()
        .subquery("m")
    )
    # only this tenant's workspace decides a class, so an unreadable source is unknown
    d = aliased(models.Document)
    source_class = case(
        (live_document_row(workspace_name, d, tenant_id=tenant), OUTSIDE),
        (d.deleted_at.is_not(None), DELETED),
        else_=UNKNOWN,
    )

    nodes = select(
        literal(ROW_NODE).label("kind"),
        n.c.id,
        n.c.observer,
        n.c.observed,
        n.c.level,
        n.c.session_name,
        n.c.copied_from.label("ref"),
        n.c.created_us,
        n.c.times_derived.label("num"),
        n.c.is_copy.label("flag"),
    )
    link_rows = select(
        literal(ROW_LINK),
        links.c.derived_id,
        null(),
        null(),
        null(),
        null(),
        links.c.source_id,
        null(),
        links.c.position,
        null(),
    )
    missing_rows = (
        select(
            literal(ROW_MISSING),
            null(),
            null(),
            null(),
            null(),
            null(),
            missing.c.source_id,
            null(),
            source_class,
            null(),
        )
        .select_from(missing)
        .outerjoin(
            d,
            and_(
                d.tenant_id == tenant,
                d.workspace_name == workspace_name,
                d.id == missing.c.source_id,
            ),
        )
    )
    scope_rows = select(
        literal(ROW_SCOPE),
        null(),
        models.Peer.name,
        null(),
        null(),
        null(),
        null(),
        null(),
        null(),
        null(),
    ).where(
        models.Peer.tenant_id == tenant,
        models.Peer.workspace_name == workspace_name,
        models.Peer.name.in_(select(n.c.observer)),
        scope_peer_clause(),
    )
    return union_all(nodes, link_rows, missing_rows, scope_rows)


def graph_too_large(max_conclusions: int) -> ValidationException:
    return ValidationException(
        f"This graph has more than {max_conclusions:,} conclusions. "
        + "Filter by observer, observed, session or creation time to request a "
        + "smaller one, or pass newest to get its newest conclusions."
    )


async def graph_exceeds(
    db: AsyncSession,
    workspace_name: str,
    observer: str | None,
    observed: str | None,
    max_conclusions: int,
    only: GraphSlice | None = None,
) -> bool:
    """Whether the graph is over max_conclusions, checked without loading it."""
    D = models.Document
    over = await db.scalar(
        select(D.id)
        .where(*_live(workspace_name, observer, observed, only))
        .offset(max_conclusions)
        .limit(1)
    )
    return over is not None


def _lineage(level: str, unresolved: int, sources: int) -> str:
    if unresolved:
        return LINEAGE_PARTIAL
    if level == "explicit":
        return LINEAGE_NOT_APPLICABLE
    return LINEAGE_COMPLETE if sources else LINEAGE_UNKNOWN


def build_graph_columns(
    rows: Iterable[Sequence[Any]], max_conclusions: int
) -> GraphColumns:
    """Turn the rows of the graph statement into columns.

    Raises:
        ValidationException: If the graph has more than max_conclusions conclusions.
    """
    nodes: list[Sequence[Any]] = []
    links: list[Sequence[Any]] = []
    missing: list[Sequence[Any]] = []
    scopes: list[Sequence[Any]] = []
    fingerprints: list[Sequence[Any]] = []
    by_kind = (
        nodes.append,
        links.append,
        missing.append,
        scopes.append,
        fingerprints.append,
    )
    for row in rows:
        by_kind[row[0]](row)
    if len(nodes) > max_conclusions:
        raise graph_too_large(max_conclusions)
    # Python orders str by code point, which is also UTF-8 byte order
    nodes.sort(key=itemgetter(7, 1))
    count = len(nodes)
    columns = list(zip(*nodes, strict=True)) or [()] * 10
    ids, observers, observeds, levels, sessions = columns[1:6]
    refs, created_us, times_derived, copies = columns[6:10]
    index = dict(zip(ids, range(count), strict=True))
    scope_observers = {row[2] for row in scopes}

    cols = GraphColumns(
        ids=list(ids),
        levels=list(levels),
        observers=list(observers),
        observeds=list(observeds),
        observer_kinds=[
            "scope" if obs in scope_observers else "peer" for obs in observers
        ],
        sessions=list(sessions),
        created_us=array("q", created_us),
        times_derived=array("I", times_derived),
        is_copy=[bool(copy) for copy in copies],
    )
    cols.copied_from = [
        index.get(ref) if copy else None for ref, copy in zip(refs, copies, strict=True)
    ]

    classes = {row[6]: row[8] for row in missing}
    unresolved = tuple(array("I", [0]) * count for _ in range(3))
    edges: list[tuple[int, int, int]] = []
    for row in links:
        node = index[row[1]]
        source = index.get(row[6])
        # unresolved sources are counted, never named
        if source is None:
            unresolved[classes.get(row[6], UNKNOWN)][node] += 1
        else:
            edges.append((node, row[8], source))
    cols.unresolved_outside, cols.unresolved_deleted, cols.unresolved_unknown = (
        unresolved
    )
    # a conclusion's sources follow their position in document_sources
    edges.sort()
    cols.source_targets = array("I", map(itemgetter(2), edges))
    degree = [0] * count
    for node, _, _ in edges:
        degree[node] += 1
    cols.source_offsets.extend(accumulate(degree))
    cols.lineage = [
        _lineage(level, out + gone + unknown, sources)
        for level, out, gone, unknown, sources in zip(
            levels, *unresolved, degree, strict=True
        )
    ]
    return cols


def _fingerprint_row(g: Any) -> Select[Any]:
    """One row that fingerprints every row of g, the graph statement's rows.

    Each row is hashed twice in Postgres, and the row count and the two sums of
    those hashes identify the rows. The numbers travel as text in the columns the
    statement already has, so this row can sit beside the rows it describes.
    """
    # A row's text form, as Postgres writes a record: no two different rows share
    # one. OFFSET 0 has it written once per row, not once per hash.
    h = (
        select(
            g.c.kind,
            g.c.created_us,
            cast(literal_column(g.name), TEXT).label("row_text"),
        )
        .offset(literal_column("0"))
        .subquery("h")
    )
    is_node = h.c.kind == ROW_NODE

    def as_text(value: Any) -> ColumnElement[str]:
        return cast(value, TEXT)

    return select(
        literal(ROW_FINGERPRINT),
        as_text(func.count()),
        as_text(func.coalesce(func.sum(func.hashtextextended(h.c.row_text, 0)), 0)),
        as_text(func.coalesce(func.sum(func.hashtextextended(h.c.row_text, 1)), 0)),
        as_text(func.count().filter(is_node)),
        as_text(func.min(h.c.created_us).filter(is_node)),
        as_text(func.max(h.c.created_us).filter(is_node)),
        null(),
        null(),
        null(),
    )


def _with_fingerprint(statement: CompoundSelect[Any]) -> CompoundSelect[Any]:
    """The graph statement's rows, and after them the row that fingerprints them.

    Both come from one materialized set of rows, so the fingerprint is of exactly
    the rows returned.
    """
    g = statement.cte("g").prefix_with("MATERIALIZED")
    return union_all(select(*g.c), _fingerprint_row(g))


def read_fingerprint(row: Sequence[Any]) -> GraphFingerprint:
    return GraphFingerprint(
        rows=int(row[1]),
        high=int(row[2]),
        low=int(row[3]),
        conclusions=int(row[4]),
        first_us=None if row[5] is None else int(row[5]),
        last_us=None if row[6] is None else int(row[6]),
    )


def take_fingerprint(rows: Sequence[Sequence[Any]]) -> GraphFingerprint:
    """The fingerprint that came with fetched rows, equal to get_graph_fingerprint's."""
    # Postgres returns it last, though nothing promises that
    for row in reversed(rows):
        if row[0] == ROW_FINGERPRINT:
            return read_fingerprint(row)
    raise ValueError("The graph rows carry no fingerprint")


async def get_graph_fingerprint(
    db: AsyncSession,
    workspace_name: str,
    observer: str | None,
    observed: str | None,
    max_conclusions: int,
    only: GraphSlice | None = None,
    newest: int | None = None,
) -> GraphFingerprint:
    """The fingerprint of the graph's rows, summed in Postgres. No row is fetched."""
    g = _graph_statement(
        workspace_name, observer, observed, max_conclusions, only, newest
    ).subquery("g")
    return read_fingerprint((await db.execute(_fingerprint_row(g))).one())


async def get_graph_rows(
    db: AsyncSession,
    workspace_name: str,
    observer: str | None,
    observed: str | None,
    max_conclusions: int,
    only: GraphSlice | None = None,
    newest: int | None = None,
) -> Sequence[Sequence[Any]]:
    # one statement, so nodes, links and source classes share a snapshot under the
    # autocommit read engine, which never opens the transaction a server-side cursor
    # would need
    statement = _with_fingerprint(
        _graph_statement(
            workspace_name, observer, observed, max_conclusions, only, newest
        )
    )
    result = await db.execute(statement)
    return result.tuples().all()


async def get_graph_columns(
    db: AsyncSession,
    workspace_name: str,
    observer: str | None,
    observed: str | None,
    max_conclusions: int,
) -> GraphColumns:
    rows = await get_graph_rows(db, workspace_name, observer, observed, max_conclusions)
    return build_graph_columns(rows, max_conclusions)


async def get_graph_text(
    db: AsyncSession, workspace_name: str, ids: list[str]
) -> list[tuple[str, str, str | None, list[str] | None]]:
    """Text, session and cited message ids (None when uncited) of live conclusions."""
    D = models.Document
    M = models.ConclusionSourceMessage
    cited = (
        select(func.array_agg(aggregate_order_by(M.message_id, M.position)))
        .where(M.tenant_id == D.tenant_id, M.conclusion_id == D.id)
        .correlate(D)
        .scalar_subquery()
    )
    rows = await db.execute(
        select(D.id, D.content, D.session_name, cited).where(
            live_document_row(workspace_name),
            D.id == any_(bindparam("ids", ids, type_=ARRAY(TEXT))),
        )
    )
    return [(r[0], r[1], r[2], r[3]) for r in rows]
