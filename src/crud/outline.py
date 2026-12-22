"""Queries behind the workspace outline (``GET /workspaces/{id}/outline``).

An outline lists who and what is in a workspace: its peers, scopes and sessions,
with counts and the time each was last active. It reads names, memberships and
message indexes, never message text.

Honcho stores no last-active time, so the latest message of each session and peer is
read with one backward index scan that stops at its first row. The cost grows with
the number of sessions, peers and scope memberships, not with the number of
messages. Messages are counted only for the sessions an outline lists, because a
count does read every message.

No query here joins two lists of the workspace, such as its memberships and its
sessions. For most workspaces the planner expects one row from each, so it would pick
a nested loop and read one list again for every row of the other. What to leave out is
read once instead, and checked with ``NOT IN``.
"""

from collections import defaultdict
from collections.abc import Collection
from datetime import datetime, timedelta

from sqlalchemy import ColumnElement, ScalarSelect, Select, and_, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import InstrumentedAttribute, aliased

from src import models, schemas
from src.crud.lifecycle import live_peer_row, live_session_row
from src.crud.peer import scope_peer_clause
from src.crud.workspace import get_workspace
from src.exceptions import ValidationException
from src.utils.outline import OutlineRows
from src.utils.scopes import SCOPE_PEER_PREFIX, scope_name_from_peer

# `full` returns every row, so a workspace with more peers, sessions and scopes than
# this in total is refused rather than cut.
MAX_FULL_OUTLINE_ENTRIES = 100_000

# How many rows of each kind the default outline reads. More than its token budget
# can hold unless the names are only a few characters long.
DEFAULT_OUTLINE_ROWS = 40

# How many participants the default outline names per session.
DEFAULT_OUTLINE_PARTICIPANTS = 3

# Callers set message times, from clocks that can run a little ahead of this server's.
# A time up to this far ahead is read as now. A message dated later than that is no
# sign of activity, and would keep its peer or session at the top until its date.
CLOCK_ALLOWANCE = timedelta(minutes=5)


def outline_too_large(entries: int) -> ValidationException:
    return ValidationException(
        f"This workspace has {entries:,} peers, sessions and scopes, and a full "
        + f"outline can list at most {MAX_FULL_OUTLINE_ENTRIES:,}. Request the "
        + "default outline, or page through the peer, session and scope lists."
    )


# ---------------------------------------------------------------------------
# What an outline lists, and what it leaves out
# ---------------------------------------------------------------------------


def _merged_peer() -> ColumnElement[bool]:
    """Peers that ingest linked into another peer, which the outline lists instead."""
    return models.Peer.internal_metadata["ingest"]["merged_into"].astext.is_not(None)


def _peers(workspace_name: str) -> Select[tuple[str]]:
    return select(models.Peer.name).where(
        models.Peer.tenant_id == models.scoped_tenant_id(),
        models.Peer.workspace_name == workspace_name,
        live_peer_row(),
        ~scope_peer_clause(),
        ~_merged_peer(),
    )


def _scopes(workspace_name: str) -> Select[tuple[str]]:
    return select(models.Peer.name).where(
        models.Peer.tenant_id == models.scoped_tenant_id(),
        models.Peer.workspace_name == workspace_name,
        live_peer_row(),
        scope_peer_clause(),
    )


def _sessions(workspace_name: str) -> Select[tuple[str]]:
    """The sessions the session list returns.

    A session is inactive from the moment its deletion is accepted.
    """
    return select(models.Session.name).where(
        models.Session.tenant_id == models.scoped_tenant_id(),
        models.Session.workspace_name == workspace_name,
        models.Session.is_active.is_(True),
        live_session_row(),
    )


def _unlisted_peers(workspace_name: str) -> Select[tuple[str]]:
    """The peers that `_peers` leaves out, scopes included."""
    return select(models.Peer.name).where(
        models.Peer.tenant_id == models.scoped_tenant_id(),
        models.Peer.workspace_name == workspace_name,
        or_(models.Peer.deleted_at.is_not(None), scope_peer_clause(), _merged_peer()),
    )


def _unlisted_sessions(workspace_name: str) -> Select[tuple[str]]:
    """The sessions that `_sessions` leaves out."""
    return select(models.Session.name).where(
        models.Session.tenant_id == models.scoped_tenant_id(),
        models.Session.workspace_name == workspace_name,
        or_(
            models.Session.is_active.is_(False), models.Session.deleted_at.is_not(None)
        ),
    )


def _listed_message(workspace_name: str) -> ColumnElement[bool]:
    """Messages that aren't deleted, and whose author isn't.

    Doesn't check the session, which the caller does.
    """
    author = aliased(models.Peer)
    deleted_authors = select(author.name).where(
        author.tenant_id == models.scoped_tenant_id(),
        author.workspace_name == workspace_name,
        author.deleted_at.is_not(None),
    )
    return and_(
        models.Message.tenant_id == models.scoped_tenant_id(),
        models.Message.workspace_name == workspace_name,
        models.Message.deleted_at.is_(None),
        models.Message.peer_name.not_in(deleted_authors),
    )


def _listed_membership(workspace_name: str) -> ColumnElement[bool]:
    """Memberships that haven't ended, in the sessions an outline lists."""
    return and_(
        models.SessionPeer.tenant_id == models.scoped_tenant_id(),
        models.SessionPeer.workspace_name == workspace_name,
        models.SessionPeer.left_at.is_(None),
        models.SessionPeer.session_name.not_in(_unlisted_sessions(workspace_name)),
    )


def _not_after(now: datetime) -> ColumnElement[bool]:
    """Messages whose time can be when they were sent, as of `now`."""
    return models.Message.created_at <= now + CLOCK_ALLOWANCE


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------


async def _get_totals(db: AsyncSession, workspace_name: str) -> schemas.OutlineTotals:
    def count(names: Select[tuple[str]]) -> ScalarSelect[int]:
        return names.with_only_columns(func.count()).scalar_subquery()

    peers, sessions, scopes = (
        await db.execute(
            select(
                count(_peers(workspace_name)),
                count(_sessions(workspace_name)),
                count(_scopes(workspace_name)),
            )
        )
    ).one()
    return schemas.OutlineTotals(peers=peers, sessions=sessions, scopes=scopes)


def _latest_in_session(
    workspace_name: str, session_name: InstrumentedAttribute[str], now: datetime
) -> ScalarSelect[datetime]:
    """The time of a session's last message.

    Last written, not latest by its own time, which the caller can set: that is the
    order of uq_messages_tenant_id_ws_session_seq.
    """
    return (
        select(models.Message.created_at)
        .where(
            _listed_message(workspace_name),
            _not_after(now),
            models.Message.session_name == session_name,
        )
        .order_by(models.Message.seq_in_session.desc())
        .limit(1)
        .correlate(session_name.class_)
        .scalar_subquery()
    )


async def _get_recent_sessions(
    db: AsyncSession, workspace_name: str, limit: int | None, now: datetime
) -> list[tuple[str, datetime | None]]:
    """Sessions with the time of their last message."""
    last = _latest_in_session(workspace_name, models.Session.name, now).label("last")
    rows = await db.execute(
        _sessions(workspace_name)
        .add_columns(last)
        .order_by(last.desc().nulls_last(), models.Session.name)
        .limit(limit)
    )
    return [(name, at) for name, at in rows]


async def _get_recent_peers(
    db: AsyncSession, workspace_name: str, limit: int | None, now: datetime
) -> list[tuple[str, datetime | None]]:
    """Peers with the time of the newest message each one sent."""
    last = (
        select(models.Message.created_at)
        .where(
            _listed_message(workspace_name),
            _not_after(now),
            models.Message.peer_name == models.Peer.name,
            models.Message.session_name.not_in(_unlisted_sessions(workspace_name)),
        )
        .order_by(models.Message.created_at.desc())
        .limit(1)
        .correlate(models.Peer)
        .scalar_subquery()
        .label("last")
    )
    rows = await db.execute(
        _peers(workspace_name)
        .add_columns(last)
        .order_by(last.desc().nulls_last(), models.Peer.name)
        .limit(limit)
    )
    return [(name, at) for name, at in rows]


async def _get_recent_scopes(
    db: AsyncSession, workspace_name: str, limit: int | None, now: datetime
) -> list[tuple[str, datetime | None, int]]:
    """Scopes with the time of the last message in their sessions, and a count."""
    last = _latest_in_session(workspace_name, models.SessionPeer.session_name, now)
    rows = await db.execute(
        select(models.SessionPeer.peer_name, func.max(last), func.count())
        .where(
            _listed_membership(workspace_name),
            models.SessionPeer.peer_name.startswith(SCOPE_PEER_PREFIX, autoescape=True),
        )
        .group_by(models.SessionPeer.peer_name)
    )
    # A peer can have the prefix without being a scope, and a scope can be empty, so
    # the scopes themselves are read separately
    activity = {name: (at, count) for name, at, count in rows}
    scopes = [
        (name, *activity.get(name, (None, 0)))
        for name in await db.scalars(_scopes(workspace_name))
    ]
    scopes.sort(
        key=lambda scope: (
            scope[1] is None,
            -scope[1].timestamp() if scope[1] is not None else 0.0,
            scope[0],
        )
    )
    return scopes[:limit]


async def _count_sessions_by_peer(
    db: AsyncSession, workspace_name: str, peer_names: Collection[str] | None
) -> dict[str, int]:
    """How many sessions each peer is in. None counts for every peer."""
    stmt = (
        select(models.SessionPeer.peer_name, func.count())
        .where(_listed_membership(workspace_name))
        .group_by(models.SessionPeer.peer_name)
    )
    if peer_names is not None:
        stmt = stmt.where(models.SessionPeer.peer_name.in_(peer_names))
    return {name: count for name, count in await db.execute(stmt)}


async def _count_messages(
    db: AsyncSession, workspace_name: str, session_names: Collection[str] | None
) -> dict[str, int]:
    """How many messages each session has. None counts for every session."""
    if session_names is None:
        rows = await db.execute(
            select(models.Message.session_name, func.count())
            .where(_listed_message(workspace_name))
            .group_by(models.Message.session_name)
        )
        return {name: count for name, count in rows}

    # The order doesn't change the count. It makes the planner read each session from
    # uq_messages_tenant_id_ws_session_seq; without it, one that expects few messages
    # in the workspace can read them all from another index.
    in_session = (
        select(models.Message.id)
        .where(
            _listed_message(workspace_name),
            models.Message.session_name == models.Session.name,
        )
        .order_by(models.Message.seq_in_session)
        .correlate(models.Session)
        .subquery()
    )
    count = select(func.count()).select_from(in_session).scalar_subquery()
    rows = await db.execute(
        _sessions(workspace_name)
        .add_columns(count)
        .where(models.Session.name.in_(session_names))
    )
    return {name: count for name, count in rows}


async def _get_participants(
    db: AsyncSession,
    workspace_name: str,
    session_names: Collection[str] | None,
    limit: int | None,
) -> tuple[dict[str, list[str]], dict[str, int]]:
    """Up to `limit` participants of each session, first joined first, and the count.

    None for `session_names` reads every session, and for `limit` every participant.
    """
    members = select(
        models.SessionPeer.session_name,
        models.SessionPeer.peer_name,
        func.count()
        .over(partition_by=models.SessionPeer.session_name)
        .label("peer_count"),
        func.row_number()
        .over(
            partition_by=models.SessionPeer.session_name,
            order_by=(models.SessionPeer.joined_at, models.SessionPeer.peer_name),
        )
        .label("position"),
    ).where(
        _listed_membership(workspace_name),
        models.SessionPeer.peer_name.not_in(_unlisted_peers(workspace_name)),
    )
    if session_names is not None:
        members = members.where(models.SessionPeer.session_name.in_(session_names))
    ranked = members.subquery("members")
    stmt = select(ranked).order_by(ranked.c.session_name, ranked.c.position)
    if limit is not None:
        stmt = stmt.where(ranked.c.position <= limit)

    names: dict[str, list[str]] = defaultdict(list)
    counts: dict[str, int] = {}
    for session_name, peer_name, peer_count, _ in await db.execute(stmt):
        names[session_name].append(peer_name)
        counts[session_name] = peer_count
    return names, counts


async def get_outline_rows(
    db: AsyncSession, workspace_name: str, *, now: datetime, full: bool = False
) -> OutlineRows:
    """Read the rows of a workspace outline.

    Args:
        db: Database session. Only reads, so a read-only session is enough.
        workspace_name: Name of the workspace
        now: The time the outline is made at. Messages dated later than this don't
            count as activity, past a small allowance for clock differences.
        full: Read every peer, scope, session and participant. By default, read
            only the most recently active rows, and a few participants per session.

    Returns:
        The rows, most recently active first; those with no message come last.

    Raises:
        ResourceNotFoundException: If the workspace does not exist
        ValidationException: If `full` is set and the workspace has more than
            MAX_FULL_OUTLINE_ENTRIES peers, sessions and scopes
    """
    await get_workspace(db, workspace_name)
    totals = await _get_totals(db, workspace_name)
    entries = totals.peers + totals.sessions + totals.scopes
    if full and entries > MAX_FULL_OUTLINE_ENTRIES:
        raise outline_too_large(entries)

    limit = None if full else DEFAULT_OUTLINE_ROWS
    peers = await _get_recent_peers(db, workspace_name, limit, now)
    scopes = await _get_recent_scopes(db, workspace_name, limit, now)
    sessions = await _get_recent_sessions(db, workspace_name, limit, now)

    peer_names = None if full else [name for name, _ in peers]
    session_names = None if full else [name for name, _ in sessions]
    session_counts = await _count_sessions_by_peer(db, workspace_name, peer_names)
    message_counts = await _count_messages(db, workspace_name, session_names)
    participants, participant_counts = await _get_participants(
        db,
        workspace_name,
        session_names,
        None if full else DEFAULT_OUTLINE_PARTICIPANTS,
    )

    if full:
        # Each statement reads its own snapshot, so a row created since the count
        # above can be in the lists. The totals of a full outline are its lists.
        totals = schemas.OutlineTotals(
            peers=len(peers), sessions=len(sessions), scopes=len(scopes)
        )

    def not_in_future(at: datetime | None) -> datetime | None:
        return None if at is None else min(at, now)

    return OutlineRows(
        totals=totals,
        peers=[
            schemas.OutlinePeer(
                id=name,
                session_count=session_counts.get(name, 0),
                last_message_at=not_in_future(at),
            )
            for name, at in peers
        ],
        scopes=[
            schemas.OutlineScope(
                id=scope_name_from_peer(name),
                session_count=count,
                last_message_at=not_in_future(at),
            )
            for name, at, count in scopes
        ],
        sessions=[
            schemas.OutlineSession(
                id=name,
                peer_ids=participants.get(name, []),
                peer_count=participant_counts.get(name, 0),
                message_count=message_counts.get(name, 0),
                last_message_at=not_in_future(at),
            )
            for name, at in sessions
        ],
    )
