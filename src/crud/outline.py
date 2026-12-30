"""Queries behind the workspace outline (``GET /workspaces/{id}/outline``).

An outline lists who and what is in a workspace: its peers, scopes and sessions,
with counts and the time each was last active. It reads names, memberships and
message indexes, never message text.

Honcho stores no last-active time. The default outline finds what was active from the
workspace's newest messages, which it reads in time order from
ix_messages_tenant_workspace_recent, so its cost doesn't grow with the workspace. Only
when those don't fill a list does it look up the last message of each remaining row,
one backward index scan each. A full outline reads the whole index once.

No query here joins two lists of the workspace, such as its memberships and its
sessions. For most workspaces the planner expects one row from each, so it would pick
a nested loop and read one list again for every row of the other. What to leave out is
read once instead, and checked with ``NOT IN``.
"""

from collections import defaultdict
from collections.abc import Collection
from dataclasses import dataclass
from datetime import datetime, timedelta

from sqlalchemy import (
    ARRAY,
    TEXT,
    ColumnElement,
    ScalarSelect,
    Select,
    and_,
    any_,
    func,
    literal,
    or_,
    select,
)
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

# How many of the newest messages the default outline reads to find what was recently
# active. The second, larger read is for a large workspace whose newest messages come
# from only a few sessions, such as right after an import.
RECENT_MESSAGES = 20_000
MORE_RECENT_MESSAGES = 200_000

# Looking up the last message of this many rows costs less than the larger read.
FEW_ROWS = 5_000

# How many sessions to look for scopes in first, newest first. Enough to fill the list
# for most workspaces.
RECENT_SCOPE_SESSIONS = 1_000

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


def _membership(workspace_name: str) -> ColumnElement[bool]:
    """Memberships that haven't ended.

    Doesn't check the session, which the caller does.
    """
    return and_(
        models.SessionPeer.tenant_id == models.scoped_tenant_id(),
        models.SessionPeer.workspace_name == workspace_name,
        models.SessionPeer.left_at.is_(None),
    )


def _listed_membership(workspace_name: str) -> ColumnElement[bool]:
    """Memberships that haven't ended, in the sessions an outline lists."""
    return and_(
        _membership(workspace_name),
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


@dataclass
class _Unlisted:
    """What an outline leaves out."""

    sessions: set[str]
    peers: set[str]
    # Messages from these are left out too. The rest of `peers` sent real ones.
    deleted_peers: set[str]


async def _get_unlisted(db: AsyncSession, workspace_name: str) -> _Unlisted:
    sessions = await db.scalars(_unlisted_sessions(workspace_name))
    peers = await db.execute(
        _unlisted_peers(workspace_name).add_columns(models.Peer.deleted_at.is_not(None))
    )
    unlisted = _Unlisted(set(sessions), set(), set())
    for name, deleted in peers:
        unlisted.peers.add(name)
        if deleted:
            unlisted.deleted_peers.add(name)
    return unlisted


@dataclass
class _Activity:
    """When sessions and peers were last active, as their messages show it.

    `whole` is set if every message was read. A row that isn't here then has none.
    """

    sessions: dict[str, datetime]
    peers: dict[str, datetime]
    message_counts: dict[str, int]
    whole: bool


async def _get_activity(
    db: AsyncSession,
    workspace_name: str,
    now: datetime,
    unlisted: _Unlisted,
    newest: int | None,
) -> _Activity:
    """Read activity from the `newest` messages of the workspace, or from all of them."""
    messages = select(
        models.Message.session_name,
        models.Message.peer_name,
        models.Message.created_at,
    ).where(
        models.Message.tenant_id == models.scoped_tenant_id(),
        models.Message.workspace_name == workspace_name,
        models.Message.deleted_at.is_(None),
    )
    if newest is not None:
        messages = (
            messages.where(_not_after(now))
            .order_by(models.Message.created_at.desc())
            .limit(newest)
        )
    message = messages.subquery("message").c
    rows = await db.execute(
        select(
            message.session_name,
            message.peer_name,
            func.max(message.created_at).filter(
                message.created_at <= now + CLOCK_ALLOWANCE
            ),
            func.count(),
        ).group_by(message.session_name, message.peer_name)
    )

    activity = _Activity({}, {}, defaultdict(int), whole=True)
    read = 0
    for session_name, peer_name, at, count in rows:
        read += count
        if session_name in unlisted.sessions or peer_name in unlisted.deleted_peers:
            continue
        activity.message_counts[session_name] += count
        if at is None:
            continue
        activity.sessions[session_name] = max(
            at, activity.sessions.get(session_name, at)
        )
        if peer_name not in unlisted.peers:
            activity.peers[peer_name] = max(at, activity.peers.get(peer_name, at))
    activity.whole = newest is None or read < newest
    return activity


def _newest_first(times: dict[str, datetime]) -> list[tuple[str, datetime]]:
    return sorted(times.items(), key=lambda row: (-row[1].timestamp(), row[0]))


async def _add_the_rest(
    db: AsyncSession,
    active: dict[str, datetime],
    names: Select[tuple[str]],
    last: ScalarSelect[datetime],
    limit: int | None,
    *,
    whole: bool,
) -> list[tuple[str, datetime | None]]:
    """The rows of `active` newest first, then the other `names` up to `limit`.

    Args:
        active: The rows known to be active, with their last times
        names: Selects the name of every row that can be listed
        last: The time of a row's last message, for one row of `names`
        limit: How many rows to return, or None for all
        whole: Whether a row that isn't in `active` has no messages
    """
    rows: list[tuple[str, datetime | None]] = [*_newest_first(active)]
    if limit is not None and len(rows) >= limit:
        return rows[:limit]
    (name,) = names.selected_columns
    if whole:
        # Any of the first names can be in `active`, so read that many more
        first = None if limit is None else limit + len(rows)
        others = await db.scalars(names.order_by(name).limit(first))
        rows += [(other, None) for other in others if other not in active]
        return rows[:limit]
    at = last.label("last")
    others = await db.execute(
        names.add_columns(at)
        .where(name.not_in([row[0] for row in rows]))
        .order_by(at.desc().nulls_last(), name)
        .limit(None if limit is None else limit - len(rows))
    )
    return rows + [(other, time) for other, time in others]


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


def _latest_from_peer(workspace_name: str, now: datetime) -> ScalarSelect[datetime]:
    """The time of the newest message a peer sent."""
    return (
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
    )


def _latest_in_scope(workspace_name: str, now: datetime) -> ScalarSelect[datetime]:
    """The time of the last message in a scope's sessions."""
    last = _latest_in_session(workspace_name, models.SessionPeer.session_name, now)
    return (
        select(func.max(last))
        .where(
            _listed_membership(workspace_name),
            models.SessionPeer.peer_name == models.Peer.name,
        )
        .correlate(models.Peer)
        .scalar_subquery()
    )


async def _get_active_scopes(
    db: AsyncSession,
    workspace_name: str,
    sessions: dict[str, datetime],
    limit: int | None,
) -> dict[str, datetime]:
    """The scopes that `sessions` are in, with the time of the newest one.

    With a `limit`, stops once it has that many of the most recent.
    """
    memberships = select(
        models.SessionPeer.peer_name, models.SessionPeer.session_name
    ).where(
        _membership(workspace_name),
        models.SessionPeer.peer_name.startswith(SCOPE_PEER_PREFIX, autoescape=True),
    )
    if limit is None:
        parts = [memberships]
    else:
        names = [name for name, _ in _newest_first(sessions)]
        parts = [
            memberships.where(
                models.SessionPeer.session_name == any_(literal(part, ARRAY(TEXT)))
            )
            for part in (names[:RECENT_SCOPE_SESSIONS], names[RECENT_SCOPE_SESSIONS:])
            if part
        ]

    active: dict[str, datetime] = {}
    for part in parts:
        for scope, session_name in await db.execute(part):
            at = sessions.get(session_name)
            if at is not None:
                active[scope] = max(at, active.get(scope, at))
        # A peer can have the prefix without being a scope
        scopes = await db.scalars(
            _scopes(workspace_name).where(
                models.Peer.name == any_(literal(list(active), ARRAY(TEXT)))
            )
        )
        active = {scope: active[scope] for scope in scopes}
        if limit is not None and len(active) >= limit:
            break
    return active


async def _has_many_other_memberships(
    db: AsyncSession, workspace_name: str, active_scopes: Collection[str]
) -> bool:
    """Whether the scopes not in `active_scopes` have more than FEW_ROWS sessions.

    Looking up when a scope was last active takes one lookup per session.
    """
    others = _scopes(workspace_name).where(models.Peer.name.not_in(active_scopes))
    memberships = (
        select(models.SessionPeer.session_name)
        .where(_membership(workspace_name), models.SessionPeer.peer_name.in_(others))
        .limit(FEW_ROWS + 1)
        .subquery()
    )
    count = await db.scalar(select(func.count()).select_from(memberships))
    return (count or 0) > FEW_ROWS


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
    db: AsyncSession, workspace_name: str, session_names: Collection[str]
) -> dict[str, int]:
    """How many messages each session has."""
    # One GROUP BY, so that the planner can choose: a few small sessions are read from
    # their own index entries, and ones that hold much of the workspace from
    # ix_messages_tenant_workspace_recent, which has all this needs.
    rows = await db.execute(
        select(models.Message.session_name, func.count())
        .where(
            _listed_message(workspace_name),
            models.Message.session_name.in_(session_names),
        )
        .group_by(models.Message.session_name)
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
    )
    if session_names is None:
        members = members.where(
            _listed_membership(workspace_name),
            models.SessionPeer.peer_name.not_in(_unlisted_peers(workspace_name)),
        )
    else:
        # Few enough members to look up each one, rather than read what to leave out
        members = members.where(
            _membership(workspace_name),
            models.SessionPeer.session_name.in_(session_names),
            _peers(workspace_name)
            .where(models.Peer.name == models.SessionPeer.peer_name)
            .correlate(models.SessionPeer)
            .exists(),
        )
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

    async def should_read_more(
        activity: _Activity, scopes: dict[str, datetime]
    ) -> bool:
        """Whether a list isn't full, and has too many other rows to look up."""
        if limit is None or activity.whole:
            return False
        if len(activity.peers) < min(limit, totals.peers) and totals.peers > FEW_ROWS:
            return True
        if (
            len(activity.sessions) < min(limit, totals.sessions)
            and totals.sessions > FEW_ROWS
        ):
            return True
        return len(scopes) < min(
            limit, totals.scopes
        ) and await _has_many_other_memberships(db, workspace_name, scopes)

    unlisted = await _get_unlisted(db, workspace_name)
    activity = await _get_activity(
        db, workspace_name, now, unlisted, None if full else RECENT_MESSAGES
    )
    active_scopes = await _get_active_scopes(
        db, workspace_name, activity.sessions, limit
    )
    if await should_read_more(activity, active_scopes):
        activity = await _get_activity(
            db, workspace_name, now, unlisted, MORE_RECENT_MESSAGES
        )
        active_scopes = await _get_active_scopes(
            db, workspace_name, activity.sessions, limit
        )

    peers = await _add_the_rest(
        db,
        activity.peers,
        _peers(workspace_name),
        _latest_from_peer(workspace_name, now),
        limit,
        whole=activity.whole,
    )
    scopes = await _add_the_rest(
        db,
        active_scopes,
        _scopes(workspace_name),
        _latest_in_scope(workspace_name, now),
        limit,
        whole=activity.whole,
    )
    sessions = await _add_the_rest(
        db,
        activity.sessions,
        _sessions(workspace_name),
        _latest_in_session(workspace_name, models.Session.name, now),
        limit,
        whole=activity.whole,
    )

    peer_names = None if full else [name for name, _ in [*peers, *scopes]]
    session_names = None if full else [name for name, _ in sessions]
    session_counts = await _count_sessions_by_peer(db, workspace_name, peer_names)
    message_counts = (
        activity.message_counts
        if session_names is None
        else await _count_messages(db, workspace_name, session_names)
    )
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
                session_count=session_counts.get(name, 0),
                last_message_at=not_in_future(at),
            )
            for name, at in scopes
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
