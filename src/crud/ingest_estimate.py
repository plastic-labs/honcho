"""What an import will derive: the tokens behind `GET /ingest/estimate`.

A record is counted only when the deriver will model it, by the rules it applies
when the record is queued (`generate_queue_records` and
`get_effective_observe_me` in `src/deriver/enqueue.py`):

- the record's own `reasoning.enabled`, when it sets one, else its session's,
  as `utils.config_helpers.get_configuration` resolves it (the session's, else
  the workspace's, else the server default);
- and the sender's effective `observe_me`: the session-level value, else the
  peer's, else on. A value that isn't a JSON boolean counts as unset, as the
  deriver's lenient parsing treats it.

Tokens are the messages' stored `token_count`, the quantity hosted billing meters
for ingestion (`input_tokens` of `representation.completed`). Sessions resolve in
Python and reach SQL as one array of modeled session names; the rest is SQL.

Every statement filters each table on `tenant_id` itself: several tables are
named only in joins, where the ORM tenant hook doesn't reach.
"""

import datetime
from dataclasses import dataclass
from typing import Any

from sqlalchemy import (
    ARRAY,
    TEXT,
    ColumnElement,
    Select,
    any_,
    case,
    column,
    false,
    func,
    literal,
    null,
    select,
    true,
    union,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.utils.config_helpers import get_configuration


@dataclass(frozen=True)
class SourceKey:
    """One source instance: a Discord server, a GitHub org."""

    source: str
    source_instance: str


@dataclass
class Totals:
    records: int
    tokens: int


@dataclass
class Pace:
    """One window of a source's going-forward pace."""

    days: int
    # The source instance's newest message: the window ends there, not today, so
    # a one-time import or a stalled follower still shows its pace.
    window_end: datetime.datetime | None
    # Days of history the window covers: `days`, or less when the source's
    # history is shorter (never under one day).
    covered_days: float
    # The source's history is shorter than the window.
    partial: bool
    records: int
    tokens: int
    tokens_per_month: int


# The strings and numbers Pydantic reads as booleans, as the deriver parses a
# stored configuration (`_parse_config_leniently` in `src/deriver/enqueue.py`).
_FALSE_STRINGS = ("0", "off", "f", "false", "n", "no")
_TRUE_STRINGS = ("1", "on", "t", "true", "y", "yes")


def _json_bool(value: Any) -> ColumnElement[Any]:
    """A JSONB value as the boolean Pydantic reads it, else NULL (unset)."""
    kind = func.jsonb_typeof(value)
    text = value.astext
    return case(
        (kind == "boolean", value.as_boolean()),
        ((kind == "number") & text.in_(("0", "0.0")), false()),
        ((kind == "number") & text.in_(("1", "1.0")), true()),
        ((kind == "string") & func.lower(text).in_(_FALSE_STRINGS), false()),
        ((kind == "string") & func.lower(text).in_(_TRUE_STRINGS), true()),
        else_=null(),
    )


async def modeled_session_names(
    db: AsyncSession, workspace: models.Workspace
) -> list[str]:
    """Active sessions holding imported records whose reasoning resolves on."""
    tenant_id = models.scoped_tenant_id()
    session, record = models.Session, models.IngestRecord
    sessions = await db.scalars(
        select(session)
        .where(
            session.tenant_id == tenant_id,
            session.workspace_name == workspace.name,
            session.is_active.is_(True),
            select(record.id)
            .where(
                record.tenant_id == tenant_id,
                record.workspace_name == workspace.name,
                record.session_name == session.name,
            )
            .exists(),
        )
        .order_by(session.name)
    )
    return [
        s.name
        for s in sessions
        if get_configuration(None, s, workspace).reasoning.enabled
    ]


def _records(workspace_name: str, session_names: list[str]) -> Select[Any]:
    """Imported records in active sessions, with their message and whether they're modeled.

    Columns: source, source_instance, tokens, sent_at, modeled.
    """
    tenant_id = models.scoped_tenant_id()
    record, message, session, peer = (
        models.IngestRecord,
        models.Message,
        models.Session,
        models.Peer,
    )
    session_peer = models.session_peers_table.c
    reasoning = func.coalesce(
        _json_bool(record.configuration["reasoning"]["enabled"]),
        session_in(record.session_name, session_names),
    )
    observe_me = func.coalesce(
        _json_bool(session_peer.configuration["observe_me"]),
        _json_bool(peer.configuration["observe_me"]),
        true(),
    )
    return (
        select(
            record.source,
            record.source_instance,
            message.token_count.label("tokens"),
            message.created_at.label("sent_at"),
            (reasoning & observe_me).label("modeled"),
        )
        .select_from(record)
        .join(
            message,
            (message.tenant_id == record.tenant_id)
            & (message.workspace_name == record.workspace_name)
            & (message.public_id == record.message_public_id),
        )
        .join(
            session,
            (session.tenant_id == record.tenant_id)
            & (session.workspace_name == record.workspace_name)
            & (session.name == record.session_name)
            & session.is_active.is_(True),
        )
        .outerjoin(
            models.session_peers_table,
            (session_peer.tenant_id == tenant_id)
            & (session_peer.workspace_name == message.workspace_name)
            & (session_peer.session_name == message.session_name)
            & (session_peer.peer_name == message.peer_name),
        )
        .outerjoin(
            peer,
            (peer.tenant_id == tenant_id)
            & (peer.workspace_name == message.workspace_name)
            & (peer.name == message.peer_name),
        )
        .where(record.tenant_id == tenant_id, record.workspace_name == workspace_name)
    )


def _source_filter(source: str | None, source_instance: str | None) -> list[Any]:
    record = models.IngestRecord
    return [
        *([record.source == source] if source is not None else []),
        *(
            [record.source_instance == source_instance]
            if source_instance is not None
            else []
        ),
    ]


async def source_sessions(
    db: AsyncSession,
    workspace_name: str,
    source: str,
    source_instance: str | None = None,
    created_before: datetime.datetime | None = None,
) -> list[str]:
    """Sessions holding a record of the source (not deleted), by name.

    Deriving one source releases these sessions' deferred records whole, other
    sources' records included: releasing part of a session would leave gaps its
    summaries never cover. A record of the source already released still holds
    its session, so a session released across several derive calls stays
    selected until none of its records wait. Read first, then matched with
    `session_in`: as a subquery, the planner probes it once per record.
    """
    record = models.IngestRecord
    names = await db.scalars(
        select(record.session_name)
        .where(
            record.tenant_id == models.scoped_tenant_id(),
            record.workspace_name == workspace_name,
            record.derivation.notin_(("deleted", "discarded")),
            record.session_name.is_not(None),
            record.source == source,
            *(
                [record.source_instance == source_instance]
                if source_instance is not None
                else []
            ),
            *([record.created_at < created_before] if created_before else []),
        )
        .distinct()
        .order_by(record.session_name)
    )
    return [name for name in names if name is not None]


def session_in(column: Any, names: list[str]) -> ColumnElement[bool]:
    """`column` is one of `names`, bound as one array parameter."""
    return column == any_(literal(names, ARRAY(TEXT)))


async def first_import(
    db: AsyncSession,
    workspace: models.Workspace,
    *,
    as_of: datetime.datetime,
    source: str | None = None,
    source_instance: str | None = None,
) -> dict[SourceKey, Totals]:
    """Deferred records stored before `as_of` that will be modeled, per source instance.

    With `source`, the records of every session holding a record of it,
    which is what deriving that source releases.
    """
    record = models.IngestRecord
    rows = _records(workspace.name, await modeled_session_names(db, workspace))
    rows = rows.where(record.derivation == "deferred", record.created_at < as_of)
    if source is not None:
        sessions = await source_sessions(
            db, workspace.name, source, source_instance, as_of
        )
        rows = rows.where(session_in(record.session_name, sessions))
    modeled = rows.subquery("modeled")
    counted = await db.execute(
        select(
            modeled.c.source,
            modeled.c.source_instance,
            func.count(),
            func.coalesce(func.sum(modeled.c.tokens), 0),
        )
        .where(modeled.c.modeled.is_(True))
        .group_by(modeled.c.source, modeled.c.source_instance)
    )
    return {
        SourceKey(src, instance): Totals(records=int(n), tokens=int(tokens))
        for src, instance, n, tokens in counted.tuples()
    }


async def pace(
    db: AsyncSession,
    workspace: models.Workspace,
    *,
    days: list[int],
    source: str | None = None,
    source_instance: str | None = None,
) -> dict[SourceKey, list[Pace]]:
    """Each source instance's tokens per month at the pace of the last `days` days.

    Records that aren't deleted or discarded count, derived or not; the tokens are the
    modeled ones. Each window ends at the instance's newest message, and the
    history (newest to oldest message) is measured over all its records.
    """
    record = models.IngestRecord
    rows = _records(workspace.name, await modeled_session_names(db, workspace))
    rows = rows.where(
        record.derivation.notin_(("deleted", "discarded")),
        *_source_filter(source, source_instance),
    ).subquery("paced")
    # One pass over the records: each row carries its instance's newest and
    # oldest message by window functions, so the join isn't read twice.
    instance = (rows.c.source, rows.c.source_instance)
    bounded = select(
        rows,
        func.max(rows.c.sent_at).over(partition_by=instance).label("window_end"),
        func.min(rows.c.sent_at).over(partition_by=instance).label("oldest"),
    ).subquery("bounded")
    windows: list[Any] = []
    for d in days:
        inside = bounded.c.modeled.is_(True) & (
            bounded.c.sent_at
            > bounded.c.window_end - literal(datetime.timedelta(days=d))
        )
        windows.append(func.count().filter(inside))
        windows.append(func.coalesce(func.sum(bounded.c.tokens).filter(inside), 0))
    counted = await db.execute(
        select(
            bounded.c.source,
            bounded.c.source_instance,
            func.max(bounded.c.window_end),
            func.min(bounded.c.oldest),
            *windows,
        ).group_by(bounded.c.source, bounded.c.source_instance)
    )
    paced: dict[SourceKey, list[Pace]] = {}
    for row in counted.tuples():
        src, instance, window_end, oldest = row[0], row[1], row[2], row[3]
        span_days = (window_end - oldest).total_seconds() / 86400
        entries: list[Pace] = []
        for i, d in enumerate(days):
            records, tokens = int(row[4 + 2 * i]), int(row[5 + 2 * i])
            covered = min(float(d), max(span_days, 1.0))
            entries.append(
                Pace(
                    days=d,
                    window_end=window_end,
                    covered_days=covered,
                    partial=span_days < d,
                    records=records,
                    tokens=tokens,
                    tokens_per_month=round(tokens / covered * 30),
                )
            )
        paced[SourceKey(src, instance)] = entries
    return paced


async def organizer_linked(
    db: AsyncSession, workspace_name: str
) -> dict[SourceKey, int]:
    """Each source instance's accounts in links the organizer applied on its own.

    The accounts of the workspace's `applied` same-peer suggestions, and every
    account their links moved along with them (an account linked into a merged
    person moves too, as its decision's `moved_bindings` records), by the source
    instance each was imported from: links no person has accepted, undone or
    dismissed since. A derive's prompt names them, so the dry-run review looks
    at them before deriving makes them hard to take back.
    """
    tenant_id = models.scoped_tenant_id()
    suggestion, decision = models.IngestSuggestion, models.IngestDecision
    applied = [
        suggestion.tenant_id == tenant_id,
        suggestion.workspace_name == workspace_name,
        suggestion.kind == "same_peer",
        suggestion.status == "applied",
    ]
    named = func.jsonb_array_elements(suggestion.accounts).table_valued(
        column("value", JSONB)
    )
    moved = func.jsonb_array_elements(decision.moved_bindings).table_valued(
        column("value", JSONB)
    )
    accounts = union(
        select(
            named.c.value["subject"].astext.label("subject"),
            named.c.value["source"].astext.label("source"),
            named.c.value["source_instance"].astext.label("source_instance"),
        )
        .select_from(suggestion)
        .join(named, true())
        .where(*applied),
        select(
            moved.c.value["subject"].astext,
            moved.c.value["source"].astext,
            moved.c.value["source_instance"].astext,
        )
        .select_from(decision)
        .join(
            suggestion,
            (suggestion.tenant_id == decision.tenant_id)
            & (suggestion.id == decision.suggestion_id),
        )
        .join(moved, true())
        .where(
            *applied,
            decision.tenant_id == tenant_id,
            decision.workspace_name == workspace_name,
            decision.action == "applied",
        ),
    ).subquery()
    rows = await db.execute(
        select(
            accounts.c.source,
            accounts.c.source_instance,
            func.count(accounts.c.subject.distinct()),
        ).group_by(accounts.c.source, accounts.c.source_instance)
    )
    return {
        SourceKey(source=s, source_instance=i): n
        for s, i, n in rows.tuples()
        if s is not None and i is not None
    }
