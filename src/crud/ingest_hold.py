"""Holding records from new accounts for review after their source's dry run.

After its source's dry run, an account first seen is held (`ingest_peer_bindings.held_at`)
while the workspace's policy is on: its records are stored on the ingest side
only (`derivation = 'held'`, the message in `held_message`), with no message,
no session membership and no embedding, so nothing reads them until the account
is linked into a person, released, or discarded. Experimental.
"""

import datetime
import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

from sqlalchemy import DateTime, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from src import models, schemas
from src.cache.client import safe_cache_delete
from src.config import settings
from src.crud.ingest_decisions import Actor, log_decision
from src.crud.ingest_fence import take_workspace_fence
from src.crud.message import add_pending_embeddings, insert_messages_locked
from src.crud.peer import peer_cache_key
from src.crud.session import (
    lock_session_memberships,
    session_cache_key,
    upsert_session_peers,
)
from src.exceptions import ConflictException
from src.telemetry import prometheus_metrics
from src.telemetry.events import MessageCreatedEvent, emit

logger = logging.getLogger(__name__)


_MAX_HOLD_MINUTES = 100 * 366 * 24 * 60


def _organizer(configuration: dict[str, Any] | None) -> dict[str, object]:
    organizer = (configuration or {}).get("organizer")
    return cast(dict[str, object], organizer) if isinstance(organizer, dict) else {}


def holds_new_accounts(configuration: dict[str, Any] | None) -> bool:
    """The workspace's `organizer.hold_new_accounts` if set, else the server's
    `ORGANIZER_HOLD_NEW_ACCOUNTS` (off when `ORGANIZER_AUTO_REFRESH` is)."""
    value = _organizer(configuration).get("hold_new_accounts")
    if isinstance(value, bool):
        return value
    # Only a refresh releases a held account, and with auto refresh off none
    # comes on its own: holding by default would keep records out for good.
    return settings.ORGANIZER.HOLD_NEW_ACCOUNTS and settings.ORGANIZER.AUTO_REFRESH


def hold_window(configuration: dict[str, Any] | None) -> datetime.timedelta:
    """How long a held account no suggestion names waits before it's released:
    the workspace's `organizer.hold_minutes` if set, else the server's
    `ORGANIZER_HOLD_MINUTES`."""
    value = _organizer(configuration).get("hold_minutes")
    minutes = (
        value
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0
        else settings.ORGANIZER.HOLD_MINUTES
    )
    # Capped at 100 years, so a huge number meaning "never" can't overflow a date.
    return datetime.timedelta(minutes=min(minutes, _MAX_HOLD_MINUTES))


@dataclass
class HoldOutcome:
    """What a release or a discard did, for the caller's work after commit."""

    # The people whose accounts were released or discarded.
    peers: list[str] = field(default_factory=list)
    # Records written (a release) or dropped (a discard).
    records: int = 0
    # Message public ids and token totals written, per session.
    created_messages: dict[str, list[str]] = field(default_factory=dict)
    created_token_counts: dict[str, int] = field(default_factory=dict)
    # Sessions whose members changed.
    sessions: set[str] = field(default_factory=set)
    # Authors of the written messages.
    authors: set[str] = field(default_factory=set)


def _trusted(workspace_name: str) -> Any:
    """Bindings ingest trusts for their peer: it created the peer, or a person
    confirmed the binding (`crud.ingest_link`)."""
    binding, peer = models.IngestPeerBinding, models.Peer
    return (
        select(binding.id, binding.peer_name, binding.held_at)
        .join(
            peer,
            (peer.tenant_id == binding.tenant_id)
            & (peer.workspace_name == binding.workspace_name)
            & (peer.name == binding.peer_name),
        )
        .where(
            binding.tenant_id == models.scoped_tenant_id(),
            binding.workspace_name == workspace_name,
            peer.tenant_id == models.scoped_tenant_id(),
            peer.workspace_name == workspace_name,
            or_(
                peer.internal_metadata["ingest"]["binding_id"].astext == binding.id,
                binding.confirmed_at.is_not(None),
            ),
        )
    )


async def held_bindings(
    db: AsyncSession, workspace_name: str, names: Iterable[str]
) -> dict[str, list[str]]:
    """Each named peer's held accounts (binding ids), sorted; peers with none left out."""
    wanted = sorted(set(names))
    if not wanted:
        return {}
    binding = models.IngestPeerBinding
    rows = await db.execute(
        _trusted(workspace_name)
        .where(binding.peer_name.in_(wanted), binding.held_at.is_not(None))
        .order_by(binding.id)
    )
    held: dict[str, list[str]] = {}
    for binding_id, peer_name, _ in rows.tuples():
        held.setdefault(peer_name, []).append(binding_id)
    return held


async def held_accounts(
    db: AsyncSession, workspace_name: str
) -> list[tuple[str, str, datetime.datetime]]:
    """Every held account of the workspace: (binding id, person, held since)."""
    binding = models.IngestPeerBinding
    rows = await db.execute(
        _trusted(workspace_name)
        .where(binding.held_at.is_not(None))
        .order_by(binding.id)
    )
    return [
        (binding_id, peer_name, held_at)
        for binding_id, peer_name, held_at in rows.tuples()
        if held_at is not None
    ]


async def held_peers(
    db: AsyncSession, workspace_name: str, names: Iterable[str]
) -> set[str]:
    """The named peers that are held: every account ingest trusts for them is."""
    wanted = sorted(set(names))
    if not wanted:
        return set()
    binding = models.IngestPeerBinding
    rows = await db.execute(
        _trusted(workspace_name).where(binding.peer_name.in_(wanted))
    )
    accounts: dict[str, list[bool]] = {}
    for _, peer_name, held_at in rows.tuples():
        accounts.setdefault(peer_name, []).append(held_at is not None)
    return {name for name, held in accounts.items() if held and all(held)}


def _written(record: Any) -> Any:
    """A record whose message is written, in an active session."""
    session = models.Session
    return (
        record.derivation.in_(("pending", "queued", "deferred")),
        select(session.name)
        .where(
            session.tenant_id == record.tenant_id,
            session.workspace_name == record.workspace_name,
            session.name == record.session_name,
            session.is_active.is_(True),
        )
        .exists(),
    )


def _held_in_active_session(record: Any) -> Any:
    session = models.Session
    return (
        record.derivation == "held",
        select(session.name)
        .where(
            session.tenant_id == record.tenant_id,
            session.workspace_name == record.workspace_name,
            session.name == record.session_name,
            session.is_active.is_(True),
        )
        .exists(),
    )


def _binding_ids(value: object) -> list[str]:
    """A record's `participant_binding_ids`, as stored (JSONB, maybe null)."""
    if not isinstance(value, list):
        return []
    return [str(p) for p in cast(list[object], value) if isinstance(p, str)]


async def held_sessions(
    db: AsyncSession, workspace_name: str, binding_ids: Sequence[str]
) -> set[str]:
    """Sessions a release of these accounts adds members to: those of their held
    records, and those of written records they took part in."""
    if not binding_ids:
        return set()
    record = models.IngestRecord
    ids = sorted(set(binding_ids))
    rows = await db.scalars(
        select(record.session_name)
        .where(
            record.tenant_id == models.scoped_tenant_id(),
            record.workspace_name == workspace_name,
            record.session_name.is_not(None),
            or_(
                record.author_binding_id.in_(ids),
                *(record.participant_binding_ids.contains([i]) for i in ids),
            ),
            record.derivation.in_(("pending", "queued", "deferred", "held")),
        )
        .distinct()
    )
    return {name for name in rows if name is not None}


async def release_bindings(
    db: AsyncSession, workspace_name: str, binding_ids: Sequence[str]
) -> HoldOutcome:
    """Release the held accounts among `binding_ids`, and write their records.

    The caller holds the exclusive workspace fence and the membership locks of
    `held_sessions(binding_ids)`. Only accounts still held are released, so a
    second release of the same account writes nothing. Each record is written
    as a message by the person its account maps to now, appended to its session
    with its source timestamp, in time order, and made `pending` for the
    enqueuer, or `deferred` when its batch was sent to derive later. The author
    joins the session, with the record's participants that aren't held or
    discarded; the released accounts join the sessions of written records they
    took part in. Doesn't commit.
    """
    tenant_id = models.scoped_tenant_id()
    binding, record = models.IngestPeerBinding, models.IngestRecord
    outcome = HoldOutcome()
    locked = (
        await db.execute(
            select(binding.id, binding.peer_name)
            .where(
                binding.tenant_id == tenant_id,
                binding.workspace_name == workspace_name,
                binding.id.in_(sorted(set(binding_ids))),
                binding.held_at.is_not(None),
            )
            .order_by(binding.id)
            .with_for_update()
        )
    ).all()
    if not locked:
        return outcome
    released = {binding_id: peer_name for binding_id, peer_name in locked}
    await db.execute(
        update(binding)
        .where(binding.tenant_id == tenant_id, binding.id.in_(sorted(released)))
        .values(held_at=None)
        .execution_options(synchronize_session=False)
    )
    outcome.peers = sorted(set(released.values()))

    rows = (
        await db.execute(
            select(
                record.id,
                record.session_name,
                record.author_binding_id,
                record.participant_binding_ids,
                record.held_message,
                record.configuration,
            )
            .where(
                record.tenant_id == tenant_id,
                record.workspace_name == workspace_name,
                record.author_binding_id.in_(sorted(released)),
                *_held_in_active_session(record),
            )
            .order_by(
                record.session_name,
                record.held_message["created_at"].astext.cast(DateTime(timezone=True)),
                record.id,
            )
        )
    ).all()
    # Who each participant is now, and whether its records are written.
    participants = {row.id: _binding_ids(row.participant_binding_ids) for row in rows}
    participant_ids = sorted({p for ids in participants.values() for p in ids})
    admitted: dict[str, str] = {}
    if participant_ids:
        admitted = {
            binding_id: peer_name
            for binding_id, peer_name in (
                await db.execute(
                    select(binding.id, binding.peer_name).where(
                        binding.tenant_id == tenant_id,
                        binding.id.in_(participant_ids),
                        binding.held_at.is_(None),
                        binding.discarded_at.is_(None),
                    )
                )
            ).tuples()
        }

    by_session: dict[str, list[Any]] = {}
    for row in rows:
        by_session.setdefault(row.session_name, []).append(row)
    for session_name in sorted(by_session):
        group = by_session[session_name]
        members = sorted(
            {released[row.author_binding_id] for row in group}
            | {
                admitted[p]
                for row in group
                for p in participants[row.id]
                if p in admitted
            }
        )
        await upsert_session_peers(
            db,
            workspace_name,
            session_name,
            {name: schemas.SessionPeerConfig() for name in members},
            fetch_after_upsert=False,
        )
        created = await insert_messages_locked(
            db,
            [
                schemas.MessageCreate.model_validate(
                    {
                        "content": row.held_message["content"],
                        "peer_id": released[row.author_binding_id],
                        "metadata": row.held_message.get("metadata") or {},
                        "configuration": row.configuration,
                        "created_at": row.held_message["created_at"],
                    }
                )
                for row in group
            ],
            workspace_name,
            session_name,
            embed=False,
        )
        await db.flush()
        # A record its batch sent to derive later is released `deferred`, as it
        # would have been stored: no embedding and no queue work until
        # `POST /ingest/derive` releases it.
        add_pending_embeddings(
            db,
            workspace_name,
            [
                (message.public_id, message.content, session_name, message.peer_name)
                for row, message in zip(group, created, strict=True)
                if not row.held_message.get("deferred")
            ],
        )
        for row, message in zip(group, created, strict=True):
            await db.execute(
                update(record)
                .where(record.tenant_id == tenant_id, record.id == row.id)
                .values(
                    message_public_id=message.public_id,
                    derivation="deferred"
                    if row.held_message.get("deferred")
                    else "pending",
                    held_message=None,
                    derivation_changed_at=func.statement_timestamp(),
                )
                .execution_options(synchronize_session=False)
            )
        outcome.records += len(created)
        outcome.created_messages[session_name] = [m.public_id for m in created]
        outcome.created_token_counts[session_name] = sum(m.token_count for m in created)
        outcome.authors.update(released[row.author_binding_id] for row in group)
        outcome.sessions.add(session_name)

    # Sessions of written records the released accounts took part in.
    joined: dict[str, set[str]] = {}
    for binding_id, peer_name in sorted(released.items()):
        for session_name in await db.scalars(
            select(record.session_name)
            .where(
                record.tenant_id == tenant_id,
                record.workspace_name == workspace_name,
                record.participant_binding_ids.contains([binding_id]),
                *_written(record),
            )
            .distinct()
        ):
            if session_name is not None:
                joined.setdefault(session_name, set()).add(peer_name)
    for session_name in sorted(joined):
        await upsert_session_peers(
            db,
            workspace_name,
            session_name,
            {
                name: schemas.SessionPeerConfig()
                for name in sorted(joined[session_name])
            },
            fetch_after_upsert=False,
        )
        outcome.sessions.add(session_name)
    return outcome


async def discard_bindings(
    db: AsyncSession, workspace_name: str, binding_ids: Sequence[str]
) -> HoldOutcome:
    """Discard the held accounts among `binding_ids`: their held records become
    `discarded`, with nothing kept, and so will their later ones. The caller
    holds the exclusive workspace fence. Doesn't commit."""
    tenant_id = models.scoped_tenant_id()
    binding, record = models.IngestPeerBinding, models.IngestRecord
    locked = (
        await db.execute(
            select(binding.id, binding.peer_name)
            .where(
                binding.tenant_id == tenant_id,
                binding.workspace_name == workspace_name,
                binding.id.in_(sorted(set(binding_ids))),
                binding.held_at.is_not(None),
            )
            .order_by(binding.id)
            .with_for_update()
        )
    ).all()
    if not locked:
        return HoldOutcome()
    ids = [binding_id for binding_id, _ in locked]
    await db.execute(
        update(binding)
        .where(binding.tenant_id == tenant_id, binding.id.in_(ids))
        .values(held_at=None, discarded_at=func.statement_timestamp())
        .execution_options(synchronize_session=False)
    )
    dropped = await db.scalars(
        update(record)
        .where(
            record.tenant_id == tenant_id,
            record.workspace_name == workspace_name,
            record.author_binding_id.in_(ids),
            record.derivation == "held",
        )
        .values(
            derivation="discarded",
            held_message=None,
            derivation_changed_at=func.statement_timestamp(),
        )
        .returning(record.id)
        .execution_options(synchronize_session=False)
    )
    return HoldOutcome(
        peers=sorted({peer_name for _, peer_name in locked}),
        records=len(dropped.all()),
    )


async def _account_snapshots(
    db: AsyncSession, binding_ids: Sequence[str]
) -> list[dict[str, Any]]:
    """Accounts as the decision log keeps them (`crud.ingest_link` shapes them so)."""
    binding = models.IngestPeerBinding
    rows = (
        await db.scalars(
            select(binding)
            .where(
                binding.tenant_id == models.scoped_tenant_id(),
                binding.id.in_(sorted(set(binding_ids))),
            )
            .order_by(binding.id)
        )
    ).all()
    return [
        {
            "subject": b.id,
            "kind": "account",
            "source": b.source,
            "source_instance": b.source_instance,
            "id": b.key_value if b.key_kind == "external_id" else None,
            "display_name": b.display_name,
            "peer_id": b.peer_name,
            "linked": b.confirmed_at is not None,
        }
        for b in rows
    ]


async def _settle_people(
    db: AsyncSession,
    workspace_name: str,
    peer_names: Sequence[str],
    *,
    action: str,
    actor: Actor,
) -> HoldOutcome:
    await take_workspace_fence(db, workspace_name, mode="exclusive")
    held = await held_bindings(db, workspace_name, peer_names)
    if missing := [name for name in dict.fromkeys(peer_names) if name not in held]:
        raise ConflictException(
            f"Nothing is held for {', '.join(missing)}: only a person with an"
            + f" account waiting for review can be {action}"
        )
    ids = [binding_id for name in sorted(held) for binding_id in held[name]]
    snapshots = await _account_snapshots(db, ids)
    if action == "released":
        await lock_session_memberships(
            db, workspace_name, await held_sessions(db, workspace_name, ids)
        )
        outcome = await release_bindings(db, workspace_name, ids)
    else:
        outcome = await discard_bindings(db, workspace_name, ids)
    for name in sorted(held):
        await log_decision(
            db,
            workspace_name,
            action="released" if action == "released" else "discarded",
            actor=actor,
            peer_name=name,
            accounts=[a for a in snapshots if a["subject"] in held[name]],
        )
    return outcome


async def release_people(
    db: AsyncSession,
    workspace_name: str,
    peer_names: Sequence[str],
    *,
    actor: Actor = "person",
) -> HoldOutcome:
    """Release every held account of the named people, and log it.

    Raises:
        ConflictException: a named person has no held account.
    """
    return await _settle_people(
        db, workspace_name, peer_names, action="released", actor=actor
    )


async def discard_people(
    db: AsyncSession,
    workspace_name: str,
    peer_names: Sequence[str],
    *,
    actor: Actor = "person",
) -> HoldOutcome:
    """Discard every held account of the named people, and log it.

    Raises:
        ConflictException: a named person has no held account.
    """
    return await _settle_people(
        db, workspace_name, peer_names, action="discarded", actor=actor
    )


def announce_messages(
    workspace_name: str,
    created_messages: dict[str, list[str]],
    created_token_counts: dict[str, int],
) -> None:
    """The message-created event and metrics for messages ingest wrote, per session."""
    for session_name, message_ids in created_messages.items():
        if not message_ids:
            continue
        if settings.METRICS.ENABLED:
            prometheus_metrics.record_messages_created(
                count=len(message_ids), workspace_name=workspace_name
            )
        emit(
            MessageCreatedEvent(
                workspace_name=workspace_name,
                session_name=session_name,
                message_count=len(message_ids),
                total_tokens=created_token_counts[session_name],
                source="ingest",
                last_message_id=message_ids[-1],
            )
        )


async def after_release(
    db: AsyncSession, workspace_name: str, outcomes: Sequence[HoldOutcome]
) -> None:
    """After a release commits: caches, events, queueing, and the authors' dreams.

    `db` must have no transaction in progress. Queueing failures leave records
    `pending` for the reconciler's sweep.
    """
    from src.deriver.ingest_enqueue import enqueue_session
    from src.dreamer.dream_scheduler import get_dream_scheduler

    for outcome in outcomes:
        for name in outcome.peers:
            await safe_cache_delete(peer_cache_key(workspace_name, name))
        for name in sorted(outcome.sessions):
            await safe_cache_delete(session_cache_key(workspace_name, name))
        announce_messages(
            workspace_name, outcome.created_messages, outcome.created_token_counts
        )
        for session_name in sorted(outcome.created_messages):
            try:
                await enqueue_session(db, workspace_name, session_name)
            except Exception:
                logger.exception(
                    "Couldn't queue released records of %s in %s; the sweep will",
                    session_name,
                    workspace_name,
                )
        scheduler = get_dream_scheduler()
        if scheduler is None:
            continue
        for peer_name in sorted(outcome.authors):
            try:
                await scheduler.cancel_dreams_for_observed(workspace_name, peer_name)
            except Exception:
                logger.exception(
                    "Couldn't cancel pending dreams for %s in %s",
                    peer_name,
                    workspace_name,
                )


__all__ = [
    "HoldOutcome",
    "after_release",
    "announce_messages",
    "discard_bindings",
    "discard_people",
    "held_accounts",
    "held_bindings",
    "held_peers",
    "held_sessions",
    "hold_window",
    "holds_new_accounts",
    "release_bindings",
    "release_people",
]
