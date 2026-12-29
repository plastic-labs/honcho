"""Linking imported accounts into one person, and resetting an import.

A link changes which person an account maps to, and ingest follows a confirmed
binding even to a peer it didn't create, so every later import follows it.

While every source of the accounts involved is in its dry run
(`crud.ingest_dry_run`), a link also moves what is already stored: every record
the merged people authored becomes the kept person's, and the kept person takes
their places in sessions. An unlink moves the account's records back the same
way. Nothing reads a stored record to build memory before its source's dry run
ends, and a stored record has no embedding yet, so nothing derived from the old
author can outlive the move. Once the dry run of any of those sources has
ended, the merged people must have nothing imported (no messages, no session
memberships), so the import is reset first (`reset_import`), then linked, then
imported again. Either way, nothing may have been derived about them.

All three take the exclusive workspace fence before any row lock, which
serializes them against every ingest transaction, the ingest enqueuer and
session deletion in the workspace (`crud.ingest_fence`). A move in the dry run
ends and adds session memberships, so it then takes the membership lock of
every session it can touch (`lock_memberships`), still before any row lock, as
a membership replace or remove does.

Every statement filters each table on `tenant_id` itself: several tables are
named only in subqueries, where the ORM tenant hook doesn't reach.
"""

import datetime
from collections.abc import Sequence
from typing import Any

from sqlalchemy import case, delete, exists, func, literal, or_, select, update
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import array as pg_array
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql import ColumnElement

from src import models, schemas
from src.config import settings
from src.crud.ingest_decisions import log_decision
from src.crud.ingest_dry_run import read_dry_run
from src.crud.ingest_fence import take_workspace_fence
from src.crud.ingest_hold import (
    HoldOutcome,
    held_bindings,
    held_peers,
    held_sessions,
    release_bindings,
)
from src.crud.ingest_sync import forget_all_sync_states
from src.crud.peer import reject_scope_peers
from src.crud.peer_card import construct_peer_card_label
from src.crud.session import count_session_observers, lock_session_memberships
from src.deriver.enqueue import enqueue_deletion
from src.exceptions import (
    ConflictException,
    ObserverException,
    ResourceNotFoundException,
)

RESET_FIRST = (
    " The dry run of a source of these accounts has ended, so stored records"
    + " can't move: reset the"
    + " import with POST /ingest/reset (`honcho ingest reset`), link, then import"
    + " again."
)


async def in_dry_run(
    db: AsyncSession,
    workspace_name: str,
    *,
    peers: Sequence[str] = (),
    binding_ids: Sequence[str] = (),
) -> bool:
    """Whether a move of these people's and accounts' records is in the dry run.

    True for an auto workspace where every source of an account of `peers`, and
    of the accounts `binding_ids`, is still in its dry run, and nothing has
    been released for derivation in a session holding their records (a release
    of another source takes a session it shares whole). Read under the workspace fence,
    which ending a dry run and releasing records take. Each caller passes the
    people and accounts it passes `lock_memberships`, so both agree.
    """
    state = await read_dry_run(db, workspace_name)
    if state is None or not state.auto or state.derived_at is not None:
        return False
    if not state.ended:
        # Nothing has been released: every release ends a dry run first.
        return True
    tenant_id = models.scoped_tenant_id()
    binding = models.IngestPeerBinding
    matches: list[ColumnElement[bool]] = []
    if peers:
        matches.append(binding.peer_name.in_(list(peers)))
    if binding_ids:
        matches.append(binding.id.in_(list(binding_ids)))
    if not matches:
        return True
    accounts = (
        await db.execute(
            select(binding.id, binding.source, binding.source_instance).where(
                binding.tenant_id == tenant_id,
                binding.workspace_name == workspace_name,
                or_(*matches),
            )
        )
    ).all()
    if not state.on_for_all((a.source, a.source_instance) for a in accounts):
        return False
    ids = sorted({a.id for a in accounts})
    if not ids:
        return True
    # The sessions their records are in, released whole or in part: the
    # deriver reads a session's earlier messages as context, so a released
    # record of any account there may have read theirs.
    record = models.IngestRecord
    theirs = select(record.session_name).where(
        record.tenant_id == tenant_id,
        record.workspace_name == workspace_name,
        record.session_name.is_not(None),
        or_(
            record.author_binding_id.in_(ids),
            record.participant_binding_ids.has_any(pg_array(ids)),
        ),
    )
    released = await db.scalar(
        select(
            exists().where(
                record.tenant_id == tenant_id,
                record.workspace_name == workspace_name,
                record.derivation.in_(("pending", "queued")),
                record.session_name.in_(theirs),
            )
        )
    )
    return not released


async def lock_memberships(
    db: AsyncSession,
    workspace_name: str,
    *,
    peers: Sequence[str] = (),
    binding_ids: Sequence[str] = (),
) -> None:
    """In the dry run, take the membership lock of every session a move can touch.

    Those are the sessions where one of `peers` has a membership, and those
    where one of the accounts authored or took part in a record. Call it under
    the exclusive workspace fence and before any row lock; outside the dry run
    nothing moves, and it takes nothing.
    """
    if not await in_dry_run(db, workspace_name, peers=peers, binding_ids=binding_ids):
        return
    tenant_id = models.scoped_tenant_id()
    sessions: set[str] = set()
    if peers:
        member = models.SessionPeer
        sessions.update(
            await db.scalars(
                select(member.session_name).where(
                    member.tenant_id == tenant_id,
                    member.workspace_name == workspace_name,
                    member.peer_name.in_(list(peers)),
                )
            )
        )
    if binding_ids:
        record = models.IngestRecord
        sessions.update(
            name
            for name in await db.scalars(
                select(record.session_name).where(
                    record.tenant_id == tenant_id,
                    record.workspace_name == workspace_name,
                    record.derivation != "deleted",
                    record.session_name.is_not(None),
                    or_(
                        record.author_binding_id.in_(list(binding_ids)),
                        *(
                            record.participant_binding_ids.contains([b])
                            for b in binding_ids
                        ),
                    ),
                )
            )
            if name is not None
        )
    await lock_session_memberships(db, workspace_name, sessions)


def _ingest_metadata(peer: models.Peer) -> dict[str, Any]:
    ingest: Any = (peer.internal_metadata or {}).get("ingest")
    return dict(ingest) if isinstance(ingest, dict) else {}  # pyright: ignore[reportUnknownArgumentType]


async def _peers(
    db: AsyncSession, workspace_name: str, names: Sequence[str]
) -> dict[str, models.Peer]:
    """The named peers, locked in name order."""
    found = {
        p.name: p
        for p in await db.scalars(
            select(models.Peer)
            .where(
                models.Peer.tenant_id == models.scoped_tenant_id(),
                models.Peer.workspace_name == workspace_name,
                models.Peer.name.in_(list(names)),
            )
            .order_by(models.Peer.name)
            .with_for_update()
        )
    }
    missing = sorted(set(names) - set(found))
    if missing:
        raise ResourceNotFoundException(f"Peer(s) {missing} not found")
    return found


async def _merged_into(
    db: AsyncSession, workspace_name: str, peer_name: str
) -> list[str]:
    """The peers linked into `peer_name`, in name order."""
    peer = models.Peer
    return list(
        await db.scalars(
            select(peer.name)
            .where(
                peer.tenant_id == models.scoped_tenant_id(),
                peer.workspace_name == workspace_name,
                peer.internal_metadata["ingest"]["merged_into"].astext == peer_name,
            )
            .order_by(peer.name)
        )
    )


def _trusted_bindings(workspace_name: str, peer: models.Peer) -> Any:
    """The peer's bindings ingest trusts: it created the peer, or a person confirmed it."""
    binding = models.IngestPeerBinding
    owner = _ingest_metadata(peer).get("binding_id")
    return select(binding).where(
        binding.tenant_id == models.scoped_tenant_id(),
        binding.workspace_name == workspace_name,
        binding.peer_name == peer.name,
        or_(binding.id == owner, binding.confirmed_at.is_not(None)),
    )


async def _refuse_if_imported(db: AsyncSession, workspace_name: str, name: str) -> None:
    """Refuse a person who already has imported messages or memberships."""
    tenant_id = models.scoped_tenant_id()
    message = models.Message
    member = models.SessionPeer
    has_messages = await db.scalar(
        select(
            exists().where(
                message.tenant_id == tenant_id,
                message.workspace_name == workspace_name,
                message.peer_name == name,
            )
        )
    )
    if has_messages:
        raise ConflictException(f"Peer {name} already has messages." + RESET_FIRST)
    in_sessions = await db.scalar(
        select(
            exists().where(
                member.tenant_id == tenant_id,
                member.workspace_name == workspace_name,
                member.peer_name == name,
            )
        )
    )
    if in_sessions:
        raise ConflictException(f"Peer {name} is in sessions." + RESET_FIRST)


async def _refuse_if_derived(db: AsyncSession, workspace_name: str, name: str) -> None:
    """Refuse a person something has already been derived about."""
    tenant_id = models.scoped_tenant_id()
    collection = models.Collection
    peer = models.Peer
    derived = await db.scalar(
        select(
            exists().where(
                collection.tenant_id == tenant_id,
                collection.workspace_name == workspace_name,
                or_(collection.observer == name, collection.observed == name),
            )
        )
    )
    # A peer card lives on its observer: the peer's own cards, or another
    # peer's card about it.
    card_about = await db.scalar(
        select(
            exists().where(
                peer.tenant_id == tenant_id,
                peer.workspace_name == workspace_name,
                peer.internal_metadata.has_key(
                    construct_peer_card_label(observer="", observed=name)
                ),
            )
        )
    )
    if derived or card_about:
        raise ConflictException(
            f"Something has already been derived about peer {name}; linking after"
            + " derivation isn't supported yet."
        )


def _has_own_cards(peer: models.Peer) -> bool:
    return any(
        key == "peer_card" or key.endswith("_peer_card")
        for key in (peer.internal_metadata or {})
    )


async def _accounts(
    db: AsyncSession, workspace_name: str, peer: models.Peer
) -> list[schemas.IngestAccount]:
    binding = models.IngestPeerBinding
    owner = _ingest_metadata(peer).get("binding_id")
    rows = (
        await db.scalars(
            _trusted_bindings(workspace_name, peer).order_by(
                # The person's own account first, as the status lists it.
                case((binding.id == owner, 0), else_=1),
                binding.created_at,
                binding.id,
            )
        )
    ).all()
    return [
        schemas.IngestAccount(
            source=b.source,
            source_instance=b.source_instance,
            id=b.key_value if b.key_kind == "external_id" else None,
            display_name=b.display_name,
        )
        for b in rows
    ]


async def _set_merged_into(
    db: AsyncSession, workspace_name: str, peer_name: str, into: str | None
) -> None:
    """Set or clear `internal_metadata.ingest.merged_into`, keeping other keys."""
    peer = models.Peer
    current = func.coalesce(peer.internal_metadata["ingest"], literal({}, JSONB))
    ingest = (
        current.op("||")(func.jsonb_build_object("merged_into", into))
        if into is not None
        else current.op("-")("merged_into")
    )
    await db.execute(
        update(peer)
        .where(
            peer.tenant_id == models.scoped_tenant_id(),
            peer.workspace_name == workspace_name,
            peer.name == peer_name,
        )
        .values(
            # Replaces only the "ingest" key, with its other entries kept.
            internal_metadata=func.coalesce(
                peer.internal_metadata, literal({}, JSONB)
            ).op("||")(func.jsonb_build_object("ingest", ingest))
        )
    )


def _stored_by(workspace_name: str, binding_ids: Sequence[str]) -> Any:
    """The message IDs of records the accounts authored that are still stored for
    review: deferred, with a message."""
    record = models.IngestRecord
    return select(record.message_public_id).where(
        record.tenant_id == models.scoped_tenant_id(),
        record.workspace_name == workspace_name,
        record.author_binding_id.in_(list(binding_ids)),
        record.derivation == "deferred",
        record.message_public_id.is_not(None),
    )


async def _refuse_if_embedded(
    db: AsyncSession, workspace_name: str, stored: Any, name: str
) -> None:
    """Refuse when one of the stored records already has an embedding, which
    carries its author: one stored before deferral skipped embedding."""
    embedding = models.MessageEmbedding
    embedded = await db.scalar(
        select(
            exists().where(
                embedding.tenant_id == models.scoped_tenant_id(),
                embedding.workspace_name == workspace_name,
                embedding.message_id.in_(stored),
            )
        )
    )
    if embedded:
        raise ConflictException(
            f"Some of {name}'s records were embedded when they were stored, so"
            + " their author can't change."
            + RESET_FIRST
        )


async def _set_author(
    db: AsyncSession, workspace_name: str, stored: Any, source: str, target: str
) -> int:
    """Make `target` the author of the stored records' messages; how many moved."""
    message = models.Message
    result = await db.execute(
        update(message)
        .where(
            message.tenant_id == models.scoped_tenant_id(),
            message.workspace_name == workspace_name,
            message.peer_name == source,
            message.public_id.in_(stored),
        )
        .values(peer_name=target)
        .execution_options(synchronize_session=False)
    )
    return result.rowcount  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownVariableType]


async def _membership(
    db: AsyncSession, workspace_name: str, session_name: str, peer_name: str
) -> Any:
    member = models.SessionPeer
    return (
        await db.execute(
            select(
                member.configuration,
                member.internal_metadata,
                member.joined_at,
                member.left_at,
            ).where(
                member.tenant_id == models.scoped_tenant_id(),
                member.workspace_name == workspace_name,
                member.session_name == session_name,
                member.peer_name == peer_name,
            )
        )
    ).one_or_none()


async def _add_member(
    db: AsyncSession,
    workspace_name: str,
    session_name: str,
    peer_name: str,
    like: Any,
) -> None:
    """Add `peer_name` to the session as `like` was a member.

    An active member stays as it is. A member who had left takes `like`'s
    place when `like` is active, so a move never leaves the session without
    the person. The caller checks the observer limit where a move can raise
    the count.
    """
    values: dict[str, Any] = {
        "tenant_id": models.scoped_tenant_id(),
        "workspace_name": workspace_name,
        "session_name": session_name,
        "peer_name": peer_name,
    }
    if like is not None:
        values.update(
            configuration=like.configuration,
            internal_metadata=like.internal_metadata,
            joined_at=like.joined_at,
            left_at=like.left_at,
        )
    insert = pg_insert(models.SessionPeer).values(values)
    if like is None or like.left_at is not None:
        await db.execute(insert.on_conflict_do_nothing())
        return
    member = models.SessionPeer
    await db.execute(
        insert.on_conflict_do_update(
            index_elements=["tenant_id", "session_name", "peer_name", "workspace_name"],
            set_={
                "configuration": insert.excluded.configuration,
                "internal_metadata": insert.excluded.internal_metadata,
                "joined_at": insert.excluded.joined_at,
                "left_at": None,
            },
            where=member.left_at.is_not(None),
        )
    )


async def _drop_member(
    db: AsyncSession, workspace_name: str, session_name: str, peer_name: str
) -> None:
    member = models.SessionPeer
    await db.execute(
        delete(member).where(
            member.tenant_id == models.scoped_tenant_id(),
            member.workspace_name == workspace_name,
            member.session_name == session_name,
            member.peer_name == peer_name,
        )
    )


async def _move_merged(
    db: AsyncSession,
    workspace_name: str,
    binding_ids: Sequence[str],
    source: str,
    target: str,
) -> tuple[int, list[str]]:
    """During the dry run, give everything `source` has stored to `target`.

    Every record its accounts authored gets `target` as author, and `target`
    takes `source`'s place in each of its sessions. `source` must have nothing
    else: a message that isn't one of those records refuses the link.
    Returns how many records moved and the sessions whose members changed.
    """
    tenant_id = models.scoped_tenant_id()
    message = models.Message
    stored = _stored_by(workspace_name, binding_ids)
    stray = await db.scalar(
        select(
            exists().where(
                message.tenant_id == tenant_id,
                message.workspace_name == workspace_name,
                message.peer_name == source,
                message.public_id.not_in(stored),
            )
        )
    )
    if stray:
        raise ConflictException(
            f"Peer {source} has messages that aren't records stored for review, so"
            + " it can't be linked into another person"
        )
    await _refuse_if_embedded(db, workspace_name, stored, source)
    moved = await _set_author(db, workspace_name, stored, source, target)
    member = models.SessionPeer
    sessions = list(
        await db.scalars(
            select(member.session_name)
            .where(
                member.tenant_id == tenant_id,
                member.workspace_name == workspace_name,
                member.peer_name == source,
            )
            .order_by(member.session_name)
        )
    )
    for session_name in sessions:
        like = await _membership(db, workspace_name, session_name, source)
        await _drop_member(db, workspace_name, session_name, source)
        await _add_member(db, workspace_name, session_name, target, like)
    return moved, sessions


async def _move_unlinked(
    db: AsyncSession,
    workspace_name: str,
    binding_id: str,
    source: str,
    target: str,
) -> tuple[int, list[str]]:
    """During the dry run, give an unlinked account's records back to `target`.

    Call after the account's binding points at `target`. Every record the
    account authored gets `target` as author, and `target` joins every session
    where the account authored or took part in a record. `source` leaves a
    session once nothing there is its own: no message, and no record one of
    its remaining accounts takes part in. Returns how many records moved and
    the sessions whose members changed.
    """
    tenant_id = models.scoped_tenant_id()
    record = models.IngestRecord
    message = models.Message
    stored = _stored_by(workspace_name, [binding_id])
    await _refuse_if_embedded(db, workspace_name, stored, source)
    moved = await _set_author(db, workspace_name, stored, source, target)
    sessions = [
        name
        for name in await db.scalars(
            select(record.session_name)
            .where(
                record.tenant_id == tenant_id,
                record.workspace_name == workspace_name,
                record.derivation != "deleted",
                record.session_name.is_not(None),
                or_(
                    record.author_binding_id == binding_id,
                    record.participant_binding_ids.contains([binding_id]),
                ),
            )
            .distinct()
            .order_by(record.session_name)
        )
        if name is not None
    ]
    binding = models.IngestPeerBinding
    remaining = list(
        await db.scalars(
            select(binding.id).where(
                binding.tenant_id == tenant_id,
                binding.workspace_name == workspace_name,
                binding.peer_name == source,
            )
        )
    )
    for session_name in sessions:
        like = await _membership(db, workspace_name, session_name, source)
        before = await _membership(db, workspace_name, session_name, target)
        await _add_member(db, workspace_name, session_name, target, like)
        configuration: dict[str, Any] = (
            like.configuration or {} if like is not None else {}
        )
        joins_as_observer = (
            like is not None
            and like.left_at is None
            and bool(configuration.get("observe_others"))
            and (before is None or before.left_at is not None)
        )
        posts = await db.scalar(
            select(
                exists().where(
                    message.tenant_id == tenant_id,
                    message.workspace_name == workspace_name,
                    message.session_name == session_name,
                    message.peer_name == source,
                )
            )
        )
        takes_part = bool(remaining) and await db.scalar(
            select(
                exists().where(
                    record.tenant_id == tenant_id,
                    record.workspace_name == workspace_name,
                    record.session_name == session_name,
                    record.derivation != "deleted",
                    or_(
                        *(
                            record.participant_binding_ids.contains([b])
                            for b in remaining
                        )
                    ),
                )
            )
        )
        if not posts and not takes_part:
            await _drop_member(db, workspace_name, session_name, source)
        if joins_as_observer:
            # Counted once `source` has left or stayed: the account's person
            # can come back as an observer while the person it leaves stays one.
            observers = await count_session_observers(db, workspace_name, session_name)
            if observers > settings.SESSION_OBSERVERS_LIMIT:
                raise ObserverException(session_name, observers)
    return moved, sessions


def _account_snapshot(b: models.IngestPeerBinding, peer_name: str) -> dict[str, Any]:
    """An account as the decision log keeps it, with the person it mapped to."""
    return {
        "subject": b.id,
        "kind": "account",
        "source": b.source,
        "source_instance": b.source_instance,
        "id": b.key_value if b.key_kind == "external_id" else None,
        "display_name": b.display_name,
        "peer_id": peer_name,
        "linked": b.confirmed_at is not None,
    }


async def link_peers(
    db: AsyncSession, workspace_name: str, names: Sequence[str]
) -> schemas.IngestLinkResult:
    """Link `names[1:]` into `names[0]`; see `link_peers_logged`."""
    result, _ = await link_peers_logged(db, workspace_name, names)
    return result


async def link_peers_logged(
    db: AsyncSession,
    workspace_name: str,
    names: Sequence[str],
    *,
    released: list[HoldOutcome] | None = None,
) -> tuple[schemas.IngestLinkResult, list[dict[str, Any]]]:
    """Map every account of `names[1:]` to `names[0]`.

    During the dry run the merged people's stored records and session places
    move to the kept person too; after it, they must have none. A merged person
    held for review has none: linked into a person who isn't held, its held
    records are released onto that person (`crud.ingest_hold`), counted in
    `moved_records`, and what the release wrote is appended to `released` for
    the caller's work after commit. Also returns the merged accounts as the
    decision log keeps them, each with the person it mapped to before.

    Raises:
        ResourceNotFoundException: A peer doesn't exist.
        ConflictException: Something was derived about a merged person, it has
            messages that can't move (any, once the dry run has ended), it isn't
            an imported person, or a peer is named twice or already merged.
        ValidationException: A peer is a scope.
    """
    keep_name, merge_names = names[0], list(names[1:])
    if len(set(names)) != len(names):
        raise ConflictException("Each peer can be named only once")
    await take_workspace_fence(db, workspace_name, mode="exclusive")
    await reject_scope_peers(
        db, workspace_name, names, action="Scopes can't be linked."
    )

    # People already linked into a merged one move to the kept person too. Only
    # a link sets that marker, and links are serialized by the fence above, so
    # it can be read before locking.
    chained = {
        name: await _merged_into(db, workspace_name, name) for name in merge_names
    }
    await lock_memberships(db, workspace_name, peers=names)
    # After the dry run, held people linked into one who isn't held are released
    # onto them: the membership locks their records' sessions need come first.
    release_ids: list[str] = []
    dry_run = await in_dry_run(db, workspace_name, peers=names)
    if not dry_run:
        held = await held_peers(db, workspace_name, merge_names)
        if held and keep_name not in await held_peers(db, workspace_name, [keep_name]):
            by_peer = await held_bindings(db, workspace_name, held)
            release_ids = sorted(i for ids in by_peer.values() for i in ids)
            await lock_session_memberships(
                db, workspace_name, await held_sessions(db, workspace_name, release_ids)
            )
    # Every peer this link writes is locked in name order, the order other
    # writers use.
    peers = await _peers(
        db, workspace_name, [*names, *(e for c in chained.values() for e in c)]
    )
    keep = peers[keep_name]
    if _ingest_metadata(keep).get("merged_into"):
        raise ConflictException(
            f"Peer {keep_name} was merged into another peer; link into that one"
        )
    binding = models.IngestPeerBinding
    moved_records = 0
    moved_sessions: set[str] = set()
    snapshots: list[dict[str, Any]] = []
    for name in sorted(merge_names):
        merged = peers[name]
        owner = _ingest_metadata(merged).get("binding_id")
        bindings = (
            await db.scalars(
                _trusted_bindings(workspace_name, merged)
                .order_by(binding.id)
                .with_for_update()
            )
        ).all()
        if owner is None or not bindings:
            raise ConflictException(
                f"Peer {name} isn't an imported person: only people an import"
                + " created can be linked into another"
            )
        unnamed = [b for b in bindings if b.key_kind != "external_id"]
        if unnamed:
            raise ConflictException(
                f"Peer {name} has accounts without an ID in their source (matched"
                + " by name), which can't be linked or unlinked"
            )
        await _refuse_if_derived(db, workspace_name, name)
        if _has_own_cards(merged):
            raise ConflictException(
                f"Something has already been derived about peer {name}; linking"
                + " after derivation isn't supported yet."
            )
        if dry_run:
            moved, sessions = await _move_merged(
                db, workspace_name, [b.id for b in bindings], name, keep_name
            )
            moved_records += moved
            moved_sessions.update(sessions)
        else:
            await _refuse_if_imported(db, workspace_name, name)
        snapshots.extend(_account_snapshot(b, name) for b in bindings)
        now = datetime.datetime.now(datetime.UTC)
        await db.execute(
            update(binding)
            .where(
                binding.tenant_id == models.scoped_tenant_id(),
                binding.id.in_([b.id for b in bindings]),
            )
            .values(peer_name=keep_name, confirmed_at=now, discarded_at=None)
        )
        # People already linked into this one now belong to the kept person,
        # so unlinking one of their accounts finds where it came from.
        for earlier in chained[name]:
            await _set_merged_into(db, workspace_name, earlier, keep_name)
        await _set_merged_into(db, workspace_name, name, keep_name)

    if release_ids:
        outcome = await release_bindings(db, workspace_name, release_ids)
        moved_records += outcome.records
        moved_sessions.update(outcome.sessions)
        if released is not None:
            released.append(outcome)

    return (
        schemas.IngestLinkResult(
            peer_id=keep_name,
            merged=merge_names,
            accounts=await _accounts(db, workspace_name, keep),
            moved_records=moved_records,
            sessions=sorted(moved_sessions),
        ),
        snapshots,
    )


async def link_directly(
    db: AsyncSession,
    workspace_name: str,
    names: Sequence[str],
    *,
    released: list[HoldOutcome] | None = None,
) -> schemas.IngestLinkResult:
    """A person's `POST /ingest/link`: link, and log it."""
    result, snapshots = await link_peers_logged(
        db, workspace_name, names, released=released
    )
    await log_decision(
        db,
        workspace_name,
        action="linked",
        actor="person",
        peer_name=result.peer_id,
        merged=result.merged,
        accounts=snapshots,
        moved_records=result.moved_records,
        moved_bindings=snapshots,
    )
    return result


async def unlink_account(
    db: AsyncSession,
    workspace_name: str,
    peer_name: str,
    account: schemas.IngestAccountRef,
) -> schemas.IngestUnlinkResult:
    """A person's `POST /ingest/unlink`: map a linked account back, and log it.

    Raises:
        ResourceNotFoundException: The peer, or the account under it, doesn't exist.
        ConflictException: See `unlink_binding`.
    """
    await take_workspace_fence(db, workspace_name, mode="exclusive")
    binding_model = models.IngestPeerBinding
    find = select(binding_model.id).where(
        binding_model.tenant_id == models.scoped_tenant_id(),
        binding_model.workspace_name == workspace_name,
        binding_model.source == account.source,
        binding_model.source_instance == account.source_instance,
        binding_model.key_kind == "external_id",
        binding_model.key_value == account.id,
        binding_model.peer_name == peer_name,
    )
    # Links and unlinks are serialized by the fence, so what this finds
    # unlocked still holds once the membership locks are taken.
    found = await db.scalar(find)
    if found is not None:
        await lock_memberships(
            db, workspace_name, peers=[peer_name], binding_ids=[found]
        )
    binding = (
        await db.scalar(
            select(binding_model)
            .where(binding_model.tenant_id == models.scoped_tenant_id())
            .where(binding_model.id == found)
            .with_for_update()
        )
        if found is not None
        else None
    )
    if binding is None:
        raise ResourceNotFoundException(
            f"Peer {peer_name} has no account {account.source}/"
            + f"{account.source_instance}/{account.id}"
        )
    snapshot = _account_snapshot(binding, peer_name)
    result = await unlink_binding(db, workspace_name, binding)
    await log_decision(
        db,
        workspace_name,
        action="unlinked",
        actor="person",
        peer_name=peer_name,
        merged=[result.peer_id],
        accounts=[snapshot],
        moved_records=result.moved_records,
    )
    return result


async def unlink_binding(
    db: AsyncSession, workspace_name: str, binding: models.IngestPeerBinding
) -> schemas.IngestUnlinkResult:
    """Map a linked account back to the person it came from.

    During the dry run the account's stored records go back too, and that
    person rejoins their sessions; after it, the account must have no imported
    records. The caller holds the exclusive workspace fence and has locked the
    binding.

    Raises:
        ConflictException: The account isn't linked (it's the peer's own), its
            person is gone, its records were embedded when stored, or the dry
            run has ended and it has imported records.
    """
    tenant_id = models.scoped_tenant_id()
    binding_model = models.IngestPeerBinding
    peer_name = binding.peer_name
    if binding.confirmed_at is None:
        raise ConflictException(
            f"That account is {peer_name}'s own, not one linked into it"
        )
    peer = models.Peer
    origin = await db.scalar(
        select(peer)
        .where(
            peer.tenant_id == tenant_id,
            peer.workspace_name == workspace_name,
            peer.internal_metadata["ingest"]["binding_id"].astext == binding.id,
            peer.internal_metadata["ingest"]["merged_into"].astext == peer_name,
        )
        .with_for_update()
    )
    if origin is None:
        raise ConflictException(
            "The person this account was linked from no longer exists"
        )
    dry_run = await in_dry_run(
        db, workspace_name, peers=[peer_name], binding_ids=[binding.id]
    )
    if not dry_run:
        record = models.IngestRecord
        imported = await db.scalar(
            select(
                exists().where(
                    record.tenant_id == tenant_id,
                    record.workspace_name == workspace_name,
                    # A tombstone keeps its bindings but no message: it doesn't
                    # stand in the way.
                    record.derivation != "deleted",
                    or_(
                        record.author_binding_id == binding.id,
                        record.participant_binding_ids.contains([binding.id]),
                    ),
                )
            )
        )
        if imported:
            raise ConflictException(
                "That account already has imported records."
                + RESET_FIRST.replace("link", "unlink")
            )
    await db.execute(
        update(binding_model)
        .where(binding_model.tenant_id == tenant_id, binding_model.id == binding.id)
        .values(peer_name=origin.name, confirmed_at=None)
    )
    await _set_merged_into(db, workspace_name, origin.name, None)
    moved, sessions = (
        await _move_unlinked(db, workspace_name, binding.id, peer_name, origin.name)
        if dry_run
        else (0, [])
    )
    return schemas.IngestUnlinkResult(
        peer_id=origin.name,
        account=schemas.IngestAccount(
            source=binding.source,
            source_instance=binding.source_instance,
            id=binding.key_value,
            display_name=binding.display_name,
        ),
        moved_records=moved,
        sessions=sessions,
    )


async def restore_bindings(
    db: AsyncSession,
    workspace_name: str,
    kept: str,
    moved: Sequence[dict[str, Any]],
) -> list[schemas.IngestUnlinkResult]:
    """Reverse the binding moves a link made into `kept`, during the dry run.

    `moved` is the link's `moved_bindings` from the decision log. Each binding
    still on `kept` goes back to the person it mapped to before the link, with
    its stored records and session places, linked or not as it was then; one
    that has moved since (unlinked by hand) is left alone. The caller holds the
    exclusive workspace fence and has taken `lock_memberships` for `kept` and
    the bindings. Returns one result per binding restored.

    Raises:
        ConflictException: `kept`, or a person a binding goes back to, has
            since been linked into another person, or no longer exists.
    """
    tenant_id = models.scoped_tenant_id()
    before = {m["subject"]: m for m in moved}
    targets = sorted({m["peer_id"] for m in moved})
    peers = await _peers(db, workspace_name, sorted({kept, *targets}))
    # The kept person must still be a person, and every person a binding goes
    # back to must still be merged into the kept one only (by this link), not
    # into someone else since.
    for name in {kept, *targets}:
        into = _ingest_metadata(peers[name]).get("merged_into")
        if into is not None and (name == kept or into != kept):
            raise ConflictException(
                f"Peer {name} was linked into {into} since; unlink it from {into}"
                + " first"
            )
    binding = models.IngestPeerBinding
    bindings = (
        await db.scalars(
            select(binding)
            .where(
                binding.tenant_id == tenant_id,
                binding.workspace_name == workspace_name,
                binding.id.in_(sorted(before)),
                binding.peer_name == kept,
            )
            .order_by(binding.id)
            .with_for_update()
        )
    ).all()
    peer = models.Peer
    results: list[schemas.IngestUnlinkResult] = []
    for b in bindings:
        target = before[b.id]["peer_id"]
        linked = bool(before[b.id].get("linked"))
        await db.execute(
            update(binding)
            .where(binding.tenant_id == tenant_id, binding.id == b.id)
            .values(peer_name=target, confirmed_at=b.confirmed_at if linked else None)
        )
        # The person this account came from points at where it is again:
        # nowhere when that is its own person, else the one it was linked into.
        origin = await db.scalar(
            select(peer.name).where(
                peer.tenant_id == tenant_id,
                peer.workspace_name == workspace_name,
                peer.internal_metadata["ingest"]["binding_id"].astext == b.id,
            )
        )
        if origin is not None:
            await _set_merged_into(
                db, workspace_name, origin, None if origin == target else target
            )
        moved_records, sessions = await _move_unlinked(
            db, workspace_name, b.id, kept, target
        )
        results.append(
            schemas.IngestUnlinkResult(
                peer_id=target,
                account=schemas.IngestAccount(
                    source=b.source,
                    source_instance=b.source_instance,
                    id=b.key_value,
                    display_name=b.display_name,
                ),
                moved_records=moved_records,
                sessions=sessions,
            )
        )
    return results


async def reset_import(db: AsyncSession, workspace_name: str) -> list[str]:
    """Delete every active session holding imported records.

    Marks each inactive and enqueues its deletion, as `DELETE /sessions/{id}`
    does; the deletion removes its messages, memberships, ingest records and
    session bindings. People, their configuration and their account bindings
    stay. Tombstones stay too, detached from their sessions, so a record the
    source deleted doesn't come back on the next import. Every sync state is
    forgotten: the history it pointed past is gone, so connectors read their
    sources again from the start. Returns the sessions it enqueued.
    """
    await take_workspace_fence(db, workspace_name, mode="exclusive")
    tenant_id = models.scoped_tenant_id()
    session = models.Session
    record = models.IngestRecord
    sessions = (
        await db.scalars(
            select(session)
            .where(
                session.tenant_id == tenant_id,
                session.workspace_name == workspace_name,
                session.is_active.is_(True),
                session.name.in_(
                    select(record.session_name).where(
                        record.tenant_id == tenant_id,
                        record.workspace_name == workspace_name,
                    )
                ),
            )
            .order_by(session.name)
            .with_for_update()
        )
    ).all()
    if sessions:
        await db.execute(
            update(record)
            .where(
                record.tenant_id == tenant_id,
                record.workspace_name == workspace_name,
                record.derivation == "deleted",
                record.session_name.in_([s.name for s in sessions]),
            )
            .values(session_name=None)
            .execution_options(synchronize_session=False)
        )
    await forget_all_sync_states(db, workspace_name)
    for s in sessions:
        s.is_active = False
        await enqueue_deletion(
            workspace_name=workspace_name,
            deletion_type="session",
            resource_id=s.name,
            db_session=db,
        )
    return [s.name for s in sessions]


__all__ = [
    "in_dry_run",
    "link_directly",
    "link_peers",
    "link_peers_logged",
    "lock_memberships",
    "reset_import",
    "restore_bindings",
    "unlink_account",
    "unlink_binding",
]
