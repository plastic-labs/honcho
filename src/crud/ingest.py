"""Ingest: turn source records into messages, mapped and deduplicated by the server.

This module is the ingest write transaction. In order:

1. Work out each record's identity and the sessions and peers it maps to (pure),
   and refuse the request over an explicit peer it can't use.
2. Classify records already ingested (duplicate, or rejected with a reason).
3. Take the ingest fence (src/crud/ingest_fence.py) for every session the batch
   writes, before any row lock, resolving session names under it.
4. Per session, in sorted order and inside a savepoint: bind the session and
   create it if missing.
5. Resolve every peer the batch names, in one sorted order. Sessions before
   peers is the message route's order too.
6. Per session, in sorted order and inside a savepoint: claim the records and add
   memberships. A refusal rolls back that savepoint and undoes the session step 4
   created, so it rejects only that session's records.
7. Insert the messages under each session's sequence lock, mark the records
   `pending` (or `deferred`), and commit.

After its source's dry run, an account first seen is held while the workspace's
policy is on (`crud.ingest_hold`): its records are claimed `held`, with their message kept
on the record instead of written, and it isn't added to any session. A record by
an account a person discarded is claimed `discarded` and nothing is kept.

Every set of row locks is taken in a sorted order, so two batches can't deadlock
each other. Turning `pending` records into queue work is a separate step (the
enqueuer), so this transaction never touches a queue table.

`release_deferred` is the derive call's transaction: it makes `deferred` records
`pending`, under the same fence.
"""

import datetime
import hashlib
import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from logging import getLogger
from typing import Any, Literal, NamedTuple, cast

from sqlalchemy import (
    ColumnElement,
    and_,
    delete,
    func,
    literal,
    or_,
    select,
    tuple_,
    update,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from src import models, schemas
from src.cache.client import safe_cache_delete
from src.crud.ingest_dry_run import (
    DryRun,
    SourceKey,
    end_dry_run,
    read_dry_run,
    workspace_sources,
)
from src.crud.ingest_estimate import session_in, source_sessions
from src.crud.ingest_fence import take_session_fences, take_workspace_fence
from src.crud.ingest_hold import holds_new_accounts
from src.crud.ingest_refresh import mark_refresh_due
from src.crud.message import add_pending_embeddings, insert_messages_locked
from src.crud.peer import peer_cache_key, reject_scope_observed
from src.crud.session import session_cache_key, upsert_session_peers
from src.exceptions import (
    ConflictException,
    ObserverException,
    ResourceNotFoundException,
    ValidationException,
)
from src.organizer.identity import email_digest
from src.schemas.api import IngestRejectionReason
from src.telemetry.events import PeerCreatedEvent, SessionCreatedEvent, emit

logger = getLogger(__name__)

# Suffix lengths, in hex characters, for generated session and peer names. The
# longer one is used when the shorter name already belongs to a resource that
# this binding didn't create.
_SHORT_SUFFIX = 10
_LONG_SUFFIX = 16
_SLUG_MAX = 48
_SLUG_INVALID = re.compile(r"[^a-z0-9_-]+")
_NAME_PATTERN = re.compile(schemas.RESOURCE_NAME_PATTERN)
# Record outcomes that change what a refresh of the suggestions would read.
_CHANGES = frozenset({"created", "updated", "deleted"})

IdentityKind = Literal["source_id", "content_hash"]
# Whether an account's records are written (`admitted`), wait for review
# (`held`), or are never written (`discarded`).
Admission = Literal["admitted", "held", "discarded"]
_Identity = tuple[str, str, str, str]  # (source, source_instance, kind, identity)


# ---------------------------------------------------------------------------
# Pure mapping
# ---------------------------------------------------------------------------


def slug(text: str | None, fallback: str) -> str:
    """Lowercase, runs outside [a-z0-9_-] collapsed to '-', trimmed, capped."""
    value = _SLUG_INVALID.sub("-", (text or "").lower()).strip("-")
    value = value[:_SLUG_MAX].strip("-")
    return value or fallback


def content_sha256(content: str) -> str:
    return hashlib.sha256(content.encode()).hexdigest()


def _digest(*parts: str) -> str:
    # Length-prefix each part so no two different part lists hash the same input.
    joined = "".join(f"{len(part)}:{part}" for part in parts)
    return hashlib.sha256(joined.encode()).hexdigest()


def record_identity(record: schemas.IngestRecordCreate) -> tuple[IdentityKind, str]:
    """The record's dedup identity: its `source_id`, or a hash of its content."""
    if record.source_id is not None:
        return "source_id", record.source_id
    author = record.author
    return "content_hash", _digest(
        record.source,
        record.source_instance,
        record.container.id if record.container else "",
        # The same instant hashes the same whatever offset the source wrote.
        _comparable(record.created_at).astimezone(datetime.UTC).isoformat(),
        (author.id or author.name) if author else "",
        record.content,
    )


@dataclass(frozen=True, order=True)
class BindingKey:
    """An external identity that a binding maps to a session or peer name.

    `kind` is typed (container, standalone, external_id, provisional_name,
    source_peer), so an external value can never collide with a synthetic one.
    """

    source: str
    source_instance: str
    kind: str
    value: str
    # The display name the generated name is built from; not part of identity.
    first_name: str = field(default="", compare=False)

    def name(self, suffix: int) -> str:
        digest = _digest(self.source, self.source_instance, self.kind, self.value)
        return f"{slug(self.first_name, self.source)}-{digest[:suffix]}"

    def candidates(self) -> list[str]:
        return [self.name(_SHORT_SUFFIX), self.name(_LONG_SUFFIX)]


def session_key_for(
    record: schemas.IngestRecordCreate, identity: tuple[IdentityKind, str]
) -> BindingKey | str:
    """A record's session: an explicit name, or the binding key to map."""
    if record.session_id is not None:
        return record.session_id
    if record.container is not None:
        return BindingKey(
            record.source,
            record.source_instance,
            "container",
            record.container.id,
            record.container.name or record.container.id,
        )
    return BindingKey(
        record.source,
        record.source_instance,
        "standalone",
        f"{identity[0]}:{identity[1]}",
        record.source,
    )


def peer_key_for(
    record: schemas.IngestRecordCreate, person: schemas.IngestParticipant
) -> BindingKey:
    if person.id is not None:
        return BindingKey(
            record.source, record.source_instance, "external_id", person.id, person.name
        )
    # No ID: provisional, scoped to the container so the same name in two places
    # is never merged. The container ID is length-prefixed, so no container and
    # name pair can spell another pair's key.
    container = (
        f"container:{len(record.container.id)}:{record.container.id}"
        if record.container
        else "standalone"
    )
    return BindingKey(
        record.source,
        record.source_instance,
        "provisional_name",
        f"{container}:{person.name.casefold()}",
        person.name,
    )


def author_key_for(record: schemas.IngestRecordCreate) -> BindingKey | str:
    """A record's author: an explicit peer name, or the binding key to map."""
    if record.peer_id is not None:
        return record.peer_id
    if record.author is not None:
        return peer_key_for(record, record.author)
    return BindingKey(
        record.source,
        record.source_instance,
        "source_peer",
        "",
        f"{record.source}-source",
    )


def _comparable(value: datetime.datetime | None) -> datetime.datetime:
    # A null revision is the original, older than every timestamp.
    if value is None:
        return datetime.datetime.min.replace(tzinfo=datetime.UTC)
    if value.tzinfo is None:
        return value.replace(tzinfo=datetime.UTC)
    return value


Change = Literal["edit", "bump"]


def classify(
    stored_revised_at: datetime.datetime | None,
    stored_sha256: str | None,
    incoming_revised_at: datetime.datetime | None,
    incoming_sha256: str,
) -> IngestRejectionReason | Change | None:
    """Classify a record against one already stored with the same identity.

    Returns why it is rejected; `edit` (a newer revision with other content) or
    `bump` (a newer revision with the same content), which change the stored
    record; or None when it is a duplicate.
    """
    stored = _comparable(stored_revised_at)
    incoming = _comparable(incoming_revised_at)
    if incoming < stored:
        return "stale_revision"
    if incoming > stored:
        return "bump" if incoming_sha256 == stored_sha256 else "edit"
    if incoming_sha256 == stored_sha256:
        return None
    return "content_conflict"


# ---------------------------------------------------------------------------
# The batch
# ---------------------------------------------------------------------------


@dataclass
class _Record:
    index: int
    record: schemas.IngestRecordCreate
    identity_kind: IdentityKind
    identity: str
    sha256: str
    session_key: BindingKey | str
    author_key: BindingKey | str
    participant_keys: list[BindingKey]
    # The keys of the people the source marks as bots.
    bot_keys: frozenset[BindingKey] = frozenset()
    session_name: str = ""
    author_name: str = ""
    record_id: str = ""

    @property
    def identity_tuple(self) -> _Identity:
        return (
            self.record.source,
            self.record.source_instance,
            self.identity_kind,
            self.identity,
        )

    def peer_keys(self) -> list[BindingKey | str]:
        return [self.author_key, *self.participant_keys]


@dataclass
class _Delete:
    index: int
    record: schemas.IngestRecordDelete

    @property
    def identity_tuple(self) -> _Identity:
        r = self.record
        return (r.source, r.source_instance, "source_id", r.source_id)


_Item = _Record | _Delete


def _rank(item: _Item) -> tuple[datetime.datetime, int]:
    """Newest first: the later revision, and at the same revision a delete.

    A delete without a time (a source that doesn't say when) is the newest.
    """
    if isinstance(item, _Delete):
        if item.record.revised_at is None:
            return (datetime.datetime.max.replace(tzinfo=datetime.UTC), 1)
        return (_comparable(item.record.revised_at), 1)
    return (_comparable(item.record.revised_at), 0)


@dataclass
class IngestResult:
    """The per-record outcomes, plus what the caller does after commit."""

    results: list[schemas.IngestRecordResult]
    # Message public ids and token totals created, per session.
    created_messages: dict[str, list[str]] = field(default_factory=dict)
    created_token_counts: dict[str, int] = field(default_factory=dict)
    created_sessions: list[str] = field(default_factory=list)
    created_peers: list[str] = field(default_factory=list)
    # Authors of the created messages, whose pending dreams are cancelled.
    authors: set[str] = field(default_factory=set)
    # What the batch's `derive` resolved to under the fence: `auto` is `later`
    # while any of the batch's sources is in its dry run and `now` after.
    derive: Literal["now", "later"] = "later"


class IngestRaced(Exception):
    """A concurrent change won a race this batch can't finish under; retry it whole.

    Either a concurrent batch bound one of this batch's sources first, or a record
    stored before the fence was deleted before the batch held it (a reset, or the
    workspace deleted and created again), so its session isn't fenced.
    """


class _Refused(Exception):
    """A record, a peer or a session group can't be written, with the reason."""

    reason: IngestRejectionReason

    def __init__(self, reason: IngestRejectionReason):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class _StoredRecord:
    id: str
    revised_at: datetime.datetime | None
    content_sha256: str | None
    derivation: str
    message_public_id: str | None
    session_name: str | None
    peer_name: str | None

    @property
    def tombstone(self) -> bool:
        return self.derivation == "deleted"


def _prepare(batch: schemas.IngestBatch) -> list[_Item]:
    # One binding key per external identity across the batch: the first record
    # that names it supplies the display name, so a rename inside one batch still
    # maps every record to the same session or peer.
    canonical: dict[BindingKey, BindingKey] = {}

    def first_seen(key: BindingKey) -> BindingKey:
        return canonical.setdefault(key, key)

    def first_seen_any(key: BindingKey | str) -> BindingKey | str:
        return first_seen(key) if isinstance(key, BindingKey) else key

    prepared: list[_Item] = []
    for index, record in enumerate(batch.records):
        if isinstance(record, schemas.IngestRecordDelete):
            prepared.append(_Delete(index=index, record=record))
            continue
        identity_kind, identity = record_identity(record)
        author_key = first_seen_any(author_key_for(record))
        participant_keys = [
            first_seen(peer_key_for(record, p)) for p in record.participants
        ]
        bot_keys = {
            key
            for key, person in zip(participant_keys, record.participants, strict=True)
            if person.bot
        }
        # An explicit peer_id replaces the author, flag and all.
        if record.author and record.author.bot and isinstance(author_key, BindingKey):
            bot_keys.add(author_key)
        prepared.append(
            _Record(
                index=index,
                record=record,
                identity_kind=identity_kind,
                identity=identity,
                sha256=content_sha256(record.content),
                session_key=first_seen_any(
                    session_key_for(record, (identity_kind, identity))
                ),
                author_key=author_key,
                participant_keys=participant_keys,
                bot_keys=frozenset(bot_keys),
            )
        )
    return prepared


def _rejected(index: int, reason: IngestRejectionReason) -> schemas.IngestRecordResult:
    return schemas.IngestRecordResult(index=index, outcome="rejected", reason=reason)


def _reject_all(
    results: dict[int, schemas.IngestRecordResult],
    records: Sequence[_Record],
    reason: IngestRejectionReason,
) -> None:
    # A record that already has an outcome (a concurrent duplicate) keeps it.
    for r in records:
        results.setdefault(r.index, _rejected(r.index, reason))


def _unique_items(
    prepared: Sequence[_Item],
) -> tuple[list[_Item], list[tuple[_Item, _Item]], list[_Item]]:
    """One identity, once per batch: the newest occurrence (the later revision,
    and at the same revision a delete) is processed. An occurrence just as new
    is a repeat, classified once the first has an outcome; an older one was
    superseded inside the batch. Returns (unique, repeats, superseded)."""
    by_identity: dict[_Identity, list[_Item]] = {}
    for item in prepared:
        by_identity.setdefault(item.identity_tuple, []).append(item)
    unique: list[_Item] = []
    repeats: list[tuple[_Item, _Item]] = []
    superseded: list[_Item] = []
    for items in by_identity.values():
        newest = max(_rank(i) for i in items)
        first = next(i for i in items if _rank(i) == newest)
        unique.append(first)
        for item in items:
            if item is first:
                continue
            if _rank(item) == newest:
                repeats.append((item, first))
            else:
                superseded.append(item)
    unique.sort(key=lambda i: i.index)
    return unique, repeats, superseded


def batch_sources(batch: schemas.IngestBatch) -> frozenset[SourceKey]:
    """The source instances of a batch's records to store (not its deletes)."""
    return frozenset(
        (record.source, record.source_instance)
        for record in batch.records
        if isinstance(record, schemas.IngestRecordCreate)
    )


async def in_dry_run_now(
    db: AsyncSession, workspace_name: str, sources: frozenset[SourceKey]
) -> frozenset[SourceKey]:
    """Which of `sources` are still in their dry run, read without a lock."""
    state = await read_dry_run(db, workspace_name)
    if state is None:
        return frozenset()
    return frozenset(key for key in sources if state.on(*key))


UNWRITTEN_INITIAL_BATCHES = "ingest_unwritten_initial_batches"
"""The workspace `internal_metadata` key naming batches that ended dry runs and
then failed to write: each entry is a batch's fingerprint and the sources it
was the initial import of (`_unwritten_entry`), whose accounts its retry still
doesn't hold. A bare fingerprint names every source of its batch."""
_KEPT_UNWRITTEN_BATCHES = 20


def _source_digest(source: SourceKey) -> str:
    return hashlib.sha256("\x1f".join(source).encode()).hexdigest()[:16]


def _unwritten_entry(fingerprint: str, sources: Iterable[SourceKey]) -> str:
    """One entry per batch, so the oldest batches are let go whole."""
    return f"{fingerprint}:{'.'.join(sorted(_source_digest(s) for s in sources))}"


def batch_fingerprint(batch: schemas.IngestBatch) -> str:
    """A batch's records as sent, hashed: a client's retry has the same one."""
    payload = json.dumps(
        [record.model_dump(mode="json") for record in batch.records],
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


async def remember_unwritten_initial_batch(
    db: AsyncSession,
    workspace_name: str,
    fingerprint: str,
    sources: Iterable[SourceKey],
) -> None:
    """Note a batch that may have ended `sources`' dry runs and failed; commits.

    A batch that derives now ends its sources' dry runs in a transaction of
    its own before it writes, so a failed write leaves them ended with nothing
    of the batch stored, and its retry would arrive after them, its accounts
    held as new ones. A retry of a noted batch still counts as the initial
    import of the sources noted with it, and only of those: a source whose dry
    run had ended before the batch still holds its new accounts. Only an auto
    workspace is noted, and only the latest few entries are kept; a stale one
    matches nothing but that same batch, which after a successful retry is all
    duplicates.
    """
    entry = _unwritten_entry(fingerprint, sources)
    workspace = models.Workspace
    row = (
        await db.execute(
            select(workspace.id, workspace.internal_metadata)
            .where(
                workspace.tenant_id == models.scoped_tenant_id(),
                workspace.name == workspace_name,
                workspace.auto_enabled_at.is_not(None),
            )
            .with_for_update()
        )
    ).one_or_none()
    if row is None:
        await db.commit()
        return
    metadata: dict[str, Any] = row.internal_metadata or {}
    noted = cast(list[Any], metadata.get(UNWRITTEN_INITIAL_BATCHES) or [])
    kept: list[str] = [
        f
        for f in noted
        if isinstance(f, str)
        and f != fingerprint
        and not f.startswith(f"{fingerprint}:")
    ]
    kept = [*kept, entry][-_KEPT_UNWRITTEN_BATCHES:]
    await db.execute(
        update(workspace)
        .where(workspace.tenant_id == models.scoped_tenant_id(), workspace.id == row.id)
        .values(
            internal_metadata=func.jsonb_set(
                func.coalesce(workspace.internal_metadata, literal({}, JSONB)),
                [UNWRITTEN_INITIAL_BATCHES],
                literal(kept, JSONB),
            )
        )
        .execution_options(synchronize_session=False)
    )
    await db.commit()


async def _unwritten_sources(
    db: AsyncSession,
    workspace_name: str,
    batch: schemas.IngestBatch,
    sources: frozenset[SourceKey],
) -> frozenset[SourceKey]:
    """Of `sources`, those a failed earlier attempt of this batch was the
    initial import of (`remember_unwritten_initial_batch`)."""
    noted = await db.scalar(
        select(models.Workspace.internal_metadata[UNWRITTEN_INITIAL_BATCHES]).where(
            models.Workspace.tenant_id == models.scoped_tenant_id(),
            models.Workspace.name == workspace_name,
        )
    )
    if not isinstance(noted, list):
        return frozenset()
    fingerprint = batch_fingerprint(batch)
    if fingerprint in noted:
        return sources
    digests: set[str] = set()
    for entry in cast(list[Any], noted):
        if isinstance(entry, str) and entry.startswith(f"{fingerprint}:"):
            digests.update(entry.split(":", 1)[1].split("."))
    return frozenset(s for s in sources if _source_digest(s) in digests)


async def ingest_batch(
    db: AsyncSession,
    workspace_name: str,
    batch: schemas.IngestBatch,
    *,
    began_in_dry_run: frozenset[SourceKey] | None = None,
) -> IngestResult:
    """Run the ingest write transaction for one batch and commit it.

    `began_in_dry_run` is which of the batch's sources were in their dry run
    when the request began, read once before its first attempt: a batch that
    derives now ends those, and is their initial import, whose accounts aren't
    held; a retry after the first attempt ended them must still know it.
    Unset, it's read here.

    Raises:
        ValidationException: An explicit `peer_id` is a scope, is a reserved scope
            name that doesn't exist, or doesn't exist and isn't a valid new name.
        ResourceNotFoundException: The workspace doesn't exist.
        ConflictException: The workspace isn't an auto workspace.
        DBAPIError: A deadlock, serialization failure or lock timeout.
        IngestRaced: A concurrent batch bound one of this batch's sources first,
            or a record stored before the fence was deleted before it was held.
            For these two, nothing was committed and the caller retries the whole
            batch, which is safe because records dedup on their identity.
    """
    # Deriving now ends the dry run of the batch's sources, in a transaction of
    # its own before this one. A batch of deletes alone has nothing to derive.
    creates = batch_sources(batch)
    wants_now = batch.derive == "now" and bool(creates)
    tenant_id = models.scoped_tenant_id()
    prepared = _prepare(batch)
    upserts = [r for r in prepared if isinstance(r, _Record)]
    # Checked first so a bad explicit peer is refused before anything else, and
    # again under the fence below. It also runs before the dry run ends, so a
    # refused batch leaves the dry run alone.
    await _validate_explicit_peers(db, tenant_id, workspace_name, upserts)
    # The dry run ends only for a batch that will store or change a record: one
    # made only of duplicates and refusals derives nothing and leaves it alone.
    # This read takes no lock; the same read under the fence below decides.
    unique, repeats, superseded = _unique_items(prepared)
    pre_fence = await _classify_stored(db, tenant_id, workspace_name, unique, {}, {})
    derives_now = wants_now and bool(pre_fence.remaining or pre_fence.changes)
    # The sources whose dry run this batch ends: their accounts are the initial
    # import, so none is held. Two batches ending one at once both count as its
    # initial import.
    if began_in_dry_run is None:
        began_in_dry_run = await in_dry_run_now(db, workspace_name, creates)
    ending: frozenset[SourceKey] = frozenset()
    if derives_now:
        ending = began_in_dry_run
        if began_in_dry_run != creates:
            ending |= await _unwritten_sources(
                db, workspace_name, batch, creates - began_in_dry_run
            )
        await end_dry_run(db, workspace_name, creates)
    results: dict[int, schemas.IngestRecordResult] = {}
    outcome = IngestResult(results=[])
    # The stored row each identity was classified against, so a repeat inside the
    # batch is classified against that row too.
    basis: dict[_Identity, _StoredRecord] = {}

    # One identity, once per batch: the newest occurrence (the later revision,
    # and at the same revision a delete) is processed. An occurrence just as new
    # is a repeat, classified once the first has an outcome; an older one was
    # superseded inside the batch.
    for item in superseded:
        results[item.index] = _rejected(item.index, "superseded")

    # Records already stored are classified and take no further part. This read,
    # before the fence and without locks, only narrows which sessions to fence
    # and says whether the batch may change stored records; its outcomes are
    # discarded.
    narrowed = await _classify_stored(db, tenant_id, workspace_name, unique, {}, {})
    # A batch that may change stored records holds the workspace fence
    # exclusive, from the start: no other batch, derive call or deletion runs
    # beside it, so the end of the dry run can't pass it either.
    exclusive = bool(narrowed.changes or narrowed.deletes)

    # The fence, before any row lock: the workspace, then every session this
    # batch writes.
    await take_workspace_fence(
        db, workspace_name, mode="exclusive" if exclusive else "shared"
    )
    session_names = await _fence_sessions(
        db, tenant_id, workspace_name, narrowed.remaining
    )

    # Re-read under the fence: a workspace deleted while we waited is gone now.
    workspace = (
        await db.execute(
            select(
                models.Workspace.id,
                models.Workspace.auto_enabled_at,
                models.Workspace.configuration,
            ).where(
                models.Workspace.tenant_id == tenant_id,
                models.Workspace.name == workspace_name,
            )
        )
    ).one_or_none()
    if workspace is None:
        raise ResourceNotFoundException(f"Workspace {workspace_name} not found")
    if workspace.auto_enabled_at is None:
        raise ConflictException(
            f"Workspace {workspace_name} isn't an auto workspace. Ingest writes"
            + " only to auto workspaces: create one with auto: true."
        )
    dry_run = await read_dry_run(db, workspace_name)
    if dry_run is None:
        raise ResourceNotFoundException(f"Workspace {workspace_name} not found")
    # Whether any of the batch's sources is still in its dry run.
    in_dry_run = any(dry_run.on(*key) for key in creates)
    if derives_now and in_dry_run:
        # The dry runs were ended above; a workspace deleted and created again
        # since is in new ones, which the retry ends too.
        raise IngestRaced
    # `auto` derives once every source of the batch is past its dry run.
    outcome.derive = (
        "later"
        if batch.derive == "later" or (batch.derive == "auto" and in_dry_run)
        else "now"
    )
    # Accounts first seen after their source's dry run are held. Not in the
    # batch that ends it: those are the initial import, as the dry run's
    # accounts are.
    holds = holds_new_accounts(workspace.configuration)

    def hold_for(key: BindingKey | str) -> bool:
        if not holds or not isinstance(key, BindingKey):
            return False
        source = (key.source, key.source_instance)
        return not dry_run.on(*source) and source not in ending

    # Explicit peers again, against the workspace held under the fence: the one
    # checked above may since have been deleted and created again.
    await _validate_explicit_peers(db, tenant_id, workspace_name, upserts)

    # Every outcome comes from rows read under the fence. A record stored before
    # it may be gone now: a reset, or the workspace deleted and created again,
    # took the exclusive fence first and deleted it. Its session isn't fenced, so
    # the batch starts over, and the next attempt fences it. A change to a stored
    # record found only now, under the shared fence, starts over too: the next
    # attempt reads it before the fence and takes it exclusive.
    classified = await _classify_stored(
        db, tenant_id, workspace_name, unique, results, basis
    )
    remaining = classified.remaining
    if any(r.session_key not in session_names for r in remaining):
        raise IngestRaced
    if (classified.changes or classified.deletes) and not exclusive:
        raise IngestRaced
    if (
        wants_now
        and not derives_now
        and in_dry_run
        and (classified.remaining or classified.changes)
    ):
        # A concurrent batch stored or changed something since the read that
        # left the dry run alone: start over, and this attempt ends it.
        raise IngestRaced
    await _apply_changes(
        db,
        tenant_id,
        workspace_name,
        classified,
        dry_run=dry_run,
        results=results,
    )

    groups: dict[str, list[_Record]] = {}
    for r in remaining:
        r.session_name = session_names[r.session_key]
        groups.setdefault(r.session_name, []).append(r)

    newest_names = _newest_display_names(remaining)
    parents = _first_parents(remaining)

    # 1. Sessions and their bindings, in sorted order, each in a savepoint. Sessions
    # come before peers, as on the message route, so the two can't cycle on a new
    # session and a new peer.
    created_here: dict[str, _CreatedSession] = {}
    for session_name in sorted(groups):
        group = groups[session_name]
        keys = list(
            dict.fromkeys(
                r.session_key for r in group if isinstance(r.session_key, BindingKey)
            )
        )
        await db.flush()
        savepoint = await db.begin_nested()
        try:
            created = await _ensure_session(
                db, tenant_id, workspace_name, session_name, keys
            )
            if created.untrusted:
                group = await _drop_untrusted(db, tenant_id, created, group, results)
                groups[session_name] = group
            for key, binding_id in created.bound.items():
                if key in newest_names:
                    await _note_display_name(
                        db,
                        models.IngestSessionBinding,
                        tenant_id,
                        binding_id,
                        newest_names[key],
                    )
                if key in parents:
                    await _note_parent(db, tenant_id, binding_id, parents[key])
            created_here[session_name] = created
        except _Refused as refused:
            await savepoint.rollback()
            _reject_all(results, group, refused.reason)
            del groups[session_name]
            continue
        await savepoint.commit()

    # 2. Every peer the remaining records name, in one sorted order. A peer that
    # can't be used rejects the records that name it.
    peer_names: dict[BindingKey | str, str | _Refused] = {}
    peer_bindings: dict[BindingKey, str] = {}
    admissions: dict[BindingKey | str, Admission] = {}
    bots = {k for group in groups.values() for r in group for k in r.bot_keys}
    for key in sorted(
        {k for group in groups.values() for r in group for k in r.peer_keys()},
        key=_peer_sort_key,
    ):
        try:
            peer = await _ensure_peer(
                db,
                tenant_id,
                workspace_name,
                key,
                outcome,
                bot=key in bots,
                hold=hold_for(key),
            )
        except _Refused as refused:
            peer_names[key] = refused
            continue
        peer_names[key], binding_id = peer.name, peer.binding_id
        admissions[key] = peer.admission
        if isinstance(key, BindingKey) and binding_id is not None:
            peer_bindings[key] = binding_id
            if key in newest_names:
                await _note_display_name(
                    db,
                    models.IngestPeerBinding,
                    tenant_id,
                    binding_id,
                    newest_names[key],
                )

    # 3. Per session, in sorted order and in a savepoint: claim the records and add
    # memberships. A session that ends up with no records is undone.
    accepted: dict[str, list[_Record]] = {}
    for session_name in sorted(groups):
        group: list[_Record] = []
        for r in groups[session_name]:
            refusal = next(
                (
                    n
                    for n in (peer_names[k] for k in r.peer_keys())
                    if isinstance(n, _Refused)
                ),
                None,
            )
            if refusal is not None:
                results[r.index] = _rejected(r.index, refusal.reason)
                continue
            author = peer_names[r.author_key]
            if not isinstance(author, str):
                raise AssertionError("a record's author has no peer name")
            r.author_name = author
            group.append(r)
        await db.flush()
        savepoint = await db.begin_nested()
        try:
            live = await _write_group(
                db,
                tenant_id,
                workspace_name,
                session_name,
                group,
                peer_names,
                peer_bindings,
                admissions,
                results,
                basis,
                derivation_later=outcome.derive == "later",
            )
        except _Refused as refused:
            await savepoint.rollback()
            _reject_all(results, group, refused.reason)
            live = []
        else:
            await savepoint.commit()
        created = created_here[session_name]
        if live:
            accepted[session_name] = live
            if created.session:
                outcome.created_sessions.append(session_name)
        else:
            await _undo_session(db, tenant_id, workspace_name, session_name, created)

    # 4. Messages, under each session's sequence lock, in sorted session order.
    derivation: Literal["pending", "deferred"] = (
        "deferred" if outcome.derive == "later" else "pending"
    )
    for session_name in sorted(accepted):
        written: list[_Record] = []
        for r in accepted[session_name]:
            admission = admissions[r.author_key]
            if admission == "admitted":
                written.append(r)
                continue
            # Held or discarded: claimed with no message (`_write_group`).
            results[r.index] = schemas.IngestRecordResult(
                index=r.index,
                outcome="created",
                record_id=r.record_id,
                session_id=session_name,
                peer_id=r.author_name,
                derivation=admission,
            )
        if not written:
            continue
        written.sort(key=lambda r: (_comparable(r.record.created_at), r.identity))
        created = await insert_messages_locked(
            db,
            [
                schemas.MessageCreate.model_validate(
                    {
                        "content": r.record.content,
                        "peer_id": r.author_name,
                        "metadata": r.record.metadata,
                        "configuration": r.record.configuration,
                        "created_at": r.record.created_at,
                    }
                )
                for r in written
            ],
            workspace_name,
            session_name,
            # A deferred record is embedded when it's released, so an edit
            # during the dry run never races its embedding.
            embed=outcome.derive == "now",
        )
        await db.flush()
        for r, message in zip(written, created, strict=True):
            await db.execute(
                update(models.IngestRecord)
                .where(
                    models.IngestRecord.tenant_id == tenant_id,
                    models.IngestRecord.id == r.record_id,
                )
                .values(message_public_id=message.public_id, derivation=derivation)
            )
            results[r.index] = schemas.IngestRecordResult(
                index=r.index,
                outcome="created",
                record_id=r.record_id,
                message_id=message.public_id,
                session_id=session_name,
                peer_id=r.author_name,
                derivation=derivation,
            )
            outcome.authors.add(r.author_name)
        outcome.created_messages[session_name] = [m.public_id for m in created]
        outcome.created_token_counts[session_name] = sum(m.token_count for m in created)

    # Last before the commit: the workspace row is locked only from here on.
    if any(r.outcome in _CHANGES for r in results.values()):
        await mark_refresh_due(db, tenant_id, workspace_name)
    await db.commit()

    for r, first in repeats:
        results[r.index] = _classified_repeat(r, first, results[first.index])
    outcome.results = [results[i] for i in range(len(prepared))]
    return outcome


async def _validate_explicit_peers(
    db: AsyncSession, tenant_id: str, workspace_name: str, records: Sequence[_Record]
) -> None:
    """Refuse the whole request over an explicit `peer_id` ingest can't use.

    As on the message route: a scope can't author, and a reserved scope name that
    doesn't exist yet can't be created (it may become a scope later). A peer that
    merely has a reserved-looking name and isn't a scope works as usual.
    """
    names = sorted({r.author_key for r in records if isinstance(r.author_key, str)})
    if not names:
        return
    await reject_scope_observed(
        db, workspace_name, names, action="Scope peers can't author ingested records."
    )
    rows = (
        await db.execute(
            select(models.Peer.name, models.Peer.internal_metadata).where(
                models.Peer.tenant_id == tenant_id,
                models.Peer.workspace_name == workspace_name,
                models.Peer.name.in_(names),
            )
        )
    ).all()
    existing = {name for name, _ in rows}
    merged = sorted(name for name, metadata in rows if merged_into(metadata))
    if merged:
        raise ConflictException(
            f"Peer(s) {merged} were linked into another person; send their records"
            + " to that person's peer_id instead."
        )
    invalid = [n for n in names if n not in existing and not _NAME_PATTERN.fullmatch(n)]
    if invalid:
        raise ValidationException(
            f"Peer id(s) {invalid} don't exist and can't be created: a new peer id"
            + " may contain only letters, digits, '-' and '_'."
        )


@dataclass
class _Classified:
    # Upserts not stored yet: the create path writes them.
    remaining: list[_Record] = field(default_factory=list)
    # Upserts that change a stored record: a newer revision.
    changes: list[tuple[_Record, _StoredRecord, Change]] = field(default_factory=list)
    # Deletes to apply: of a stored record, or (None) of one never seen.
    deletes: list[tuple[_Delete, _StoredRecord | None]] = field(default_factory=list)


async def _classify_stored(
    db: AsyncSession,
    tenant_id: str,
    workspace_name: str,
    items: Sequence[_Item],
    results: dict[int, schemas.IngestRecordResult],
    basis: dict[_Identity, _StoredRecord],
) -> _Classified:
    """Classify each item against what's stored; sort out what still needs writing.

    Outcomes that change nothing (duplicates, rejections) go into `results`.
    """
    stored = await _stored_records(db, tenant_id, workspace_name, items)
    classified = _Classified()
    for item in items:
        row = stored.get(item.identity_tuple)
        if row is not None:
            basis[item.identity_tuple] = row
        if isinstance(item, _Delete):
            if row is not None and row.tombstone:
                results[item.index] = _duplicate(item.index, row)
            elif (
                row is not None
                and item.record.revised_at is not None
                and _comparable(item.record.revised_at) < _comparable(row.revised_at)
            ):
                # The source changed the record after this delete: it stands.
                results[item.index] = _rejected(item.index, "stale_revision")
            else:
                classified.deletes.append((item, row))
            continue
        if row is None:
            classified.remaining.append(item)
            continue
        if row.tombstone:
            results[item.index] = _rejected(item.index, "deleted")
            continue
        reason = classify(
            row.revised_at, row.content_sha256, item.record.revised_at, item.sha256
        )
        if reason in ("edit", "bump"):
            classified.changes.append((item, row, reason))
        elif reason is None:
            results[item.index] = _duplicate(item.index, row)
        else:
            results[item.index] = _rejected(item.index, reason)
    return classified


async def _apply_changes(
    db: AsyncSession,
    tenant_id: str,
    workspace_name: str,
    classified: _Classified,
    *,
    dry_run: DryRun,
    results: dict[int, schemas.IngestRecordResult],
) -> None:
    """Apply edits, newer revisions and deletes, under the exclusive workspace fence.

    A newer revision with the same content only moves `revised_at` forward. An
    edit or a delete changes a record only during its source's dry run, and
    only while its message has never been embedded and its session is active; otherwise
    it's refused and nothing changes. An edit replaces the text, metadata and
    revision; who wrote it, who took part and where keep their first values.
    A held record has no message yet, so it takes edits and deletes at any time
    while its session is active, and a discarded one keeps nothing to change.
    """
    record = models.IngestRecord
    message = models.Message
    rows = [row for _, row, _ in classified.changes] + [
        row for _, row in classified.deletes if row is not None
    ]
    live_ids = [row.message_public_id for row in rows if row.message_public_id]
    embedded = set(
        (
            await db.scalars(
                select(models.MessageEmbedding.message_id)
                .where(
                    models.MessageEmbedding.tenant_id == tenant_id,
                    models.MessageEmbedding.message_id.in_(live_ids),
                )
                .distinct()
            )
        ).all()
        if live_ids
        else ()
    )
    session_names = sorted({row.session_name for row in rows if row.session_name})
    active = set(
        (
            await db.scalars(
                select(models.Session.name).where(
                    models.Session.tenant_id == tenant_id,
                    models.Session.workspace_name == workspace_name,
                    models.Session.name.in_(session_names),
                    models.Session.is_active.is_(True),
                )
            )
        ).all()
        if session_names
        else ()
    )
    # Sessions where a record has been released for derivation: a session can
    # hold records of several sources (explicit `session_id`s), and the deriver
    # reads a session's earlier messages as context, so a record still waiting
    # there may already have been read.
    started = set(
        (
            await db.scalars(
                select(record.session_name)
                .where(
                    record.tenant_id == tenant_id,
                    record.workspace_name == workspace_name,
                    record.session_name.in_(session_names),
                    record.derivation.in_(("pending", "queued")),
                )
                .distinct()
            )
        ).all()
        if session_names
        else ()
    )

    def refusal(
        row: _StoredRecord, source: str, source_instance: str
    ) -> IngestRejectionReason | None:
        if row.derivation == "discarded":
            return None
        if row.derivation == "held":
            return None if row.session_name in active else "session_inactive"
        if not dry_run.on(source, source_instance) or row.derivation != "deferred":
            return "edited_after_derivation"
        if row.session_name in started:
            return "edited_after_derivation"
        if row.message_public_id is None or row.message_public_id in embedded:
            return "edited_after_derivation"
        if row.session_name not in active:
            return "session_inactive"
        return None

    for r, row, change in sorted(classified.changes, key=lambda c: c[1].id):
        if change == "bump":
            await db.execute(
                update(record)
                .where(record.tenant_id == tenant_id, record.id == row.id)
                .values(revised_at=r.record.revised_at)
                .execution_options(synchronize_session=False)
            )
            results[r.index] = _duplicate(r.index, row)
            continue
        if (
            reason := refusal(row, r.record.source, r.record.source_instance)
        ) is not None:
            results[r.index] = _rejected(r.index, reason)
            continue
        held = row.derivation == "held"
        await db.execute(
            update(record)
            .where(record.tenant_id == tenant_id, record.id == row.id)
            .values(
                content_sha256=r.sha256,
                revised_at=r.record.revised_at,
                # The text and metadata, as an edit sets a message's; when and
                # by whom keep their first values.
                **(
                    {
                        "held_message": record.held_message.op("||")(
                            func.jsonb_build_object(
                                "content",
                                r.record.content,
                                "metadata",
                                literal(r.record.metadata or {}, JSONB),
                                "token_count",
                                len(r.record.encoded_content),
                            )
                        )
                    }
                    if held
                    else {}
                ),
            )
            .execution_options(synchronize_session=False)
        )
        if row.derivation in ("held", "discarded"):
            results[r.index] = schemas.IngestRecordResult(
                index=r.index,
                outcome="updated",
                record_id=row.id,
                session_id=row.session_name,
                peer_id=row.peer_name,
                derivation=row.derivation,
            )
            continue
        await db.execute(
            update(message)
            .where(
                message.tenant_id == tenant_id,
                message.public_id == row.message_public_id,
            )
            .values(
                content=r.record.content,
                h_metadata=r.record.metadata or {},
                token_count=len(r.record.encoded_content),
            )
            .execution_options(synchronize_session=False)
        )
        results[r.index] = schemas.IngestRecordResult(
            index=r.index,
            outcome="updated",
            record_id=row.id,
            message_id=row.message_public_id,
            session_id=row.session_name,
            peer_id=row.peer_name,
            derivation="deferred",
        )

    for d, row in sorted(
        classified.deletes, key=lambda c: c[1].id if c[1] is not None else ""
    ):
        unwritten = row is not None and row.derivation in ("held", "discarded")
        if not dry_run.on(d.record.source, d.record.source_instance) and not unwritten:
            results[d.index] = _rejected(d.index, "edited_after_derivation")
            continue
        if row is None:
            tombstone = await db.scalar(
                pg_insert(record)
                .values(
                    workspace_name=workspace_name,
                    source=d.record.source,
                    source_instance=d.record.source_instance,
                    identity_kind="source_id",
                    identity=d.record.source_id,
                    session_name=None,
                    content_sha256=None,
                    revised_at=d.record.revised_at,
                    derivation="deleted",
                )
                .on_conflict_do_nothing(constraint="uq_ingest_records_identity")
                .returning(record.id)
            )
            if tombstone is None:
                # Stored since this batch read it, which the fence rules out.
                raise IngestRaced
            results[d.index] = schemas.IngestRecordResult(
                index=d.index,
                outcome="deleted",
                record_id=tombstone,
                derivation="deleted",
            )
            continue
        if (
            reason := refusal(row, d.record.source, d.record.source_instance)
        ) is not None:
            results[d.index] = _rejected(d.index, reason)
            continue
        await db.execute(
            update(record)
            .where(record.tenant_id == tenant_id, record.id == row.id)
            .values(
                derivation="deleted",
                message_public_id=None,
                held_message=None,
                revised_at=d.record.revised_at or row.revised_at,
                derivation_changed_at=func.statement_timestamp(),
            )
            .execution_options(synchronize_session=False)
        )
        if row.message_public_id is not None:
            await db.execute(
                delete(message).where(
                    message.tenant_id == tenant_id,
                    message.public_id == row.message_public_id,
                )
            )
        results[d.index] = schemas.IngestRecordResult(
            index=d.index,
            outcome="deleted",
            record_id=row.id,
            message_id=row.message_public_id,
            session_id=row.session_name,
            peer_id=row.peer_name,
            derivation="deleted",
        )


async def _fence_sessions(
    db: AsyncSession, tenant_id: str, workspace_name: str, records: Sequence[_Record]
) -> dict[BindingKey | str, str]:
    """Fence every session the records write; return each session key's name.

    A key's session is resolved under the fence, since a binding can change while
    the batch waits for it. Before the fence, read without locks, every name a key
    could resolve to is fenced: its bound name and both candidates. If a name
    resolved under the fence isn't fenced yet, it is fenced and every key is
    resolved again, until nothing changes.

    Fences are only ever taken in sorted order, as every other fence holder
    (another batch, a derive call, a deletion) takes them. A new name that sorts
    after every fence held extends the set in order; one that sorts before raises
    `IngestRaced`, and the retry reads that binding before taking any fence.

    Raises:
        IngestRaced: A concurrent batch bound a key to a name that sorts before a
            fence this batch already holds.
    """
    keys = list(dict.fromkeys(r.session_key for r in records))
    wanted: set[str] = set()
    for key in keys:
        if isinstance(key, str):
            wanted.add(key)
            continue
        wanted.update(key.candidates())
        bound = await _binding(
            db, models.IngestSessionBinding, tenant_id, workspace_name, key
        )
        if bound is not None:
            wanted.add(bound[1])
    fenced: set[str] = set()
    while True:
        await take_session_fences(db, workspace_name, wanted - fenced)
        fenced |= wanted
        names = _separate_collisions(
            {
                key: await _session_name(db, tenant_id, workspace_name, key)
                for key in keys
            }
        )
        unfenced = set(names.values()) - fenced
        if not unfenced:
            return names
        if fenced and min(unfenced) < max(fenced):
            raise IngestRaced
        wanted = unfenced


_BindingModel = type[models.IngestSessionBinding] | type[models.IngestPeerBinding]


# The same display name is stamped again only when this much newer, so a busy
# author's binding isn't rewritten (and row-locked) by every batch. The cost: a
# record carrying an older name, arriving late and less than this much older than
# the newest record seen, can bring the older name back until the next one
# arrives. Display names are only shown, never matched on, so that is accepted.
_RESTAMP_AFTER = datetime.timedelta(days=1)


def _newest_display_names(
    records: Sequence[_Record],
) -> dict[BindingKey, tuple[datetime.datetime, str]]:
    """Per binding key, the display name of the newest record that carried one."""
    newest: dict[BindingKey, tuple[datetime.datetime, str]] = {}

    def see(key: BindingKey | str, name: str | None, at: datetime.datetime) -> None:
        if not isinstance(key, BindingKey) or not name:
            return
        if key not in newest or newest[key][0] < at:
            newest[key] = (at, name)

    for r in records:
        at = _comparable(r.record.created_at)
        if r.record.container is not None:
            see(r.session_key, r.record.container.name, at)
        if r.record.author is not None:
            see(r.author_key, r.record.author.name, at)
        for key, person in zip(r.participant_keys, r.record.participants, strict=True):
            see(key, person.name, at)
    return newest


def _source_context(
    record: schemas.IngestRecordCreate, tenant_id: str, workspace_name: str
) -> dict[str, Any]:
    """A record's container, author and participants as received, emails as digests."""

    def person(p: schemas.IngestParticipant) -> dict[str, Any]:
        return _person_context(p, tenant_id, workspace_name)

    return {
        "container": record.container.model_dump(mode="json")
        if record.container is not None
        else None,
        "author": person(record.author) if record.author is not None else None,
        "participants": [person(p) for p in record.participants],
    }


def _person_context(
    person: schemas.IngestParticipant, tenant_id: str, workspace_name: str
) -> dict[str, Any]:
    """A person as received, keeping only what the source set.

    The bot and linkable flags, handle and aliases appear only when the source set
    them (`linkable` only when false). The
    email never does: only its workspace-scoped digest, which the identity
    suggestions compare.
    """
    unset = {"email"}
    if not person.bot:
        unset.add("bot")
    if person.linkable:
        unset.add("linkable")
    if person.handle is None:
        unset.add("handle")
    if not person.aliases:
        unset.add("aliases")
    context = person.model_dump(mode="json", exclude=unset)
    if person.email is not None:
        context["email_digest"] = email_digest(tenant_id, workspace_name, person.email)
    return context


def _first_parents(records: Sequence[_Record]) -> dict[BindingKey, str]:
    """Per container binding key, the parent ID of its oldest record that sent one."""
    first: dict[BindingKey, tuple[datetime.datetime, str]] = {}
    for r in records:
        container = r.record.container
        if (
            container is None
            or container.parent_id is None
            or not isinstance(r.session_key, BindingKey)
        ):
            continue
        at = _comparable(r.record.created_at)
        if r.session_key not in first or at < first[r.session_key][0]:
            first[r.session_key] = (at, container.parent_id)
    return {key: parent for key, (_, parent) in first.items()}


async def _note_parent(
    db: AsyncSession, tenant_id: str, binding_id: str, parent: str
) -> None:
    """Record a container's parent if its binding has none yet.

    Set once and never overwritten. A row that already has one isn't written,
    so it isn't locked.
    """
    await db.execute(
        update(models.IngestSessionBinding)
        .where(
            models.IngestSessionBinding.tenant_id == tenant_id,
            models.IngestSessionBinding.id == binding_id,
            models.IngestSessionBinding.parent_key_value.is_(None),
        )
        .values(parent_key_value=parent)
    )


async def _note_display_name(
    db: AsyncSession,
    model: _BindingModel,
    tenant_id: str,
    binding_id: str,
    newest: tuple[datetime.datetime, str],
) -> None:
    """Record a binding's display name if it is newer than the one stored.

    A row the predicate doesn't match isn't written, so it isn't locked.
    """
    at, name = newest
    await db.execute(
        update(model)
        .where(
            model.tenant_id == tenant_id,
            model.id == binding_id,
            or_(
                model.display_name_at.is_(None),
                and_(
                    model.display_name_at < at,
                    model.display_name.is_distinct_from(name),
                ),
                model.display_name_at < at - _RESTAMP_AFTER,
            ),
        )
        .values(display_name=name, display_name_at=at)
    )


def _peer_sort_key(key: BindingKey | str) -> tuple[int, str, str, str, str]:
    """Explicit names first, in name order; then binding keys, by identity.

    Explicit names are the ones another route can also create, so they go in
    the name order every multi-peer insert uses (CLAUDE.md). Binding keys are
    ordered by their identity, not the names they generate: a generated name
    contains a display name that isn't part of the identity, so two batches
    could order the same keys differently and invert their binding-row locks.
    No other route can name a generated peer before ingest creates it.
    """
    if isinstance(key, str):
        return (0, key, "", "", "")
    return (1, key.source, key.source_instance, key.kind, key.value)


async def _stored_records(
    db: AsyncSession, tenant_id: str, workspace_name: str, records: Sequence[_Item]
) -> dict[_Identity, _StoredRecord]:
    if not records:
        return {}
    table = models.IngestRecord
    rows = await db.execute(
        select(
            table.source,
            table.source_instance,
            table.identity_kind,
            table.identity,
            table.id,
            table.revised_at,
            table.content_sha256,
            table.derivation,
            table.message_public_id,
            table.session_name,
            # A held or discarded record has no message: its account's person.
            func.coalesce(models.Message.peer_name, models.IngestPeerBinding.peer_name),
        )
        .outerjoin(
            models.Message,
            (models.Message.tenant_id == table.tenant_id)
            & (models.Message.public_id == table.message_public_id),
        )
        .outerjoin(
            models.IngestPeerBinding,
            (models.IngestPeerBinding.tenant_id == table.tenant_id)
            & (models.IngestPeerBinding.id == table.author_binding_id),
        )
        .where(
            table.tenant_id == tenant_id,
            table.workspace_name == workspace_name,
            tuple_(
                table.source, table.source_instance, table.identity_kind, table.identity
            ).in_([r.identity_tuple for r in records]),
        )
    )
    return {
        (row[0], row[1], row[2], row[3]): _StoredRecord(*row[4:]) for row in rows.all()
    }


def _duplicate(index: int, row: _StoredRecord) -> schemas.IngestRecordResult:
    return schemas.IngestRecordResult(
        index=index,
        outcome="duplicate",
        record_id=row.id,
        message_id=row.message_public_id,
        session_id=row.session_name,
        peer_id=row.peer_name,
        derivation=row.derivation,  # pyright: ignore[reportArgumentType]
    )


def _classified(r: _Record, row: _StoredRecord) -> schemas.IngestRecordResult | None:
    """A record against a stored row; None when it would change the row."""
    if row.tombstone:
        return _rejected(r.index, "deleted")
    reason = classify(row.revised_at, row.content_sha256, r.record.revised_at, r.sha256)
    if reason in ("edit", "bump"):
        return None
    if reason is not None:
        return _rejected(r.index, reason)
    return _duplicate(r.index, row)


def _classified_repeat(
    r: _Item,
    first: _Item,
    first_result: schemas.IngestRecordResult,
) -> schemas.IngestRecordResult:
    """A repeat, as new as the first occurrence, against the first's outcome."""
    if first_result.reason is not None:
        return _rejected(r.index, first_result.reason)
    if (
        isinstance(r, _Record)
        and isinstance(first, _Record)
        and r.sha256 != first.sha256
    ):
        return _rejected(r.index, "content_conflict")
    return first_result.model_copy(update={"index": r.index, "outcome": "duplicate"})


# ---------------------------------------------------------------------------
# Bindings, sessions, peers
# ---------------------------------------------------------------------------


def _provenance(binding_id: str, key: BindingKey) -> dict[str, Any]:
    return {
        "ingest": {
            "binding_id": binding_id,
            "source": key.source,
            "source_instance": key.source_instance,
            "key_kind": key.kind,
            "key_value": key.value,
            "provisional": key.kind == "provisional_name",
        }
    }


def merged_into(internal_metadata: dict[str, Any] | None) -> str | None:
    """The person a peer was linked into (`crud.ingest_link`), if any."""
    ingest: Any = (internal_metadata or {}).get("ingest")
    if not isinstance(ingest, dict):
        return None
    value = cast(dict[str, Any], ingest).get("merged_into")
    return value if isinstance(value, str) else None


def _owned_by(internal_metadata: dict[str, Any] | None, binding_id: str) -> bool:
    ingest: Any = (internal_metadata or {}).get("ingest")
    return (
        isinstance(ingest, dict)
        and cast(dict[str, Any], ingest).get("binding_id") == binding_id
    )


class _Bound(NamedTuple):
    """A binding: its id, the name it points at, whether a person confirmed it,
    and (a peer binding) whether its account is held or discarded."""

    id: str
    name: str
    confirmed: bool
    admission: Admission = "admitted"


def _admission(
    held_at: datetime.datetime | None, discarded_at: datetime.datetime | None
) -> Admission:
    if discarded_at is not None:
        return "discarded"
    return "held" if held_at is not None else "admitted"


def _trusted(
    bound: _Bound, target_metadata: dict[str, Any] | None, target_exists: bool
) -> bool:
    """Whether a binding's target is really its own.

    Ingest created it for this binding, or a person pointed the binding at it (a
    confirmed link or move). Anything else is stale.
    """
    return target_exists and (bound.confirmed or _owned_by(target_metadata, bound.id))


async def _binding(
    db: AsyncSession,
    model: _BindingModel,
    tenant_id: str,
    workspace_name: str,
    key: BindingKey,
    *,
    for_update: bool = False,
) -> _Bound | None:
    """The existing binding for a key, or None."""
    name_column = (
        models.IngestSessionBinding.session_name
        if model is models.IngestSessionBinding
        else models.IngestPeerBinding.peer_name
    )
    peer = models.IngestPeerBinding
    statement = select(
        model.id,
        name_column,
        model.confirmed_at,
        *((peer.held_at, peer.discarded_at) if model is peer else ()),
    ).where(
        model.tenant_id == tenant_id,
        model.workspace_name == workspace_name,
        model.source == key.source,
        model.source_instance == key.source_instance,
        model.key_kind == key.kind,
        model.key_value == key.value,
    )
    if for_update:
        statement = statement.with_for_update()
    row = (await db.execute(statement)).one_or_none()
    if row is None:
        return None
    admission = _admission(row[3], row[4]) if model is peer else "admitted"
    return _Bound(row[0], row[1], row[2] is not None, admission)


async def _bind(
    db: AsyncSession,
    model: _BindingModel,
    tenant_id: str,
    workspace_name: str,
    key: BindingKey,
    name: str,
    *,
    held: bool = False,
) -> tuple[_Bound, bool]:
    """The binding for a key, created pointing at `name` if missing, and held
    when `held` (a peer binding only).

    Returns the binding and whether this call created it.
    """
    if model is models.IngestSessionBinding:
        constraint, name_field = "uq_ingest_session_bindings_key", "session_name"
    else:
        constraint, name_field = "uq_ingest_peer_bindings_key", "peer_name"
    inserted = await db.scalar(
        pg_insert(model)
        .values(
            workspace_name=workspace_name,
            source=key.source,
            source_instance=key.source_instance,
            key_kind=key.kind,
            key_value=key.value,
            **{name_field: name},
            **({"held_at": func.statement_timestamp()} if held else {}),
        )
        .on_conflict_do_nothing(constraint=constraint)
        .returning(model.id)
    )
    bound = await _binding(db, model, tenant_id, workspace_name, key)
    if bound is None:
        raise AssertionError("a binding is missing after its upsert")
    return bound, inserted is not None


async def _rebind(
    db: AsyncSession, model: _BindingModel, tenant_id: str, binding_id: str, name: str
) -> None:
    """Point a binding at another name. Ingest's choice, so not confirmed."""
    values: dict[str, Any] = {"confirmed_at": None}
    if model is models.IngestSessionBinding:
        values["session_name"] = name
    else:
        values["peer_name"] = name
    await db.execute(
        update(model)
        .where(model.tenant_id == tenant_id, model.id == binding_id)
        .values(**values)
    )


@dataclass
class _CreatedSession:
    """What step 1 created for a session, so it can be undone."""

    session: bool = False
    binding_ids: list[str] = field(default_factory=list)
    # Every binding of the group's keys, created or not.
    bound: dict[BindingKey, str] = field(default_factory=dict)
    # Keys whose binding can't use the existing session: ingest didn't create the
    # session for that binding and no person pointed it there.
    untrusted: set[BindingKey] = field(default_factory=set)


async def _session_row(
    db: AsyncSession, tenant_id: str, workspace_name: str, session_name: str
) -> tuple[bool, dict[str, Any] | None] | None:
    """(is_active, internal_metadata) of a session, or None if it doesn't exist."""
    row = (
        await db.execute(
            select(models.Session.is_active, models.Session.internal_metadata).where(
                models.Session.tenant_id == tenant_id,
                models.Session.workspace_name == workspace_name,
                models.Session.name == session_name,
            )
        )
    ).one_or_none()
    return (row[0], row[1]) if row is not None else None


def _separate_collisions(
    resolved: dict[BindingKey | str, tuple[str, bool]],
) -> dict[BindingKey | str, str]:
    """Give different new containers that resolve to one short name their own.

    `resolved` maps each key to (name, whether the name was newly generated). Two
    keys get the same new short name only when their digests collide and neither
    session exists yet (an existing one sends the other key to its long name).
    The first key in sorted order keeps it; the others take their long name. A
    name a key is already bound to (its own session, or one a person confirmed,
    which several keys may share) is never moved.
    """
    by_name: dict[str, list[BindingKey]] = {}
    for key, (name, new) in resolved.items():
        if isinstance(key, BindingKey) and new and name == key.candidates()[0]:
            by_name.setdefault(name, []).append(key)
    names = {key: name for key, (name, _) in resolved.items()}
    for colliding in by_name.values():
        for key in sorted(colliding)[1:]:
            names[key] = key.candidates()[1]
    return names


async def _session_name(
    db: AsyncSession, tenant_id: str, workspace_name: str, key: BindingKey | str
) -> tuple[str, bool]:
    """The session a record goes to, and whether the name is newly generated.

    Read-only; step 1 binds it.
    """
    if isinstance(key, str):
        return key, False
    bound = await _binding(
        db, models.IngestSessionBinding, tenant_id, workspace_name, key
    )
    binding_id: str | None = None
    if bound is not None:
        binding_id = bound.id
        row = await _session_row(db, tenant_id, workspace_name, bound.name)
        if _trusted(bound, row[1] if row else None, row is not None):
            return bound.name, False
        # Stale: the bound session is gone (or its name now belongs to another
        # session). Resolved afresh, as for a first sighting; step 4 repoints it.
    # The short name, unless a session this binding didn't create already has it.
    short, long = key.candidates()
    row = await _session_row(db, tenant_id, workspace_name, short)
    if row is None or (binding_id is not None and _owned_by(row[1], binding_id)):
        return short, True
    return long, True


async def _ensure_session(
    db: AsyncSession,
    tenant_id: str,
    workspace_name: str,
    session_name: str,
    keys: list[BindingKey],
) -> _CreatedSession:
    """Bind the group's keys and create its session if missing."""
    created = _CreatedSession()
    binding_id: str | None = None
    provenance: dict[str, Any] = {}
    bindings: list[_Bound] = []
    ordered_keys = sorted(keys)
    for key in ordered_keys:
        bound, inserted = await _bind(
            db,
            models.IngestSessionBinding,
            tenant_id,
            workspace_name,
            key,
            session_name,
        )
        created.bound[key] = bound.id
        if inserted:
            created.binding_ids.append(bound.id)
        elif bound.name != session_name:
            row = await _session_row(db, tenant_id, workspace_name, bound.name)
            if _trusted(bound, row[1] if row else None, row is not None):
                # Bound (or confirmed) by someone else after this batch resolved
                # its names.
                raise IngestRaced
            # Stale: its session is gone. Point it at this one.
            await _rebind(
                db, models.IngestSessionBinding, tenant_id, bound.id, session_name
            )
            bound = _Bound(bound.id, session_name, False)
        bindings.append(bound)
        if binding_id is None:
            binding_id, provenance = bound.id, _provenance(bound.id, key)
    inserted_id = await db.scalar(
        pg_insert(models.Session)
        .values(
            workspace_name=workspace_name,
            name=session_name,
            internal_metadata=provenance,
        )
        .on_conflict_do_nothing()
        .returning(models.Session.id)
    )
    if inserted_id is not None:
        created.session = True
        internal_metadata: dict[str, Any] | None = provenance
    else:
        row = await _session_row(db, tenant_id, workspace_name, session_name)
        if row is None:
            raise AssertionError("an existing session has no row")
        is_active, internal_metadata = row
        if not is_active:
            raise _Refused("session_inactive")
    # Each binding must be able to use the session on its own: ingest created the
    # session for that binding (the one named in its provenance), or a person
    # pointed that binding at it. Another binding's ownership or confirmation
    # doesn't extend to it, so ingest never adopts a session by name.
    created.untrusted = {
        key
        for key, bound in zip(ordered_keys, bindings, strict=True)
        if not _trusted(bound, internal_metadata, True)
    }
    return created


async def _drop_untrusted(
    db: AsyncSession,
    tenant_id: str,
    created: _CreatedSession,
    group: list[_Record],
    results: dict[int, schemas.IngestRecordResult],
) -> list[_Record]:
    """Reject the records whose binding can't use the session; return the rest.

    Bindings this batch created for them are removed: they point at a session
    their records can't go to.

    Raises:
        _Refused: No record of the group is left.
    """
    kept = [r for r in group if r.session_key not in created.untrusted]
    if not kept:
        raise _Refused("name_conflict")
    for r in group:
        if r.session_key in created.untrusted:
            results[r.index] = _rejected(r.index, "name_conflict")
    dropped = [
        created.bound.pop(key)
        for key in sorted(created.untrusted)
        if created.bound[key] in created.binding_ids
    ]
    for key in created.untrusted:
        created.bound.pop(key, None)
    if dropped:
        await db.execute(
            delete(models.IngestSessionBinding).where(
                models.IngestSessionBinding.tenant_id == tenant_id,
                models.IngestSessionBinding.id.in_(dropped),
            )
        )
        created.binding_ids = [b for b in created.binding_ids if b not in dropped]
    return kept


async def _undo_session(
    db: AsyncSession,
    tenant_id: str,
    workspace_name: str,
    session_name: str,
    created: _CreatedSession,
) -> None:
    """Delete the session and bindings step 1 created, when nothing landed in it.

    Only this transaction's own uncommitted rows, so this takes no new locks.
    """
    if created.binding_ids:
        await db.execute(
            delete(models.IngestSessionBinding).where(
                models.IngestSessionBinding.tenant_id == tenant_id,
                models.IngestSessionBinding.id.in_(created.binding_ids),
            )
        )
    if created.session:
        await db.execute(
            delete(models.Session).where(
                models.Session.tenant_id == tenant_id,
                models.Session.workspace_name == workspace_name,
                models.Session.name == session_name,
            )
        )


async def _peer_metadata(
    db: AsyncSession, tenant_id: str, workspace_name: str, peer_name: str
) -> tuple[bool, dict[str, Any] | None]:
    """(exists, internal_metadata) of a peer."""
    row = (
        await db.execute(
            select(models.Peer.internal_metadata).where(
                models.Peer.tenant_id == tenant_id,
                models.Peer.workspace_name == workspace_name,
                models.Peer.name == peer_name,
            )
        )
    ).one_or_none()
    return (row is not None, row[0] if row is not None else None)


class _Peer(NamedTuple):
    """A key's peer: its name, its binding (None for an explicit peer), and
    whether its account's records are written."""

    name: str
    binding_id: str | None
    admission: Admission


async def _ensure_peer(
    db: AsyncSession,
    tenant_id: str,
    workspace_name: str,
    key: BindingKey | str,
    outcome: IngestResult,
    *,
    bot: bool = False,
    hold: bool = False,
) -> _Peer:
    """The peer for a key, created if needed, with its binding and admission.

    A peer created for a bot has `observe_me` off: nothing is derived about it.
    A peer that already exists keeps its configuration. With `hold`, an account
    seen for the first time is held, unless the source marks it a bot; an
    explicit peer is never held.
    """
    if isinstance(key, str):
        # Checked up front (_validate_explicit_peers): not a scope, and a name
        # that doesn't exist yet is a valid new one.
        created = await db.scalar(
            pg_insert(models.Peer)
            .values(workspace_name=workspace_name, name=key)
            .on_conflict_do_nothing()
            .returning(models.Peer.id)
        )
        if created is not None:
            outcome.created_peers.append(key)
        else:
            # Again under the fence: a link that committed while this batch
            # waited for it may have merged the peer since the check up front.
            _, metadata = await _peer_metadata(db, tenant_id, workspace_name, key)
            if merged_into(metadata):
                raise ConflictException(
                    f"Peer {key} was linked into another person; send its records"
                    + " to that person's peer_id instead."
                )
        return _Peer(key, None, "admitted")

    short, long = key.candidates()
    bound = await _binding(db, models.IngestPeerBinding, tenant_id, workspace_name, key)
    if bound is not None:
        exists, metadata = await _peer_metadata(
            db, tenant_id, workspace_name, bound.name
        )
        if _trusted(bound, metadata, exists):
            return _Peer(bound.name, bound.id, bound.admission)
        # Stale: the bound peer is gone (or its name now belongs to another peer).
        # Lock the binding and look again, so two batches recovering it one after
        # the other agree on one peer; then resolve afresh, as for a first sighting.
        bound = await _binding(
            db,
            models.IngestPeerBinding,
            tenant_id,
            workspace_name,
            key,
            for_update=True,
        )
        if bound is None:
            raise AssertionError("a peer binding is missing after its upsert")
        exists, metadata = await _peer_metadata(
            db, tenant_id, workspace_name, bound.name
        )
        if _trusted(bound, metadata, exists):
            return _Peer(bound.name, bound.id, bound.admission)
    else:
        bound, inserted = await _bind(
            db,
            models.IngestPeerBinding,
            tenant_id,
            workspace_name,
            key,
            short,
            held=hold and not bot,
        )
        if not inserted:
            # A concurrent batch bound this key first and has committed.
            exists, metadata = await _peer_metadata(
                db, tenant_id, workspace_name, bound.name
            )
            if _trusted(bound, metadata, exists):
                return _Peer(bound.name, bound.id, bound.admission)
            raise IngestRaced
    binding_id, name, admission = bound.id, bound.name, bound.admission

    # The first candidate that is free, or already this binding's own peer.
    for candidate in (short, long):
        exists, metadata = await _peer_metadata(
            db, tenant_id, workspace_name, candidate
        )
        if exists and not _owned_by(metadata, binding_id):
            continue
        if candidate != name:
            await _rebind(
                db, models.IngestPeerBinding, tenant_id, binding_id, candidate
            )
            name = candidate
        if exists:
            return _Peer(candidate, binding_id, admission)
        created = await db.scalar(
            pg_insert(models.Peer)
            .values(
                workspace_name=workspace_name,
                name=candidate,
                internal_metadata=_provenance(binding_id, key),
                configuration={"observe_me": False} if bot else {},
            )
            .on_conflict_do_nothing()
            .returning(models.Peer.id)
        )
        if created is not None:
            outcome.created_peers.append(candidate)
            return _Peer(candidate, binding_id, admission)
        # Created meanwhile: by a concurrent batch recovering the same stale
        # binding (then it is this binding's peer), or by someone else.
        exists, metadata = await _peer_metadata(
            db, tenant_id, workspace_name, candidate
        )
        if exists and _owned_by(metadata, binding_id):
            return _Peer(candidate, binding_id, admission)
    raise _Refused("name_conflict")


def _claimed_derivation(admission: Admission) -> str:
    """A newly claimed record's state: `pending` until its message is written."""
    return "pending" if admission == "admitted" else admission


def _held_message(r: _Record, *, deferred: bool) -> dict[str, Any]:
    """What release writes as the record's message (`crud.ingest_hold`), in UTC.

    `deferred`: the batch derives later, so a release leaves it `deferred`.
    """
    created_at = r.record.created_at or datetime.datetime.now(datetime.UTC)
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=datetime.UTC)
    return {
        "content": r.record.content,
        "metadata": r.record.metadata or {},
        "created_at": created_at.astimezone(datetime.UTC).isoformat(),
        "token_count": len(r.record.encoded_content),
        "deferred": deferred,
    }


async def _write_group(
    db: AsyncSession,
    tenant_id: str,
    workspace_name: str,
    session_name: str,
    group: list[_Record],
    peer_names: dict[BindingKey | str, str | _Refused],
    peer_bindings: dict[BindingKey, str],
    admissions: dict[BindingKey | str, Admission],
    results: dict[int, schemas.IngestRecordResult],
    basis: dict[_Identity, _StoredRecord],
    *,
    derivation_later: bool,
) -> list[_Record]:
    """Claim a session group's records and add its memberships.

    A record whose author is held is claimed `held`, its message kept on the
    record; one whose author is discarded is claimed `discarded`. Held and
    discarded accounts aren't added to the session.

    Returns the group's records claimed here: the ones still to be written, and
    the held and discarded ones.
    """
    # Claim, in sorted identity order. A conflict is a concurrent duplicate.
    for r in sorted(group, key=lambda r: r.identity_tuple):
        configuration = r.record.configuration
        claimed = await db.scalar(
            pg_insert(models.IngestRecord)
            .values(
                workspace_name=workspace_name,
                source=r.record.source,
                source_instance=r.record.source_instance,
                identity_kind=r.identity_kind,
                identity=r.identity,
                session_name=session_name,
                content_sha256=r.sha256,
                revised_at=r.record.revised_at,
                configuration=configuration.model_dump(exclude_none=True)
                if configuration is not None
                else None,
                reasoning_disabled=bool(
                    configuration is not None
                    and configuration.reasoning is not None
                    and configuration.reasoning.enabled is False
                ),
                derivation=_claimed_derivation(admissions[r.author_key]),
                held_message=_held_message(r, deferred=derivation_later)
                if admissions[r.author_key] == "held"
                else None,
                author_binding_id=peer_bindings.get(r.author_key)
                if isinstance(r.author_key, BindingKey)
                else None,
                participant_binding_ids=list(
                    dict.fromkeys(peer_bindings[k] for k in r.participant_keys)
                )
                or None,
                source_context=_source_context(r.record, tenant_id, workspace_name),
            )
            .on_conflict_do_nothing(constraint="uq_ingest_records_identity")
            .returning(models.IngestRecord.id)
        )
        if claimed is None:
            # Stored since this batch read it. A record this one would change
            # starts the batch over, to read it before the fence.
            stored = await _stored_records(db, tenant_id, workspace_name, [r])
            row = stored[r.identity_tuple]
            basis[r.identity_tuple] = row
            result = _classified(r, row)
            if result is None:
                raise IngestRaced
            results[r.index] = result
        else:
            r.record_id = claimed
    live = [r for r in group if r.index not in results]
    if not live:
        return []

    members = sorted(
        {
            name
            for r in live
            for k in r.peer_keys()
            if admissions.get(k) == "admitted"
            and isinstance(name := peer_names[k], str)
        }
    )
    try:
        await upsert_session_peers(
            db,
            workspace_name,
            session_name,
            {name: schemas.SessionPeerConfig() for name in members},
            fetch_after_upsert=False,
        )
    except ObserverException:
        raise _Refused("observers_limit") from None
    return live


async def after_commit(workspace_name: str, outcome: IngestResult) -> None:
    """Cache invalidation and creation events, once the batch has committed."""
    for session_name in outcome.created_sessions:
        await safe_cache_delete(session_cache_key(workspace_name, session_name))
        emit(
            SessionCreatedEvent(
                workspace_name=workspace_name, session_name=session_name
            )
        )
    for peer_name in dict.fromkeys(outcome.created_peers):
        await safe_cache_delete(peer_cache_key(workspace_name, peer_name))
        emit(PeerCreatedEvent(workspace_name=workspace_name, peer_name=peer_name))


# ---------------------------------------------------------------------------
# Derive later
# ---------------------------------------------------------------------------

# Deferred records one derive call releases; the caller calls again until none
# remain.
DERIVE_BATCH = 1000


@dataclass
class Released:
    """What one derive call's transaction released."""

    # Records moved from `deferred` to `pending`.
    pending: int
    # Their sessions, sorted: the ones the caller enqueues next.
    sessions: list[str]


async def _deferred(
    db: AsyncSession,
    workspace_name: str,
    *,
    source: str | None = None,
    source_instance: str | None = None,
    created_before: datetime.datetime | None = None,
) -> list[ColumnElement[bool]]:
    """Which deferred records a derive call takes.

    With `source` (and `source_instance`), every deferred record in a session
    holding a record of that source (`ingest_estimate.source_sessions`): a
    session is released whole, since releasing part of it would leave gaps its
    summaries never cover. With
    `created_before`, only records stored before then, so a confirmed estimate
    doesn't release what arrived after it was read.
    """
    tenant_id = models.scoped_tenant_id()
    record = models.IngestRecord
    clauses: list[ColumnElement[bool]] = [
        record.tenant_id == tenant_id,
        record.workspace_name == workspace_name,
        record.derivation == "deferred",
    ]
    if created_before is not None:
        clauses.append(record.created_at < created_before)
    if source is not None:
        sessions = await source_sessions(
            db, workspace_name, source, source_instance, created_before
        )
        clauses.append(session_in(record.session_name, sessions))
    return clauses


async def release_deferred(
    db: AsyncSession,
    workspace_name: str,
    *,
    limit: int | None = None,
    source: str | None = None,
    source_instance: str | None = None,
    created_before: datetime.datetime | None = None,
) -> Released:
    """Make up to `limit` (default DERIVE_BATCH) deferred records `pending`, and commit.

    `source`, `source_instance` and `created_before` narrow what is taken, as
    `_deferred` describes. A release with `source` ends the dry run of that
    source's instances (that one with `source_instance`); one without ends
    every source's.

    Records are taken a session at a time, in session name order, and in
    message order within a session. The fence comes first, as for an ingest
    batch: the workspace shared, then each of their sessions. Every
    transaction that writes a session's ingest records holds that session's
    fence, so the update below waits on no row lock and can't deadlock.

    Raises:
        ResourceNotFoundException: The workspace doesn't exist.
        DBAPIError: A lock timeout or another transient failure; nothing was
            committed and the caller may retry.
    """
    # Releasing is deriving: it ends the dry runs it derives first, in a
    # transaction of its own.
    ending = (
        None
        if source is None
        else await workspace_sources(db, workspace_name, source, source_instance)
    )
    await end_dry_run(db, workspace_name, ending)
    tenant_id = models.scoped_tenant_id()
    record = models.IngestRecord
    workspace_id = await db.scalar(
        select(models.Workspace.id).where(
            models.Workspace.tenant_id == tenant_id,
            models.Workspace.name == workspace_name,
        )
    )
    if workspace_id is None:
        raise ResourceNotFoundException(f"Workspace {workspace_name} not found")
    if limit is None:
        limit = DERIVE_BATCH

    # Read without locks, only to know which sessions to fence. The update
    # checks the state again under the fence, so a record another derive call
    # released, or a deletion removed, while this one waited is skipped.
    # Sessions are taken in name order, and each session's records in message
    # order, so a session released across several calls is released oldest
    # message first: summaries cover sequence windows, and the summarizer skips a
    # message once a later summary exists, so a gap filled later is never
    # summarized. A record whose message is gone sorts last; the enqueuer drops it.
    taken = await _deferred(
        db,
        workspace_name,
        source=source,
        source_instance=source_instance,
        created_before=created_before,
    )
    picked: list[tuple[str, str]] = []
    session_name: str | None = None
    while len(picked) < limit:
        session_name = await db.scalar(
            select(func.min(record.session_name)).where(
                *taken,
                *([record.session_name > session_name] if session_name else []),
            )
        )
        if session_name is None:
            break
        message = models.Message
        ids = (
            await db.scalars(
                select(record.id)
                .outerjoin(
                    message,
                    (message.tenant_id == record.tenant_id)
                    & (message.public_id == record.message_public_id),
                )
                .where(*taken, record.session_name == session_name)
                .order_by(message.seq_in_session.nulls_last(), record.id)
                .limit(limit - len(picked))
            )
        ).all()
        picked.extend((record_id, session_name) for record_id in ids)
    if not picked:
        await db.commit()
        return Released(pending=0, sessions=[])

    await take_workspace_fence(db, workspace_name, mode="shared")
    await take_session_fences(db, workspace_name, {session for _, session in picked})
    # The dry runs were ended above; a workspace deleted and created again since
    # is in new ones, and an instance of the source stored since is in its
    # own, which the retry ends too.
    state = await read_dry_run(db, workspace_name)
    if state is None or (
        state.derived_at is None
        if source is None
        else any(
            state.on(*key)
            for key in await workspace_sources(
                db, workspace_name, source, source_instance
            )
        )
    ):
        raise IngestRaced
    # Released records get their embedding rows now; a record stored before
    # deferral skipped embedding may have them already.
    embedding = models.MessageEmbedding
    message = models.Message
    unembedded = (
        await db.execute(
            select(
                message.public_id,
                message.content,
                message.session_name,
                message.peer_name,
            )
            .join(
                record,
                (record.tenant_id == message.tenant_id)
                & (record.message_public_id == message.public_id),
            )
            .where(
                record.tenant_id == tenant_id,
                record.id.in_([record_id for record_id, _ in picked]),
                record.derivation == "deferred",
                ~select(embedding.id)
                .where(
                    embedding.tenant_id == message.tenant_id,
                    embedding.message_id == message.public_id,
                )
                .exists(),
            )
            .order_by(message.public_id)
        )
    ).all()
    add_pending_embeddings(db, workspace_name, [tuple(row) for row in unembedded])
    released = (
        (
            await db.execute(
                update(record)
                .where(
                    record.tenant_id == tenant_id,
                    record.id.in_([record_id for record_id, _ in picked]),
                    record.derivation == "deferred",
                )
                # The statement's time, not the transaction's (now()): time spent
                # waiting for the fences isn't time spent pending.
                .values(
                    derivation="pending",
                    derivation_changed_at=func.statement_timestamp(),
                )
                .returning(record.session_name)
                .execution_options(synchronize_session=False)
            )
        )
        .scalars()
        .all()
    )
    await db.commit()
    return Released(
        pending=len(released),
        sessions=sorted({name for name in released if name is not None}),
    )


async def count_deferred(
    db: AsyncSession,
    workspace_name: str,
    *,
    source: str | None = None,
    source_instance: str | None = None,
    created_before: datetime.datetime | None = None,
) -> int:
    """How many of the workspace's records are still `deferred`.

    The filters narrow the count as they narrow `release_deferred`.
    """
    count = await db.scalar(
        select(func.count())
        .select_from(models.IngestRecord)
        .where(
            *await _deferred(
                db,
                workspace_name,
                source=source,
                source_instance=source_instance,
                created_before=created_before,
            )
        )
    )
    return int(count or 0)
