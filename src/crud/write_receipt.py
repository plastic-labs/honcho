"""Write receipts: what a message write's queued work covers, and how it ended.

A message write stages one receipt in its own transaction, with one entry per
(observer, observed) representation and per summary tier its queue rows cover,
and stamps the receipt id on those rows. Ingested messages get one per batch the
ingest enqueuer queues (src/deriver/ingest_enqueue.py), in that batch's
transaction. Each entry starts ``pending`` and is
set once:

- A summary tier is ``applied`` in the transaction that saves a summary
  covering the entry's message, or when the stored summary already covers it.
- Everything else is set in the transaction that marks the queue rows: a
  representation is ``applied`` when the batch holding the entry's message is
  marked processed and derived for its observer, and ``failed`` when that
  batch didn't save for its observer, or when one of the write's rows for its
  observed peer is marked errored. A summary tier still pending when its row
  is marked is ``failed``.

A transient failure that will be retried marks nothing, so the entry stays
``pending``. An entry with ``erased_at`` set is never completed.

Deleting a session or a workspace erases the receipts of the sessions it
removed (``erase_deleted_session_receipts``): every entry gets ``erased_at``,
whatever its status, and loses its error text. That step is best effort; the
queue cleanup erases whatever it left (``erase_orphaned_receipts``). The receipt
and its entries stay until retention deletes them.

Entries are written in the lock order of CLAUDE.md: after the parent rows and
the documents, before the queue rows. Every completion first key-share locks
its receipts (``_hold_receipts``), which is what retention and erasure
coordinate with.
"""

import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from itertools import groupby
from typing import Any, cast

from nanoid import generate as generate_nanoid
from sqlalchemy import (
    BigInteger,
    CursorResult,
    delete,
    func,
    insert,
    select,
    tuple_,
    update,
)
from sqlalchemy.ext.asyncio import AsyncSession

from src import models, schemas
from src.crud.lifecycle import live_session_row
from src.exceptions import ResourceNotFoundException
from src.schemas import ResolvedConfiguration
from src.utils.queue_payload import SummaryPayload
from src.utils.sanitization import escape_unstorable

REPRESENTATION = "representation"
SUMMARY_SHORT = "summary_short"
SUMMARY_LONG = "summary_long"

APPLIED = "applied"
FAILED = "failed"
PENDING = "pending"

# Long enough for an exception summary, short enough to keep rows small.
_MAX_ERROR_CHARS = 2000


def receipt_tenant_id(queue_tenant_id: str | None) -> str:
    """The tenant of a queue row's receipt.

    ``queue.tenant_id`` is NULL when MULTI_TENANT is off, and the receipt was
    then stamped with the instance's tenant.
    """
    return queue_tenant_id or models.instance_tenant_id()


def summary_entry_kinds(
    seq_in_session: int, configuration: ResolvedConfiguration
) -> list[str]:
    """The summary tiers a message at ``seq_in_session`` is a boundary of.

    The same test ``summarizer.summarize_if_needed`` applies.
    """
    kinds: list[str] = []
    if seq_in_session % configuration.summary.messages_per_short_summary == 0:
        kinds.append(SUMMARY_SHORT)
    if seq_in_session % configuration.summary.messages_per_long_summary == 0:
        kinds.append(SUMMARY_LONG)
    return kinds


async def stage_write_receipt(
    db: AsyncSession,
    *,
    workspace_name: str,
    session_id: str,
    queue_records: Sequence[dict[str, Any]],
) -> str:
    """Insert a receipt for ``queue_records`` in the caller's transaction.

    Stamps the receipt id on each record, so it has to run before the records
    are inserted. Does not commit.

    Returns:
        The receipt id.
    """
    receipt_id = generate_nanoid()
    representations: dict[tuple[str, str], int] = {}
    summaries: dict[str, int] = {}
    for record in queue_records:
        record["receipt_id"] = receipt_id
        message_id: int = record["message_id"]
        if record["task_type"] == REPRESENTATION:
            observed: str = record["payload"]["observed"]
            for observer in record["payload"]["observers"]:
                key = (observer, observed)
                representations[key] = max(representations.get(key, 0), message_id)
        elif record["task_type"] == "summary":
            summary = SummaryPayload.model_validate(record["payload"])
            for kind in summary_entry_kinds(
                summary.message_seq_in_session, summary.configuration
            ):
                summaries[kind] = max(summaries.get(kind, 0), message_id)

    await db.execute(
        insert(models.WriteReceipt),
        [
            {
                "id": receipt_id,
                "workspace_name": workspace_name,
                "session_id": session_id,
            }
        ],
    )
    entries: list[dict[str, Any]] = [
        {
            "receipt_id": receipt_id,
            "kind": REPRESENTATION,
            "observer": observer,
            "observed": observed,
            "message_id": message_id,
        }
        for (observer, observed), message_id in sorted(representations.items())
    ] + [
        {"receipt_id": receipt_id, "kind": kind, "message_id": message_id}
        for kind, message_id in sorted(summaries.items())
    ]
    if entries:
        await db.execute(insert(models.WriteReceiptEntry), entries)
    return receipt_id


def _pending(tenant_id: str) -> list[Any]:
    """The predicate every completion carries: still pending, never erased."""
    entry = models.WriteReceiptEntry
    return [
        entry.tenant_id == tenant_id,
        entry.status == PENDING,
        entry.erased_at.is_(None),
    ]


def _error(text: str) -> str:
    # Escaped before truncating: an exception message can echo a NUL or a lone
    # surrogate, which Postgres rejects, and the failed UPDATE would roll back
    # the queue mark it shares a transaction with.
    return escape_unstorable(text)[:_MAX_ERROR_CHARS]


_SAFE_ERRORS = frozenset(
    {
        "the batch with this message didn't derive for this observer",
        "no summary was saved for this message",
    }
)
_EXCEPTION_CLASS = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*(?=:|$)")


def public_error(text: str | None) -> str | None:
    """The part of a stored failure a client may read.

    The queue manager stores ``"<ExceptionClass>: <message>"``, and the message
    can carry provider responses, SQL or internal identifiers. A client gets the
    class name only; the full text stays in the row and the logs.
    """
    if text is None or text in _SAFE_ERRORS:
        return text
    match = _EXCEPTION_CLASS.match(text)
    return match.group(0) if match else "the work failed"


async def _hold_receipts(
    db: AsyncSession, tenant_id: str, receipt_ids: Iterable[str]
) -> None:
    """Key-share lock the receipts whose entries this transaction completes.

    Taken before any entry, in id order. Retention locks the receipts it
    deletes FOR UPDATE SKIP LOCKED, so it skips one that is being completed,
    and a completion that finds retention holding a receipt waits on that
    receipt before touching any entry. Completions don't block each other: key
    share locks don't conflict.
    """
    receipt = models.WriteReceipt
    await db.execute(
        select(receipt.id)
        .where(receipt.tenant_id == tenant_id, receipt.id.in_(sorted(set(receipt_ids))))
        .order_by(receipt.id)
        .with_for_update(read=True, key_share=True)
    )


async def complete_representation_entries(
    db: AsyncSession,
    *,
    tenant_id: str,
    observed: str,
    observers: Sequence[str],
    processed: Iterable[tuple[str, int, Sequence[str]]],
    failed_observers: Mapping[str, str],
) -> None:
    """Record a processed representation batch, before its queue rows are marked.

    An entry fails if a row of its write in this batch asked for its observer
    and the batch didn't derive for it: either that observer's save failed, or
    the batch left it out (a batch takes its observers from its first row, so
    a write that added an observer can share a batch that omits it). Otherwise
    an entry waiting on one of the batch's messages is applied.

    Args:
        db: The transaction that marks the batch's queue rows
        tenant_id: The receipts' tenant
        observed: The batch's observed peer
        observers: The observers the batch derived for
        processed: (receipt id, message id, observers the row asked for) of
            each processed row with a receipt
        failed_observers: Observers whose save failed, with the error
    """
    rows = list(processed)
    if not rows:
        return
    derived = set(observers)
    missed: dict[str, tuple[str, set[str]]] = {}
    for receipt_id, _, requested in rows:
        for observer in requested:
            if observer in failed_observers:
                error = failed_observers[observer]
            elif observer not in derived:
                error = "the batch with this message didn't derive for this observer"
            else:
                continue
            missed.setdefault(observer, (error, set()))[1].add(receipt_id)

    entry = models.WriteReceiptEntry
    await _hold_receipts(db, tenant_id, (receipt_id for receipt_id, _, _ in rows))
    for observer, (error, receipt_ids) in sorted(missed.items()):
        await db.execute(
            update(entry)
            .where(
                *_pending(tenant_id),
                entry.receipt_id.in_(sorted(receipt_ids)),
                entry.kind == REPRESENTATION,
                entry.observed == observed,
                entry.observer == observer,
            )
            .values(status=FAILED, error=_error(error), completed_at=func.now())
        )
    pairs = sorted({(receipt_id, message_id) for receipt_id, message_id, _ in rows})
    await db.execute(
        update(entry)
        .where(
            *_pending(tenant_id),
            tuple_(entry.receipt_id, entry.message_id).in_(pairs),
            entry.kind == REPRESENTATION,
            entry.observed == observed,
            entry.observer.in_(sorted(derived)),
        )
        .values(status=APPLIED, completed_at=func.now())
    )


async def complete_summary_entries(
    db: AsyncSession,
    *,
    tenant_id: str,
    processed: Iterable[tuple[str, int]],
) -> None:
    """Fail the summary entries a processed row leaves pending.

    A tier with a saved summary covering the message was already applied. One
    still pending saved nothing: its summary fell back, or its session was gone.
    """
    pairs = sorted(set(processed))
    if not pairs:
        return
    entry = models.WriteReceiptEntry
    await _hold_receipts(db, tenant_id, (receipt_id for receipt_id, _ in pairs))
    await db.execute(
        update(entry)
        .where(
            *_pending(tenant_id),
            tuple_(entry.receipt_id, entry.message_id).in_(pairs),
            entry.kind.in_((SUMMARY_SHORT, SUMMARY_LONG)),
        )
        .values(
            status=FAILED,
            error="no summary was saved for this message",
            completed_at=func.now(),
        )
    )


async def fail_entries(
    db: AsyncSession,
    *,
    tenant_id: str,
    task_type: str,
    errored: Iterable[tuple[str, int]],
    observed: str | None,
    error: str,
) -> None:
    """Fail the entries that rows marked errored leave without their work.

    A representation entry fails when any of its write's rows for its observed
    peer errors, since that peer's representation then misses a message.
    ``observed`` None (a work unit key that can't be parsed) fails the receipts'
    representation entries for every observed peer. A summary entry fails when
    its own row errors.

    Args:
        db: The transaction that marks the rows errored
        tenant_id: The receipts' tenant
        task_type: The rows' task type
        errored: (receipt id, message id) of each errored row with a receipt
        observed: The rows' observed peer, for representation rows
        error: What failed
    """
    pairs = sorted(set(errored))
    if not pairs:
        return
    entry = models.WriteReceiptEntry
    receipt_ids = sorted({receipt_id for receipt_id, _ in pairs})
    if task_type == REPRESENTATION:
        match = [entry.receipt_id.in_(receipt_ids), entry.kind == REPRESENTATION]
        if observed is not None:
            match.append(entry.observed == observed)
    elif task_type == "summary":
        match = [
            tuple_(entry.receipt_id, entry.message_id).in_(pairs),
            entry.kind.in_((SUMMARY_SHORT, SUMMARY_LONG)),
        ]
    else:
        return
    await _hold_receipts(db, tenant_id, receipt_ids)
    await db.execute(
        update(entry)
        .where(*_pending(tenant_id), *match)
        .values(status=FAILED, error=_error(error), completed_at=func.now())
    )


async def apply_summary_entry(
    db: AsyncSession,
    *,
    receipt_id: str,
    kind: str,
    summaries_key: str,
    summary_label: str,
) -> None:
    """Apply a receipt's summary-tier entry if the session's summary covers it.

    Covered means the session's stored summary, at ``summaries_key`` then
    ``summary_label`` in its internal metadata, reaches
    the entry's message, read in this transaction, so a save that wrote
    nothing (its session was deleted meanwhile) applies nothing. Runs in the
    transaction that saves the summary, or on its own when a saved summary
    already covers the message. Uses the bound tenant.
    """
    tenant_id = models.scoped_tenant_id()
    entry = models.WriteReceiptEntry
    receipt = models.WriteReceipt
    session = models.Session
    covered_through = session.internal_metadata[summaries_key][summary_label][
        "message_id"
    ].astext.cast(BigInteger)
    covered = (
        select(session.id)
        .join(
            receipt,
            (receipt.tenant_id == session.tenant_id)
            & (receipt.session_id == session.id),
        )
        .where(
            session.tenant_id == tenant_id,
            receipt.id == receipt_id,
            live_session_row(session),
            covered_through >= entry.message_id,
        )
        .exists()
    )
    await _hold_receipts(db, tenant_id, [receipt_id])
    await db.execute(
        update(entry)
        .where(
            *_pending(tenant_id),
            entry.receipt_id == receipt_id,
            entry.kind == kind,
            covered,
        )
        .values(status=APPLIED, completed_at=func.now())
    )


_ERASE_BATCH = 1000


def _unerased_of_deleted_session() -> list[Any]:
    """Row-wise filter on receipts: the session is gone, and an entry isn't erased."""
    receipt = models.WriteReceipt
    entry = models.WriteReceiptEntry
    session = models.Session
    return [
        ~select(session.id)
        .where(session.tenant_id == receipt.tenant_id, session.id == receipt.session_id)
        .exists(),
        select(entry.id)
        .where(
            entry.tenant_id == receipt.tenant_id,
            entry.receipt_id == receipt.id,
            entry.erased_at.is_(None),
        )
        .exists(),
    ]


async def _erase_entries(
    db: AsyncSession, tenant_id: str, receipt_ids: Sequence[str], *, skip_locked: bool
) -> int:
    """Lock these receipts FOR UPDATE in id order, then erase their entries.

    With ``skip_locked``, a receipt another transaction holds is left as it is.
    Does not commit.

    Returns:
        How many entries it erased.
    """
    receipt = models.WriteReceipt
    entry = models.WriteReceiptEntry
    held = (
        await db.scalars(
            select(receipt.id)
            .where(receipt.tenant_id == tenant_id, receipt.id.in_(receipt_ids))
            .order_by(receipt.id)
            .with_for_update(skip_locked=skip_locked)
        )
    ).all()
    if not held:
        return 0
    result = cast(
        CursorResult[Any],
        await db.execute(
            update(entry)
            .where(
                entry.tenant_id == tenant_id,
                entry.receipt_id.in_(held),
                entry.erased_at.is_(None),
            )
            .values(erased_at=func.now(), error=None)
        ),
    )
    return result.rowcount


async def erase_deleted_session_receipts(
    db: AsyncSession,
    *,
    workspace_name: str,
    session_ids: Sequence[str] | None = None,
) -> int:
    """Erase the receipts of the workspace's sessions that no longer exist.

    Limited to ``session_ids`` when given. Every entry not yet erased gets
    ``erased_at`` and loses its error text; its status is kept. Uses the bound
    tenant. Commits, a batch of receipts per transaction.

    Run after the deletion that removed the sessions has committed. A write
    commits its receipt with its messages, and a session can't be deleted while
    a write into it is uncommitted (its messages hold the session's key), so
    every receipt of a deleted session is visible by then. Each batch locks its
    receipts FOR UPDATE in id order before touching an entry and holds nothing
    else, so it waits for a completion already holding one of them and never
    the other way round; a completion that comes after finds its entries erased
    and leaves them.

    Returns:
        How many entries it erased.
    """
    tenant_id = models.scoped_tenant_id()
    receipt = models.WriteReceipt
    to_erase = [
        receipt.tenant_id == tenant_id,
        receipt.workspace_name == workspace_name,
        *_unerased_of_deleted_session(),
    ]
    if session_ids is not None:
        to_erase.append(receipt.session_id.in_(sorted(set(session_ids))))

    # One ordered pass finds them; each batch then locks only its own. A batch
    # query that searched again would rescan every receipt already erased.
    receipt_ids = list(
        (
            await db.scalars(select(receipt.id).where(*to_erase).order_by(receipt.id))
        ).all()
    )
    await db.commit()
    erased = 0
    for start in range(0, len(receipt_ids), _ERASE_BATCH):
        batch = receipt_ids[start : start + _ERASE_BATCH]
        erased += await _erase_entries(db, tenant_id, batch, skip_locked=False)
        await db.commit()
    return erased


async def erase_orphaned_receipts(
    db: AsyncSession, *, after: tuple[str, str] | None, limit: int
) -> tuple[int, tuple[str, str] | None]:
    """Erase receipts whose session no longer exists, across tenants.

    Takes up to ``limit`` such receipts that still have an entry not erased, in
    (tenant, id) order after ``after``, and erases their entries the way
    ``erase_deleted_session_receipts`` does. Skips a receipt another
    transaction holds, so it never waits on a completion, on retention or on a
    deletion's own erasure; a skipped receipt is found again by a later run.
    Does not commit.

    A write commits its receipt with or after its session, and a statement sees
    one snapshot, so a receipt found without a session is one whose session was
    deleted, never one whose session is still to come.

    Returns:
        How many entries it erased, and the key to continue after, or None once
        no such receipt is left.
    """
    receipt = models.WriteReceipt
    page = select(receipt.tenant_id, receipt.id).where(*_unerased_of_deleted_session())
    if after is not None:
        page = page.where(tuple_(receipt.tenant_id, receipt.id) > after)
    keys = (
        (await db.execute(page.order_by(receipt.tenant_id, receipt.id).limit(limit)))
        .tuples()
        .all()
    )
    erased = 0
    for tenant_id, group in groupby(keys, key=lambda key: key[0]):
        erased += await _erase_entries(
            db, tenant_id, [receipt_id for _, receipt_id in group], skip_locked=True
        )
    if len(keys) < limit:
        return erased, None
    last_tenant, last_id = keys[-1]
    return erased, (last_tenant, last_id)


async def get_receipt(
    db: AsyncSession, *, workspace_name: str, session_name: str, receipt_id: str
) -> schemas.WriteReceipt:
    """A receipt of the named session, with its entries. Uses the bound tenant.

    The receipt has to belong to the session that has this name now, matched by
    its stable id, so an earlier session of the same name doesn't lend it its
    receipts. When no session has the name, a receipt whose own session is gone
    is returned as erased, with nothing in it but the kind and status of each
    entry: the session it belonged to is unknown by then, so it says nothing
    about who the work concerned.

    Raises:
        ResourceNotFoundException: No such receipt in this session, or
            retention has deleted it
    """
    tenant_id = models.scoped_tenant_id()
    receipt = models.WriteReceipt
    entry = models.WriteReceiptEntry
    session = models.Session
    # One statement, so the entries are read in the snapshot that found the
    # receipt: retention deleting it in between can't make it read as a
    # receipt with no entries.
    rows = (
        await db.execute(
            select(
                receipt.session_id,
                receipt.created_at,
                entry.id,
                entry.kind,
                entry.observer,
                entry.observed,
                entry.status,
                entry.error,
                entry.completed_at,
                entry.erased_at,
            )
            .outerjoin(
                entry,
                (entry.tenant_id == receipt.tenant_id)
                & (entry.receipt_id == receipt.id),
            )
            .where(
                receipt.tenant_id == tenant_id,
                receipt.workspace_name == workspace_name,
                receipt.id == receipt_id,
            )
            .order_by(entry.id)
        )
    ).all()
    if not rows:
        raise ResourceNotFoundException("Receipt not found")
    receipt_session_id, created_at = rows[0].session_id, rows[0].created_at

    named_id = await db.scalar(
        select(session.id).where(
            session.tenant_id == tenant_id,
            session.workspace_name == workspace_name,
            session.name == session_name,
        )
    )
    if named_id is None:
        own_session_exists = await db.scalar(
            select(
                select(session.id)
                .where(
                    session.tenant_id == tenant_id,
                    session.id == receipt_session_id,
                )
                .exists()
            )
        )
        if own_session_exists:
            raise ResourceNotFoundException("Receipt not found")
        session_deleted = True
    elif named_id != receipt_session_id:
        raise ResourceNotFoundException("Receipt not found")
    else:
        session_deleted = False

    entries = [
        schemas.WriteReceiptEntry.model_validate(
            {
                "kind": row.kind,
                "observer": None if session_deleted else row.observer,
                "observed": None if session_deleted else row.observed,
                "status": row.status,
                "error": None
                if row.erased_at is not None or session_deleted
                else public_error(row.error),
                "completed_at": row.completed_at,
                "erased": row.erased_at is not None or session_deleted,
            }
        )
        for row in rows
        if row.id is not None
    ]
    return schemas.WriteReceipt(
        id=receipt_id,
        created_at=created_at,
        status=receipt_status(entries, session_deleted=session_deleted),
        entries=entries,
    )


def receipt_status(
    entries: Sequence[schemas.WriteReceiptEntry], *, session_deleted: bool = False
) -> schemas.WriteReceiptStatus:
    """A receipt's overall status: erased, else pending while any entry is,
    else failed if any entry failed, else applied (also with no entries)."""
    if session_deleted or any(e.erased for e in entries):
        return "erased"
    if any(e.status == PENDING for e in entries):
        return "pending"
    if any(e.status in (FAILED, "cancelled") for e in entries):
        return "failed"
    return "applied"


async def delete_expired_receipts(
    db: AsyncSession, *, created_before: datetime, limit: int
) -> int:
    """Delete up to ``limit`` receipts created before ``created_before``, with their entries.

    Skips receipts another transaction holds, so it never waits on a write.
    Runs across tenants. Does not commit.

    Returns:
        How many receipts it deleted.
    """
    receipt = models.WriteReceipt
    expired = (
        select(receipt.tenant_id, receipt.id)
        .where(receipt.created_at < created_before)
        .order_by(receipt.tenant_id, receipt.id)
        .limit(limit)
        .with_for_update(skip_locked=True)
    )
    result = cast(
        CursorResult[Any],
        await db.execute(
            delete(receipt).where(tuple_(receipt.tenant_id, receipt.id).in_(expired))
        ),
    )
    return result.rowcount
