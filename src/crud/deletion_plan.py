"""What a delete request removes: the conclusions it reaches, and the counts behind `dry_run`.

The preview and the delete must choose the same rows. A change to what
`delete_session`, `delete_document_by_id` or `delete_workspace` removes belongs
here too; tests/crud/test_deletion_plan.py compares the two.

Only deletes a user asks for follow derivations. The dreamer's own
(`delete_documents`) must not: it often replaces a conclusion whose derivations
still hold.
"""

import time
from collections.abc import AsyncGenerator, Iterable
from contextlib import asynccontextmanager
from typing import Any

from psycopg.errors import QueryCanceled
from sqlalchemy import (
    ColumnElement,
    Select,
    SQLColumnExpression,
    and_,
    any_,
    case,
    cast,
    func,
    literal_column,
    or_,
    select,
    text,
    union,
    update,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TEXT
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession

from src import models, schemas
from src.crud.dream_history import conclusion_history_pairs, has_conclusion_history
from src.crud.peer_card import count_cards_to_clear
from src.exceptions import DeletionPreviewTimeoutError, ResourceNotFoundException
from src.utils.types import DocumentLevel

# Under the 60 s the SDKs wait, so a caller gets the 503 and not a timeout of its own.
_PREVIEW_BUDGET_MS = 30_000
_DEADLINE = "deletion_preview_deadline"


@asynccontextmanager
async def _bounded(db: AsyncSession) -> AsyncGenerator[None]:
    """Give a whole preview one time budget, so a huge target can't run on unattended.

    `_bound_statement` caps each statement at the time left. That uses
    `SET LOCAL`, which needs a transaction: `db` must not be a read-only session.
    A lower server `statement_timeout` is kept.
    """
    server_ms = await db.scalar(
        text("SELECT setting::bigint FROM pg_settings WHERE name = 'statement_timeout'")
    )
    budget_ms = min(_PREVIEW_BUDGET_MS, server_ms or _PREVIEW_BUDGET_MS)
    db.info[_DEADLINE] = time.monotonic() + budget_ms / 1000
    try:
        yield
    except DBAPIError as e:
        if isinstance(e.orig, QueryCanceled):
            raise DeletionPreviewTimeoutError() from e
        raise
    finally:
        db.info.pop(_DEADLINE, None)


async def _bound_statement(db: AsyncSession) -> None:
    """Cap the next statement at a preview's remaining time. A no-op in a delete."""
    deadline = db.info.get(_DEADLINE)
    if deadline is None:
        return
    remaining_ms = int((deadline - time.monotonic()) * 1000)
    if remaining_ms <= 0:
        raise DeletionPreviewTimeoutError()
    await db.execute(
        select(func.set_config("statement_timeout", f"{remaining_ms}ms", True))
    )


async def _count(db: AsyncSession, model: Any, *conditions: ColumnElement[bool]) -> int:
    await _bound_statement(db)
    # select_from names the model, so the tenant predicate hook applies.
    return int(
        await db.scalar(select(func.count()).select_from(model).where(*conditions)) or 0
    )


async def _count_conclusions(
    db: AsyncSession, direct: ColumnElement[bool], closure: Iterable[str] | None = None
) -> schemas.DeletionPreviewConclusions:
    """Count the live conclusions matching `direct`, plus the rest of `closure`."""
    document = models.Document
    is_direct = func.coalesce(direct, False)
    stmt = select(document.level, is_direct, func.count()).where(
        document.tenant_id == models.scoped_tenant_id(),
        document.deleted_at.is_(None),
    )
    if closure is None:
        stmt = stmt.where(direct)
    else:
        stmt = stmt.where(document.id == _array(closure))
    await _bound_statement(db)
    rows = (await db.execute(stmt.group_by(document.level, is_direct))).tuples().all()

    by_level: dict[DocumentLevel, int] = {}
    for level, _, count in rows:
        by_level[level] = by_level.get(level, 0) + count
    direct_count = sum(count for _, is_direct_row, count in rows if is_direct_row)
    total = sum(by_level.values())
    return schemas.DeletionPreviewConclusions(
        total=total,
        direct=direct_count,
        derived=total - direct_count,
        by_level=by_level,
    )


def _array(ids: Iterable[str]) -> ColumnElement[Any]:
    # One array parameter: an IN list would hit Postgres's parameter limit.
    return any_(cast(list(ids), ARRAY(TEXT)))


def _elements(*links: SQLColumnExpression[Any]) -> ColumnElement[str]:
    """The ids in the first of these JSONB values that is an array."""
    return func.jsonb_array_elements_text(
        case(
            *((func.jsonb_typeof(link) == "array", link) for link in links),
            else_=cast(literal_column("'[]'"), JSONB),
        )
    )


def _derived_from(workspace_name: str, source_ids: Iterable[str]) -> Select[tuple[str]]:
    """The conclusions one step from these: those that name one as a source.

    Three places record a link:

    - `document_sources`.
    - The documents' JSONB columns, for links not yet moved out of them. The filter
      is the predicate of the partial index ix_documents_legacy_sources_tenant,
      written as literals so the planner can match it.
    - Representation History, for conclusions dreams created. It outlives the first
      two: once a dream removes a conclusion, the reconciler soon deletes its row and
      links, but what was derived from it stands.
    """
    sources = _array(source_ids)
    link = models.DocumentSource
    document = models.Document
    metadata = document.internal_metadata
    pending = (
        select(
            document.id.label("derived_id"),
            _elements(
                document.legacy_source_ids,
                metadata["source_ids"],
                metadata["premise_ids"],
            ).label("source_id"),
        )
        .where(
            document.tenant_id == models.scoped_tenant_id(),
            document.workspace_name == workspace_name,
            or_(
                document.legacy_source_ids.is_not(None),
                metadata.op("?|")(literal_column("ARRAY['source_ids', 'premise_ids']")),
            ),
        )
        .subquery("pending")
    )
    created = models.DreamRunChange
    history = (
        select(
            created.conclusion_id.label("derived_id"),
            _elements(created.source_ids).label("source_id"),
        )
        .where(
            created.tenant_id == models.scoped_tenant_id(),
            created.workspace_name == workspace_name,
            created.kind == "created",
        )
        .subquery("history")
    )
    found = union(
        select(link.derived_id.label("id")).where(
            link.tenant_id == models.scoped_tenant_id(),
            link.workspace_name == workspace_name,
            link.source_id == sources,
        ),
        select(pending.c.derived_id).where(pending.c.source_id == sources),
        select(history.c.derived_id).where(history.c.source_id == sources),
    ).subquery("found")
    return select(found.c.id)


async def _closure(
    db: AsyncSession, workspace_name: str, seeds: Iterable[str]
) -> set[str]:
    """The seed conclusions and everything derived from them, through any recorded link.

    A conclusion is in as soon as one of its sources is, whatever its others are:
    text that states a deleted fact must not outlive it. Conclusions already
    deleted are followed too, since what was derived from them still stands.
    """
    closure = set(seeds)
    # One query per step, not a recursive CTE: Postgres won't use the source_id
    # index inside one, and reads every link in the workspace at each step.
    step = closure
    while step:
        await _bound_statement(db)
        step = set(await db.scalars(_derived_from(workspace_name, step))) - closure
        closure |= step
    return closure


async def conclusion_closure_ids(
    db: AsyncSession, workspace_name: str, conclusion_id: str
) -> list[str]:
    """A conclusion's id and those of every conclusion derived from it."""
    return list(await _closure(db, workspace_name, [conclusion_id]))


def _stored_under_session(
    workspace_name: str, session_name: str
) -> ColumnElement[bool]:
    return and_(
        models.Document.tenant_id == models.scoped_tenant_id(),
        models.Document.workspace_name == workspace_name,
        models.Document.session_name == session_name,
    )


async def _session_closure(
    db: AsyncSession, workspace_name: str, session_name: str
) -> tuple[set[str], set[str]]:
    """The conclusions stored under a session, and everything its deletion reaches.

    That is those, the conclusions citing its messages, and all derived from either.
    A conclusion a dream removed still counts as the session's: its row is gone, but
    Representation History names the session, and what it supported stands.
    """
    change = models.DreamRunChange
    citation = models.ConclusionSourceMessage
    message = models.Message
    await _bound_statement(db)
    stored = set(
        await db.scalars(
            select(models.Document.id).where(
                _stored_under_session(workspace_name, session_name)
            )
        )
    )
    await _bound_statement(db)
    citing = set(
        await db.scalars(
            select(citation.conclusion_id)
            .join(
                message,
                and_(
                    message.tenant_id == citation.tenant_id,
                    message.public_id == citation.message_id,
                ),
            )
            .where(
                citation.tenant_id == models.scoped_tenant_id(),
                citation.workspace_name == workspace_name,
                message.workspace_name == workspace_name,
                message.session_name == session_name,
            )
        )
    )
    await _bound_statement(db)
    removed = {
        conclusion_id
        for conclusion_id in await db.scalars(
            select(change.conclusion_id).where(
                change.tenant_id == models.scoped_tenant_id(),
                change.workspace_name == workspace_name,
                change.session_name == session_name,
                change.kind == "removed",
            )
        )
        if conclusion_id is not None
    }
    return stored, await _closure(db, workspace_name, stored | citing | removed)


async def conclusion_pairs(
    db: AsyncSession, workspace_name: str, conclusion_ids: Iterable[str]
) -> set[tuple[str, str]]:
    """The (observer, observed) whose peer card may rest on one of these conclusions.

    Counts live conclusions and those history keeps a copy of. One already deleted has
    neither, so deleting it again doesn't clear a card rebuilt since.
    """
    document = models.Document
    await _bound_statement(db)
    rows = await db.execute(
        select(document.observer, document.observed)
        .where(
            document.tenant_id == models.scoped_tenant_id(),
            document.workspace_name == workspace_name,
            document.id == _array(conclusion_ids),
            document.deleted_at.is_(None),
        )
        .distinct()
    )
    live = {(row.observer, row.observed) for row in rows}
    await _bound_statement(db)
    return live | await conclusion_history_pairs(db, workspace_name, conclusion_ids)


async def lock_session_closure(
    db: AsyncSession, workspace_name: str, session_name: str
) -> tuple[list[str], set[str]]:
    """Lock every conclusion a session's deletion will write, in id order.

    The deletion writes the derived ones and then the session's own, which are not in
    one id order. Without this it could deadlock with a conclusion delete, or with the
    deletion of a session whose conclusions cite this one's messages.

    Reads the closure again after each lock, as `lock_conclusion_closure` does. Call
    it before deleting the session's messages: their citations go with them.

    Returns:
        The ids of the conclusions that aren't stored under the session, and of all
        the deletion reaches.
    """
    document = models.Document
    stored, closure = await _session_closure(db, workspace_name, session_name)
    while True:
        await db.execute(
            select(document.id)
            .where(
                document.tenant_id == models.scoped_tenant_id(),
                document.workspace_name == workspace_name,
                or_(
                    document.session_name == session_name,
                    document.id == _array(closure),
                ),
            )
            .order_by(document.id)
            .with_for_update()
        )
        stored, wider = await _session_closure(db, workspace_name, session_name)
        if wider == closure:
            return list(closure - stored), closure
        closure = wider


async def lock_conclusion_closure(
    db: AsyncSession, workspace_name: str, conclusion_id: str
) -> list[str]:
    """A conclusion's closure, with its live rows locked in id order.

    The closure is read before it is locked, so a conclusion committed in between
    that names a locked one as a source is missed. The closure is read again after
    each lock and the new ids locked, until a read finds nothing new. One committed
    after the final read is still missed: that takes a creation that refuses a
    deleted source.
    """
    document = models.Document
    ids = await _closure(db, workspace_name, [conclusion_id])
    while True:
        await db.execute(
            select(document.id)
            .where(
                document.tenant_id == models.scoped_tenant_id(),
                document.workspace_name == workspace_name,
                document.id == _array(sorted(ids)),
                document.deleted_at.is_(None),
            )
            .order_by(document.id)
            .with_for_update(key_share=True)
        )
        wider = await _closure(db, workspace_name, ids)
        if wider == ids:
            return sorted(ids)
        ids = wider


async def require_deletable_conclusion(
    db: AsyncSession, workspace_name: str, conclusion_id: str
) -> None:
    """Refuse a conclusion a delete has nothing to do with.

    One already deleted is accepted until the reconciler sweeps its row. Deleting a
    list would otherwise fail on each conclusion an earlier delete in it took.

    Raises:
        ResourceNotFoundException: If the workspace has neither a row, live or
            deleted, nor a history copy with this ID
    """
    row = await db.scalar(
        select(models.Document.id).where(
            models.Document.tenant_id == models.scoped_tenant_id(),
            models.Document.workspace_name == workspace_name,
            models.Document.id == conclusion_id,
        )
    )
    if row is None and not await has_conclusion_history(
        db, workspace_name, conclusion_id
    ):
        raise ResourceNotFoundException(
            f"Document {conclusion_id} not found or does not belong to workspace {workspace_name}"
        )


async def soft_delete_conclusions(
    db: AsyncSession, workspace_name: str, conclusion_ids: list[str]
) -> list[tuple[str, str, str]]:
    """Soft-delete the live conclusions among these ids. The caller commits.

    The reconciler then removes their vectors and rows. Rows are locked in id
    order first, as every multi-row writer of documents must.

    Returns:
        The (id, observer, observed) of each conclusion deleted.
    """
    document = models.Document
    tenant_match = document.tenant_id == models.scoped_tenant_id()
    locked_in_order = (
        select(document.id)
        .where(
            tenant_match,
            document.workspace_name == workspace_name,
            document.id == _array(conclusion_ids),
            document.deleted_at.is_(None),
        )
        .order_by(document.id)
        .with_for_update(key_share=True)
    )
    result = await db.execute(
        update(document)
        .where(tenant_match, document.id.in_(locked_in_order))
        .values(deleted_at=func.now())
        .returning(document.id, document.observer, document.observed)
        .execution_options(synchronize_session=False)
    )
    return [(row.id, row.observer, row.observed) for row in result]


async def _count_peer_cards(
    db: AsyncSession, workspace_name: str, conclusion_ids: Iterable[str]
) -> int:
    pairs = await conclusion_pairs(db, workspace_name, conclusion_ids)
    await _bound_statement(db)
    return await count_cards_to_clear(db, workspace_name, pairs)


async def preview_session_deletion(
    db: AsyncSession, workspace_name: str, session_name: str
) -> schemas.DeletionPreview:
    """Count what deleting a session would remove. Writes nothing."""
    async with _bounded(db):
        messages = await _count(
            db,
            models.Message,
            models.Message.workspace_name == workspace_name,
            models.Message.session_name == session_name,
        )
        _, closure = await _session_closure(db, workspace_name, session_name)
        conclusions = await _count_conclusions(
            db, _stored_under_session(workspace_name, session_name), closure
        )
        peer_cards = await _count_peer_cards(db, workspace_name, closure)
    return schemas.DeletionPreview(
        target=schemas.DeletionTarget(type="session", id=session_name),
        would_delete=schemas.DeletionPreviewCounts(
            sessions=1,
            messages=messages,
            conclusions=conclusions,
            peer_cards=peer_cards,
        ),
    )


async def preview_conclusion_deletion(
    db: AsyncSession, workspace_name: str, conclusion_id: str
) -> schemas.DeletionPreview:
    """Count what deleting a conclusion would remove. Writes nothing.

    Raises:
        ResourceNotFoundException: If the delete would
    """
    async with _bounded(db):
        await _bound_statement(db)
        await require_deletable_conclusion(db, workspace_name, conclusion_id)
        closure = await conclusion_closure_ids(db, workspace_name, conclusion_id)
        conclusions = await _count_conclusions(
            db,
            and_(
                models.Document.workspace_name == workspace_name,
                models.Document.id == conclusion_id,
            ),
            closure,
        )
        peer_cards = await _count_peer_cards(db, workspace_name, closure)
    return schemas.DeletionPreview(
        target=schemas.DeletionTarget(type="conclusion", id=conclusion_id),
        would_delete=schemas.DeletionPreviewCounts(
            conclusions=conclusions, peer_cards=peer_cards
        ),
    )


async def preview_workspace_deletion(
    db: AsyncSession, workspace_name: str
) -> schemas.DeletionPreview:
    """Count what deleting a workspace would remove. Writes nothing."""
    async with _bounded(db):
        counts = schemas.DeletionPreviewCounts(
            peers=await _count(
                db, models.Peer, models.Peer.workspace_name == workspace_name
            ),
            sessions=await _count(
                db, models.Session, models.Session.workspace_name == workspace_name
            ),
            messages=await _count(
                db, models.Message, models.Message.workspace_name == workspace_name
            ),
            conclusions=await _count_conclusions(
                db, models.Document.workspace_name == workspace_name
            ),
        )
    return schemas.DeletionPreview(
        target=schemas.DeletionTarget(type="workspace", id=workspace_name),
        would_delete=counts,
    )
