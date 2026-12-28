"""What a delete request removes: the conclusions it reaches, and the counts behind `dry_run`.

The preview and the delete must choose the same rows. A change to what
`delete_session`, `delete_document_by_id` or `delete_workspace` removes belongs
here too; tests/crud/test_deletion_plan.py compares the two.

Only deletes a user asks for follow derivations. The dreamer's own
(`delete_documents`) must not: it often replaces a conclusion whose derivations
still hold.
"""

import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

from psycopg.errors import QueryCanceled
from sqlalchemy import (
    CTE,
    ColumnElement,
    Select,
    and_,
    any_,
    case,
    cast,
    func,
    literal_column,
    or_,
    select,
    text,
    union_all,
    update,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TEXT
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession

from src import models, schemas
from src.crud.dream_history import has_conclusion_history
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
    db: AsyncSession, direct: ColumnElement[bool], closure: CTE | None = None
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
        stmt = stmt.join(closure, closure.c.id == document.id)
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


def _source_edges(workspace_name: str) -> Select[tuple[str, str]]:
    """Every (derived_id, source_id) link recorded in a workspace.

    Links not yet moved out of the documents' JSONB columns are read from there,
    in the order `Document.source_ids` tries them. The filter is the predicate of
    the partial index ix_documents_legacy_sources_pending, written as literals so
    the planner can match it: with nothing left to move, that side costs nothing.
    """
    document = models.Document
    metadata = document.internal_metadata
    pending = (
        select(
            document.id.label("derived_id"),
            func.jsonb_array_elements_text(
                case(
                    *(
                        (func.jsonb_typeof(links) == "array", links)
                        for links in (
                            document.legacy_source_ids,
                            metadata["source_ids"],
                            metadata["premise_ids"],
                        )
                    ),
                    else_=cast(literal_column("'[]'"), JSONB),
                )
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
        .cte("pending_edges")
    )
    source = models.DocumentSource
    edges = union_all(
        select(source.derived_id, source.source_id).where(
            source.tenant_id == models.scoped_tenant_id(),
            source.workspace_name == workspace_name,
        ),
        select(pending.c.derived_id, pending.c.source_id),
    ).subquery("edges")
    return select(edges.c.derived_id, edges.c.source_id)


def _closure(workspace_name: str, seeds: Select[tuple[str]]) -> CTE:
    """The seed conclusions and everything derived from them, at any depth.

    A conclusion is in as soon as one of its sources is, whatever its others are:
    text that states a deleted fact must not outlive it. Soft-deleted
    conclusions are followed too, since what was derived from them still stands.
    """
    edges = _source_edges(workspace_name).subquery("source_edges")
    closure = seeds.cte("closure", recursive=True)
    # UNION, not UNION ALL: it drops ids already found, which ends a cycle.
    return closure.union(
        select(edges.c.derived_id).join(closure, closure.c.id == edges.c.source_id)
    )


def _conclusion_closure(workspace_name: str, conclusion_id: str) -> CTE:
    # The id itself, not its row: a conclusion a dream removed may have none left.
    return _closure(workspace_name, select(cast(conclusion_id, TEXT).label("id")))


async def conclusion_closure_ids(
    db: AsyncSession, workspace_name: str, conclusion_id: str
) -> list[str]:
    """A conclusion's id and those of every conclusion derived from it."""
    closure = _conclusion_closure(workspace_name, conclusion_id)
    return list((await db.scalars(select(closure.c.id))).all())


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
            # One array parameter: an IN list would hit Postgres's parameter limit.
            document.id == any_(cast(conclusion_ids, ARRAY(TEXT))),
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
        conclusions = await _count_conclusions(
            db,
            and_(
                models.Document.workspace_name == workspace_name,
                models.Document.session_name == session_name,
            ),
        )
    return schemas.DeletionPreview(
        target=schemas.DeletionTarget(type="session", id=session_name),
        would_delete=schemas.DeletionPreviewCounts(
            sessions=1, messages=messages, conclusions=conclusions
        ),
    )


async def preview_conclusion_deletion(
    db: AsyncSession, workspace_name: str, conclusion_id: str
) -> schemas.DeletionPreview:
    """Count what deleting a conclusion would remove. Writes nothing.

    Raises:
        ResourceNotFoundException: If the delete would find neither a live
            conclusion nor a history copy with this ID
    """
    async with _bounded(db):
        conclusions = await _count_conclusions(
            db,
            and_(
                models.Document.workspace_name == workspace_name,
                models.Document.id == conclusion_id,
            ),
            _conclusion_closure(workspace_name, conclusion_id),
        )
        # The delete also accepts a conclusion a dream already removed, to erase
        # the copy history kept. That one isn't live, so `direct` is 0.
        if conclusions.direct == 0 and not await has_conclusion_history(
            db, workspace_name, conclusion_id
        ):
            raise ResourceNotFoundException(
                f"Document {conclusion_id} not found or does not belong to workspace {workspace_name}"
            )
    return schemas.DeletionPreview(
        target=schemas.DeletionTarget(type="conclusion", id=conclusion_id),
        would_delete=schemas.DeletionPreviewCounts(conclusions=conclusions),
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
