"""What a delete request removes: the counts behind `dry_run`.

The preview and the delete must choose the same rows. A change to what
`delete_session`, `delete_document_by_id` or `delete_workspace` removes belongs
here too; tests/crud/test_deletion_plan.py compares the two.
"""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

from psycopg.errors import QueryCanceled
from sqlalchemy import ColumnElement, func, select
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession

from src import models, schemas
from src.crud.dream_history import has_conclusion_history
from src.exceptions import DeletionPreviewTimeoutError, ResourceNotFoundException
from src.utils.types import DocumentLevel

_PREVIEW_STATEMENT_TIMEOUT_MS = 30_000


@asynccontextmanager
async def _bounded(db: AsyncSession) -> AsyncGenerator[None]:
    """Cap each statement of a preview, so a huge target can't run on unattended.

    `SET LOCAL` needs a transaction, so `db` must not be a read-only session.
    """
    await db.execute(
        select(
            func.set_config(
                "statement_timeout", f"{_PREVIEW_STATEMENT_TIMEOUT_MS}ms", True
            )
        )
    )
    try:
        yield
    except DBAPIError as e:
        if isinstance(e.orig, QueryCanceled):
            raise DeletionPreviewTimeoutError() from e
        raise


async def _count(db: AsyncSession, model: Any, *conditions: ColumnElement[bool]) -> int:
    # select_from names the model, so the tenant predicate hook applies.
    return int(
        await db.scalar(select(func.count()).select_from(model).where(*conditions)) or 0
    )


async def _count_conclusions(
    db: AsyncSession, *conditions: ColumnElement[bool]
) -> schemas.DeletionPreviewConclusions:
    rows = await db.execute(
        select(models.Document.level, func.count())
        .where(
            models.Document.tenant_id == models.scoped_tenant_id(),
            models.Document.deleted_at.is_(None),
            *conditions,
        )
        .group_by(models.Document.level)
    )
    by_level: dict[DocumentLevel, int] = {
        level: count for level, count in rows.tuples()
    }
    total = sum(by_level.values())
    return schemas.DeletionPreviewConclusions(
        total=total, direct=total, derived=0, by_level=by_level
    )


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
            models.Document.workspace_name == workspace_name,
            models.Document.session_name == session_name,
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
            models.Document.workspace_name == workspace_name,
            models.Document.id == conclusion_id,
        )
        # The delete also accepts a conclusion a dream already removed, to erase
        # the copy history kept. That removes no live conclusion, so it counts 0.
        if conclusions.total == 0 and not await has_conclusion_history(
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
