"""
Queue cleanup job.

This module provides a periodic cleanup job that removes old processed queue items
and expired write receipts, and erases the receipts of deleted sessions.
"""

import logging
from datetime import UTC, datetime, timedelta
from typing import Any, cast

from sqlalchemy import CursorResult, delete, select

from src import models
from src.config import settings
from src.crud.write_receipt import delete_expired_receipts, erase_orphaned_receipts
from src.dependencies import service_db

logger = logging.getLogger(__name__)


async def cleanup_queue_items() -> int:
    """
    Delete processed queue items.

    Successfully processed queue items are deleted immediately,
    while errored queue items are deleted after retention window.

    Returns:
        The number of queue items deleted.
    """
    async with service_db("cleanup_queue_items") as db:
        now = datetime.now(UTC)
        error_cutoff = now - timedelta(
            seconds=settings.DERIVER.QUEUE_ERROR_RETENTION_SECONDS
        )

        # Skip rows another transaction holds (a session or workspace deletion
        # deleting the same processed rows) instead of waiting on them: this
        # gets them on a later pass, and a statement that never waits can't be
        # a deadlock partner.
        result = cast(
            CursorResult[Any],
            await db.execute(
                delete(models.QueueItem).where(
                    models.QueueItem.id.in_(
                        select(models.QueueItem.id)
                        .where(
                            models.QueueItem.processed
                            & (
                                models.QueueItem.error.is_(None)
                                | (
                                    models.QueueItem.error.is_not(None)
                                    & (models.QueueItem.created_at < error_cutoff)
                                )
                            )
                        )
                        .with_for_update(skip_locked=True)
                    )
                )
            ),
        )
        await db.commit()
        deleted_count = result.rowcount
        logger.info("Queue cleanup completed, deleted %d items", deleted_count)
        return deleted_count


# Receipts deleted per transaction, so one cleanup never holds a long transaction.
_RECEIPT_CLEANUP_BATCH = 5000


async def cleanup_write_receipts() -> int:
    """Delete write receipts older than DERIVER.RECEIPT_RETENTION_SECONDS.

    Deletes in batches, each in its own transaction, until a batch comes back
    short. A receipt deleted while its work is still pending stops being
    tracked; its work still runs.

    Returns:
        The number of receipts deleted.
    """
    created_before = datetime.now(UTC) - timedelta(
        seconds=settings.DERIVER.RECEIPT_RETENTION_SECONDS
    )
    deleted = 0
    while True:
        async with service_db("cleanup_write_receipts") as db:
            batch = await delete_expired_receipts(
                db, created_before=created_before, limit=_RECEIPT_CLEANUP_BATCH
            )
            await db.commit()
        deleted += batch
        if batch < _RECEIPT_CLEANUP_BATCH:
            break
    if deleted:
        logger.info("Write receipt cleanup deleted %d receipts", deleted)
    return deleted


_RECEIPT_ERASE_BATCH = 1000


async def erase_orphaned_write_receipts() -> int:
    """Erase the write receipts of sessions that no longer exist.

    Deleting a session or a workspace erases its receipts after the deletion
    commits, best effort; this erases the ones that step left. Works through
    them in batches, each in its own transaction, and skips a receipt another
    transaction holds.

    Returns:
        The number of entries erased.
    """
    erased = 0
    after: tuple[str, str] | None = None
    while True:
        async with service_db("erase_orphaned_write_receipts") as db:
            batch, after = await erase_orphaned_receipts(
                db, after=after, limit=_RECEIPT_ERASE_BATCH
            )
            await db.commit()
        erased += batch
        if after is None:
            break
    if erased:
        logger.info(
            "Write receipt cleanup erased %d entries of deleted sessions", erased
        )
    return erased
