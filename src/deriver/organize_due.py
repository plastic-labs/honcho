"""Queue the suggestion refreshes that have come due (`crud.ingest_refresh`).

A reconciler task: the scheduler queues it only when some workspace is due
(`has_due_refresh`), and the deriver runs `queue_due_refreshes`. Workspaces are
found across tenants on the service session (read only), then each refresh is
queued on a session bound to its own tenant, so the writes run under RLS. One
failing workspace is logged and doesn't stop the others.
"""

import logging
from dataclasses import dataclass

from sqlalchemy import exists, func, select, tuple_
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.config import settings
from src.crud.ingest_refresh import queue_refresh, refresh_due_clause
from src.dependencies import service_db, tracked_db

logger = logging.getLogger(__name__)

# Workspaces one run queues; the rest wait for the next run, a minute later.
_BATCH = 500


async def has_due_refresh(db: AsyncSession) -> bool:
    """Whether any workspace's suggestions are due for a refresh."""
    if not settings.ORGANIZER.AUTO_REFRESH:
        return False
    return bool(await db.scalar(select(exists().where(refresh_due_clause()))))


@dataclass
class DueRefreshes:
    """What one run did."""

    workspaces: int = 0
    queued: int = 0
    failed: int = 0


async def queue_due_refreshes() -> DueRefreshes:
    """Queue a refresh for each workspace that is due, oldest change first."""
    result = DueRefreshes()
    if not settings.ORGANIZER.AUTO_REFRESH:
        return result
    workspace = models.Workspace
    statement = (
        select(workspace.tenant_id, workspace.name)
        .where(refresh_due_clause())
        .order_by(
            func.coalesce(
                workspace.organize_pending_since, workspace.organize_hold_due_at
            ),
            tuple_(workspace.tenant_id, workspace.name),
        )
        .limit(_BATCH)
    )
    async with service_db("organize_due.discover", read_only=True) as db:
        due = [(str(t), str(n)) for t, n in (await db.execute(statement)).all()]
    for tenant_id, workspace_name in due:
        result.workspaces += 1
        try:
            async with tracked_db(
                "organize_due.queue",
                tenant_id=tenant_id if settings.MULTI_TENANT else None,
            ) as db:
                result.queued += int(await queue_refresh(db, workspace_name))
                await db.commit()
        except Exception:
            result.failed += 1
            logger.exception(
                "Couldn't queue a suggestion refresh for %s", workspace_name
            )
    return result


__all__ = ["DueRefreshes", "has_due_refresh", "queue_due_refreshes"]
