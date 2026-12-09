"""When an auto workspace's suggestions are due for a refresh on their own.

An ingest batch that changes the workspace's records (creates, edits or
deletes one) marks it (`mark_refresh_due`): `organize_pending_since` keeps the
first change since the last queued refresh, `organize_changed_at` the latest.
A refresh is due once no change has come for `ORGANIZER_REFRESH_QUIET_SECONDS`,
so an import of many batches gets one refresh at its end, or once changes have
kept coming for `ORGANIZER_REFRESH_MAX_WAIT_SECONDS`, so a source followed live
still gets one now and then. Queueing a refresh, on its own or when asked for,
clears both (`queue_refresh`): the refresh reads the workspace as it is when it
runs, so it covers every change committed before then.

A refresh after the dry run also settles accounts held for review
(`organizer.run.settle_held`) and records when the next one's hold window ends
(`set_hold_due`, `workspaces.organize_hold_due_at`): a refresh comes due then
too, even with no new records. Queueing one moves it out by
`ORGANIZER_REFRESH_MAX_WAIT_SECONDS`, until the refresh writes the real one,
so a refresh that fails leaves a deadline and another comes due.

The batch marks the workspace last, just before it commits. The only other
writer of the workspace row is the end of the dry run, which holds the
exclusive workspace fence and so never runs beside a batch, and a batch takes
nothing after the mark, so no lock cycle can form through it.

Experimental, like the rest of ingest.
"""

import datetime

from sqlalchemy import (
    ColumnElement,
    Interval,
    and_,
    func,
    literal_column,
    or_,
    select,
    update,
)
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.config import settings
from src.crud.tenant import live_tenant_clause
from src.deriver.enqueue import insert_organize_task


async def mark_refresh_due(
    db: AsyncSession, tenant_id: str, workspace_name: str
) -> None:
    """Note that ingest just changed the workspace's records. Doesn't commit."""
    if not settings.ORGANIZER.AUTO_REFRESH:
        return
    workspace = models.Workspace
    now = func.statement_timestamp()
    await db.execute(
        update(workspace)
        .where(
            workspace.tenant_id == tenant_id,
            workspace.name == workspace_name,
            workspace.auto_enabled_at.is_not(None),
        )
        .values(
            organize_pending_since=func.coalesce(workspace.organize_pending_since, now),
            organize_changed_at=now,
        )
        .execution_options(synchronize_session=False)
    )


async def queue_refresh(db: AsyncSession, workspace_name: str) -> bool:
    """Queue a refresh of the workspace's suggestions and clear its due marker.

    In the caller's transaction; doesn't commit. Returns whether a task was
    inserted: one already waiting covers the same changes, so the marker is
    cleared either way.

    The marker is read before the queue is checked and cleared only if no
    batch has changed it since. A batch it clears committed before the check,
    when any refresh found waiting had not started, so that refresh reads the
    batch; a batch that commits later keeps its marker for the next refresh.
    """
    workspace = models.Workspace
    this_workspace = (
        workspace.tenant_id == models.scoped_tenant_id(),
        workspace.name == workspace_name,
    )
    changed_at = await db.scalar(
        select(workspace.organize_changed_at).where(*this_workspace)
    )
    queued = await insert_organize_task(db, workspace_name)
    # Not cleared: the refresh's `settle_held` writes the real deadline. Until
    # then it moves out by the longest wait, so a refresh that fails first
    # leaves a deadline that brings another, not none.
    await db.execute(
        update(workspace)
        .where(*this_workspace, workspace.organize_hold_due_at.is_not(None))
        .values(
            organize_hold_due_at=func.statement_timestamp()
            + interval_of_seconds(settings.ORGANIZER.REFRESH_MAX_WAIT_SECONDS)
        )
        .execution_options(synchronize_session=False)
    )
    if changed_at is not None:
        await db.execute(
            update(workspace)
            .where(*this_workspace, workspace.organize_changed_at == changed_at)
            .values(organize_pending_since=None, organize_changed_at=None)
            .execution_options(synchronize_session=False)
        )
    return queued


def interval_of_seconds(seconds: float) -> ColumnElement[datetime.timedelta]:
    """An interval of exactly `seconds`, for the database's clock arithmetic.

    Counted in seconds, never days: a `timedelta` of a day or more binds as
    calendar days, which in a zone that changes its clocks last 23 or 25 hours.
    """
    return literal_column("interval '1 second'", Interval()) * seconds


def refresh_due_clause() -> ColumnElement[bool]:
    """Auto workspaces whose suggestions are due for a refresh on their own.

    Judged by the database's clock, which wrote every timestamp compared here,
    so a deriver host whose clock drifts finds nothing due early or late.
    """
    now = func.statement_timestamp()
    quiet = interval_of_seconds(settings.ORGANIZER.REFRESH_QUIET_SECONDS)
    longest = interval_of_seconds(settings.ORGANIZER.REFRESH_MAX_WAIT_SECONDS)
    workspace = models.Workspace
    return and_(
        workspace.auto_enabled_at.is_not(None),
        workspace.deleted_at.is_(None),
        live_tenant_clause(workspace.tenant_id),
        or_(
            and_(
                workspace.organize_pending_since.is_not(None),
                or_(
                    workspace.organize_changed_at <= now - quiet,
                    workspace.organize_pending_since <= now - longest,
                ),
            ),
            workspace.organize_hold_due_at <= now,
        ),
    )


async def set_hold_due(
    db: AsyncSession, workspace_name: str, due_at: datetime.datetime | None
) -> None:
    """When the workspace's next held account's hold window ends, or None. Doesn't commit."""
    workspace = models.Workspace
    await db.execute(
        update(workspace)
        .where(
            workspace.tenant_id == models.scoped_tenant_id(),
            workspace.name == workspace_name,
        )
        .values(organize_hold_due_at=due_at)
        .execution_options(synchronize_session=False)
    )


__all__ = ["mark_refresh_due", "queue_refresh", "refresh_due_clause", "set_hold_due"]
