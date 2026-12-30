"""An auto workspace's suggestions are refreshed on their own after ingest goes quiet."""

import datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient
from nanoid import generate as generate_nanoid
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.config import settings
from src.deriver.organize_due import has_due_refresh, queue_due_refreshes


def _workspace(client: TestClient) -> str:
    name = f"ws-{generate_nanoid(size=10).replace('_', 'a')}"
    response = client.post("/v3/workspaces", json={"id": name, "auto": True})
    assert response.status_code in (200, 201), response.text
    return name


def _record(n: int, content: str = "Morning!") -> dict[str, Any]:
    return {
        "source": "discord",
        "source_instance": "acme",
        "source_id": f"m{n}",
        "created_at": f"2026-11-04T10:{n:02d}:00Z",
        "container": {"id": "chan", "name": "general"},
        "author": {"id": "u1", "name": "Alex"},
        "content": content,
    }


def _ingest(client: TestClient, workspace: str, *records: dict[str, Any]) -> None:
    response = client.post(
        f"/v3/workspaces/{workspace}/ingest",
        json={"derive": "later", "records": list(records)},
    )
    assert response.status_code == 200, response.text


async def _marks(
    db: AsyncSession, workspace: str
) -> tuple[datetime.datetime | None, datetime.datetime | None]:
    db.expire_all()
    row = (
        await db.execute(
            select(
                models.Workspace.organize_pending_since,
                models.Workspace.organize_changed_at,
            ).where(models.Workspace.name == workspace)
        )
    ).one()
    return row[0], row[1]


async def _backdate(
    db: AsyncSession, workspace: str, *, pending: float, changed: float
) -> None:
    """Move the workspace's marks `pending` and `changed` seconds into the past."""
    now = datetime.datetime.now(datetime.UTC)
    await db.execute(
        update(models.Workspace)
        .where(models.Workspace.name == workspace)
        .values(
            organize_pending_since=now - datetime.timedelta(seconds=pending),
            organize_changed_at=now - datetime.timedelta(seconds=changed),
        )
    )
    await db.commit()


async def _refreshes(db: AsyncSession, workspace: str) -> int:
    return (
        await db.scalar(
            select(func.count(models.QueueItem.id)).where(
                models.QueueItem.workspace_name == workspace,
                models.QueueItem.task_type == "organize",
                models.QueueItem.processed == False,  # noqa: E712
            )
        )
        or 0
    )


@pytest.mark.asyncio
async def test_a_batch_that_changes_records_marks_the_workspace(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    assert await _marks(db_session, workspace) == (None, None)

    _ingest(client, workspace, _record(1))
    first_pending, first_changed = await _marks(db_session, workspace)
    assert first_pending is not None and first_changed is not None
    assert first_changed == first_pending

    # The first change since the last refresh stays; the latest moves.
    _ingest(client, workspace, _record(2, "Lunch?"))
    pending, changed = await _marks(db_session, workspace)
    assert pending == first_pending
    assert changed is not None and changed > first_changed


@pytest.mark.asyncio
async def test_a_batch_of_duplicates_changes_nothing(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    _ingest(client, workspace, _record(1))
    marks = await _marks(db_session, workspace)

    _ingest(client, workspace, _record(1))

    assert await _marks(db_session, workspace) == marks


@pytest.mark.asyncio
async def test_a_quiet_workspace_gets_one_refresh_and_its_marks_clear(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    _ingest(client, workspace, _record(1))
    quiet = settings.ORGANIZER.REFRESH_QUIET_SECONDS
    await _backdate(db_session, workspace, pending=quiet + 60, changed=quiet + 60)
    assert await has_due_refresh(db_session)

    done = await queue_due_refreshes()

    assert done.failed == 0
    assert await _refreshes(db_session, workspace) == 1
    assert await _marks(db_session, workspace) == (None, None)
    # Nothing new came: the next run queues nothing more.
    await queue_due_refreshes()
    assert await _refreshes(db_session, workspace) == 1


@pytest.mark.asyncio
async def test_a_workspace_still_changing_waits_until_the_longest_wait(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    _ingest(client, workspace, _record(1))
    longest = settings.ORGANIZER.REFRESH_MAX_WAIT_SECONDS

    # Changing for a while, but changed just now: not due yet.
    await _backdate(db_session, workspace, pending=longest - 60, changed=0)
    await queue_due_refreshes()
    assert await _refreshes(db_session, workspace) == 0

    # Changing for longer than the longest wait: due, though still changing.
    await _backdate(db_session, workspace, pending=longest + 60, changed=0)
    await queue_due_refreshes()
    assert await _refreshes(db_session, workspace) == 1


@pytest.mark.asyncio
async def test_asking_for_a_refresh_clears_the_marks(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    _ingest(client, workspace, _record(1))

    response = client.post(f"/v3/workspaces/{workspace}/ingest/suggestions/refresh")

    assert response.status_code == 202, response.text
    assert await _marks(db_session, workspace) == (None, None)
    assert await _refreshes(db_session, workspace) == 1


@pytest.mark.asyncio
async def test_with_auto_refresh_off_nothing_is_marked_or_queued(
    client: TestClient, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings.ORGANIZER, "AUTO_REFRESH", False)
    workspace = _workspace(client)
    _ingest(client, workspace, _record(1))
    assert await _marks(db_session, workspace) == (None, None)

    # A workspace marked before it was turned off isn't queued either.
    await _backdate(db_session, workspace, pending=86_400, changed=86_400)
    assert not await has_due_refresh(db_session)
    assert (await queue_due_refreshes()).workspaces == 0
    assert await _refreshes(db_session, workspace) == 0


def test_the_reconciler_queues_due_refreshes_only_when_some_are_due() -> None:
    from src.reconciler.scheduler import RECONCILER_TASKS

    task = RECONCILER_TASKS["enqueue_organize"]
    assert task.has_pending is has_due_refresh
    assert task.payload == {"reconciler_type": "enqueue_organize"}


@pytest.mark.asyncio
async def test_a_batch_that_lands_as_a_refresh_is_queued_keeps_its_mark(
    client: TestClient, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.crud import ingest_refresh
    from src.dependencies import tracked_db
    from src.deriver.enqueue import insert_organize_task as queue

    workspace = _workspace(client)
    _ingest(client, workspace, _record(1))

    async def a_batch_lands(db: AsyncSession, name: str) -> bool:
        queued = await queue(db, name)
        # Committed after the refresh was queued: it may already be reading.
        _ingest(client, workspace, _record(2, "Lunch?"))
        return queued

    monkeypatch.setattr("src.crud.ingest_refresh.insert_organize_task", a_batch_lands)
    async with tracked_db("test") as db:
        assert await ingest_refresh.queue_refresh(db, workspace)
        await db.commit()

    pending, changed = await _marks(db_session, workspace)
    assert pending is not None and changed is not None


@pytest.mark.asyncio
async def test_a_hold_deadline_makes_a_refresh_due(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    past = datetime.datetime.now(datetime.UTC) - datetime.timedelta(minutes=1)
    await db_session.execute(
        update(models.Workspace)
        .where(models.Workspace.name == workspace)
        .values(organize_hold_due_at=past)
    )
    await db_session.commit()
    assert await has_due_refresh(db_session)

    done = await queue_due_refreshes()

    assert done.failed == 0
    assert await _refreshes(db_session, workspace) == 1
    db_session.expire_all()
    # Not cleared before the refresh runs: a failed one must leave a deadline.
    due = await db_session.scalar(
        select(models.Workspace.organize_hold_due_at).where(
            models.Workspace.name == workspace
        )
    )
    assert due is not None and due > datetime.datetime.now(datetime.UTC)


@pytest.mark.asyncio
async def test_due_is_judged_by_the_database_clock(
    client: TestClient, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A deriver host whose clock runs a day ahead finds nothing due early."""
    import types

    from src.crud import ingest_refresh

    workspace = _workspace(client)
    _ingest(client, workspace, _record(1))
    await db_session.execute(
        update(models.Workspace)
        .where(models.Workspace.name == workspace)
        .values(organize_hold_due_at=func.now() + datetime.timedelta(minutes=30))
    )
    await db_session.commit()
    ahead = datetime.datetime.now(datetime.UTC) + datetime.timedelta(days=1)

    class _Ahead(datetime.datetime):
        @classmethod
        def now(cls, tz: datetime.tzinfo | None = None) -> "_Ahead":
            return cls.fromtimestamp(ahead.timestamp(), tz)

    monkeypatch.setattr(
        ingest_refresh,
        "datetime",
        types.SimpleNamespace(
            datetime=_Ahead, timedelta=datetime.timedelta, UTC=datetime.UTC
        ),
    )

    assert not await has_due_refresh(db_session)


@pytest.mark.asyncio
async def test_a_day_long_wait_is_24_hours_across_a_clock_change(
    db_session: AsyncSession,
) -> None:
    """In a zone that changes its clocks, a day of seconds is still 24 hours, not
    a calendar day of 23 or 25."""
    from sqlalchemy import DateTime, literal, text

    from src.crud.ingest_refresh import interval_of_seconds

    await db_session.execute(text("SET LOCAL TIME ZONE 'America/New_York'"))
    # 12:00 EST on 2026-03-07; clocks spring forward that night.
    start = datetime.datetime(2026, 3, 7, 17, 0, tzinfo=datetime.UTC)

    later = await db_session.scalar(
        select(literal(start, DateTime(timezone=True)) + interval_of_seconds(86400))
    )

    assert later == start + datetime.timedelta(hours=24)
