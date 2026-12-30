from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest

from src import models
from src.deriver import consumer
from src.reconciler import queue_cleanup
from src.schemas import ReconcilerType
from src.utils.queue_payload import ReconcilerPayload


@pytest.mark.asyncio
async def test_cleanup_queue_items_executes_delete_and_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_db = AsyncMock()
    called_operation_names: list[str | None] = []

    @asynccontextmanager
    async def fake_tracked_db(operation_name: str | None = None):
        called_operation_names.append(operation_name)
        yield fake_db

    monkeypatch.setattr(queue_cleanup, "service_db", fake_tracked_db)

    await queue_cleanup.cleanup_queue_items()

    assert called_operation_names == ["cleanup_queue_items"]
    fake_db.execute.assert_awaited_once()
    fake_db.commit.assert_awaited_once()

    delete_stmt = fake_db.execute.await_args.args[0]
    assert delete_stmt.table.name == models.QueueItem.__tablename__
    assert delete_stmt.whereclause is not None


@pytest.mark.asyncio
async def test_the_cleanup_task_runs_every_step_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retention deletes before the erasure looks, so the erasure never works
    on a receipt about to be deleted."""
    ran: list[str] = []

    def step(name: str) -> AsyncMock:
        async def run() -> int:
            ran.append(name)
            return 0

        return AsyncMock(side_effect=run)

    for name in (
        "cleanup_queue_items",
        "cleanup_write_receipts",
        "erase_orphaned_write_receipts",
    ):
        monkeypatch.setattr(consumer, name, step(name))

    await consumer.process_reconciler(
        ReconcilerPayload(reconciler_type=ReconcilerType.CLEANUP_QUEUE)
    )

    assert ran == [
        "cleanup_queue_items",
        "cleanup_write_receipts",
        "erase_orphaned_write_receipts",
    ]
