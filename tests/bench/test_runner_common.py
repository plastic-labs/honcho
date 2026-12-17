"""How a benchmark item waits for the messages it ingested."""

from __future__ import annotations

import datetime
from types import SimpleNamespace
from typing import Any, cast, final
from unittest.mock import AsyncMock

import pytest
from honcho import Honcho
from honcho.api_types import MessageCreateParams, WriteReceipt, WriteReceiptEntry
from honcho.session import Session

from tests.bench.receipts import WriteFailedError
from tests.bench.runner_common import BaseRunner, ItemContext, RunnerConfig

_NOW = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)


@final
class _Runner(BaseRunner[None]):
    """The base runner with its waits, and none of a benchmark's own steps."""

    def __init__(self, queue_empty: bool = True) -> None:  # pyright: ignore[reportMissingSuperCall]
        self.config: RunnerConfig = RunnerConfig(timeout_seconds=30)
        self.queue_wait: AsyncMock = AsyncMock(return_value=queue_empty)
        self._wait_for_queue_empty = self.queue_wait

    def get_metrics_prefix(self) -> str:
        return "test"

    def load_items(self) -> list[Any]:
        return []

    def get_workspace_id(self, item: Any) -> str:
        return str(item)

    def get_session_id(self, item: Any, workspace_id: str) -> str:
        return f"{workspace_id}_{item}"

    async def setup_peers(self, ctx: ItemContext, item: Any) -> None:
        del ctx, item

    async def setup_session(self, ctx: ItemContext, item: Any) -> None:
        del ctx, item

    async def ingest_messages(self, ctx: ItemContext, item: Any) -> int:
        del ctx, item
        return 0

    def get_dream_observers(self, item: Any) -> list[str]:
        del item
        return []

    async def execute_questions(self, ctx: ItemContext, item: Any) -> None:
        del ctx, item

    def print_summary(self, results: list[None], total_duration: float) -> None:
        del results, total_duration

    def generate_output(self, results: list[None], total_duration: float) -> None:
        del results, total_duration


class _FakeSession:
    """A session whose writes return receipts that end in ``status``.

    ``status=None`` stands for a server that returns no receipt ids.
    """

    def __init__(self, status: str | None) -> None:
        self.id: str = "s1"
        self.status: str | None = status
        self.receipt_waits: list[tuple[str, float]] = []
        self.aio: Any = SimpleNamespace(
            add_messages=self._add_messages, wait_for_receipt=self._wait_for_receipt
        )
        self._writes: int = 0

    async def _add_messages(self, messages: list[Any]) -> list[Any]:
        self._writes += 1
        receipt_id = None if self.status is None else f"r{self._writes}"
        return [SimpleNamespace(receipt_id=receipt_id) for _ in messages]

    async def _wait_for_receipt(self, receipt_id: str, timeout: float) -> WriteReceipt:
        self.receipt_waits.append((receipt_id, timeout))
        status = self.status or "applied"
        return WriteReceipt(
            id=receipt_id,
            created_at=_NOW,
            status=status,
            entries=[
                WriteReceiptEntry(
                    kind="representation",
                    observer="user",
                    observed="user",
                    status=status,
                    error="RuntimeError" if status == "failed" else None,
                )
            ],
        )


async def _ingest(status: str | None, batches: int = 2) -> tuple[ItemContext, Any]:
    fake = _FakeSession(status)
    ctx = ItemContext(
        workspace_id="w",
        honcho_client=cast(Honcho, cast(object, SimpleNamespace())),
        honcho_url="http://localhost:8000",
        session_id="s1",
    )
    for _ in range(batches):
        await ctx.add_messages(
            cast(Session, cast(object, fake)),
            [MessageCreateParams(peer_id="user", content="hello")],
        )
    return ctx, fake


@pytest.mark.asyncio
async def test_ingested_batches_are_waited_on_through_their_receipts() -> None:
    runner = _Runner()
    ctx, session = await _ingest("applied")

    await runner._wait_for_ingest(ctx)  # pyright: ignore[reportPrivateUsage]

    assert [receipt_id for receipt_id, _ in session.receipt_waits] == ["r1", "r2"]
    # The configured timeout, shared by the batches.
    assert all(0 < timeout <= 30 for _, timeout in session.receipt_waits)
    runner.queue_wait.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_batch_whose_work_failed_fails_the_item() -> None:
    runner = _Runner()
    ctx, _ = await _ingest("failed")

    with pytest.raises(WriteFailedError, match="representation user of user"):
        await runner._wait_for_ingest(ctx)  # pyright: ignore[reportPrivateUsage]

    runner.queue_wait.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_server_without_receipts_is_waited_on_by_the_queue() -> None:
    runner = _Runner()
    ctx, session = await _ingest(None)

    await runner._wait_for_ingest(ctx)  # pyright: ignore[reportPrivateUsage]

    assert session.receipt_waits == []
    runner.queue_wait.assert_awaited_once_with(ctx.honcho_client)


@pytest.mark.asyncio
async def test_a_queue_that_does_not_drain_still_times_the_item_out() -> None:
    runner = _Runner(queue_empty=False)
    ctx, _ = await _ingest(None)

    with pytest.raises(TimeoutError, match="Deriver queue timeout after 30s"):
        await runner._wait_for_ingest(ctx)  # pyright: ignore[reportPrivateUsage]
