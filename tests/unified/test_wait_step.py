"""What a `wait` step waits for: the receipts of the test's writes, or the queue."""

from __future__ import annotations

import datetime
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest
from honcho import Honcho
from honcho.api_types import WriteReceipt, WriteReceiptEntry

from tests.unified import schema
from tests.unified.runner import UnifiedTestExecutor

_NOW = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)
_WRITE: dict[str, Any] = {
    "step_type": "add_messages",
    "session_id": "s1",
    "messages": [
        {"peer_id": "alice", "content": "one"},
        {"peer_id": "alice", "content": "two"},
    ],
}
_WAIT: dict[str, Any] = {"step_type": "wait", "target": "queue_empty", "timeout": 30}


class _FakeHoncho:
    """A client whose writes return receipts that end in ``status``.

    ``status=None`` stands for a server that returns no receipt ids.
    """

    def __init__(self, status: str | None = "applied") -> None:
        self.status: str | None = status
        self.writes: int = 0
        self.receipt_waits: list[str] = []
        self.aio: Any = SimpleNamespace(
            session=self._session,
            peer=self._peer,
            schedule_dream=AsyncMock(),
        )

    async def _session(self, id: str, **_: Any) -> Any:
        return SimpleNamespace(
            id=id,
            aio=SimpleNamespace(
                add_messages=self._add_messages,
                wait_for_receipt=self._wait_for_receipt,
            ),
        )

    async def _peer(self, id: str) -> Any:
        def message(content: str, **_: Any) -> Any:
            return SimpleNamespace(peer_id=id, content=content)

        return SimpleNamespace(message=message)

    async def _add_messages(self, messages: list[Any]) -> list[Any]:
        self.writes += 1
        receipt_id = None if self.status is None else f"r{self.writes}"
        return [SimpleNamespace(receipt_id=receipt_id) for _ in messages]

    async def _wait_for_receipt(self, receipt_id: str, timeout: float) -> WriteReceipt:
        del timeout
        self.receipt_waits.append(receipt_id)
        return WriteReceipt(
            id=receipt_id,
            created_at=_NOW,
            status=self.status or "applied",
            entries=[
                WriteReceiptEntry(
                    kind="representation",
                    observer="alice",
                    observed="alice",
                    status=self.status or "applied",
                    error="RuntimeError" if self.status == "failed" else None,
                )
            ],
        )


def _executor(honcho: _FakeHoncho) -> tuple[UnifiedTestExecutor, AsyncMock]:
    executor = UnifiedTestExecutor(cast(Honcho, cast(object, honcho)), None)
    queue_wait = AsyncMock()
    executor.wait_for_queue = queue_wait
    return executor, queue_wait


def _test(*steps: dict[str, Any]) -> schema.TestDefinition:
    return schema.TestDefinition.model_validate({"steps": list(steps)})


@pytest.mark.asyncio
async def test_a_wait_after_writes_waits_on_their_receipts_not_the_queue() -> None:
    honcho = _FakeHoncho()
    executor, queue_wait = _executor(honcho)

    failure = await executor.execute(_test(_WRITE, _WRITE, _WAIT), "case")

    assert failure is None
    assert honcho.receipt_waits == ["r1", "r2"]
    queue_wait.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_write_whose_work_failed_fails_the_wait_step() -> None:
    honcho = _FakeHoncho(status="failed")
    executor, queue_wait = _executor(honcho)

    failure = await executor.execute(_test(_WRITE, _WAIT), "case")

    assert failure is not None
    assert (failure.step_index, failure.step_type) == (2, "wait")
    assert "representation alice of alice (RuntimeError)" in failure.message
    queue_wait.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_dream_still_waits_for_the_queue() -> None:
    honcho = _FakeHoncho()
    executor, queue_wait = _executor(honcho)
    dream: dict[str, Any] = {
        "step_type": "schedule_dream",
        "observer": "alice",
        "session_id": "s1",
        "dream_type": "omni",
    }

    failure = await executor.execute(_test(_WRITE, dream, _WAIT), "case")

    assert failure is None, failure
    # The write is still checked through its receipt first.
    assert honcho.receipt_waits == ["r1"]
    queue_wait.assert_awaited_once_with(30)


@pytest.mark.asyncio
async def test_a_scope_backfill_still_waits_for_the_queue() -> None:
    honcho = _FakeHoncho()
    executor, queue_wait = _executor(honcho)
    executor._request = AsyncMock()  # pyright: ignore[reportPrivateUsage]
    scope: dict[str, Any] = {
        "step_type": "create_scope",
        "scope_id": "team",
        "session_ids": ["s1"],
    }

    failure = await executor.execute(_test(scope, _WRITE, _WAIT), "case")

    assert failure is None, failure
    assert honcho.receipt_waits == ["r1"]
    queue_wait.assert_awaited_once_with(30)


@pytest.mark.asyncio
async def test_a_wait_with_no_receipt_to_read_waits_for_the_queue() -> None:
    # Nothing written before the wait.
    executor, queue_wait = _executor(_FakeHoncho())
    assert await executor.execute(_test(_WAIT), "case") is None
    queue_wait.assert_awaited_once_with(30)

    # A server that returns no receipt ids.
    honcho = _FakeHoncho(status=None)
    executor, queue_wait = _executor(honcho)
    assert await executor.execute(_test(_WRITE, _WAIT), "case") is None
    assert honcho.receipt_waits == []
    queue_wait.assert_awaited_once_with(30)


@pytest.mark.asyncio
async def test_each_wait_covers_only_what_came_since_the_last_one() -> None:
    honcho = _FakeHoncho()
    executor, queue_wait = _executor(honcho)

    assert await executor.execute(_test(_WRITE, _WAIT, _WRITE, _WAIT), "case") is None
    assert honcho.receipt_waits == ["r1", "r2"]

    # A second test on the same executor starts with nothing recorded.
    honcho.receipt_waits.clear()
    assert await executor.execute(_test(_WAIT), "next case") is None
    assert honcho.receipt_waits == []
    queue_wait.assert_awaited_once_with(30)
