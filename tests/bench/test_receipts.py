"""How the harnesses wait on the receipts of the writes they make."""

from __future__ import annotations

import datetime
from types import SimpleNamespace
from typing import Any, cast

import pytest
from honcho.api_types import WriteReceipt, WriteReceiptEntry
from honcho.message import Message
from honcho.session import Session

from tests.bench.receipts import WriteFailedError, WriteLog

_NOW = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)


def _receipt(receipt_id: str, *entries: WriteReceiptEntry) -> WriteReceipt:
    statuses = {entry.status for entry in entries}
    status = next(
        (status for status in ("pending", "failed") if status in statuses), "applied"
    )
    return WriteReceipt(
        id=receipt_id, created_at=_NOW, status=status, entries=list(entries)
    )


def _representation(status: str, error: str | None = None) -> WriteReceiptEntry:
    return WriteReceiptEntry(
        kind="representation",
        observer="bob",
        observed="alice",
        status=status,
        error=error,
    )


class _FakeSession:
    """A session whose receipts end the way the test says."""

    def __init__(self, receipts: dict[str, WriteReceipt]) -> None:
        self.id: str = "s1"
        self.waits: list[tuple[str, float]] = []
        self.aio: Any = SimpleNamespace(wait_for_receipt=self._wait)
        self._receipts: dict[str, WriteReceipt] = receipts

    async def _wait(self, receipt_id: str, timeout: float) -> WriteReceipt:
        self.waits.append((receipt_id, timeout))
        return self._receipts[receipt_id]


def _session(receipts: dict[str, WriteReceipt]) -> tuple[Session, _FakeSession]:
    fake = _FakeSession(receipts)
    return cast(Session, cast(object, fake)), fake


def _messages(*receipt_ids: str | None) -> list[Message]:
    return [
        cast(Message, cast(object, SimpleNamespace(receipt_id=receipt_id)))
        for receipt_id in receipt_ids
    ]


@pytest.mark.asyncio
async def test_a_write_is_waited_on_once_through_its_receipt() -> None:
    session, fake = _session({"r1": _receipt("r1", _representation("applied"))})
    log = WriteLog()
    # Every message a write returns carries the same receipt id.
    log.record(session, _messages("r1", "r1", "r1"))

    assert await log.wait(60) is False

    assert [receipt_id for receipt_id, _ in fake.waits] == ["r1"]
    assert log.receipts == []


@pytest.mark.asyncio
async def test_a_failed_receipt_raises_naming_what_failed() -> None:
    session, _ = _session(
        {
            "r1": _receipt(
                "r1",
                _representation("applied"),
                _representation("failed", "RuntimeError"),
                WriteReceiptEntry(kind="summary_short", status="failed"),
            )
        }
    )
    log = WriteLog()
    log.record(session, _messages("r1"))

    with pytest.raises(WriteFailedError) as failure:
        await log.wait(60)

    message = str(failure.value)
    assert "receipt r1" in message
    assert "representation bob of alice (RuntimeError)" in message
    assert "summary_short" in message


@pytest.mark.asyncio
async def test_a_receipt_still_pending_at_the_timeout_raises() -> None:
    session, _ = _session({"r1": _receipt("r1", _representation("pending"))})
    log = WriteLog()
    log.record(session, _messages("r1"))

    with pytest.raises(TimeoutError, match="representation bob of alice"):
        await log.wait(5)


@pytest.mark.asyncio
async def test_the_writes_share_one_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = iter([100.0, 100.0, 140.0, 175.0])
    monkeypatch.setattr("tests.bench.receipts.monotonic", lambda: next(clock))
    session, fake = _session(
        {name: _receipt(name, _representation("applied")) for name in ("a", "b", "c")}
    )
    log = WriteLog()
    for name in ("a", "b", "c"):
        log.record(session, _messages(name))

    await log.wait(60)

    # 60 s in all: the whole of it, then what the earlier waits left, never
    # less than one read.
    assert fake.waits == [("a", 60.0), ("b", 20.0), ("c", 0.0)]


@pytest.mark.asyncio
async def test_work_no_receipt_covers_is_left_to_the_queue() -> None:
    session, fake = _session({"r1": _receipt("r1", _representation("applied"))})

    nothing_written = WriteLog()
    assert await nothing_written.wait(60) is True

    # A server without receipts returns messages with no receipt id.
    unreceipted = WriteLog()
    unreceipted.record(session, _messages(None, None))
    assert await unreceipted.wait(60) is True
    assert fake.waits == []

    mixed = WriteLog()
    mixed.record(session, _messages("r1"))
    mixed.queue_only = True
    assert await mixed.wait(60) is True
    assert [receipt_id for receipt_id, _ in fake.waits] == ["r1"]

    # The next wait starts from nothing recorded.
    assert mixed.queue_only is False
