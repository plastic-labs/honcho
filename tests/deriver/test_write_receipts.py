"""Write receipts: what a message write's queued work covers, and how it ends.

Messages are written through the API, so the receipt is staged by the real
route, and the queue is drained the way the polling loop does it.
"""

import asyncio
import contextlib
import datetime
from collections.abc import Generator
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import httpx2
import pytest
from fastapi.testclient import TestClient
from nanoid import generate as generate_nanoid
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from src import crud, models
from src.config import settings
from src.crud.write_receipt import apply_summary_entry, fail_entries
from src.deriver.queue_manager import QueueManager
from src.llm import HonchoLLMCallResponse
from src.reconciler.queue_cleanup import (
    cleanup_write_receipts,
    erase_orphaned_write_receipts,
)
from src.utils.sanitization import escape_unstorable

MAX_DRAIN_ROUNDS = 50


@pytest.fixture(autouse=True)
def _flush(monkeypatch: pytest.MonkeyPatch) -> None:  # pyright: ignore[reportUnusedFunction]
    # A batch is processed as soon as it is claimed, whatever its token count.
    monkeypatch.setattr(settings.DERIVER, "FLUSH_ENABLED", True)
    monkeypatch.setattr("src.deriver.queue_manager.RETRY_BACKOFF_SECONDS", 0)


@contextlib.contextmanager
def _deriver_returns(
    failed_observers: dict[str, str],
) -> Generator[AsyncMock]:
    """Stand in for the representation batch: no LLM call, these save failures."""
    batch = AsyncMock(return_value=failed_observers)
    with patch("src.deriver.queue_manager.process_representation_batch", batch):
        yield batch


async def _drain() -> None:
    """Claim and process work units until none are claimable, like polling_loop."""
    queue_manager = QueueManager()
    for _ in range(MAX_DRAIN_ROUNDS):
        claimed = await queue_manager.get_and_claim_work_units()
        if not claimed:
            return
        for work_unit_key, aqs_id in claimed.items():
            worker_id = queue_manager.create_worker_id()
            queue_manager.track_worker_work_unit(worker_id, work_unit_key, aqs_id)
            await queue_manager.process_work_unit(work_unit_key, worker_id)
    pytest.fail(f"queue still had claimable work after {MAX_DRAIN_ROUNDS} rounds")


def _create_session(
    client: TestClient,
    workspace: str,
    peers: dict[str, dict[str, Any]],
    configuration: dict[str, Any] | None = None,
) -> str:
    session = str(generate_nanoid())
    body: dict[str, Any] = {"id": session, "peers": peers}
    if configuration is not None:
        body["configuration"] = configuration
    response = client.post(f"/v3/workspaces/{workspace}/sessions", json=body)
    assert response.status_code in (200, 201), response.text
    return session


def _write(
    client: TestClient, workspace: str, session: str, senders: list[str]
) -> list[str]:
    """Write one message per sender; returns their public ids in order."""
    response = client.post(
        f"/v3/workspaces/{workspace}/sessions/{session}/messages",
        json={
            "messages": [
                {"peer_id": sender, "content": f"message {index}"}
                for index, sender in enumerate(senders)
            ]
        },
    )
    assert response.status_code == 201, response.text
    return [message["id"] for message in response.json()]


async def _message_ids(
    db: AsyncSession, workspace: str, public_ids: list[str]
) -> list[int]:
    rows = await db.execute(
        select(models.Message.public_id, models.Message.id).where(
            models.Message.workspace_name == workspace,
            models.Message.public_id.in_(public_ids),
        )
    )
    by_public = dict(rows.tuples().all())
    return [by_public[public_id] for public_id in public_ids]


async def _entries(
    db: AsyncSession, workspace: str, session: str
) -> list[tuple[str, str | None, str | None, int, str, str | None]]:
    """(kind, observer, observed, message id, status, error) of the session's
    receipt entries, in a stable order."""
    await db.rollback()
    session_id = await db.scalar(
        select(models.Session.id).where(
            models.Session.workspace_name == workspace, models.Session.name == session
        )
    )
    entry = models.WriteReceiptEntry
    rows = await db.execute(
        select(
            entry.kind,
            entry.observer,
            entry.observed,
            entry.message_id,
            entry.status,
            entry.error,
        )
        .join(
            models.WriteReceipt,
            (models.WriteReceipt.tenant_id == entry.tenant_id)
            & (models.WriteReceipt.id == entry.receipt_id),
        )
        .where(models.WriteReceipt.session_id == session_id)
        .order_by(entry.kind, entry.observer, entry.observed)
    )
    return list(rows.tuples().all())


@pytest.mark.asyncio
async def test_a_write_gets_one_entry_per_representation_it_queues(
    client: TestClient,
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
) -> None:
    """One entry per (observer, observed) pair, waiting on that pair's last
    message; every queue row of the write names the receipt."""
    workspace = sample_data[0].name
    session = _create_session(
        client, workspace, {"alice": {}, "bob": {"observe_others": True}}
    )

    first, second, third = await _message_ids(
        db_session,
        workspace,
        _write(client, workspace, session, ["alice", "bob", "alice"]),
    )

    assert await _entries(db_session, workspace, session) == [
        ("representation", "alice", "alice", third, "pending", None),
        ("representation", "bob", "alice", third, "pending", None),
        ("representation", "bob", "bob", second, "pending", None),
    ]
    receipt_ids = (
        await db_session.scalars(
            select(models.QueueItem.receipt_id).where(
                models.QueueItem.message_id.in_([first, second, third])
            )
        )
    ).all()
    assert len(receipt_ids) == 3 and len(set(receipt_ids)) == 1
    assert receipt_ids[0] is not None


@pytest.mark.asyncio
async def test_processed_work_applies_its_entries(
    client: TestClient,
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
) -> None:
    workspace = sample_data[0].name
    session = _create_session(
        client, workspace, {"alice": {}, "bob": {"observe_others": True}}
    )
    _write(client, workspace, session, ["alice", "bob", "alice"])

    with _deriver_returns({}):
        await _drain()

    statuses = [row[4] for row in await _entries(db_session, workspace, session)]
    assert statuses == ["applied"] * 3


@pytest.mark.asyncio
async def test_an_observer_whose_save_failed_gets_a_failed_entry(
    client: TestClient,
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
) -> None:
    """A batch counts as done when any observer saved; the receipt still says
    which one didn't."""
    workspace = sample_data[0].name
    session = _create_session(
        client, workspace, {"alice": {}, "bob": {"observe_others": True}}
    )
    _write(client, workspace, session, ["alice", "alice"])

    with _deriver_returns({"bob": "RuntimeError: disk full"}):
        await _drain()

    assert [
        (observer, observed, status, error)
        for _, observer, observed, _, status, error in await _entries(
            db_session, workspace, session
        )
    ] == [
        ("alice", "alice", "applied", None),
        ("bob", "alice", "failed", "RuntimeError: disk full"),
    ]


@pytest.mark.asyncio
async def test_a_terminal_failure_fails_the_entries_of_its_observed_peer(
    client: TestClient,
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
) -> None:
    """An errored row fails its observed peer's entries, for every observer;
    another peer's work in the same write is unaffected."""
    workspace = sample_data[0].name
    session = _create_session(
        client, workspace, {"alice": {}, "bob": {"observe_others": True}}
    )
    _write(client, workspace, session, ["alice", "bob"])

    async def fail_alice(*_args: Any, observed: str, **_kwargs: Any) -> dict[str, str]:
        if observed == "alice":
            raise ValueError("malformed output")
        return {}

    with patch(
        "src.deriver.queue_manager.process_representation_batch", new=fail_alice
    ):
        await _drain()

    assert [
        (observer, observed, status, error)
        for _, observer, observed, _, status, error in await _entries(
            db_session, workspace, session
        )
    ] == [
        ("alice", "alice", "failed", "ValueError: malformed output"),
        ("bob", "alice", "failed", "ValueError: malformed output"),
        ("bob", "bob", "applied", None),
    ]


@pytest.mark.asyncio
async def test_a_transient_failure_leaves_the_entry_pending_until_it_succeeds(
    client: TestClient,
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
) -> None:
    workspace = sample_data[0].name
    session = _create_session(client, workspace, {"alice": {}})
    _write(client, workspace, session, ["alice"])
    queue_manager = QueueManager()

    async def claim_and_process_once() -> None:
        claimed = await queue_manager.get_and_claim_work_units()
        for work_unit_key, aqs_id in claimed.items():
            worker_id = queue_manager.create_worker_id()
            queue_manager.track_worker_work_unit(worker_id, work_unit_key, aqs_id)
            await queue_manager.process_work_unit(work_unit_key, worker_id)

    outage = AsyncMock(side_effect=httpx.ConnectError("upstream unreachable"))
    with patch("src.deriver.queue_manager.process_representation_batch", outage):
        await claim_and_process_once()
    assert outage.await_count == 1
    assert [row[4] for row in await _entries(db_session, workspace, session)] == [
        "pending"
    ]

    with _deriver_returns({}):
        await _drain()
    assert [row[4] for row in await _entries(db_session, workspace, session)] == [
        "applied"
    ]


SUMMARY_EVERY_10 = {
    "summary": {"messages_per_short_summary": 10, "messages_per_long_summary": 20}
}


@pytest.mark.asyncio
async def test_a_saved_summary_applies_its_tier(
    client: TestClient,
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
) -> None:
    """The summary tier is applied in the transaction that saves the summary."""
    workspace = sample_data[0].name
    session = _create_session(client, workspace, {"alice": {}}, SUMMARY_EVERY_10)
    public_ids = _write(client, workspace, session, ["alice"] * 10)
    tenth = (await _message_ids(db_session, workspace, public_ids))[-1]

    assert ("summary_short", None, None, tenth, "pending", None) in await _entries(
        db_session, workspace, session
    )
    summary = HonchoLLMCallResponse(
        content="A real summary.", output_tokens=4, finish_reasons=["stop"]
    )
    with (
        _deriver_returns({}),
        patch(
            "src.utils.summarizer.create_short_summary",
            new=AsyncMock(return_value=summary),
        ),
    ):
        await _drain()

    assert await _entries(db_session, workspace, session) == [
        ("representation", "alice", "alice", tenth, "applied", None),
        ("summary_short", None, None, tenth, "applied", None),
    ]


@pytest.mark.asyncio
async def test_a_summary_that_saved_nothing_fails_its_tier(
    client: TestClient,
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
) -> None:
    """A failed summary call becomes a fallback that is never saved. The queue
    row still completes, so the receipt is where the loss shows."""
    workspace = sample_data[0].name
    session = _create_session(client, workspace, {"alice": {}}, SUMMARY_EVERY_10)
    _write(client, workspace, session, ["alice"] * 10)

    with (
        _deriver_returns({}),
        patch(
            "src.utils.summarizer.create_short_summary",
            new=AsyncMock(side_effect=ValueError("model said no")),
        ),
    ):
        await _drain()

    summary = [row for row in await _entries(db_session, workspace, session)][1]
    assert summary[0] == "summary_short"
    assert summary[4:] == ("failed", "no summary was saved for this message")


@pytest.mark.asyncio
async def test_a_failed_write_leaves_no_receipt(
    client: TestClient,
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
) -> None:
    """The receipt commits with the messages and their queue rows, or not at all."""
    workspace = sample_data[0].name
    session = _create_session(client, workspace, {"alice": {}})

    with (
        patch(
            "src.deriver.enqueue.insert_queue_records_in_transaction",
            new=AsyncMock(side_effect=ValueError("queue insert failed")),
        ),
        pytest.raises(ValueError, match="queue insert failed"),
    ):
        _write(client, workspace, session, ["alice"])

    await db_session.rollback()
    assert await _entries(db_session, workspace, session) == []
    receipts = await db_session.scalar(
        select(models.WriteReceipt.id).where(
            models.WriteReceipt.workspace_name == workspace
        )
    )
    assert receipts is None


@pytest.mark.asyncio
async def test_retention_deletes_old_receipts_and_skips_held_ones(
    client: TestClient,
    db_engine: AsyncEngine,
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
) -> None:
    workspace = sample_data[0].name
    sessions = [_create_session(client, workspace, {"alice": {}}) for _ in range(3)]
    for session in sessions:
        _write(client, workspace, session, ["alice"])
    receipts = {
        session_id: receipt_id
        for receipt_id, session_id in (
            await db_session.execute(
                select(models.WriteReceipt.id, models.WriteReceipt.session_id).where(
                    models.WriteReceipt.workspace_name == workspace
                )
            )
        ).tuples()
    }
    session_ids = dict(
        (
            await db_session.execute(
                select(models.Session.name, models.Session.id).where(
                    models.Session.workspace_name == workspace,
                    models.Session.name.in_(sessions),
                )
            )
        )
        .tuples()
        .all()
    )
    old, held, new = (receipts[session_ids[session]] for session in sessions)
    past = datetime.datetime.now(datetime.UTC) - datetime.timedelta(
        seconds=settings.DERIVER.RECEIPT_RETENTION_SECONDS + 60
    )
    await db_session.execute(
        update(models.WriteReceipt)
        .where(models.WriteReceipt.id.in_([old, held]))
        .values(created_at=past)
    )
    await db_session.commit()

    independent = async_sessionmaker(bind=db_engine, expire_on_commit=False)
    async with independent() as completing:
        # A queue mark that has started completing the held receipt's entries,
        # and not yet committed.
        await fail_entries(
            completing,
            tenant_id=models.instance_tenant_id(),
            task_type="representation",
            errored=[(held, 0)],
            observed="alice",
            error="boom",
        )
        # Without the completion's receipt lock, the cascade waits on the entry.
        assert await asyncio.wait_for(cleanup_write_receipts(), timeout=10) >= 1
        await completing.rollback()

    await db_session.rollback()
    left = set(
        (
            await db_session.scalars(
                select(models.WriteReceipt.id).where(
                    models.WriteReceipt.id.in_([old, held, new])
                )
            )
        ).all()
    )
    assert left == {held, new}
    orphaned = await db_session.scalar(
        select(models.WriteReceiptEntry.id).where(
            models.WriteReceiptEntry.receipt_id == old
        )
    )
    assert orphaned is None, "an expired receipt's entries outlived it"


@pytest.mark.asyncio
async def test_an_observer_its_batch_left_out_gets_a_failed_entry(
    client: TestClient,
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
) -> None:
    """A batch derives for its first row's observers. A later write that added
    an observer can share that batch, and its entry for the new observer must
    not read as applied."""
    workspace = sample_data[0].name
    session = _create_session(client, workspace, {"alice": {}})
    _write(client, workspace, session, ["alice"])
    response = client.post(
        f"/v3/workspaces/{workspace}/sessions/{session}/peers",
        json={"bob": {"observe_others": True}},
    )
    assert response.status_code in (200, 201), response.text
    _write(client, workspace, session, ["alice"])

    with _deriver_returns({}) as batch:
        await _drain()

    assert batch.await_count == 1, "both writes should share one batch"
    assert [
        (observer, observed, status, error)
        for _, observer, observed, _, status, error in await _entries(
            db_session, workspace, session
        )
    ] == [
        ("alice", "alice", "applied", None),
        ("alice", "alice", "applied", None),
        (
            "bob",
            "alice",
            "failed",
            "the batch with this message didn't derive for this observer",
        ),
    ]


@pytest.mark.asyncio
async def test_an_unstorable_save_error_is_escaped(
    client: TestClient,
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
) -> None:
    """A NUL in an observer's error would make Postgres reject the update and
    roll back the queue mark with it."""
    workspace = sample_data[0].name
    session = _create_session(
        client, workspace, {"alice": {}, "bob": {"observe_others": True}}
    )
    _write(client, workspace, session, ["alice"])

    with _deriver_returns({"bob": "bad\x00bytes"}):
        await _drain()

    assert [
        (observer, status, error)
        for _, observer, _, _, status, error in await _entries(
            db_session, workspace, session
        )
    ] == [
        ("alice", "applied", None),
        ("bob", "failed", escape_unstorable("bad\x00bytes")),
    ]


@pytest.mark.asyncio
async def test_a_summary_tier_is_applied_only_when_a_saved_summary_covers_it(
    client: TestClient,
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
) -> None:
    """Applying reads the stored summary, so a save that wrote nothing (its
    session gone mid-call) can't mark the tier applied."""
    workspace = sample_data[0].name
    session = _create_session(client, workspace, {"alice": {}}, SUMMARY_EVERY_10)
    _write(client, workspace, session, ["alice"] * 10)
    await db_session.rollback()
    receipt_id = await db_session.scalar(
        select(models.WriteReceipt.id).where(
            models.WriteReceipt.workspace_name == workspace
        )
    )
    assert receipt_id is not None

    await apply_summary_entry(
        db_session,
        receipt_id=receipt_id,
        kind="summary_short",
        summaries_key="summaries",
        summary_label="honcho_chat_summary_short",
    )
    await db_session.commit()

    summary = [row for row in await _entries(db_session, workspace, session)][1]
    assert summary[0] == "summary_short" and summary[4] == "pending"


@pytest.mark.asyncio
async def test_an_observer_left_out_of_an_earlier_batch_fails_its_entry(
    client: TestClient,
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
) -> None:
    """A write whose messages span two batches: the first batch starts with an
    older row without the new observer and takes one of the write's messages,
    the second has the write's last message. The entry for the new observer
    must not end applied, since a message was never derived for it."""
    workspace = sample_data[0].name
    session = _create_session(client, workspace, {"alice": {}})
    _write(client, workspace, session, ["alice"])
    response = client.post(
        f"/v3/workspaces/{workspace}/sessions/{session}/peers",
        json={"bob": {"observe_others": True}},
    )
    assert response.status_code in (200, 201), response.text
    _write(client, workspace, session, ["alice", "alice"])

    await db_session.rollback()
    items = list(
        (
            await db_session.scalars(
                select(models.QueueItem)
                .where(
                    models.QueueItem.workspace_name == workspace,
                    models.QueueItem.task_type == "representation",
                )
                .order_by(models.QueueItem.id)
            )
        ).all()
    )
    assert [item.payload["observers"] for item in items] == [
        ["alice"],
        ["alice", "bob"],
        ["alice", "bob"],
    ]
    work_unit_key = items[0].work_unit_key
    queue_manager = QueueManager()
    await queue_manager.mark_queue_items_as_processed(
        items[:2], work_unit_key, observers=["alice"]
    )
    await queue_manager.mark_queue_items_as_processed(
        items[2:], work_unit_key, observers=["alice", "bob"]
    )

    assert [
        (observer, status, error)
        for _, observer, _, _, status, error in await _entries(
            db_session, workspace, session
        )
    ] == [
        ("alice", "applied", None),
        ("alice", "applied", None),
        (
            "bob",
            "failed",
            "the batch with this message didn't derive for this observer",
        ),
    ]


@pytest.mark.asyncio
async def test_completions_of_one_receipt_do_not_block_each_other(
    client: TestClient,
    db_engine: AsyncEngine,
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
) -> None:
    """A representation mark and a summary save can complete one receipt at
    once; their receipt locks are key-share and must not wait on each other."""
    workspace = sample_data[0].name
    session = _create_session(client, workspace, {"alice": {}}, SUMMARY_EVERY_10)
    _write(client, workspace, session, ["alice"] * 10)
    await db_session.rollback()
    receipt_id = await db_session.scalar(
        select(models.WriteReceipt.id).where(
            models.WriteReceipt.workspace_name == workspace
        )
    )
    assert receipt_id is not None

    independent = async_sessionmaker(bind=db_engine, expire_on_commit=False)
    async with independent() as first, independent() as second:
        await fail_entries(
            first,
            tenant_id=models.instance_tenant_id(),
            task_type="representation",
            errored=[(receipt_id, 0)],
            observed="alice",
            error="boom",
        )
        await asyncio.wait_for(
            apply_summary_entry(
                second,
                receipt_id=receipt_id,
                kind="summary_short",
                summaries_key="summaries",
                summary_label="honcho_chat_summary_short",
            ),
            timeout=5,
        )
        await first.rollback()
        await second.rollback()


@pytest.mark.asyncio
async def test_ingested_messages_get_a_receipt_their_processing_applies(
    client: TestClient, db_session: AsyncSession
) -> None:
    """The ingest enqueuer stages a receipt for the batch it queues, as the
    message route does for a write."""
    workspace = f"ws-{generate_nanoid(size=10).replace('_', 'a')}"
    response = client.post("/v3/workspaces", json={"id": workspace, "auto": True})
    assert response.status_code in (200, 201), response.text
    session = _create_session(
        client, workspace, {"alice": {}, "bob": {"observe_others": True}}
    )
    response = client.post(
        f"/v3/workspaces/{workspace}/ingest",
        json={
            "records": [
                {
                    "source": "discord",
                    "source_instance": "guild1",
                    "source_id": f"msg-{index}",
                    "created_at": f"2026-11-04T20:4{index}:00Z",
                    "container": {"id": "chan-1", "name": "dev"},
                    "author": {"id": "user-1", "name": "Alice"},
                    "content": f"message {index}",
                    "session_id": session,
                    "peer_id": "alice",
                }
                for index in range(3)
            ]
        },
    )
    assert response.status_code == 200, response.text
    results = response.json()["records"]
    assert {result["derivation"] for result in results} == {"queued"}
    last = max(
        await _message_ids(db_session, workspace, [r["message_id"] for r in results])
    )

    assert await _entries(db_session, workspace, session) == [
        ("representation", "alice", "alice", last, "pending", None),
        ("representation", "bob", "alice", last, "pending", None),
    ]
    receipt_ids = (
        await db_session.scalars(
            select(models.QueueItem.receipt_id).where(
                models.QueueItem.workspace_name == workspace
            )
        )
    ).all()
    assert receipt_ids and None not in receipt_ids and len(set(receipt_ids)) == 1
    # Each ingested record names the receipt of the batch that queued it.
    record_receipts = (
        await db_session.scalars(
            select(models.IngestRecord.receipt_id).where(
                models.IngestRecord.workspace_name == workspace
            )
        )
    ).all()
    assert record_receipts == [receipt_ids[0]] * 3

    with _deriver_returns({}):
        await _drain()

    statuses = [row[4] for row in await _entries(db_session, workspace, session)]
    assert statuses == ["applied", "applied"]


async def _session_id(db: AsyncSession, workspace: str, session: str) -> str:
    session_id = await db.scalar(
        select(models.Session.id).where(
            models.Session.workspace_name == workspace, models.Session.name == session
        )
    )
    assert session_id is not None
    return session_id


async def _entries_of_session_id(
    db: AsyncSession, session_id: str
) -> list[tuple[str | None, str, str | None, bool]]:
    """(observer, status, error, erased) of the entries of a session's receipts,
    found by its stable id, so they can be read after the session is gone."""
    await db.rollback()
    entry = models.WriteReceiptEntry
    rows = await db.execute(
        select(entry.observer, entry.status, entry.error, entry.erased_at)
        .join(
            models.WriteReceipt,
            (models.WriteReceipt.tenant_id == entry.tenant_id)
            & (models.WriteReceipt.id == entry.receipt_id),
        )
        .where(models.WriteReceipt.session_id == session_id)
        .order_by(entry.id)
    )
    return [
        (observer, status, error, erased_at is not None)
        for observer, status, error, erased_at in rows.tuples().all()
    ]


@pytest.mark.asyncio
async def test_deleting_a_session_erases_its_receipts_and_no_others(
    client: TestClient,
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
) -> None:
    """Every entry of the deleted session's receipts is erased, whatever its
    status, and keeps that status; another session's receipts are untouched."""
    workspace = sample_data[0].name
    doomed = _create_session(client, workspace, {"alice": {}})
    kept = _create_session(client, workspace, {"alice": {}})
    _write(client, workspace, doomed, ["alice"])
    _write(client, workspace, kept, ["alice"])
    with _deriver_returns({}):
        await _drain()
    # A second write whose work is still queued when the session is deleted.
    _write(client, workspace, doomed, ["alice"])
    doomed_id = await _session_id(db_session, workspace, doomed)
    kept_id = await _session_id(db_session, workspace, kept)

    await crud.delete_session(db_session, workspace, doomed)

    assert await _entries_of_session_id(db_session, doomed_id) == [
        ("alice", "applied", None, True),
        ("alice", "pending", None, True),
    ]
    assert await _entries_of_session_id(db_session, kept_id) == [
        ("alice", "applied", None, False)
    ]


@pytest.mark.asyncio
async def test_an_erased_entry_is_not_completed_afterwards(
    client: TestClient,
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
) -> None:
    workspace = sample_data[0].name
    session = _create_session(client, workspace, {"alice": {}})
    _write(client, workspace, session, ["alice"])
    session_id = await _session_id(db_session, workspace, session)
    receipt_id = await db_session.scalar(
        select(models.WriteReceipt.id).where(
            models.WriteReceipt.session_id == session_id
        )
    )
    assert receipt_id is not None

    await crud.delete_session(db_session, workspace, session)
    # A queue mark for work that was already running when the session went.
    await fail_entries(
        db_session,
        tenant_id=models.instance_tenant_id(),
        task_type="representation",
        errored=[(receipt_id, 0)],
        observed="alice",
        error="boom",
    )
    await db_session.commit()

    assert await _entries_of_session_id(db_session, session_id) == [
        ("alice", "pending", None, True)
    ]


@pytest.mark.asyncio
async def test_deleting_a_workspace_erases_its_receipts_and_their_errors(
    client: TestClient, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Across batches: one receipt per batch here."""
    monkeypatch.setattr("src.crud.write_receipt._ERASE_BATCH", 1)
    workspace = f"ws-{generate_nanoid(size=10).replace('_', 'a')}"
    response = client.post("/v3/workspaces", json={"id": workspace})
    assert response.status_code in (200, 201), response.text
    first = _create_session(client, workspace, {"alice": {}})
    second = _create_session(client, workspace, {"alice": {}})
    _write(client, workspace, first, ["alice"])
    _write(client, workspace, second, ["alice"])
    with _deriver_returns({}):
        await _drain()
    _write(client, workspace, first, ["alice"])
    session_ids = [
        await _session_id(db_session, workspace, first),
        await _session_id(db_session, workspace, second),
    ]
    pending = await db_session.scalar(
        select(models.WriteReceipt.id)
        .join(
            models.WriteReceiptEntry,
            (models.WriteReceiptEntry.tenant_id == models.WriteReceipt.tenant_id)
            & (models.WriteReceiptEntry.receipt_id == models.WriteReceipt.id),
        )
        .where(
            models.WriteReceipt.session_id == session_ids[0],
            models.WriteReceiptEntry.status == "pending",
        )
    )
    assert pending is not None
    await fail_entries(
        db_session,
        tenant_id=models.instance_tenant_id(),
        task_type="representation",
        errored=[(pending, 0)],
        observed="alice",
        error="something the message said",
    )
    await db_session.commit()

    await crud.delete_workspace(db_session, workspace)

    assert await _entries_of_session_id(db_session, session_ids[0]) == [
        ("alice", "applied", None, True),
        ("alice", "failed", None, True),
    ]
    assert await _entries_of_session_id(db_session, session_ids[1]) == [
        ("alice", "applied", None, True)
    ]


@pytest.mark.asyncio
async def test_erasure_waits_for_a_completion_already_holding_the_receipt(
    client: TestClient,
    db_engine: AsyncEngine,
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
) -> None:
    """The completion commits first and the erasure then marks its entry: the
    entry ends failed and erased, and neither waits on the other forever."""
    workspace = sample_data[0].name
    session = _create_session(client, workspace, {"alice": {}})
    _write(client, workspace, session, ["alice"])
    session_id = await _session_id(db_session, workspace, session)
    receipt_id = await db_session.scalar(
        select(models.WriteReceipt.id).where(
            models.WriteReceipt.session_id == session_id
        )
    )
    assert receipt_id is not None
    await db_session.rollback()

    independent = async_sessionmaker(bind=db_engine, expire_on_commit=False)
    async with independent() as completing, independent() as deleting:
        await fail_entries(
            completing,
            tenant_id=models.instance_tenant_id(),
            task_type="representation",
            errored=[(receipt_id, 0)],
            observed="alice",
            error="boom",
        )
        deletion = asyncio.create_task(
            crud.delete_session(deleting, workspace, session)
        )
        await asyncio.sleep(1)
        assert not deletion.done(), "the erasure didn't wait for the completion"
        await completing.commit()
        await asyncio.wait_for(deletion, timeout=10)

    assert await _entries_of_session_id(db_session, session_id) == [
        ("alice", "failed", None, True)
    ]


async def _delete_session_without_erasing(
    db: AsyncSession, workspace: str, session: str
) -> None:
    """Delete a session while the erasure of its receipts fails."""
    with patch(
        "src.crud.session.erase_deleted_session_receipts",
        AsyncMock(side_effect=RuntimeError("the database went away")),
    ):
        await crud.delete_session(db, workspace, session)


@pytest.mark.asyncio
async def test_the_cleanup_erases_receipts_a_failed_erasure_left(
    client: TestClient,
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every entry the failed erasure left is erased and keeps its status, a
    failed one loses its error text, and a live session's receipts are
    untouched. One receipt per batch here."""
    monkeypatch.setattr("src.reconciler.queue_cleanup._RECEIPT_ERASE_BATCH", 1)
    workspace = sample_data[0].name
    doomed = _create_session(client, workspace, {"alice": {}})
    kept = _create_session(client, workspace, {"alice": {}})
    _write(client, workspace, doomed, ["alice"])
    _write(client, workspace, kept, ["alice"])
    with _deriver_returns({}):
        await _drain()
    doomed_id = await _session_id(db_session, workspace, doomed)
    kept_id = await _session_id(db_session, workspace, kept)
    # Two more writes whose work is still queued when the session is deleted;
    # the second one's work then fails.
    _write(client, workspace, doomed, ["alice"])
    _write(client, workspace, doomed, ["alice"])
    last_receipt = await db_session.scalar(
        select(models.WriteReceipt.id)
        .where(models.WriteReceipt.session_id == doomed_id)
        .order_by(models.WriteReceipt.created_at.desc(), models.WriteReceipt.id.desc())
        .limit(1)
    )
    assert last_receipt is not None
    await fail_entries(
        db_session,
        tenant_id=models.instance_tenant_id(),
        task_type="representation",
        errored=[(last_receipt, 0)],
        observed="alice",
        error="something the message said",
    )
    await db_session.commit()

    await _delete_session_without_erasing(db_session, workspace, doomed)
    left = await _entries_of_session_id(db_session, doomed_id)
    assert sorted(left) == [
        ("alice", "applied", None, False),
        ("alice", "failed", "something the message said", False),
        ("alice", "pending", None, False),
    ]

    assert await erase_orphaned_write_receipts() >= 3

    assert sorted(await _entries_of_session_id(db_session, doomed_id)) == [
        ("alice", "applied", None, True),
        ("alice", "failed", None, True),
        ("alice", "pending", None, True),
    ]
    assert await _entries_of_session_id(db_session, kept_id) == [
        ("alice", "applied", None, False)
    ]
    assert await erase_orphaned_write_receipts() == 0


@pytest.mark.asyncio
async def test_the_cleanup_skips_a_receipt_a_completion_holds(
    client: TestClient,
    db_engine: AsyncEngine,
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
) -> None:
    """It never waits on a completion: the held receipt is left for the next
    run, which erases it once the completion has committed."""
    workspace = sample_data[0].name
    held = _create_session(client, workspace, {"alice": {}})
    free = _create_session(client, workspace, {"alice": {}})
    _write(client, workspace, held, ["alice"])
    _write(client, workspace, free, ["alice"])
    held_id = await _session_id(db_session, workspace, held)
    free_id = await _session_id(db_session, workspace, free)
    held_receipt = await db_session.scalar(
        select(models.WriteReceipt.id).where(models.WriteReceipt.session_id == held_id)
    )
    assert held_receipt is not None
    await _delete_session_without_erasing(db_session, workspace, held)
    await _delete_session_without_erasing(db_session, workspace, free)
    await db_session.rollback()

    independent = async_sessionmaker(bind=db_engine, expire_on_commit=False)
    async with independent() as completing:
        # A queue mark that has started completing the held receipt's entry,
        # and not yet committed.
        await fail_entries(
            completing,
            tenant_id=models.instance_tenant_id(),
            task_type="representation",
            errored=[(held_receipt, 0)],
            observed="alice",
            error="boom",
        )
        assert await asyncio.wait_for(erase_orphaned_write_receipts(), timeout=10) >= 1
        assert await _entries_of_session_id(db_session, free_id) == [
            ("alice", "pending", None, True)
        ]
        assert await _entries_of_session_id(db_session, held_id) == [
            ("alice", "pending", None, False)
        ]
        await completing.commit()

    assert await erase_orphaned_write_receipts() >= 1
    assert await _entries_of_session_id(db_session, held_id) == [
        ("alice", "failed", None, True)
    ]


def _receipt(
    client: TestClient, workspace: str, session: str, receipt_id: str
) -> httpx2.Response:
    return client.get(
        f"/v3/workspaces/{workspace}/sessions/{session}/receipts/{receipt_id}"
    )


def _write_for_receipt(
    client: TestClient, workspace: str, session: str, senders: list[str]
) -> str:
    """Write one message per sender; returns the write's receipt id."""
    response = client.post(
        f"/v3/workspaces/{workspace}/sessions/{session}/messages",
        json={
            "messages": [
                {"peer_id": sender, "content": f"message {index}"}
                for index, sender in enumerate(senders)
            ]
        },
    )
    assert response.status_code == 201, response.text
    receipt_ids = {message["receipt_id"] for message in response.json()}
    assert len(receipt_ids) == 1
    receipt_id = receipt_ids.pop()
    assert receipt_id
    return receipt_id


@pytest.mark.asyncio
async def test_a_write_returns_its_receipt_and_the_route_reads_it(
    client: TestClient,
    sample_data: tuple[models.Workspace, models.Peer],
) -> None:
    workspace = sample_data[0].name
    session = _create_session(
        client, workspace, {"alice": {}, "bob": {"observe_others": True}}
    )
    receipt_id = _write_for_receipt(client, workspace, session, ["alice"])

    response = _receipt(client, workspace, session, receipt_id)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["id"] == receipt_id
    assert body["status"] == "pending"
    assert [
        (e["kind"], e["observer"], e["observed"], e["status"], e["erased"])
        for e in body["entries"]
    ] == [
        ("representation", "alice", "alice", "pending", False),
        ("representation", "bob", "alice", "pending", False),
    ]

    with _deriver_returns({}):
        await _drain()

    body = _receipt(client, workspace, session, receipt_id).json()
    assert body["status"] == "applied"
    assert all(e["completed_at"] for e in body["entries"])

    # A read of the messages doesn't carry a receipt.
    listed = client.post(
        f"/v3/workspaces/{workspace}/sessions/{session}/messages/list", json={}
    )
    assert [m["receipt_id"] for m in listed.json()["items"]] == [None]


@pytest.mark.asyncio
async def test_a_receipt_with_a_failed_entry_reads_failed(
    client: TestClient,
    sample_data: tuple[models.Workspace, models.Peer],
) -> None:
    workspace = sample_data[0].name
    session = _create_session(
        client, workspace, {"alice": {}, "bob": {"observe_others": True}}
    )
    receipt_id = _write_for_receipt(client, workspace, session, ["alice"])

    with _deriver_returns({"bob": "RuntimeError: disk full"}):
        await _drain()

    body = _receipt(client, workspace, session, receipt_id).json()
    assert body["status"] == "failed"
    # The route names the exception class only; the message stays internal.
    assert [(e["observer"], e["status"], e["error"]) for e in body["entries"]] == [
        ("alice", "applied", None),
        ("bob", "failed", "RuntimeError"),
    ]


def test_public_error_keeps_only_the_exception_class() -> None:
    from src.crud.write_receipt import public_error

    assert public_error(None) is None
    assert public_error("OperationalError: SELECT secret FROM t") == "OperationalError"
    assert public_error("httpx.HTTPStatusError: 401 key sk-123") == (
        "httpx.HTTPStatusError"
    )
    assert public_error("boom") == "boom"
    assert public_error("no summary was saved for this message") == (
        "no summary was saved for this message"
    )
    assert public_error("something the message said: x") == "the work failed"
    assert public_error("") == "the work failed"


@pytest.mark.asyncio
async def test_a_write_that_queues_nothing_reads_applied(
    client: TestClient,
    sample_data: tuple[models.Workspace, models.Peer],
) -> None:
    workspace = sample_data[0].name
    session = _create_session(client, workspace, {"alice": {"observe_me": False}})
    receipt_id = _write_for_receipt(client, workspace, session, ["alice"])

    body = _receipt(client, workspace, session, receipt_id).json()
    assert (body["status"], body["entries"]) == ("applied", [])


@pytest.mark.asyncio
async def test_a_receipt_is_read_only_through_its_own_session(
    client: TestClient,
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
) -> None:
    """Another session's name is a 404, and so is a later session that took
    the deleted one's name."""
    workspace = sample_data[0].name
    session = _create_session(client, workspace, {"alice": {}})
    other = _create_session(client, workspace, {"alice": {}})
    receipt_id = _write_for_receipt(client, workspace, session, ["alice"])

    assert _receipt(client, workspace, other, receipt_id).status_code == 404
    assert _receipt(client, workspace, session, "no-such-receipt").status_code == 404

    await crud.delete_session(db_session, workspace, session)
    # No session has the name: the receipt of the deleted one reads erased.
    body = _receipt(client, workspace, session, receipt_id).json()
    assert body["status"] == "erased"
    assert [
        (e["kind"], e["observer"], e["observed"], e["error"], e["erased"])
        for e in body["entries"]
    ] == [("representation", None, None, None, True)]
    # Still not through another session's name.
    assert _receipt(client, workspace, other, receipt_id).status_code == 404

    # A new session under the old name doesn't inherit it.
    response = client.post(
        f"/v3/workspaces/{workspace}/sessions",
        json={"id": session, "peers": {"alice": {}}},
    )
    assert response.status_code in (200, 201), response.text
    assert _receipt(client, workspace, session, receipt_id).status_code == 404
