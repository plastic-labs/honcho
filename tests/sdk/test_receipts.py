"""Write receipts through the SDK: the id on written messages, reading a
receipt, and waiting for one."""

import datetime
from unittest.mock import patch

import pytest

from sdks.python.src.honcho.api_types import WriteReceipt
from sdks.python.src.honcho.client import Honcho
from sdks.python.src.honcho.http.exceptions import NotFoundError


@pytest.mark.asyncio
async def test_a_write_carries_its_receipt_and_the_session_reads_it(
    client_fixture: tuple[Honcho, str],
):
    honcho_client, client_type = client_fixture
    if client_type == "async":
        session = await honcho_client.aio.session(id="test-receipts")
        alice = await honcho_client.aio.peer(id="alice")
        messages = await session.aio.add_messages(
            [alice.message("one"), alice.message("two")]
        )
    else:
        session = honcho_client.session(id="test-receipts")
        alice = honcho_client.peer(id="alice")
        messages = session.add_messages([alice.message("one"), alice.message("two")])

    receipt_ids = {message.receipt_id for message in messages}
    assert len(receipt_ids) == 1
    receipt_id = receipt_ids.pop()
    assert receipt_id is not None

    if client_type == "async":
        receipt = await session.aio.get_receipt(receipt_id)
        # No deriver runs here, so the work stays pending: the wait gives up
        # and returns what it last read.
        waited = await session.aio.wait_for_receipt(receipt_id, timeout=0.2)
    else:
        receipt = session.get_receipt(receipt_id)
        waited = session.wait_for_receipt(receipt_id, timeout=0.2)

    assert receipt.id == receipt_id
    assert receipt.status == "pending"
    assert [(e.kind, e.observer, e.observed) for e in receipt.entries] == [
        ("representation", "alice", "alice")
    ]
    assert waited.status == "pending"


@pytest.mark.asyncio
async def test_an_unknown_receipt_is_not_found(client_fixture: tuple[Honcho, str]):
    honcho_client, client_type = client_fixture
    if client_type == "async":
        session = await honcho_client.aio.session(id="test-receipts-unknown")
        with pytest.raises(NotFoundError):
            await session.aio.get_receipt("no-such-receipt")
    else:
        session = honcho_client.session(id="test-receipts-unknown")
        with pytest.raises(NotFoundError):
            session.get_receipt("no-such-receipt")


def _receipt(status: str) -> WriteReceipt:
    return WriteReceipt(
        id="r", created_at=datetime.datetime.now(datetime.UTC), status=status
    )


def test_wait_for_receipt_polls_with_backoff_until_it_ends(
    client_fixture: tuple[Honcho, str],
):
    honcho_client, _ = client_fixture
    session = honcho_client.session(id="test-receipts-wait")
    reads = iter([_receipt("pending"), _receipt("pending"), _receipt("applied")])
    sleeps: list[float] = []

    def read(_self: object, _receipt_id: str) -> WriteReceipt:
        return next(reads)

    with (
        patch.object(type(session), "get_receipt", read),
        patch("sdks.python.src.honcho.session.time.sleep", sleeps.append),
    ):
        receipt = session.wait_for_receipt("r", timeout=60)

    assert receipt.status == "applied"
    assert sleeps == [0.5, 1.0]
