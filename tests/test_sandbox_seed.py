"""How the sandbox seed script waits for the messages it posts.

sandbox/seed.py is a standalone script (it runs with only the SDK installed), so
it is loaded here by path.
"""

from __future__ import annotations

import datetime
import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from honcho.api_types import WriteReceipt, WriteReceiptEntry

_SEED = Path(__file__).parents[1] / "sandbox" / "seed.py"


@pytest.fixture(scope="module")
def seed() -> ModuleType:
    spec = importlib.util.spec_from_file_location("sandbox_seed", _SEED)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _receipt(status: str, entries: int = 1) -> WriteReceipt:
    return WriteReceipt(
        id="r1",
        created_at=datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC),
        status=status,
        entries=[
            WriteReceiptEntry(
                kind="representation", observer="a", observed="b", status=status
            )
            for _ in range(entries)
        ],
    )


def _posted(receipt_id: str | None) -> list[Any]:
    return [SimpleNamespace(receipt_id=receipt_id) for _ in range(3)]


def test_a_receipt_is_waited_on_instead_of_the_queue(seed: ModuleType) -> None:
    honcho = MagicMock()
    session = MagicMock()
    session.wait_for_receipt.return_value = _receipt("applied")

    seed.wait_for_messages(honcho, session, _posted("r1"))

    session.wait_for_receipt.assert_called_once_with(
        "r1", timeout=seed.DRAIN_TIMEOUT_SECONDS
    )
    honcho.queue_status.assert_not_called()


@pytest.mark.parametrize(
    ("receipt", "message"),
    [
        (_receipt("failed"), "work failed"),
        (_receipt("pending"), "still pending"),
        (_receipt("applied", entries=0), "queued no work"),
    ],
    ids=["failed", "pending", "nothing-queued"],
)
def test_a_write_that_did_not_derive_fails_the_seed(
    seed: ModuleType, receipt: WriteReceipt, message: str
) -> None:
    session = MagicMock()
    session.wait_for_receipt.return_value = receipt

    with pytest.raises(seed.SeedError, match=message):
        seed.wait_for_messages(MagicMock(), session, _posted("r1"))


def test_a_server_without_receipts_is_waited_on_by_the_queue(
    seed: ModuleType,
) -> None:
    honcho = MagicMock()
    honcho.queue_status.return_value = SimpleNamespace(
        pending_work_units=0,
        in_progress_work_units=0,
        completed_work_units=2,
        failed_work_units=0,
    )
    session = MagicMock()

    seed.wait_for_messages(honcho, session, _posted(None))

    session.wait_for_receipt.assert_not_called()
    honcho.queue_status.assert_called_once_with()
