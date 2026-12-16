"""The harnesses' receipt wait (tests/bench/receipts.py) against the real API.

No deriver runs in this suite, so a write that queues work stays pending and a
write that queues none is applied at once: the two ends the wait has to tell
apart without a queue to look at.
"""

from typing import cast

import pytest
from honcho.session import Session

from sdks.python.src.honcho.client import Honcho
from tests.bench.receipts import WriteLog


@pytest.mark.asyncio
async def test_a_write_with_no_work_needs_no_queue_wait(
    honcho_async_test_client: Honcho,
) -> None:
    session = await honcho_async_test_client.aio.session(id="harness-wait-applied")
    alice = await honcho_async_test_client.aio.peer(id="alice")
    messages = await session.aio.add_messages(
        [alice.message("one", configuration={"reasoning": {"enabled": False}})]
    )
    log = WriteLog()
    log.record(cast(Session, cast(object, session)), messages)

    assert len(log.receipts) == 1
    assert await log.wait(5) is False


@pytest.mark.asyncio
async def test_work_that_never_ends_times_out_naming_what_is_pending(
    honcho_async_test_client: Honcho,
) -> None:
    session = await honcho_async_test_client.aio.session(id="harness-wait-pending")
    alice = await honcho_async_test_client.aio.peer(id="alice")
    messages = await session.aio.add_messages([alice.message("one")])
    log = WriteLog()
    log.record(cast(Session, cast(object, session)), messages)

    with pytest.raises(TimeoutError, match="representation alice of alice"):
        await log.wait(0.2)
