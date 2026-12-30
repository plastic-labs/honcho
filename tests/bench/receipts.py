"""Waiting on write receipts in the test harnesses.

A write's receipt says when that write's background work has ended and whether
any of it failed. A drained queue says neither: it empties when another
writer's work ends too, and a failed work unit leaves it just as empty.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from time import monotonic

from honcho.api_types import WriteReceipt, WriteReceiptEntry
from honcho.message import Message
from honcho.session import Session


class WriteFailedError(RuntimeError):
    """Part of a write's background work ended without a result."""


def _describe(receipt: WriteReceipt, status: str) -> str:
    """The receipt's entries in ``status``, with the error of each that has one."""

    def one(entry: WriteReceiptEntry) -> str:
        what = entry.kind
        if entry.kind == "representation":
            what = f"representation {entry.observer} of {entry.observed}"
        return f"{what} ({entry.error})" if entry.error else what

    return "; ".join(one(entry) for entry in receipt.entries if entry.status == status)


@dataclass
class WriteLog:
    """The message writes a harness has made and not yet waited on.

    ``queue_only`` marks work that no receipt covers: a dream, a scope backfill,
    or a write that came back without a receipt id, which is what a server
    without receipts returns. That work is waited on by the queue draining.
    """

    receipts: list[tuple[Session, str]] = field(default_factory=list)
    queue_only: bool = False

    def record(self, session: Session, messages: Sequence[Message]) -> None:
        """Keep the receipt of one write: the messages it returned share it."""
        receipt_ids = {message.receipt_id for message in messages}
        if None in receipt_ids or not receipt_ids:
            self.queue_only = True
        self.receipts.extend(
            (session, receipt_id) for receipt_id in sorted(filter(None, receipt_ids))
        )

    async def wait(self, timeout: float) -> bool:
        """Wait until the work of every recorded write has ended, then forget them.

        The writes share ``timeout``: each is waited on for what is left of it.

        Returns:
            Whether the caller still has to wait for the queue to drain: there
            was work no receipt covers, or nothing was recorded at all.

        Raises:
            WriteFailedError: Part of a write's work failed
            TimeoutError: A write's work was still pending when the timeout passed
        """
        receipts, self.receipts = self.receipts, []
        wait_for_queue, self.queue_only = self.queue_only or not receipts, False
        deadline = monotonic() + timeout
        for session, receipt_id in receipts:
            receipt = await session.aio.wait_for_receipt(
                receipt_id, timeout=max(0.0, deadline - monotonic())
            )
            if receipt.status == "failed":
                raise WriteFailedError(
                    f"The work of a write to session {session.id} failed (receipt "
                    + f"{receipt.id}): {_describe(receipt, 'failed')}"
                )
            if receipt.status == "pending":
                raise TimeoutError(
                    f"The work of a write to session {session.id} was still pending "
                    + f"after {timeout}s (receipt {receipt.id}): "
                    + _describe(receipt, "pending")
                )
        return wait_for_queue
