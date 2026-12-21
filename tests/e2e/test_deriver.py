"""The deriver end to end: real API and deriver processes, mock model provider.

The mock's text is synthetic, so these assert on what the pipeline reports
(write receipts, ingest status, the queue, the CLI's exit) and never on what a
model said. A message containing ``FAIL_SENTINEL`` makes the mock refuse the
model calls that read it, which is how a test makes one write's work fail.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from honcho import Honcho
from honcho.peer import Peer
from honcho.session import Session

from src.mock_provider.chat import FAIL_SENTINEL

WAIT_SECONDS = 90.0


def _session_with_one_peer(honcho: Honcho, name: str) -> tuple[Session, Peer]:
    peer = honcho.peer(f"{name}-peer")
    session = honcho.session(name)
    session.add_peers([peer])
    return session, peer


def _wait_for_queue_to_drain(honcho: Honcho) -> None:
    deadline = time.monotonic() + WAIT_SECONDS
    queue = honcho.queue_status()
    while queue.pending_work_units + queue.in_progress_work_units > 0:
        if time.monotonic() > deadline:
            pytest.fail(f"the queue did not drain in {WAIT_SECONDS:.0f}s: {queue}")
        time.sleep(0.5)
        queue = honcho.queue_status()


def test_a_message_write_is_derived(honcho: Honcho) -> None:
    session, peer = _session_with_one_peer(honcho, "ok")
    messages = session.add_messages(
        [peer.message("I moved to Lisbon last spring."), peer.message("I row.")]
    )
    receipt_id = messages[0].receipt_id
    assert receipt_id is not None

    receipt = session.wait_for_receipt(receipt_id, timeout=WAIT_SECONDS)

    assert receipt.status == "applied", receipt
    assert receipt.entries, "the write queued no work"
    assert {entry.status for entry in receipt.entries} == {"applied"}
    assert any(entry.kind == "representation" for entry in receipt.entries)
    _wait_for_queue_to_drain(honcho)


def test_a_failing_model_call_fails_only_its_write(honcho: Honcho) -> None:
    bad_session, bad_peer = _session_with_one_peer(honcho, "bad")
    good_session, good_peer = _session_with_one_peer(honcho, "good")
    bad = bad_session.add_messages([bad_peer.message(f"note {FAIL_SENTINEL}")])
    good = good_session.add_messages([good_peer.message("I like tea.")])
    assert bad[0].receipt_id is not None
    assert good[0].receipt_id is not None

    bad_receipt = bad_session.wait_for_receipt(bad[0].receipt_id, WAIT_SECONDS)
    good_receipt = good_session.wait_for_receipt(good[0].receipt_id, WAIT_SECONDS)

    assert bad_receipt.status == "failed", bad_receipt
    failed = [entry for entry in bad_receipt.entries if entry.status == "failed"]
    assert any(entry.kind == "representation" for entry in failed), bad_receipt
    assert all(entry.error for entry in failed), bad_receipt
    assert good_receipt.status == "applied", good_receipt
    _wait_for_queue_to_drain(honcho)


# --- ingest ---------------------------------------------------------------------


def _records(container: str, count: int, *, fail: bool) -> list[dict[str, Any]]:
    authors = [("u1", "Alice"), ("u2", "Bob")]
    records: list[dict[str, Any]] = []
    for i in range(count):
        author_id, name = authors[i % len(authors)]
        content = f"{name} in {container}, message {i}: I like hiking."
        if fail and i == count - 1:
            content += f" {FAIL_SENTINEL}"
        records.append(
            {
                "source": "discord",
                "source_instance": "e2e",
                "source_id": f"{container}-{i}",
                "created_at": f"2026-11-04T20:{i:02d}:00Z",
                "container": {"id": container, "name": container},
                "author": {"id": author_id, "name": name},
                "content": content,
            }
        )
    return records


def _honcho_cli() -> list[str]:
    """The CLI from this environment, not whatever `honcho` is first on PATH."""
    found = Path(sys.executable).with_name("honcho")
    if found.exists():
        return [str(found)]
    on_path = shutil.which("honcho")
    if on_path is None:
        pytest.fail(
            "the honcho CLI is not installed (uv sync --dev --all-packages installs it)"
        )
    return [on_path]


def _derive_with_the_cli(api_url: str, workspace_id: str) -> dict[str, Any]:
    """Release the deferred records with `honcho ingest derive --watch`."""
    env = {
        **os.environ,
        "HONCHO_BASE_URL": api_url,
        "HONCHO_WORKSPACE_ID": workspace_id,
        "HONCHO_API_KEY": "e2e-auth-is-off",
        "HONCHO_EXPERIMENTAL": "1",
        "HONCHO_CONFIG_DIR": str(Path(os.environ.get("TMPDIR", "/tmp")) / "e2e-cli"),
    }
    result = subprocess.run(
        [*_honcho_cli(), "ingest", "derive", "--yes", "--watch", "--json"],
        env=env,
        capture_output=True,
        text=True,
        timeout=WAIT_SECONDS * 2,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout)


def test_ingest_derive_watch_settles_every_released_record(
    api_url: str, workspace_id: str
) -> None:
    honcho = Honcho(
        base_url=api_url, workspace_id=workspace_id, auto=True, max_retries=0
    )
    records = _records("ok", 5, fail=False) + _records("bad", 5, fail=True)
    result = honcho.ingest(records, derive="later")
    assert [record.outcome for record in result.records] == ["created"] * 10
    assert honcho.ingest_status().records.deferred == 10

    watched = _derive_with_the_cli(api_url, workspace_id)

    assert watched["released"] == 10
    assert watched["finished"] is True
    counts = honcho.ingest_status().records
    assert counts.deferred == 0
    assert counts.pending == 0
    # The watch says derivation finished only once the queue has drained.
    queue = honcho.queue_status()
    assert queue.pending_work_units + queue.in_progress_work_units == 0

    # A server that splits queued records into derived and failed (and an SDK
    # that reads the split) must account for every record: the "ok" session's
    # five derived, the "bad" session's five failed.
    derived: int | None = getattr(counts, "derived", None)
    failed: int | None = getattr(counts, "failed", None)
    if derived is None or failed is None:
        pytest.skip("this SDK doesn't report derived and failed records")
    assert (counts.queued, derived, failed) == (0, 5, 5), counts
    assert (watched["derived"], watched["failed"]) == (5, 5), watched
