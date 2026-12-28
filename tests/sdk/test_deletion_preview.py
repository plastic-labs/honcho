"""`dry_run` on the SDK's deletes, sync and async."""

import httpx
import pytest

from sdks.python.src.honcho import DeletionPreview
from sdks.python.src.honcho.client import Honcho
from sdks.python.src.honcho.http.exceptions import ConflictError, HonchoError


@pytest.mark.asyncio
async def test_a_dry_run_counts_and_deletes_nothing(
    client_fixture: tuple[Honcho, str],
) -> None:
    honcho, client_type = client_fixture
    if client_type == "async":
        session = await honcho.aio.session("s1")
        alice = await honcho.aio.peer("alice")
        await session.aio.add_messages([alice.message("hi"), alice.message("there")])
        [conclusion] = await alice.conclusions.aio.create(
            [{"content": "Alice says hi", "session_id": "s1"}]
        )
        of_session = await session.aio.delete(dry_run=True)
        of_conclusion = await alice.conclusions.aio.delete(conclusion.id, dry_run=True)
        with pytest.raises(ConflictError) as conflict:
            await honcho.aio.delete_workspace(honcho.workspace_id, dry_run=True)
        remaining = [s.id async for s in await honcho.aio.sessions()]
    else:
        session = honcho.session("s1")
        alice = honcho.peer("alice")
        session.add_messages([alice.message("hi"), alice.message("there")])
        [conclusion] = alice.conclusions.create(
            [{"content": "Alice says hi", "session_id": "s1"}]
        )
        of_session = session.delete(dry_run=True)
        of_conclusion = alice.conclusions.delete(conclusion.id, dry_run=True)
        with pytest.raises(ConflictError) as conflict:
            honcho.delete_workspace(honcho.workspace_id, dry_run=True)
        remaining = [s.id for s in honcho.sessions()]

    assert isinstance(of_session, DeletionPreview)
    assert (of_session.target.type, of_session.target.id) == ("session", "s1")
    assert of_session.would_delete.sessions == 1
    assert of_session.would_delete.messages == 2
    assert of_session.would_delete.conclusions.by_level == {"explicit": 1}
    assert of_session.would_delete.peers is None
    assert of_conclusion.would_delete.conclusions.total == 1
    assert of_conclusion.would_delete.messages == 0
    body = conflict.value.body
    assert isinstance(body, dict)
    assert body["preview"]["would_delete"]["messages"] == 2
    assert remaining == ["s1"]


def _answering(handler: httpx.MockTransport) -> Honcho:
    return Honcho(
        api_key="k",
        base_url="http://honcho.test",
        workspace_id="ws",
        http_client=httpx.Client(transport=handler),
    )


def test_a_dry_run_never_creates_the_workspace() -> None:
    sent: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append((request.method, request.url.path))
        return httpx.Response(404, json={"detail": "not found"})

    honcho = _answering(httpx.MockTransport(handler))
    with pytest.raises(HonchoError):
        honcho.delete_workspace("ws", dry_run=True)
    assert all(method != "POST" for method, _ in sent)


def test_an_answer_that_is_no_preview_says_the_delete_ran() -> None:
    honcho = _answering(
        httpx.MockTransport(
            lambda _: httpx.Response(202, json={"message": "deleted successfully"})
        )
    )
    with pytest.raises(HonchoError, match="performed the delete"):
        honcho.delete_workspace("ws", dry_run=True)
