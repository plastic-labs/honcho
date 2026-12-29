"""`dry_run` on the SDK's deletes, sync and async."""

from typing import Any

import httpx
import pytest

from sdks.python.src.honcho import DeletionPreview, Session
from sdks.python.src.honcho.client import Honcho
from sdks.python.src.honcho.http.exceptions import (
    ConflictError,
    HonchoError,
    NotFoundError,
)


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


def _spec(*parameters: str) -> dict[str, Any]:
    delete = {"parameters": [{"name": name} for name in parameters]}
    return {"paths": {"/v3/workspaces/{workspace_id}": {"delete": delete}}}


def _client(
    openapi: httpx.Response,
    delete: httpx.Response,
    *,
    base_url: str = "http://honcho.test",
) -> tuple[Honcho, list[str]]:
    sent: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(f"{request.method} {request.url.path}")
        return openapi if request.url.path == "/openapi.json" else delete

    honcho = Honcho(
        api_key="k",
        base_url=base_url,
        workspace_id="ws",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        max_retries=0,
    )
    return honcho, sent


@pytest.mark.parametrize(
    "openapi",
    [
        httpx.Response(200, json=_spec("workspace_id")),
        httpx.Response(200, json={}),
        httpx.Response(200, json=["not a spec"]),
        httpx.Response(404, json={"detail": "Not Found"}),
        httpx.Response(500),
    ],
)
def test_no_delete_is_sent_to_a_server_without_dry_run(openapi: httpx.Response) -> None:
    honcho, sent = _client(openapi, httpx.Response(202))
    with pytest.raises(HonchoError) as error:
        honcho.delete_workspace("ws", dry_run=True)
    assert not isinstance(error.value, NotFoundError)
    assert sent == ["GET /openapi.json"]


def test_hosted_honcho_is_not_asked() -> None:
    honcho, sent = _client(
        httpx.Response(404),
        httpx.Response(422, json={"detail": "can't preview"}),
        base_url="https://api.honcho.dev",
    )
    with pytest.raises(HonchoError, match="can't preview"):
        honcho.delete_workspace("ws", dry_run=True)
    assert sent == ["DELETE /v3/workspaces/ws"]


def test_a_dry_run_never_creates_the_workspace() -> None:
    honcho, sent = _client(
        httpx.Response(200, json=_spec("workspace_id", "dry_run")),
        httpx.Response(404, json={"detail": "not found"}),
    )
    with pytest.raises(HonchoError):
        Session("s1", honcho).delete(dry_run=True)
    assert sent == ["GET /openapi.json", "DELETE /v3/workspaces/ws/sessions/s1"]


def test_an_answer_that_is_no_preview_says_the_delete_ran() -> None:
    honcho, _ = _client(
        httpx.Response(200, json=_spec("dry_run")),
        httpx.Response(202, json={"message": "deleted successfully"}),
    )
    with pytest.raises(HonchoError, match="performed the delete"):
        honcho.delete_workspace("ws", dry_run=True)
