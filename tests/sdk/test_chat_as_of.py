"""The SDK's `as_of` option on peer and workspace chat, sync and async.

No server: a mock transport records each chat request body, so these pin the
wire shape — `as_of` as an ISO 8601 string when given, no key when not.
"""

import datetime
import json
from typing import Any

import httpx
import pytest
from honcho import Honcho
from honcho.http import AsyncHonchoHTTPClient

BASE_URL = "http://honcho.test"
AS_OF = datetime.datetime(2025, 3, 14, 9, 30, tzinfo=datetime.UTC)
AS_OF_WIRE = "2025-03-14T09:30:00+00:00"
SSE_BODY = (
    'data: {"delta": {"content": "ok"}, "done": false}\n\ndata: {"done": true}\n\n'
)


class ChatRecorder:
    """Answers the workspace and peer get-or-creates and records every chat body."""

    def __init__(self) -> None:
        self.bodies: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        created_at = "2026-01-01T00:00:00Z"
        if request.url.path == "/v3/workspaces":
            return httpx.Response(200, json={"id": "ws", "created_at": created_at})
        if request.url.path == "/v3/workspaces/ws/peers":
            return httpx.Response(
                200,
                json={"id": "alice", "workspace_id": "ws", "created_at": created_at},
            )
        assert request.url.path.endswith("/chat")
        body: dict[str, Any] = json.loads(request.content)
        self.bodies.append(body)
        if body["stream"]:
            return httpx.Response(
                200, text=SSE_BODY, headers={"Content-Type": "text/event-stream"}
            )
        return httpx.Response(200, json={"content": "ok"})

    def as_of_values(self) -> list[str | None]:
        """Each body's `as_of`, or None for a body that has no such key."""
        return [body.get("as_of") for body in self.bodies]


@pytest.fixture
def recorder() -> ChatRecorder:
    return ChatRecorder()


@pytest.fixture
def sdk(recorder: ChatRecorder) -> Honcho:
    client = Honcho(
        workspace_id="ws",
        base_url=BASE_URL,
        http_client=httpx.Client(
            transport=httpx.MockTransport(recorder), base_url=BASE_URL
        ),
    )
    client._async_http = AsyncHonchoHTTPClient(  # pyright: ignore[reportPrivateUsage]
        base_url=BASE_URL,
        api_key=None,
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(recorder), base_url=BASE_URL
        ),
    )
    return client


def test_peer_chat_sends_as_of_only_when_given(sdk: Honcho, recorder: ChatRecorder):
    peer = sdk.peer("alice")

    peer.chat("q", as_of=AS_OF)
    peer.chat("q")

    assert recorder.bodies[0]["as_of"] == AS_OF_WIRE
    assert "as_of" not in recorder.bodies[1]


def test_a_naive_time_is_sent_without_a_timezone(sdk: Honcho, recorder: ChatRecorder):
    # The server reads a time without a timezone as UTC; the SDK passes it on.
    sdk.peer("alice").chat("q", as_of=datetime.datetime(2025, 3, 14, 9, 30))

    assert recorder.bodies[0]["as_of"] == "2025-03-14T09:30:00"


def test_peer_chat_stream_sends_as_of_only_when_given(
    sdk: Honcho, recorder: ChatRecorder
):
    peer = sdk.peer("alice")

    assert "".join(peer.chat_stream("q", as_of=AS_OF)) == "ok"
    assert "".join(peer.chat_stream("q")) == "ok"

    assert recorder.bodies[0]["stream"] is True
    assert recorder.bodies[0]["as_of"] == AS_OF_WIRE
    assert "as_of" not in recorder.bodies[1]


def test_workspace_chat_and_stream_send_as_of_only_when_given(
    sdk: Honcho, recorder: ChatRecorder
):
    sdk.chat("q", as_of=AS_OF)
    sdk.chat("q")
    assert "".join(sdk.chat_stream("q", as_of=AS_OF)) == "ok"
    assert "".join(sdk.chat_stream("q")) == "ok"

    assert recorder.as_of_values() == [AS_OF_WIRE, None, AS_OF_WIRE, None]
    assert "as_of" not in recorder.bodies[1]
    assert "as_of" not in recorder.bodies[3]


@pytest.mark.asyncio
async def test_async_peer_chat_and_stream_send_as_of_only_when_given(
    sdk: Honcho, recorder: ChatRecorder
):
    peer = sdk.peer("alice")

    await peer.aio.chat("q", as_of=AS_OF)
    await peer.aio.chat("q")
    stream = await peer.aio.chat_stream("q", as_of=AS_OF)
    assert [chunk async for chunk in stream] == ["ok"]
    stream = await peer.aio.chat_stream("q")
    assert [chunk async for chunk in stream] == ["ok"]

    assert recorder.as_of_values() == [AS_OF_WIRE, None, AS_OF_WIRE, None]
    assert "as_of" not in recorder.bodies[1]
    assert "as_of" not in recorder.bodies[3]


@pytest.mark.asyncio
async def test_async_workspace_chat_and_stream_send_as_of_only_when_given(
    sdk: Honcho, recorder: ChatRecorder
):
    await sdk.aio.chat("q", as_of=AS_OF)
    await sdk.aio.chat("q")
    stream = await sdk.aio.chat_stream("q", as_of=AS_OF)
    assert [chunk async for chunk in stream] == ["ok"]
    stream = await sdk.aio.chat_stream("q")
    assert [chunk async for chunk in stream] == ["ok"]

    assert recorder.as_of_values() == [AS_OF_WIRE, None, AS_OF_WIRE, None]
    assert "as_of" not in recorder.bodies[1]
    assert "as_of" not in recorder.bodies[3]
