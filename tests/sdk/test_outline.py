"""Workspace outlines through the SDK, sync and async."""

import datetime

import pytest

from sdks.python.src.honcho import MessageCreateParams, WorkspaceOutline
from sdks.python.src.honcho.client import Honcho

T0 = datetime.datetime(2026, 1, 2, 3, 4, 5, tzinfo=datetime.UTC)
NAMES = ["ana", "ben", "cleo", "dev"]


@pytest.mark.asyncio
async def test_outline(client_fixture: tuple[Honcho, str]) -> None:
    honcho, client_type = client_fixture
    messages = [
        MessageCreateParams(peer_id="ana", content="hello", created_at=T0),
        MessageCreateParams(
            peer_id="ben", content="hi", created_at=T0 + datetime.timedelta(minutes=1)
        ),
    ]

    default: WorkspaceOutline
    full: WorkspaceOutline
    if client_type == "async":
        session = await honcho.aio.session("launch")
        await session.aio.add_peers(list(NAMES))
        await session.aio.add_messages(messages)
        scope = await honcho.aio.scope("team")
        await scope.aio.add_sessions(["launch"])
        default = await honcho.aio.outline()
        full = await honcho.aio.outline(full=True)
    else:
        session = honcho.session("launch")
        session.add_peers(list(NAMES))
        session.add_messages(messages)
        honcho.scope("team").add_sessions(["launch"])
        default = honcho.outline()
        full = honcho.outline(full=True)

    for outline in (default, full):
        assert isinstance(outline, WorkspaceOutline)
        assert outline.totals.model_dump() == {"peers": 4, "sessions": 1, "scopes": 1}
        assert [peer.id for peer in outline.peers] == ["ben", "ana", "cleo", "dev"]
        assert outline.peers[0].last_message_at == messages[1].created_at
        # has sent nothing
        assert outline.peers[2].last_message_at is None
        assert (outline.scopes[0].id, outline.scopes[0].session_count) == ("team", 1)
        launch = outline.sessions[0]
        assert (launch.id, launch.peer_count, launch.message_count) == ("launch", 4, 2)

    # a few participants by default, all of them in full
    assert default.sessions[0].peer_ids == ["ana", "ben", "cleo"]
    assert full.sessions[0].peer_ids == NAMES
    assert "- launch | peers: ana, ben, cleo, +1 | 2 msgs | " in default.content
    assert (
        "- launch | peers: ana, ben, cleo, dev | 2 msgs | 2026-01-02 03:05:05 UTC"
        in full.content
    )
