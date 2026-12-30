# pyright: reportPrivateUsage=false
"""Chat is told today's date, so "this week" and "the most recent" count back
from the time the question is asked: the caller's ``as_of``, else now."""

import datetime
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from src.dialectic import core
from src.dialectic.core import DialecticAgent
from src.dialectic.workspace import WorkspaceDialecticAgent
from src.models import Peer, Workspace

NOW = datetime.datetime(2026, 12, 10, 23, 30, tzinfo=datetime.UTC)


async def _query_message(agent: DialecticAgent) -> str:
    with (
        patch.object(core, "_utc_now", return_value=NOW),
        patch("src.dialectic.core.start_captured_span", return_value=None),
        patch.object(agent, "_initialize_session_history", new=AsyncMock()),
        patch.object(
            agent, "_prefetch_relevant_observations", new=AsyncMock(return_value=None)
        ),
        patch.object(agent, "_create_tool_executor", new=AsyncMock()),
    ):
        await agent._prepare_query(
            "what happened this week?", agent._telemetry_context()
        )
    return str(agent.messages[-1]["content"])


@pytest.mark.asyncio
async def test_peer_chat_is_told_todays_date() -> None:
    agent = DialecticAgent(
        workspace_name="w",
        session_name=None,
        observer="alice",
        observed="alice",
        reasoning_level="low",
    )
    content = await _query_message(agent)
    assert content.startswith("Query: what happened this week?\n")
    assert "Today's date: 2026-12-10 (UTC)" in content


@pytest.mark.asyncio
async def test_workspace_chat_is_told_todays_date() -> None:
    agent = WorkspaceDialecticAgent(workspace_name="w")
    content = await _query_message(agent)
    assert "Today's date: 2026-12-10 (UTC)" in content


def test_the_date_is_not_in_the_cached_system_prompt() -> None:
    # A date there would change the cached prefix every day.
    agent = DialecticAgent(
        workspace_name="w",
        session_name=None,
        observer="alice",
        observed="alice",
        reasoning_level="low",
    )
    assert "Today's date" not in str(agent.messages[0]["content"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("as_of", "expected"),
    [
        (datetime.datetime(2023, 5, 30, 23, 40), "2023-05-30"),
        # 23:40 at UTC-7 is already the next day in UTC.
        (
            datetime.datetime(
                2023,
                5,
                30,
                23,
                40,
                tzinfo=datetime.timezone(-datetime.timedelta(hours=7)),
            ),
            "2023-05-31",
        ),
    ],
)
async def test_as_of_is_the_date_chat_is_told(
    as_of: datetime.datetime, expected: str
) -> None:
    peer_agent = DialecticAgent(
        workspace_name="w",
        session_name=None,
        observer="alice",
        observed="alice",
        reasoning_level="low",
        as_of=as_of,
    )
    workspace_agent = WorkspaceDialecticAgent(workspace_name="w", as_of=as_of)
    for agent in (peer_agent, workspace_agent):
        content = await _query_message(agent)
        assert f"Today's date: {expected} (UTC)" in content
        assert "2026-12-10" not in content


@pytest.mark.parametrize("stream", [False, True])
def test_chat_routes_pass_as_of_through(
    client: TestClient,
    sample_data: tuple[Workspace, Peer],
    mock_llm_call_functions: dict[str, AsyncMock],
    stream: bool,
) -> None:
    workspace, peer = sample_data
    body = {"query": "what happened last week?", "stream": stream}
    expected = datetime.datetime(2023, 5, 30, 23, 40, tzinfo=datetime.UTC)
    suffix = "_stream" if stream else ""

    for url, mock_name in (
        (f"/v3/workspaces/{workspace.name}/peers/{peer.name}/chat", "agentic_chat"),
        (f"/v3/workspaces/{workspace.name}/chat", "workspace_chat"),
    ):
        mock = mock_llm_call_functions[mock_name + suffix]
        mock.reset_mock()
        resp = client.post(url, json={**body, "as_of": "2023-05-30T23:40:00Z"})
        assert resp.status_code == 200, resp.text
        assert mock.call_args.kwargs["as_of"] == expected

        mock.reset_mock()
        resp = client.post(url, json=body)
        assert resp.status_code == 200, resp.text
        assert mock.call_args.kwargs["as_of"] is None
