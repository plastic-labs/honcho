# pyright: reportPrivateUsage=false
"""Chat is told today's date, so "this week" and "the most recent" mean now."""

import datetime
from unittest.mock import AsyncMock, patch

import pytest

from src.dialectic import core
from src.dialectic.core import DialecticAgent
from src.dialectic.workspace import WorkspaceDialecticAgent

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
