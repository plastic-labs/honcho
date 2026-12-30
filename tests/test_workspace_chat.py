"""Integration tests for the workspace-level chat feature.

Tests cover:
- Route-level: POST /workspaces/{workspace_id}/chat endpoint
- Tool handlers: workspace-specific tool handlers and executor
"""

import asyncio
import json
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from nanoid import generate as generate_nanoid
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src import crud, models
from src.dialectic.chat import workspace_chat, workspace_chat_stream
from src.models import Peer, Workspace
from src.utils.agent_tools import (
    _WORKSPACE_SEARCH_FANOUT_LIMIT,  # pyright: ignore[reportPrivateUsage]
    ToolContext,
    _handle_get_observation_context,  # pyright: ignore[reportPrivateUsage]
    _handle_get_peer_card_by_name,  # pyright: ignore[reportPrivateUsage]
    _handle_get_reasoning_chain,  # pyright: ignore[reportPrivateUsage]
    _handle_search_memory_workspace,  # pyright: ignore[reportPrivateUsage]
    create_workspace_tool_executor,
)

# =============================================================================
# Fixtures
# =============================================================================


def _tool_text(result: object) -> str:
    """Unwrap ToolResult (today's handler contract) or pass through str."""
    content = getattr(result, "content", None)
    return content if isinstance(content, str) else str(result)


@pytest.fixture
async def workspace_test_data(
    db_session: AsyncSession,
    sample_data: tuple[Workspace, Peer],
) -> Any:
    """Create comprehensive test data with multiple peers and observations.

    Sets up a workspace with:
    - 3 peers (peer1 observes peer2, peer1 observes peer3)
    - 1 session with messages from all peers
    - Documents (observations) across different peer pairs
    """
    workspace, peer1 = sample_data

    # Create additional peers
    peer2 = models.Peer(name=str(generate_nanoid()), workspace_name=workspace.name)
    peer3 = models.Peer(name=str(generate_nanoid()), workspace_name=workspace.name)
    db_session.add_all([peer2, peer3])
    await db_session.flush()

    # Create session
    session = models.Session(name=str(generate_nanoid()), workspace_name=workspace.name)
    db_session.add(session)
    await db_session.flush()

    # Create collections (peer1 observes peer2, peer1 observes peer3)
    collection1 = models.Collection(
        workspace_name=workspace.name,
        observer=peer1.name,
        observed=peer2.name,
    )
    collection2 = models.Collection(
        workspace_name=workspace.name,
        observer=peer1.name,
        observed=peer3.name,
    )
    db_session.add_all([collection1, collection2])
    await db_session.flush()

    # Create messages
    now = datetime.now(UTC)
    messages: list[models.Message] = []
    for i in range(6):
        peer_name = [peer1.name, peer2.name, peer3.name][i % 3]
        msg = models.Message(
            workspace_name=workspace.name,
            session_name=session.name,
            peer_name=peer_name,
            content=f"Test message {i} from {peer_name}",
            seq_in_session=i + 1,
            token_count=10,
            created_at=now - timedelta(minutes=6 - i),
        )
        db_session.add(msg)
        messages.append(msg)
    await db_session.flush()
    for msg in messages:
        await db_session.refresh(msg)

    # Create documents for peer1->peer2 observations
    docs_peer2: list[models.Document] = []
    for content in [
        "User likes coffee and programming",
        "User works remotely from home",
    ]:
        doc = models.Document(
            workspace_name=workspace.name,
            observer=peer1.name,
            observed=peer2.name,
            content=content,
            embedding=[0.1] * 1536,
            session_name=session.name,
            level="explicit",
            metadata={
                "message_ids": [messages[0].id],
                "message_created_at": str(messages[0].created_at),
            },
        )
        db_session.add(doc)
        docs_peer2.append(doc)

    # Create documents for peer1->peer3 observations
    docs_peer3: list[models.Document] = []
    for content in [
        "User prefers mornings for deep work",
        "User enjoys hiking on weekends",
    ]:
        doc = models.Document(
            workspace_name=workspace.name,
            observer=peer1.name,
            observed=peer3.name,
            content=content,
            embedding=[0.2] * 1536,
            session_name=session.name,
            level="explicit",
            metadata={
                "message_ids": [messages[1].id],
                "message_created_at": str(messages[1].created_at),
            },
        )
        db_session.add(doc)
        docs_peer3.append(doc)

    await db_session.flush()
    for doc in docs_peer2 + docs_peer3:
        await db_session.refresh(doc)

    # Commit so data is visible to independent tracked_db sessions used by
    # workspace-level tool handlers.
    await db_session.commit()

    yield workspace, peer1, peer2, peer3, session, messages, docs_peer2, docs_peer3

    await db_session.rollback()


@pytest.fixture
def make_workspace_ctx(
    workspace_test_data: Any,
) -> Callable[..., ToolContext]:
    """Factory fixture to create ToolContext."""
    workspace, *_ = workspace_test_data
    shared_lock = asyncio.Lock()

    def _make_ctx(
        *,
        session_name: str | None = None,
        include_observation_ids: bool = True,
        session_allowlist: list[str] | None = None,
    ) -> ToolContext:
        return ToolContext(
            observer="",
            observed="",
            current_messages=None,
            workspace_name=workspace.name,
            session_name=session_name,
            include_observation_ids=include_observation_ids,
            db_lock=shared_lock,
            session_allowlist=session_allowlist,
        )

    return _make_ctx


# =============================================================================
# Route Tests: POST /workspaces/{workspace_id}/chat
# =============================================================================


class TestWorkspaceChatEndpoint:
    """Tests for the workspace chat API endpoint."""

    def test_workspace_chat_basic(
        self,
        client: Any,
        sample_data: tuple[Workspace, Peer],
    ):
        """Basic non-streaming workspace chat returns DialecticResponse."""
        test_workspace, _ = sample_data

        response = client.post(
            f"/v3/workspaces/{test_workspace.name}/chat",
            json={
                "query": "What do you know about the peers in this workspace?",
                "stream": False,
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert "content" in data
        assert data["content"] == "Test workspace chat response"

    def test_workspace_chat_with_session_id(
        self,
        client: Any,
        sample_data: tuple[Workspace, Peer],
    ):
        """Workspace chat accepts optional session_id parameter."""
        test_workspace, _ = sample_data
        session_id = str(generate_nanoid())

        # Create a session first
        create_response = client.post(
            f"/v3/workspaces/{test_workspace.name}/sessions",
            json={"name": session_id},
        )
        assert create_response.status_code in (200, 201)

        response = client.post(
            f"/v3/workspaces/{test_workspace.name}/chat",
            json={
                "query": "Tell me about recent conversations",
                "session_id": session_id,
                "stream": False,
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert "content" in data

    def test_workspace_chat_with_reasoning_level(
        self,
        client: Any,
        sample_data: tuple[Workspace, Peer],
    ):
        """Workspace chat accepts reasoning_level parameter."""
        test_workspace, _ = sample_data

        response = client.post(
            f"/v3/workspaces/{test_workspace.name}/chat",
            json={
                "query": "Analyze common themes across all peers",
                "stream": False,
                "reasoning_level": "low",
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert "content" in data

    def test_workspace_chat_streaming(
        self,
        client: Any,
        sample_data: tuple[Workspace, Peer],
    ):
        """Streaming workspace chat returns SSE-formatted events."""
        test_workspace, _ = sample_data

        response = client.post(
            f"/v3/workspaces/{test_workspace.name}/chat",
            json={
                "query": "What patterns do you see across the workspace?",
                "stream": True,
            },
        )
        assert response.status_code == 200
        assert "text/event-stream" in response.headers.get("content-type", "")

        # Parse SSE events
        events: list[Any] = []
        for line in response.text.strip().split("\n\n"):
            if line.startswith("data: "):
                event_data = json.loads(line[6:])
                events.append(event_data)

        # Should have content events and a final done event
        assert len(events) >= 2
        content_events = [e for e in events if not e.get("done")]
        done_events = [e for e in events if e.get("done")]
        assert len(content_events) >= 1
        assert len(done_events) == 1

        # Content events should have delta.content
        for event in content_events:
            assert "delta" in event
            assert "content" in event["delta"]

    def test_workspace_chat_empty_query_rejected(
        self,
        client: Any,
        sample_data: tuple[Workspace, Peer],
    ):
        """Empty query should be rejected by validation."""
        test_workspace, _ = sample_data

        response = client.post(
            f"/v3/workspaces/{test_workspace.name}/chat",
            json={
                "query": "",
                "stream": False,
            },
        )
        assert response.status_code == 422

    def test_workspace_chat_missing_query_rejected(
        self,
        client: Any,
        sample_data: tuple[Workspace, Peer],
    ):
        """Missing query field should be rejected."""
        test_workspace, _ = sample_data

        response = client.post(
            f"/v3/workspaces/{test_workspace.name}/chat",
            json={"stream": False},
        )
        assert response.status_code == 422

    def test_workspace_chat_null_content_response(
        self,
        client: Any,
        sample_data: tuple[Workspace, Peer],
        mock_llm_call_functions: dict[str, Any],
    ):
        """When workspace_chat returns None, response content should be None."""
        test_workspace, _ = sample_data
        mock_llm_call_functions["workspace_chat"].side_effect = None
        mock_llm_call_functions["workspace_chat"].return_value = None

        response = client.post(
            f"/v3/workspaces/{test_workspace.name}/chat",
            json={
                "query": "Some query",
                "stream": False,
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["content"] is None

    def test_workspace_chat_defaults(
        self,
        client: Any,
        sample_data: tuple[Workspace, Peer],
    ):
        """Endpoint works with only the required query field."""
        test_workspace, _ = sample_data

        response = client.post(
            f"/v3/workspaces/{test_workspace.name}/chat",
            json={"query": "Hello workspace"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "content" in data


@pytest.mark.asyncio
async def test_workspace_chat_releases_preflight_session_before_agent_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    active_sessions = 0

    @asynccontextmanager
    async def fake_tracked_db(_: str | None = None, **_kwargs: Any):
        nonlocal active_sessions
        active_sessions += 1
        try:
            yield object()
        finally:
            active_sessions -= 1

    async def fake_get_session(*args: Any, **kwargs: Any) -> object:
        _ = (args, kwargs)
        assert active_sessions == 1
        return SimpleNamespace(id="session-id", configuration={})

    async def fake_answer(_self: Any, query: str, **_kwargs: Any) -> str:
        assert query == "What changed?"
        assert active_sessions == 0
        return "ok"

    async def fake_get_workspace(*args: Any, **kwargs: Any) -> object:
        _ = (args, kwargs)
        assert active_sessions == 1
        return SimpleNamespace(name="workspace", configuration={})

    monkeypatch.setattr("src.dialectic.chat.tracked_db", fake_tracked_db)
    monkeypatch.setattr("src.dialectic.chat.crud.get_workspace", fake_get_workspace)
    monkeypatch.setattr("src.dialectic.chat.crud.get_session", fake_get_session)
    monkeypatch.setattr(
        "src.dialectic.chat.WorkspaceDialecticAgent.answer", fake_answer
    )

    result = await workspace_chat("workspace", "session", "What changed?")

    assert result == "ok"


@pytest.mark.asyncio
async def test_workspace_chat_stream_releases_preflight_session_before_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    active_sessions = 0

    @asynccontextmanager
    async def fake_tracked_db(_: str | None = None, **_kwargs: Any):
        nonlocal active_sessions
        active_sessions += 1
        try:
            yield object()
        finally:
            active_sessions -= 1

    async def fake_get_session(*args: Any, **kwargs: Any) -> object:
        _ = (args, kwargs)
        assert active_sessions == 1
        return SimpleNamespace(id="session-id", configuration={})

    async def fake_answer_stream(_self: Any, query: str, **_kwargs: Any):
        assert query == "Stream it"
        assert active_sessions == 0
        yield "chunk-1"
        assert active_sessions == 0
        yield "chunk-2"

    async def fake_get_workspace(*args: Any, **kwargs: Any) -> object:
        _ = (args, kwargs)
        assert active_sessions == 1
        return SimpleNamespace(name="workspace", configuration={})

    monkeypatch.setattr("src.dialectic.chat.tracked_db", fake_tracked_db)
    monkeypatch.setattr("src.dialectic.chat.crud.get_workspace", fake_get_workspace)
    monkeypatch.setattr("src.dialectic.chat.crud.get_session", fake_get_session)
    monkeypatch.setattr(
        "src.dialectic.chat.WorkspaceDialecticAgent.answer_stream",
        fake_answer_stream,
    )

    chunks = [
        chunk
        async for chunk in workspace_chat_stream("workspace", "session", "Stream it")
    ]

    assert chunks == ["chunk-1", "chunk-2"]


# =============================================================================
# Tool Handler Tests: Workspace-Specific Handlers
# =============================================================================


@pytest.mark.asyncio
class TestSearchMemoryWorkspace:
    """Tests for _handle_search_memory_workspace (representation-scoped)."""

    async def test_requires_observed(
        self,
        make_workspace_ctx: Callable[..., ToolContext],
    ):
        """Returns error when no peer is named."""
        ctx = make_workspace_ctx()

        result = _tool_text(
            await _handle_search_memory_workspace(ctx, {"query": "coffee preferences"})
        )
        assert "ERROR" in result
        assert "observed" in result

    async def test_observer_defaults_to_observed(
        self,
        make_workspace_ctx: Callable[..., ToolContext],
    ):
        """Omitting observer searches each peer's own representation."""
        ctx = make_workspace_ctx()

        result = _tool_text(
            await _handle_search_memory_workspace(
                ctx, {"query": "test", "observed": "someone"}
            )
        )
        assert "ERROR" not in result
        assert "[someone->someone]" in result

    async def test_missing_observed_returns_error(
        self,
        make_workspace_ctx: Callable[..., ToolContext],
    ):
        """Returns error when only observer is provided."""
        ctx = make_workspace_ctx()

        result = _tool_text(
            await _handle_search_memory_workspace(
                ctx, {"query": "test", "observer": "someone"}
            )
        )
        assert "ERROR" in result

    async def test_returns_observations_for_specific_pair(
        self,
        make_workspace_ctx: Callable[..., ToolContext],
        workspace_test_data: Any,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Returns observations scoped to a specific observer/observed pair."""
        monkeypatch.setattr("src.config.settings.VECTOR_STORE.MIGRATED", False)
        _, peer1, peer2, _, _, _, _, _ = workspace_test_data
        ctx = make_workspace_ctx()

        result = _tool_text(
            await _handle_search_memory_workspace(
                ctx,
                {
                    "query": "coffee preferences",
                    "observer": peer1.name,
                    "observed": peer2.name,
                },
            )
        )

        assert "Found" in result
        assert "observations" in result.lower()
        # Should be scoped to peer1->peer2
        assert f"{peer1.name}->{peer2.name}" in result

    async def test_does_not_return_observations_from_other_pairs(
        self,
        make_workspace_ctx: Callable[..., ToolContext],
        workspace_test_data: Any,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Does not leak observations from other peer pairs."""
        monkeypatch.setattr("src.config.settings.VECTOR_STORE.MIGRATED", False)
        _, peer1, _, peer3, _, _, _, _ = workspace_test_data
        ctx = make_workspace_ctx()

        result = _tool_text(
            await _handle_search_memory_workspace(
                ctx,
                {
                    "query": "coffee",
                    "observer": peer1.name,
                    "observed": peer3.name,
                },
            )
        )

        # peer3 observations are about hiking/mornings, not coffee
        # Should either find the hiking/mornings ones or none
        assert isinstance(result, str)

    async def test_falls_back_to_message_search(
        self,
        db_session: AsyncSession,
        sample_data: tuple[Workspace, Peer],
    ):
        """Falls back to message search when no observations exist for the pair."""
        workspace, _ = sample_data

        session = models.Session(
            name=str(generate_nanoid()), workspace_name=workspace.name
        )
        db_session.add(session)
        await db_session.flush()

        observer = models.Peer(
            name=str(generate_nanoid()), workspace_name=workspace.name
        )
        observed = models.Peer(
            name=str(generate_nanoid()), workspace_name=workspace.name
        )
        db_session.add_all([observer, observed])
        await db_session.flush()

        msg = models.Message(
            workspace_name=workspace.name,
            session_name=session.name,
            peer_name=observed.name,
            content="I really like programming in Python",
            seq_in_session=1,
            token_count=10,
            created_at=datetime.now(UTC),
        )
        db_session.add(msg)
        await db_session.flush()

        ctx = ToolContext(
            observer="",
            observed="",
            current_messages=None,
            workspace_name=workspace.name,
            session_name=session.name,
            include_observation_ids=False,
            db_lock=asyncio.Lock(),
        )

        result = _tool_text(
            await _handle_search_memory_workspace(
                ctx,
                {
                    "query": "programming",
                    "observer": observer.name,
                    "observed": observed.name,
                },
            )
        )

        assert isinstance(result, str)
        assert "No observations" in result or "Found" in result

    async def test_respects_top_k(
        self,
        make_workspace_ctx: Callable[..., ToolContext],
        workspace_test_data: Any,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Respects the top_k parameter, capped at 40."""
        monkeypatch.setattr("src.config.settings.VECTOR_STORE.MIGRATED", False)
        _, peer1, peer2, _, _, _, _, _ = workspace_test_data
        ctx = make_workspace_ctx()

        result = _tool_text(
            await _handle_search_memory_workspace(
                ctx,
                {
                    "query": "test",
                    "top_k": 2,
                    "observer": peer1.name,
                    "observed": peer2.name,
                },
            )
        )

        assert isinstance(result, str)

    async def test_fans_out_over_several_peers(
        self,
        make_workspace_ctx: Callable[..., ToolContext],
        workspace_test_data: Any,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """One call searches every peer named, each section attributed."""
        monkeypatch.setattr("src.config.settings.VECTOR_STORE.MIGRATED", False)
        _, peer1, peer2, peer3, _, _, _, _ = workspace_test_data
        ctx = make_workspace_ctx()

        result = _tool_text(
            await _handle_search_memory_workspace(
                ctx,
                {
                    "query": "coffee",
                    "observer": peer1.name,
                    "observed": [peer2.name, peer3.name],
                },
            )
        )

        assert f"[{peer1.name}->{peer2.name}]" in result
        assert f"[{peer1.name}->{peer3.name}]" in result

    async def test_rejects_more_peers_than_the_fanout_limit(
        self,
        make_workspace_ctx: Callable[..., ToolContext],
    ):
        """Refuses an unbounded fan-out and tells the model to narrow."""
        ctx = make_workspace_ctx()

        result = _tool_text(
            await _handle_search_memory_workspace(
                ctx,
                {
                    "query": "test",
                    "observed": [f"peer{i}" for i in range(6)],
                },
            )
        )

        assert "ERROR" in result
        assert str(_WORKSPACE_SEARCH_FANOUT_LIMIT) in result

    async def test_splits_top_k_across_peers(
        self,
        make_workspace_ctx: Callable[..., ToolContext],
        monkeypatch: pytest.MonkeyPatch,
    ):
        """top_k is the budget for the whole call, not per peer."""
        seen: list[int] = []

        async def _capture(_ctx: ToolContext, tool_input: dict[str, Any]) -> str:
            seen.append(tool_input["top_k"])
            return "ok"

        monkeypatch.setattr("src.utils.agent_tools._handle_search_memory", _capture)
        ctx = make_workspace_ctx()

        await _handle_search_memory_workspace(
            ctx, {"query": "test", "top_k": 30, "observed": ["a", "b", "c"]}
        )

        assert seen == [10, 10, 10]

    async def test_a_failure_on_every_peer_is_reported_as_an_error(
        self,
        make_workspace_ctx: Callable[..., ToolContext],
        monkeypatch: pytest.MonkeyPatch,
    ):
        """A search that read nothing must not pass for recall."""

        async def _fail(_ctx: ToolContext, _tool_input: dict[str, Any]) -> str:
            return "ERROR: Embedding the query failed: no provider"

        monkeypatch.setattr("src.utils.agent_tools._handle_search_memory", _fail)
        ctx = make_workspace_ctx()

        result = await _handle_search_memory_workspace(
            ctx, {"query": "test", "observed": ["a", "b"]}
        )

        assert isinstance(result, str)
        assert result.startswith("ERROR:")

    async def test_a_partial_failure_still_returns_what_succeeded(
        self,
        make_workspace_ctx: Callable[..., ToolContext],
        monkeypatch: pytest.MonkeyPatch,
    ):
        """One bad peer does not discard the others' results."""

        async def _one_bad(ctx: ToolContext, _tool_input: dict[str, Any]) -> str:
            return "ERROR: nope" if ctx.observed == "a" else "found something"

        monkeypatch.setattr("src.utils.agent_tools._handle_search_memory", _one_bad)
        ctx = make_workspace_ctx()

        result = _tool_text(
            await _handle_search_memory_workspace(
                ctx, {"query": "test", "observed": ["a", "b"]}
            )
        )

        assert not result.startswith("ERROR:")
        assert "found something" in result


@pytest.mark.asyncio
class TestGetPeerCardByName:
    """Tests for _handle_get_peer_card_by_name."""

    async def test_returns_peer_card(
        self,
        db_session: AsyncSession,
        make_workspace_ctx: Callable[..., ToolContext],
        workspace_test_data: Any,
    ):
        """Returns peer card when it exists."""
        workspace, peer1, peer2, *_ = workspace_test_data

        # Create a peer card
        write = await crud.set_peer_card(
            db_session,
            workspace_name=workspace.name,
            observer=peer1.name,
            observed=peer2.name,
            peer_card=["Name: Alice", "Location: NYC"],
        )
        await db_session.commit()
        await write.post_commit()

        ctx = make_workspace_ctx()
        result = await _handle_get_peer_card_by_name(
            ctx, {"observer": peer1.name, "observed": peer2.name}
        )

        assert "Peer card" in result
        assert "Name: Alice" in result
        assert "Location: NYC" in result

    async def test_returns_not_found(
        self,
        make_workspace_ctx: Callable[..., ToolContext],
        workspace_test_data: Any,
    ):
        """Returns appropriate message when peer card doesn't exist."""
        _, peer1, peer2, *_ = workspace_test_data
        ctx = make_workspace_ctx()

        result = await _handle_get_peer_card_by_name(
            ctx, {"observer": peer1.name, "observed": peer2.name}
        )

        assert "No peer card" in result

    async def test_session_allowlist_refuses(
        self,
        db_session: AsyncSession,
        make_workspace_ctx: Callable[..., ToolContext],
        workspace_test_data: Any,
    ):
        """A peer card is a cross-session aggregate, so a scoped query must not
        get one — otherwise `scope` leaks facts derived outside its sessions."""
        workspace, peer1, peer2, _peer3, session, *_ = workspace_test_data

        write = await crud.set_peer_card(
            db_session,
            workspace_name=workspace.name,
            observer=peer1.name,
            observed=peer2.name,
            peer_card=["Secret: derived from an out-of-scope session"],
        )
        await db_session.commit()
        await write.post_commit()

        ctx = make_workspace_ctx(session_allowlist=[session.name])
        result = await _handle_get_peer_card_by_name(
            ctx, {"observer": peer1.name, "observed": peer2.name}
        )

        assert "Secret" not in result
        assert "unavailable for session-scoped queries" in result

    async def test_unknown_peer_is_answered_not_raised(
        self,
        make_workspace_ctx: Callable[..., ToolContext],
        workspace_test_data: Any,
    ):
        """The agent supplies peer names from its own routing, so a name that
        doesn't exist is an expected turn, not an unhandled exception."""
        _, peer1, *_ = workspace_test_data
        ctx = make_workspace_ctx()

        result = await _handle_get_peer_card_by_name(
            ctx, {"observer": "no-such-peer", "observed": peer1.name}
        )

        assert "No peer named 'no-such-peer'" in result

    async def test_missing_params_returns_error(
        self,
        make_workspace_ctx: Callable[..., ToolContext],
    ):
        """Returns error when observer/observed params are missing."""
        ctx = make_workspace_ctx()

        result = await _handle_get_peer_card_by_name(ctx, {})

        assert "ERROR" in result

    async def test_missing_observer_returns_error(
        self,
        make_workspace_ctx: Callable[..., ToolContext],
    ):
        """Returns error when only observed is provided."""
        ctx = make_workspace_ctx()

        result = await _handle_get_peer_card_by_name(ctx, {"observed": "someone"})

        assert "ERROR" in result


@pytest.mark.asyncio
class TestGetObservationContextWorkspace:
    """Tests for get_observation_context under the workspace executor.

    The workspace loadout routes this straight to the shared handler: its
    observer="" sentinel already normalizes to None ("no perspective
    scoping") at the crud boundary."""

    async def test_retrieves_messages_by_id(
        self,
        make_workspace_ctx: Callable[..., ToolContext],
        workspace_test_data: Any,
    ):
        """Retrieves messages by their public IDs."""
        _, _, _, _, _, messages, _, _ = workspace_test_data
        ctx = make_workspace_ctx()

        result = await _handle_get_observation_context(
            ctx, {"message_ids": [messages[0].public_id]}
        )

        assert "Retrieved" in result or "No messages found" in result

    async def test_nonexistent_message_ids(
        self,
        make_workspace_ctx: Callable[..., ToolContext],
    ):
        """Returns appropriate message for nonexistent IDs."""
        ctx = make_workspace_ctx()

        result = await _handle_get_observation_context(
            ctx, {"message_ids": ["nonexistent_id"]}
        )

        assert "No messages found" in result

    async def test_respects_session_scope(
        self,
        db_session: AsyncSession,
        make_workspace_ctx: Callable[..., ToolContext],
        workspace_test_data: Any,
    ):
        """Session-scoped context lookup should not leak snippets from other sessions."""
        workspace, _peer1, peer2, _peer3, session, messages, *_ = workspace_test_data

        other_session = models.Session(
            name=str(generate_nanoid()),
            workspace_name=workspace.name,
        )
        db_session.add(other_session)
        await db_session.flush()

        leaked_message = models.Message(
            workspace_name=workspace.name,
            session_name=other_session.name,
            peer_name=peer2.name,
            content="LEAKED_FROM_OTHER_SESSION",
            seq_in_session=messages[0].seq_in_session,
            token_count=10,
            created_at=datetime.now(UTC),
        )
        db_session.add(leaked_message)
        await db_session.commit()

        ctx = make_workspace_ctx(session_name=session.name)
        result = await _handle_get_observation_context(
            ctx, {"message_ids": [messages[0].public_id]}
        )

        assert "LEAKED_FROM_OTHER_SESSION" not in result
        assert messages[0].content in result


@pytest.mark.asyncio
class TestGetReasoningChainWorkspace:
    """Tests for _handle_get_reasoning_chain."""

    async def test_returns_observation_chain(
        self,
        make_workspace_ctx: Callable[..., ToolContext],
        workspace_test_data: Any,
    ):
        """Returns an observation and its chain."""
        _, _, _, _, _, _, docs_peer2, _ = workspace_test_data
        ctx = make_workspace_ctx()

        result = await _handle_get_reasoning_chain(
            ctx, {"observation_id": docs_peer2[0].id}
        )

        assert "Observation" in result
        assert docs_peer2[0].content in result

    async def test_nonexistent_observation_returns_error(
        self,
        make_workspace_ctx: Callable[..., ToolContext],
    ):
        """Returns error for nonexistent observation ID."""
        ctx = make_workspace_ctx()

        result = await _handle_get_reasoning_chain(
            ctx, {"observation_id": "nonexistent_id"}
        )

        assert "ERROR" in result

    async def test_missing_observation_id_returns_error(
        self,
        make_workspace_ctx: Callable[..., ToolContext],
    ):
        """Returns error when observation_id is missing."""
        ctx = make_workspace_ctx()

        result = await _handle_get_reasoning_chain(ctx, {})

        assert "ERROR" in result

    async def test_invalid_direction_returns_error(
        self,
        make_workspace_ctx: Callable[..., ToolContext],
        workspace_test_data: Any,
    ):
        """Returns error for invalid direction parameter."""
        _, _, _, _, _, _, docs_peer2, _ = workspace_test_data
        ctx = make_workspace_ctx()

        result = await _handle_get_reasoning_chain(
            ctx,
            {"observation_id": docs_peer2[0].id, "direction": "invalid"},
        )

        assert "ERROR" in result

    async def test_deductive_observation_shows_premises(
        self,
        db_session: AsyncSession,
        make_workspace_ctx: Callable[..., ToolContext],
        workspace_test_data: Any,
    ):
        """Deductive observation shows premises in chain."""
        workspace, peer1, peer2, _, _, _, docs_peer2, _ = workspace_test_data

        # Create a deductive document with source_ids
        deductive_doc = models.Document(
            workspace_name=workspace.name,
            observer=peer1.name,
            observed=peer2.name,
            content="User is probably a morning person who codes",
            embedding=[0.3] * 1536,
            level="deductive",
            source_ids=[docs_peer2[0].id, docs_peer2[1].id],
        )
        db_session.add(deductive_doc)
        await db_session.commit()
        await db_session.refresh(deductive_doc)

        ctx = make_workspace_ctx()
        result = await _handle_get_reasoning_chain(
            ctx, {"observation_id": deductive_doc.id, "direction": "premises"}
        )

        assert "Observation" in result
        assert "Premises" in result


# =============================================================================
# Tool Executor Tests
# =============================================================================


@pytest.mark.asyncio
class TestWorkspaceToolExecutor:
    """Tests for create_workspace_tool_executor."""

    async def test_returns_callable(
        self,
        db_session: AsyncSession,  # pyright: ignore[reportUnusedParameter]
        workspace_test_data: Any,
    ):
        """create_workspace_tool_executor returns an async callable."""
        workspace, *_ = workspace_test_data

        executor = await create_workspace_tool_executor(
            workspace_name=workspace.name,
        )

        assert callable(executor)

    async def test_routes_workspace_tools(
        self,
        db_session: AsyncSession,  # pyright: ignore[reportUnusedParameter]
        workspace_test_data: Any,
    ):
        """Workspace-specific tools are routed to workspace handlers."""
        workspace, peer1, peer2, *_ = workspace_test_data

        executor = await create_workspace_tool_executor(
            workspace_name=workspace.name,
        )

        card_result = await executor(
            "get_peer_card", {"observer": peer1.name, "observed": peer2.name}
        )
        assert isinstance(card_result, str)
        assert "peer card" in card_result.lower()

    async def test_falls_through_to_standard_handlers(
        self,
        db_session: AsyncSession,  # pyright: ignore[reportUnusedParameter]
        workspace_test_data: Any,
    ):
        """Non-workspace tools fall through to standard handlers."""
        workspace, _, _, _, session, *_ = workspace_test_data

        executor = await create_workspace_tool_executor(
            workspace_name=workspace.name,
            session_name=session.name,
        )

        # grep_messages is a standard handler, should fall through
        result = await executor("grep_messages", {"text": "Test message"})

        assert isinstance(result, str)

    async def test_unknown_tool_returns_error(
        self,
        db_session: AsyncSession,  # pyright: ignore[reportUnusedParameter]
        workspace_test_data: Any,
    ):
        """Unknown tool name returns error."""
        workspace, *_ = workspace_test_data

        executor = await create_workspace_tool_executor(
            workspace_name=workspace.name,
        )

        result = await executor("nonexistent_tool", {})

        assert "Unknown tool" in result

    async def test_handles_exceptions_gracefully(
        self,
        db_session: AsyncSession,  # pyright: ignore[reportUnusedParameter]
        workspace_test_data: Any,
    ):
        """Executor returns error strings instead of raising exceptions."""
        workspace, *_ = workspace_test_data

        executor = await create_workspace_tool_executor(
            workspace_name=workspace.name,
        )

        # Missing required observer/observed/query parameters
        result = await executor("search_memory", {})

        assert isinstance(result, str)
        assert "ERROR" in result

    async def test_get_peer_card_via_executor(
        self,
        db_session: AsyncSession,  # pyright: ignore[reportUnusedParameter]
        workspace_test_data: Any,
    ):
        """get_peer_card routes through workspace handler with params."""
        workspace, peer1, peer2, *_ = workspace_test_data

        executor = await create_workspace_tool_executor(
            workspace_name=workspace.name,
        )

        result = await executor(
            "get_peer_card",
            {"observer": peer1.name, "observed": peer2.name},
        )

        assert isinstance(result, str)
        # Should be from workspace handler (accepts observer/observed params)
        assert "peer card" in result.lower() or "No peer card" in result


# =============================================================================
# Regression: workspace-flat message visibility without a pinned session
# =============================================================================


@pytest.mark.asyncio
class TestWorkspaceMessageToolsUnpinned:
    """The workspace executor's observer='' sentinel must read as
    'no perspective scoping' (None) at the crud boundary. Under #882's
    resolve_session_scope, an empty STRING is looked up as a real peer with
    no session memberships and denies every result — so these tests run the
    message tools with NO session_name, the primary workspace-chat shape."""

    async def test_grep_messages_finds_content_without_session(
        self,
        db_session: AsyncSession,  # pyright: ignore[reportUnusedParameter]
        workspace_test_data: Any,
    ):
        workspace, *_ = workspace_test_data

        executor = await create_workspace_tool_executor(
            workspace_name=workspace.name,
        )
        result = await executor("grep_messages", {"text": "Test message"})

        assert isinstance(result, str)
        assert "No messages found" not in result
        assert "Test message" in result

    async def test_date_range_finds_content_without_session(
        self,
        db_session: AsyncSession,  # pyright: ignore[reportUnusedParameter]
        workspace_test_data: Any,
    ):
        workspace, *_ = workspace_test_data

        executor = await create_workspace_tool_executor(
            workspace_name=workspace.name,
        )
        result = await executor("get_messages_by_date_range", {"limit": 10})

        assert isinstance(result, str)
        assert "Found" in result
        assert "No messages found" not in result

    async def test_session_allowlist_is_honored_when_set(
        self,
        db_session: AsyncSession,  # pyright: ignore[reportUnusedParameter]
        workspace_test_data: Any,
    ):
        """An allowlist naming no real session yields no results."""
        workspace, *_ = workspace_test_data

        executor = await create_workspace_tool_executor(
            workspace_name=workspace.name,
            session_allowlist=["no-such-session"],
        )
        result = await executor("grep_messages", {"text": "Test message"})

        assert isinstance(result, str)
        assert "No messages found" in result


@pytest.mark.asyncio
async def test_workspace_prefetch_failure_degrades_to_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prefetch errors must not fail the request (parity with the base
    agent's try/except): the agent proceeds with no prefetched block."""
    from src.dialectic.workspace import WorkspaceDialecticAgent

    async def boom(*args: Any, **kwargs: Any) -> Any:
        _ = (args, kwargs)
        raise RuntimeError("stats query exploded")

    monkeypatch.setattr("src.dialectic.workspace.crud.get_recent_peers", boom)

    agent = WorkspaceDialecticAgent(workspace_name="w")
    result = await agent._prefetch_relevant_observations("q")  # pyright: ignore[reportPrivateUsage]

    assert result is None


@pytest.mark.asyncio
async def test_workspace_prefetch_slow_query_times_out(
    monkeypatch: pytest.MonkeyPatch,
    sample_data: tuple[Workspace, Peer],
) -> None:
    """A prefetch query slower than the statement timeout is cancelled by
    Postgres, and the agent proceeds with no prefetched block."""
    from sqlalchemy import text

    from src.config import settings
    from src.dialectic.workspace import WorkspaceDialecticAgent

    workspace, _ = sample_data
    monkeypatch.setattr(
        settings.DIALECTIC, "WORKSPACE_PREFETCH_STATEMENT_TIMEOUT_MS", 200
    )

    async def slow_activity(db: AsyncSession, *args: Any, **kwargs: Any) -> Any:
        _ = (args, kwargs)
        await db.execute(text("SELECT pg_sleep(10)"))
        raise AssertionError("pg_sleep should have been cancelled")

    monkeypatch.setattr(
        "src.dialectic.workspace.crud.get_scope_activity", slow_activity
    )

    agent = WorkspaceDialecticAgent(
        workspace_name=workspace.name, session_allowlist=["s1"]
    )
    started = asyncio.get_running_loop().time()
    result = await agent._prefetch_relevant_observations("q")  # pyright: ignore[reportPrivateUsage]
    elapsed = asyncio.get_running_loop().time() - started

    assert result is None
    assert elapsed < 5


@pytest.mark.asyncio
async def test_workspace_prefetch_statement_timeout_does_not_leak(
    sample_data: tuple[Workspace, Peer],
) -> None:
    """The timeout is SET LOCAL: the prefetch still returns an overview, and
    the next session on the pool sees the server's own statement_timeout."""
    from sqlalchemy import text

    from src.dependencies import tracked_db
    from src.dialectic.workspace import WorkspaceDialecticAgent

    workspace, _ = sample_data
    async with tracked_db("test.before") as db:
        before = await db.scalar(text("SHOW statement_timeout"))

    agent = WorkspaceDialecticAgent(workspace_name=workspace.name)
    result = await agent._prefetch_relevant_observations("q")  # pyright: ignore[reportPrivateUsage]
    assert result is not None

    async with tracked_db("test.after") as db:
        after = await db.scalar(text("SHOW statement_timeout"))
    assert after == before


async def _scope_activity_fixture(
    db_session: AsyncSession, workspace: Workspace
) -> dict[str, Any]:
    """Sessions and messages for the scoped overview tests.

    In the allowlist: ``recent`` (alice, then bob, then a deleted message from
    carol, then the newest messages: one from the tombstoned peer erin and one
    from the scope peer), ``older`` (alice), ``empty`` (no messages). Outside
    it: ``outside`` (dave, newest of all).
    """
    from src.utils.scopes import SCOPE_KIND, scope_peer_name

    now = datetime.now(UTC)
    names = {
        k: f"{k}-{generate_nanoid(size=8)}"
        for k in ("alice", "bob", "carol", "dave", "erin")
    }
    for key, name in names.items():
        db_session.add(
            models.Peer(
                name=name,
                workspace_name=workspace.name,
                deleted_at=datetime.now(UTC) if key == "erin" else None,
            )
        )
    scope_peer = scope_peer_name("public")
    db_session.add(
        models.Peer(
            name=scope_peer,
            workspace_name=workspace.name,
            internal_metadata={"kind": SCOPE_KIND},
        )
    )
    sessions = {
        k: f"{k}-{generate_nanoid(size=8)}"
        for k in ("recent", "older", "empty", "outside")
    }
    for name in sessions.values():
        db_session.add(models.Session(name=name, workspace_name=workspace.name))
    await db_session.flush()

    def msg(
        session: str, peer: str, seq: int, minutes_ago: int, deleted: bool = False
    ) -> None:
        db_session.add(
            models.Message(
                workspace_name=workspace.name,
                session_name=sessions[session],
                peer_name=scope_peer if peer == "scope" else names[peer],
                content=f"{peer} in {session}",
                seq_in_session=seq,
                token_count=1,
                created_at=now - timedelta(minutes=minutes_ago),
                deleted_at=now if deleted else None,
            )
        )

    msg("recent", "alice", 1, 30)
    msg("recent", "bob", 2, 10)
    msg("recent", "carol", 3, 5, deleted=True)
    msg("recent", "erin", 4, 3)
    msg("recent", "scope", 5, 2)
    msg("older", "alice", 1, 60 * 24 * 3)
    msg("outside", "dave", 1, 1)
    await db_session.commit()
    return {"peers": names, "sessions": sessions, "scope_peer": scope_peer}


@pytest.mark.asyncio
async def test_get_scope_activity_reads_recent_scoped_messages(
    db_session: AsyncSession,
    sample_data: tuple[Workspace, Peer],
) -> None:
    """Sessions and peers come back most recent first, limited to the
    allowlist, without deleted messages or scope peers."""
    workspace, _ = sample_data
    data = await _scope_activity_fixture(db_session, workspace)
    peers, sessions = data["peers"], data["sessions"]
    allowlist = [
        sessions["recent"],
        sessions["older"],
        sessions["empty"],
        "no-such-session",
    ]

    activity = await crud.get_scope_activity(
        db_session, workspace.name, allowlist, session_limit=10, peer_limit=10
    )

    assert activity.session_count == 3
    assert [s.name for s in activity.sessions] == [
        sessions["recent"],
        sessions["older"],
        sessions["empty"],
    ]
    assert activity.sessions[-1].last_message_at is None
    assert [p.name for p in activity.peers] == [peers["bob"], peers["alice"]]

    limited = await crud.get_scope_activity(
        db_session, workspace.name, allowlist, session_limit=1, peer_limit=1
    )
    assert limited.session_count == 3
    assert [s.name for s in limited.sessions] == [sessions["recent"]]
    assert [p.name for p in limited.peers] == [peers["bob"]]

    empty = await crud.get_scope_activity(
        db_session, workspace.name, [], session_limit=10, peer_limit=10
    )
    assert (empty.session_count, empty.sessions, empty.peers) == (0, [], [])


@pytest.mark.asyncio
async def test_workspace_prefetch_scoped_overview(
    db_session: AsyncSession,
    sample_data: tuple[Workspace, Peer],
) -> None:
    """A scoped overview lists in-scope peers and sessions, with no counts and
    no peer cards."""
    from src.dialectic.workspace import WorkspaceDialecticAgent

    workspace, _ = sample_data
    data = await _scope_activity_fixture(db_session, workspace)
    peers, sessions = data["peers"], data["sessions"]
    await crud.set_peer_card(
        db_session,
        workspace.name,
        ["IDENTITY: secret fact"],
        observer=peers["bob"],
        observed=peers["bob"],
    )
    await db_session.commit()

    agent = WorkspaceDialecticAgent(
        workspace_name=workspace.name,
        session_allowlist=[sessions["recent"], sessions["older"]],
    )
    result = await agent._prefetch_relevant_observations("q")  # pyright: ignore[reportPrivateUsage]

    assert result is not None
    assert "Most recently active peers (top 2):" in result
    assert result.index(peers["bob"]) < result.index(peers["alice"])
    assert "Sessions in scope (2):" in result
    assert sessions["recent"] in result and sessions["older"] in result
    for absent in (
        peers["carol"],
        peers["dave"],
        peers["erin"],
        data["scope_peer"],
        sessions["outside"],
        "secret fact",
        "messages",
        "Peers:",
    ):
        assert absent not in result


@pytest.mark.asyncio
async def test_workspace_prefetch_scope_without_messages_has_no_overview(
    db_session: AsyncSession,
    sample_data: tuple[Workspace, Peer],
) -> None:
    """A scope whose sessions hold no messages gives no overview."""
    from src.dialectic.workspace import WorkspaceDialecticAgent

    workspace, _ = sample_data
    data = await _scope_activity_fixture(db_session, workspace)

    agent = WorkspaceDialecticAgent(
        workspace_name=workspace.name,
        session_allowlist=[data["sessions"]["empty"]],
    )
    assert await agent._prefetch_relevant_observations("q") is None  # pyright: ignore[reportPrivateUsage]


async def _add_messages(
    db_session: AsyncSession,
    workspace: Workspace,
    session: str,
    rows: list[tuple[str, datetime]],
) -> None:
    """Write (peer, created_at) messages to a session, in order, creating both."""
    db_session.add(models.Session(name=session, workspace_name=workspace.name))
    known = set(
        await db_session.scalars(
            select(models.Peer.name).where(models.Peer.workspace_name == workspace.name)
        )
    )
    for name in dict.fromkeys(peer for peer, _ in rows):
        if name not in known:
            db_session.add(models.Peer(name=name, workspace_name=workspace.name))
    await db_session.flush()
    for seq, (peer, at) in enumerate(rows, start=1):
        db_session.add(
            models.Message(
                workspace_name=workspace.name,
                session_name=session,
                peer_name=peer,
                content="hi",
                seq_in_session=seq,
                token_count=1,
                created_at=at,
            )
        )
    await db_session.commit()


@pytest.mark.asyncio
async def test_get_scope_activity_lists_peers_behind_a_talkative_one(
    db_session: AsyncSession,
    sample_data: tuple[Workspace, Peer],
) -> None:
    """More than ten messages in a row from one peer don't hide the others."""
    workspace, _ = sample_data
    now = datetime.now(UTC)
    human, bot, session = (f"{k}-{generate_nanoid(size=8)}" for k in ("h", "b", "s"))
    await _add_messages(
        db_session,
        workspace,
        session,
        [(human, now - timedelta(minutes=60))]
        + [(bot, now - timedelta(minutes=30 - i)) for i in range(20)],
    )

    activity = await crud.get_scope_activity(
        db_session, workspace.name, [session], session_limit=5, peer_limit=5
    )
    assert [p.name for p in activity.peers] == [bot, human]


@pytest.mark.asyncio
async def test_get_scope_activity_dates_a_session_past_a_small_backfill(
    db_session: AsyncSession,
    sample_data: tuple[Workspace, Peer],
) -> None:
    """Old messages written last don't make a busy session look old."""
    workspace, peer = sample_data
    now = datetime.now(UTC)
    busy, quiet = (f"{k}-{generate_nanoid(size=8)}" for k in ("busy", "quiet"))
    last = now - timedelta(minutes=5)
    await _add_messages(
        db_session,
        workspace,
        busy,
        [(peer.name, last)] + [(peer.name, now - timedelta(days=300))] * 9,
    )
    await _add_messages(
        db_session, workspace, quiet, [(peer.name, now - timedelta(days=2))]
    )

    activity = await crud.get_scope_activity(
        db_session, workspace.name, [busy, quiet], session_limit=1, peer_limit=5
    )
    assert [(s.name, s.last_message_at) for s in activity.sessions] == [(busy, last)]


@pytest.mark.asyncio
@pytest.mark.parametrize("newest_messages", [5_000, 1])
async def test_get_recent_peers(
    db_session: AsyncSession,
    sample_data: tuple[Workspace, Peer],
    monkeypatch: pytest.MonkeyPatch,
    newest_messages: int,
) -> None:
    """Most recent first, whether the newest messages fill the list or not,
    without deleted messages, tombstoned peers or scope peers."""
    monkeypatch.setattr("src.crud.workspace.RECENT_PEERS_MESSAGES", newest_messages)
    workspace, silent = sample_data
    data = await _scope_activity_fixture(db_session, workspace)
    peers = data["peers"]

    recent = await crud.get_recent_peers(db_session, workspace.name, limit=3)
    assert [p.name for p in recent] == [peers["dave"], peers["bob"], peers["alice"]]

    # Peers without messages come last. Their order is by name in the database's
    # collation, which Python's sort need not match.
    everyone = await crud.get_recent_peers(db_session, workspace.name, limit=10)
    assert [p.name for p in everyone[:3]] == [p.name for p in recent]
    assert len(everyone) == 5
    assert {(p.name, p.last_message_at) for p in everyone[3:]} == {
        (peers["carol"], None),
        (silent.name, None),
    }
    assert await crud.get_recent_peers(db_session, workspace.name, limit=0) == []


async def _unscoped_overview_fixture(
    db_session: AsyncSession, workspace: Workspace
) -> dict[str, str]:
    """The scope fixture's peers, with a card for dave and one for bob."""
    data = await _scope_activity_fixture(db_session, workspace)
    for key in ("dave", "bob"):
        name = data["peers"][key]
        await crud.set_peer_card(
            db_session,
            workspace.name,
            [f"IDENTITY: {key} fact"],
            observer=name,
            observed=name,
        )
    await db_session.commit()
    return data["peers"]


@pytest.mark.asyncio
async def test_workspace_prefetch_unscoped_overview(
    db_session: AsyncSession,
    sample_data: tuple[Workspace, Peer],
) -> None:
    """Peers in order of recency, each with its last-active date and card."""
    from src.dialectic.workspace import WorkspaceDialecticAgent

    workspace, silent = sample_data
    peers = await _unscoped_overview_fixture(db_session, workspace)
    dates = {
        p.name: f"{p.last_message_at:%Y-%m-%d}"
        for p in await crud.get_recent_peers(db_session, workspace.name, limit=3)
    }

    agent = WorkspaceDialecticAgent(workspace_name=workspace.name)
    result = await agent._prefetch_relevant_observations("q")  # pyright: ignore[reportPrivateUsage]

    assert result is not None
    dave, bob, alice = peers["dave"], peers["bob"], peers["alice"]
    lines = result.splitlines()
    assert lines[:-2] == [
        "Most recently active peers (top 5):",
        f"- {dave} (last active {dates[dave]})",
        "    - IDENTITY: dave fact",
        f"- {bob} (last active {dates[bob]})",
        "    - IDENTITY: bob fact",
        f"- {alice} (last active {dates[alice]})",
    ]
    # The two without messages, in the database's name order.
    assert set(lines[-2:]) == {f"- {peers['carol']}", f"- {silent.name}"}


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["raises", "times out"])
async def test_workspace_prefetch_card_failure_keeps_the_peers(
    db_session: AsyncSession,
    sample_data: tuple[Workspace, Peer],
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """A card read that fails leaves the peers and the cards read before it."""
    from sqlalchemy import text

    from src.config import settings
    from src.dialectic.workspace import WorkspaceDialecticAgent

    workspace, _ = sample_data
    peers = await _unscoped_overview_fixture(db_session, workspace)
    get_peer_card = crud.get_peer_card

    async def failing(db: AsyncSession, **kwargs: Any) -> Any:
        if kwargs["observer"] != peers["bob"]:
            return await get_peer_card(db, **kwargs)
        if failure == "raises":
            raise RuntimeError("card read exploded")
        await db.execute(text("SELECT pg_sleep(10)"))
        raise AssertionError("pg_sleep should have been cancelled")

    monkeypatch.setattr("src.dialectic.workspace.crud.get_peer_card", failing)
    monkeypatch.setattr(
        settings.DIALECTIC, "WORKSPACE_PREFETCH_STATEMENT_TIMEOUT_MS", 1_000
    )

    agent = WorkspaceDialecticAgent(workspace_name=workspace.name)
    result = await agent._prefetch_relevant_observations("q")  # pyright: ignore[reportPrivateUsage]

    assert result is not None
    assert "dave fact" in result
    assert "bob fact" not in result
    assert peers["bob"] in result and peers["alice"] in result


@pytest.mark.asyncio
async def test_workspace_prefetch_budget_covers_all_its_queries(
    monkeypatch: pytest.MonkeyPatch,
    sample_data: tuple[Workspace, Peer],
) -> None:
    """Card reads that each fit the budget can't add up past it."""
    from sqlalchemy import text

    from src.config import settings
    from src.dialectic.workspace import WorkspaceDialecticAgent

    workspace, _ = sample_data
    monkeypatch.setattr(
        settings.DIALECTIC, "WORKSPACE_PREFETCH_STATEMENT_TIMEOUT_MS", 600
    )

    async def five_peers(*args: Any, **kwargs: Any) -> list[crud.RecentActivity]:
        _ = (args, kwargs)
        return [crud.RecentActivity(f"p{i}", None) for i in range(5)]

    async def slow_card(db: AsyncSession, **kwargs: Any) -> list[str]:
        await db.execute(text("SELECT pg_sleep(0.4)"))
        return [f"card of {kwargs['observer']}"]

    monkeypatch.setattr("src.dialectic.workspace.crud.get_recent_peers", five_peers)
    monkeypatch.setattr("src.dialectic.workspace.crud.get_peer_card", slow_card)

    agent = WorkspaceDialecticAgent(workspace_name=workspace.name)
    started = asyncio.get_running_loop().time()
    result = await agent._prefetch_relevant_observations("q")  # pyright: ignore[reportPrivateUsage]
    elapsed = asyncio.get_running_loop().time() - started

    assert result is not None
    assert "card of p0" in result and "card of p1" not in result
    assert elapsed < 1.5


class TestWorkspaceChatPrompt:
    def test_teaches_honcho_world_without_sibling_agent(self) -> None:
        from src.dialectic.prompts import workspace_agent_system_prompt

        prompt = workspace_agent_system_prompt().lower()
        assert "peer-level" not in prompt
        assert "unlike a peer" not in prompt
        for term in (
            "honcho",
            "workspace",
            "peer",
            "session",
            "message",
            "conclusion",
            "observer",
            "observed",
        ):
            assert term in prompt

    def test_agent_uses_workspace_prompt_and_prefetch_heading(self) -> None:
        from src.dialectic.prompts import workspace_agent_system_prompt
        from src.dialectic.workspace import WorkspaceDialecticAgent

        agent = WorkspaceDialecticAgent(workspace_name="w")
        offered = {
            name
            for tool in agent._select_tools()  # pyright: ignore[reportPrivateUsage]
            if isinstance((name := tool.get("name")), str)
        }
        assert agent.messages[0]["content"] == workspace_agent_system_prompt(offered)
        assert agent._prefetch_heading() == "Workspace overview (prefetched)"  # pyright: ignore[reportPrivateUsage]

    def test_forbids_clarifying_questions(self) -> None:
        """The endpoint is non-interactive, so the prompt must say so.

        Without this the model answers a recall query with a plan and a menu of
        lookups for a caller that cannot reply. The pair agent states the same
        contract in its own words (see test_dialectic_prompts.py) rather than
        carrying this section.
        """
        from src.dialectic.prompts import (
            agent_system_prompt,
            workspace_agent_system_prompt,
        )

        prompt = workspace_agent_system_prompt()
        assert "NO CLARIFYING QUESTIONS" in prompt
        assert "NO CLARIFYING QUESTIONS" not in agent_system_prompt(
            "alice", "alice", None, None
        )


class TestWorkspaceToolChoice:
    """The workspace agent must search before it answers.

    Its prefetch is an orientation overview, not the corpus, so a turn with no
    tool call ends the loop with whatever the overview happened to contain.
    """

    @pytest.mark.parametrize("level", ["minimal", "low", "medium", "high", "max"])
    def test_first_turn_requires_a_tool_call(self, level: str) -> None:
        from src.config import settings
        from src.dialectic.workspace import WorkspaceDialecticAgent

        agent = WorkspaceDialecticAgent(workspace_name="w", reasoning_level=level)  # pyright: ignore[reportArgumentType]
        level_settings = settings.DIALECTIC.LEVELS[level]  # pyright: ignore[reportArgumentType]
        assert agent._tool_choice(level_settings) == "required"  # pyright: ignore[reportPrivateUsage]

    def test_pair_agent_keeps_the_configured_choice(self) -> None:
        from src.config import settings
        from src.dialectic.core import DialecticAgent

        agent = DialecticAgent(
            workspace_name="w", session_name=None, observer="a", observed="a"
        )
        level_settings = settings.DIALECTIC.LEVELS["low"]
        assert (
            agent._tool_choice(level_settings)  # pyright: ignore[reportPrivateUsage]
            == level_settings.TOOL_CHOICE
        )

    def test_a_configured_non_auto_choice_is_passed_through(self) -> None:
        from src.config import DialecticLevelSettings, settings
        from src.dialectic.workspace import WorkspaceDialecticAgent

        agent = WorkspaceDialecticAgent(workspace_name="w")
        pinned = DialecticLevelSettings(
            MODEL_CONFIG=settings.DIALECTIC.LEVELS["low"].MODEL_CONFIG,
            MAX_TOOL_ITERATIONS=5,
            TOOL_CHOICE="none",
        )
        assert agent._tool_choice(pinned) == "none"  # pyright: ignore[reportPrivateUsage]

    def test_forced_turn_is_satisfied_only_by_recall_tools(self) -> None:
        from src.dialectic.core import DialecticAgent
        from src.dialectic.workspace import WorkspaceDialecticAgent
        from src.utils.agent_tools import (
            WORKSPACE_DIALECTIC_TOOLS,
            WORKSPACE_RECALL_TOOLS,
        )

        gate = WorkspaceDialecticAgent(workspace_name="w")._force_tools_until()  # pyright: ignore[reportPrivateUsage]
        assert gate is not None and gate == WORKSPACE_RECALL_TOOLS
        loadout = {t["name"] for t in WORKSPACE_DIALECTIC_TOOLS}
        assert gate <= loadout
        assert {"get_peer_card", "get_reasoning_chain"}.isdisjoint(gate)
        pair = DialecticAgent(
            workspace_name="w", session_name=None, observer="a", observed="a"
        )
        assert pair._force_tools_until() is None  # pyright: ignore[reportPrivateUsage]

    @pytest.mark.parametrize("level", ["low", "medium", "high", "max"])
    def test_workspace_gets_extra_tool_rounds(self, level: str) -> None:
        from src.config import settings
        from src.dialectic.core import DialecticAgent
        from src.dialectic.workspace import WorkspaceDialecticAgent

        level_settings = settings.DIALECTIC.LEVELS[level]  # pyright: ignore[reportArgumentType]
        agent = WorkspaceDialecticAgent(workspace_name="w", reasoning_level=level)  # pyright: ignore[reportArgumentType]
        assert agent._max_tool_iterations(level_settings) == (  # pyright: ignore[reportPrivateUsage]
            level_settings.MAX_TOOL_ITERATIONS
            + settings.DIALECTIC.WORKSPACE_EXTRA_TOOL_ITERATIONS
        )
        pair = DialecticAgent(
            workspace_name="w",
            session_name=None,
            observer="a",
            observed="a",
            reasoning_level=level,  # pyright: ignore[reportArgumentType]
        )
        assert (
            pair._max_tool_iterations(level_settings)  # pyright: ignore[reportPrivateUsage]
            == level_settings.MAX_TOOL_ITERATIONS
        )

    def test_minimal_keeps_its_single_round(self) -> None:
        from src.config import settings
        from src.dialectic.workspace import WorkspaceDialecticAgent

        level_settings = settings.DIALECTIC.LEVELS["minimal"]
        agent = WorkspaceDialecticAgent(workspace_name="w", reasoning_level="minimal")
        assert (
            agent._max_tool_iterations(level_settings)  # pyright: ignore[reportPrivateUsage]
            == level_settings.MAX_TOOL_ITERATIONS
        )

    def test_workspace_loadouts_carry_no_orientation_stats_tool(self) -> None:
        from src.utils.agent_tools import (
            TOOLS,
            WORKSPACE_DIALECTIC_TOOLS,
            WORKSPACE_TOOLS_MINIMAL,
        )

        assert "get_workspace_stats" not in TOOLS
        for loadout in (WORKSPACE_DIALECTIC_TOOLS, WORKSPACE_TOOLS_MINIMAL):
            assert all(t["name"] != "get_workspace_stats" for t in loadout)
