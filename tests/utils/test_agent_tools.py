"""Tests for agent tools in src/utils/agent_tools.py"""

import asyncio
import dataclasses
import inspect
import json
import re
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any, ClassVar
from unittest.mock import AsyncMock

import pytest
from nanoid import generate as generate_nanoid
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src import crud, models, schemas
from src.config import settings
from src.crud.dream_history import DreamHistoryTarget
from src.utils.agent_tools import (
    _TOOL_HANDLERS,  # pyright: ignore[reportPrivateUsage]
    _WORKSPACE_TOOL_HANDLERS,  # pyright: ignore[reportPrivateUsage]
    DEDUCTION_SPECIALIST_TOOLS,
    DIALECTIC_TOOLS,
    DIALECTIC_TOOLS_MINIMAL,
    INDUCTION_SPECIALIST_TOOLS,
    MAX_PEER_CARD_ENTRY_LENGTH,
    MAX_PEER_CARD_FACTS,
    PEER_CARD_ALLOWED_PREFIXES,
    READ_ONLY_TOOLS,
    SEARCH_MESSAGES_MODE_HANDLERS,
    WORKSPACE_DIALECTIC_TOOLS,
    WORKSPACE_TOOLS_MINIMAL,
    ObservationsCreatedResult,
    ToolContext,
    _bounded_int,  # pyright: ignore[reportPrivateUsage]
    _format_message_snippets,  # pyright: ignore[reportPrivateUsage]
    _handle_create_observations_deductive,  # pyright: ignore[reportPrivateUsage]
    _handle_create_observations_impl,  # pyright: ignore[reportPrivateUsage]
    _handle_create_observations_inductive,  # pyright: ignore[reportPrivateUsage]
    _handle_delete_observations,  # pyright: ignore[reportPrivateUsage]
    _handle_edit_peer_card,  # pyright: ignore[reportPrivateUsage]
    _handle_get_messages_by_date_range,  # pyright: ignore[reportPrivateUsage]
    _handle_get_observation_context,  # pyright: ignore[reportPrivateUsage]
    _handle_get_peer_card,  # pyright: ignore[reportPrivateUsage]
    _handle_get_reasoning_chain,  # pyright: ignore[reportPrivateUsage]
    _handle_get_recent_observations,  # pyright: ignore[reportPrivateUsage]
    _handle_get_source_messages,  # pyright: ignore[reportPrivateUsage]
    _handle_grep_messages,  # pyright: ignore[reportPrivateUsage]
    _handle_search_memory,  # pyright: ignore[reportPrivateUsage]
    _handle_search_messages,  # pyright: ignore[reportPrivateUsage]
    _handle_search_messages_temporal,  # pyright: ignore[reportPrivateUsage]
    _handle_update_peer_card,  # pyright: ignore[reportPrivateUsage]
    _normalize_observation_id,  # pyright: ignore[reportPrivateUsage]
    _validate_peer_card_entry,  # pyright: ignore[reportPrivateUsage]
    create_observations,
    create_tool_executor,
    get_observation_context,
)
from src.utils.evidence import EvidenceAccumulator
from src.utils.types import ToolResult

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
async def tool_test_data(
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
) -> Any:
    """Create comprehensive test data for agent tools testing.

    Returns:
        Tuple of (workspace, observer_peer, observed_peer, session, messages, documents)
    """
    workspace, peer1 = sample_data

    # Create second peer (to be observed)
    peer2 = models.Peer(name=str(generate_nanoid()), workspace_name=workspace.name)
    db_session.add(peer2)
    await db_session.flush()

    # Create session
    session = models.Session(name=str(generate_nanoid()), workspace_name=workspace.name)
    db_session.add(session)
    await db_session.flush()

    # Create collection (peer1 observes peer2)
    collection = models.Collection(
        workspace_name=workspace.name,
        observer=peer1.name,
        observed=peer2.name,
    )
    db_session.add(collection)
    await db_session.flush()

    # Create messages in the session
    now = datetime.now(UTC)
    messages: list[models.Message] = []
    for i in range(5):
        peer_name = peer2.name if i % 2 == 0 else peer1.name
        msg = models.Message(
            workspace_name=workspace.name,
            session_name=session.name,
            peer_name=peer_name,
            content=f"Test message {i} from {peer_name}",
            seq_in_session=i + 1,
            token_count=10,
            created_at=now - timedelta(minutes=5 - i),
        )
        db_session.add(msg)
        messages.append(msg)
    await db_session.flush()

    # Refresh to get IDs
    for msg in messages:
        await db_session.refresh(msg)

    # Create some documents (observations)
    documents: list[models.Document] = []
    for i, content in enumerate(
        ["User likes coffee", "User works remotely", "User prefers mornings"]
    ):
        doc = models.Document(
            workspace_name=workspace.name,
            observer=peer1.name,
            observed=peer2.name,
            content=content,
            embedding=[0.1 * (i + 1)] * 1536,
            session_name=session.name,
            level="explicit",
            metadata={
                "message_ids": [messages[0].id],
                "message_created_at": str(messages[0].created_at),
            },
        )
        db_session.add(doc)
        documents.append(doc)
    await db_session.flush()

    for doc in documents:
        await db_session.refresh(doc)

    # Commit so data is visible to independent tracked_db sessions.
    # Tool handlers no longer share the test's db_session — they open
    # their own short-lived sessions via tracked_db.
    # _clear_all_tables handles cleanup between tests.
    await db_session.commit()

    yield workspace, peer1, peer2, session, messages, documents


@pytest.fixture
def make_tool_context(tool_test_data: Any) -> Callable[..., ToolContext]:
    """Factory fixture to create ToolContext with custom parameters."""
    workspace, peer1, peer2, session, _messages, _ = tool_test_data
    shared_lock = asyncio.Lock()

    def _make_context(
        *,
        current_messages: list[models.Message] | None = None,
        include_observation_ids: bool = False,
        session_name: str | None = None,
        run_id: str | None = None,
        agent_type: str | None = None,
        parent_category: str | None = None,
        evidence: EvidenceAccumulator | None = None,
    ) -> ToolContext:
        return ToolContext(
            workspace_name=workspace.name,
            observer=peer1.name,
            observed=peer2.name,
            session_name=session_name if session_name is not None else session.name,
            current_messages=current_messages,
            include_observation_ids=include_observation_ids,
            db_lock=shared_lock,
            run_id=run_id,
            agent_type=agent_type,
            parent_category=parent_category,
            evidence=evidence,
        )

    return _make_context


# =============================================================================
# Unit Tests: Observation Tools
# =============================================================================


@pytest.mark.asyncio
class TestCreateObservations:
    """Tests for _handle_create_observations_impl."""

    async def test_deriver_context_creates_with_message_ids(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        """Deriver context (with current_messages) links observations to source messages.

        Note: Deriver is now explicit-only. Deductive/inductive observations are
        created only by the Dreamer agent.
        """
        workspace, peer1, peer2, _session, messages, _ = tool_test_data
        ctx = make_tool_context(current_messages=messages)

        result = await _handle_create_observations_impl(
            ctx,
            {
                "observations": [
                    {"content": "Likes tea", "level": "explicit"},
                    {"content": "Enjoys reading", "level": "explicit"},
                ]
            },
        )

        assert "Created 2 observations" in result
        assert "2 explicit" in result

        # Verify DB state
        stmt = select(models.Document).where(
            models.Document.workspace_name == workspace.name,
            models.Document.observer == peer1.name,
            models.Document.observed == peer2.name,
            models.Document.content.in_(["Likes tea", "Enjoys reading"]),
        )
        docs = (await db_session.execute(stmt)).scalars().all()
        assert len(docs) == 2

    async def test_dialectic_context_forces_deductive(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        """Dialectic context (no current_messages) forces observations to be deductive."""
        *_, documents = tool_test_data
        source_ids = [documents[0].id, documents[1].id]
        ctx = make_tool_context(current_messages=None)

        result = await _handle_create_observations_impl(
            ctx,
            {
                "observations": [
                    {
                        "content": "Inferred preference for quiet spaces",
                        "source_ids": list(source_ids),
                        "premises": [
                            "User mentioned working in libraries",
                            "User avoids noisy cafes",
                        ],
                    },
                ]
            },
        )

        assert "Created 1 observations" in result
        assert "1 deductive" in result

        # Verify the document was created as deductive with source_ids
        stmt = select(models.Document).where(
            models.Document.content == "Inferred preference for quiet spaces"
        )
        doc = (await db_session.execute(stmt)).scalar_one_or_none()
        assert doc is not None
        assert doc.level == "deductive"
        assert doc.source_ids == source_ids

    async def test_non_deriver_context_rejects_explicit(
        self,
        db_session: AsyncSession,
        make_tool_context: Callable[..., ToolContext],
    ):
        """Session-purity invariant: agents without current_messages (dreamer
        specialists, dialectic) must not create explicit-level observations,
        even when they pass level='explicit' to the generic tool."""
        ctx = make_tool_context(current_messages=None)

        result = await _handle_create_observations_impl(
            ctx,
            {
                "observations": [
                    {"content": "Claims to be a doctor", "level": "explicit"},
                ]
            },
        )

        assert isinstance(result, str)
        assert "ERROR" in result
        assert "explicit" in result

        # Verify nothing landed in the DB
        stmt = select(models.Document).where(
            models.Document.content == "Claims to be a doctor"
        )
        doc = (await db_session.execute(stmt)).scalar_one_or_none()
        assert doc is None

    async def test_source_ids_display_prefix_is_stripped(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        """Models sometimes copy the '[id:xxx]' display format into source_ids;
        the prefix must be stripped so provenance links reference real IDs."""
        *_, documents = tool_test_data
        ctx = make_tool_context(current_messages=None)

        result = await _handle_create_observations_impl(
            ctx,
            {
                "observations": [
                    {
                        "content": "Inferred preference for early mornings",
                        "source_ids": [
                            f"id:{documents[0].id}",
                            f"ID:{documents[1].id}",
                        ],
                        "premises": [
                            "User schedules meetings before 9am",
                            "User mentions waking at 5:30",
                        ],
                    },
                ]
            },
        )

        assert "Created 1 observations" in result

        stmt = select(models.Document).where(
            models.Document.content == "Inferred preference for early mornings"
        )
        doc = (await db_session.execute(stmt)).scalar_one_or_none()
        assert doc is not None
        assert doc.source_ids == [documents[0].id, documents[1].id]

    async def test_fabricated_source_ids_reject_ungrounded_observation(
        self,
        db_session: AsyncSession,
        make_tool_context: Callable[..., ToolContext],
    ):
        """An observation whose cited source_ids resolve to no existing
        documents must be rejected and surfaced as a failure, not persisted
        with false provenance."""
        ctx = make_tool_context(current_messages=None)

        result = await _handle_create_observations_impl(
            ctx,
            {
                "observations": [
                    {
                        "content": "Conclusion citing invented evidence",
                        "source_ids": [
                            "fabricated-id-that-does-not-exist-1",
                            "fabricated-id-that-does-not-exist-2",
                        ],
                        "premises": ["Premise that was never observed"],
                    },
                ]
            },
        )

        assert "Created 0 observations" in result
        assert "source_ids" in str(result)

        stmt = select(models.Document).where(
            models.Document.content == "Conclusion citing invented evidence"
        )
        doc = (await db_session.execute(stmt)).scalar_one_or_none()
        assert doc is None

    async def test_fabricated_source_ids_stripped_when_real_source_remains(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        """Fabricated ids are dropped while the observation survives on its
        remaining real sources."""
        *_, documents = tool_test_data
        real_id = documents[0].id
        ctx = make_tool_context(current_messages=None)

        result = await _handle_create_observations_impl(
            ctx,
            {
                "observations": [
                    {
                        "content": "Conclusion citing mixed evidence",
                        "source_ids": [real_id, "fabricated-id-that-does-not-exist"],
                        "premises": ["User likes coffee"],
                    },
                ]
            },
        )

        assert "Created 1 observations" in result

        stmt = select(models.Document).where(
            models.Document.content == "Conclusion citing mixed evidence"
        )
        doc = (await db_session.execute(stmt)).scalar_one_or_none()
        assert doc is not None
        assert doc.source_ids == [real_id]

    async def test_contradiction_rejected_when_only_one_real_source_remains(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        """A contradiction must still have two real sources after fabricated
        source IDs are removed."""
        *_, documents = tool_test_data
        real_id = documents[0].id
        ctx = make_tool_context(current_messages=None)

        result = await _handle_create_observations_impl(
            ctx,
            {
                "observations": [
                    {
                        "content": "Conflicting claims with one invented citation",
                        "level": "contradiction",
                        "source_ids": [
                            real_id,
                            "fabricated-id-that-does-not-exist",
                        ],
                        "sources": [
                            "The user said they prefer tea",
                            "The user said they prefer coffee",
                        ],
                    },
                ]
            },
        )

        assert "Created 0 observations" in result
        assert "Failed 1" in result
        assert "requires at least 2 real source(s)" in str(result)

        stmt = select(models.Document).where(
            models.Document.content == "Conflicting claims with one invented citation"
        )
        doc = (await db_session.execute(stmt)).scalar_one_or_none()
        assert doc is None

    async def test_mixed_batch_keeps_grounded_rejects_ungrounded(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        """A batch mixing grounded and ungrounded observations persists only
        the grounded one and reports the other as failed."""
        *_, documents = tool_test_data
        real_id = documents[1].id
        ctx = make_tool_context(current_messages=None)

        result = await _handle_create_observations_impl(
            ctx,
            {
                "observations": [
                    {
                        "content": "Grounded conclusion",
                        "source_ids": [real_id],
                        "premises": ["User works remotely"],
                    },
                    {
                        "content": "Ungrounded conclusion",
                        "source_ids": ["fabricated-id-that-does-not-exist"],
                        "premises": ["Premise that was never observed"],
                    },
                ]
            },
        )

        assert "Created 1 observations" in result
        assert "Failed 1" in result

        stmt = select(models.Document).where(
            models.Document.content.in_(
                ["Grounded conclusion", "Ungrounded conclusion"]
            )
        )
        docs = (await db_session.execute(stmt)).scalars().all()
        assert len(docs) == 1
        assert docs[0].content == "Grounded conclusion"

    async def test_empty_observations_list_returns_error(
        self, make_tool_context: Callable[..., ToolContext]
    ):
        """Empty observations list returns error message."""
        ctx = make_tool_context(current_messages=None)

        result = await _handle_create_observations_impl(ctx, {"observations": []})

        assert "ERROR" in result
        # Handlers may return ToolResult (); str() returns .content.
        assert "empty" in str(result).lower()

    async def test_non_object_observations_rejected_not_raised(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        """Bare-string items become per-item failures; valid siblings still land."""
        *_, documents = tool_test_data
        ctx = make_tool_context(current_messages=None)

        result = await _handle_create_observations_deductive(
            ctx,
            {
                "observations": [
                    "User prefers quiet spaces",
                    {
                        "content": "Valid sibling deduction",
                        "source_ids": [documents[0].id],
                        "premises": ["User works in libraries"],
                    },
                ]
            },
        )

        assert "Created 1 observations" in result
        assert "Failed 1" in result
        assert "must be an object" in str(result)

        stmt = select(models.Document).where(
            models.Document.content == "Valid sibling deduction"
        )
        doc = (await db_session.execute(stmt)).scalar_one_or_none()
        assert doc is not None
        assert doc.level == "deductive"

    async def test_nested_list_observation_rejected_not_raised(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        """A nested list item is a per-item failure; valid siblings still land."""
        *_, documents = tool_test_data
        ctx = make_tool_context(current_messages=None)
        inductive = {
            "source_ids": [documents[0].id, documents[1].id],
            "sources": ["User works in libraries", "User avoids noisy cafes"],
            "pattern_type": "preference",
            "confidence": "medium",
        }

        result = await _handle_create_observations_inductive(
            ctx,
            {
                "observations": [
                    {"content": "Top-level induction", **inductive},
                    [{"content": "Nested induction", **inductive}],
                ]
            },
        )

        assert "Created 1 observations" in result
        assert "Failed 1" in result
        assert "got list" in str(result)

        stmt = select(models.Document).where(
            models.Document.content.in_(["Top-level induction", "Nested induction"])
        )
        docs = (await db_session.execute(stmt)).scalars().all()
        assert [d.content for d in docs] == ["Top-level induction"]
        assert docs[0].level == "inductive"

    async def test_all_string_observations_returns_error(
        self, make_tool_context: Callable[..., ToolContext]
    ):
        """A list of only bare strings returns an error instead of raising."""
        ctx = make_tool_context(current_messages=None)

        result = await _handle_create_observations_inductive(
            ctx, {"observations": ["pattern one", "pattern two"]}
        )

        assert "ERROR: All observations failed validation" in str(result)
        assert "must be an object" in str(result)

    @pytest.mark.parametrize(
        "observations",
        [
            json.dumps([{"content": "Stringified", "source_ids": ["x"]}]),
            "not json at all",
            42,
            {"content": "Single object", "source_ids": ["x"]},
        ],
        ids=["json_string", "plain_string", "int", "single_object"],
    )
    async def test_non_list_observations_returns_error(
        self,
        make_tool_context: Callable[..., ToolContext],
        observations: Any,
    ):
        """Anything other than a list is rejected without coercion."""
        ctx = make_tool_context(current_messages=None)

        result = await _handle_create_observations_deductive(
            ctx, {"observations": observations}
        )

        assert "ERROR: observations must be a list of objects" in str(result)

    async def test_batch_embedding_failure_falls_back_to_individual_embeds(
        self,
        tool_test_data: Any,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """If batch embedding fails but individual embeds succeed, all observations are created."""
        workspace, peer1, peer2, session, _, _ = tool_test_data

        async def fail_batch_embed(
            _texts: list[str], **_kwargs: object
        ) -> list[list[float]]:
            raise RuntimeError("embedding provider timeout")

        async def succeed_single_embed(_content: str) -> list[float]:
            return [0.1, 0.2, 0.3]

        created_documents: list[Any] = []

        async def fake_create_documents(
            _db: AsyncSession,
            documents: list[Any],
            workspace_name: str,
            *,
            observer: str,
            observed: str,
            deduplicate: bool = False,
            history: DreamHistoryTarget | None = None,
        ) -> crud.CreateDocumentsResult:
            _ = (workspace_name, observer, observed, deduplicate, history)
            created_documents.extend(documents)
            return crud.CreateDocumentsResult(created_documents=documents)

        monkeypatch.setattr(
            "src.utils.agent_tools.embedding_client.simple_batch_embed",
            fail_batch_embed,
        )
        monkeypatch.setattr(
            "src.utils.agent_tools.embedding_client.embed",
            succeed_single_embed,
        )
        monkeypatch.setattr(
            "src.utils.agent_tools.crud.create_documents", fake_create_documents
        )

        result = await create_observations(
            observations=[
                schemas.ObservationInput(content="First obs", level="explicit"),
                schemas.ObservationInput(content="Second obs", level="explicit"),
            ],
            observer=peer1.name,
            observed=peer2.name,
            session_name=session.name,
            workspace_name=workspace.name,
            message_ids=[],
            message_created_at=str(datetime.now(UTC)),
        )

        assert isinstance(result, ObservationsCreatedResult)
        assert result.created_count == 2
        assert len(result.failed) == 0
        assert len(created_documents) == 2

    async def test_batch_embedding_failure_individual_embed_partial_failure(
        self,
        tool_test_data: Any,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """If batch embedding fails and some individual embeds also fail, only successful ones are created."""
        workspace, peer1, peer2, session, _, _ = tool_test_data

        async def fail_batch_embed(
            _texts: list[str], **_kwargs: object
        ) -> list[list[float]]:
            raise RuntimeError("embedding provider timeout")

        async def embed_per_observation(content: str) -> list[float]:
            if content == "Fails embed":
                raise RuntimeError("single-item embed failure")
            return [0.1, 0.2, 0.3]

        created_documents: list[Any] = []

        async def fake_create_documents(
            _db: AsyncSession,
            documents: list[Any],
            workspace_name: str,
            *,
            observer: str,
            observed: str,
            deduplicate: bool = False,
            history: DreamHistoryTarget | None = None,
        ) -> crud.CreateDocumentsResult:
            _ = (workspace_name, observer, observed, deduplicate, history)
            created_documents.extend(documents)
            return crud.CreateDocumentsResult(created_documents=documents)

        monkeypatch.setattr(
            "src.utils.agent_tools.embedding_client.simple_batch_embed",
            fail_batch_embed,
        )
        monkeypatch.setattr(
            "src.utils.agent_tools.embedding_client.embed",
            embed_per_observation,
        )
        monkeypatch.setattr(
            "src.utils.agent_tools.crud.create_documents", fake_create_documents
        )

        result = await create_observations(
            observations=[
                schemas.ObservationInput(content="Embeds fine", level="explicit"),
                schemas.ObservationInput(content="Fails embed", level="explicit"),
            ],
            observer=peer1.name,
            observed=peer2.name,
            session_name=session.name,
            workspace_name=workspace.name,
            message_ids=[],
            message_created_at=str(datetime.now(UTC)),
        )

        assert isinstance(result, ObservationsCreatedResult)
        assert result.created_count == 1
        assert len(result.failed) == 1
        assert result.failed[0].content_preview == "Fails embed"
        assert "Embedding failed" in result.failed[0].error
        assert len(created_documents) == 1
        assert created_documents[0].content == "Embeds fine"

    async def test_create_observations_filters_blank_content_before_embedding(
        self,
        tool_test_data: Any,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Blank or whitespace-only observations are dropped before embedding/persistence."""
        workspace, peer1, peer2, session, _, _ = tool_test_data
        created_documents: list[Any] = []

        async def fake_batch_embed(
            texts: list[str], **_kwargs: object
        ) -> list[list[float]]:
            assert texts == ["trimmed observation"]
            return [[0.4, 0.5, 0.6]]

        async def fake_create_documents(
            _db: AsyncSession,
            documents: list[Any],
            workspace_name: str,
            *,
            observer: str,
            observed: str,
            deduplicate: bool = False,
            history: DreamHistoryTarget | None = None,
        ) -> crud.CreateDocumentsResult:
            _ = (workspace_name, observer, observed, deduplicate, history)
            created_documents.extend(documents)
            return crud.CreateDocumentsResult(created_documents=documents)

        monkeypatch.setattr(
            "src.utils.agent_tools.embedding_client.simple_batch_embed",
            fake_batch_embed,
        )
        monkeypatch.setattr(
            "src.utils.agent_tools.crud.create_documents", fake_create_documents
        )

        result = await create_observations(
            observations=[
                schemas.ObservationInput(content="   ", level="explicit"),
                schemas.ObservationInput(
                    content=" trimmed observation ", level="explicit"
                ),
            ],
            observer=peer1.name,
            observed=peer2.name,
            session_name=session.name,
            workspace_name=workspace.name,
            message_ids=[],
            message_created_at=str(datetime.now(UTC)),
        )

        assert isinstance(result, ObservationsCreatedResult)
        assert result.created_count == 1
        assert len(result.failed) == 0
        assert len(created_documents) == 1
        assert created_documents[0].content == "trimmed observation"

    async def test_create_observations_embeds_with_truncate_on_oversize(
        self,
        tool_test_data: Any,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Storage path must opt into truncation so one long obs cannot drop the batch."""
        workspace, peer1, peer2, session, _, _ = tool_test_data
        captured: dict[str, object] = {}

        async def fake_batch_embed(
            texts: list[str], *, on_oversize: str = "raise", **_kwargs: object
        ) -> list[list[float]]:
            captured["texts"] = texts
            captured["on_oversize"] = on_oversize
            return [[0.1] for _ in texts]

        async def fake_create_documents(
            _db: AsyncSession,
            documents: list[Any],
            workspace_name: str,
            *,
            observer: str,
            observed: str,
            deduplicate: bool = False,
            history: DreamHistoryTarget | None = None,
        ) -> crud.CreateDocumentsResult:
            _ = (workspace_name, observer, observed, deduplicate, history)
            return crud.CreateDocumentsResult(created_documents=documents)

        monkeypatch.setattr(
            "src.utils.agent_tools.embedding_client.simple_batch_embed",
            fake_batch_embed,
        )
        monkeypatch.setattr(
            "src.utils.agent_tools.crud.create_documents", fake_create_documents
        )

        result = await create_observations(
            observations=[
                schemas.ObservationInput(content="short fact", level="explicit"),
                schemas.ObservationInput(content="long fact", level="explicit"),
            ],
            observer=peer1.name,
            observed=peer2.name,
            session_name=session.name,
            workspace_name=workspace.name,
            message_ids=[],
            message_created_at=str(datetime.now(UTC)),
        )

        assert isinstance(result, ObservationsCreatedResult)
        assert result.created_count == 2
        assert captured["on_oversize"] == "truncate"
        assert captured["texts"] == ["short fact", "long fact"]

    async def test_create_observations_skips_all_blank_content(
        self,
        tool_test_data: Any,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """All-blank observations short-circuit without embedding or persistence."""
        workspace, peer1, peer2, session, _, _ = tool_test_data
        batch_embed = AsyncMock()
        create_documents = AsyncMock()

        monkeypatch.setattr(
            "src.utils.agent_tools.embedding_client.simple_batch_embed",
            batch_embed,
        )
        monkeypatch.setattr(
            "src.utils.agent_tools.crud.create_documents", create_documents
        )

        result = await create_observations(
            observations=[
                schemas.ObservationInput(content=" ", level="explicit"),
                schemas.ObservationInput(content="\n\t", level="explicit"),
            ],
            observer=peer1.name,
            observed=peer2.name,
            session_name=session.name,
            workspace_name=workspace.name,
            message_ids=[],
            message_created_at=str(datetime.now(UTC)),
        )

        assert isinstance(result, ObservationsCreatedResult)
        assert result.created_count == 0
        assert len(result.failed) == 0
        batch_embed.assert_not_awaited()
        create_documents.assert_not_awaited()

    @pytest.mark.parametrize("deduplicate_setting", [True, False])
    async def test_create_observations_honors_deduplicate_setting(
        self,
        tool_test_data: Any,
        monkeypatch: pytest.MonkeyPatch,
        deduplicate_setting: bool,
    ):
        """create_observations forwards settings.DERIVER.DEDUPLICATE to create_documents.

        Guards against reintroducing a hardcoded deduplicate=True, which made
        DERIVER_DEDUPLICATE=false unable to disable dedup on this path (#989).
        """
        workspace, peer1, peer2, session, _, _ = tool_test_data
        monkeypatch.setattr(settings.DERIVER, "DEDUPLICATE", deduplicate_setting)

        captured: dict[str, Any] = {}

        async def fake_batch_embed(texts: list[str]) -> list[list[float]]:
            return [[0.1, 0.2, 0.3] for _ in texts]

        async def fake_create_documents(
            _db: AsyncSession,
            documents: list[Any],
            workspace_name: str,
            *,
            observer: str,
            observed: str,
            deduplicate: bool = False,
            history: DreamHistoryTarget | None = None,
        ) -> crud.CreateDocumentsResult:
            _ = (workspace_name, observer, observed, history)
            captured["deduplicate"] = deduplicate
            return crud.CreateDocumentsResult(created_documents=documents)

        monkeypatch.setattr(
            "src.utils.agent_tools.embedding_client.simple_batch_embed",
            fake_batch_embed,
        )
        monkeypatch.setattr(
            "src.utils.agent_tools.crud.create_documents", fake_create_documents
        )

        result = await create_observations(
            observations=[
                schemas.ObservationInput(content="An observation", level="explicit"),
            ],
            observer=peer1.name,
            observed=peer2.name,
            session_name=session.name,
            workspace_name=workspace.name,
            message_ids=[],
            message_created_at=str(datetime.now(UTC)),
        )

        assert isinstance(result, ObservationsCreatedResult)
        assert captured["deduplicate"] is deduplicate_setting


class TestNormalizeObservationId:
    """Unit tests for _normalize_observation_id."""

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("doc_abc123", "doc_abc123"),
            ("id:doc_abc123", "doc_abc123"),
            ("ID:doc_abc123", "doc_abc123"),
            ("  id:doc_abc123  ", "doc_abc123"),
            ("id: doc_abc123", "doc_abc123"),
            # nanoid alphabet includes '-' and '_'; these must survive untouched
            ("3-bwp1hxCRkRbUh_nrqn0", "3-bwp1hxCRkRbUh_nrqn0"),
            ("id:3-bwp1hxCRkRbUh_nrqn0", "3-bwp1hxCRkRbUh_nrqn0"),
            ("_leading_underscore", "_leading_underscore"),
        ],
    )
    def test_normalization(self, raw: str, expected: str):
        assert _normalize_observation_id(raw) == expected


@pytest.mark.asyncio
class TestDeleteObservations:
    """Tests for _handle_delete_observations."""

    async def test_delete_valid_observation(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        """Successfully soft-deletes observation by ID."""
        _, _, _, _, _, documents = tool_test_data
        ctx = make_tool_context(include_observation_ids=True)

        doc_id = documents[0].id
        result = await _handle_delete_observations(ctx, {"observation_ids": [doc_id]})

        assert "Deleted 1 observations" in result

        # Expire the document so the identity map picks up the committed soft-delete
        db_session.expire(documents[0])
        # Verify soft-deletion (document still exists but has deleted_at timestamp)
        stmt = select(models.Document).where(models.Document.id == doc_id)
        doc = (await db_session.execute(stmt)).scalar_one_or_none()
        assert doc is not None
        assert doc.deleted_at is not None

    async def test_delete_invalid_id_handled_gracefully(
        self, make_tool_context: Callable[..., ToolContext]
    ):
        """Invalid observation IDs are handled without crashing."""
        ctx = make_tool_context(include_observation_ids=True)

        result = await _handle_delete_observations(
            ctx, {"observation_ids": ["nonexistent_id_12345"]}
        )

        # Should report 0 deleted (graceful handling)
        assert "Deleted 0 observations" in result

    @pytest.mark.parametrize(
        "shape", ["nested_list", "non_string_item", "json_string", "bare_string"]
    )
    async def test_malformed_observation_ids_rejected_without_deleting(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
        shape: str,
    ):
        """Anything other than a list of strings is rejected and deletes nothing."""
        *_, documents = tool_test_data
        doc_id: str = documents[0].id
        observation_ids: Any = {
            "nested_list": [[doc_id]],
            "non_string_item": [doc_id, 42],
            "json_string": json.dumps([doc_id]),
            "bare_string": doc_id,
        }[shape]
        ctx = make_tool_context(include_observation_ids=True)

        result = await _handle_delete_observations(
            ctx, {"observation_ids": observation_ids}
        )

        assert "ERROR: observation_ids must be a list of observation ID strings" in (
            str(result)
        )
        db_session.expire(documents[0])
        stmt = select(models.Document).where(models.Document.id == doc_id)
        doc = (await db_session.execute(stmt)).scalar_one()
        assert doc.deleted_at is None

    async def test_delete_batch_emits_levels_for_successful_only(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Batch delete with mixed levels emits levels only for rows actually deleted."""
        workspace, peer1, peer2, session, _messages, documents = tool_test_data

        # Add two extra documents with non-explicit levels so the batch spans levels.
        deductive_doc = models.Document(
            workspace_name=workspace.name,
            observer=peer1.name,
            observed=peer2.name,
            content="Works in tech",
            embedding=[0.42] * 1536,
            session_name=session.name,
            level="deductive",
            metadata={},
        )
        inductive_doc = models.Document(
            workspace_name=workspace.name,
            observer=peer1.name,
            observed=peer2.name,
            content="Tends to be an early riser",
            embedding=[0.43] * 1536,
            session_name=session.name,
            level="inductive",
            metadata={},
        )
        db_session.add_all([deductive_doc, inductive_doc])
        await db_session.flush()
        await db_session.refresh(deductive_doc)
        await db_session.refresh(inductive_doc)
        await db_session.commit()

        # Capture emitted telemetry events.
        from src.telemetry.events import AgentToolConclusionsDeletedEvent
        from src.telemetry.events.base import BaseEvent
        from src.utils import agent_tools as agent_tools_module

        captured: list[BaseEvent] = []

        def _capture(event: BaseEvent) -> None:
            captured.append(event)

        monkeypatch.setattr(agent_tools_module, "emit", _capture)

        ctx = make_tool_context(
            include_observation_ids=True,
            run_id="test_run",
            agent_type="deduction",
            parent_category="dream",
        )

        explicit_doc_id = documents[0].id
        ids_to_delete = [
            explicit_doc_id,
            deductive_doc.id,
            inductive_doc.id,
            "nonexistent_id_12345",
        ]

        result = await _handle_delete_observations(
            ctx, {"observation_ids": ids_to_delete}
        )

        assert "Deleted 3 observations" in result
        assert len(captured) == 1
        event = captured[0]
        assert isinstance(event, AgentToolConclusionsDeletedEvent)
        assert event.conclusion_count == 3
        # RETURNING order is not guaranteed; compare as multiset.
        assert sorted(event.levels) == sorted(["explicit", "deductive", "inductive"])


@pytest.mark.asyncio
class TestGetRecentObservations:
    """Tests for _handle_get_recent_observations."""

    async def test_returns_formatted_observations(
        self, make_tool_context: Callable[..., ToolContext]
    ):
        """Returns recent observations in formatted output."""
        ctx = make_tool_context()

        result = await _handle_get_recent_observations(ctx, {"limit": 10})

        assert "Found" in result
        assert "observations" in result
        # Should contain some of our test observation content
        assert any(
            content in result
            for content in ["likes coffee", "works remotely", "prefers mornings"]
        )


# =============================================================================
# Unit Tests: Search Tools
# =============================================================================


@pytest.mark.asyncio
class TestSearchMemory:
    """Tests for _handle_search_memory."""

    async def test_returns_matching_observations(
        self,
        make_tool_context: Callable[..., ToolContext],
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Returns observations matching semantic query."""
        # Force pgvector queries since test documents are created directly in postgres
        monkeypatch.setattr(settings.VECTOR_STORE, "MIGRATED", False)

        ctx = make_tool_context()

        result = await _handle_search_memory(ctx, {"query": "coffee preferences"})

        assert "Found" in result
        assert "observations" in result

    async def test_returns_empty_message_when_no_results(
        self,
        db_session: AsyncSession,
        sample_data: tuple[models.Workspace, models.Peer],
    ):
        """Returns appropriate message when no observations match."""
        workspace, peer1 = sample_data

        # Create a peer with no observations
        peer2 = models.Peer(name=str(generate_nanoid()), workspace_name=workspace.name)
        db_session.add(peer2)
        await db_session.flush()

        # Create collection but no documents
        collection = models.Collection(
            workspace_name=workspace.name,
            observer=peer1.name,
            observed=peer2.name,
        )
        db_session.add(collection)
        await db_session.flush()

        ctx = ToolContext(
            workspace_name=workspace.name,
            observer=peer1.name,
            observed=peer2.name,
            session_name=None,
            current_messages=None,
            include_observation_ids=False,
            db_lock=asyncio.Lock(),
        )

        result = await _handle_search_memory(ctx, {"query": "anything"})

        assert "No observations found" in result

    async def test_reuses_single_embedding_for_dialectic_fallback(
        self,
        make_tool_context: Callable[..., ToolContext],
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Uses one embedding for query_documents and search_messages fallback."""
        ctx = make_tool_context()
        ctx.agent_type = "dialectic"

        embed_calls: list[str] = []
        query_embeddings: list[list[float] | None] = []
        fallback_embeddings: list[list[float] | None] = []

        async def fake_embed(query: str) -> list[float]:
            embed_calls.append(query)
            return [0.1, 0.2, 0.3]

        async def fake_query_documents(
            db: AsyncSession,
            workspace_name: str,
            query: str,
            *,
            observer: str,
            observed: str,
            top_k: int = 5,
            embedding: list[float] | None = None,
            **_kwargs: Any,
        ) -> list[models.Document]:
            _ = (db, workspace_name, query, observer, observed, top_k)
            query_embeddings.append(embedding)
            return []

        async def fake_search_messages(
            workspace_name: str,
            session_name: str | None,
            query: str,
            limit: int = 10,
            context_window: int = 2,
            embedding: list[float] | None = None,
            observer: str | None = None,
            **_kwargs: Any,
        ) -> list[tuple[list[models.Message], list[models.Message]]]:
            _ = (workspace_name, session_name, query, limit, context_window, observer)
            fallback_embeddings.append(embedding)
            msg = models.Message(
                workspace_name=ctx.workspace_name,
                session_name=ctx.session_name,
                peer_name=ctx.observed,
                content="Relevant fallback message",
                seq_in_session=1,
                token_count=5,
                created_at=datetime.now(UTC),
            )
            return [([msg], [msg])]

        monkeypatch.setattr("src.utils.agent_tools.embedding_client.embed", fake_embed)
        monkeypatch.setattr(
            "src.utils.agent_tools.crud.query_documents", fake_query_documents
        )
        monkeypatch.setattr(
            "src.utils.agent_tools.crud.search_messages",
            fake_search_messages,
        )

        result = await _handle_search_memory(ctx, {"query": "coffee preferences"})

        assert "No observations yet. Message search results:" in result
        assert embed_calls == ["coffee preferences"]
        assert len(query_embeddings) == 1
        assert len(fallback_embeddings) == 1
        assert query_embeddings[0] == fallback_embeddings[0]


class TestBoundedInt:
    """Unit tests for tool-input clamping."""

    def test_floors_nonpositive_to_one(self) -> None:
        assert _bounded_int(0, 10, hi=20) == 1
        assert _bounded_int(-5, 10, hi=20) == 1

    def test_caps_at_hi(self) -> None:
        assert _bounded_int(100, 10, hi=20) == 20

    def test_falls_back_on_bad_input(self) -> None:
        assert _bounded_int("Infinity", 10, hi=20) == 10
        assert _bounded_int(None, 10, hi=20) == 10


@pytest.mark.asyncio
class TestSearchMessages:
    """Tests for _handle_search_messages."""

    async def test_returns_message_snippets(
        self, make_tool_context: Callable[..., ToolContext]
    ):
        """Returns message snippets with context."""
        ctx = make_tool_context()

        result = await _handle_search_messages(ctx, {"query": "test message"})

        # handler may return ToolResult (with search metadata) or
        # a plain str. Both carry the result text; just check it's
        # introspectable as string content.
        from src.utils.types import ToolResult

        assert isinstance(result, str | ToolResult)

    async def test_limit_zero_is_floored_to_one(
        self,
        make_tool_context: Callable[..., ToolContext],
        monkeypatch: pytest.MonkeyPatch,
    ):
        """LLM-supplied limit=0 must not reach the vector store as top_k=0."""
        ctx = make_tool_context()
        seen_limits: list[int] = []

        async def fake_embed(query: str) -> list[float]:
            _ = query
            return [0.1, 0.2, 0.3]

        async def fake_search_messages(
            workspace_name: str,
            session_name: str | None,
            query: str,
            limit: int = 10,
            **_kwargs: Any,
        ) -> list[Any]:
            _ = (workspace_name, session_name, query)
            seen_limits.append(limit)
            return []

        monkeypatch.setattr("src.utils.agent_tools.embedding_client.embed", fake_embed)
        monkeypatch.setattr(
            "src.utils.agent_tools.crud.search_messages", fake_search_messages
        )

        await _handle_search_messages(ctx, {"query": "anything", "limit": 0})

        assert seen_limits == [1]

    @pytest.mark.parametrize("allowlist", [None, ["chat-a"]])
    async def test_reads_only_its_session_when_pinned(
        self,
        make_tool_context: Callable[..., ToolContext],
        monkeypatch: pytest.MonkeyPatch,
        allowlist: list[str] | None,
    ):
        """Unpinned, the search is scoped by the message allowlist rather than
        the session and the observer's memberships."""
        ctx = dataclasses.replace(
            make_tool_context(), message_session_allowlist=allowlist
        )
        seen: list[tuple[str | None, str | None]] = []

        async def fake_embed(query: str) -> list[float]:
            _ = query
            return [0.1, 0.2, 0.3]

        async def fake_search_messages(
            workspace_name: str,
            session_name: str | None,
            query: str,
            limit: int = 10,
            *,
            observer: str | None = None,
            **_kwargs: Any,
        ) -> list[Any]:
            _ = (workspace_name, query, limit)
            seen.append((session_name, observer))
            return []

        monkeypatch.setattr("src.utils.agent_tools.embedding_client.embed", fake_embed)
        monkeypatch.setattr(
            "src.utils.agent_tools.crud.search_messages", fake_search_messages
        )

        await _handle_search_messages(ctx, {"query": "anything"})

        pinned = allowlist is None
        assert seen == [(ctx.session_name, ctx.observer) if pinned else (None, None)]


class TestFormatMessageSnippets:
    """Regression tests for whole-snippet truncation (issue #1244)."""

    @staticmethod
    def _message(content: str) -> models.Message:
        return models.Message(
            public_id=generate_nanoid(),
            session_name="sess",
            content=content,
            token_count=0,
            seq_in_session=1,
            created_at=datetime.now(UTC),
            peer_name="alice",
            workspace_name="ws",
        )

    def test_no_truncation_when_under_budget(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Short snippets under the budget return unchanged with the signal False."""
        monkeypatch.setattr(settings.LLM, "MAX_TOOL_OUTPUT_CHARS", 100_000)
        snippet = ([self._message("hello world")], [self._message("hello world")])
        text, was_truncated, original_chars = _format_message_snippets(
            [snippet], "for query 'x'"
        )
        assert was_truncated is False
        assert original_chars == len(text)
        assert "hello world" in text

    def test_truncates_at_whole_snippet_boundaries(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Later snippets are dropped whole, and an omission notice is appended."""
        monkeypatch.setattr(settings.LLM, "MAX_TOOL_OUTPUT_CHARS", 500)
        snippets = [
            ([self._message("A" * 120)], [self._message("A" * 120)]),
            ([self._message("B" * 120)], [self._message("B" * 120)]),
            ([self._message("C" * 120)], [self._message("C" * 120)]),
        ]
        text, was_truncated, original_chars = _format_message_snippets(
            snippets, "for query 'x'"
        )
        assert was_truncated is True
        assert original_chars > 500
        # First snippet present, later ones omitted whole (not mid-snippet).
        assert "Snippet 1" in text
        assert "Snippet 2" not in text
        assert "Snippet 3" not in text
        # Loss is legible to the model.
        assert "1 of 3 snippets shown" in text
        assert "2 omitted" in text
        # Final string stays within the budget (notice included).
        assert len(text) <= 500

    def test_single_oversized_snippet_falls_back_to_head_truncation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A single snippet larger than the budget still returns a leading portion."""
        monkeypatch.setattr(settings.LLM, "MAX_TOOL_OUTPUT_CHARS", 200)
        snippet = ([self._message("Z" * 500)], [self._message("Z" * 500)])
        text, was_truncated, original_chars = _format_message_snippets(
            [snippet], "for query 'x'"
        )
        assert was_truncated is True
        assert original_chars > 200
        assert len(text) > 0
        assert "OUTPUT TRUNCATED" in text

    def test_uses_actual_notice_length_not_fixed_reserve(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A snippet whose omission notice fits is kept whole, not head-truncated.

        Regression for the fixed 80-char ``notice_reserve``: when the first
        snippet plus its ~58-char notice fits the budget but the 80-char
        reserve does not, the old code fell through to head-truncation and
        could split the next snippet mid-way.
        """
        snippets = [
            ([self._message("A" * 120)], [self._message("A" * 120)]),
            ([self._message("B" * 500)], [self._message("B" * 500)]),
        ]
        # Measure the single-snippet output (header + snippet 1) at a
        # huge budget so it is not truncated.
        monkeypatch.setattr(settings.LLM, "MAX_TOOL_OUTPUT_CHARS", 1_000_000)
        single, _, _ = _format_message_snippets([snippets[0]], "for query 'x'")

        # Budget = single-snippet length + 70. The real omission notice
        # (~58 chars) fits; the old fixed 80-char reserve did not.
        monkeypatch.setattr(settings.LLM, "MAX_TOOL_OUTPUT_CHARS", len(single) + 70)
        text, was_truncated, original_chars = _format_message_snippets(
            snippets, "for query 'x'"
        )
        assert was_truncated is True
        assert original_chars > len(single) + 70
        # Snippet 1 kept whole; snippet 2 dropped whole (not head-truncated in).
        assert "Snippet 1" in text
        assert "Snippet 2" not in text
        assert "1 of 2 snippets shown" in text
        assert len(text) <= len(single) + 70


@pytest.mark.asyncio
class TestGrepMessages:
    """Tests for _handle_grep_messages."""

    async def test_exact_text_match(
        self, make_tool_context: Callable[..., ToolContext]
    ):
        """Finds messages with exact text match."""
        ctx = make_tool_context()

        # Search for peer2's name which should be in messages
        result = await _handle_grep_messages(ctx, {"text": "Test message"})

        # Should find our test messages
        assert isinstance(result, str)

    async def test_missing_text_param_returns_error(
        self, make_tool_context: Callable[..., ToolContext]
    ):
        """Returns error when text parameter is missing."""
        ctx = make_tool_context()

        result = await _handle_grep_messages(ctx, {"text": ""})

        assert "ERROR" in result


@pytest.mark.asyncio
class TestSearchMessagesTemporal:
    """Tests for _handle_search_messages_temporal."""

    async def test_reuses_precomputed_embedding(
        self,
        make_tool_context: Callable[..., ToolContext],
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Embeds once and forwards the precomputed embedding to CRUD search."""
        ctx = make_tool_context()

        embed_calls: list[str] = []
        forwarded_embeddings: list[list[float] | None] = []

        async def fake_embed(query: str) -> list[float]:
            embed_calls.append(query)
            return [0.9, 0.1, 0.3]

        async def fake_search_messages_temporal(
            workspace_name: str,
            session_name: str | None,
            query: str,
            after_date: datetime | None = None,
            before_date: datetime | None = None,
            limit: int = 10,
            context_window: int = 2,
            embedding: list[float] | None = None,
            observer: str | None = None,
            **_kwargs: Any,
        ) -> list[tuple[list[models.Message], list[models.Message]]]:
            _ = (
                workspace_name,
                session_name,
                query,
                after_date,
                before_date,
                limit,
                context_window,
                observer,
            )
            forwarded_embeddings.append(embedding)
            msg = models.Message(
                workspace_name=ctx.workspace_name,
                session_name=ctx.session_name,
                peer_name=ctx.observed,
                content="Relevant temporal fallback message",
                seq_in_session=1,
                token_count=5,
                created_at=datetime.now(UTC),
            )
            return [([msg], [msg])]

        monkeypatch.setattr("src.utils.agent_tools.embedding_client.embed", fake_embed)
        monkeypatch.setattr(
            "src.utils.agent_tools.crud.search_messages_temporal",
            fake_search_messages_temporal,
        )

        result = await _handle_search_messages_temporal(
            ctx,
            {
                "query": "when did this happen",
                "after_date": "2024-01-01",
                "before_date": "2024-12-31",
            },
        )

        assert "Found" in result
        assert embed_calls == ["when did this happen"]
        assert forwarded_embeddings == [[0.9, 0.1, 0.3]]


@pytest.mark.asyncio
class TestGetMessagesByDateRange:
    """Tests for _handle_get_messages_by_date_range."""

    async def test_date_filtering_works(
        self, make_tool_context: Callable[..., ToolContext]
    ):
        """Filters messages by date range."""
        ctx = make_tool_context()

        # Get messages from today
        today = datetime.now(UTC).date().isoformat()
        result = await _handle_get_messages_by_date_range(
            ctx, {"after_date": today, "limit": 10}
        )

        assert isinstance(result, str)
        # Should either find messages or report none found
        assert "Found" in result or "No messages found" in result


# =============================================================================
# Unit Tests: Context Tools
# =============================================================================


@pytest.mark.asyncio
class TestGetObservationContext:
    """Tests for _handle_get_observation_context."""

    async def test_retrieves_surrounding_messages(
        self, tool_test_data: Any, make_tool_context: Callable[..., ToolContext]
    ):
        """Retrieves messages and their context."""
        _, _, _, _, messages, _ = tool_test_data
        ctx = make_tool_context()

        result = await _handle_get_observation_context(
            ctx, {"message_ids": [messages[2].public_id]}
        )

        assert "Retrieved" in result or "No messages found" in result


async def _conclusion_citing(
    db_session: AsyncSession,
    tool_test_data: Any,
    *messages: models.Message,
    content: str = "User likes tea",
    session_name: str | None = None,
) -> str:
    """Add an explicit conclusion to the test collection that cites `messages`."""
    workspace, peer1, peer2, session, _, _ = tool_test_data
    document = models.Document(
        workspace_name=workspace.name,
        observer=peer1.name,
        observed=peer2.name,
        content=content,
        level="explicit",
        session_name=session_name or session.name,
        source_message_ids=[m.public_id for m in messages],
    )
    db_session.add(document)
    await db_session.commit()
    return document.id


async def _other_session_message(
    db_session: AsyncSession, tool_test_data: Any
) -> models.Message:
    """A message of the observed peer in a second session."""
    workspace, _, peer2, _, _, _ = tool_test_data
    other = models.Session(name=str(generate_nanoid()), workspace_name=workspace.name)
    db_session.add(other)
    await db_session.flush()
    message = models.Message(
        workspace_name=workspace.name,
        session_name=other.name,
        peer_name=peer2.name,
        content="Said in the other session",
        seq_in_session=1,
        token_count=10,
    )
    db_session.add(message)
    await db_session.commit()
    return message


def _unreadable_block(content: str) -> str:
    """The part of the output that lists what could not be read."""
    start = content.index("No readable source messages for:")
    return content[start : content.index("Use search_messages for these.", start)]


@pytest.mark.asyncio
class TestGetSourceMessages:
    """Tests for _handle_get_source_messages."""

    async def test_it_returns_the_cited_message_with_its_neighbours(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        _, _, _, _, messages, _ = tool_test_data
        doc_id = await _conclusion_citing(db_session, tool_test_data, messages[2])

        result = await _handle_get_source_messages(
            make_tool_context(), {"observation_ids": [doc_id]}
        )

        assert isinstance(result, ToolResult)
        content = result.content
        positions = [content.index(messages[i].content) for i in (1, 2, 3)]
        assert positions == sorted(positions)
        assert messages[0].content not in content
        assert messages[4].content not in content
        assert f"[id:{doc_id}] User likes tea" in content
        assert content.startswith("Source messages for 1 of 1 conclusions.")
        assert result.metadata["conclusions_with_messages"] == 1
        assert result.metadata["results_count"] == 3

    async def test_conclusions_citing_the_same_message_share_one_group(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        _, _, _, _, messages, _ = tool_test_data
        first = await _conclusion_citing(db_session, tool_test_data, messages[2])
        second = await _conclusion_citing(
            db_session, tool_test_data, messages[2], content="User drinks it daily"
        )

        result = await _handle_get_source_messages(
            make_tool_context(), {"observation_ids": [first, second]}
        )

        assert isinstance(result, ToolResult)
        assert result.content.count(messages[2].content) == 1
        assert result.content.count("--- Messages behind:") == 1
        assert f"[id:{first}] User likes tea" in result.content
        assert f"[id:{second}] User drinks it daily" in result.content
        assert result.metadata["conclusions_with_messages"] == 2

    async def test_ids_with_the_id_prefix_and_repeats_are_accepted(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        _, _, _, _, messages, _ = tool_test_data
        doc_id = await _conclusion_citing(db_session, tool_test_data, messages[2])

        result = await _handle_get_source_messages(
            make_tool_context(), {"observation_ids": [f"id:{doc_id}", doc_id]}
        )

        assert isinstance(result, ToolResult)
        assert result.metadata["conclusions_requested"] == 1
        assert messages[2].content in result.content

    async def test_unknown_ids_are_listed_as_unreadable(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        _, _, _, _, messages, _ = tool_test_data
        doc_id = await _conclusion_citing(db_session, tool_test_data, messages[2])
        unknown = "x" * 21

        result = await _handle_get_source_messages(
            make_tool_context(), {"observation_ids": [unknown, doc_id]}
        )

        assert isinstance(result, ToolResult)
        lines = result.content.splitlines()
        assert lines[0].startswith("Source messages for 1 of 2 conclusions.")
        assert lines[1:4] == [
            "No readable source messages for:",
            f"id:{unknown} (no conclusion with this id in this collection)",
            "Use search_messages for these.",
        ]

    async def test_a_conclusion_with_no_recorded_messages_is_listed_as_unreadable(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        uncited = await _conclusion_citing(db_session, tool_test_data)

        result = await _handle_get_source_messages(
            make_tool_context(), {"observation_ids": [uncited]}
        )

        assert isinstance(result, ToolResult)
        # Its text is shown, so the dream has something to search with.
        assert result.content == (
            "No readable source messages for:\n"
            + f"[id:{uncited}] User likes tea\n"
            + "Use search_messages for these."
        )
        assert result.metadata["results_count"] == 0

    async def test_an_unpinned_dream_does_not_read_a_session_outside_its_allowlist(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        _, _, _, session, messages, _ = tool_test_data
        allowed = await _conclusion_citing(db_session, tool_test_data, messages[2])
        other_message = await _other_session_message(db_session, tool_test_data)
        outside = await _conclusion_citing(
            db_session,
            tool_test_data,
            other_message,
            session_name=other_message.session_name,
        )
        ctx = replace(make_tool_context(), message_session_allowlist=[session.name])

        result = await _handle_get_source_messages(
            ctx, {"observation_ids": [allowed, outside]}
        )

        assert isinstance(result, ToolResult)
        assert messages[2].content in result.content
        assert other_message.content not in result.content
        assert f"[id:{outside}] User likes tea" in _unreadable_block(result.content)
        assert f"id:{allowed}" not in _unreadable_block(result.content)

    async def test_an_unpinned_dream_reads_each_session_it_may_read(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        _, _, _, session, messages, _ = tool_test_data
        first = await _conclusion_citing(db_session, tool_test_data, messages[2])
        other_message = await _other_session_message(db_session, tool_test_data)
        second = await _conclusion_citing(
            db_session,
            tool_test_data,
            other_message,
            session_name=other_message.session_name,
        )
        ctx = replace(
            make_tool_context(),
            message_session_allowlist=[session.name, other_message.session_name],
        )

        result = await _handle_get_source_messages(
            ctx, {"observation_ids": [first, second]}
        )

        assert isinstance(result, ToolResult)
        assert messages[2].content in result.content
        assert other_message.content in result.content
        assert result.content.count("--- Messages behind:") == 2

    async def test_a_pinned_dream_reads_only_its_session(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        _, _, _, _, messages, _ = tool_test_data
        mine = await _conclusion_citing(db_session, tool_test_data, messages[2])
        other_message = await _other_session_message(db_session, tool_test_data)
        outside = await _conclusion_citing(
            db_session,
            tool_test_data,
            other_message,
            session_name=other_message.session_name,
        )

        result = await _handle_get_source_messages(
            make_tool_context(), {"observation_ids": [mine, outside]}
        )

        assert isinstance(result, ToolResult)
        assert messages[2].content in result.content
        assert other_message.content not in result.content
        assert f"[id:{outside}] User likes tea" in _unreadable_block(result.content)

    async def test_an_empty_message_allowlist_reads_nothing(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        _, _, _, _, messages, _ = tool_test_data
        doc_id = await _conclusion_citing(db_session, tool_test_data, messages[2])
        ctx = replace(make_tool_context(), message_session_allowlist=[])

        result = await _handle_get_source_messages(ctx, {"observation_ids": [doc_id]})

        assert isinstance(result, ToolResult)
        assert result.content.startswith("No readable source messages for:")
        assert messages[2].content not in result.content

    @pytest.mark.parametrize("tool_input", [{"observation_ids": []}, {}])
    async def test_no_ids_is_an_error(
        self,
        make_tool_context: Callable[..., ToolContext],
        tool_input: dict[str, Any],
    ):
        result = await _handle_get_source_messages(make_tool_context(), tool_input)

        assert result == "ERROR: observation_ids must name at least one conclusion"

    async def test_long_output_keeps_the_unreadable_list(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
        monkeypatch: pytest.MonkeyPatch,
    ):
        _, _, _, _, messages, _ = tool_test_data
        doc_id = await _conclusion_citing(db_session, tool_test_data, messages[2])
        monkeypatch.setattr(settings.LLM, "MAX_TOOL_OUTPUT_CHARS", 400)

        result = await _handle_get_source_messages(
            make_tool_context(), {"observation_ids": ["x" * 21, doc_id]}
        )

        assert isinstance(result, ToolResult)
        assert "No readable source messages for:" in result.content
        assert result.metadata["was_truncated"] is True

    async def test_output_over_the_limit_names_the_conclusions_left_out(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
        monkeypatch: pytest.MonkeyPatch,
    ):
        _, _, _, _, messages, _ = tool_test_data
        first = await _conclusion_citing(db_session, tool_test_data, messages[0])
        second = await _conclusion_citing(
            db_session, tool_test_data, messages[4], content="User walks to work"
        )
        whole = await _handle_get_source_messages(
            make_tool_context(), {"observation_ids": [first, second]}
        )
        assert isinstance(whole, ToolResult)
        monkeypatch.setattr(
            settings.LLM, "MAX_TOOL_OUTPUT_CHARS", len(whole.content) - 1
        )

        result = await _handle_get_source_messages(
            make_tool_context(), {"observation_ids": [first, second]}
        )

        assert isinstance(result, ToolResult)
        # The first group is whole, the second is left out and named.
        assert messages[0].content in result.content
        assert messages[4].content not in result.content
        assert result.content.endswith(
            f"[Output limit reached. Not shown, ask again for: id:{second}]"
        )
        assert len(result.content) <= len(whole.content) - 1
        assert result.metadata["was_truncated"] is True
        assert result.metadata["result_chars_before_truncation"] == len(whole.content)

    async def test_a_first_group_over_the_limit_still_names_the_rest(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
        monkeypatch: pytest.MonkeyPatch,
    ):
        _, _, _, _, messages, _ = tool_test_data
        first = await _conclusion_citing(db_session, tool_test_data, messages[0])
        second = await _conclusion_citing(
            db_session, tool_test_data, messages[4], content="User walks to work"
        )
        whole = await _handle_get_source_messages(
            make_tool_context(), {"observation_ids": [first, second]}
        )
        assert isinstance(whole, ToolResult)
        marker = "--- Messages behind:"
        second_group = whole.content.index(marker, whole.content.index(marker) + 1)
        # Room for the header and most of the first group, but not all of it.
        limit = second_group - 10
        monkeypatch.setattr(settings.LLM, "MAX_TOOL_OUTPUT_CHARS", limit)

        result = await _handle_get_source_messages(
            make_tool_context(), {"observation_ids": [first, second]}
        )

        assert isinstance(result, ToolResult)
        assert f"[id:{first}] User likes tea" in result.content
        assert "[Cut at the output limit]" in result.content
        assert messages[4].content not in result.content
        assert result.content.endswith(
            f"[Output limit reached. Not shown, ask again for: id:{second}]"
        )
        assert len(result.content) <= limit
        assert result.metadata["was_truncated"] is True

    async def test_a_long_list_of_unknown_ids_stays_under_the_limit(
        self,
        make_tool_context: Callable[..., ToolContext],
        monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.setattr(settings.LLM, "MAX_TOOL_OUTPUT_CHARS", 300)
        unknown = [f"{n:021d}" for n in range(40)]

        result = await _handle_get_source_messages(
            make_tool_context(), {"observation_ids": unknown}
        )

        assert isinstance(result, ToolResult)
        assert result.content.startswith("No readable source messages for:")
        assert "[OUTPUT TRUNCATED" in result.content
        assert result.metadata["was_truncated"] is True

    async def test_it_records_the_messages_it_returned(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        _, _, _, _, messages, _ = tool_test_data
        doc_id = await _conclusion_citing(db_session, tool_test_data, messages[2])
        evidence = EvidenceAccumulator()

        await _handle_get_source_messages(
            make_tool_context(evidence=evidence), {"observation_ids": [doc_id]}
        )

        assert messages[2].public_id in evidence.messages


@pytest.mark.asyncio
class TestGetReasoningChain:
    """Tests for _handle_get_reasoning_chain."""

    async def _create_tree(
        self,
        db_session: AsyncSession,
        workspace: models.Workspace,
        observer: models.Peer,
        observed: models.Peer,
    ) -> tuple[models.Document, models.Document]:
        """Create a premise and a deductive conclusion derived from it."""
        premise = models.Document(
            workspace_name=workspace.name,
            observer=observer.name,
            observed=observed.name,
            content="User works late at night",
        )
        db_session.add(premise)
        await db_session.flush()

        derived = models.Document(
            workspace_name=workspace.name,
            observer=observer.name,
            observed=observed.name,
            content="User is likely a night owl",
            level="deductive",
            source_ids=[premise.id],
        )
        db_session.add(derived)
        # Commit so the handler's own tracked_db session can see the data.
        await db_session.commit()
        return premise, derived

    async def test_traverses_derived_conclusions(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        """Walking upward from a premise finds the conclusions derived from it."""
        workspace, peer1, peer2, _, _, _ = tool_test_data
        premise, derived = await self._create_tree(db_session, workspace, peer1, peer2)
        ctx = make_tool_context()

        result = await _handle_get_reasoning_chain(
            ctx, {"observation_id": premise.id, "direction": "conclusions"}
        )

        assert f"[id:{derived.id}]" in result
        assert "User is likely a night owl" in result

    async def test_traverses_premises(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        """Walking downward from a derived conclusion finds its premises."""
        workspace, peer1, peer2, _, _, _ = tool_test_data
        premise, derived = await self._create_tree(db_session, workspace, peer1, peer2)
        ctx = make_tool_context()

        result = await _handle_get_reasoning_chain(
            ctx, {"observation_id": derived.id, "direction": "premises"}
        )

        assert f"[id:{premise.id}]" in result
        assert "User works late at night" in result

    async def test_leaf_has_no_derived_conclusions(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        """A conclusion nothing was derived from reports none found."""
        workspace, peer1, peer2, _, _, _ = tool_test_data
        _, derived = await self._create_tree(db_session, workspace, peer1, peer2)
        ctx = make_tool_context()

        result = await _handle_get_reasoning_chain(
            ctx, {"observation_id": derived.id, "direction": "conclusions"}
        )

        assert "None found" in result


# =============================================================================
# Unit Tests: Peer Card Tools
# =============================================================================


@pytest.mark.asyncio
class TestEditPeerCard:
    """Tests for _handle_edit_peer_card."""

    async def _card(
        self, db_session: AsyncSession, workspace: Any, peer1: Any, peer2: Any
    ) -> list[str] | None:
        await db_session.refresh(peer1)
        return await crud.get_peer_card(
            db_session,
            workspace_name=workspace.name,
            observer=peer1.name,
            observed=peer2.name,
        )

    async def test_adds_removes_and_replaces_in_one_call(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        workspace, peer1, peer2, _, _, _ = tool_test_data
        ctx = make_tool_context()
        await _handle_update_peer_card(
            ctx,
            {
                "content": [
                    "IDENTITY: Name: John",
                    "ATTRIBUTE: Location: NYC",
                    "ATTRIBUTE: Tool: Vim",
                ]
            },
        )

        result = await _handle_edit_peer_card(
            ctx,
            {
                "add": ["ATTRIBUTE: Tool: Zed", "ATTRIBUTE: Employer: Acme"],
                # Matched case- and whitespace-insensitively.
                "remove": ["attribute: tool:   vim"],
            },
        )

        assert isinstance(result, ToolResult)
        assert result.metadata["peer_card_updated"] is True
        assert "added 2, removed 1" in result.content
        assert await self._card(db_session, workspace, peer1, peer2) == [
            "IDENTITY: Name: John",
            "ATTRIBUTE: Location: NYC",
            "ATTRIBUTE: Tool: Zed",
            "ATTRIBUTE: Employer: Acme",
        ]

    async def test_creates_a_card_when_there_is_none(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        workspace, peer1, peer2, _, _, _ = tool_test_data
        ctx = make_tool_context()
        await _handle_edit_peer_card(ctx, {"add": ["IDENTITY: Name: John"]})
        assert await self._card(db_session, workspace, peer1, peer2) == [
            "IDENTITY: Name: John"
        ]

    async def test_full_card_takes_a_swap_but_refuses_growth(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        workspace, peer1, peer2, _, _, _ = tool_test_data
        ctx = make_tool_context()
        full = [f"IDENTITY: Aliases: alias-{i}" for i in range(MAX_PEER_CARD_FACTS)]
        await _handle_update_peer_card(ctx, {"content": full})

        refused = await _handle_edit_peer_card(
            ctx, {"add": ["ATTRIBUTE: Employer: Acme"]}
        )
        assert isinstance(refused, str)
        assert "Not applied" in refused and "Remove at least 1" in refused
        assert await self._card(db_session, workspace, peer1, peer2) == full

        swapped = await _handle_edit_peer_card(
            ctx,
            {
                "add": ["ATTRIBUTE: Employer: Acme"],
                "remove": ["IDENTITY: Aliases: alias-0"],
            },
        )
        assert isinstance(swapped, ToolResult)
        assert await self._card(db_session, workspace, peer1, peer2) == [
            *full[1:],
            "ATTRIBUTE: Employer: Acme",
        ]

    async def test_card_over_the_limit_can_shrink_but_not_grow(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        workspace, peer1, peer2, _, _, _ = tool_test_data
        ctx = make_tool_context()
        # The API sets a card of any length; update_peer_card would truncate.
        oversized = [
            f"IDENTITY: Aliases: alias-{i}" for i in range(MAX_PEER_CARD_FACTS + 5)
        ]
        card_write = await crud.set_peer_card(
            db_session,
            workspace_name=workspace.name,
            peer_card=oversized,
            observer=peer1.name,
            observed=peer2.name,
        )
        await db_session.commit()
        await card_write.post_commit()

        refused = await _handle_edit_peer_card(
            ctx, {"add": ["ATTRIBUTE: Employer: Acme"]}
        )
        assert isinstance(refused, str)
        assert "Not applied" in refused and "Remove at least 1" in refused

        removed = await _handle_edit_peer_card(
            ctx, {"remove": ["IDENTITY: Aliases: alias-0"]}
        )
        assert isinstance(removed, ToolResult)
        assert "over the limit of 40: it can shrink but not grow" in removed.content
        assert await self._card(db_session, workspace, peer1, peer2) == oversized[1:]

    async def test_reports_invalid_additions_and_applies_the_rest(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        workspace, peer1, peer2, _, _, _ = tool_test_data
        ctx = make_tool_context()
        await _handle_update_peer_card(ctx, {"content": ["IDENTITY: Name: John"]})

        result = await _handle_edit_peer_card(
            ctx, {"add": ["ATTRIBUTE: Location: NYC", "TRAIT: Analytical"]}
        )

        assert isinstance(result, ToolResult)
        assert "Rejected 1 of 2" in result.content
        assert await self._card(db_session, workspace, peer1, peer2) == [
            "IDENTITY: Name: John",
            "ATTRIBUTE: Location: NYC",
        ]

    async def test_a_removal_not_on_the_card_refuses_the_whole_edit(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        workspace, peer1, peer2, _, _, _ = tool_test_data
        ctx = make_tool_context()
        card = ["IDENTITY: Name: John", "ATTRIBUTE: Works on project Foo"]
        await _handle_update_peer_card(ctx, {"content": card})

        # A paraphrased removal must not leave the old entry beside the new one.
        result = await _handle_edit_peer_card(
            ctx,
            {
                "add": ["ATTRIBUTE: Works on project Bar"],
                "remove": [
                    "IDENTITY: Name: John",
                    "ATTRIBUTE: Works on Foo",
                ],
            },
        )

        assert isinstance(result, str)
        assert "Not applied" in result and "not on the card" in result
        assert "ATTRIBUTE: Works on Foo" in result
        assert await self._card(db_session, workspace, peer1, peer2) == card

    async def test_a_rejected_replacement_refuses_the_whole_edit(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        workspace, peer1, peer2, _, _, _ = tool_test_data
        ctx = make_tool_context()
        card = ["IDENTITY: Name: John", "ATTRIBUTE: Works on project Foo"]
        await _handle_update_peer_card(ctx, {"content": card})

        # The replacement fails validation (TRAIT is not an allowed kind), so
        # the old entry must stay rather than vanish with nothing in its place.
        result = await _handle_edit_peer_card(
            ctx,
            {
                "add": ["TRAIT: Works on project Bar"],
                "remove": ["ATTRIBUTE: Works on project Foo"],
            },
        )

        assert isinstance(result, str)
        assert "Not applied" in result
        assert await self._card(db_session, workspace, peer1, peer2) == card

    async def test_no_op_and_empty_edits_do_not_write(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        workspace, peer1, peer2, _, _, _ = tool_test_data
        ctx = make_tool_context()
        await _handle_update_peer_card(ctx, {"content": ["IDENTITY: Name: John"]})

        assert "Nothing to edit" in await _handle_edit_peer_card(ctx, {})
        assert "No change" in await _handle_edit_peer_card(
            ctx, {"add": ["IDENTITY: name:  JOHN"]}
        )
        assert "leave the card empty" in await _handle_edit_peer_card(
            ctx, {"remove": ["IDENTITY: Name: John"]}
        )
        assert await self._card(db_session, workspace, peer1, peer2) == [
            "IDENTITY: Name: John"
        ]


@pytest.mark.asyncio
class TestUpdatePeerCard:
    """Tests for _handle_update_peer_card."""

    async def test_creates_peer_card(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        """Creates/updates peer card with facts."""
        workspace, peer1, peer2, _, _, _ = tool_test_data
        ctx = make_tool_context()

        result = await _handle_update_peer_card(
            ctx,
            {
                "content": [
                    "IDENTITY: Name: John",
                    "ATTRIBUTE: Location: NYC",
                    "ATTRIBUTE: Occupation: Engineer",
                ]
            },
        )

        assert "Updated peer card" in result

        # Refresh the observer so the identity map picks up the committed update
        await db_session.refresh(peer1)
        # Verify DB state
        peer_card = await crud.get_peer_card(
            db_session,
            workspace_name=workspace.name,
            observer=peer1.name,
            observed=peer2.name,
        )
        assert peer_card is not None
        assert "IDENTITY: Name: John" in peer_card

    async def test_deduplicates_and_caps_peer_card(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        """Normalizes peer card updates to avoid unbounded growth."""
        workspace, peer1, peer2, _, _, _ = tool_test_data
        ctx = make_tool_context()

        oversized = [
            "IDENTITY: Name: John",
            "  IDENTITY: Name: John  ",
            "",
            "   ",
        ]
        oversized.extend(
            [f"IDENTITY: Aliases: alias-{i}" for i in range(MAX_PEER_CARD_FACTS + 5)]
        )

        await _handle_update_peer_card(ctx, {"content": oversized})

        # Refresh the observer so the identity map picks up the committed update
        await db_session.refresh(peer1)
        peer_card = await crud.get_peer_card(
            db_session,
            workspace_name=workspace.name,
            observer=peer1.name,
            observed=peer2.name,
        )
        assert peer_card is not None
        assert len(peer_card) == MAX_PEER_CARD_FACTS
        assert all(line.strip() for line in peer_card)
        assert peer_card.count("IDENTITY: Name: John") == 1

    async def test_none_content_preserves_existing_card(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        """None content should not overwrite the existing peer card."""
        workspace, peer1, peer2, _, _, _ = tool_test_data
        ctx = make_tool_context()

        # First, create a valid peer card
        await _handle_update_peer_card(
            ctx,
            {"content": ["IDENTITY: Name: Alice", "ATTRIBUTE: Location: NYC"]},
        )

        # Now attempt to update with None — should be a no-op
        result = await _handle_update_peer_card(ctx, {"content": None})
        assert "empty" in str(result).lower()

        # Refresh the observer so the identity map picks up the committed update
        await db_session.refresh(peer1)
        # Verify original card is preserved
        peer_card = await crud.get_peer_card(
            db_session,
            workspace_name=workspace.name,
            observer=peer1.name,
            observed=peer2.name,
        )
        assert peer_card is not None
        assert "IDENTITY: Name: Alice" in peer_card

    async def test_empty_list_preserves_existing_card(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        """Empty list should not clear the existing peer card."""
        workspace, peer1, peer2, _, _, _ = tool_test_data
        ctx = make_tool_context()

        # First, create a valid peer card
        await _handle_update_peer_card(
            ctx,
            {"content": ["IDENTITY: Name: Bob", "ATTRIBUTE: Age: 30"]},
        )

        # Now attempt to update with empty list — should be a no-op
        result = await _handle_update_peer_card(ctx, {"content": []})
        assert "empty" in str(result).lower()

        # Refresh the observer so the identity map picks up the committed update
        await db_session.refresh(peer1)
        # Verify original card is preserved
        peer_card = await crud.get_peer_card(
            db_session,
            workspace_name=workspace.name,
            observer=peer1.name,
            observed=peer2.name,
        )
        assert peer_card is not None
        assert "IDENTITY: Name: Bob" in peer_card

    async def test_rejects_entries_without_allowed_prefix(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        """Entries without an allowed prefix are dropped; valid entries pass through."""
        from src.utils.types import ToolResult

        workspace, peer1, peer2, _, _, _ = tool_test_data
        ctx = make_tool_context()

        result = await _handle_update_peer_card(
            ctx,
            {
                "content": [
                    "IDENTITY: Name: Carol",
                    "Age: 39+",  # rejected: no prefix
                    "Daughter: Keyan",  # rejected: no prefix
                    "TRAIT: Methodical",  # rejected: TRAIT not allowed
                    "PREFERENCE: Tea",  # rejected: bare PREFERENCE not allowed
                    "ATTRIBUTE: Location: Germantown, TN",
                ]
            },
        )

        # Partial-reject success path must surface the rejection in the tool
        # response so the model can re-emit the dropped entries (with correct
        # prefixes) on a retry instead of silently losing them.
        assert isinstance(result, ToolResult)
        content_lower = str(result).lower()
        assert "updated peer card" in content_lower
        assert "rejected 4 of 6" in content_lower
        # At least one rejected sample should appear so the model knows what
        # to fix.
        assert "age: 39+" in content_lower or "trait: methodical" in content_lower
        assert result.metadata is not None
        assert result.metadata["peer_card_updated"] is True
        assert result.metadata["facts_count"] == 2
        assert result.metadata["rejected_count"] == 4

        await db_session.refresh(peer1)
        peer_card = await crud.get_peer_card(
            db_session,
            workspace_name=workspace.name,
            observer=peer1.name,
            observed=peer2.name,
        )
        assert peer_card is not None
        assert peer_card == [
            "IDENTITY: Name: Carol",
            "ATTRIBUTE: Location: Germantown, TN",
        ]

    async def test_all_entries_rejected_preserves_existing_card(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        """When every entry fails validation, the existing card is preserved."""
        workspace, peer1, peer2, _, _, _ = tool_test_data
        ctx = make_tool_context()

        await _handle_update_peer_card(ctx, {"content": ["IDENTITY: Name: Dana"]})

        result = await _handle_update_peer_card(
            ctx,
            {
                "content": [
                    "TRAIT: Detail-oriented",
                    "PREFERENCE: Coffee",
                    "Random unprefixed line",
                ]
            },
        )
        assert "rejected" in str(result).lower()

        await db_session.refresh(peer1)
        peer_card = await crud.get_peer_card(
            db_session,
            workspace_name=workspace.name,
            observer=peer1.name,
            observed=peer2.name,
        )
        assert peer_card == ["IDENTITY: Name: Dana"]

    async def test_strips_nul_before_validation_and_dedupe(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        """NUL is stripped before validation and dedupe, and never reaches jsonb."""
        from src.utils.types import ToolResult

        workspace, peer1, peer2, _, _, _ = tool_test_data
        ctx = make_tool_context()

        result = await _handle_update_peer_card(
            ctx,
            {
                "content": [
                    "IDENTITY: Name: Al\x00ice",
                    "IDENTITY: Name: Alice\x00",  # duplicate once stripped
                    "IDENTITY:\x00 Nick: Ali",  # prefix only valid once stripped
                    "IDENTITY: \x00",  # empty body once stripped
                    "ATTRIBUTE: Handle: \\u0000",  # literal text, not a NUL
                ]
            },
        )

        assert isinstance(result, ToolResult)
        assert "\x00" not in result.content
        assert result.metadata is not None
        assert result.metadata["facts_count"] == 3
        assert result.metadata["rejected_count"] == 1

        await db_session.refresh(peer1)
        peer_card = await crud.get_peer_card(
            db_session,
            workspace_name=workspace.name,
            observer=peer1.name,
            observed=peer2.name,
        )
        assert peer_card == [
            "IDENTITY: Name: Alice",
            "IDENTITY: Nick: Ali",
            "ATTRIBUTE: Handle: \\u0000",
        ]

    async def test_nul_only_update_preserves_existing_card(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        """An update that is empty once NUL is stripped keeps the existing card."""
        workspace, peer1, peer2, _, _, _ = tool_test_data
        ctx = make_tool_context()

        await _handle_update_peer_card(ctx, {"content": ["IDENTITY: Name: Erin"]})

        result = await _handle_update_peer_card(
            ctx, {"content": ["\x00", " \x00\x00 ", "IDENTITY: \x00"]}
        )
        assert "rejected all 1" in str(result).lower()
        assert "\x00" not in str(result)

        await db_session.refresh(peer1)
        peer_card = await crud.get_peer_card(
            db_session,
            workspace_name=workspace.name,
            observer=peer1.name,
            observed=peer2.name,
        )
        assert peer_card == ["IDENTITY: Name: Erin"]

    async def test_length_cap_and_fact_cap_apply_to_stripped_text(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        """NUL padding counts toward neither the per-entry length cap nor the fact cap."""
        workspace, peer1, peer2, _, _, _ = tool_test_data
        ctx = make_tool_context()

        prefix = "IDENTITY: "
        at_cap = prefix + "x" * (MAX_PEER_CARD_ENTRY_LENGTH - len(prefix))
        over_cap = prefix + "y" * (MAX_PEER_CARD_ENTRY_LENGTH - len(prefix) + 1)
        # Each alias appears twice, differing only by NUL: 2x the fact cap raw,
        # exactly the cap once stripped and deduped.
        aliases = [f"ATTRIBUTE: Alias: a-{i}" for i in range(MAX_PEER_CARD_FACTS - 1)]
        content = [
            at_cap + "\x00" * 5,
            over_cap + "\x00" * 5,
            *aliases,
            *(f"{a}\x00" for a in aliases),
        ]

        await _handle_update_peer_card(ctx, {"content": content})

        await db_session.refresh(peer1)
        peer_card = await crud.get_peer_card(
            db_session,
            workspace_name=workspace.name,
            observer=peer1.name,
            observed=peer2.name,
        )
        assert peer_card is not None
        assert peer_card == [at_cap, *aliases]
        assert len(peer_card) == MAX_PEER_CARD_FACTS


class TestPeerCardEntryValidator:
    """Unit tests for the pure structural validator."""

    @pytest.mark.parametrize(
        "entry",
        [
            "IDENTITY: Name: Alice",
            "ATTRIBUTE: Location: NYC",
            "ATTRIBUTE: Prefers tea",
            "RELATIONSHIP: Spouse: Bob",
            "RELATIONSHIP: Maintainer: vineeth",
            "INSTRUCTION: Call me Vee",
            "INSTRUCTION: Never push to main without review",
        ],
    )
    def test_accepts_well_formed_entries(self, entry: str):
        assert _validate_peer_card_entry(entry) is True

    @pytest.mark.parametrize(
        "entry",
        [
            "",
            "   ",
            "Name: Alice",  # missing prefix
            "Age: 39+",  # missing prefix
            "Daughter: Keyan",  # missing prefix
            "TRAIT: Methodical",  # disallowed kind
            "PREFERENCE: Tea",  # disallowed kind
            "identity: name: alice",  # wrong case
            "IDENTITY:Name: Alice",  # missing space after colon
            "IDENTITY: ",  # empty body
            "IDENTITY:    ",  # whitespace-only body
        ],
    )
    def test_rejects_malformed_entries(self, entry: str):
        assert _validate_peer_card_entry(entry) is False

    def test_rejects_over_length_cap(self):
        long_value = "x" * (MAX_PEER_CARD_ENTRY_LENGTH + 1)
        assert _validate_peer_card_entry(f"IDENTITY: Name: {long_value}") is False

    def test_accepts_at_length_cap(self):
        # Build an entry exactly at the cap.
        prefix = "IDENTITY: "
        body = "x" * (MAX_PEER_CARD_ENTRY_LENGTH - len(prefix))
        assert _validate_peer_card_entry(prefix + body) is True

    def test_allowed_prefixes_constant_is_complete(self):
        # Guard against silent drift between the prompt and the validator.
        assert PEER_CARD_ALLOWED_PREFIXES == (
            "IDENTITY:",
            "ATTRIBUTE:",
            "RELATIONSHIP:",
            "INSTRUCTION:",
        )


@pytest.mark.asyncio
class TestGetPeerCard:
    """Tests for _handle_get_peer_card."""

    async def test_returns_peer_card_when_exists(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        """Returns peer card content when it exists."""
        workspace, peer1, peer2, _, _, _ = tool_test_data

        # Create peer card
        write = await crud.set_peer_card(
            db_session,
            workspace_name=workspace.name,
            observer=peer1.name,
            observed=peer2.name,
            peer_card=["Fact 1", "Fact 2"],
        )
        await db_session.commit()
        await write.post_commit()

        ctx = make_tool_context()
        result = await _handle_get_peer_card(ctx, {})

        assert "Peer card" in result
        assert "Fact 1" in result
        assert "Fact 2" in result

    async def test_returns_not_found_when_missing(
        self,
        db_session: AsyncSession,
        sample_data: tuple[models.Workspace, models.Peer],
    ):
        """Returns appropriate message when no peer card exists."""
        workspace, peer1 = sample_data

        # Create peer with no card
        peer2 = models.Peer(name=str(generate_nanoid()), workspace_name=workspace.name)
        db_session.add(peer2)
        await db_session.flush()

        ctx = ToolContext(
            workspace_name=workspace.name,
            observer=peer1.name,
            observed=peer2.name,
            session_name=None,
            current_messages=None,
            include_observation_ids=False,
            db_lock=asyncio.Lock(),
        )

        result = await _handle_get_peer_card(ctx, {})

        assert "No peer card" in result


# =============================================================================
# Unit Tests: Consolidation Tools
# =============================================================================


# =============================================================================
# Integration Tests: Tool Executor
# =============================================================================


@pytest.mark.asyncio
class TestToolExecutor:
    """Tests for create_tool_executor and the executor function."""

    async def test_create_tool_executor_returns_callable(self, tool_test_data: Any):
        """create_tool_executor returns an async callable."""
        workspace, peer1, peer2, session, _, _ = tool_test_data

        executor = await create_tool_executor(
            workspace_name=workspace.name,
            observer=peer1.name,
            observed=peer2.name,
            session_name=session.name,
        )

        assert callable(executor)

    async def test_executor_routes_to_correct_handler(self, tool_test_data: Any):
        """Executor routes tool calls to correct handlers."""
        workspace, peer1, peer2, session, _, _ = tool_test_data

        executor = await create_tool_executor(
            workspace_name=workspace.name,
            observer=peer1.name,
            observed=peer2.name,
            session_name=session.name,
        )

        result = await executor("get_recent_observations", {})

        assert isinstance(result, str)
        assert "recent observations" in result

    async def test_executor_unknown_tool_returns_error(self, tool_test_data: Any):
        """Unknown tool name returns error message."""
        workspace, peer1, peer2, session, _, _ = tool_test_data

        executor = await create_tool_executor(
            workspace_name=workspace.name,
            observer=peer1.name,
            observed=peer2.name,
            session_name=session.name,
        )

        result = await executor("nonexistent_tool", {})

        assert "Unknown tool" in result

    async def test_executor_handles_exceptions_gracefully(self, tool_test_data: Any):
        """Executor converts exceptions to error strings instead of raising."""
        workspace, peer1, peer2, session, _, _ = tool_test_data

        executor = await create_tool_executor(
            workspace_name=workspace.name,
            observer=peer1.name,
            observed=peer2.name,
            session_name=session.name,
        )

        # Call with missing required parameter - should return error string
        result = await executor("search_memory", {})  # Missing 'query'

        assert isinstance(result, str)
        # Should contain error info, not raise exception

    async def test_executor_dreamer_context_includes_observation_ids(
        self, tool_test_data: Any
    ):
        """Dreamer context (include_observation_ids=True) shows IDs in output."""
        workspace, peer1, peer2, session, _, _ = tool_test_data

        executor = await create_tool_executor(
            workspace_name=workspace.name,
            observer=peer1.name,
            observed=peer2.name,
            session_name=session.name,
            include_observation_ids=True,  # Dreamer setting
        )

        result = await executor("get_recent_observations", {"limit": 10})

        # When include_observation_ids is True, output should contain IDs
        # The format is [id:xxx]
        assert isinstance(result, str)
        # Should show observations if any exist
        if "Found" in result and "observations" in result:
            # IDs should be included in the output
            assert "[id:" in result or "observations" in result


# =============================================================================
# Observation Lock Registry Tests
# =============================================================================


@pytest.mark.asyncio
class TestObservationLockRegistry:
    """Tests for the WeakValueDictionary-based observation lock registry."""

    async def test_same_key_returns_same_lock(self):
        """Concurrent callers with the same key get the same Lock instance."""
        from src.utils.agent_tools import get_observation_lock

        lock_a = await get_observation_lock("ws1", "obs1", "peer1")
        lock_b = await get_observation_lock("ws1", "obs1", "peer1")

        assert lock_a is lock_b

    async def test_different_keys_return_different_locks(self):
        """Different keys produce independent Lock instances."""
        from src.utils.agent_tools import get_observation_lock

        lock_a = await get_observation_lock("ws_diff_a", "obs", "peer")
        lock_b = await get_observation_lock("ws_diff_b", "obs", "peer")

        assert lock_a is not lock_b

    async def test_tenants_with_the_same_names_get_different_locks(self):
        """Two tenants that use the same names do not share a lock."""
        from src.db import tenant_context
        from src.utils.agent_tools import get_observation_lock

        locks: list[asyncio.Lock] = []
        for tenant in ("tenant_a", "tenant_b"):
            token = tenant_context.set(tenant)
            try:
                locks.append(await get_observation_lock("ws", "obs", "peer"))
            finally:
                tenant_context.reset(token)

        assert locks[0] is not locks[1]

    async def test_lock_evicted_after_all_references_dropped(self):
        """Lock is removed from registry once no strong references remain."""
        import gc

        from src.utils.agent_tools import (
            _observation_locks,  # pyright: ignore[reportPrivateUsage]
            get_observation_lock,
        )

        key = ("ws_evict", "obs_evict", "peer_evict")
        lock = await get_observation_lock(*key)
        assert (*key, None) in _observation_locks

        # Drop the only strong reference and force GC
        del lock
        gc.collect()

        assert (*key, None) not in _observation_locks

    async def test_lock_recreated_after_eviction(self):
        """A new lock is created for a key whose previous lock was evicted."""
        import gc
        import weakref

        from src.utils.agent_tools import get_observation_lock

        key = ("ws_recreate", "obs_recreate", "peer_recreate")
        first_lock = await get_observation_lock(*key)
        first_ref = weakref.ref(first_lock)

        # Evict
        del first_lock
        gc.collect()

        # Confirm the old lock was garbage-collected
        assert first_ref() is None

        # Recreate
        second_lock = await get_observation_lock(*key)
        assert isinstance(second_lock, asyncio.Lock)

    async def test_lock_survives_while_any_reference_held(self):
        """Lock stays alive as long as at least one strong reference exists."""
        import gc

        from src.utils.agent_tools import (
            _observation_locks,  # pyright: ignore[reportPrivateUsage]
            get_observation_lock,
        )

        key = ("ws_survive", "obs_survive", "peer_survive")
        ref_a = await get_observation_lock(*key)
        ref_b = await get_observation_lock(*key)
        assert ref_a is ref_b

        # Drop one reference — lock should survive via the other
        del ref_a
        gc.collect()
        assert (*key, None) in _observation_locks

        # Drop the last reference — now it should be evicted
        del ref_b
        gc.collect()
        assert (*key, None) not in _observation_locks

    async def test_concurrent_executors_share_lock_for_mutual_exclusion(self):
        """Two coroutines using the same key are serialized by the shared lock."""
        from src.utils.agent_tools import get_observation_lock

        key = ("ws_mutex", "obs_mutex", "peer_mutex")
        shared_lock = await get_observation_lock(*key)

        order: list[str] = []

        async def task(name: str, delay: float):
            async with shared_lock:
                order.append(f"{name}_start")
                await asyncio.sleep(delay)
                order.append(f"{name}_end")

        # task_a grabs the lock first, task_b must wait
        task_a = asyncio.create_task(task("a", 0.05))
        await asyncio.sleep(0.01)  # let task_a acquire the lock
        task_b = asyncio.create_task(task("b", 0.01))

        await asyncio.gather(task_a, task_b)

        # task_a must fully complete before task_b starts
        assert order == ["a_start", "a_end", "b_start", "b_end"]

    async def test_no_registry_growth_across_many_keys(self):
        """Registry does not retain locks after references are dropped."""
        import gc

        from src.utils.agent_tools import (
            _observation_locks,  # pyright: ignore[reportPrivateUsage]
            get_observation_lock,
        )

        locks: list[asyncio.Lock] = []
        for i in range(100):
            locks.append(await get_observation_lock(f"ws_growth_{i}", "obs", "peer"))

        count_before = sum(
            1 for k in _observation_locks if k[0].startswith("ws_growth_")
        )
        assert count_before == 100

        # Drop all strong references and force GC
        locks.clear()
        gc.collect()

        # All 100 entries should be cleaned up
        remaining = sum(1 for k in _observation_locks if k[0].startswith("ws_growth_"))
        assert remaining == 0


@pytest.mark.asyncio
class TestObserverPeerNameWiring:
    """Tests that tool handlers pass observer to CRUD functions."""

    async def test_grep_messages_passes_observer(
        self,
        make_tool_context: Callable[..., ToolContext],
        monkeypatch: pytest.MonkeyPatch,
    ):
        """_handle_grep_messages passes ctx.observer as observer."""
        ctx = make_tool_context()
        captured_kwargs: dict[str, Any] = {}

        async def fake_grep_messages(
            **kwargs: Any,
        ) -> list[tuple[list[models.Message], list[models.Message]]]:
            captured_kwargs.update(kwargs)
            return []

        monkeypatch.setattr(
            "src.utils.agent_tools.crud.grep_messages", fake_grep_messages
        )

        await _handle_grep_messages(ctx, {"text": "hello"})

        assert captured_kwargs["observer"] == ctx.observer

    async def test_get_messages_by_date_range_passes_observer(
        self,
        make_tool_context: Callable[..., ToolContext],
        monkeypatch: pytest.MonkeyPatch,
    ):
        """_handle_get_messages_by_date_range passes ctx.observer as observer."""
        ctx = make_tool_context()
        captured_kwargs: dict[str, Any] = {}

        async def fake_get_messages_by_date_range(
            _db: Any, **kwargs: Any
        ) -> list[models.Message]:
            captured_kwargs.update(kwargs)
            return []

        monkeypatch.setattr(
            "src.utils.agent_tools.crud.get_messages_by_date_range",
            fake_get_messages_by_date_range,
        )

        await _handle_get_messages_by_date_range(ctx, {"after_date": "2024-01-01"})

        assert captured_kwargs["observer"] == ctx.observer


@pytest.mark.asyncio
class TestSessionAllowlistFailClosed:
    """A specific session_name outside the session_allowlist allowlist must fail closed.

    Routes guard this too, but these CRUD/tool functions are reachable directly
    from the dialectic loop, so the allowlist is enforced at the boundary.
    """

    async def test_get_observation_context_fails_closed(
        self, db_session: AsyncSession, tool_test_data: Any
    ):
        workspace, peer1, _peer2, session, messages, _ = tool_test_data
        blocked = await get_observation_context(
            db_session,
            workspace_name=workspace.name,
            session_name=session.name,
            message_ids=[messages[0].id],
            observer=peer1.name,
            session_allowlist=["some-other-session"],
        )
        assert blocked == []

    async def test_get_messages_by_date_range_fails_closed(
        self, db_session: AsyncSession, tool_test_data: Any
    ):
        workspace, _peer1, _peer2, session, _messages, _ = tool_test_data
        blocked = await crud.get_messages_by_date_range(
            db_session,
            workspace_name=workspace.name,
            session_name=session.name,
            session_allowlist=["some-other-session"],
        )
        assert blocked == []


# =============================================================================
# Evidence Collection
# =============================================================================


def _stub_message_search(
    monkeypatch: pytest.MonkeyPatch,
    crud_function: str,
    snippets: list[tuple[list[models.Message], list[models.Message]]],
) -> None:
    """Make a message search return known rows.

    The real searches are embedding-backed and the test embedding client
    returns a fixed vector, so they match nothing. Stubbing keeps these tests
    about whether the handler records what it got back.
    """

    async def fake_search(**_kwargs: Any) -> Any:
        return snippets

    monkeypatch.setattr(f"src.utils.agent_tools.crud.{crud_function}", fake_search)


@pytest.mark.asyncio
class TestEvidenceCollection:
    """Tests that read handlers record what they loaded.

    The accumulator itself is tested in tests/utils/test_evidence.py. What
    matters here is the wiring: a handler that returns rows to the model but
    never records them makes evidence silently incomplete, and nothing else
    catches that.
    """

    async def test_search_memory_records_the_conclusions_it_returned(
        self,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
        monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.setattr(settings.VECTOR_STORE, "MIGRATED", False)
        *_, documents = tool_test_data
        evidence = EvidenceAccumulator()
        ctx = make_tool_context(evidence=evidence)

        await _handle_search_memory(ctx, {"query": "coffee preferences"})

        # Assert on the IDs, not on evidence merely being populated: an empty
        # accumulator would satisfy a "collected something" check.
        assert set(evidence.conclusions) == {doc.id for doc in documents}

    async def test_search_memory_records_nothing_without_an_accumulator(
        self,
        make_tool_context: Callable[..., ToolContext],
        monkeypatch: pytest.MonkeyPatch,
    ):
        """The handler still answers when evidence was not requested."""
        monkeypatch.setattr(settings.VECTOR_STORE, "MIGRATED", False)
        ctx = make_tool_context()

        result = await _handle_search_memory(ctx, {"query": "coffee preferences"})

        assert ctx.evidence is None
        assert "Found" in getattr(result, "content", result)

    async def test_search_memory_records_messages_on_its_empty_memory_fallback(
        self,
        db_session: AsyncSession,
        sample_data: tuple[models.Workspace, models.Peer],
        monkeypatch: pytest.MonkeyPatch,
    ):
        """With no conclusions to find, search_memory falls back to messages."""
        monkeypatch.setattr(settings.VECTOR_STORE, "MIGRATED", False)
        workspace, peer1 = sample_data
        peer2 = models.Peer(name=str(generate_nanoid()), workspace_name=workspace.name)
        session = models.Session(
            name=str(generate_nanoid()), workspace_name=workspace.name
        )
        db_session.add_all([peer2, session])
        await db_session.flush()
        db_session.add(
            models.Collection(
                workspace_name=workspace.name, observer=peer1.name, observed=peer2.name
            )
        )
        message = models.Message(
            workspace_name=workspace.name,
            session_name=session.name,
            peer_name=peer2.name,
            content="I drink a lot of coffee",
            seq_in_session=1,
            token_count=10,
        )
        db_session.add(message)
        await db_session.flush()
        await db_session.refresh(message)
        await db_session.commit()

        _stub_message_search(monkeypatch, "search_messages", [([message], [message])])

        evidence = EvidenceAccumulator()
        ctx = ToolContext(
            workspace_name=workspace.name,
            observer=peer1.name,
            observed=peer2.name,
            session_name=session.name,
            current_messages=None,
            include_observation_ids=False,
            db_lock=asyncio.Lock(),
            agent_type="dialectic",
            evidence=evidence,
        )

        await _handle_search_memory(ctx, {"query": "coffee"})

        assert evidence.conclusions == {}
        assert message.public_id in evidence.messages

    async def test_search_messages_records_matches_and_their_context(
        self,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Context messages count as read: they reach the prompt too."""
        _, _, _, _, messages, _ = tool_test_data
        _stub_message_search(
            monkeypatch,
            "search_messages",
            [([messages[2]], [messages[1], messages[3]])],
        )
        evidence = EvidenceAccumulator()
        ctx = make_tool_context(evidence=evidence)

        await _handle_search_messages(ctx, {"query": "Test message"})

        assert set(evidence.messages) == {
            messages[1].public_id,
            messages[2].public_id,
            messages[3].public_id,
        }

    async def test_grep_messages_records_the_messages_it_matched(
        self,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        _, _, _, _, messages, _ = tool_test_data
        evidence = EvidenceAccumulator()
        ctx = make_tool_context(evidence=evidence)

        await _handle_grep_messages(ctx, {"text": "Test message 1"})

        assert messages[1].public_id in evidence.messages

    async def test_search_messages_temporal_records_the_messages_it_matched(
        self,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
        monkeypatch: pytest.MonkeyPatch,
    ):
        _, _, _, _, messages, _ = tool_test_data
        _stub_message_search(
            monkeypatch, "search_messages_temporal", [([messages[0]], [messages[0]])]
        )
        evidence = EvidenceAccumulator()
        ctx = make_tool_context(evidence=evidence)

        await _handle_search_messages_temporal(ctx, {"query": "Test message"})

        assert set(evidence.messages) == {messages[0].public_id}

    async def test_get_messages_by_date_range_records_the_messages_it_returned(
        self,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        _, _, _, _, messages, _ = tool_test_data
        evidence = EvidenceAccumulator()
        ctx = make_tool_context(evidence=evidence)

        await _handle_get_messages_by_date_range(ctx, {"limit": 20})

        assert set(evidence.messages) == {message.public_id for message in messages}

    async def test_get_observation_context_records_the_messages_it_returned(
        self,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        _, _, _, _, messages, _ = tool_test_data
        evidence = EvidenceAccumulator()
        ctx = make_tool_context(evidence=evidence)

        await _handle_get_observation_context(
            ctx, {"message_ids": [messages[2].public_id]}
        )

        # The tool returns the named message plus its neighbours.
        assert messages[2].public_id in evidence.messages

    async def test_get_reasoning_chain_records_the_chain_it_walked(
        self,
        db_session: AsyncSession,
        tool_test_data: Any,
        make_tool_context: Callable[..., ToolContext],
    ):
        workspace, peer1, peer2, session, _, documents = tool_test_data
        derived = models.Document(
            workspace_name=workspace.name,
            observer=peer1.name,
            observed=peer2.name,
            content="User is a morning coffee drinker",
            embedding=[0.5] * 1536,
            session_name=session.name,
            level="deductive",
            source_ids=[documents[0].id, documents[2].id],
        )
        db_session.add(derived)
        await db_session.flush()
        await db_session.refresh(derived)
        await db_session.commit()

        evidence = EvidenceAccumulator()
        ctx = make_tool_context(evidence=evidence)

        await _handle_get_reasoning_chain(ctx, {"observation_id": derived.id})

        assert {derived.id, documents[0].id, documents[2].id} <= set(
            evidence.conclusions
        )

    async def test_evidence_stays_empty_when_recall_fails_closed(
        self,
        tool_test_data: Any,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """An empty session allowlist recalls nothing, so it cites nothing.

        Evidence must not become a way around the allowlist: it only ever
        reports rows a permitted read actually returned.
        """
        monkeypatch.setattr(settings.VECTOR_STORE, "MIGRATED", False)
        workspace, peer1, peer2, session, _, _ = tool_test_data
        evidence = EvidenceAccumulator()
        ctx = ToolContext(
            workspace_name=workspace.name,
            observer=peer1.name,
            observed=peer2.name,
            session_name=session.name,
            current_messages=None,
            include_observation_ids=False,
            db_lock=asyncio.Lock(),
            session_allowlist=[],
            agent_type="dialectic",
            evidence=evidence,
        )

        await _handle_search_memory(ctx, {"query": "coffee preferences"})
        await _handle_search_messages(ctx, {"query": "Test message"})
        await _handle_grep_messages(ctx, {"text": "Test message"})

        assert evidence.conclusions == {}
        assert evidence.messages == {}

    async def test_a_replaced_context_shares_the_same_accumulator(
        self,
        make_tool_context: Callable[..., ToolContext],
    ):
        """Workspace handlers delegate through `dataclasses.replace`.

        That is a shallow copy, so the copy must append to the original
        accumulator rather than to one of its own.
        """
        evidence = EvidenceAccumulator()
        ctx = make_tool_context(evidence=evidence)

        delegated = replace(ctx, observer="someone-else", observed="someone-else")

        assert delegated.evidence is evidence


# The recording helpers a read handler is expected to call. Matched against
# handler source so a newly added tool fails the coverage guard below.
RECORDING_CALL = re.compile(r"_record_(conclusion|message|snippet)_evidence\(")


class TestEvidenceCoverage:
    """Guards against a dialectic tool being added without evidence wiring.

    A new read tool that never records is invisible: the answer looks right and
    evidence just quietly under-reports. This asserts the wiring exists for
    every tool the dialectic can reach.
    """

    # Tools that read rows and must record them.
    RECORDING_TOOLS: ClassVar[set[str]] = {
        "search_memory",
        "search_messages",
        "get_observation_context",
        "get_reasoning_chain",
    }
    # Tools with nothing citable to record: a peer card is free text, so it
    # carries no conclusion or message identity.
    NON_RECORDING_TOOLS: ClassVar[set[str]] = {"get_peer_card"}

    def test_every_dialectic_tool_is_accounted_for(self):
        reachable = {
            name
            for tools in (
                DIALECTIC_TOOLS,
                DIALECTIC_TOOLS_MINIMAL,
                WORKSPACE_DIALECTIC_TOOLS,
                WORKSPACE_TOOLS_MINIMAL,
            )
            for tool in tools
            if isinstance((name := tool.get("name")), str)
        }

        unclassified = reachable - self.RECORDING_TOOLS - self.NON_RECORDING_TOOLS
        assert not unclassified, (
            "New dialectic tool(s) with no evidence decision: "
            f"{sorted(unclassified)}. Record what they read in the handler and "
            "add them to RECORDING_TOOLS, or justify them in NON_RECORDING_TOOLS."
        )

    @pytest.mark.parametrize("tool_name", sorted(RECORDING_TOOLS))
    def test_a_recording_tool_reaches_the_accumulator(self, tool_name: str):
        """Every recording handler must consult `ctx.evidence`.

        A source check rather than a behavioural one so a newly added tool
        fails here at once, without needing fixture data shaped to make it
        return rows. One tool name can resolve to two handlers -- the workspace
        agent overrides some -- and it is enough for one of them to record,
        since the workspace overrides delegate to the pair handler with a
        copied context that shares the accumulator.
        """
        handlers = [
            table[tool_name]
            for table in (_TOOL_HANDLERS, _WORKSPACE_TOOL_HANDLERS)
            if tool_name in table
        ]
        assert handlers, f"{tool_name} has no handler"

        if tool_name == "search_messages":
            # A dispatcher: every mode returns rows, so every mode must record.
            for mode in SEARCH_MESSAGES_MODE_HANDLERS:
                assert RECORDING_CALL.search(inspect.getsource(mode)), (
                    f"search_messages mode {mode.__name__} returns rows to the "
                    "model but never records them"
                )
            return

        sources = [inspect.getsource(handler) for handler in handlers]
        assert any(RECORDING_CALL.search(source) for source in sources), (
            f"{tool_name} returns rows to the model but never records them, so "
            "they will be missing from evidence"
        )


@pytest.mark.asyncio
class TestObservationContextSessionCorrelation:
    """Neighbours are seq±1 within the target's own session.

    seq_in_session is per-session, so with no session_name (a peer-scoped
    call) a seq-only correlation pulled other sessions' seq±1 rows too.
    """

    async def test_no_session_returns_only_target_sessions_neighbours(
        self, db_session: AsyncSession, tool_test_data: Any
    ):
        workspace, _peer1, peer2, session, messages, _ = tool_test_data
        other = models.Session(
            name=str(generate_nanoid()), workspace_name=workspace.name
        )
        db_session.add(other)
        await db_session.flush()
        for i in range(5):
            db_session.add(
                models.Message(
                    workspace_name=workspace.name,
                    session_name=other.name,
                    peer_name=peer2.name,
                    content=f"Other session message {i}",
                    seq_in_session=i + 1,
                    token_count=10,
                )
            )
        await db_session.flush()

        target = messages[2]  # seq 3 in `session`
        result = await get_observation_context(
            db_session,
            workspace_name=workspace.name,
            session_name=None,
            message_ids=[target.public_id],
        )

        assert {m.session_name for m in result} == {session.name}
        assert [m.seq_in_session for m in result] == [2, 3, 4]

    async def test_two_target_sessions_come_back_grouped_by_session(
        self, db_session: AsyncSession, tool_test_data: Any
    ):
        workspace, _peer1, peer2, session, messages, _ = tool_test_data
        other = models.Session(
            name=str(generate_nanoid()), workspace_name=workspace.name
        )
        db_session.add(other)
        await db_session.flush()
        other_messages = [
            models.Message(
                workspace_name=workspace.name,
                session_name=other.name,
                peer_name=peer2.name,
                content=f"Other session message {i}",
                seq_in_session=i + 1,
                token_count=10,
            )
            for i in range(5)
        ]
        db_session.add_all(other_messages)
        await db_session.flush()

        result = await get_observation_context(
            db_session,
            workspace_name=workspace.name,
            session_name=None,
            message_ids=[messages[2].public_id, other_messages[2].public_id],
        )

        rows = [(m.session_name, m.seq_in_session) for m in result]
        assert sorted(rows) == sorted(
            [(session.name, seq) for seq in (2, 3, 4)]
            + [(other.name, seq) for seq in (2, 3, 4)]
        )
        # Postgres orders session_name by its collation, which need not agree
        # with Python's; assert the grouping, not the collation.
        session_runs = [
            name for i, (name, _) in enumerate(rows) if i == 0 or rows[i - 1][0] != name
        ]
        assert session_runs == [
            session_runs[0],
            next(n for n in (session.name, other.name) if n != session_runs[0]),
        ]
        for name in (session.name, other.name):
            assert [seq for n, seq in rows if n == name] == [2, 3, 4]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("raised", "prefix"),
    [
        (RuntimeError, "Tool flaky failed unexpectedly: RuntimeError: "),
        (ValueError, "Tool flaky failed with invalid input: ValueError: "),
    ],
    ids=["unexpected", "invalid-input"],
)
async def test_executor_bounds_exception_text_returned_to_model(
    raised: type[Exception], prefix: str
):
    """A driver error can embed its whole statement; the model gets the head only."""
    head = "(psycopg.OperationalError) number of parameters must be between 0 and 65535"
    huge = head + "\n[SQL: SELECT " + "%(session_name_1)s, " * 200_000 + "]"

    async def flaky(_ctx: Any, _input: dict[str, Any]) -> str:
        raise raised(huge)

    executor = await create_tool_executor(
        workspace_name="w",
        observer="a",
        observed="a",
        handler_resolver=lambda name: flaky if name == "flaky" else None,
    )

    result = await executor("flaky", {})

    assert result.startswith(prefix + head)
    assert len(result) < settings.LLM.MAX_TOOL_OUTPUT_CHARS + 200
    assert result.endswith("chars]")


@pytest.mark.asyncio
class TestSearchMessagesDispatch:
    """search_messages picks its mode from the arguments the model sets."""

    @pytest.fixture
    def modes(self, monkeypatch: pytest.MonkeyPatch) -> dict[str, AsyncMock]:
        import src.utils.agent_tools as agent_tools

        mocks = {
            name: AsyncMock(return_value=name)
            for name in (
                "_handle_semantic_search_messages",
                "_handle_search_messages_temporal",
                "_handle_grep_messages",
                "_handle_get_messages_by_date_range",
            )
        }
        for name, mock in mocks.items():
            monkeypatch.setattr(agent_tools, name, mock)
        return mocks

    @pytest.mark.parametrize(
        ("tool_input", "mode", "tool_mode"),
        [
            ({"query": "coffee"}, "_handle_semantic_search_messages", "semantic"),
            (
                {"query": "coffee", "after_date": "2024-01-01"},
                "_handle_search_messages_temporal",
                "temporal",
            ),
            (
                {"query": "coffee", "before_date": "2024-01-01"},
                "_handle_search_messages_temporal",
                "temporal",
            ),
            ({"text": "coffee"}, "_handle_grep_messages", "text"),
            (
                {"after_date": "2024-01-01"},
                "_handle_get_messages_by_date_range",
                "date_range",
            ),
            (
                {"limit": 5, "order": "asc"},
                "_handle_get_messages_by_date_range",
                "date_range",
            ),
            ({}, "_handle_get_messages_by_date_range", "date_range"),
        ],
    )
    async def test_routes_by_arguments(
        self,
        modes: dict[str, AsyncMock],
        tool_input: dict[str, Any],
        mode: str,
        tool_mode: str,
    ):
        ctx = AsyncMock(spec=ToolContext)
        result = await _handle_search_messages(ctx, tool_input)
        assert isinstance(result, ToolResult)
        assert result.content == mode
        # Every mode runs under one tool name, so telemetry reads the mode here.
        assert result.metadata["tool_mode"] == tool_mode
        modes[mode].assert_awaited_once_with(ctx, tool_input)
        for other, mock in modes.items():
            if other != mode:
                mock.assert_not_awaited()

    @pytest.mark.parametrize(
        ("tool_input", "fragment"),
        [
            ({"query": "coffee", "text": "coffee"}, "not both"),
            ({"text": "coffee", "after_date": "2024-01-01"}, "cannot be combined"),
        ],
    )
    async def test_rejects_conflicting_arguments(
        self,
        modes: dict[str, AsyncMock],
        tool_input: dict[str, Any],
        fragment: str,
    ):
        result = await _handle_search_messages(AsyncMock(spec=ToolContext), tool_input)
        assert isinstance(result, ToolResult)
        assert result.content.startswith("ERROR:")
        assert fragment in result
        assert result.metadata["tool_mode"] == "invalid"
        for mock in modes.values():
            mock.assert_not_awaited()

    async def test_keeps_the_mode_handlers_metadata(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        import src.utils.agent_tools as agent_tools

        monkeypatch.setattr(
            agent_tools,
            "_handle_semantic_search_messages",
            AsyncMock(return_value=ToolResult(content="rows", metadata={"top_k": 10})),
        )
        result = await _handle_search_messages(
            AsyncMock(spec=ToolContext), {"query": "coffee"}
        )
        assert isinstance(result, ToolResult)
        assert result.metadata == {"top_k": 10, "tool_mode": "semantic"}

    async def test_read_only_tools_name_only_offered_tools(self):
        """READ_ONLY_TOOLS is built from TOOLS keys at import, so a removed
        tool left in it fails the import; this pins what it should hold."""
        assert "search_messages" in READ_ONLY_TOOLS
        assert (
            not {
                "grep_messages",
                "search_messages_temporal",
                "get_messages_by_date_range",
            }
            & READ_ONLY_TOOLS
        )

    async def test_is_the_only_message_tool_offered(self):
        loadouts = (
            DIALECTIC_TOOLS,
            WORKSPACE_DIALECTIC_TOOLS,
            DEDUCTION_SPECIALIST_TOOLS,
            INDUCTION_SPECIALIST_TOOLS,
        )
        removed = {
            "grep_messages",
            "search_messages_temporal",
            "get_messages_by_date_range",
        }
        for loadout in loadouts:
            assert not removed & {tool["name"] for tool in loadout}
        assert not removed & set(_TOOL_HANDLERS)
