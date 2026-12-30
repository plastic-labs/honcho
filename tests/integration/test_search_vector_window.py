"""Semantic search through an external vector store keeps filling a filtered page.

The store takes only the session and author filters; Postgres applies the rest
(a time window, metadata) to the candidates it returns. These tests use the
conftest mock store, which ignores filters, ranked so the messages outside the
window come back first, as they would if they were nearer the query.
"""

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from nanoid import generate as generate_nanoid
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.config import settings
from src.crud import create_messages
from src.models import Peer, Workspace
from src.reconciler.sync_vectors import run_vector_reconciliation_cycle
from src.schemas import MessageCreate
from src.utils.search import search
from src.vector_store import VectorQueryResult

# No message contains these words, so full-text search finds nothing and every
# result comes from the vector store.
QUERY = "zephyr quokka"


async def _session_with_messages(
    db: AsyncSession,
    workspace: Workspace,
    peer: Peer,
    *,
    old: int,
    recent: int,
    recent_at: datetime,
) -> tuple[models.Session, list[str]]:
    """`old` messages a year back, then `recent` ones at `recent_at`, all embedded."""
    session = models.Session(workspace_name=workspace.name, name=str(generate_nanoid()))
    db.add(session)
    await db.commit()
    contents = [f"old note {i} about tide tables" for i in range(old)]
    contents += [f"recent note {i} about kelp canopy" for i in range(recent)]
    result = await create_messages(
        db=db,
        messages=[MessageCreate(content=c, peer_id=peer.name) for c in contents],
        workspace_name=workspace.name,
        session_name=session.name,
    )
    await db.commit()
    await result.post_commit()
    ids = [m.public_id for m in result.messages]
    await db.execute(
        update(models.Message)
        .where(models.Message.public_id.in_(ids[:old]))
        .values(created_at=recent_at - timedelta(days=365))
    )
    await db.execute(
        update(models.Message)
        .where(models.Message.public_id.in_(ids[old:]))
        .values(created_at=recent_at)
    )
    await db.commit()
    await run_vector_reconciliation_cycle()
    return session, ids[old:]


def _rank_last(store: Any, message_ids: list[str]) -> None:
    """Make the mock store rank these messages' vectors below every other one."""
    query = store.query.side_effect

    async def ranked(
        namespace: str, embedding: list[float], **kwargs: Any
    ) -> list[VectorQueryResult]:
        everything: list[VectorQueryResult] = await query(
            namespace, embedding, **{**kwargs, "top_k": 10**6}
        )
        everything.sort(key=lambda r: r.metadata.get("message_id") in message_ids)
        return everything[: kwargs.get("top_k", 10)]

    store.query.side_effect = ranked


@pytest.fixture
def external_vectors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "EMBED_MESSAGES", True)
    monkeypatch.setattr(settings.VECTOR_STORE, "TYPE", "turbopuffer")
    monkeypatch.setattr(settings.VECTOR_STORE, "MIGRATED", True)


@pytest.mark.usefixtures("external_vectors")
async def test_a_time_window_fills_the_page_from_older_vector_candidates(
    db_session: AsyncSession,
    sample_data: tuple[Workspace, Peer],
    mock_openai_embeddings: dict[str, Any],  # pyright: ignore[reportUnusedParameter]
    mock_vector_store: Any,
):
    workspace, peer = sample_data
    now = datetime.now(UTC)
    session, recent_ids = await _session_with_messages(
        db_session, workspace, peer, old=30, recent=2, recent_at=now
    )
    _rank_last(mock_vector_store, recent_ids)

    results = await search(
        QUERY,
        filters={
            "workspace_id": workspace.name,
            "session_id": session.name,
            "created_at": {"gte": (now - timedelta(hours=1)).isoformat()},
        },
        limit=2,
    )

    assert sorted(m.public_id for m in results) == sorted(recent_ids)


@pytest.mark.usefixtures("external_vectors")
async def test_a_window_with_no_messages_stops_when_the_store_runs_out(
    db_session: AsyncSession,
    sample_data: tuple[Workspace, Peer],
    mock_openai_embeddings: dict[str, Any],  # pyright: ignore[reportUnusedParameter]
    mock_vector_store: Any,
):
    workspace, peer = sample_data
    now = datetime.now(UTC)
    session, _ = await _session_with_messages(
        db_session, workspace, peer, old=30, recent=0, recent_at=now
    )
    mock_vector_store.query.reset_mock()

    results = await search(
        QUERY,
        filters={
            "workspace_id": workspace.name,
            "session_id": session.name,
            "created_at": {"gte": (now - timedelta(hours=1)).isoformat()},
        },
        limit=2,
    )

    assert results == []
    # The store held 30 vectors: it asks for more until a reply comes back short.
    top_ks = [call.kwargs["top_k"] for call in mock_vector_store.query.call_args_list]
    assert top_ks[-1] > 30
    assert all(a < b for a, b in zip(top_ks, top_ks[1:], strict=False))


@pytest.mark.usefixtures("external_vectors")
async def test_filters_the_store_applies_take_one_query(
    db_session: AsyncSession,
    sample_data: tuple[Workspace, Peer],
    mock_openai_embeddings: dict[str, Any],  # pyright: ignore[reportUnusedParameter]
    mock_vector_store: Any,
):
    workspace, peer = sample_data
    now = datetime.now(UTC)
    session, _ = await _session_with_messages(
        db_session, workspace, peer, old=30, recent=0, recent_at=now
    )
    mock_vector_store.query.reset_mock()

    results = await search(
        QUERY,
        filters={"workspace_id": workspace.name, "session_id": session.name},
        limit=2,
    )

    assert len(results) == 2
    assert mock_vector_store.query.call_count == 1


@pytest.mark.usefixtures("external_vectors")
async def test_temporal_message_search_fills_its_window_from_older_candidates(
    db_session: AsyncSession,
    sample_data: tuple[Workspace, Peer],
    mock_openai_embeddings: dict[str, Any],  # pyright: ignore[reportUnusedParameter]
    mock_vector_store: Any,
):
    from src.crud.message import search_messages_temporal

    workspace, peer = sample_data
    now = datetime.now(UTC)
    session, recent_ids = await _session_with_messages(
        db_session, workspace, peer, old=30, recent=2, recent_at=now
    )
    _rank_last(mock_vector_store, recent_ids)

    snippets = await search_messages_temporal(
        workspace_name=workspace.name,
        session_name=session.name,
        query=QUERY,
        after_date=now - timedelta(hours=1),
        limit=2,
        context_window=0,
    )

    assert sorted(m.public_id for matched, _ in snippets for m in matched) == sorted(
        recent_ids
    )
