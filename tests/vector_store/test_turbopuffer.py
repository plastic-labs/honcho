"""Tests for TurbopufferVectorStore error handling on 5xx responses."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import httpx2
import pytest
from turbopuffer import InternalServerError

from src.config import settings
from src.exceptions import VectorStoreError
from src.vector_store import VectorRecord
from src.vector_store.turbopuffer import TurbopufferVectorStore


def _internal_server_error(status_code: int = 503) -> InternalServerError:
    request = httpx2.Request(
        "POST", "https://api.turbopuffer.com/v2/namespaces/ns/write"
    )
    response = httpx2.Response(status_code, request=request)
    return InternalServerError("turbopuffer unavailable", response=response, body=None)


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> TurbopufferVectorStore:
    monkeypatch.setattr(settings.VECTOR_STORE, "TURBOPUFFER_API_KEY", "test-key")
    monkeypatch.setattr(settings.VECTOR_STORE, "TURBOPUFFER_REGION", "gcp-us-east4")
    return TurbopufferVectorStore()


@pytest.fixture
def record() -> VectorRecord:
    return VectorRecord(
        id="doc_1", embedding=[0.1, 0.2, 0.3, 0.4], metadata={"foo": "bar"}
    )


@pytest.mark.asyncio
async def test_upsert_many_raises_vector_store_error_on_5xx(
    store: TurbopufferVectorStore,
    record: VectorRecord,
) -> None:
    namespace_mock = MagicMock()
    namespace_mock.write = AsyncMock(side_effect=_internal_server_error(503))
    store._get_namespace = MagicMock(return_value=namespace_mock)  # pyright: ignore[reportPrivateUsage]

    with pytest.raises(VectorStoreError) as excinfo:
        await store.upsert_many("honcho.doc.test", [record])

    assert "honcho.doc.test" in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, InternalServerError)
    namespace_mock.write.assert_awaited_once()


def test_build_filters_membership(store: TurbopufferVectorStore) -> None:
    """Both the dict `in` form and the bare-list sugar produce an In filter."""
    assert store._build_filters({"session_name": {"in": ["s1", "s2"]}}) == (  # pyright: ignore[reportPrivateUsage]
        "session_name",
        "In",
        ["s1", "s2"],
    )
    assert store._build_filters({"session_name": ["s1", "s2"]}) == (  # pyright: ignore[reportPrivateUsage]
        "session_name",
        "In",
        ["s1", "s2"],
    )


def test_build_filters_empty_membership_fails_closed(
    store: TurbopufferVectorStore,
) -> None:
    """An empty membership list must produce an always-false filter, never an
    omitted/empty In that could widen scope (fail-open)."""
    never = ("And", [("session_name", "Eq", ""), ("session_name", "NotEq", "")])
    assert store._build_filters({"session_name": {"in": []}}) == never  # pyright: ignore[reportPrivateUsage]
    assert store._build_filters({"session_name": []}) == never  # pyright: ignore[reportPrivateUsage]


@pytest.mark.asyncio
async def test_upsert_many_short_circuits_on_empty(
    store: TurbopufferVectorStore,
) -> None:
    namespace_mock = MagicMock()
    namespace_mock.write = AsyncMock()
    store._get_namespace = MagicMock(return_value=namespace_mock)  # pyright: ignore[reportPrivateUsage]

    await store.upsert_many("honcho.doc.test", [])

    namespace_mock.write.assert_not_awaited()


@pytest.mark.asyncio
async def test_upsert_many_succeeds_without_raising(
    store: TurbopufferVectorStore,
    record: VectorRecord,
) -> None:
    namespace_mock = MagicMock()
    namespace_mock.write = AsyncMock()
    store._get_namespace = MagicMock(return_value=namespace_mock)  # pyright: ignore[reportPrivateUsage]

    result = await store.upsert_many("honcho.doc.test", [record])

    assert result is None
    namespace_mock.write.assert_awaited_once()


@pytest.mark.asyncio
async def test_query_passes_requested_include_attributes(
    store: TurbopufferVectorStore,
) -> None:
    namespace_mock = MagicMock()
    namespace_mock.query = AsyncMock(return_value=MagicMock(rows=[]))
    store._get_namespace = MagicMock(return_value=namespace_mock)  # pyright: ignore[reportPrivateUsage]

    await store.query(
        "honcho.msg.test",
        [0.1, 0.2, 0.3, 0.4],
        include_attributes=["message_id"],
    )

    namespace_mock.query.assert_awaited_once()
    assert namespace_mock.query.await_args.kwargs["include_attributes"] == [
        "message_id"
    ]


@pytest.mark.asyncio
async def test_query_can_skip_attributes(
    store: TurbopufferVectorStore,
) -> None:
    namespace_mock = MagicMock()
    namespace_mock.query = AsyncMock(return_value=MagicMock(rows=[]))
    store._get_namespace = MagicMock(return_value=namespace_mock)  # pyright: ignore[reportPrivateUsage]

    await store.query(
        "honcho.doc.test",
        [0.1, 0.2, 0.3, 0.4],
        include_attributes=False,
    )

    namespace_mock.query.assert_awaited_once()
    assert namespace_mock.query.await_args.kwargs["include_attributes"] is False


@pytest.mark.asyncio
async def test_query_returns_empty_without_calling_api_on_nonpositive_top_k(
    store: TurbopufferVectorStore,
) -> None:
    """Turbopuffer rejects top_k < 1; never hit the network with a bad value."""
    namespace_mock = MagicMock()
    namespace_mock.query = AsyncMock()
    store._get_namespace = MagicMock(return_value=namespace_mock)  # pyright: ignore[reportPrivateUsage]

    for top_k in (0, -1):
        assert (
            await store.query(
                "honcho.msg.test",
                [0.1, 0.2, 0.3, 0.4],
                top_k=top_k,
            )
            == []
        )

    store._get_namespace.assert_not_called()  # pyright: ignore[reportPrivateUsage]
    namespace_mock.query.assert_not_awaited()
