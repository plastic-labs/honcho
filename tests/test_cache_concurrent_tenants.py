"""Callers from different tenants never share an in-flight cached fetch.

Cache keys are name-scoped and the tenant prefix is applied in the backend, so
two tenants with a workspace (or peer, session, collection) of the same name
fetch under the same decorator key. Each tenant must get its own row.
"""

import asyncio
from collections.abc import Awaitable, Callable
from types import SimpleNamespace
from typing import Any

import pytest

from src.config import settings
from src.crud.collection import _fetch_collection  # pyright: ignore[reportPrivateUsage]
from src.crud.peer import _fetch_peer  # pyright: ignore[reportPrivateUsage]
from src.crud.session import _fetch_session  # pyright: ignore[reportPrivateUsage]
from src.crud.workspace import (
    _fetch_auto_enabled_at,  # pyright: ignore[reportPrivateUsage]
    _fetch_workspace,  # pyright: ignore[reportPrivateUsage]
)
from src.db import tenant_context


class _TenantDB:
    """Stands in for a session: every row it returns names the bound tenant.

    tenant-a's query parks until tenant-b has started its own fetch, so the two
    fetches always overlap.
    """

    def __init__(self, a_in_query: asyncio.Event, b_started: asyncio.Event) -> None:
        self.a_in_query: asyncio.Event = a_in_query
        self.b_started: asyncio.Event = b_started

    async def _query(self) -> str:
        tenant = tenant_context.get()
        assert tenant is not None
        if tenant == "tenant-a":
            self.a_in_query.set()
            await self.b_started.wait()
        return tenant

    async def scalar(self, _stmt: Any) -> SimpleNamespace:
        tenant = await self._query()
        return SimpleNamespace(
            id=tenant,
            name=tenant,
            observer=tenant,
            observed=tenant,
            workspace_name=tenant,
            is_active=True,
            h_metadata={},
            internal_metadata={"tenant": tenant},
            configuration={},
            created_at=None,
        )

    async def execute(self, _stmt: Any) -> SimpleNamespace:
        tenant = await self._query()
        return SimpleNamespace(first=lambda: (tenant,))


FETCHERS: dict[str, Callable[[Any], Awaitable[dict[str, Any] | None]]] = {
    "peer": lambda db: _fetch_peer(db, "shared", "shared"),
    "session": lambda db: _fetch_session(db, "shared", "shared"),
    "collection": lambda db: _fetch_collection(db, "shared", "shared", "shared"),
    "workspace": lambda db: _fetch_workspace(db, "shared"),
    "workspace_auto": lambda db: _fetch_auto_enabled_at(db, "shared", "shared"),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("fetcher", FETCHERS.values(), ids=FETCHERS.keys())
async def test_concurrent_same_name_fetches_stay_per_tenant(
    fetcher: Callable[[Any], Awaitable[dict[str, Any] | None]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    a_in_query, b_started = asyncio.Event(), asyncio.Event()
    db = _TenantDB(a_in_query, b_started)

    async def fetch_as_a() -> dict[str, Any] | None:
        tenant_context.set("tenant-a")  # each task has its own context copy
        return await fetcher(db)

    async def fetch_as_b() -> dict[str, Any] | None:
        tenant_context.set("tenant-b")
        await a_in_query.wait()
        # No await between this and the fetcher's entry, so tenant-b reaches the
        # decorator while tenant-a's fetch is still parked in its query.
        b_started.set()
        return await fetcher(db)

    row_a, row_b = await asyncio.wait_for(
        asyncio.gather(fetch_as_a(), fetch_as_b()), timeout=10
    )

    assert row_a is not None and row_b is not None
    assert "tenant-a" in repr(row_a) and "tenant-b" not in repr(row_a)
    assert "tenant-b" in repr(row_b) and "tenant-a" not in repr(row_b)
