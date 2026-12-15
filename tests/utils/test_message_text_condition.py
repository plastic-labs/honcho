"""search.message_text_condition, message_text_page and matching_messages."""

import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any
from unittest.mock import Mock

import pytest
from sqlalchemy import select
from sqlalchemy.dialects import postgresql

from src import models
from src.config import settings
from src.db import tenant_context
from src.exceptions import SearchTimeoutError
from src.utils.search import (
    MAX_INLINE_TEXT_SCOPE,
    TEXT_MATCH_PAGE_SIZE,
    matching_messages,
    message_text_condition,
    message_text_page,
    search,
)


def _compile(expr: Any) -> tuple[str, dict[str, Any]]:
    compiled = expr.compile(dialect=postgresql.dialect())
    return str(compiled), dict(compiled.params)


@pytest.mark.parametrize("use_fts", [True, False])
def test_inline_condition_matches_content(use_fts: bool) -> None:
    sql, params = _compile(message_text_condition("hello", use_fts=use_fts))
    assert models.MESSAGE_TEXT_MATCHES not in sql
    assert "messages.content ILIKE" in sql
    assert ("@@" in sql) is use_fts
    assert "%hello%" in params.values()


def test_inline_condition_escapes_the_pattern() -> None:
    sql, params = _compile(message_text_condition("50%_off", use_fts=False))
    assert "ESCAPE '\\\\'" in sql
    assert r"%50\%\_off%" in params.values()


def _with_tenant(fn: Any) -> Any:
    token = tenant_context.set("tenant-a")
    try:
        return fn()
    finally:
        tenant_context.reset(token)


async def _bound(fn: Any) -> Any:
    token = tenant_context.set("tenant-a")
    try:
        return await fn()
    finally:
        tenant_context.reset(token)


@pytest.mark.parametrize("use_fts", [True, False])
def test_page_reads_the_function_with_a_null_cursor(
    monkeypatch: pytest.MonkeyPatch, use_fts: bool
) -> None:
    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    sql, params = _with_tenant(
        lambda: _compile(
            message_text_page("w", "hello", use_fts=use_fts, after=None, limit=7)
        )
    )
    assert f"FROM public.{models.MESSAGE_TEXT_MATCHES}(" in sql
    assert "CAST(" in sql and "AS FLOAT)" in sql and "AS BIGINT)" in sql
    assert "ILIKE" not in sql and "@@" not in sql
    assert "CAST(NULL AS FLOAT)" in sql
    assert list(params.values()) == ["tenant-a", "w", "hello", "%hello%", use_fts, 7]


def test_page_passes_the_cursor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    at = datetime(2026, 1, 1, tzinfo=UTC)
    _, params = _with_tenant(
        lambda: _compile(
            message_text_page("w", "hello", use_fts=True, after=(0.5, at, 42), limit=7)
        )
    )
    assert list(params.values())[5:] == [0.5, at, 42, 7]


def test_page_qualifies_the_function_with_the_configured_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    monkeypatch.setattr(settings.DB, "SCHEMA", "honcho_tenants")
    sql, _ = _with_tenant(
        lambda: _compile(
            message_text_page("w", "hello", use_fts=True, after=None, limit=7)
        )
    )
    assert f"FROM honcho_tenants.{models.MESSAGE_TEXT_MATCHES}(" in sql


def test_page_without_a_bound_tenant_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    with pytest.raises(ValueError, match="no tenant bound"):
        message_text_page("w", "hello", use_fts=True, after=None, limit=7)


class _Row:
    def __init__(self, id_: int) -> None:
        self.id: int = id_
        self.created_at: datetime = datetime(2026, 1, 1, tzinfo=UTC)
        self.rank: float = 0.0


class _Message:
    def __init__(self, id_: int) -> None:
        self.id: int = id_


class _Pages:
    """A db whose page reads return canned keys and whose row reads keep a subset."""

    def __init__(self, pages: list[list[int]], kept: set[int]) -> None:
        self._pages: list[list[int]] = pages
        self._kept: set[int] = kept
        self.page_reads: int = 0
        self.cursors: list[tuple[float, datetime, int] | None] = []

    async def execute(self, stmt: Any) -> Any:
        sql, params = _compile(stmt)
        if models.MESSAGE_TEXT_MATCHES in sql:
            values = list(params.values())
            self.cursors.append(None if len(values) == 6 else tuple(values[5:8]))
            page = (
                self._pages[self.page_reads]
                if self.page_reads < len(self._pages)
                else []
            )
            self.page_reads += 1
            return _Result(rows=[_Row(i) for i in page])
        ids = params[next(k for k in params if k.startswith("id_1"))]
        wanted = [i for i in ids if i in self._kept]
        return _Result(messages=[_Message(i) for i in reversed(wanted)])

    def expunge(self, _message: _Message) -> None:
        pass


class _Result:
    def __init__(
        self, rows: list[_Row] | None = None, messages: list[_Message] | None = None
    ) -> None:
        self._rows: list[_Row] = rows or []
        self._messages: list[_Message] = messages or []

    def all(self) -> list[_Row]:
        return self._rows

    def scalars(self) -> list[_Message]:
        return self._messages


@pytest.mark.parametrize("use_fts", [True, False])
async def test_single_tenant_inline_search_breaks_ties_by_id(
    monkeypatch: pytest.MonkeyPatch, use_fts: bool
) -> None:
    monkeypatch.setattr(settings, "MULTI_TENANT", False)

    class InlineSearch:
        async def execute(self, stmt: Any) -> Mock:
            sql, _ = _compile(stmt)
            order_by = sql.split("ORDER BY ", 1)[1].split("\n", 1)[0].rstrip()
            table = models.Message.__table__.fullname
            assert order_by.endswith(f"{table}.created_at DESC, {table}.id DESC")
            assert order_by.startswith("coalesce(ts_rank(") is use_fts
            result = Mock()
            result.scalars.return_value.all.return_value = [_Message(2)]
            return result

    found = await matching_messages(
        InlineSearch(),  # pyright: ignore[reportArgumentType]
        select(models.Message),
        "w",
        "hello",
        use_fts=use_fts,
        limit=1,
    )
    assert [message.id for message in found] == [2]


@pytest.mark.parametrize(
    "filters",
    [
        {"peer_id": "*"},
        {"session_id": {"in": ["s", "*"]}},
        {"OR": [{"AND": [{"peer_id": "*"}]}, {"peer_id": "bob"}]},
    ],
)
async def test_wildcard_only_search_uses_the_indexed_workspace_path(
    monkeypatch: pytest.MonkeyPatch, filters: dict[str, Any]
) -> None:
    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    monkeypatch.setattr(settings, "EMBED_MESSAGES", False)
    db = _Pages(pages=[list(range(1, TEXT_MATCH_PAGE_SIZE + 1)), []], kept={1})

    @asynccontextmanager
    async def use_test_db(_operation_name: str) -> AsyncGenerator[_Pages]:
        yield db

    monkeypatch.setattr("src.utils.search.search_db", use_test_db)
    found = await _bound(
        lambda: search("hello", filters={"workspace_id": "w", **filters})
    )
    assert [m.id for m in found] == [1]
    assert db.page_reads == 2


@pytest.mark.asyncio
async def test_matching_messages_walks_pages_until_its_filters_keep_enough(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    full = list(range(1, TEXT_MATCH_PAGE_SIZE + 1))
    second = list(range(TEXT_MATCH_PAGE_SIZE + 1, TEXT_MATCH_PAGE_SIZE + 4))
    db = _Pages(pages=[full, second], kept={3, 7, 150, 102})
    stmt = select(models.Message)

    found = await _bound(
        lambda: matching_messages(
            db,  # pyright: ignore[reportArgumentType]
            stmt,
            "w",
            "x",
            use_fts=False,
            limit=3,
        )
    )

    assert [m.id for m in found] == [3, 7, 102]
    assert db.page_reads == 2
    assert db.cursors == [None, (0.0, datetime(2026, 1, 1, tzinfo=UTC), 100)]


async def test_broad_scope_keeps_indexed_matching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "MULTI_TENANT", True)

    class BroadScope(_Pages):
        async def scalar(self, stmt: Any) -> int:
            sql, params = _compile(stmt)
            assert "messages.created_at >=" in sql
            assert "ILIKE" not in sql and "ts_rank" not in sql
            assert MAX_INLINE_TEXT_SCOPE in params.values()
            return 7

    first_page = list(range(1, TEXT_MATCH_PAGE_SIZE + 1))
    db = BroadScope(pages=[first_page, [101]], kept={101})
    stmt = select(models.Message).where(
        models.Message.created_at >= datetime(2026, 1, 1, tzinfo=UTC)
    )
    found = await _bound(
        lambda: matching_messages(
            db,  # pyright: ignore[reportArgumentType]
            stmt,
            "w",
            "rare",
            use_fts=True,
            limit=7,
            has_scope_filter=True,
        )
    )
    assert [message.id for message in found] == [101]
    assert db.page_reads == 2


@pytest.mark.parametrize(("page_size", "limit"), [(1, 10), (TEXT_MATCH_PAGE_SIZE, 1)])
async def test_indexed_first_page_can_satisfy_a_scoped_search_without_probing(
    monkeypatch: pytest.MonkeyPatch, page_size: int, limit: int
) -> None:
    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    db = _Pages(pages=[list(range(1, page_size + 1))], kept={1})
    found = await _bound(
        lambda: matching_messages(
            db,  # pyright: ignore[reportArgumentType]
            select(models.Message).where(models.Message.session_name == "s"),
            "w",
            "query",
            use_fts=True,
            limit=limit,
            has_scope_filter=True,
        )
    )
    assert [message.id for message in found] == [1]
    assert db.page_reads == 1


@pytest.mark.asyncio
async def test_matching_messages_stops_at_a_short_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    db = _Pages(pages=[[5, 4, 3]], kept={4})

    found = await _bound(
        lambda: matching_messages(
            db,  # pyright: ignore[reportArgumentType]
            select(models.Message),
            "w",
            "x",
            use_fts=True,
            limit=10,
        )
    )

    assert [m.id for m in found] == [4]
    assert db.page_reads == 1


@pytest.mark.asyncio
async def test_matching_messages_keeps_the_page_order_and_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    db = _Pages(pages=[[9, 8, 7, 6]], kept={6, 7, 8, 9})

    found = await _bound(
        lambda: matching_messages(
            db,  # pyright: ignore[reportArgumentType]
            select(models.Message),
            "w",
            "x",
            use_fts=True,
            limit=2,
        )
    )

    assert [m.id for m in found] == [9, 8]


class _BudgetedPages(_Pages):
    """`_Pages` inside a search budget: records the per-statement caps and can
    run the budget out after a number of statements."""

    def __init__(
        self, pages: list[list[int]], kept: set[int], expire_after: int | None
    ) -> None:
        super().__init__(pages, kept)
        self.info: dict[str, Any] = {"search_deadline": time.monotonic() + 3600}
        self.caps: int = 0
        self.queries: int = 0
        self._expire_after: int | None = expire_after

    async def execute(self, stmt: Any) -> Any:
        sql, _ = _compile(stmt)
        if "set_config" in sql:
            self.caps += 1
            return _Result()
        self.queries += 1
        if self._expire_after is not None and self.queries >= self._expire_after:
            self.info["search_deadline"] = time.monotonic() - 1
        return await super().execute(stmt)


@pytest.mark.asyncio
async def test_matching_messages_caps_every_statement_at_the_remaining_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    full = list(range(1, TEXT_MATCH_PAGE_SIZE + 1))
    db = _BudgetedPages(pages=[full, full, [1]], kept=set(), expire_after=None)

    await _bound(
        lambda: matching_messages(
            db,  # pyright: ignore[reportArgumentType]
            select(models.Message),
            "w",
            "x",
            use_fts=False,
            limit=3,
        )
    )

    assert db.queries == 6  # three pages, each a page read and a row fetch
    assert db.caps == db.queries


@pytest.mark.asyncio
async def test_matching_messages_stops_when_the_budget_runs_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    full = list(range(1, TEXT_MATCH_PAGE_SIZE + 1))
    db = _BudgetedPages(pages=[full] * 10, kept=set(), expire_after=3)

    with pytest.raises(SearchTimeoutError):
        await _bound(
            lambda: matching_messages(
                db,  # pyright: ignore[reportArgumentType]
                select(models.Message),
                "w",
                "x",
                use_fts=False,
                limit=3,
            )
        )
    assert db.queries == 3
