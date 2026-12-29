"""search.message_text_condition, message_text_scope, message_text_page and
matching_messages."""

import time
from datetime import UTC, datetime
from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.dialects import postgresql

from src import models
from src.config import settings
from src.crud.lifecycle import live_message_row
from src.db import tenant_context
from src.exceptions import SearchTimeoutError
from src.utils.filter import apply_filter
from src.utils.search import (
    TEXT_MATCH_PAGE_SIZE,
    MessageTextScope,
    matching_messages,
    message_text_condition,
    message_text_page,
    message_text_scope,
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


def _search_stmt(filters: dict[str, Any]) -> Any:
    stmt = select(models.Message).where(live_message_row())
    return apply_filter(stmt, models.Message, {"workspace_id": "w", **filters})


def test_scope_reads_the_session_author_and_time_conditions() -> None:
    since = datetime(2026, 1, 1, tzinfo=UTC)
    until = datetime(2026, 2, 1, tzinfo=UTC)
    stmt = _search_stmt(
        {
            "session_id": {"in": ["a", "b"]},
            "peer_id": "p",
            "created_at": {"gte": since, "lt": until},
        }
    )

    assert message_text_scope(stmt) == MessageTextScope(
        sessions=["a", "b"], peers=["p"], created_from=since, created_to=until
    )


def test_scope_reads_conditions_nested_in_and() -> None:
    stmt = _search_stmt(
        {"AND": [{"session_id": "a"}, {"AND": [{"created_at": {"gt": "2026-01-01"}}]}]}
    )

    scope = message_text_scope(stmt)

    assert scope.sessions == ["a"]
    assert scope.created_from is not None and scope.created_to is None


def test_scope_reads_an_exact_time_as_both_bounds() -> None:
    at = datetime(2026, 1, 1, tzinfo=UTC)

    scope = message_text_scope(_search_stmt({"created_at": at}))

    assert (scope.created_from, scope.created_to) == (at, at)


@pytest.mark.parametrize(
    "filters",
    [
        {},
        {"OR": [{"session_id": "a"}, {"peer_id": "p"}]},
        {"NOT": [{"session_id": "a"}]},
        {"session_id": {"ne": "a"}},
        {"session_id": {"contains": "a"}},
        {"session_id": "*"},
        {"metadata": {"source": "slack"}},
        {"created_at": {"ne": "2026-01-01"}},
    ],
)
def test_scope_leaves_out_what_is_not_required_of_every_row(
    filters: dict[str, Any],
) -> None:
    assert message_text_scope(_search_stmt(filters)) == MessageTextScope()


def test_scope_keeps_an_empty_session_list() -> None:
    assert message_text_scope(_search_stmt({"session_id": {"in": []}})).sessions == []


def test_scope_ignores_conditions_on_another_table() -> None:
    membership = models.session_peers_table.c
    stmt = select(models.Message).where(
        membership.session_name == "a", membership.joined_at >= datetime.now(UTC)
    )

    assert message_text_scope(stmt) == MessageTextScope()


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


def test_page_passes_the_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    since = datetime(2026, 1, 1, tzinfo=UTC)
    scope = MessageTextScope(sessions=["a", "b"], peers=["p"], created_from=since)
    sql, params = _with_tenant(
        lambda: _compile(
            message_text_page(
                "w", "hello", use_fts=True, after=None, limit=7, scope=scope
            )
        )
    )
    assert "AS TEXT[])" in sql and "AS TIMESTAMP WITH TIME ZONE)" in sql
    assert list(params.values()) == [
        "tenant-a",
        "w",
        "hello",
        "%hello%",
        True,
        ["a", "b"],
        ["p"],
        since,
        7,
    ]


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


@pytest.mark.asyncio
async def test_matching_messages_narrows_the_pages_by_the_statement_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    db = _Pages(pages=[[5, 4, 3]], kept={4})
    page_params: list[list[Any]] = []
    read = db.execute

    async def execute(stmt: Any) -> Any:
        sql, params = _compile(stmt)
        if models.MESSAGE_TEXT_MATCHES in sql:
            page_params.append(list(params.values()))
        return await read(stmt)

    db.execute = execute

    await _bound(
        lambda: matching_messages(
            db,  # pyright: ignore[reportArgumentType]
            _search_stmt({"session_id": {"in": ["a", "b"]}}),
            "w",
            "x",
            use_fts=True,
            limit=10,
        )
    )

    assert page_params == [["tenant-a", "w", "x", "%x%", True, ["a", "b"], 100]]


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


def test_scope_unions_the_sessions_and_authors_every_branch_of_an_or_names() -> None:
    stmt = _search_stmt(
        {
            "AND": [
                {"OR": [{"session_id": "a"}, {"session_id": {"in": ["b", "c"]}}]},
                {
                    "OR": [
                        {"peer_id": "p"},
                        {"AND": [{"peer_id": "q"}, {"metadata": {"x": 1}}]},
                    ]
                },
            ]
        }
    )

    scope = message_text_scope(stmt)

    assert scope.sessions == ["a", "b", "c"]
    assert scope.peers == ["p", "q"]


def test_scope_spans_the_windows_every_branch_of_an_or_bounds() -> None:
    t0, t1, t2, t3 = (datetime(2026, 1, d, tzinfo=UTC) for d in (1, 5, 9, 20))
    stmt = _search_stmt(
        {
            "OR": [
                {"created_at": {"gte": t1, "lte": t2}},
                {"created_at": {"gte": t0, "lt": t3}},
            ]
        }
    )

    scope = message_text_scope(stmt)

    assert (scope.created_from, scope.created_to) == (t0, t3)


def test_scope_leaves_a_side_unbounded_that_one_branch_leaves_open() -> None:
    t0, t1 = datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 2, 1, tzinfo=UTC)
    stmt = _search_stmt(
        {"OR": [{"created_at": {"gte": t1}}, {"created_at": {"gte": t0, "lte": t1}}]}
    )

    scope = message_text_scope(stmt)

    assert (scope.created_from, scope.created_to) == (t0, None)


def test_scope_reads_an_or_beside_the_conditions_every_row_meets() -> None:
    stmt = _search_stmt(
        {"peer_id": "p", "OR": [{"session_id": "a"}, {"session_id": "b"}]}
    )

    assert message_text_scope(stmt) == MessageTextScope(
        sessions=["a", "b"], peers=["p"]
    )


def test_scope_reads_an_or_nested_in_an_or() -> None:
    stmt = _search_stmt(
        {
            "OR": [
                {"session_id": "a"},
                {"OR": [{"session_id": "b"}, {"session_id": "c"}]},
            ]
        }
    )

    assert message_text_scope(stmt).sessions == ["a", "b", "c"]


@pytest.mark.parametrize(
    "filters",
    [
        {"OR": [{"session_id": "a"}, {"metadata": {"source": "slack"}}]},
        {"OR": [{"session_id": "a"}, {"NOT": [{"session_id": "b"}]}]},
        {
            "OR": [
                {"created_at": {"gte": "2026-01-01T00:00:00+00:00"}},
                {"peer_id": "p"},
            ]
        },
    ],
)
def test_scope_leaves_out_what_some_branch_of_an_or_does_not_bound(
    filters: dict[str, Any],
) -> None:
    assert message_text_scope(_search_stmt(filters)) == MessageTextScope()


def test_a_span_is_unbounded_where_its_times_cannot_be_ordered() -> None:
    from src.utils.search import _outermost  # pyright: ignore[reportPrivateUsage]

    naive, aware = datetime(2026, 1, 1), datetime(2026, 1, 2, tzinfo=UTC)

    assert _outermost([naive, aware], earliest=True) is None
    assert _outermost(["not a time", aware], earliest=True) is None
    assert _outermost(["2026-01-03T00:00:00+00:00", aware], earliest=True) is aware
    assert _outermost(["2026-01-03T00:00:00+00:00", aware], earliest=False) == (
        "2026-01-03T00:00:00+00:00"
    )


def test_page_passes_the_membership_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    joined = datetime(2026, 1, 1, tzinfo=UTC)
    left = datetime(2026, 2, 1, tzinfo=UTC)
    scope = MessageTextScope(
        sessions=["a", "b"], windows=[("a", joined, left), ("b", joined, None)]
    )
    sql, params = _with_tenant(
        lambda: _compile(
            message_text_page("w", "hi", use_fts=True, after=None, limit=7, scope=scope)
        )
    )
    assert "AS TIMESTAMP WITH TIME ZONE[])" in sql
    assert list(params.values()) == [
        "tenant-a",
        "w",
        "hi",
        "%hi%",
        True,
        ["a", "b"],
        ["a", "b"],
        [joined, joined],
        [left, None],
        7,
    ]


def test_the_search_functions_revision_creates_the_function_the_models_declare() -> (
    None
):
    """The newest revision that defines the search function keeps a frozen copy of
    it; until a later revision replaces the function, the copy and the models agree."""
    import importlib.util
    from pathlib import Path

    path = (
        Path(__file__).parents[2]
        / "migrations/versions/d3661aa9e365_scope_message_text_search.py"
    )
    spec = importlib.util.spec_from_file_location("d3661aa9e365", path)
    assert spec is not None and spec.loader is not None
    revision = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(revision)

    assert revision.MESSAGE_TEXT_MATCHES == models.MESSAGE_TEXT_MATCHES
    assert revision.MESSAGE_TEXT_MATCHES_ARGS == models.MESSAGE_TEXT_MATCHES_ARGS
    assert revision.message_text_matches_ddl("s") == models.message_text_matches_ddl(
        "s"
    )


@pytest.mark.asyncio
async def test_matching_messages_narrows_the_pages_to_a_perspectives_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.utils import search as search_module

    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    joined = datetime(2026, 1, 1, tzinfo=UTC)
    windows = [("a", joined, None), ("c", joined, joined)]

    async def memberships(_db: Any, workspace: str, peer: str) -> Any:
        assert (workspace, peer) == ("w", "alice")
        return windows

    monkeypatch.setattr(search_module, "perspective_windows", memberships)
    db = _Pages(pages=[[5]], kept={5})
    page_params: list[list[Any]] = []
    read = db.execute

    async def execute(stmt: Any) -> Any:
        sql, params = _compile(stmt)
        if models.MESSAGE_TEXT_MATCHES in sql:
            page_params.append(list(params.values()))
        return await read(stmt)

    db.execute = execute

    found = await _bound(
        lambda: matching_messages(
            db,  # pyright: ignore[reportArgumentType]
            _search_stmt({"session_id": {"in": ["a", "b"]}}),
            "w",
            "x",
            use_fts=True,
            limit=10,
            perspective="alice",
        )
    )

    assert [m.id for m in found] == [5]
    # Sessions are the filter's that the peer was in; the windows are all of its.
    assert page_params == [
        [
            "tenant-a",
            "w",
            "x",
            "%x%",
            True,
            ["a"],
            ["a", "c"],
            [joined, joined],
            [None, joined],
            100,
        ]
    ]


@pytest.mark.asyncio
async def test_matching_messages_reads_nothing_for_a_perspective_with_no_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.utils import search as search_module

    monkeypatch.setattr(settings, "MULTI_TENANT", True)

    async def memberships(_db: Any, _workspace: str, _peer: str) -> Any:
        return []

    monkeypatch.setattr(search_module, "perspective_windows", memberships)
    db = _Pages(pages=[[5]], kept={5})

    found = await _bound(
        lambda: matching_messages(
            db,  # pyright: ignore[reportArgumentType]
            _search_stmt({}),
            "w",
            "x",
            use_fts=True,
            limit=10,
            perspective="alice",
        )
    )

    assert found == [] and db.page_reads == 0
