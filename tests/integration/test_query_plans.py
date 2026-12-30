"""Hot statements keep their index plans on a database with realistic volume.

The rest of the suite runs every statement on real Postgres, but on a few rows,
where the planner reads a whole table because that is cheapest. A statement that
lost its index, or one whose predicate no index can serve, passes there and only
shows up as a full scan in production.

This test builds its own database with the real migrations (the schema a
self-hoster and a dedicated instance run), seeds one workspace with tens of
thousands of documents and collections around a large scope, plus a second
workspace of noise as large or larger, and runs `ANALYZE`. The proportions
matter as much as the sizes: the planner rightly scans a table whole when a
statement reads a large share of it, so each case reads a small share of a
large table, as it does in production. Each case calls the real crud function
in a transaction that is rolled back, records the SQL it sends to the database,
and runs `EXPLAIN (FORMAT JSON)` on each statement that reads or writes a large
table, with the same bound parameters. A case fails if a plan reads a large
table whole (a sequential scan, or an index scan with no condition but the
tenant), or uses none of the indexes the case names.

The assertions are on plan shape, not on timings, so a slow runner can't make
them flaky. To cover a new hot statement, add a case to `_CASES`.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine.url import URL
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine
from sqlalchemy.pool import NullPool
from sqlalchemy_utils import (
    create_database,  # pyright: ignore[reportUnknownVariableType]
)

from src import crud
from src.config import settings
from src.db import connect_args as app_connect_args
from tests.conftest import (
    _ALEMBIC_INI,  # pyright: ignore[reportPrivateUsage]
    _MIGRATIONS_DIR,  # pyright: ignore[reportPrivateUsage]
    _drop_database,  # pyright: ignore[reportPrivateUsage]
    _get_test_db_url,  # pyright: ignore[reportPrivateUsage]
)

_WORKSPACE = "plans"
_NOISE_WORKSPACE = "noise"
_SCOPE = "scope.big"
_PEERS = 2000  # the scope's observed peers: one collection each
_SESSIONS = 200
_OTHER_OBSERVERS = 200  # observers outside the scope, each with _PEERS / 20 collections
_SCOPE_DOCUMENTS = 60_000
_OTHER_DOCUMENTS = 40_000
_NOISE_DOCUMENTS = 100_000
_NOISE_OBSERVED = 100
_NOISE_SOURCES = 2  # source links per noise document

# Tables large enough here that a sequential scan means a statement can't use an
# index. Small tables (workspaces, sessions) are left to the planner.
_LARGE_TABLES = frozenset({"documents", "collections", "document_sources"})

# Partial indexes that hold only a backlog that drains to nothing. Reading one
# whole reads the rows still waiting, not the table.
_BACKLOG_INDEXES = frozenset({"ix_documents_legacy_sources_tenant"})

# Statements on the large tables. INSERTs have no plan worth checking.
_LARGE_TABLE_STATEMENT = re.compile(
    r"^\s*(SELECT|UPDATE|DELETE|WITH)\b[\s\S]*\b(documents|collections|document_sources)\b",
    re.IGNORECASE,
)


# An index condition that selects nothing but the tenant, or no condition at all.
_TENANT_ONLY = re.compile(r"(\(tenant_id = '[^']*'::text\))?")


def _id(key: str) -> str:
    """A 21-character id, the length every id column requires, derived from `key`."""
    return f"left(md5({key}), 21)"


def _seed_statements() -> list[str]:
    """Bulk inserts, generated in SQL so the seed takes seconds."""
    w, n = _WORKSPACE, _NOISE_WORKSPACE
    peer = "'p' || lpad(g::text, 4, '0')"
    return [
        f"INSERT INTO workspaces (id, name) VALUES ({_id("'ws-'")}, '{w}'), ({_id("'nws-'")}, '{n}')",
        # Peers: the scope, its observed peers, and the other observers.
        f"INSERT INTO peers (id, name, workspace_name) VALUES ({_id("'scope'")}, '{_SCOPE}', '{w}')",
        "INSERT INTO peers (id, name, workspace_name) "
        + f"SELECT {_id("'peer-' || g")}, {peer}, '{w}' FROM generate_series(0, {_PEERS - 1}) g",
        "INSERT INTO peers (id, name, workspace_name) "
        + f"SELECT {_id("'obs-' || g")}, 'o' || lpad(g::text, 3, '0'), '{w}' "
        + f"FROM generate_series(0, {_OTHER_OBSERVERS - 1}) g",
        "INSERT INTO peers (id, name, workspace_name) "
        + f"SELECT {_id("'npeer-' || g")}, {peer}, '{n}' FROM generate_series(0, {_PEERS - 1}) g",
        "INSERT INTO sessions (id, name, workspace_name) "
        + f"SELECT {_id("'sess-' || g")}, 's' || lpad(g::text, 3, '0'), '{w}' "
        + f"FROM generate_series(0, {_SESSIONS - 1}) g",
        "INSERT INTO sessions (id, name, workspace_name) "
        + f"SELECT {_id("'nsess-' || g")}, 's' || lpad(g::text, 3, '0'), '{n}' "
        + f"FROM generate_series(0, {_SESSIONS - 1}) g",
        # Statistics before each table the next inserts check foreign keys against:
        # a check planned on an empty table scans it for every row.
        "ANALYZE",
        # Collections: the scope's, the other observers', and the noise workspace's.
        "INSERT INTO collections (id, workspace_name, observer, observed) "
        + f"SELECT {_id("'scoll-' || g")}, '{w}', '{_SCOPE}', {peer} "
        + f"FROM generate_series(0, {_PEERS - 1}) g",
        "INSERT INTO collections (id, workspace_name, observer, observed) "
        + f"SELECT {_id("'ocoll-' || o || '-' || g")}, '{w}', 'o' || lpad(o::text, 3, '0'), {peer} "
        + f"FROM generate_series(0, {_OTHER_OBSERVERS - 1}) o, "
        + f"generate_series(0, {_PEERS - 1}, 20) g",
        # The noise workspace: every peer observes _NOISE_OBSERVED peers.
        "INSERT INTO collections (id, workspace_name, observer, observed) "
        + f"SELECT {_id("'ncoll-' || o || '-' || g")}, '{n}', "
        + "'p' || lpad(o::text, 4, '0'), 'p' || lpad(g::text, 4, '0') "
        + f"FROM generate_series(0, {_PEERS - 1}) o, "
        + f"generate_series(0, {_NOISE_OBSERVED - 1}) g",
        "ANALYZE",
        # Documents: one in five derived, with no session.
        "INSERT INTO documents "
        + "(id, content, workspace_name, observer, observed, session_name, level) "
        + f"SELECT {_id("'sdoc-' || g")}, 'scope fact ' || g, '{w}', '{_SCOPE}', "
        + f"'p' || lpad((g % {_PEERS})::text, 4, '0'), "
        + "CASE WHEN g % 5 = 0 THEN NULL "
        + f"ELSE 's' || lpad((g % {_SESSIONS})::text, 3, '0') END, "
        + "CASE WHEN g % 5 = 0 THEN 'deductive' ELSE 'explicit' END "
        + f"FROM generate_series(0, {_SCOPE_DOCUMENTS - 1}) g",
        "INSERT INTO documents "
        + "(id, content, workspace_name, observer, observed, session_name, level) "
        + f"SELECT {_id("'odoc-' || g")}, 'fact ' || g, '{w}', "
        + f"'o' || lpad((g % {_OTHER_OBSERVERS})::text, 3, '0'), "
        + f"'p' || lpad(((g / {_OTHER_OBSERVERS}) % ({_PEERS} / 20) * 20)::text, 4, '0'), "
        + f"'s' || lpad((g % {_SESSIONS})::text, 3, '0'), 'explicit' "
        + f"FROM generate_series(0, {_OTHER_DOCUMENTS - 1}) g",
        "INSERT INTO documents "
        + "(id, content, workspace_name, observer, observed, session_name, level) "
        + f"SELECT {_id("'ndoc-' || g")}, 'noise ' || g, '{n}', "
        + f"'p' || lpad((g % {_PEERS})::text, 4, '0'), "
        + f"'p' || lpad((g % {_NOISE_OBSERVED})::text, 4, '0'), "
        + f"'s' || lpad((g % {_SESSIONS})::text, 3, '0'), 'explicit' "
        + f"FROM generate_series(0, {_NOISE_DOCUMENTS - 1}) g",
        # Each derived scope document rests on the explicit one before it.
        "INSERT INTO document_sources (workspace_name, derived_id, source_id) "
        + f"SELECT '{w}', {_id("'sdoc-' || g")}, {_id("'sdoc-' || (g + 1)")} "
        + f"FROM generate_series(0, {_SCOPE_DOCUMENTS - 2}, 5) g",
        # Links between the noise documents, so that the ones a delete looks up are
        # a small share of the table.
        "INSERT INTO document_sources (workspace_name, derived_id, source_id) "
        + f"SELECT '{n}', {_id("'ndoc-' || g")}, "
        + f"{_id(f"'ndoc-' || ((g + k) % {_NOISE_DOCUMENTS})")} "
        + f"FROM generate_series(0, {_NOISE_DOCUMENTS - 1}) g, "
        + f"generate_series(1, {_NOISE_SOURCES}) k",
        "ANALYZE",
    ]


def _migrate(db_url: URL) -> None:
    """Build the schema with the real migrations, as the suite database is."""
    url = db_url.render_as_string(hide_password=False)
    previous_uri = settings.DB.CONNECTION_URI
    previous_owner_uri = settings.DB.OWNER_CONNECTION_URI
    settings.DB.CONNECTION_URI = url  # env.py reads the migration URL from here
    settings.DB.OWNER_CONNECTION_URI = None
    try:
        config = Config(str(_ALEMBIC_INI))
        config.set_main_option("script_location", str(_MIGRATIONS_DIR))
        config.set_main_option("sqlalchemy.url", url)
        command.upgrade(config, "head")
    finally:
        settings.DB.CONNECTION_URI = previous_uri
        settings.DB.OWNER_CONNECTION_URI = previous_owner_uri


def _build_database(db_url: URL) -> None:
    create_database(db_url)
    engine = create_engine(db_url.render_as_string(hide_password=False))
    try:
        with engine.begin() as conn:
            for extension in ("vector", "pg_trgm", "btree_gin"):
                conn.execute(text(f"CREATE EXTENSION IF NOT EXISTS {extension}"))
        _migrate(db_url)
        with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
            for statement in _seed_statements():
                conn.execute(text(statement))
    finally:
        engine.dispose()


@pytest.fixture(scope="module")
def plans_db_url(worker_id: str) -> Generator[str]:
    db_url = _get_test_db_url(worker_id, tag="plans")
    _drop_database(db_url)
    try:
        _build_database(db_url)
        yield db_url.render_as_string(hide_password=False)
    finally:
        _drop_database(db_url)


@pytest.fixture
async def plans_engine(plans_db_url: str) -> AsyncGenerator[AsyncEngine]:
    # The connect arguments of the app. NullPool gives each case a new backend.
    engine = create_async_engine(
        plans_db_url, connect_args=app_connect_args, poolclass=NullPool
    )
    try:
        yield engine
    finally:
        await engine.dispose()


@dataclass
class _Statement:
    sql: str
    parameters: Any


@contextmanager
def _captured(engine: AsyncEngine) -> Generator[list[_Statement]]:
    """The statements on large tables sent while the block runs."""
    statements: list[_Statement] = []

    def record(
        _conn: Any,
        _cursor: Any,
        statement: str,
        parameters: Any,
        _context: Any,
        executemany: bool,
    ) -> None:
        if not executemany and _LARGE_TABLE_STATEMENT.match(statement):
            statements.append(_Statement(statement, parameters))

    event.listen(engine.sync_engine, "before_cursor_execute", record)
    try:
        yield statements
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", record)


@dataclass
class _Scan:
    node: str
    # None for a bitmap index scan, which reads only its index.
    relation: str | None
    index: str | None
    # Reads every row: a sequential scan, or an index scan with no condition on
    # the index but its order (`ORDER BY id` over the primary key) or the tenant,
    # which is one value for every row here. Not a scan of a backlog index.
    whole: bool


def _scans(plan: dict[str, Any]) -> list[_Scan]:
    """Every node of a plan that reads a relation or an index, depth first."""
    found: list[_Scan] = []
    if "Relation Name" in plan or "Index Name" in plan:
        node = plan["Node Type"]
        whole = node == "Seq Scan" or (
            node in {"Index Scan", "Index Only Scan"}
            and plan.get("Index Name") not in _BACKLOG_INDEXES
            and _TENANT_ONLY.fullmatch(plan.get("Index Cond", "")) is not None
        )
        found.append(
            _Scan(node, plan.get("Relation Name"), plan.get("Index Name"), whole)
        )
    for child in plan.get("Plans", []):
        found += _scans(child)
    return found


@dataclass
class _Case:
    run: Callable[[AsyncSession], Awaitable[Any]]
    # Indexes the plans must use, between them.
    expected_indexes: frozenset[str] = field(default_factory=frozenset)


async def _scope_removal_soft_delete(db: AsyncSession) -> Any:
    return await crud.soft_delete_session_explicit_documents(
        db, _WORKSPACE, _SCOPE, "s007"
    )


async def _scope_notes_reset(db: AsyncSession) -> Any:
    return await crud.merge_observer_collections_internal_metadata_value(
        db, _WORKSPACE, _SCOPE, "dream_notes", {"entries": []}
    )


async def _session_delete(db: AsyncSession) -> Any:
    # A session whose conclusions others were derived from, so the delete finds
    # and removes those too.
    return await crud.delete_session(db, _WORKSPACE, "s006")


_CASES: dict[str, _Case] = {
    "scope removal: soft-delete a session's explicit documents": _Case(
        _scope_removal_soft_delete,
        frozenset({"ix_documents_tenant_session"}),
    ),
    "scope removal: reset notes in every collection of the scope": _Case(
        _scope_notes_reset
    ),
    "session delete": _Case(
        _session_delete,
        frozenset({"ix_documents_tenant_session", "ix_document_sources_source_id"}),
    ),
}


async def _explain(db: AsyncSession, statement: _Statement) -> dict[str, Any]:
    connection = await db.connection()
    result = await connection.exec_driver_sql(
        "EXPLAIN (FORMAT JSON) " + statement.sql, statement.parameters
    )
    raw = result.scalar_one()
    document = json.loads(raw) if isinstance(raw, str) else raw
    return document[0]["Plan"]


async def _plans_of(
    engine: AsyncEngine, case: _Case
) -> list[tuple[_Statement, dict[str, Any]]]:
    """Run a case, then explain each of its statements on large tables, and roll back."""
    async with AsyncSession(engine, autoflush=False, expire_on_commit=False) as db:
        # The crud writes commit. Flush instead, so the rollback undoes them.
        db.commit = db.flush  # type: ignore[method-assign]
        with _captured(engine) as statements:
            await case.run(db)
        plans = [(statement, await _explain(db, statement)) for statement in statements]
        await db.rollback()
    return plans


def _problems(
    name: str, case: _Case, plans: list[tuple[_Statement, dict[str, Any]]]
) -> list[str]:
    problems: list[str] = []
    if not plans:
        problems.append(f"{name}: sent no statement on a large table")
    used: set[str] = set()
    for statement, plan in plans:
        for scan in _scans(plan):
            if scan.index is not None:
                used.add(scan.index)
            if scan.whole and scan.relation in _LARGE_TABLES:
                how = scan.node + (f" on {scan.index}" if scan.index else "")
                problems.append(
                    f"{name}: reads all of {scan.relation} ({how}) in\n"
                    + f"{' '.join(statement.sql.split())}\n{json.dumps(plan, indent=1)}"
                )
    problems += [
        f"{name}: no plan uses {index} (used: {sorted(used)})"
        for index in sorted(case.expected_indexes - used)
    ]
    return problems


async def _seed_estimates(engine: AsyncEngine) -> dict[str, float]:
    async with engine.connect() as conn:
        result = await conn.execute(
            text(
                "SELECT relname, reltuples FROM pg_class "
                + "WHERE relname IN ('documents', 'collections', 'document_sources')"
            )
        )
        return {name: float(rows) for name, rows in result.all()}


async def _unindexed(db: AsyncSession) -> Any:
    return await db.execute(
        text("SELECT id FROM documents WHERE content = :content"),
        {"content": "scope fact 7"},
    )


# One test, so that under pytest-xdist one worker builds the database.
async def test_hot_statements_use_their_indexes_at_volume(
    plans_engine: AsyncEngine,
) -> None:
    # The plans mean something only if the tables are large in the statistics.
    estimates = await _seed_estimates(plans_engine)
    assert estimates["documents"] >= _SCOPE_DOCUMENTS, estimates
    assert estimates["collections"] >= _PEERS * _NOISE_OBSERVED, estimates
    assert estimates["document_sources"] >= _NOISE_DOCUMENTS, estimates

    # The check itself reports a statement that no index serves.
    control = _Case(_unindexed, frozenset({"ix_documents_tenant_session"}))
    found = _problems("unindexed", control, await _plans_of(plans_engine, control))
    assert len(found) == 2, found
    assert "reads all of documents (Seq Scan)" in found[0]
    assert "no plan uses ix_documents_tenant_session" in found[1]

    problems: list[str] = []
    for name, case in _CASES.items():
        problems += _problems(name, case, await _plans_of(plans_engine, case))
    assert problems == [], "\n\n".join(problems)
