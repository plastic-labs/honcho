"""Time multi-tenant message text search in a dedicated local benchmark database.

Seeds a workspace shaped like a team workspace (81,000 messages over about 500
days, 1,010 sessions, 369 peers), then times the text half of message search
(``_fulltext_search``) under row-level security for a set of filters, and
prints the plan of the statement the search function runs for each.

Run against a migrated, otherwise empty database named honcho_search_bench:

    DB_CONNECTION_URI=postgresql+psycopg://...@localhost:5432/honcho_search_bench \
        PYTHON_DOTENV_DISABLED=1 uv run python -m scripts.benchmark_message_text_search

Pass ``--plans`` to print each case's plan as well, ``--only=<filter>`` (one or
more) to run only those cases, and ``--trials=<n>`` to time each case n times.
"""

import asyncio
import math
import statistics
import sys
import time
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import Select, event, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from src import models
from src.config import settings
from src.crud.lifecycle import live_message_row, live_session_peer_row
from src.db import tenant_context
from src.startup.tenant_isolation_validator import apply_tenant_isolation
from src.utils.filter import apply_filter
from src.utils.search import _fulltext_search  # pyright: ignore[reportPrivateUsage]

TENANT = "search-bench"
WORKSPACE = "bench"
ROLE = "honcho_search_bench_reader"
MESSAGES = 81_000
SESSIONS = 1_010
PEERS = 369
STEP = timedelta(minutes=9)
TRIALS = 7
STATEMENT_TIMEOUT_MS = 60_000


async def seed(db: AsyncSession) -> None:
    await db.execute(
        text("INSERT INTO tenants (tenant_id, vector_correlation_id) VALUES (:t, :t)"),
        {"t": TENANT},
    )
    await db.execute(
        text(
            "INSERT INTO workspaces (tenant_id, id, name)"
            + " VALUES (:t, 'benchmark000000000000', :w)"
        ),
        {"t": TENANT, "w": WORKSPACE},
    )
    for table, prefix, count in (("sessions", "s", SESSIONS), ("peers", "p", PEERS)):
        await db.execute(
            text(
                f"INSERT INTO {table} (tenant_id, id, name, workspace_name)"
                + " SELECT :t, lpad(g::text, 21, '0'), :prefix || g, :w"
                + " FROM generate_series(0, :last) AS g"
            ),
            {"t": TENANT, "w": WORKSPACE, "prefix": prefix, "last": count - 1},
        )
    # One member whose membership covers the first sessions' last two weeks.
    await db.execute(
        text(
            "INSERT INTO session_peers (tenant_id, workspace_name, peer_name,"
            + " session_name, joined_at, left_at)"
            + " SELECT :t, :w, 'p0', 's' || g, now() - interval '14 days', NULL"
            + " FROM generate_series(0, 39) AS g"
        ),
        {"t": TENANT, "w": WORKSPACE},
    )
    # Messages every nine minutes up to now, a few sentences each. One in four
    # mentions "deploy", one to three times; a single one says "quokka".
    await db.execute(
        text(
            "INSERT INTO messages (tenant_id, public_id, workspace_name, session_name,"
            + " peer_name, seq_in_session, created_at, content, metadata)"
            + " SELECT :t, lpad(g::text, 21, '0'), :w,"
            + " 's' || ((g::bigint * 7919) % :sessions), 'p' || ((g::bigint * 104729) % :peers), g,"
            + " now() - (:messages - g) * interval '9 minutes',"
            + " CASE WHEN g = 40000 THEN 'the quokka shipped'"
            + " WHEN g % 4 = 0 THEN repeat('we should deploy it ', 1 + g % 3)"
            + " ELSE '' END"
            + " || repeat('ordinary chatter about the roadmap and the release, ', 3)"
            + " || g,"
            + " jsonb_build_object('source', CASE WHEN g % 31 = 0 THEN 'slack'"
            + " ELSE 'discord' END)"
            + " FROM generate_series(1, :messages) AS g"
        ),
        {
            "t": TENANT,
            "w": WORKSPACE,
            "sessions": SESSIONS,
            "peers": PEERS,
            "messages": MESSAGES,
        },
    )
    await db.execute(text("ANALYZE"))


# The cases whose statement takes a peer's perspective, and that peer.
PERSPECTIVES = {"membership window": "p0"}


def cases() -> list[tuple[str, str, Select[tuple[models.Message]]]]:
    message = models.Message
    stmt = select(message).where(live_message_row())
    now = datetime.now(UTC)

    def since(delta: timedelta) -> dict[str, Any]:
        return {"created_at": {"gte": (now - delta).isoformat()}}

    def filtered(filters: dict[str, Any]) -> Select[tuple[models.Message]]:
        return apply_filter(stmt, message, {"workspace_id": WORKSPACE, **filters})

    most_sessions = [f"s{n}" for n in range(973)]
    membership = models.session_peers_table.c
    perspective = filtered({}).join(
        models.session_peers_table,
        (message.tenant_id == membership.tenant_id)
        & (message.session_name == membership.session_name)
        & (message.workspace_name == membership.workspace_name)
        & (message.created_at >= membership.joined_at)
        & (membership.left_at.is_(None) | (message.created_at <= membership.left_at)),
    )
    perspective = perspective.where(
        membership.tenant_id == TENANT,
        membership.peer_name == "p0",
        live_session_peer_row(),
    )
    return [
        ("none", "deploy", filtered({})),
        (
            "upper bound only",
            "deploy",
            filtered({"created_at": {"lte": (now - timedelta(days=1)).isoformat()}}),
        ),
        ("metadata", "deploy", filtered({"metadata": {"source": "slack"}})),
        ("last 365 days", "deploy", filtered(since(timedelta(days=365)))),
        ("last 30 days", "deploy", filtered(since(timedelta(days=30)))),
        ("last 7 days", "deploy", filtered(since(timedelta(days=7)))),
        ("last day", "deploy", filtered(since(timedelta(days=1)))),
        ("last 5 minutes", "deploy", filtered(since(timedelta(minutes=5)))),
        ("973 sessions", "deploy", filtered({"session_id": {"in": most_sessions}})),
        (
            "7 sessions",
            "deploy",
            filtered({"session_id": {"in": [f"s{n}" for n in range(7)]}}),
        ),
        (
            "973 sessions, last 7 days",
            "deploy",
            filtered({"session_id": {"in": most_sessions}, **since(timedelta(days=7))}),
        ),
        ("one session", "deploy", filtered({"session_id": "s5"})),
        ("one author", "deploy", filtered({"peer_id": "p7"})),
        (
            "two authors, not one session",
            "deploy",
            filtered({"peer_id": {"in": ["p7", "p8"]}, "NOT": [{"session_id": "s5"}]}),
        ),
        (
            "session OR session",
            "deploy",
            filtered({"OR": [{"session_id": "s5"}, {"session_id": "s6"}]}),
        ),
        (
            "author OR author",
            "deploy",
            filtered({"OR": [{"peer_id": "p7"}, {"peer_id": "p8"}]}),
        ),
        (
            "window OR window",
            "deploy",
            filtered(
                {
                    "OR": [
                        since(timedelta(days=1)),
                        {
                            "created_at": {
                                "gte": (now - timedelta(days=31)).isoformat(),
                                "lte": (now - timedelta(days=30)).isoformat(),
                            }
                        },
                    ]
                }
            ),
        ),
        (
            "session OR date",
            "deploy",
            filtered(
                {"OR": [{"session_id": "s5"}, since(timedelta(days=1))]},
            ),
        ),
        ("membership window", "deploy", perspective),
        ("rare term", "quokka", filtered({})),
        ("rare term, last 365 days", "quokka", filtered(since(timedelta(days=365)))),
        ("rare term, one session", "quokka", filtered({"session_id": "s5"})),
    ]


async def nested_plans(db: AsyncSession, sql: str, params: Any) -> list[str]:
    """The plans of the statements the search function runs for ``sql``.

    The function runs its query as dynamic SQL, so EXPLAIN of the call shows a
    Function Scan only. auto_explain logs the nested statement instead, and
    ``client_min_messages = log`` sends that log line to this connection. Its
    settings need a superuser, so they are set outside the reader role and on
    only for this statement.
    """
    conn = await db.connection()
    raw = await conn.get_raw_connection()
    notices: list[str] = []

    def collect(diagnostic: Any) -> None:
        notices.append(str(diagnostic.message_primary or ""))

    driver = raw.driver_connection
    assert driver is not None
    driver.add_notice_handler(collect)

    async def configure(settings_: dict[str, str]) -> None:
        await db.execute(text("RESET ROLE"))
        for name, value in settings_.items():
            await db.execute(text(f"SET LOCAL {name} = {value}"))
        await db.execute(text(f"SET LOCAL ROLE {ROLE}"))

    try:
        await db.execute(text("RESET ROLE"))
        await db.execute(text("LOAD 'auto_explain'"))
        await configure(
            {
                "auto_explain.log_min_duration": "0",
                "auto_explain.log_nested_statements": "on",
                "auto_explain.log_analyze": "on",
                "auto_explain.log_buffers": "on",
                "client_min_messages": "log",
            }
        )
        await conn.exec_driver_sql(sql, params)
    finally:
        await configure(
            {"auto_explain.log_min_duration": "-1", "client_min_messages": "notice"}
        )
        driver.remove_notice_handler(collect)
    return [n for n in notices if "messages AS m" in n]


async def benchmark(db: AsyncSession, *, plans: bool) -> None:
    conn = await db.connection()
    captured: list[tuple[str, Any]] = []

    def capture(_conn: Any, _cursor: Any, sql: str, params: Any, *_: Any) -> None:
        captured.append((sql, params))

    print("| Filter | Results | Statements | p50 (ms) | p95 (ms) |")
    print("|---|---:|---:|---:|---:|")
    only = [
        arg.removeprefix("--only=") for arg in sys.argv if arg.startswith("--only=")
    ]
    for label, query, stmt in cases():
        if only and label not in only:
            continue
        samples: list[float] = []
        expected: list[int] | None = None
        statements = 0
        trials = next(
            (
                int(a.removeprefix("--trials="))
                for a in sys.argv
                if a.startswith("--trials=")
            ),
            TRIALS,
        )
        for trial in range(trials + 1):
            if trial == 0:
                captured.clear()
                event.listen(conn.sync_connection, "before_cursor_execute", capture)
            start = time.perf_counter()
            rows = await _fulltext_search(
                db,
                query,
                stmt,
                20,
                WORKSPACE,
                peer_perspective=PERSPECTIVES.get(label),
            )
            elapsed = (time.perf_counter() - start) * 1000
            if trial == 0:
                event.remove(conn.sync_connection, "before_cursor_execute", capture)
                statements = len(captured)
            else:
                samples.append(elapsed)
            ids = [m.id for m in rows]
            if expected is None:
                expected = ids
            assert ids == expected, (label, ids, expected)
        p95 = sorted(samples)[math.ceil(len(samples) * 0.95) - 1]
        print(
            f"| {label} | {len(expected or [])} | {statements} |"
            + f" {statistics.median(samples):.1f} | {p95:.1f} |",
            flush=True,
        )
        if plans:
            # The first call of the search function: a perspective's membership
            # read comes before it.
            call = next(c for c in captured if models.MESSAGE_TEXT_MATCHES in c[0])
            print("\n".join(await nested_plans(db, *call)))


async def main() -> None:
    url = make_url(settings.DB.CONNECTION_URI)
    if url.database != "honcho_search_bench" or url.host not in {
        "localhost",
        "127.0.0.1",
    }:
        raise SystemExit(
            "Use a dedicated migrated local database named honcho_search_bench."
        )
    settings.MULTI_TENANT = True
    engine = create_async_engine(url, connect_args={"prepare_threshold": None})
    try:
        async with AsyncSession(engine) as db:
            seeded = await db.scalar(
                text("SELECT count(*) FROM tenants WHERE tenant_id = :t"),
                {"t": TENANT},
            )
            if not seeded:
                await seed(db)
                await db.commit()
            has_role = await db.scalar(
                text("SELECT count(*) FROM pg_roles WHERE rolname = :r"), {"r": ROLE}
            )
            if not has_role:
                await db.execute(text(f"CREATE ROLE {ROLE} NOLOGIN"))
            conn = await db.connection()
            await conn.run_sync(
                apply_tenant_isolation, schema=settings.DB.SCHEMA, app_role=ROLE
            )
            await db.execute(text(f"GRANT USAGE ON SCHEMA public TO {ROLE}"))
            await db.execute(
                text(f"GRANT SELECT ON ALL TABLES IN SCHEMA public TO {ROLE}")
            )
            await db.commit()
            await db.execute(
                text(f"SET LOCAL statement_timeout = {STATEMENT_TIMEOUT_MS}")
            )
            await db.execute(text(f"SET LOCAL ROLE {ROLE}"))
            await db.execute(
                text("SELECT set_config('app.tenant', :tenant, true)"),
                {"tenant": TENANT},
            )
            token = tenant_context.set(TENANT)
            try:
                await benchmark(db, plans="--plans" in sys.argv)
            finally:
                tenant_context.reset(token)
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
