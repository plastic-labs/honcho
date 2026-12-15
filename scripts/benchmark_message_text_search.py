"""Compare scoped and workspace-paged text search in a migrated local benchmark DB."""

import asyncio
import math
import statistics
import time
from typing import Any

from sqlalchemy import event, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from src import models
from src.config import settings
from src.crud.lifecycle import live_message_row, live_session_peer_row
from src.db import tenant_context
from src.startup.tenant_isolation_validator import apply_tenant_isolation
from src.utils.filter import apply_filter
from src.utils.search import matching_messages

TENANT = "search-bench"
ROLE = "honcho_search_bench_reader"
TRIALS = 12


async def seed(db: AsyncSession) -> None:
    await db.execute(text("INSERT INTO tenants (tenant_id) VALUES ('search-bench')"))
    await db.execute(
        text(
            "INSERT INTO workspaces (tenant_id, id, name) VALUES"
            + " ('search-bench', 'benchmark000000000000', 'bench')"
        )
    )
    for table, prefix, count in (("sessions", "s", 257), ("peers", "p", 252)):
        await db.execute(
            text(
                f"INSERT INTO {table} (tenant_id, id, name, workspace_name)"
                + " SELECT 'search-bench', lpad(g::text, 21, '0'), :prefix || g, 'bench'"
                + " FROM generate_series(0, :last) AS g"
            ),
            {"prefix": prefix, "last": count - 1},
        )
    await db.execute(
        text(
            "INSERT INTO session_peers"
            + " (tenant_id, workspace_name, peer_name, session_name, joined_at, left_at)"
            + " VALUES ('search-bench', 'bench', 'p251', 's0', '2025-01-01', '2025-01-01 14:00Z')"
        )
    )
    await db.execute(
        text(
            "INSERT INTO messages (tenant_id, public_id, workspace_name, session_name,"
            + " peer_name, seq_in_session, created_at, content, metadata)"
            + " SELECT 'search-bench', lpad(g::text, 21, '0'), 'bench',"
            + " 's' || (g % 257), 'p' || (g % 251), g,"
            + " '2025-01-01'::timestamptz + g * interval '1 second',"
            + " CASE WHEN g = 23 THEN 'quokka launch' WHEN g % 23 = 0 THEN 'launch notes '"
            + " ELSE 'ordinary notes ' END || g,"
            + " jsonb_build_object('marked', g % 211 = 0)"
            + " FROM generate_series(1, 100000) AS g"
        )
    )
    await db.execute(text("ANALYZE"))


async def benchmark(db: AsyncSession) -> None:
    message = models.Message
    membership = models.session_peers_table.c
    stmt = select(message).where(message.workspace_name == "bench", live_message_row())
    member_stmt = stmt.join(
        models.session_peers_table,
        (message.tenant_id == membership.tenant_id)
        & (message.workspace_name == membership.workspace_name)
        & (message.session_name == membership.session_name)
        & (message.created_at >= membership.joined_at)
        & (membership.left_at.is_(None) | (message.created_at <= membership.left_at)),
    ).where(
        membership.tenant_id == TENANT,
        membership.peer_name == "p251",
        live_session_peer_row(),
    )
    broad_date = apply_filter(
        stmt, message, {"created_at": {"gte": "2025-01-01T00:00:00Z"}}
    )
    selective_session = apply_filter(stmt, message, {"session_id": "s23"})
    cases = [
        ("session", "launch", apply_filter(stmt, message, {"session_id": "s0"})),
        ("author", "launch", apply_filter(stmt, message, {"peer_id": "p0"})),
        (
            "date",
            "launch",
            apply_filter(stmt, message, {"created_at": {"lt": "2025-01-01T00:06:00Z"}}),
        ),
        (
            "metadata",
            "launch",
            apply_filter(stmt, message, {"metadata": {"marked": True}}),
        ),
        ("membership window", "launch", member_stmt),
        (
            "two authors, exclude session",
            "launch",
            apply_filter(
                stmt,
                message,
                {"peer_id": {"in": ["p0", "p1"]}, "NOT": [{"session_id": "s0"}]},
            ),
        ),
        ("unfiltered common", "launch", stmt),
        ("unfiltered rare", "quokka", stmt),
        ("broad date, rare term", "quokka", broad_date),
        ("broad date, common term", "launch", broad_date),
        ("selective session, rare term", "quokka", selective_session),
    ]

    conn = await db.connection()
    captured: list[tuple[str, Any]] = []

    def capture(_conn: Any, _cursor: Any, sql: str, params: Any, *_: Any) -> None:
        captured.append((sql, params))

    print(
        "| Scope | Main p50/p95 (ms) | Candidate p50/p95 (ms) | Queries main → candidate |"
    )
    print("|---|---:|---:|---:|")
    plans: list[tuple[str, bool, list[tuple[str, Any]]]] = []
    for label, query, filtered in cases:
        timings: dict[bool, list[float]] = {False: [], True: []}
        calls: dict[bool, int] = {}
        expected: list[int] | None = None
        for trial in range(TRIALS + 1):
            for after in (False, True) if trial % 2 == 0 else (True, False):
                if trial == 0:
                    captured.clear()
                    event.listen(conn.sync_connection, "before_cursor_execute", capture)
                start = time.perf_counter()
                rows = await matching_messages(
                    db,
                    filtered,
                    "bench",
                    query,
                    use_fts=True,
                    limit=10,
                    has_scope_filter=after and filtered is not stmt,
                )
                elapsed = (time.perf_counter() - start) * 1000
                if trial == 0:
                    event.remove(conn.sync_connection, "before_cursor_execute", capture)
                    calls[after] = len(captured)
                    plans.append(
                        (label, after, captured[:4] if after else captured[:2])
                    )
                else:
                    timings[after].append(elapsed)
                ids = [m.id for m in rows]
                if expected is None:
                    expected = ids
                assert ids == expected, (label, after, ids, expected)

        def latency(samples: list[float]) -> str:
            p95 = sorted(samples)[math.ceil(len(samples) * 0.95) - 1]
            return f"{statistics.median(samples):.2f} / {p95:.2f}"

        print(
            f"| {label} | {latency(timings[False])} | {latency(timings[True])} | {calls[False]} → {calls[True]} |",
            flush=True,
        )

    for label, after, statements in plans:
        print(f"\n{label} ({'after' if after else 'before'}):")
        for sql, params in statements:
            result = await conn.exec_driver_sql(
                "EXPLAIN (ANALYZE, BUFFERS) " + sql, params
            )
            print("\n".join(result.scalars()))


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
            await seed(db)
            await db.execute(text(f"CREATE ROLE {ROLE} NOLOGIN"))
            conn = await db.connection()
            await conn.run_sync(
                apply_tenant_isolation, schema=settings.DB.SCHEMA, app_role=ROLE
            )
            await db.execute(text(f"GRANT USAGE ON SCHEMA public TO {ROLE}"))
            await db.execute(
                text(f"GRANT SELECT ON ALL TABLES IN SCHEMA public TO {ROLE}")
            )
            await db.execute(text(f"SET LOCAL ROLE {ROLE}"))
            await db.execute(
                text("SELECT set_config('app.tenant', :tenant, true)"),
                {"tenant": TENANT},
            )
            token = tenant_context.set(TENANT)
            try:
                await benchmark(db)
            finally:
                tenant_context.reset(token)
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
