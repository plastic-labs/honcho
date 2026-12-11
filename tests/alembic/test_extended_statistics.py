"""migrations.utils.ensure_statistics and drop_statistics, through revision c9e2f4a7b1d3.

These run ``command.upgrade`` the way ``src.migrate`` does, with env.py owning
the transaction, so the revision takes the autocommit path: one CREATE
STATISTICS for each object and one ANALYZE for each relation. (test_pipeline.py
runs the same path on plain tables.)
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from importlib import import_module
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError

import migrations.utils as utils
from src.config import settings

REVISION = "c9e2f4a7b1d3"
DOWN_REVISION = "192cbdb1cbc1"
# The revision's own list: table -> [StatisticsSpec].
STATISTICS: dict[str, list[utils.StatisticsSpec]] = import_module(
    "migrations.versions.c9e2f4a7b1d3_extended_statistics_for_tenant_workspace"
).STATISTICS
PARTITIONED_COLUMNS = "id bigint NOT NULL, workspace_name text, peer_name text"

type Definition = tuple[str, set[str], set[str]]


def _expected(spec: utils.StatisticsSpec, relation: str) -> Definition:
    return (
        relation,
        set(spec.columns),
        {utils.STATISTICS_KIND_CODES[kind] for kind in spec.kinds},
    )


def _definitions(alembic_engine: Engine) -> dict[str, Definition]:
    """name -> (relation, columns, kind codes) of each statistics object in the schema."""
    with alembic_engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT s.stxname, c.relname,"
                + " ARRAY(SELECT a.attname FROM unnest(s.stxkeys) AS k(attnum)"
                + " JOIN pg_attribute a"
                + " ON a.attrelid = s.stxrelid AND a.attnum = k.attnum),"
                + " s.stxkind::text[]"
                + " FROM pg_statistic_ext s"
                + " JOIN pg_namespace n ON n.oid = s.stxnamespace"
                + " JOIN pg_class c ON c.oid = s.stxrelid"
                + " WHERE n.nspname = :schema"
            ),
            {"schema": settings.DB.SCHEMA},
        )
        return {row[0]: (row[1], set(row[2]), set(row[3])) for row in rows}


def _oids(alembic_engine: Engine) -> dict[str, int]:
    with alembic_engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT s.stxname, s.oid::bigint FROM pg_statistic_ext s"
                + " JOIN pg_namespace n ON n.oid = s.stxnamespace"
                + " WHERE n.nspname = :schema"
            ),
            {"schema": settings.DB.SCHEMA},
        )
        return {row[0]: row[1] for row in rows}


def _populated(alembic_engine: Engine, name: str) -> bool:
    """True when ANALYZE has built the object's data."""
    with alembic_engine.connect() as conn:
        return bool(
            conn.scalar(
                text(
                    "SELECT count(*) FROM pg_stats_ext"
                    + " WHERE statistics_schemaname = :schema"
                    + " AND statistics_name = :name"
                    + " AND (most_common_vals IS NOT NULL OR dependencies IS NOT NULL)"
                ),
                {"schema": settings.DB.SCHEMA, "name": name},
            )
        )


def _partition(alembic_engine: Engine, table: str) -> None:
    """Replace the table with a hash-partitioned one that holds rows, as the multi-tenant schema has.

    Each tenant has one workspace and each workspace two peers, so the columns
    of the statistics objects depend on each other.
    """
    schema = settings.DB.SCHEMA
    with alembic_engine.begin() as conn:
        conn.execute(text(f'DROP TABLE "{schema}".{table} CASCADE'))
        conn.execute(
            text(
                f'CREATE TABLE "{schema}".{table} (tenant_id text NOT NULL,'
                + f" {PARTITIONED_COLUMNS}, PRIMARY KEY (tenant_id, id))"
                + " PARTITION BY HASH (tenant_id)"
            )
        )
        for remainder in range(2):
            conn.execute(
                text(
                    f'CREATE TABLE "{schema}".{table}_p{remainder}'
                    + f' PARTITION OF "{schema}".{table}'
                    + f" FOR VALUES WITH (MODULUS 2, REMAINDER {remainder})"
                )
            )
        conn.execute(
            text(
                f'INSERT INTO "{schema}".{table}'
                + " (tenant_id, id, workspace_name, peer_name)"
                + " SELECT 't' || (g % 20), g, 'w' || (g % 20), 'p' || (g % 40)"
                + " FROM generate_series(1, 4000) g"
            )
        )


def _record_statements(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record each statement that the helpers send through _execute_short_lock."""
    statements: list[str] = []
    original = utils._execute_short_lock  # pyright: ignore[reportPrivateUsage]

    def recording(sql: str, attempts: int = utils.SHORT_LOCK_ATTEMPTS) -> None:
        statements.append(sql)
        original(sql, attempts)

    monkeypatch.setattr("migrations.utils._execute_short_lock", recording)
    return statements


def test_plain_tables_get_one_object_each(
    alembic_cfg: Config, alembic_engine: Engine
) -> None:
    schema = settings.DB.SCHEMA
    command.upgrade(alembic_cfg, DOWN_REVISION)
    with alembic_engine.begin() as conn:
        conn.execute(
            text(
                f'CREATE STATISTICS "{schema}".st_unrelated (dependencies)'
                + f' ON workspace_name, name FROM "{schema}".sessions'
            )
        )
    unrelated = _definitions(alembic_engine)
    assert set(unrelated) == {"st_unrelated"}

    command.upgrade(alembic_cfg, REVISION)

    assert _definitions(alembic_engine) == unrelated | {
        spec.name: _expected(spec, table)
        for table, specs in STATISTICS.items()
        for spec in specs
    }

    command.downgrade(alembic_cfg, DOWN_REVISION)

    # The downgrade drops the revision's objects and no others.
    assert _definitions(alembic_engine) == unrelated

    command.upgrade(alembic_cfg, REVISION)

    assert len(_definitions(alembic_engine)) == 1 + sum(
        len(specs) for specs in STATISTICS.values()
    )


def test_partitioned_tables_get_one_object_on_each_partition(
    alembic_cfg: Config, alembic_engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    schema = settings.DB.SCHEMA
    partitioned = ("messages", "session_peers")
    command.upgrade(alembic_cfg, DOWN_REVISION)
    for table in partitioned:
        _partition(alembic_engine, table)
    statements = _record_statements(monkeypatch)

    command.upgrade(alembic_cfg, REVISION)

    definitions = _definitions(alembic_engine)
    for table, specs in STATISTICS.items():
        relations = [f"{table}_p0", f"{table}_p1"] if table in partitioned else [table]
        for spec in specs:
            if table in partitioned:
                # None on the parent: the planner reads the statistics of the partition.
                assert spec.name not in definitions
            for relation in relations:
                name = spec.name + relation.removeprefix(table)
                assert definitions[name] == _expected(spec, relation)
                if table in partitioned:
                    # ANALYZE ran on the partition after the object existed.
                    assert _populated(alembic_engine, name)
        for relation in relations:
            # One ANALYZE for each relation, after the CREATE of its objects.
            analyze = f'ANALYZE "{schema}"."{relation}"'
            assert statements.count(analyze) == 1
            creates = [
                index
                for index, sql in enumerate(statements)
                if sql.startswith("CREATE STATISTICS")
                and sql.endswith(f'FROM "{schema}"."{relation}"')
            ]
            assert len(creates) == len(specs)
            assert max(creates) < statements.index(analyze)

    command.downgrade(alembic_cfg, DOWN_REVISION)

    assert _definitions(alembic_engine) == {}


def test_two_objects_on_one_relation_share_one_analyze(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A relation with two specs gets both objects, then one ANALYZE. A second
    run finds the objects, creates none and analyzes again."""
    specs = [
        utils.StatisticsSpec("st_a", ("tenant_id", "workspace_name"), ("mcv",)),
        utils.StatisticsSpec(
            "st_b", ("tenant_id", "workspace_name", "peer_name"), ("dependencies",)
        ),
    ]
    existing: dict[str, tuple[str, str, frozenset[str], frozenset[str]]] = {}
    statements: list[str] = []

    class _Context:
        @contextmanager
        def autocommit_block(self) -> Generator[None]:
            yield

    def relations(_table: str) -> list[str]:
        return ["messages_p0", "messages_p1"]

    def definition(name: str) -> tuple[str, str, frozenset[str], frozenset[str]] | None:
        return existing.get(name)

    def execute(sql: str, attempts: int = utils.SHORT_LOCK_ATTEMPTS) -> None:
        del attempts
        statements.append(sql)
        if sql.startswith("CREATE STATISTICS"):
            name = sql.split('"')[3]
            relation = sql.rsplit('"', 2)[1]
            spec = next(s for s in specs if name.startswith(s.name))
            existing[name] = utils._wanted_statistics(spec, relation)  # pyright: ignore[reportPrivateUsage]

    @contextmanager
    def no_timeout(timeout: str = utils.ANALYZE_TIMEOUT) -> Generator[None]:
        del timeout
        yield

    def not_owned() -> bool:
        return False

    def schema() -> str:
        return "public"

    def context() -> _Context:
        return _Context()

    monkeypatch.setattr("migrations.utils.caller_owns_transaction", not_owned)
    monkeypatch.setattr("migrations.utils.get_schema", schema)
    monkeypatch.setattr("migrations.utils.op.get_context", context)
    monkeypatch.setattr("migrations.utils._statistics_relations", relations)
    monkeypatch.setattr("migrations.utils._statistics_definition", definition)
    monkeypatch.setattr("migrations.utils._execute_short_lock", execute)
    monkeypatch.setattr("migrations.utils.analyze_timeout", no_timeout)

    utils.ensure_statistics("messages", specs)

    assert statements == [
        'CREATE STATISTICS "public"."st_a_p0" (mcv)'
        + ' ON "tenant_id", "workspace_name" FROM "public"."messages_p0"',
        'CREATE STATISTICS "public"."st_b_p0" (dependencies)'
        + ' ON "tenant_id", "workspace_name", "peer_name" FROM "public"."messages_p0"',
        'ANALYZE "public"."messages_p0"',
        'CREATE STATISTICS "public"."st_a_p1" (mcv)'
        + ' ON "tenant_id", "workspace_name" FROM "public"."messages_p1"',
        'CREATE STATISTICS "public"."st_b_p1" (dependencies)'
        + ' ON "tenant_id", "workspace_name", "peer_name" FROM "public"."messages_p1"',
        'ANALYZE "public"."messages_p1"',
    ]

    statements.clear()
    utils.ensure_statistics("messages", specs)

    assert statements == [
        'ANALYZE "public"."messages_p0"',
        'ANALYZE "public"."messages_p1"',
    ]

    statements.clear()
    utils.drop_statistics("messages", specs)

    assert statements == [
        f'DROP STATISTICS "public"."{name}"'
        for name in ("st_a_p0", "st_b_p0", "st_a_p1", "st_b_p1")
    ]


def test_run_that_stopped_part_way_is_finished(
    alembic_cfg: Config, alembic_engine: Engine
) -> None:
    """A stopped run leaves the object of the first partition, with no ANALYZE
    after it, and no object on the second partition. The revision keeps the
    first object, creates the second, and analyzes both partitions."""
    schema = settings.DB.SCHEMA
    (spec,) = STATISTICS["messages"]
    command.upgrade(alembic_cfg, DOWN_REVISION)
    _partition(alembic_engine, "messages")
    with alembic_engine.begin() as conn:
        conn.execute(
            text(
                f'CREATE STATISTICS "{schema}".{spec.name}_p0 ({", ".join(spec.kinds)})'
                + f' ON {", ".join(spec.columns)} FROM "{schema}".messages_p0'
            )
        )
    before = _oids(alembic_engine)
    assert not _populated(alembic_engine, f"{spec.name}_p0")

    command.upgrade(alembic_cfg, REVISION)

    definitions = _definitions(alembic_engine)
    for remainder in range(2):
        leaf = f"{spec.name}_p{remainder}"
        assert definitions[leaf] == _expected(spec, f"messages_p{remainder}")
        assert _populated(alembic_engine, leaf)
    # The object of the stopped run is kept, not made again.
    assert _oids(alembic_engine)[f"{spec.name}_p0"] == before[f"{spec.name}_p0"]


def test_failed_analyze_keeps_the_objects_and_the_run_is_finished(
    alembic_cfg: Config, alembic_engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An ANALYZE that fails stops the revision. The objects that exist stay,
    because each statement is its own transaction. The next run finishes."""
    schema = settings.DB.SCHEMA
    (spec,) = STATISTICS["messages"]
    command.upgrade(alembic_cfg, DOWN_REVISION)
    _partition(alembic_engine, "messages")
    original = utils._execute_short_lock  # pyright: ignore[reportPrivateUsage]

    def failing(sql: str, attempts: int = utils.SHORT_LOCK_ATTEMPTS) -> None:
        if sql == f'ANALYZE "{schema}"."messages_p1"':
            raise RuntimeError("analyze stopped")
        original(sql, attempts)

    with monkeypatch.context() as patch:
        patch.setattr("migrations.utils._execute_short_lock", failing)
        with pytest.raises(RuntimeError, match="analyze stopped"):
            command.upgrade(alembic_cfg, REVISION)

    stopped = _oids(alembic_engine)
    assert {f"{spec.name}_p0", f"{spec.name}_p1"} <= set(stopped)
    assert _populated(alembic_engine, f"{spec.name}_p0")
    assert not _populated(alembic_engine, f"{spec.name}_p1")
    with alembic_engine.connect() as conn:
        version = conn.scalar(
            text(f'SELECT version_num FROM "{schema}".alembic_version')
        )
    assert version == DOWN_REVISION

    command.upgrade(alembic_cfg, REVISION)

    assert _populated(alembic_engine, f"{spec.name}_p1")
    finished = _oids(alembic_engine)
    assert all(finished[name] == oid for name, oid in stopped.items())


def test_object_with_another_definition_is_refused(
    alembic_cfg: Config, alembic_engine: Engine
) -> None:
    """An object that has the revision's name but other columns is not replaced
    and not accepted: the revision raises instead of stamping it."""
    schema = settings.DB.SCHEMA
    (spec,) = STATISTICS["sessions"]
    command.upgrade(alembic_cfg, DOWN_REVISION)
    with alembic_engine.begin() as conn:
        conn.execute(
            text(
                f'CREATE STATISTICS "{schema}".{spec.name}'
                + f' (dependencies) ON workspace_name, name FROM "{schema}".sessions'
            )
        )
    before = _definitions(alembic_engine)[spec.name]

    with pytest.raises(RuntimeError, match="another definition"):
        command.upgrade(alembic_cfg, REVISION)

    assert _definitions(alembic_engine)[spec.name] == before


def test_object_on_a_relation_of_another_schema_is_refused(
    alembic_cfg: Config, alembic_engine: Engine
) -> None:
    """An object with the revision's name can be on a table of another schema.
    The lookup finds it by its own schema, and the definitions differ."""
    schema = settings.DB.SCHEMA
    (spec,) = STATISTICS["sessions"]
    command.upgrade(alembic_cfg, DOWN_REVISION)
    with alembic_engine.begin() as conn:
        conn.execute(text("CREATE SCHEMA IF NOT EXISTS st_other"))
        conn.execute(
            text("CREATE TABLE st_other.sessions (tenant_id text, workspace_name text)")
        )
        conn.execute(
            text(
                f'CREATE STATISTICS "{schema}".{spec.name} ({", ".join(spec.kinds)})'
                + f" ON {', '.join(spec.columns)} FROM st_other.sessions"
            )
        )
    try:
        with pytest.raises(RuntimeError, match="another definition"):
            command.upgrade(alembic_cfg, REVISION)
    finally:
        with alembic_engine.begin() as conn:
            conn.execute(text("DROP SCHEMA st_other CASCADE"))


def test_statistics_names_kinds_and_quoting_are_checked() -> None:
    assert utils._statistics_name("st_x", "messages", "messages") == "st_x"  # pyright: ignore[reportPrivateUsage]
    assert (
        utils._statistics_name("st_x", "messages", "messages_p119")  # pyright: ignore[reportPrivateUsage]
        == "st_x_p119"
    )
    with pytest.raises(ValueError, match="longer than 63 bytes"):
        utils._statistics_name("s" * 60, "messages", "messages_p119")  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(ValueError, match="not valid"):
        utils._wanted_statistics(  # pyright: ignore[reportPrivateUsage]
            utils.StatisticsSpec("st_x", ("tenant_id", "workspace_name"), ("mvc",)),
            "messages",
        )
    assert utils._quote("messages_p0") == '"messages_p0"'  # pyright: ignore[reportPrivateUsage]
    assert utils._quote('st"x') == '"st""x"'  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize("helper", ["ensure_statistics", "drop_statistics"])
def test_caller_owned_transaction_is_refused_before_any_work(
    monkeypatch: pytest.MonkeyPatch, helper: str
) -> None:
    def owned() -> bool:
        return True

    def no_work(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("no statement runs in a caller-owned transaction")

    monkeypatch.setattr("migrations.utils.caller_owns_transaction", owned)
    monkeypatch.setattr("migrations.utils.op.get_bind", no_work)
    monkeypatch.setattr("migrations.utils.op.execute", no_work)

    with pytest.raises(RuntimeError, match="needs env.py to own the transaction"):
        getattr(utils, helper)("messages", STATISTICS["messages"])


def test_analyze_stops_after_the_lock_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lock_timeout on each attempt of an ANALYZE raises after the last attempt."""

    class _Orig(Exception):
        sqlstate: str = "55P03"

    calls: list[str] = []

    def always_locked(sql: str) -> None:
        calls.append(sql)
        raise DBAPIError(sql, None, _Orig())

    def no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr("migrations.utils.op.execute", always_locked)
    monkeypatch.setattr("migrations.utils.time.sleep", no_sleep)

    with pytest.raises(DBAPIError):
        utils._execute_short_lock('ANALYZE "public"."messages_p0"')  # pyright: ignore[reportPrivateUsage]
    assert len(calls) == utils.SHORT_LOCK_ATTEMPTS


@pytest.mark.parametrize(
    "fails,invalidated",
    [(False, False), (True, False), (True, True)],
    ids=["success", "failure", "connection-lost"],
)
def test_analyze_timeout_restores_the_statement_timeout(
    monkeypatch: pytest.MonkeyPatch, fails: bool, invalidated: bool
) -> None:
    """The longer statement_timeout ends with the ANALYZE, also when it fails,
    and the lock_timeout is not changed. A lost connection is not restored."""

    class _Connection:
        def __init__(self) -> None:
            self.invalidated: bool = False
            self.statements: list[tuple[str, Any]] = []

        def scalar(self, statement: Any) -> str:
            self.statements.append((str(statement), None))
            return "5min"

        def execute(self, statement: Any, parameters: Any = None) -> None:
            self.statements.append((str(statement), parameters))

    connection = _Connection()

    def get_bind() -> _Connection:
        return connection

    monkeypatch.setattr("migrations.utils.op.get_bind", get_bind)

    if fails:
        with pytest.raises(RuntimeError, match="boom"), utils.analyze_timeout():
            connection.invalidated = invalidated
            raise RuntimeError("boom")
    else:
        with utils.analyze_timeout():
            pass

    expected: list[tuple[str, Any]] = [
        ("SHOW statement_timeout", None),
        (f"SET statement_timeout = '{utils.ANALYZE_TIMEOUT}'", None),
    ]
    if not invalidated:
        expected.append(
            (
                "SELECT set_config('statement_timeout', :value, false)",
                {"value": "5min"},
            )
        )
    assert connection.statements == expected
    assert not any("lock_timeout" in sql for sql, _ in connection.statements)
