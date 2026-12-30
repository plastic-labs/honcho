import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, text

from src.config import settings

REVISION = "c33379c4c4bb"
DOWN_REVISION = "10852279f897"
TABLES = ("workspaces", "peers", "sessions")


@pytest.mark.parametrize("partitioned", [False, True])
def test_message_search_parent_stats(
    alembic_cfg: Config, alembic_engine: Engine, partitioned: bool
) -> None:
    schema = alembic_engine.dialect.identifier_preparer.quote_schema(settings.DB.SCHEMA)
    if partitioned:
        with alembic_engine.begin() as conn:
            for table in TABLES:
                conn.execute(
                    text(
                        f"CREATE TABLE {schema}.{table} (id int) PARTITION BY HASH (id)"
                    )
                )
        command.stamp(alembic_cfg, DOWN_REVISION)
    else:
        command.upgrade(alembic_cfg, DOWN_REVISION)
        with alembic_engine.begin() as conn:
            for table in TABLES:
                conn.execute(
                    text(
                        f"ALTER TABLE {schema}.{table} SET (autovacuum_enabled = false)"
                    )
                )
            conn.execute(
                text(
                    f"ALTER TABLE {schema}.peers SET (autovacuum_analyze_scale_factor = 0.02)"
                )
            )
            conn.execute(
                text(
                    f"INSERT INTO {schema}.workspaces (id, tenant_id, name)"
                    + " VALUES (repeat('w', 21), 'default', 'workspace')"
                )
            )
            for table in ("peers", "sessions"):
                conn.execute(
                    text(
                        f"INSERT INTO {schema}.{table} (id, tenant_id, name, workspace_name)"
                        + " VALUES (repeat('x', 21), 'default', 'name', 'workspace')"
                    )
                )

    def table_stats() -> dict[str, tuple[float, set[str]]]:
        with alembic_engine.connect() as conn:
            rows = conn.execute(
                text(
                    "SELECT relname, reltuples, reloptions FROM pg_catalog.pg_class"
                    + " WHERE oid = ANY(ARRAY["
                    + "to_regclass(:workspaces), to_regclass(:peers), to_regclass(:sessions)])"
                ),
                {table: f"{schema}.{table}" for table in TABLES},
            )
            return {name: (count, set(options or ())) for name, count, options in rows}

    initial_options: dict[str, set[str]] = {
        table: set() if partitioned else {"autovacuum_enabled=false"}
        for table in TABLES
    }
    if not partitioned:
        initial_options["peers"].add("autovacuum_analyze_scale_factor=0.02")
    before = {table: (-1, options) for table, options in initial_options.items()}
    assert table_stats() == before

    command.upgrade(alembic_cfg, REVISION)

    if partitioned:
        assert table_stats() == before
    else:
        assert table_stats() == {
            table: (1, options | {"autovacuum_analyze_threshold=0"})
            for table, options in initial_options.items()
        }

    command.downgrade(alembic_cfg, DOWN_REVISION)

    assert table_stats() == {
        table: (-1 if partitioned else 1, options)
        for table, options in initial_options.items()
    }
