"""Revision b7e2c4a9d1f3 (ingest_derived_sources) reverses and reapplies.

Reversed, a source's ended dry run becomes the workspace's: without the table a
source's dry run is the workspace's, and that source's records may be in memory.
"""

from __future__ import annotations

from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, inspect, text

from src.config import settings

REVISION = "b7e2c4a9d1f3"
DOWN_REVISION = "8c41d7e9a2f6"


def _derived_at(engine: Engine, name: str) -> object:
    schema = settings.DB.SCHEMA
    with engine.connect() as conn:
        return conn.execute(
            text(
                f'SELECT ingest_derived_at FROM "{schema}".workspaces WHERE name = :n'
            ),
            {"n": name},
        ).scalar_one()


def test_upgrade_downgrade_upgrade(alembic_cfg: Config, alembic_engine: Engine) -> None:
    schema = settings.DB.SCHEMA
    command.upgrade(alembic_cfg, REVISION)
    assert inspect(alembic_engine).has_table("ingest_derived_sources", schema=schema)
    with alembic_engine.begin() as conn:
        conn.execute(
            text(
                f"INSERT INTO \"{schema}\".tenants (tenant_id) VALUES ('default')"
                + " ON CONFLICT DO NOTHING"
            )
        )
        for ws in ("one-source-derived", "untouched"):
            conn.execute(
                text(
                    f'INSERT INTO "{schema}".workspaces (tenant_id, id, name,'
                    + " auto_enabled_at) VALUES ('default', :id, :name, now())"
                ),
                {"id": ws[:10].ljust(21, "x"), "name": ws},
            )
        conn.execute(
            text(
                f'INSERT INTO "{schema}".ingest_derived_sources (tenant_id, id,'
                + " workspace_name, source, source_instance) VALUES ('default',"
                + " 'd1', 'one-source-derived', 'linear', 'acme')"
            )
        )

    command.downgrade(alembic_cfg, DOWN_REVISION)
    assert not inspect(alembic_engine).has_table(
        "ingest_derived_sources", schema=schema
    )
    assert _derived_at(alembic_engine, "one-source-derived") is not None
    assert _derived_at(alembic_engine, "untouched") is None

    command.upgrade(alembic_cfg, REVISION)
    assert inspect(alembic_engine).has_table("ingest_derived_sources", schema=schema)
