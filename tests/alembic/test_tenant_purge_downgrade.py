"""Revision ed4b1eb79741 (add_tenant_purge) reverses cleanly and reapplies."""

from __future__ import annotations

from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, inspect

from src.config import settings

REVISION = "ed4b1eb79741"
DOWN_REVISION = "d39099b26c52"


def _state(alembic_engine: Engine) -> tuple[set[str], set[str], bool]:
    inspector = inspect(alembic_engine)
    schema = settings.DB.SCHEMA
    columns = {c["name"] for c in inspector.get_columns("tenants", schema=schema)}
    indexes = {i["name"] or "" for i in inspector.get_indexes("tenants", schema=schema)}
    table = inspector.has_table("tenant_purge_namespaces", schema=schema)
    return columns, indexes, table


def test_upgrade_downgrade_upgrade(alembic_cfg: Config, alembic_engine: Engine) -> None:
    command.upgrade(alembic_cfg, REVISION)
    columns, indexes, table = _state(alembic_engine)
    assert {"purge_requested_at", "purge_completed_at"} <= columns
    assert "ix_tenants_purge_requested" in indexes
    assert table

    command.downgrade(alembic_cfg, DOWN_REVISION)
    columns, indexes, table = _state(alembic_engine)
    assert not {"purge_requested_at", "purge_completed_at"} & columns
    assert "ix_tenants_purge_requested" not in indexes
    assert not table

    command.upgrade(alembic_cfg, REVISION)
    assert _state(alembic_engine)[2]
