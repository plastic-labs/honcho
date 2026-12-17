"""Revision 5ab7c3e19d42 (rename_same_person_to_same_peer) reverses and reapplies."""

from __future__ import annotations

from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, text

from src.config import settings

REVISION = "5ab7c3e19d42"
DOWN_REVISION = "10852279f897"


def _state(engine: Engine) -> tuple[str, bool]:
    schema = settings.DB.SCHEMA
    with engine.connect() as conn:
        check = conn.execute(
            text(
                "SELECT pg_get_constraintdef(c.oid) FROM pg_constraint c"
                + " JOIN pg_namespace n ON n.oid = c.connamespace"
                + " WHERE c.conname = 'ck_ingest_suggestions_kind_valid'"
                + " AND n.nspname = :schema"
            ),
            {"schema": schema},
        ).scalar_one()
        trigger = conn.execute(
            text(
                "SELECT count(*) FROM pg_trigger"
                + " WHERE tgname = 'ingest_suggestions_kind_same_peer'"
                + " AND NOT tgisinternal"
            )
        ).scalar_one()
    return check, trigger > 0


def test_upgrade_downgrade_upgrade(alembic_cfg: Config, alembic_engine: Engine) -> None:
    command.upgrade(alembic_cfg, REVISION)
    check, trigger = _state(alembic_engine)
    assert "same_peer" in check and "same_person" not in check
    assert trigger

    command.downgrade(alembic_cfg, DOWN_REVISION)
    check, trigger = _state(alembic_engine)
    assert "same_person" in check and "same_peer" not in check
    assert not trigger

    command.upgrade(alembic_cfg, REVISION)
    assert _state(alembic_engine)[1]
