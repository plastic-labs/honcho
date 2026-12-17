"""Revision 5ab7c3e19d42 (rename_same_person_to_same_peer): reverses, reapplies, and
rewrites rows without holding the table exclusively."""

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


def test_rows_are_rewritten_without_an_exclusive_table_lock(
    alembic_cfg: Config, alembic_engine: Engine
) -> None:
    """While it rewrites a row, the migration doesn't hold the table exclusively.

    A trigger records the table locks the rewriting transaction holds.
    """
    schema = settings.DB.SCHEMA
    command.upgrade(alembic_cfg, DOWN_REVISION)
    with alembic_engine.begin() as conn:
        conn.execute(
            text(
                f"INSERT INTO \"{schema}\".tenants (tenant_id) VALUES ('default')"
                + " ON CONFLICT DO NOTHING"
            )
        )
        conn.execute(
            text(
                f'INSERT INTO "{schema}".ingest_suggestions'
                + " (tenant_id, id, workspace_name, kind, subject_key, accounts,"
                + " evidence, confidence, score, stage, rules_version, status)"
                + " VALUES ('default', 'sug-spied', 'ws-spied', 'same_person',"
                + " 'a|b', '[]', '[]', 'high', 1.0, 'rules', 1, 'open')"
            )
        )
        conn.execute(text(f'CREATE TABLE "{schema}".lock_spy (mode text)'))
        conn.execute(
            text(
                f'CREATE FUNCTION "{schema}".lock_spy() RETURNS trigger AS $$'
                + f' BEGIN INSERT INTO "{schema}".lock_spy SELECT mode FROM pg_locks'
                + " WHERE pid = pg_backend_pid() AND relation = TG_RELID AND granted;"
                + " RETURN NEW; END $$ LANGUAGE plpgsql"
            )
        )
        conn.execute(
            text(
                f'CREATE TRIGGER lock_spy BEFORE UPDATE ON "{schema}".ingest_suggestions'
                + f' FOR EACH ROW EXECUTE FUNCTION "{schema}".lock_spy()'
            )
        )
    try:
        command.upgrade(alembic_cfg, REVISION)
        with alembic_engine.connect() as conn:
            modes = set(
                conn.execute(text(f'SELECT mode FROM "{schema}".lock_spy')).scalars()
            )
            kind = conn.execute(
                text(
                    f'SELECT kind FROM "{schema}".ingest_suggestions'
                    + " WHERE id = 'sug-spied'"
                )
            ).scalar_one()
    finally:
        with alembic_engine.begin() as conn:
            conn.execute(
                text(
                    f'DROP TRIGGER IF EXISTS lock_spy ON "{schema}".ingest_suggestions'
                )
            )
            conn.execute(text(f'DROP FUNCTION IF EXISTS "{schema}".lock_spy()'))
            conn.execute(text(f'DROP TABLE IF EXISTS "{schema}".lock_spy'))
            conn.execute(
                text(
                    f'DELETE FROM "{schema}".ingest_suggestions'
                    + " WHERE id = 'sug-spied'"
                )
            )
    assert kind == "same_peer"
    assert modes, "the rewrite never ran"
    assert "AccessExclusiveLock" not in modes
