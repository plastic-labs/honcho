"""rename the same_person suggestion kind to same_peer

`ingest_suggestions.kind` and `ingest_decisions.kind` say `same_peer` where they
said `same_person`: accepting one maps two accounts to one peer, and Honcho has
no person concept. Stored rows are rewritten, and each table's kind check
allows `same_peer` in place of `same_person`.

Images released before this revision still write `same_person`. A trigger on
each table rewrites it to `same_peer` on insert or update, so their writes land
and the tables hold only the new value; drop it once no such image can be
deployed. The checks are added `NOT VALID` and validated in a transaction of
their own, so validating doesn't block writes.

Revision ID: 5ab7c3e19d42
Revises: 10852279f897
Create Date: 2026-12-17
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from migrations.utils import (
    caller_owns_transaction,
    constraint_exists,
    get_schema,
    table_exists,
)

# revision identifiers, used by Alembic.
revision: str = "5ab7c3e19d42"
down_revision: str | None = "10852279f897"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

schema = get_schema()

TABLES = ("ingest_suggestions", "ingest_decisions")
FUNCTION = "ingest_kind_same_peer"
OLD = "same_person"
NEW = "same_peer"


def _check(table: str) -> str:
    return f"ck_{table}_kind_valid"


def _trigger(table: str) -> str:
    return f"{table}_kind_same_peer"


def _replace_checks(tables: Sequence[str], same: str) -> None:
    """Swap each table's kind check for one allowing `same`, then validate."""
    inspector = sa.inspect(op.get_bind())
    for table in tables:
        if constraint_exists(table, _check(table), "check", inspector):
            op.execute(
                f'ALTER TABLE "{schema}".{table} DROP CONSTRAINT {_check(table)}'
            )
        op.execute(
            f'ALTER TABLE "{schema}".{table} ADD CONSTRAINT {_check(table)}'
            + f" CHECK (kind IN ('{same}', 'bot', 'noisy_session')) NOT VALID"
        )
    validates = [
        f'ALTER TABLE "{schema}".{table} VALIDATE CONSTRAINT {_check(table)}'
        for table in tables
    ]
    if caller_owns_transaction():
        # The caller's transaction can't be committed here: validate in it.
        for validate in validates:
            op.execute(validate)
        return
    # Validate in a transaction of its own: in the migration's, the locks that
    # replacing the checks took would be held for the whole scan.
    with op.get_context().autocommit_block():
        for validate in validates:
            op.execute(validate)


def _present(tables: Sequence[str]) -> list[str]:
    inspector = sa.inspect(op.get_bind())
    return [table for table in tables if table_exists(table, inspector)]


def upgrade() -> None:
    """Store same_peer, and rewrite older images' same_person; rerunnable."""
    tables = _present(TABLES)
    if not tables:
        return
    op.execute(
        f'CREATE OR REPLACE FUNCTION "{schema}".{FUNCTION}() RETURNS trigger AS $$'
        + f" BEGIN IF NEW.kind = '{OLD}' THEN NEW.kind := '{NEW}'; END IF;"
        + " RETURN NEW; END $$ LANGUAGE plpgsql"
    )
    for table in tables:
        # First, so an older image's write during the migration is rewritten too.
        op.execute(f'DROP TRIGGER IF EXISTS {_trigger(table)} ON "{schema}".{table}')
        op.execute(
            f"CREATE TRIGGER {_trigger(table)} BEFORE INSERT OR UPDATE OF kind"
            + f' ON "{schema}".{table} FOR EACH ROW'
            + f' EXECUTE FUNCTION "{schema}".{FUNCTION}()'
        )
        if constraint_exists(table, _check(table), "check", sa.inspect(op.get_bind())):
            op.execute(
                f'ALTER TABLE "{schema}".{table} DROP CONSTRAINT {_check(table)}'
            )
        op.execute(
            f"UPDATE \"{schema}\".{table} SET kind = '{NEW}' WHERE kind = '{OLD}'"
        )
    _replace_checks(tables, NEW)


def downgrade() -> None:
    """Store same_person again and drop the trigger."""
    tables = _present(TABLES)
    for table in tables:
        op.execute(f'DROP TRIGGER IF EXISTS {_trigger(table)} ON "{schema}".{table}')
    op.execute(f'DROP FUNCTION IF EXISTS "{schema}".{FUNCTION}()')
    for table in tables:
        if constraint_exists(table, _check(table), "check", sa.inspect(op.get_bind())):
            op.execute(
                f'ALTER TABLE "{schema}".{table} DROP CONSTRAINT {_check(table)}'
            )
        op.execute(
            f"UPDATE \"{schema}\".{table} SET kind = '{OLD}' WHERE kind = '{NEW}'"
        )
    if tables:
        _replace_checks(tables, OLD)
