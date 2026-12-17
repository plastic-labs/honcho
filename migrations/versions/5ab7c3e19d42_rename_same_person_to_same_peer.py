"""rename the same_person suggestion kind to same_peer

`ingest_suggestions.kind` and `ingest_decisions.kind` say `same_peer` where they
said `same_person`: accepting one maps two accounts to one peer, and Honcho has
no person concept. Stored rows are rewritten, and each table's kind check
allows `same_peer` in place of `same_person`.

Images released before this revision still write `same_person`. A trigger on
each table rewrites it to `same_peer` on insert or update, so their writes land
and the tables hold only the new value; drop it once no such image can be
deployed.

Each statement commits on its own. Dropping and adding a check locks its table
exclusively, but only for that statement: the rows are rewritten with row locks
alone, and the new checks are added `NOT VALID` and validated afterwards, which
doesn't block reads or writes.

Revision ID: 5ab7c3e19d42
Revises: 10852279f897
Create Date: 2026-12-17
"""

from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext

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


def _present(tables: Sequence[str]) -> list[str]:
    inspector = sa.inspect(op.get_bind())
    return [table for table in tables if table_exists(table, inspector)]


def _drop_check(table: str) -> None:
    if constraint_exists(table, _check(table), "check", sa.inspect(op.get_bind())):
        op.execute(f'ALTER TABLE "{schema}".{table} DROP CONSTRAINT {_check(table)}')


def _rename(tables: Sequence[str], old: str, new: str) -> None:
    """Drop each kind check, rewrite `old` rows to `new`, then check for `new`.

    A `new` suggestion that shares a subject with an `old` one is dropped first.
    """
    for table in tables:
        _drop_check(table)
    if "ingest_suggestions" in tables:
        # An older image's refresh can land after the trigger exists and before the
        # rewrite: the trigger stores its upsert as `new` ahead of the unique check,
        # so it adds a row beside the `old` one for the same subject, and the
        # rewrite below would then fail on `uq_ingest_suggestions_subject`. Keep the
        # `old` row, which holds any decision, and drop the row the refresh added.
        op.execute(
            f'DELETE FROM "{schema}".ingest_suggestions n'
            + f" WHERE n.kind = '{new}' AND EXISTS (SELECT 1"
            + f' FROM "{schema}".ingest_suggestions o'
            + f" WHERE o.kind = '{old}' AND o.tenant_id = n.tenant_id"
            + " AND o.workspace_name = n.workspace_name"
            + " AND o.subject_key = n.subject_key)"
        )
    for table in tables:
        op.execute(
            f"UPDATE \"{schema}\".{table} SET kind = '{new}' WHERE kind = '{old}'"
        )
    for table in tables:
        op.execute(
            f'ALTER TABLE "{schema}".{table} ADD CONSTRAINT {_check(table)}'
            + f" CHECK (kind IN ('{new}', 'bot', 'noisy_session')) NOT VALID"
        )
    for table in tables:
        op.execute(
            f'ALTER TABLE "{schema}".{table} VALIDATE CONSTRAINT {_check(table)}'
        )


def _one_statement_at_a_time() -> AbstractContextManager[object]:
    """Commit each statement on its own, unless the caller owns the transaction.

    In one transaction, an exclusive lock a check change takes would be held
    while every row is rewritten.
    """
    if caller_owns_transaction():
        return nullcontext()
    return op.get_context().autocommit_block()


def upgrade() -> None:
    """Store same_peer, and rewrite older images' same_person; rerunnable."""
    tables = _present(TABLES)
    if not tables:
        return
    with _one_statement_at_a_time():
        op.execute(
            f'CREATE OR REPLACE FUNCTION "{schema}".{FUNCTION}() RETURNS trigger AS $$'
            + f" BEGIN IF NEW.kind = '{OLD}' THEN NEW.kind := '{NEW}'; END IF;"
            + " RETURN NEW; END $$ LANGUAGE plpgsql"
        )
        for table in tables:
            # First, so an older image's write during the rewrite is rewritten too.
            op.execute(
                f'DROP TRIGGER IF EXISTS {_trigger(table)} ON "{schema}".{table}'
            )
            op.execute(
                f"CREATE TRIGGER {_trigger(table)} BEFORE INSERT OR UPDATE OF kind"
                + f' ON "{schema}".{table} FOR EACH ROW'
                + f' EXECUTE FUNCTION "{schema}".{FUNCTION}()'
            )
        _rename(tables, OLD, NEW)


def downgrade() -> None:
    """Store same_person again and drop the trigger."""
    tables = _present(TABLES)
    with _one_statement_at_a_time():
        for table in tables:
            op.execute(
                f'DROP TRIGGER IF EXISTS {_trigger(table)} ON "{schema}".{table}'
            )
        op.execute(f'DROP FUNCTION IF EXISTS "{schema}".{FUNCTION}()')
        if tables:
            _rename(tables, NEW, OLD)
