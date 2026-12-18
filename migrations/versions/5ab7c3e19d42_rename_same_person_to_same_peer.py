"""rename the same_person suggestion kind to same_peer

`ingest_suggestions.kind` and `ingest_decisions.kind` say `same_peer` where they
said `same_person`: accepting one maps two accounts to one peer, and Honcho has
no person concept. Stored rows are rewritten, and each table's kind check
allows `same_peer` in place of `same_person`.

Images released before this revision must not run against it. They read only
`same_person`, so their organizer sees no open suggestion and would release held
people that one names as new peers. Stop them before upgrading; to roll back,
stop this image, run `alembic downgrade 10852279f897`, then start the older one.

Two guards cover an older image still running while the upgrade lands:

- A trigger on each table rewrites its `same_person` writes to `same_peer`, so
  they land and the tables hold only the new value; drop it once no such image
  can be deployed.
- The hold timer of every held account an open suggestion names restarts, so an
  older organizer finds none of those people past their hold window and
  releases nobody for one window. This image keeps them held while the
  suggestion is open whatever the timer says.

The trigger, the hold timers and the rewrite commit together, under the
exclusive lock that dropping each check takes: a concurrent write waits for the
commit, then lands as `same_peer` beside no `same_person` twin. The tables are
small (auto workspaces only), so the lock is short. The new checks are added
`NOT VALID` in that transaction and validated afterwards in one of their own.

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


def _present(tables: Sequence[str]) -> list[str]:
    inspector = sa.inspect(op.get_bind())
    return [table for table in tables if table_exists(table, inspector)]


def _rename(tables: Sequence[str], old: str, new: str) -> None:
    """Rewrite `old` rows to `new` and check for `new`, in the current
    transaction; the checks are validated by `_validate`."""
    for table in tables:
        if constraint_exists(table, _check(table), "check", sa.inspect(op.get_bind())):
            op.execute(
                f'ALTER TABLE "{schema}".{table} DROP CONSTRAINT {_check(table)}'
            )
    for table in tables:
        op.execute(
            f"UPDATE \"{schema}\".{table} SET kind = '{new}' WHERE kind = '{old}'"
        )
        op.execute(
            f'ALTER TABLE "{schema}".{table} ADD CONSTRAINT {_check(table)}'
            + f" CHECK (kind IN ('{new}', 'bot', 'noisy_session')) NOT VALID"
        )


def _validate(tables: Sequence[str]) -> None:
    """Validate the checks `_rename` added, after its transaction commits."""
    validates = [
        f'ALTER TABLE "{schema}".{table} VALIDATE CONSTRAINT {_check(table)}'
        for table in tables
    ]
    if caller_owns_transaction():
        # The caller's transaction can't be committed here: validate in it.
        for validate in validates:
            op.execute(validate)
        return
    # In a transaction of its own, validating doesn't block reads or writes.
    with op.get_context().autocommit_block():
        for validate in validates:
            op.execute(validate)


def _restart_named_holds() -> None:
    """Restart the hold timer of every held account an open `same_person`
    suggestion names."""
    if not table_exists("ingest_peer_bindings", sa.inspect(op.get_bind())):
        return
    op.execute(
        f'UPDATE "{schema}".ingest_peer_bindings b SET held_at = now()'
        + " WHERE b.held_at IS NOT NULL AND b.held_at < now() AND EXISTS ("
        + f' SELECT 1 FROM "{schema}".ingest_suggestions s,'
        + " jsonb_array_elements(s.accounts) AS a(account)"
        + f" WHERE s.kind = '{OLD}' AND s.status = 'open'"
        + " AND s.tenant_id = b.tenant_id AND s.workspace_name = b.workspace_name"
        + " AND a.account ->> 'subject' = b.id)"
    )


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
        op.execute(f'DROP TRIGGER IF EXISTS {_trigger(table)} ON "{schema}".{table}')
        op.execute(
            f"CREATE TRIGGER {_trigger(table)} BEFORE INSERT OR UPDATE OF kind"
            + f' ON "{schema}".{table} FOR EACH ROW'
            + f' EXECUTE FUNCTION "{schema}".{FUNCTION}()'
        )
    if "ingest_suggestions" in tables:
        _restart_named_holds()
    _rename(tables, OLD, NEW)
    _validate(tables)


def downgrade() -> None:
    """Store same_person again and drop the trigger.

    Run it with no image of this revision or later running: they write
    `same_peer`, which the restored check refuses.
    """
    tables = _present(TABLES)
    for table in tables:
        op.execute(f'DROP TRIGGER IF EXISTS {_trigger(table)} ON "{schema}".{table}')
    op.execute(f'DROP FUNCTION IF EXISTS "{schema}".{FUNCTION}()')
    if tables:
        _rename(tables, NEW, OLD)
        _validate(tables)
