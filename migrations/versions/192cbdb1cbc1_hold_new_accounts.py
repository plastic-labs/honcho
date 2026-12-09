"""ingest: hold records from new accounts for review after the dry run

- `ingest_peer_bindings.held_at` and `discarded_at`: an account whose records
  wait for review, and one whose records are never written.
- `ingest_records.held_message`: a held record's message (content, metadata,
  created_at, token count), kept until it's released; `derivation` may be
  `held` or `discarded`.
- `workspaces.organize_hold_due_at`: when the next held account's hold window
  ends, so a refresh comes due then; with a partial index for the poller.
- The decision log takes `released` and `discarded`.

Each check is replaced `NOT VALID` and then validated in a transaction of its
own, so the lock that replacing it took isn't held for the scan.

Revision ID: 192cbdb1cbc1
Revises: ed4b1eb79741
Create Date: 2026-12-04
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

from migrations.utils import (
    caller_owns_transaction,
    column_exists,
    constraint_exists,
    create_index_online,
    drop_index_online,
    get_schema,
    table_exists,
)

# revision identifiers, used by Alembic.
revision: str = "192cbdb1cbc1"
down_revision: str | None = "ed4b1eb79741"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

schema = get_schema()

BINDINGS = "ingest_peer_bindings"
RECORDS = "ingest_records"
WORKSPACES = "workspaces"
DECISIONS = "ingest_decisions"
HOLD_DUE_INDEX = "ix_workspaces_organize_hold_due"
DERIVATION_CHECK = "ck_ingest_records_derivation_valid"
ACTION_CHECK = "ck_ingest_decisions_action_valid"
DERIVATIONS = ("pending", "queued", "deferred", "deleted")
ACTIONS = (
    "applied",
    "accepted",
    "dismissed",
    "undone",
    "linked",
    "unlinked",
    "promoted",
    "dropped",
)
COLUMNS: tuple[tuple[str, str, sa.types.TypeEngine[object]], ...] = (
    (BINDINGS, "held_at", sa.DateTime(timezone=True)),
    (BINDINGS, "discarded_at", sa.DateTime(timezone=True)),
    (RECORDS, "held_message", JSONB()),
    (WORKSPACES, "organize_hold_due_at", sa.DateTime(timezone=True)),
)


def _replace_check(table: str, name: str, column: str, values: Sequence[str]) -> None:
    inspector = sa.inspect(op.get_bind())
    if not table_exists(table, inspector):
        return
    if constraint_exists(table, name, "check", inspector):
        op.execute(f'ALTER TABLE "{schema}".{table} DROP CONSTRAINT {name}')
    allowed = ", ".join(f"'{value}'" for value in values)
    op.execute(
        f'ALTER TABLE "{schema}".{table} ADD CONSTRAINT {name}'
        + f" CHECK ({column} IN ({allowed})) NOT VALID"
    )
    validate = f'ALTER TABLE "{schema}".{table} VALIDATE CONSTRAINT {name}'
    if caller_owns_transaction():
        # The caller's transaction can't be committed here: validate in it.
        op.execute(validate)
        return
    with op.get_context().autocommit_block():
        op.execute(validate)


def upgrade() -> None:
    """Add the hold columns, their index, the states and the actions; rerunnable."""
    inspector = sa.inspect(op.get_bind())
    for table, column, column_type in COLUMNS:
        if not column_exists(table, column, inspector):
            op.add_column(
                table, sa.Column(column, column_type, nullable=True), schema=schema
            )
    create_index_online(
        HOLD_DUE_INDEX,
        WORKSPACES,
        "organize_hold_due_at",
        where="organize_hold_due_at IS NOT NULL",
    )
    _replace_check(
        RECORDS, DERIVATION_CHECK, "derivation", (*DERIVATIONS, "held", "discarded")
    )
    _replace_check(
        DECISIONS, ACTION_CHECK, "action", (*ACTIONS, "released", "discarded")
    )


def downgrade() -> None:
    """Drop held and discarded records, the two actions' log rows, and the columns.

    Lossy: a held record's message lives only in `held_message`, so downgrading
    with held records present deletes that content for good.
    """
    inspector = sa.inspect(op.get_bind())
    if table_exists(DECISIONS, inspector):
        op.execute(
            f'DELETE FROM "{schema}".{DECISIONS}'
            + " WHERE action IN ('released', 'discarded')"
        )
    _replace_check(DECISIONS, ACTION_CHECK, "action", ACTIONS)
    if table_exists(RECORDS, inspector):
        # Neither has a message: nothing else refers to them.
        op.execute(
            f'DELETE FROM "{schema}".{RECORDS}'
            + " WHERE derivation IN ('held', 'discarded')"
        )
    _replace_check(RECORDS, DERIVATION_CHECK, "derivation", DERIVATIONS)
    drop_index_online(HOLD_DUE_INDEX, WORKSPACES)
    inspector = sa.inspect(op.get_bind())
    for table, column, _ in reversed(COLUMNS):
        if column_exists(table, column, inspector):
            op.drop_column(table, column, schema=schema)
