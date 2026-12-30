"""refresh suggestions on their own

An auto workspace's suggestions are refreshed once ingest has changed its
records and gone quiet:

- `workspaces.organize_pending_since` and `workspaces.organize_changed_at`: when
  the first and the latest change since the last queued refresh came. Nullable
  with no default, so adding them rewrites nothing.
- `ix_workspaces_organize_pending`: a partial index on the workspaces waiting
  for a refresh, for the cross-tenant sweep, built online.

`ingest_decisions.action` takes two more values, `promoted` and `dropped`. The
check is replaced `NOT VALID` and then validated in a transaction of its own, so
validating doesn't block writes. Nothing to backfill.

Revision ID: d39099b26c52
Revises: f56e3a1e49e8
Create Date: 2026-12-03
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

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
revision: str = "d39099b26c52"
down_revision: str | None = "f56e3a1e49e8"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

schema = get_schema()

WORKSPACES = "workspaces"
COLUMNS = ("organize_pending_since", "organize_changed_at")
PENDING_INDEX = "ix_workspaces_organize_pending"
DECISIONS = "ingest_decisions"
ACTION_CHECK = "ck_ingest_decisions_action_valid"
ACTIONS = ("applied", "accepted", "dismissed", "undone", "linked", "unlinked")


def _replace_action_check(actions: Sequence[str]) -> None:
    inspector = sa.inspect(op.get_bind())
    if not table_exists(DECISIONS, inspector):
        return
    if constraint_exists(DECISIONS, ACTION_CHECK, "check", inspector):
        op.execute(f'ALTER TABLE "{schema}".{DECISIONS} DROP CONSTRAINT {ACTION_CHECK}')
    allowed = ", ".join(f"'{action}'" for action in actions)
    op.execute(
        f'ALTER TABLE "{schema}".{DECISIONS} ADD CONSTRAINT {ACTION_CHECK}'
        + f" CHECK (action IN ({allowed})) NOT VALID"
    )
    validate = f'ALTER TABLE "{schema}".{DECISIONS} VALIDATE CONSTRAINT {ACTION_CHECK}'
    if caller_owns_transaction():
        # The caller's transaction can't be committed here: validate in it.
        op.execute(validate)
        return
    # Validate in a transaction of its own: in the migration's, the lock that
    # replacing the check took would be held for the whole scan.
    with op.get_context().autocommit_block():
        op.execute(validate)


def upgrade() -> None:
    """Add the refresh markers, their index, and the two actions; rerunnable."""
    inspector = sa.inspect(op.get_bind())
    for column in COLUMNS:
        if not column_exists(WORKSPACES, column, inspector):
            op.add_column(
                WORKSPACES,
                sa.Column(column, sa.DateTime(timezone=True), nullable=True),
                schema=schema,
            )
    create_index_online(
        PENDING_INDEX,
        WORKSPACES,
        "organize_pending_since",
        where="organize_pending_since IS NOT NULL",
    )
    _replace_action_check((*ACTIONS, "promoted", "dropped"))


def downgrade() -> None:
    """Drop the two actions' log rows, the check's values, the index and markers."""
    inspector = sa.inspect(op.get_bind())
    if table_exists(DECISIONS, inspector):
        op.execute(
            f'DELETE FROM "{schema}".{DECISIONS}'
            + " WHERE action IN ('promoted', 'dropped')"
        )
    _replace_action_check(ACTIONS)
    drop_index_online(PENDING_INDEX, WORKSPACES)
    inspector = sa.inspect(op.get_bind())
    for column in reversed(COLUMNS):
        if column_exists(WORKSPACES, column, inspector):
            op.drop_column(WORKSPACES, column, schema=schema)
