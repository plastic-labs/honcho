"""suggest bots and noisy sessions

`ingest_suggestions.kind` takes two more values: `bot`, an account that looks
like a bot its source didn't flag, and `noisy_session`, a session whose records
come mostly from bots. The check is added `NOT VALID` and then validated in a
transaction of its own, so validating doesn't block writes. DDL only: there is
nothing to backfill.

Revision ID: 34f66b471abf
Revises: c4d9e1a7b2f6
Create Date: 2026-11-30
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
revision: str = "34f66b471abf"
down_revision: str | None = "c4d9e1a7b2f6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

schema = get_schema()

TABLE = "ingest_suggestions"
CHECK = "ck_ingest_suggestions_kind_valid"


def _replace_check(kinds: Sequence[str]) -> None:
    inspector = sa.inspect(op.get_bind())
    if not table_exists(TABLE, inspector):
        return
    if constraint_exists(TABLE, CHECK, "check", inspector):
        op.execute(f'ALTER TABLE "{schema}".{TABLE} DROP CONSTRAINT {CHECK}')
    allowed = ", ".join(f"'{kind}'" for kind in kinds)
    op.execute(
        f'ALTER TABLE "{schema}".{TABLE} ADD CONSTRAINT {CHECK}'
        + f" CHECK (kind IN ({allowed})) NOT VALID"
    )
    validate = f'ALTER TABLE "{schema}".{TABLE} VALIDATE CONSTRAINT {CHECK}'
    if caller_owns_transaction():
        # The caller's transaction can't be committed here: validate in it.
        op.execute(validate)
        return
    # Validate in a transaction of its own: in the migration's, the lock that
    # replacing the check took would be held for the whole scan.
    with op.get_context().autocommit_block():
        op.execute(validate)


def upgrade() -> None:
    """Let a suggestion be a bot or a noisy session too; rerunnable."""
    _replace_check(("same_person", "bot", "noisy_session"))


def downgrade() -> None:
    """Delete bot and noisy-session suggestions, then allow only same_person."""
    if table_exists(TABLE, sa.inspect(op.get_bind())):
        op.execute(f"DELETE FROM \"{schema}\".{TABLE} WHERE kind <> 'same_person'")
    _replace_check(("same_person",))
