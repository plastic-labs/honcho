"""log ingest decisions

`ingest_decisions` logs every decision about who is who in an auto workspace:
a suggestion the organizer applied, a person accepted, dismissed or undid, and
a link or unlink a person made directly. Tenant-scoped like the other ingest
tables (tenant_id leads the primary key), minus physical partitioning, with no
foreign key to peers or workspaces: workspace deletion removes its rows
explicitly.

`ingest_suggestions.status` takes one more value, `applied`: the organizer acted
on the suggestion and no person has confirmed it yet. The check is added
`NOT VALID` and then validated in a transaction of its own, so validating
doesn't block writes. DDL only: there is nothing to backfill.

Revision ID: f56e3a1e49e8
Revises: 34f66b471abf
Create Date: 2026-12-03
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

from migrations.utils import (
    caller_owns_transaction,
    constraint_exists,
    get_schema,
    index_exists,
    table_exists,
)

# revision identifiers, used by Alembic.
revision: str = "f56e3a1e49e8"
down_revision: str | None = "34f66b471abf"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

schema = get_schema()

SUGGESTIONS = "ingest_suggestions"
STATUS_CHECK = "ck_ingest_suggestions_status_valid"
DECISIONS = "ingest_decisions"
DECISIONS_INDEX = "ix_ingest_decisions_workspace_created"


def _replace_status_check(statuses: Sequence[str]) -> None:
    inspector = sa.inspect(op.get_bind())
    if not table_exists(SUGGESTIONS, inspector):
        return
    if constraint_exists(SUGGESTIONS, STATUS_CHECK, "check", inspector):
        op.execute(
            f'ALTER TABLE "{schema}".{SUGGESTIONS} DROP CONSTRAINT {STATUS_CHECK}'
        )
    allowed = ", ".join(f"'{status}'" for status in statuses)
    op.execute(
        f'ALTER TABLE "{schema}".{SUGGESTIONS} ADD CONSTRAINT {STATUS_CHECK}'
        + f" CHECK (status IN ({allowed})) NOT VALID"
    )
    validate = (
        f'ALTER TABLE "{schema}".{SUGGESTIONS} VALIDATE CONSTRAINT {STATUS_CHECK}'
    )
    if caller_owns_transaction():
        # The caller's transaction can't be committed here: validate in it.
        op.execute(validate)
        return
    # Validate in a transaction of its own: in the migration's, the lock that
    # replacing the check took would be held for the whole scan.
    with op.get_context().autocommit_block():
        op.execute(validate)


def upgrade() -> None:
    """Add ingest_decisions and the `applied` status; rerunnable."""
    inspector = sa.inspect(op.get_bind())
    if not table_exists(DECISIONS, inspector):
        op.create_table(
            DECISIONS,
            sa.Column("tenant_id", sa.TEXT, nullable=False),
            sa.Column("id", sa.TEXT, nullable=False),
            sa.Column("workspace_name", sa.TEXT, nullable=False),
            sa.Column("suggestion_id", sa.TEXT, nullable=True),
            sa.Column("kind", sa.TEXT, nullable=False),
            sa.Column("action", sa.TEXT, nullable=False),
            sa.Column("actor", sa.TEXT, nullable=False),
            sa.Column("peer_name", sa.TEXT, nullable=True),
            sa.Column(
                "merged", JSONB, nullable=False, server_default=sa.text("'[]'::jsonb")
            ),
            sa.Column("accounts", JSONB, nullable=False),
            sa.Column("confidence", sa.TEXT, nullable=True),
            sa.Column("score", sa.Float, nullable=True),
            sa.Column("stage", sa.TEXT, nullable=True),
            sa.Column(
                "evidence", JSONB, nullable=False, server_default=sa.text("'[]'::jsonb")
            ),
            sa.Column(
                "organizer_tokens",
                sa.Integer,
                nullable=False,
                server_default=sa.text("0"),
            ),
            sa.Column(
                "moved_records", sa.Integer, nullable=False, server_default=sa.text("0")
            ),
            sa.Column(
                "moved_bindings",
                JSONB,
                nullable=False,
                server_default=sa.text("'[]'::jsonb"),
            ),
            sa.Column(
                "created_at",
                sa.DateTime(timezone=True),
                nullable=False,
                server_default=sa.func.now(),
            ),
            sa.PrimaryKeyConstraint("tenant_id", "id"),
            sa.ForeignKeyConstraint(["tenant_id"], [f"{schema}.tenants.tenant_id"]),
            sa.CheckConstraint(
                "kind IN ('same_person', 'bot', 'noisy_session')", name="kind_valid"
            ),
            sa.CheckConstraint(
                "action IN ('applied', 'accepted', 'dismissed', 'undone', 'linked',"
                + " 'unlinked')",
                name="action_valid",
            ),
            sa.CheckConstraint("actor IN ('organizer', 'person')", name="actor_valid"),
            schema=schema,
        )
        inspector = sa.inspect(op.get_bind())
    if not index_exists(DECISIONS, DECISIONS_INDEX, inspector):
        # A new, empty table: building the index blocks nothing.
        op.create_index(
            DECISIONS_INDEX,
            DECISIONS,
            ["tenant_id", "workspace_name", "created_at", "id"],
            schema=schema,
        )
    _replace_status_check(("open", "applied", "accepted", "dismissed"))


def downgrade() -> None:
    """Treat applied suggestions as accepted, drop the status, drop the log."""
    inspector = sa.inspect(op.get_bind())
    if table_exists(SUGGESTIONS, inspector):
        op.execute(
            f"UPDATE \"{schema}\".{SUGGESTIONS} SET status = 'accepted'"
            + " WHERE status = 'applied'"
        )
    _replace_status_check(("open", "accepted", "dismissed"))
    if table_exists(DECISIONS, sa.inspect(op.get_bind())):
        op.drop_table(DECISIONS, schema=schema)
