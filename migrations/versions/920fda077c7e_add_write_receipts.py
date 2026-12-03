"""add write receipts

`write_receipts` holds one row per message write that queued background work,
and `write_receipt_entries` one row per thing that work covers: each
(observer, observed) representation and each summary tier, with its outcome.
`queue.receipt_id` names the receipt a queue row's work reports to.

The two tables are tenant-scoped like the other data tables (tenant_id leads the
primary key and every foreign key), minus physical partitioning. They have no
foreign key to sessions or workspaces, like the queue. Adding the nullable
queue column takes no table rewrite. DDL only: writes before this revision
have no receipts.

Revision ID: 920fda077c7e
Revises: b8c2e4f1a9d3
Create Date: 2026-11-30
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from migrations.utils import column_exists, get_schema, table_exists

# revision identifiers, used by Alembic.
revision: str = "920fda077c7e"
down_revision: str | None = "b8c2e4f1a9d3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

schema = get_schema()


def upgrade() -> None:
    """Add the receipt tables and queue.receipt_id, skipping what already exists."""
    connection = op.get_bind()
    inspector = sa.inspect(connection)

    if not column_exists("queue", "receipt_id", inspector):
        op.add_column(
            "queue",
            sa.Column("receipt_id", sa.TEXT, nullable=True),
            schema=schema,
        )

    if not table_exists("write_receipts", inspector):
        op.create_table(
            "write_receipts",
            sa.Column("tenant_id", sa.TEXT, nullable=False),
            sa.Column("id", sa.TEXT, nullable=False),
            sa.Column("workspace_name", sa.TEXT, nullable=False),
            sa.Column("session_id", sa.TEXT, nullable=False),
            sa.Column(
                "created_at",
                sa.DateTime(timezone=True),
                nullable=False,
                server_default=sa.func.now(),
            ),
            sa.PrimaryKeyConstraint("tenant_id", "id"),
            sa.ForeignKeyConstraint(["tenant_id"], [f"{schema}.tenants.tenant_id"]),
            schema=schema,
        )
        op.create_index(
            "ix_write_receipts_created_at",
            "write_receipts",
            ["created_at"],
            schema=schema,
        )

    if not table_exists("write_receipt_entries", inspector):
        op.create_table(
            "write_receipt_entries",
            sa.Column("tenant_id", sa.TEXT, nullable=False),
            sa.Column("id", sa.BigInteger, sa.Identity(), nullable=False),
            sa.Column("receipt_id", sa.TEXT, nullable=False),
            sa.Column("kind", sa.TEXT, nullable=False),
            sa.Column("observer", sa.TEXT, nullable=True),
            sa.Column("observed", sa.TEXT, nullable=True),
            sa.Column("message_id", sa.BigInteger, nullable=False),
            sa.Column(
                "status", sa.TEXT, nullable=False, server_default=sa.text("'pending'")
            ),
            sa.Column("error", sa.TEXT, nullable=True),
            sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("erased_at", sa.DateTime(timezone=True), nullable=True),
            sa.PrimaryKeyConstraint("tenant_id", "id"),
            sa.ForeignKeyConstraint(["tenant_id"], [f"{schema}.tenants.tenant_id"]),
            sa.ForeignKeyConstraint(
                ["receipt_id", "tenant_id"],
                [f"{schema}.write_receipts.id", f"{schema}.write_receipts.tenant_id"],
                ondelete="CASCADE",
                name="fk_write_receipt_entries_receipt_tenant_write_receipts",
            ),
            sa.CheckConstraint(
                "kind IN ('representation', 'summary_short', 'summary_long')",
                name="kind_valid",
            ),
            sa.CheckConstraint(
                "(kind = 'representation') = "
                + "(observer IS NOT NULL AND observed IS NOT NULL)",
                name="representation_has_peers",
            ),
            sa.CheckConstraint(
                "status IN ('pending', 'applied', 'failed', 'cancelled')",
                name="status_valid",
            ),
            schema=schema,
        )
        op.create_index(
            "ix_write_receipt_entries_tenant_receipt",
            "write_receipt_entries",
            ["tenant_id", "receipt_id", "kind"],
            schema=schema,
        )


def downgrade() -> None:
    connection = op.get_bind()
    inspector = sa.inspect(connection)

    if table_exists("write_receipt_entries", inspector):
        op.drop_table("write_receipt_entries", schema=schema)
    if table_exists("write_receipts", inspector):
        op.drop_table("write_receipts", schema=schema)
    if column_exists("queue", "receipt_id", inspector):
        op.drop_column("queue", "receipt_id", schema=schema)
