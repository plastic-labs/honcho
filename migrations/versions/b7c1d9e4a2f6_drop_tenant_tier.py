"""drop tenants.tier

Nothing has read a tenant's tier since the model stopped mapping the column
(fc724875), so this is the contract step. DDL only: there is nothing to backfill.

Revision ID: b7c1d9e4a2f6
Revises: 7dbf160eb7c9
Create Date: 2026-12-01
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from migrations.utils import column_exists, get_schema

# revision identifiers, used by Alembic.
revision: str = "b7c1d9e4a2f6"
down_revision: str | None = "7dbf160eb7c9"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

schema = get_schema()


def upgrade() -> None:
    """Drop tenants.tier, if present."""
    if column_exists("tenants", "tier"):
        op.drop_column("tenants", "tier", schema=schema)


def downgrade() -> None:
    """Restore tenants.tier with its original constant default.

    The dropped values are not restored: every tenant comes back as 'dedicated'.
    """
    if not column_exists("tenants", "tier"):
        op.add_column(
            "tenants",
            sa.Column("tier", sa.TEXT(), server_default="dedicated", nullable=False),
            schema=schema,
        )
