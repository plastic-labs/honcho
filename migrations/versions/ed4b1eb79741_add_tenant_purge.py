"""add tenant purge

Revision ID: ed4b1eb79741
Revises: d39099b26c52
Create Date: 2026-12-09

What the tenant registry needs to delete a tenant and everything it owns:

- `tenants.purge_requested_at`: the durable, one-way deletion fence. Once set,
  derivation stays paused and the purge reconciler deletes the tenant's data,
  then its tenants row.
- `ix_tenants_purge_requested`: a partial index on the purging subset, for the
  purge reconciler's scan.
- `tenant_purge_namespaces`: the vector namespaces a purging tenant owns,
  recorded before the rows that name them are deleted.

Expand-only. The column is nullable with no default, so adding them is a
catalog-only change; nothing is backfilled, and an upgraded deployment behaves
as before until a purge is requested. Every step is guarded, so a run that
dies part way completes on the next one.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from migrations.utils import column_exists, get_schema, index_exists, table_exists

# revision identifiers, used by Alembic.
revision: str = "ed4b1eb79741"
down_revision: str | None = "d39099b26c52"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

schema = get_schema()

INDEX_NAME = "ix_tenants_purge_requested"
NAMESPACES = "tenant_purge_namespaces"


def upgrade() -> None:
    if not column_exists("tenants", "purge_requested_at"):
        op.add_column(
            "tenants",
            sa.Column("purge_requested_at", sa.DateTime(timezone=True), nullable=True),
            schema=schema,
        )
    if not index_exists("tenants", INDEX_NAME):
        op.create_index(
            INDEX_NAME,
            "tenants",
            ["tenant_id"],
            schema=schema,
            postgresql_where=sa.text("purge_requested_at IS NOT NULL"),
        )
    if not table_exists(NAMESPACES):
        op.create_table(
            NAMESPACES,
            sa.Column("tenant_id", sa.TEXT, nullable=False),
            sa.Column("namespace", sa.TEXT, nullable=False),
            sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column(
                "created_at",
                sa.DateTime(timezone=True),
                nullable=False,
                server_default=sa.func.now(),
            ),
            sa.PrimaryKeyConstraint("tenant_id", "namespace", name=f"pk_{NAMESPACES}"),
            sa.ForeignKeyConstraint(
                ["tenant_id"],
                [f"{schema}.tenants.tenant_id"],
                name=f"fk_{NAMESPACES}_tenant_id_tenants",
                ondelete="CASCADE",
            ),
            schema=schema,
        )


def downgrade() -> None:
    if table_exists(NAMESPACES):
        op.drop_table(NAMESPACES, schema=schema)
    if index_exists("tenants", INDEX_NAME):
        op.drop_index(INDEX_NAME, table_name="tenants", schema=schema)
    if column_exists("tenants", "purge_requested_at"):
        op.drop_column("tenants", "purge_requested_at", schema=schema)
