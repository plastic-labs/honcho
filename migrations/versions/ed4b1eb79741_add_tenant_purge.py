"""add tenant purge

Revision ID: ed4b1eb79741
Revises: d39099b26c52
Create Date: 2026-12-09

What the tenant registry needs to purge a tenant's data:

- `tenants.purge_requested_at`: the durable, one-way purge fence. Once set,
  derivation stays paused, the purge reconciler deletes the tenant's data, and
  the final tenant delete waits for it.
- `tenants.purge_completed_at`: set by the reconciler after its last step, so
  "done" covers vectors and cache, which no row count shows.
- `ix_tenants_purge_requested`: a partial index on the purging subset, for the
  purge reconciler's scan.
- `tenant_purge_namespaces`: the vector namespaces a purging tenant owns,
  recorded before the rows that name them are deleted.

Expand-only. Both columns are nullable with no default, so adding them is a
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
    for column in ("purge_requested_at", "purge_completed_at"):
        if not column_exists("tenants", column):
            op.add_column(
                "tenants",
                sa.Column(column, sa.DateTime(timezone=True), nullable=True),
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
    for column in ("purge_completed_at", "purge_requested_at"):
        if column_exists("tenants", column):
            op.drop_column("tenants", column, schema=schema)
