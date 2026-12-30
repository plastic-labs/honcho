"""a dry run per ingest source

`ingest_derived_sources` records each source instance of an auto workspace whose
dry run has ended on its own: a derive that took only that source's records. The
end of every source's dry run at once stays `workspaces.ingest_derived_at`, so a
workspace whose dry run had ended before this revision reads as every source
having ended it, and nothing is backfilled. Tenant-scoped like the other ingest
tables (tenant_id leads the primary key), minus physical partitioning, with no
foreign key to workspaces: workspace deletion removes its rows explicitly.

Revision ID: b7e2c4a9d1f3
Revises: 8c41d7e9a2f6
Create Date: 2026-12-23
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from migrations.utils import get_schema, table_exists

# revision identifiers, used by Alembic.
revision: str = "b7e2c4a9d1f3"
down_revision: str | None = "8c41d7e9a2f6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

schema = get_schema()

TABLE = "ingest_derived_sources"


def upgrade() -> None:
    """Add ingest_derived_sources; rerunnable."""
    inspector = sa.inspect(op.get_bind())
    if table_exists(TABLE, inspector):
        return
    op.create_table(
        TABLE,
        sa.Column("tenant_id", sa.TEXT, nullable=False),
        sa.Column("id", sa.TEXT, nullable=False),
        sa.Column("workspace_name", sa.TEXT, nullable=False),
        sa.Column("source", sa.TEXT, nullable=False),
        sa.Column("source_instance", sa.TEXT, nullable=False),
        sa.Column(
            "derived_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.PrimaryKeyConstraint("tenant_id", "id"),
        sa.ForeignKeyConstraint(["tenant_id"], [f"{schema}.tenants.tenant_id"]),
        sa.UniqueConstraint(
            "tenant_id",
            "workspace_name",
            "source",
            "source_instance",
            name="uq_ingest_derived_sources_source",
        ),
        schema=schema,
    )


def downgrade() -> None:
    """End every dry run a source had ended on its own, then drop the table.

    Without the table a source's dry run is the workspace's, so a workspace any
    source of which had ended its dry run must read as every source having ended
    it: stored records of those sources may already be in memory.
    """
    inspector = sa.inspect(op.get_bind())
    if not table_exists(TABLE, inspector):
        return
    op.execute(
        sa.text(
            f"""
            UPDATE "{schema}".workspaces w SET ingest_derived_at = d.derived_at
            FROM (
                SELECT tenant_id, workspace_name, min(derived_at) AS derived_at
                FROM "{schema}".{TABLE}
                GROUP BY tenant_id, workspace_name
            ) d
            WHERE w.tenant_id = d.tenant_id AND w.name = d.workspace_name
              AND w.auto_enabled_at IS NOT NULL AND w.ingest_derived_at IS NULL
            """
        )
    )
    op.drop_table(TABLE, schema=schema)
