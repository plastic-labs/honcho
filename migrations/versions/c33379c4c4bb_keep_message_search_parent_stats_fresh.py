"""Keep statistics fresh for the parent tables checked by message search.

Revision ID: c33379c4c4bb
Revises: 10852279f897
"""

from collections.abc import Sequence

from alembic import op

revision: str = "c33379c4c4bb"
down_revision: str | None = "10852279f897"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

PARENT_TABLES = ("workspaces", "peers", "sessions")


def _on_heap_table(table: str, statements: str) -> None:
    # PostgreSQL does not accept autovacuum reloptions on partitioned roots.
    op.execute(
        f"""
        DO $$
        BEGIN
            IF (SELECT relkind FROM pg_catalog.pg_class
                WHERE oid = '{table}'::regclass) = 'r' THEN
                {statements}
            END IF;
        END
        $$;
        """
    )


def upgrade() -> None:
    for table in PARENT_TABLES:
        # Analyze after the first change on an empty table, then after 10% churn.
        _on_heap_table(
            table,
            f"ALTER TABLE {table} SET (autovacuum_analyze_threshold = 0,"
            " autovacuum_analyze_scale_factor = 0.1);"
            f" ANALYZE {table};",
        )


def downgrade() -> None:
    for table in PARENT_TABLES:
        _on_heap_table(
            table,
            f"ALTER TABLE {table} RESET (autovacuum_analyze_threshold,"
            " autovacuum_analyze_scale_factor);",
        )
