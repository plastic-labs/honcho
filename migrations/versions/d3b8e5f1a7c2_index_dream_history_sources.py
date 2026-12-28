"""index the sources of what dreams created

ix_dream_run_changes_created_sources serves the walk that a conclusion delete and
its dry-run preview make from a conclusion to those derived from it. The walk reads
the links Representation History kept of the conclusions dreams created, and asks
for the rows that name one of a few ids as a source. Without the index, each step
read every created row of the workspace.

The build does not hold a long write lock, on plain or partitioned tables (see
migrations.utils.create_index_online).

Revision ID: d3b8e5f1a7c2
Revises: 8c41d7e9a2f6
Create Date: 2026-12-28

"""

from collections.abc import Sequence

from migrations.utils import create_index_online, drop_index_online

# revision identifiers, used by Alembic.
revision: str = "d3b8e5f1a7c2"
down_revision: str | None = "8c41d7e9a2f6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

INDEX = "ix_dream_run_changes_created_sources"
TABLE = "dream_run_changes"


def upgrade() -> None:
    # The same as in src/models.py
    create_index_online(
        INDEX,
        TABLE,
        "source_ids",
        using="gin",
        where="kind = 'created'",
    )


def downgrade() -> None:
    drop_index_online(INDEX, TABLE)
