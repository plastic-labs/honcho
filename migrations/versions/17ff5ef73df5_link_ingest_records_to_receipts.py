"""link ingest records to receipts

`ingest_records.receipt_id` names the write receipt of the batch that last
queued the record's message (`write_receipts.id`, same tenant). Like
`queue.receipt_id` it has no foreign key: receipts are deleted after
`DERIVER_RECEIPT_RETENTION_SECONDS` and ingest records are kept, so the id can
outlive its receipt. Adding the nullable column takes no table rewrite. DDL
only: records queued before this revision have no receipt to name.

Revision ID: 17ff5ef73df5
Revises: ed4b1eb79741
Create Date: 2026-12-04
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from migrations.utils import column_exists, get_schema

# revision identifiers, used by Alembic.
revision: str = "17ff5ef73df5"
down_revision: str | None = "ed4b1eb79741"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

schema = get_schema()


def upgrade() -> None:
    """Add ingest_records.receipt_id unless it already exists."""
    if not column_exists("ingest_records", "receipt_id"):
        op.add_column(
            "ingest_records",
            sa.Column("receipt_id", sa.TEXT, nullable=True),
            schema=schema,
        )


def downgrade() -> None:
    if column_exists("ingest_records", "receipt_id"):
        op.drop_column("ingest_records", "receipt_id", schema=schema)
