"""index write receipts by workspace and session

ix_write_receipts_tenant_workspace_session serves erasure, which finds the
receipts of a deleted session (tenant, workspace and session id) or of a deleted
workspace (tenant and workspace). The build does not hold a long write lock (see
migrations.utils.create_index_online).

Revision ID: 10852279f897
Revises: 192cbdb1cbc1
Create Date: 2026-12-10

"""

from collections.abc import Sequence

from migrations.utils import create_index_online, drop_index_online

# revision identifiers, used by Alembic.
revision: str = "10852279f897"
down_revision: str | None = "192cbdb1cbc1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

INDEX = "ix_write_receipts_tenant_workspace_session"
TABLE = "write_receipts"


def upgrade() -> None:
    create_index_online(INDEX, TABLE, "tenant_id, workspace_name, session_id")


def downgrade() -> None:
    drop_index_online(INDEX, TABLE)
