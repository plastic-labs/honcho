"""index the messages of a workspace by time

ix_messages_tenant_workspace_recent serves the workspace outline
(GET /workspaces/{id}/outline). It finds what was recently active from the newest
messages of a workspace, and counts messages, from the index only: session_name and
peer_name are included, and deleted messages aren't in it. Without it, the outline
looks up the last message of every session, peer and scope membership.

The build does not hold a long write lock, on plain or partitioned tables (see
migrations.utils.create_index_online).

Revision ID: 8c41d7e9a2f6
Revises: 5ab7c3e19d42
Create Date: 2026-12-22

"""

from collections.abc import Sequence

from migrations.utils import create_index_online, drop_index_online

# revision identifiers, used by Alembic.
revision: str = "8c41d7e9a2f6"
down_revision: str | None = "5ab7c3e19d42"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

INDEX = "ix_messages_tenant_workspace_recent"
TABLE = "messages"


def upgrade() -> None:
    # The same as in src/models.py
    create_index_online(
        INDEX,
        TABLE,
        "tenant_id, workspace_name, created_at",
        include="session_name, peer_name",
        where="deleted_at IS NULL",
    )


def downgrade() -> None:
    drop_index_online(INDEX, TABLE)
