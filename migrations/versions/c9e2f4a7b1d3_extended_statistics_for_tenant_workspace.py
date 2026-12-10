"""extended statistics for tenant and workspace columns

Postgres estimates the rows of `tenant_id = X AND workspace_name = Y` as the
product of the two selectivities. A workspace is in one tenant, so the product
is much too low. With an estimate of 1 row, the planner picks nested loops and a
full sort where a workspace has thousands of sessions.

This revision adds four extended statistics objects, each (mcv, dependencies):

* messages (tenant_id, workspace_name)
* sessions (tenant_id, workspace_name)
* peers (tenant_id, workspace_name)
* session_peers (tenant_id, workspace_name, peer_name)

A partitioned table gets one object on each partition, because the planner
reads the statistics of the partition that a tenant's read is pruned to. Each
relation is then analyzed one time (see migrations.utils.ensure_statistics).
The statements do not block reads or writes.

Measured on a hash-partitioned test database with synthetic data: 3,001 tenants
in one partition, and one workspace with 500,000 messages in many sessions.

* messages of the workspace: estimate 156,523 -> 505,708 (actual 500,000).
* The date-range message read of crud.get_messages_by_date_range took 380 to
  1,334 ms, with a top-level estimate of 1 row and a sort of each session's
  messages. With these objects the estimate is 20 rows and the read takes 0.4
  to 36 ms on the existing indexes.

A tenant and workspace that are not among the most common values of a partition
can keep a low estimate. In the test database, a tenant with 1,000 messages
kept an estimate of 1 row.

The objects set no statistics target. The effective target is that of the
columns, else default_statistics_target. Check both on a database before this
revision runs there.

Other column groups (session_name and peer_name on messages, the documents and
message_embeddings tables) are not in this revision. Each needs its own
measurement.

Revision ID: c9e2f4a7b1d3
Revises: 192cbdb1cbc1
Create Date: 2026-12-10

"""

from collections.abc import Sequence

from migrations.utils import StatisticsSpec, drop_statistics, ensure_statistics

# revision identifiers, used by Alembic.
revision: str = "c9e2f4a7b1d3"
down_revision: str | None = "192cbdb1cbc1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

KINDS = ("mcv", "dependencies")
STATISTICS: dict[str, list[StatisticsSpec]] = {
    "messages": [
        StatisticsSpec(
            "st_messages_tenant_workspace", ("tenant_id", "workspace_name"), KINDS
        )
    ],
    "sessions": [
        StatisticsSpec(
            "st_sessions_tenant_workspace", ("tenant_id", "workspace_name"), KINDS
        )
    ],
    "peers": [
        StatisticsSpec(
            "st_peers_tenant_workspace", ("tenant_id", "workspace_name"), KINDS
        )
    ],
    "session_peers": [
        StatisticsSpec(
            "st_session_peers_tenant_workspace_peer",
            ("tenant_id", "workspace_name", "peer_name"),
            KINDS,
        )
    ],
}


def upgrade() -> None:
    for table, specs in STATISTICS.items():
        ensure_statistics(table, specs)


def downgrade() -> None:
    for table, specs in STATISTICS.items():
        drop_statistics(table, specs)
