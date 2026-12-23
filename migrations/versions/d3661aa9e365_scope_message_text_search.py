"""narrow message text search by session, author and time inside the search function

Revision ID: d3661aa9e365
Revises: 8c41d7e9a2f6
Create Date: 2026-12-23

``message_text_matches_page`` only knew the tenant and workspace, so it ranked
every matching message in the workspace, and search applied the caller's
filters to each page afterward. A search limited to a few sessions, an author
or a short time window paged through most of the workspace's matches before it
filled, or ran out of time. ``message_text_search_page`` also takes the
session, author and creation-time conditions the caller's filters impose, and
reads only live messages, so Postgres plans them with the text match and the
first page is already within them.

The old function stays so the previous release keeps working on this schema;
a later revision drops it. Run with MULTI_TENANT on, ``migrations/env.py``
grants the app role EXECUTE on the new function.
"""

from collections.abc import Sequence

from alembic import op

from migrations.utils import get_schema
from src.models import (
    MESSAGE_TEXT_MATCHES,
    MESSAGE_TEXT_MATCHES_ARGS,
    message_text_matches_ddl,
)

revision: str = "d3661aa9e365"
down_revision: str | None = "8c41d7e9a2f6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

schema = get_schema()


def upgrade() -> None:
    for statement in message_text_matches_ddl(schema):
        op.execute(statement)


def downgrade() -> None:
    op.execute(
        f'DROP FUNCTION IF EXISTS "{schema}".{MESSAGE_TEXT_MATCHES}'
        + MESSAGE_TEXT_MATCHES_ARGS
    )
