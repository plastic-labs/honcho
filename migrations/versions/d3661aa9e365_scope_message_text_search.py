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
the membership windows of a peer whose perspective the search takes, and reads
only live messages, so Postgres plans them with the text match and the
first page is already within them.

The old function stays so the previous release keeps working on this schema;
a later revision drops it. Run with MULTI_TENANT on, ``migrations/env.py``
grants the app role EXECUTE on the new function.
"""

from collections.abc import Sequence

from alembic import op

from migrations.utils import get_schema

revision: str = "d3661aa9e365"
down_revision: str | None = "8c41d7e9a2f6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

schema = get_schema()

# The function as this revision creates it, frozen here rather than read from
# src.models, so a later change to the function changes a later revision only.
MESSAGE_TEXT_MATCHES = "message_text_search_page"
MESSAGE_TEXT_MATCHES_ARGS = (
    "(text, text, text, text, boolean, text[], text[],"
    + " timestamp with time zone, timestamp with time zone,"
    + " text[], timestamp with time zone[], timestamp with time zone[],"
    + " double precision, timestamp with time zone, bigint, integer)"
)


def message_text_matches_ddl(schema: str) -> tuple[str, ...]:
    """The ``message_text_search_page`` this revision creates, as SECURITY DEFINER,
    and the revoke of PUBLIC's EXECUTE on it."""
    name = f'"{schema}".{MESSAGE_TEXT_MATCHES}'
    create = f"""
CREATE OR REPLACE FUNCTION {name}(
    p_tenant text, p_workspace text, p_query text, p_pattern text, p_use_fts boolean,
    p_sessions text[], p_peers text[],
    p_created_from timestamp with time zone, p_created_to timestamp with time zone,
    p_window_sessions text[], p_window_from timestamp with time zone[],
    p_window_to timestamp with time zone[],
    p_after_rank double precision, p_after_created_at timestamp with time zone,
    p_after_id bigint,
    p_limit integer
) RETURNS TABLE (id bigint, created_at timestamp with time zone, rank double precision)
LANGUAGE plpgsql STABLE SECURITY DEFINER
SET search_path = pg_catalog, pg_temp
AS $$
DECLARE
    match text := 'm.content ILIKE $2 ESCAPE ' || quote_literal('\\');
    rank_expr text := '0::double precision';
    scope text := '';
    after text := '';
BEGIN
    IF p_tenant IS NULL OR p_tenant IS DISTINCT FROM current_setting('app.tenant', true)
    THEN
        RETURN;
    END IF;
    IF p_use_fts THEN
        match := 'to_tsvector(''english'', m.content)'
            || ' @@ plainto_tsquery(''english'', $3) OR ' || match;
        rank_expr := 'coalesce(ts_rank(to_tsvector(''english'', m.content),'
            || ' plainto_tsquery(''english'', $3)), 0)::double precision';
    END IF;
    IF p_sessions IS NOT NULL THEN
        scope := scope || ' AND m.session_name = ANY($8)';
    END IF;
    IF p_peers IS NOT NULL THEN
        scope := scope || ' AND m.peer_name = ANY($9)';
    END IF;
    IF p_created_from IS NOT NULL THEN
        scope := scope || ' AND m.created_at >= $10';
    END IF;
    IF p_created_to IS NOT NULL THEN
        scope := scope || ' AND m.created_at <= $11';
    END IF;
    IF p_window_sessions IS NOT NULL THEN
        scope := scope || ' AND EXISTS (SELECT 1 FROM unnest($12, $13, $14)'
            || ' AS w(session_name, joined_at, left_at)'
            || ' WHERE w.session_name = m.session_name'
            || ' AND m.created_at >= w.joined_at'
            || ' AND (w.left_at IS NULL OR m.created_at <= w.left_at))';
    END IF;
    IF p_after_id IS NOT NULL THEN
        after := ' AND (' || rank_expr || ', m.created_at, m.id) < ($4, $5, $6)';
    END IF;
    RETURN QUERY EXECUTE 'SELECT m.id, m.created_at, ' || rank_expr
        || ' FROM "{schema}".messages AS m'
        || ' WHERE m.tenant_id = ' || quote_literal(p_tenant)
        || ' AND m.workspace_name = $1 AND m.deleted_at IS NULL'
        || scope || ' AND (' || match || ')' || after
        || ' ORDER BY 3 DESC, m.created_at DESC, m.id DESC LIMIT $7'
        USING p_workspace, p_pattern, p_query, p_after_rank, p_after_created_at,
            p_after_id, p_limit, p_sessions, p_peers, p_created_from, p_created_to,
            p_window_sessions, p_window_from, p_window_to;
END
$$
"""  # nosec B608
    revoke = f"REVOKE ALL ON FUNCTION {name}{MESSAGE_TEXT_MATCHES_ARGS} FROM PUBLIC"
    return (create, revoke)


def upgrade() -> None:
    for statement in message_text_matches_ddl(schema):
        op.execute(statement)


def downgrade() -> None:
    op.execute(
        f'DROP FUNCTION IF EXISTS "{schema}".{MESSAGE_TEXT_MATCHES}'
        + MESSAGE_TEXT_MATCHES_ARGS
    )
