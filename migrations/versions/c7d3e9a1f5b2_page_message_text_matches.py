"""page message text matches and revoke PUBLIC execute on the search functions

Revision ID: c7d3e9a1f5b2
Revises: a1e7ce5396d5
Create Date: 2026-10-28

Two fixes to the SECURITY DEFINER function behind message search under RLS:

- ``message_text_matches`` returned every matching message id, unordered, so
  for a common word the caller pulled tens of thousands of ids and sorted them
  to keep ten. ``message_text_matches_page`` returns one ordered page (full-text
  rank, then newest first) after a keyset cursor, and the caller walks pages
  until its own filters have kept enough rows.
- Postgres grants EXECUTE on a new function to PUBLIC. A SECURITY DEFINER
  function reachable by every role lets a role with no SELECT on messages probe
  a tenant's content by binding that tenant itself. Both functions now revoke
  PUBLIC; grant EXECUTE to the app role explicitly (the startup validator checks
  it).

The old function stays so the previous release keeps working on this schema;
a later revision drops it.
"""

from collections.abc import Sequence

from alembic import op

from migrations.utils import get_schema

revision: str = "c7d3e9a1f5b2"
down_revision: str | None = "a1e7ce5396d5"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

schema = get_schema()

MESSAGE_TEXT_MATCHES = "message_text_matches_page"
MESSAGE_TEXT_MATCHES_ARGS = (
    "(text, text, text, text, boolean, double precision,"
    + " timestamp with time zone, bigint, integer)"
)


def message_text_matches_ddl(schema: str) -> tuple[str, ...]:
    """``message_text_matches_page`` as this revision creates it."""
    name = f'"{schema}".{MESSAGE_TEXT_MATCHES}'
    create = f"""
CREATE OR REPLACE FUNCTION {name}(
    p_tenant text, p_workspace text, p_query text, p_pattern text, p_use_fts boolean,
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
    IF p_after_id IS NOT NULL THEN
        after := ' AND (' || rank_expr || ', m.created_at, m.id) < ($4, $5, $6)';
    END IF;
    RETURN QUERY EXECUTE 'SELECT m.id, m.created_at, ' || rank_expr
        || ' FROM "{schema}".messages AS m'
        || ' WHERE m.tenant_id = ' || quote_literal(p_tenant)
        || ' AND m.workspace_name = $1 AND (' || match || ')' || after
        || ' ORDER BY 3 DESC, m.created_at DESC, m.id DESC LIMIT $7'
        USING p_workspace, p_pattern, p_query, p_after_rank, p_after_created_at,
            p_after_id, p_limit;
END
$$
"""  # nosec B608
    revoke = f"REVOKE ALL ON FUNCTION {name}{MESSAGE_TEXT_MATCHES_ARGS} FROM PUBLIC"
    return (create, revoke)


LEGACY = f'"{schema}".message_text_matches(text, text, text, text, boolean)'


def upgrade() -> None:
    for statement in message_text_matches_ddl(schema):
        op.execute(statement)
    op.execute(f"REVOKE ALL ON FUNCTION {LEGACY} FROM PUBLIC")


def downgrade() -> None:
    op.execute(
        f'DROP FUNCTION IF EXISTS "{schema}".{MESSAGE_TEXT_MATCHES}'
        + MESSAGE_TEXT_MATCHES_ARGS
    )
    op.execute(f"GRANT EXECUTE ON FUNCTION {LEGACY} TO PUBLIC")
