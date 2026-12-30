"""Hooks for revision d3661aa9e365 (scope_message_text_search)."""

from __future__ import annotations

from sqlalchemy import text

from tests.alembic.registry import register_after_upgrade, register_before_upgrade
from tests.alembic.verifier import MigrationVerifier

SCOPED = "message_text_search_page"
PAGED = "message_text_matches_page"


def _function(verifier: MigrationVerifier, name: str) -> tuple[bool, bool] | None:
    """(prosecdef, PUBLIC may execute) for the function, or None if absent."""
    row = verifier.conn.execute(
        text(
            "SELECT p.prosecdef, has_function_privilege('public', p.oid, 'EXECUTE')"
            + " FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace"
            + " WHERE n.nspname = :schema AND p.proname = :name"
        ),
        {"schema": verifier.schema, "name": name},
    ).first()
    return None if row is None else (row[0], row[1])


@register_before_upgrade("d3661aa9e365")
def prepare_scope_message_text_search(verifier: MigrationVerifier) -> None:
    assert _function(verifier, SCOPED) is None
    assert _function(verifier, PAGED) == (True, False)


@register_after_upgrade("d3661aa9e365")
def verify_scope_message_text_search(verifier: MigrationVerifier) -> None:
    assert _function(verifier, SCOPED) == (True, False)
    assert _function(verifier, PAGED) == (True, False)

    schema = verifier.schema
    conn = verifier.conn
    conn.execute(text("SELECT set_config('app.tenant', 'default', false)"))
    conn.execute(
        text(
            f'INSERT INTO "{schema}"."workspaces" (tenant_id, id, name)'
            + " VALUES ('default', 'd3661aa9e365d3661aa9e', 'w')"
        )
    )
    conn.execute(
        text(
            f'INSERT INTO "{schema}"."peers" (tenant_id, id, name, workspace_name)'
            + " VALUES ('default', 'd3661aa9e365d3661aa9a', 'p', 'w'),"
            + " ('default', 'd3661aa9e365d3661aa9f', 'q', 'w')"
        )
    )
    conn.execute(
        text(
            f'INSERT INTO "{schema}"."sessions" (tenant_id, id, name, workspace_name)'
            + " VALUES ('default', 'd3661aa9e365d3661aa9b', 's', 'w'),"
            + " ('default', 'd3661aa9e365d3661aa9g', 't', 'w')"
        )
    )
    conn.execute(
        text(
            f'INSERT INTO "{schema}"."messages"'
            + " (tenant_id, id, public_id, workspace_name, session_name, peer_name,"
            + " content, seq_in_session, token_count, created_at, deleted_at)"
            + " VALUES ('default', 1, 'd3661aa9e365d3661aa9c', 'w', 's', 'p',"
            + " 'an old fox', 1, 3, '2026-01-01T00:00:00Z', NULL),"
            + " ('default', 2, 'd3661aa9e365d3661aa9d', 'w', 't', 'q',"
            + " 'a new fox', 1, 3, '2026-02-01T00:00:00Z', NULL),"
            + " ('default', 3, 'd3661aa9e365d3661aa9h', 'w', 's', 'p',"
            + " 'a deleted fox', 2, 3, '2026-03-01T00:00:00Z', now())"
        )
    )

    def page(scope: str) -> list[int]:
        return list(
            conn.execute(
                text(
                    f'SELECT id FROM "{schema}".{SCOPED}'
                    + f"('default', 'w', 'fox', '%fox%', false, {scope},"
                    + " NULL, NULL, NULL, 10)"
                )
            ).scalars()
        )

    no_windows = "NULL, NULL, NULL"
    assert page(f"NULL, NULL, NULL, NULL, {no_windows}") == [2, 1]
    assert page(f"ARRAY['s'], NULL, NULL, NULL, {no_windows}") == [1]
    assert page(f"NULL, ARRAY['q'], NULL, NULL, {no_windows}") == [2]
    assert page(f"NULL, NULL, '2026-01-15T00:00:00Z', NULL, {no_windows}") == [2]
    assert page(f"NULL, NULL, NULL, '2026-01-01T00:00:00Z', {no_windows}") == [1]
    member_since = (
        "ARRAY['s'], ARRAY['2025-12-01T00:00:00Z']::timestamptz[],"
        + " ARRAY[NULL]::timestamptz[]"
    )
    left_before = (
        "ARRAY['s'], ARRAY['2025-12-01T00:00:00Z']::timestamptz[],"
        + " ARRAY['2025-12-31T00:00:00Z']::timestamptz[]"
    )
    assert page(f"NULL, NULL, NULL, NULL, {member_since}") == [1]
    assert page(f"NULL, NULL, NULL, NULL, {left_before}") == []
