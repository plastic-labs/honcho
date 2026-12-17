"""Hooks for revision 5ab7c3e19d42 (rename_same_person_to_same_peer)."""

from __future__ import annotations

from sqlalchemy import text

from tests.alembic.registry import register_after_upgrade, register_before_upgrade
from tests.alembic.verifier import MigrationVerifier

WORKSPACE = "ws-same-peer"


def _insert_suggestion(
    verifier: MigrationVerifier, sid: str, subject: str, accounts: str = "[]"
) -> None:
    verifier.conn.execute(
        text(
            f'INSERT INTO "{verifier.schema}".ingest_suggestions'
            + " (tenant_id, id, workspace_name, kind, subject_key, accounts,"
            + " evidence, confidence, score, stage, rules_version, status)"
            + " VALUES ('default', :id, :ws, 'same_person', :subject,"
            + " CAST(:accounts AS jsonb), '[]', 'high', 1.0, 'rules', 1, 'open')"
        ),
        {"id": sid, "ws": WORKSPACE, "subject": subject, "accounts": accounts},
    )


def _insert_held(verifier: MigrationVerifier, binding_id: str) -> None:
    """An account held for review since two days ago."""
    verifier.conn.execute(
        text(
            f'INSERT INTO "{verifier.schema}".ingest_peer_bindings'
            + " (tenant_id, id, workspace_name, source, source_instance, key_kind,"
            + " key_value, peer_name, held_at)"
            + " VALUES ('default', :id, :ws, 'github', 'github.com', 'external_id',"
            + " :id, :id, now() - interval '2 days')"
        ),
        {"id": binding_id, "ws": WORKSPACE},
    )


def _held_minutes_ago(verifier: MigrationVerifier, binding_id: str) -> float:
    return verifier.conn.execute(
        text(
            "SELECT extract(epoch FROM now() - held_at) / 60"
            + f' FROM "{verifier.schema}".ingest_peer_bindings WHERE id = :id'
        ),
        {"id": binding_id},
    ).scalar_one()


def _kinds(verifier: MigrationVerifier, table: str) -> dict[str, str]:
    rows = verifier.conn.execute(
        text(
            f'SELECT id, kind FROM "{verifier.schema}".{table} WHERE workspace_name = :ws'
        ),
        {"ws": WORKSPACE},
    )
    return {row.id: row.kind for row in rows}


@register_before_upgrade("5ab7c3e19d42")
def prepare_rename_same_person_to_same_peer(verifier: MigrationVerifier) -> None:
    """A same-person suggestion and decision, as the organizer wrote them, and
    two accounts held past their window, one of which the suggestion names."""
    verifier.conn.execute(
        text(
            f"INSERT INTO \"{verifier.schema}\".tenants (tenant_id) VALUES ('default')"
            + " ON CONFLICT DO NOTHING"
        )
    )
    _insert_held(verifier, "bind-named")
    _insert_held(verifier, "bind-alone")
    _insert_suggestion(
        verifier, "sug-old", "a|b", '[{"subject": "bind-named"}, {"subject": "x"}]'
    )
    verifier.conn.execute(
        text(
            f'INSERT INTO "{verifier.schema}".ingest_decisions'
            + " (tenant_id, id, workspace_name, kind, action, actor, accounts)"
            + " VALUES ('default', 'dec-old', :ws, 'same_person', 'linked', 'person',"
            + " '[]')"
        ),
        {"ws": WORKSPACE},
    )


@register_after_upgrade("5ab7c3e19d42")
def verify_rename_same_person_to_same_peer(verifier: MigrationVerifier) -> None:
    """Stored rows say same_peer, an older image's same_person write is stored
    as same_peer, and only the named held account's hold timer restarted."""
    assert _kinds(verifier, "ingest_suggestions") == {"sug-old": "same_peer"}
    assert _kinds(verifier, "ingest_decisions") == {"dec-old": "same_peer"}
    actor = verifier.conn.execute(
        text(
            f"SELECT actor FROM \"{verifier.schema}\".ingest_decisions WHERE id = 'dec-old'"
        )
    ).scalar_one()
    assert actor == "person"
    assert _held_minutes_ago(verifier, "bind-named") < 5
    assert _held_minutes_ago(verifier, "bind-alone") > 60 * 24

    _insert_suggestion(verifier, "sug-new", "c|d")
    assert _kinds(verifier, "ingest_suggestions")["sug-new"] == "same_peer"
