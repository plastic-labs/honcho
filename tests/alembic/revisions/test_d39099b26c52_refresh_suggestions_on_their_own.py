"""Check the refresh markers and the two new log actions in the revision pipeline."""

from tests.alembic.registry import register_after_upgrade, register_before_upgrade
from tests.alembic.verifier import MigrationVerifier

WORKSPACES = "workspaces"
COLUMNS = {"organize_pending_since", "organize_changed_at"}
PENDING_INDEX = "ix_workspaces_organize_pending"
DECISIONS = "ingest_decisions"
ACTION_CHECK = "ck_ingest_decisions_action_valid"


def _columns(verifier: MigrationVerifier) -> set[str]:
    inspector = verifier.get_inspector()
    return {
        c["name"] for c in inspector.get_columns(WORKSPACES, schema=verifier.schema)
    }


def _action_check(verifier: MigrationVerifier) -> str:
    inspector = verifier.get_inspector()
    [check] = [
        c
        for c in inspector.get_check_constraints(DECISIONS, schema=verifier.schema)
        if c["name"] == ACTION_CHECK
    ]
    return str(check["sqltext"])


@register_before_upgrade("d39099b26c52")
def prepare_refresh_markers(verifier: MigrationVerifier) -> None:
    """No markers, and the log takes neither new action."""
    assert not COLUMNS & _columns(verifier)
    check = _action_check(verifier)
    assert "'promoted'" not in check and "'dropped'" not in check


@register_after_upgrade("d39099b26c52")
def verify_refresh_markers(verifier: MigrationVerifier) -> None:
    """The markers exist, nullable, with their partial index; the log takes both."""
    inspector = verifier.get_inspector()
    columns = {
        c["name"]: c for c in inspector.get_columns(WORKSPACES, schema=verifier.schema)
    }
    for name in COLUMNS:
        assert columns[name]["nullable"] is True
    [index] = [
        i
        for i in inspector.get_indexes(WORKSPACES, schema=verifier.schema)
        if i["name"] == PENDING_INDEX
    ]
    assert index["column_names"] == ["organize_pending_since"]
    check = _action_check(verifier)
    for action in (
        "applied",
        "accepted",
        "dismissed",
        "undone",
        "linked",
        "unlinked",
        "promoted",
        "dropped",
    ):
        assert f"'{action}'" in check
