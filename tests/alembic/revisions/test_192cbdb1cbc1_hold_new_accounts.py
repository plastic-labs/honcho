"""Check the hold columns and the new record states and log actions in the pipeline."""

from typing import Any

from tests.alembic.registry import register_after_upgrade, register_before_upgrade
from tests.alembic.verifier import MigrationVerifier

REVISION = "192cbdb1cbc1"
COLUMNS = {
    "ingest_peer_bindings": {"held_at", "discarded_at"},
    "ingest_records": {"held_message"},
    "workspaces": {"organize_hold_due_at"},
}
CHECKS = {
    ("ingest_records", "ck_ingest_records_derivation_valid"): ("held", "discarded"),
    ("ingest_decisions", "ck_ingest_decisions_action_valid"): (
        "released",
        "discarded",
    ),
}


def _columns(verifier: MigrationVerifier, table: str) -> dict[str, Any]:
    inspector = verifier.get_inspector()
    return {c["name"]: c for c in inspector.get_columns(table, schema=verifier.schema)}


def _check(verifier: MigrationVerifier, table: str, name: str) -> str:
    inspector = verifier.get_inspector()
    [check] = [
        c
        for c in inspector.get_check_constraints(table, schema=verifier.schema)
        if c["name"] == name
    ]
    return str(check["sqltext"])


@register_before_upgrade(REVISION)
def prepare_hold_columns(verifier: MigrationVerifier) -> None:
    """No hold columns, and neither check takes the new values."""
    for table, names in COLUMNS.items():
        assert not names & _columns(verifier, table).keys()
    for (table, name), values in CHECKS.items():
        check = _check(verifier, table, name)
        assert not any(f"'{v}'" in check for v in values)


@register_after_upgrade(REVISION)
def verify_hold_columns(verifier: MigrationVerifier) -> None:
    """The hold columns exist and are nullable; both checks take the new values."""
    for table, names in COLUMNS.items():
        columns = _columns(verifier, table)
        for name in names:
            assert columns[name]["nullable"] is True
    for (table, name), values in CHECKS.items():
        check = _check(verifier, table, name)
        assert all(f"'{v}'" in check for v in values)
