"""Check the ingest decision log and the applied status in the revision pipeline."""

from src import models
from tests.alembic.registry import register_after_upgrade, register_before_upgrade
from tests.alembic.verifier import MigrationVerifier

SUGGESTIONS = "ingest_suggestions"
STATUS_CHECK = "ck_ingest_suggestions_status_valid"
DECISIONS = "ingest_decisions"


def _status_check(verifier: MigrationVerifier) -> str:
    inspector = verifier.get_inspector()
    [check] = [
        c
        for c in inspector.get_check_constraints(SUGGESTIONS, schema=verifier.schema)
        if c["name"] == STATUS_CHECK
    ]
    return str(check["sqltext"])


@register_before_upgrade("f56e3a1e49e8")
def prepare_ingest_decisions(verifier: MigrationVerifier) -> None:
    """No log, and no applied status."""
    verifier.assert_table_exists(DECISIONS, exists=False)
    assert "applied" not in _status_check(verifier)


@register_after_upgrade("f56e3a1e49e8")
def verify_ingest_decisions(verifier: MigrationVerifier) -> None:
    """The log matches the model; a suggestion can be applied."""
    for status in ("open", "applied", "accepted", "dismissed"):
        assert f"'{status}'" in _status_check(verifier)
    verifier.assert_table_exists(DECISIONS)
    inspector = verifier.get_inspector()
    assert {
        c["name"] for c in inspector.get_columns(DECISIONS, schema=verifier.schema)
    } == {column.name for column in models.IngestDecision.__table__.columns}
    assert inspector.get_pk_constraint(DECISIONS, schema=verifier.schema)[
        "constrained_columns"
    ] == ["tenant_id", "id"]
    assert {
        i["name"] for i in inspector.get_indexes(DECISIONS, schema=verifier.schema)
    } == {"ix_ingest_decisions_workspace_created"}
    foreign_keys = inspector.get_foreign_keys(DECISIONS, schema=verifier.schema)
    assert [fk["referred_table"] for fk in foreign_keys] == ["tenants"]
