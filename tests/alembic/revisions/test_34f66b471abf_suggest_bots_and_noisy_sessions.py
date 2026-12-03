"""Check that suggestion kinds widen to bots and noisy sessions in the revision pipeline."""

from src import models
from tests.alembic.registry import register_after_upgrade, register_before_upgrade
from tests.alembic.verifier import MigrationVerifier

TABLE = "ingest_suggestions"
CHECK = "ck_ingest_suggestions_kind_valid"


def _kind_check(verifier: MigrationVerifier) -> str:
    inspector = verifier.get_inspector()
    [check] = [
        c
        for c in inspector.get_check_constraints(TABLE, schema=verifier.schema)
        if c["name"] == CHECK
    ]
    return str(check["sqltext"])


@register_before_upgrade("34f66b471abf")
def prepare_suggestion_kinds(verifier: MigrationVerifier) -> None:
    """Only same_person is allowed."""
    check = _kind_check(verifier)
    assert "same_person" in check
    assert "noisy_session" not in check


@register_after_upgrade("34f66b471abf")
def verify_suggestion_kinds(verifier: MigrationVerifier) -> None:
    """Every kind the model allows is allowed, and the columns are unchanged."""
    check = _kind_check(verifier)
    for kind in ("same_person", "bot", "noisy_session"):
        assert f"'{kind}'" in check
    inspector = verifier.get_inspector()
    assert {
        c["name"] for c in inspector.get_columns(TABLE, schema=verifier.schema)
    } == {column.name for column in models.IngestSuggestion.__table__.columns}
