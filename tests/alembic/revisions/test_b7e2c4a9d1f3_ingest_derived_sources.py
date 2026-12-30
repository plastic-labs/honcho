"""Check the per-source dry run table in the revision pipeline."""

from src import models
from tests.alembic.registry import register_after_upgrade, register_before_upgrade
from tests.alembic.verifier import MigrationVerifier

TABLE = "ingest_derived_sources"


@register_before_upgrade("b7e2c4a9d1f3")
def prepare_ingest_derived_sources(verifier: MigrationVerifier) -> None:
    """No per-source dry run yet."""
    verifier.assert_table_exists(TABLE, exists=False)


@register_after_upgrade("b7e2c4a9d1f3")
def verify_ingest_derived_sources(verifier: MigrationVerifier) -> None:
    """The table matches the model, one row per source instance."""
    verifier.assert_table_exists(TABLE)
    inspector = verifier.get_inspector()
    assert {
        c["name"] for c in inspector.get_columns(TABLE, schema=verifier.schema)
    } == {column.name for column in models.IngestDerivedSource.__table__.columns}
    assert inspector.get_pk_constraint(TABLE, schema=verifier.schema)[
        "constrained_columns"
    ] == ["tenant_id", "id"]
    [unique] = inspector.get_unique_constraints(TABLE, schema=verifier.schema)
    assert unique["column_names"] == [
        "tenant_id",
        "workspace_name",
        "source",
        "source_instance",
    ]
    foreign_keys = inspector.get_foreign_keys(TABLE, schema=verifier.schema)
    assert [fk["referred_table"] for fk in foreign_keys] == ["tenants"]
