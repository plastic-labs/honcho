"""Check ingest_records.receipt_id in the revision pipeline."""

from nanoid import generate as generate_nanoid
from sqlalchemy import text

from tests.alembic.registry import register_after_upgrade, register_before_upgrade
from tests.alembic.verifier import MigrationVerifier

WORKSPACE = "receipt_link_ws"
RECORD = "receipt_link_record"


@register_before_upgrade("17ff5ef73df5")
def prepare_ingest_receipt_link(verifier: MigrationVerifier) -> None:
    """The column is absent, and an existing queued record is kept."""
    verifier.assert_column_exists("ingest_records", "receipt_id", exists=False)
    verifier.conn.execute(
        text(
            f'INSERT INTO "{verifier.schema}".workspaces (id, name, auto_enabled_at)'
            + " VALUES (:id, :ws, now())"
        ),
        {"id": generate_nanoid(), "ws": WORKSPACE},
    )
    verifier.conn.execute(
        text(
            f'INSERT INTO "{verifier.schema}".ingest_records (tenant_id, id,'
            + " workspace_name, source, source_instance, identity_kind, identity,"
            + " session_name, content_sha256, derivation) VALUES ((SELECT tenant_id"
            + f' FROM "{verifier.schema}".workspaces WHERE name = :ws), :id, :ws,'
            + " 'discord', 'g', 'source_id', :id, 'chan', 'hash', 'queued')"
        ),
        {"id": RECORD, "ws": WORKSPACE},
    )


@register_after_upgrade("17ff5ef73df5")
def verify_ingest_receipt_link(verifier: MigrationVerifier) -> None:
    """The column is nullable with no foreign key; existing records name no receipt."""
    verifier.assert_column_exists("ingest_records", "receipt_id", nullable=True)
    receipts = verifier.conn.execute(
        text(
            f'SELECT receipt_id FROM "{verifier.schema}".ingest_records'
            + " WHERE id = :id"
        ),
        {"id": RECORD},
    ).all()
    assert receipts == [(None,)]

    # Receipts are deleted after their retention and ingest records are kept,
    # so the column can name a receipt that is gone.
    inspector = verifier.get_inspector()
    assert not any(
        "receipt_id" in fk["constrained_columns"]
        for fk in inspector.get_foreign_keys("ingest_records", schema=verifier.schema)
    )
