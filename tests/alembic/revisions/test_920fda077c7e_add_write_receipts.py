"""Check the write receipt tables and queue.receipt_id in the revision pipeline."""

from sqlalchemy import text

from src import models
from tests.alembic.registry import register_after_upgrade, register_before_upgrade
from tests.alembic.verifier import MigrationVerifier

TABLES = {
    "write_receipts": (models.WriteReceipt, ["ix_write_receipts_created_at"]),
    "write_receipt_entries": (
        models.WriteReceiptEntry,
        ["ix_write_receipt_entries_tenant_receipt"],
    ),
}


def seed_queue_row(verifier: MigrationVerifier) -> None:
    """Insert a queue row through the columns the queue has before this revision."""
    verifier.conn.execute(
        text(
            f'INSERT INTO "{verifier.schema}".queue'
            + " (work_unit_key, task_type, payload, workspace_name)"
            + " VALUES ('summary:ws:s', 'summary', '{}', 'ws')"
        )
    )


@register_before_upgrade("920fda077c7e")
def prepare_write_receipts(verifier: MigrationVerifier) -> None:
    """The tables and the column are absent, and an existing queue row is kept."""
    for table in TABLES:
        verifier.assert_table_exists(table, exists=False)
    verifier.assert_column_exists("queue", "receipt_id", exists=False)
    seed_queue_row(verifier)


@register_after_upgrade("920fda077c7e")
def verify_write_receipts(verifier: MigrationVerifier) -> None:
    """Tables, keys and indexes match the models; existing queue rows have no receipt."""
    verifier.assert_column_exists("queue", "receipt_id", nullable=True)
    receipts = verifier.conn.execute(
        text(
            f'SELECT receipt_id FROM "{verifier.schema}".queue'
            + " WHERE work_unit_key = 'summary:ws:s'"
        )
    ).all()
    assert receipts == [(None,)]

    inspector = verifier.get_inspector()
    for table, (model, index_names) in TABLES.items():
        verifier.assert_table_exists(table)
        assert {
            c["name"] for c in inspector.get_columns(table, schema=verifier.schema)
        } == {column.name for column in model.__table__.columns}
        assert inspector.get_pk_constraint(table, schema=verifier.schema)[
            "constrained_columns"
        ] == ["tenant_id", "id"]
        verifier.assert_indexes_valid([(table, name) for name in index_names])

    # No foreign key to sessions or workspaces (src/models.py): the receipt is
    # inserted in the message write, and deletion locks those rows first.
    referred = {
        table: sorted(
            fk["referred_table"]
            for fk in inspector.get_foreign_keys(table, schema=verifier.schema)
        )
        for table in TABLES
    }
    assert referred == {
        "write_receipts": ["tenants"],
        "write_receipt_entries": ["tenants", "write_receipts"],
    }
