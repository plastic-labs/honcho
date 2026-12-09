"""Hooks for revision ed4b1eb79741 (add_tenant_purge)."""

from __future__ import annotations

from sqlalchemy import text

from tests.alembic.registry import register_after_upgrade, register_before_upgrade
from tests.alembic.verifier import MigrationVerifier

INDEX_NAME = "ix_tenants_purge_requested"
NAMESPACES = "tenant_purge_namespaces"
# Seeded before the upgrade: an existing tenant must come out with no purge
# requested, or the upgrade itself would fence a live tenant.
EXISTING_TENANT = "t-existing-before-purge"


@register_before_upgrade("ed4b1eb79741")
def prepare_add_tenant_purge(verifier: MigrationVerifier) -> None:
    verifier.assert_column_exists("tenants", "purge_requested_at", exists=False)
    verifier.assert_column_exists("tenants", "purge_completed_at", exists=False)
    verifier.assert_table_exists(NAMESPACES, exists=False)
    verifier.conn.execute(
        text(f'INSERT INTO "{verifier.schema}"."tenants" ("tenant_id") VALUES (:tid)'),
        {"tid": EXISTING_TENANT},
    )


@register_after_upgrade("ed4b1eb79741")
def verify_add_tenant_purge(verifier: MigrationVerifier) -> None:
    verifier.assert_column_exists("tenants", "purge_requested_at", nullable=True)
    verifier.assert_column_exists("tenants", "purge_completed_at", nullable=True)
    verifier.assert_indexes_exist([("tenants", INDEX_NAME)])
    verifier.assert_table_exists(NAMESPACES)

    requested, completed = verifier.conn.execute(
        text(
            'SELECT "purge_requested_at", "purge_completed_at" '
            + f'FROM "{verifier.schema}"."tenants" WHERE tenant_id = :tid'
        ),
        {"tid": EXISTING_TENANT},
    ).one()
    assert requested is None and completed is None, (
        "an existing tenant must not come out of the upgrade purging"
    )

    # The namespace records are the purge's own bookkeeping and go with the
    # tenant row, so they never hold up the final delete.
    verifier.conn.execute(
        text(
            f'INSERT INTO "{verifier.schema}"."{NAMESPACES}" ("tenant_id", "namespace") '
            + "VALUES (:tid, 'ns-1')"
        ),
        {"tid": EXISTING_TENANT},
    )
    verifier.conn.execute(
        text(f'DELETE FROM "{verifier.schema}"."tenants" WHERE tenant_id = :tid'),
        {"tid": EXISTING_TENANT},
    )
    remaining = verifier.conn.execute(
        text(
            f'SELECT count(*) FROM "{verifier.schema}"."{NAMESPACES}" '
            + "WHERE tenant_id = :tid"
        ),
        {"tid": EXISTING_TENANT},
    ).scalar_one()
    assert remaining == 0
