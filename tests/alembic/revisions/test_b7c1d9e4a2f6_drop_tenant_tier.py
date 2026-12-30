"""Hooks for revision b7c1d9e4a2f6 (drop_tenant_tier)."""

from sqlalchemy import text

from tests.alembic.registry import register_after_upgrade, register_before_upgrade
from tests.alembic.verifier import MigrationVerifier

EXISTING_TENANT = "t-existing-before-tier-drop"


@register_before_upgrade("b7c1d9e4a2f6")
def prepare_drop_tenant_tier(verifier: MigrationVerifier) -> None:
    verifier.assert_column_exists("tenants", "tier", nullable=False)
    verifier.conn.execute(
        text(
            f'INSERT INTO "{verifier.schema}"."tenants" ("tenant_id", "tier") '
            + "VALUES (:tid, 'shared')"
        ),
        {"tid": EXISTING_TENANT},
    )


@register_after_upgrade("b7c1d9e4a2f6")
def verify_drop_tenant_tier(verifier: MigrationVerifier) -> None:
    verifier.assert_column_exists("tenants", "tier", exists=False)
    kept = verifier.conn.execute(
        text(
            f'SELECT count(*) FROM "{verifier.schema}"."tenants" WHERE tenant_id = :tid'
        ),
        {"tid": EXISTING_TENANT},
    ).scalar_one()
    assert kept == 1, "dropping the column must keep the tenant row"
