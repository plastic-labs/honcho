"""Hooks for revision 10852279f897 (write receipts indexed by workspace and session)."""

from __future__ import annotations

from tests.alembic.registry import register_after_upgrade, register_before_upgrade
from tests.alembic.verifier import MigrationVerifier

INDEX = [("write_receipts", "ix_write_receipts_tenant_workspace_session")]


@register_before_upgrade("10852279f897")
def prepare_write_receipts_session_index(verifier: MigrationVerifier) -> None:
    verifier.assert_indexes_not_exist(INDEX)


@register_after_upgrade("10852279f897")
def verify_write_receipts_session_index(verifier: MigrationVerifier) -> None:
    verifier.assert_indexes_valid(INDEX)
