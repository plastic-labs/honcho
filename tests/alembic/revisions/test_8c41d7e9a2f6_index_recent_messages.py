"""Hooks for revision 8c41d7e9a2f6 (messages indexed by workspace and time)."""

from __future__ import annotations

from tests.alembic.registry import register_after_upgrade, register_before_upgrade
from tests.alembic.verifier import MigrationVerifier

INDEX = [("messages", "ix_messages_tenant_workspace_recent")]


@register_before_upgrade("8c41d7e9a2f6")
def prepare_recent_messages_index(verifier: MigrationVerifier) -> None:
    verifier.assert_indexes_not_exist(INDEX)


@register_after_upgrade("8c41d7e9a2f6")
def verify_recent_messages_index(verifier: MigrationVerifier) -> None:
    verifier.assert_indexes_valid(INDEX)
