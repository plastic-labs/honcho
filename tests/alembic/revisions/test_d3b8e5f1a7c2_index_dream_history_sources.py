"""Hooks for revision d3b8e5f1a7c2 (the sources of what dreams created, indexed)."""

from __future__ import annotations

from tests.alembic.registry import register_after_upgrade, register_before_upgrade
from tests.alembic.verifier import MigrationVerifier

INDEX = [("dream_run_changes", "ix_dream_run_changes_created_sources")]


@register_before_upgrade("d3b8e5f1a7c2")
def prepare_dream_history_sources_index(verifier: MigrationVerifier) -> None:
    verifier.assert_indexes_not_exist(INDEX)


@register_after_upgrade("d3b8e5f1a7c2")
def verify_dream_history_sources_index(verifier: MigrationVerifier) -> None:
    verifier.assert_indexes_valid(INDEX)
