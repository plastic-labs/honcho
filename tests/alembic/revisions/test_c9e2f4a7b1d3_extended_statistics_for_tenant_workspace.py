"""Hooks for revision c9e2f4a7b1d3 (extended statistics on tenant and workspace columns)."""

from __future__ import annotations

from importlib import import_module

from sqlalchemy import text

from migrations.utils import STATISTICS_KIND_CODES
from tests.alembic.registry import register_after_upgrade, register_before_upgrade
from tests.alembic.verifier import MigrationVerifier

# The revision's own list, so the checks follow it.
STATISTICS = import_module(
    "migrations.versions.c9e2f4a7b1d3_extended_statistics_for_tenant_workspace"
).STATISTICS


def _statistics(
    verifier: MigrationVerifier,
) -> dict[str, tuple[str, set[str], set[str]]]:
    rows = verifier.conn.execute(
        text(
            "SELECT s.stxname, c.relname,"
            + " ARRAY(SELECT a.attname FROM unnest(s.stxkeys) AS k(attnum)"
            + " JOIN pg_attribute a"
            + " ON a.attrelid = s.stxrelid AND a.attnum = k.attnum),"
            + " s.stxkind::text[]"
            + " FROM pg_statistic_ext s"
            + " JOIN pg_namespace n ON n.oid = s.stxnamespace"
            + " JOIN pg_class c ON c.oid = s.stxrelid"
            + " WHERE n.nspname = :schema"
        ),
        {"schema": verifier.schema},
    )
    return {row[0]: (row[1], set(row[2]), set(row[3])) for row in rows}


@register_before_upgrade("c9e2f4a7b1d3")
def prepare_extended_statistics(verifier: MigrationVerifier) -> None:
    assert _statistics(verifier) == {}


@register_after_upgrade("c9e2f4a7b1d3")
def verify_extended_statistics(verifier: MigrationVerifier) -> None:
    assert _statistics(verifier) == {
        spec.name: (
            table,
            set(spec.columns),
            {STATISTICS_KIND_CODES[kind] for kind in spec.kinds},
        )
        for table, specs in STATISTICS.items()
        for spec in specs
    }
