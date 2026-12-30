"""Drain legacy JSONB source linkage into the document_sources table.

Before document_sources existed, a derived document's parents lived in one of
three JSONB locations on ``documents``: the ``source_ids`` column, or the
``internal_metadata`` keys ``source_ids`` / ``premise_ids``. This sweep copies
each row's linkage into the edge table and clears the JSONB so the row is not
revisited. It runs off the deriver queue in bounded batches, so a large tenant
never blocks the api pod's migration step, and the ORM fallback in
``Document.source_ids`` keeps undrained rows readable in the meantime.

Every batch is a single server-side statement; no row content is loaded into
Python. A partial index over the pending predicate keeps both the enqueue
check and each batch proportional to the rows still pending rather than the
table, so the check is free once the drain completes. The follow-up migration
drops the column, the index, and this task.
"""

from typing import Any, cast

from sqlalchemy import CursorResult, text
from sqlalchemy.ext.asyncio import AsyncSession

from src.config import settings
from src.db import Base

BACKFILL_BATCH_SIZE = 500

# Any legacy location still populated. Also matches rows whose column holds a
# non-array JSON value, which the drain clears without emitting edges. Must
# stay textually identical to the ix_documents_legacy_sources_pending
# predicate so the planner can use that partial index.
_PENDING_PREDICATE = """
    source_ids IS NOT NULL
    OR internal_metadata ?| ARRAY['source_ids', 'premise_ids']
"""


def _qualified(table: str) -> str:
    schema = Base.metadata.schema
    return f'"{schema}"."{table}"' if schema else f'"{table}"'


def _drain_batch_sql() -> str:
    documents = _qualified("documents")
    document_sources = _qualified("document_sources")
    # Locking the batch in (tenant_id, id) order first (SKIP LOCKED, so never
    # waiting) keeps the UPDATE from cycling with id-ordered document writers.
    # Every join and the INSERT carry tenant_id: documents' key is
    # (tenant_id, id) and document_sources partitions on tenant_id.
    # Interpolates only the schema-qualified table names and a constant
    # predicate; batch_size is a bound parameter.
    # region ai
    # A tenant being deleted is skipped: its documents are being purged, and
    # copying their edges would only add rows the purge must delete again.
    # Parenthesised so the pending predicate still implies the partial index's.
    # Flag-off nothing is deleted this way, so single-tenant SQL is unchanged.
    # endregion
    tenants = _qualified("tenants")
    not_deleting = (
        f"""AND NOT EXISTS (
                SELECT 1 FROM {tenants} t
                WHERE t.tenant_id = {documents}.tenant_id
                  AND t.purge_requested_at IS NOT NULL
            )"""
        if settings.MULTI_TENANT
        else ""
    )
    return f"""
        WITH batch AS (
            SELECT tenant_id, id
            FROM {documents}
            WHERE ({_PENDING_PREDICATE}) {not_deleting}
            ORDER BY tenant_id, id
            LIMIT :batch_size
            FOR UPDATE SKIP LOCKED
        ),
        copied AS (
            INSERT INTO {document_sources}
                (tenant_id, derived_id, source_id, position, workspace_name)
            SELECT DISTINCT ON (d.tenant_id, d.id, s.value)
                d.tenant_id, d.id, s.value, s.ord - 1, d.workspace_name
            FROM {documents} d
            JOIN batch b ON b.tenant_id = d.tenant_id AND b.id = d.id
            CROSS JOIN LATERAL jsonb_array_elements_text(
                CASE
                    WHEN jsonb_typeof(d.source_ids) = 'array'
                        THEN d.source_ids
                    WHEN jsonb_typeof(d.internal_metadata->'source_ids') = 'array'
                        THEN d.internal_metadata->'source_ids'
                    WHEN jsonb_typeof(d.internal_metadata->'premise_ids') = 'array'
                        THEN d.internal_metadata->'premise_ids'
                    ELSE '[]'::jsonb
                END
            ) WITH ORDINALITY AS s(value, ord)
            WHERE s.value ~ '^[A-Za-z0-9_-]{{21}}$'
            ORDER BY d.tenant_id, d.id, s.value, s.ord
            ON CONFLICT DO NOTHING
        )
        UPDATE {documents} d
        SET source_ids = NULL,
            internal_metadata = d.internal_metadata - 'source_ids' - 'premise_ids'
        FROM batch b
        WHERE d.tenant_id = b.tenant_id AND d.id = b.id
    """  # nosec B608


async def has_pending_document_sources(db: AsyncSession) -> bool:
    """Whether any document still carries legacy JSONB linkage."""
    row = await db.execute(
        text(
            f"SELECT 1 FROM {_qualified('documents')} WHERE {_PENDING_PREDICATE} LIMIT 1"  # nosec B608
        )
    )
    return row.first() is not None


# ai: the gauge only needs "how much is left, roughly": past this it reads as the cap, so the count stays bounded on a database that arrives with millions of undrained rows
PENDING_COUNT_CAP = 100_000


async def count_pending_document_sources(
    db: AsyncSession, cap: int = PENDING_COUNT_CAP
) -> int:
    """Number of documents still carrying legacy JSONB linkage, up to ``cap``."""
    count = await db.scalar(
        text(
            f"SELECT count(*) FROM (SELECT 1 FROM {_qualified('documents')}"  # nosec B608
            + f" WHERE {_PENDING_PREDICATE} LIMIT :cap) pending"
        ),
        {"cap": cap},
    )
    return count or 0


async def drain_document_sources_batch(
    db: AsyncSession, batch_size: int = BACKFILL_BATCH_SIZE
) -> int:
    """Drain one id-ordered batch. Returns the number of documents cleared."""
    result = cast(
        CursorResult[Any],
        await db.execute(text(_drain_batch_sql()), {"batch_size": batch_size}),
    )
    return result.rowcount
