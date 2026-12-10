"""The tenant purge: deletes everything a tenant owns once its deletion is
requested (``DELETE /v3/tenants/{id}``), in short batches, then the tenant row.

Progress is the data itself, as with backfills: there is no cursor or state
table. Each cycle walks every table holding the tenant's data in delete order
and removes what it finds, so a crashed or timed-out cycle simply resumes on the
next one. Once the settle window has passed it deletes the tenant's vector
namespaces and cache, and ``crud.tenant.finish_tenant_deletion`` removes the
tenant row if nothing is left; the tenant then reads as 404.
"""

import datetime
import functools
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import batched
from typing import Any

from sqlalchemy import Table, delete, func, select, tuple_
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.cache.client import cache, cache_key_namespace
from src.config import settings
from src.crud import tenant as tenant_crud
from src.crud.deriver import queue_ids_locked_in_order
from src.db import Base, tenant_context
from src.dependencies import service_db, tracked_db
from src.exceptions import VectorNamespaceUnresolved
from src.telemetry import prometheus_metrics
from src.vector_store import get_external_vector_store
from src.vector_store.tenant_namespace import prefix_for_tenant

logger = logging.getLogger(__name__)

TENANT_PURGE_WORK_UNIT_KEY = "reconciler:tenant_purge"
# The scheduler enqueues a cycle this often while any purge is unfinished.
TENANT_PURGE_INTERVAL_SECONDS = 30
# A cycle stops starting batches after this long; the next one resumes.
TENANT_PURGE_TIME_BUDGET_SECONDS = 240.0
# Tenants considered per cycle, oldest request first, those that failed last
# cycle behind the rest. The time budget, not this, is the real bound.
TENANT_PURGE_TENANTS_PER_CYCLE = 100
# ai: this process's memory only (any deriver may run a cycle), so it is a fairness hint, not state: a tenant that failed here goes behind the others.
_failed_last_cycle: set[str] = set()

# ai: trigger-maintained from queue (models.QueueItemBatch); deleting queue rows drains it.
_TRIGGER_MAINTAINED = frozenset({"queue_item_batches"})
_QUEUE_TABLES = ("queue", "active_queue_sessions")


@functools.cache
def purge_delete_order() -> tuple[Table, ...]:
    """The tables a purge deletes from, in the order it deletes them."""
    # region ai
    # The queue and its claims go first: they hold no FK but they are what keeps
    # work running for the tenant, and they go in the queue-then-claims order
    # the lock rule uses. Everything else follows the metadata's FK sort,
    # reversed, so children precede parents (the cascade children such as
    # document_sources and message_embeddings come before the rows they cascade
    # from, so no batch fans out into per-row cascades). Derived rather than
    # listed, like purge_tracked_tables, so a new tenant table is purged without
    # being registered here.
    # endregion
    tracked = {table.name for table in tenant_crud.purge_tracked_tables()}
    by_name = {table.name: table for table in Base.metadata.tables.values()}
    queue_first = tuple(by_name[name] for name in _QUEUE_TABLES)
    rest = tuple(
        table
        for table in reversed(Base.metadata.sorted_tables)
        if table.name in tracked
        and table.name not in _QUEUE_TABLES
        and table.name not in _TRIGGER_MAINTAINED
    )
    return queue_first + rest


async def record_tenant_purge_pending() -> None:
    """Set ``tenant_purge_oldest_pending_age_seconds`` (0 when none is pending)."""
    # region ai
    # Called on every scheduler tick in every deriver (like backfill_pending),
    # not from the purge cycle: a cycle runs in one process and stops being
    # scheduled once nothing is pending, so a gauge set there would keep the
    # last age it saw, in that process, after the deletion finished, and an
    # alert on it would fire for a deletion that is long done. One MIN over the
    # partial index ix_tenants_purge_requested.
    # endregion
    if not settings.METRICS.ENABLED:
        return
    try:
        async with service_db("tenant_purge_pending", read_only=True) as db:
            oldest = await db.scalar(
                select(func.min(models.Tenant.purge_requested_at)).where(
                    models.Tenant.purge_requested_at.is_not(None)
                )
            )
        age = (
            0.0
            if oldest is None
            else max(
                0.0, (datetime.datetime.now(datetime.UTC) - oldest).total_seconds()
            )
        )
        prometheus_metrics.set_tenant_purge_oldest_pending_age(seconds=age)
    except Exception:
        logger.warning("Failed to record tenant purge age", exc_info=True)


async def has_pending_purge(db: AsyncSession) -> bool:
    """Whether any tenant's deletion is requested (its row still exists)."""
    return bool(
        (
            await db.execute(
                select(
                    select(models.Tenant.tenant_id)
                    .where(models.Tenant.purge_requested_at.is_not(None))
                    .exists()
                )
            )
        ).scalar()
    )


@dataclass
class TenantPurgeCycleResult:
    tenants_processed: int = 0
    tenants_completed: int = 0
    tenants_failed: int = 0
    rows_deleted: int = 0
    namespaces_deleted: int = 0
    timed_out: bool = False


# ai: two bind parameters per row, well under the driver's 32767-parameter cap per statement.
_NAMESPACE_INSERT_CHUNK = 2000
# Namespaces deleted per deleted_at update.
_NAMESPACE_MARK_CHUNK = 100
# The columns of a deleted row that name a vector namespace.
_NAMESPACE_COLUMNS = {
    "workspaces": ("name",),
    "collections": ("workspace_name", "observer", "observed"),
}


async def _namespace_prefix(tenant_id: str) -> str | None:
    """The tenant's vector namespace prefix, or None if it has no namespaces to
    delete (pgvector keeps vectors on the rows; a tenant without a vector key
    never wrote any)."""
    if get_external_vector_store() is None:
        return None
    try:
        return await prefix_for_tenant(tenant_id)
    except VectorNamespaceUnresolved:
        return None


async def _namespaces_named_by(
    prefix: str, table_name: str, rows: Sequence[tuple[Any, ...]]
) -> list[str]:
    """The namespaces that ``workspaces`` or ``collections`` rows name."""
    external = get_external_vector_store()
    assert external is not None
    if table_name == "workspaces":
        return [
            await external.get_vector_namespace("message", name, prefix=prefix)
            for (name,) in rows
        ]
    return [
        await external.get_vector_namespace(
            "document", workspace_name, observer, observed, prefix=prefix
        )
        for workspace_name, observer, observed in rows
    ]


async def _record_namespaces(
    db: AsyncSession, tenant_id: str, namespaces: Sequence[str]
) -> None:
    """Record namespaces as still to delete, in ``db``'s transaction."""
    # ai: an upsert that clears deleted_at, so a namespace written to again after it was deleted is deleted again.
    for chunk in batched(
        dict.fromkeys(namespaces), _NAMESPACE_INSERT_CHUNK, strict=False
    ):
        insert = pg_insert(models.TenantPurgeNamespace).values(
            [{"tenant_id": tenant_id, "namespace": namespace} for namespace in chunk]
        )
        await db.execute(
            insert.on_conflict_do_update(
                index_elements=["tenant_id", "namespace"],
                set_={"deleted_at": None},
            )
        )


async def _snapshot_namespaces(tenant_id: str, prefix: str | None) -> None:
    """Record every namespace the tenant's current rows name."""
    # region ai
    # No vector backend can list namespaces, so the rows are the only record of
    # them: one message namespace per workspace, one document namespace per
    # collection (documents FK their collection, so collections cover them all).
    # _delete_batch also records the namespaces a workspaces or collections
    # batch names, in the batch's own transaction, so a row created after this
    # snapshot is still recorded when it goes. Read tenant-bound, written on a
    # service session: tenant_purge_namespaces is above tenant scope.
    # endregion
    if prefix is None:
        return
    async with tracked_db(
        "tenant_purge.snapshot", read_only=True, tenant_id=tenant_id
    ) as db:
        workspaces = [
            tuple(row)
            for row in await db.execute(
                select(models.Workspace.name).where(
                    models.Workspace.tenant_id == tenant_id
                )
            )
        ]
        collections = [
            tuple(row)
            for row in await db.execute(
                select(
                    models.Collection.workspace_name,
                    models.Collection.observer,
                    models.Collection.observed,
                ).where(models.Collection.tenant_id == tenant_id)
            )
        ]
    namespaces = await _namespaces_named_by(
        prefix, "workspaces", workspaces
    ) + await _namespaces_named_by(prefix, "collections", collections)
    if not namespaces:
        return
    async with service_db("tenant_purge.snapshot_write") as db:
        await _record_namespaces(db, tenant_id, namespaces)
        await db.commit()


async def _delete_batch(
    tenant_id: str,
    table: Table,
    after: tuple[Any, ...] | None,
    prefix: str | None,
) -> tuple[int, tuple[Any, ...] | None]:
    """Delete up to one batch of the tenant's rows from ``table``, in primary-key
    order after ``after``; returns the count and the last key deleted."""
    batch_size = settings.TENANT_API.PURGE_BATCH_SIZE
    async with tracked_db("tenant_purge.delete", tenant_id=tenant_id) as db:
        if table.name == "queue":
            # ai: id-ordered locks, the queue's lock policy (EXPECTED_QUEUE_WRITES in tests/deriver/test_queue_write_lock_policy.py).
            conditions = [models.QueueItem.tenant_id == tenant_id]
            if after is not None:
                conditions.append(models.QueueItem.id > after[0])
            statement = (
                delete(models.QueueItem)
                .where(
                    models.QueueItem.id.in_(
                        queue_ids_locked_in_order(*conditions).limit(batch_size)
                    )
                )
                .returning(models.QueueItem.id)
            )
            deleted = [tuple(row) for row in (await db.execute(statement)).all()]
        elif table.name == "active_queue_sessions":
            # ai: no tenant_id index; one claim row per work unit in flight, so one statement.
            statement = (
                delete(models.ActiveQueueSession)
                .where(models.ActiveQueueSession.tenant_id == tenant_id)
                .returning(models.ActiveQueueSession.id)
            )
            await db.execute(statement)
            await db.commit()
            return 0, None
        else:
            key = tuple(table.primary_key.columns)
            names = tuple(
                table.c[column] for column in _NAMESPACE_COLUMNS.get(table.name, ())
            )
            page = select(*key).where(table.c.tenant_id == tenant_id)
            if after is not None:
                page = page.where(tuple_(*key) > tuple_(*after))
            # ai: FOR UPDATE makes the page lock its rows in primary-key order (CLAUDE.md, multi-row locking), so this delete cannot deadlock with a writer such as _apply_document_row_updates that locks overlapping rows in id order.
            page = page.order_by(*key).limit(batch_size).with_for_update()
            # ai: tenant_id on the outer DELETE too: a Core statement gets no ORM tenant predicate, and without a bound value the planner locks every partition.
            statement = (
                delete(table)
                .where(table.c.tenant_id == tenant_id, tuple_(*key).in_(page))
                .returning(*key, *names)
            )
            rows = [tuple(row) for row in (await db.execute(statement)).all()]
            deleted = [row[: len(key)] for row in rows]
            if names and rows and prefix is not None:
                await _record_namespaces(
                    db,
                    tenant_id,
                    await _namespaces_named_by(
                        prefix, table.name, [row[len(key) :] for row in rows]
                    ),
                )
        await db.commit()
    return len(deleted), (max(deleted) if deleted else after)


async def _purge_rows(
    tenant_id: str,
    tables_with_rows: set[str],
    prefix: str | None,
    deadline: float,
    result: TenantPurgeCycleResult,
) -> bool:
    """Delete the tenant's rows from the tables that hold any, in delete order;
    False if the deadline cut it short."""
    batch_size = settings.TENANT_API.PURGE_BATCH_SIZE
    for table in purge_delete_order():
        if table.name not in tables_with_rows:
            continue
        after: tuple[Any, ...] | None = None
        while True:
            if time.monotonic() >= deadline:
                return False
            count, after = await _delete_batch(tenant_id, table, after, prefix)
            result.rows_deleted += count
            if count < batch_size or after is None:
                break
    return True


async def _delete_namespaces(
    tenant_id: str, deadline: float, result: TenantPurgeCycleResult
) -> bool:
    """Delete every recorded namespace not yet deleted; False if cut short."""
    external = get_external_vector_store()
    async with service_db("tenant_purge.namespaces", read_only=True) as db:
        pending = list(
            (
                await db.execute(
                    select(models.TenantPurgeNamespace.namespace)
                    .where(
                        models.TenantPurgeNamespace.tenant_id == tenant_id,
                        models.TenantPurgeNamespace.deleted_at.is_(None),
                    )
                    .order_by(models.TenantPurgeNamespace.namespace)
                )
            ).scalars()
        )
    for chunk in batched(pending, _NAMESPACE_MARK_CHUNK, strict=False):
        deleted: list[str] = []
        try:
            for namespace in chunk:
                if time.monotonic() >= deadline:
                    break
                if external is not None:
                    # ai: a missing namespace is a no-op in every backend; other errors raise and the next cycle retries.
                    await external.delete_namespace(namespace)
                deleted.append(namespace)
        finally:
            if deleted:
                async with service_db("tenant_purge.namespaces_deleted") as db:
                    await db.execute(
                        models.TenantPurgeNamespace.__table__.update()
                        .where(
                            models.TenantPurgeNamespace.tenant_id == tenant_id,
                            models.TenantPurgeNamespace.namespace.in_(deleted),
                        )
                        .values(deleted_at=func.now())
                    )
                    await db.commit()
                result.namespaces_deleted += len(deleted)
        if len(deleted) < len(chunk):
            return False
    return True


async def _flush_cache(tenant_id: str) -> None:
    """Delete every cache key the tenant owns."""
    # ai: the cache's tenant middleware prefixes keys and patterns with the bound tenant, so bind it.
    token = tenant_context.set(tenant_id)
    try:
        await cache.delete_match(cache_key_namespace() + ":*")
    finally:
        tenant_context.reset(token)


async def _advance(
    tenant_id: str,
    requested_at: datetime.datetime,
    deadline: float,
    result: TenantPurgeCycleResult,
) -> bool | None:
    """Advance one tenant's deletion; True once its row is gone, False if it
    is not finished yet, None if the deadline cut it short."""
    async with service_db("tenant_purge.remaining", read_only=True) as db:
        tables_with_rows = set(
            await tenant_crud.tenant_data_remaining(db, tenant_id)
        ) - {models.TenantPurgeNamespace.__tablename__}
    prefix = await _namespace_prefix(tenant_id)
    if tables_with_rows:
        await _snapshot_namespaces(tenant_id, prefix)
        if not await _purge_rows(tenant_id, tables_with_rows, prefix, deadline, result):
            return None
    # region ai
    # Namespaces and cache only once the deletion has settled: before that, a
    # work unit already in flight can still write vectors into a namespace
    # deleted early, and nothing would delete them again. finish_tenant_deletion
    # re-checks rows and namespaces under the tenant's row lock, so residue that
    # landed after the pass above holds the row for the next cycle.
    # endregion
    if not tenant_crud.deletion_settled(requested_at):
        return False
    if not await _delete_namespaces(tenant_id, deadline, result):
        return None
    await _flush_cache(tenant_id)
    async with service_db("tenant_purge.finish") as db:
        return await tenant_crud.finish_tenant_deletion(db, tenant_id)


async def run_tenant_purge_cycle() -> TenantPurgeCycleResult:
    """Advance every requested deletion as far as this cycle's time budget allows."""
    result = TenantPurgeCycleResult()
    deadline = time.monotonic() + TENANT_PURGE_TIME_BUDGET_SECONDS
    async with service_db("tenant_purge.list", read_only=True) as db:
        deleting = await tenant_crud.list_deleting_tenants(
            db, TENANT_PURGE_TENANTS_PER_CYCLE
        )
    # ai: stable sort, so each group stays oldest request first. One tenant that fails every cycle must not hold the front of the line.
    deleting.sort(key=lambda row: row[0] in _failed_last_cycle)
    failed_this_cycle: set[str] = set()
    try:
        await _advance_tenants(deleting, deadline, result, failed_this_cycle)
    finally:
        _failed_last_cycle.clear()
        _failed_last_cycle.update(failed_this_cycle)
    return result


async def _advance_tenants(
    deleting: list[tuple[str, datetime.datetime]],
    deadline: float,
    result: TenantPurgeCycleResult,
    failed_this_cycle: set[str],
) -> None:
    for tenant_id, requested_at in deleting:
        if time.monotonic() >= deadline:
            result.timed_out = True
            break
        result.tenants_processed += 1
        try:
            outcome = await _advance(tenant_id, requested_at, deadline, result)
        except Exception:
            # ai: one tenant's failure (a vector-store error, an FK race) must not hold up the others behind it.
            result.tenants_failed += 1
            failed_this_cycle.add(tenant_id)
            prometheus_metrics.record_tenant_purge_failure()
            logger.exception(
                "Tenant %s purge failed; the next cycle retries it", tenant_id
            )
            continue
        if outcome is None:
            result.timed_out = True
            break
        if outcome:
            result.tenants_completed += 1
