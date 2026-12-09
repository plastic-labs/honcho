"""The tenant purge: deletes everything a tenant owns once its deletion is
requested (``DELETE /v3/tenants/{id}``), in short batches, then the tenant row.

Progress is the data itself, as with backfills: there is no cursor or state
table. Each cycle walks every table holding the tenant's data in delete order
and removes what it finds, so a crashed or timed-out cycle simply resumes on the
next one. Then it deletes the tenant's vector namespaces and cache, and finally
``crud.tenant.finish_tenant_deletion`` removes the tenant row once nothing is
left and the settle window has passed; the tenant then reads as 404.
"""

import functools
import logging
import time
from dataclasses import dataclass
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
from src.vector_store import get_external_vector_store
from src.vector_store.tenant_namespace import prefix_for_tenant

logger = logging.getLogger(__name__)

TENANT_PURGE_WORK_UNIT_KEY = "reconciler:tenant_purge"
# The scheduler enqueues a cycle this often while any purge is unfinished.
TENANT_PURGE_INTERVAL_SECONDS = 30
# A cycle stops starting batches after this long; the next one resumes.
TENANT_PURGE_TIME_BUDGET_SECONDS = 240.0
# Tenants considered per cycle, oldest request first.
TENANT_PURGE_TENANTS_PER_CYCLE = 10

# ai: trigger-maintained from queue (models.QueueItemBatch); deleting queue rows drains it.
_TRIGGER_MAINTAINED = frozenset({"queue_item_batches"})
_QUEUE_TABLES = ("queue", "active_queue_sessions")


@functools.cache
def purge_delete_order() -> tuple[Table, ...]:
    """The tables a purge deletes from, in the order it deletes them."""
    # region ai
    # The queue and its claims go first: they hold no FK but they are what keeps
    # work running for the tenant, and the lock-order rule is queue before
    # active_queue_sessions. Everything else follows the metadata's FK sort,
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
    tenants_seen: int = 0
    tenants_completed: int = 0
    rows_deleted: int = 0
    namespaces_deleted: int = 0
    timed_out: bool = False


async def _snapshot_namespaces(tenant_id: str) -> None:
    """Record the tenant's vector namespaces before the rows that name them go."""
    # region ai
    # No vector backend can list namespaces, so the rows are the only record of
    # them: one message namespace per workspace, one document namespace per
    # collection (documents FK their collection, so collections cover them all).
    # Runs at the start of every cycle while rows remain; the insert is
    # idempotent, and any row a cycle deletes was present at a snapshot taken
    # earlier in that cycle or a previous one. Read tenant-bound, written on a
    # service session: tenant_purge_namespaces is above tenant scope.
    # endregion
    external = get_external_vector_store()
    if external is None:
        return  # ai: pgvector keeps vectors on the rows themselves.
    async with tracked_db("tenant_purge.snapshot", tenant_id=tenant_id) as db:
        try:
            prefix = await prefix_for_tenant(tenant_id, db)
        except VectorNamespaceUnresolved:
            return  # ai: a tenant without a vector key never wrote any vectors.
        workspace_names = (
            await db.execute(
                select(models.Workspace.name).where(
                    models.Workspace.tenant_id == tenant_id
                )
            )
        ).scalars()
        namespaces = [
            await external.get_vector_namespace("message", name, prefix=prefix)
            for name in workspace_names
        ]
        collections = await db.execute(
            select(
                models.Collection.workspace_name,
                models.Collection.observer,
                models.Collection.observed,
            ).where(models.Collection.tenant_id == tenant_id)
        )
        for workspace_name, observer, observed in collections:
            namespaces.append(
                await external.get_vector_namespace(
                    "document", workspace_name, observer, observed, prefix=prefix
                )
            )
    if not namespaces:
        return
    async with service_db("tenant_purge.snapshot_write") as db:
        await db.execute(
            pg_insert(models.TenantPurgeNamespace)
            .values(
                [
                    {"tenant_id": tenant_id, "namespace": namespace}
                    for namespace in dict.fromkeys(namespaces)
                ]
            )
            .on_conflict_do_nothing(index_elements=["tenant_id", "namespace"])
        )
        await db.commit()


async def _delete_batch(
    tenant_id: str, table: Table, after: tuple[Any, ...] | None
) -> tuple[int, tuple[Any, ...] | None]:
    """Delete up to one batch of the tenant's rows from ``table``, in primary-key
    order after ``after``; returns the count and the last key deleted."""
    batch_size = settings.TENANT_API.PURGE_BATCH_SIZE
    async with tracked_db("tenant_purge.delete", tenant_id=tenant_id) as db:
        if table.name == "queue":
            # ai: id-ordered locks, the queue's lock policy (EXPECTED_QUEUE_WRITES).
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
        elif table.name == "active_queue_sessions":
            # ai: no tenant_id index; one claim row per work unit in flight, so one statement.
            statement = (
                delete(models.ActiveQueueSession)
                .where(models.ActiveQueueSession.tenant_id == tenant_id)
                .returning(models.ActiveQueueSession.id)
            )
        else:
            key = tuple(table.primary_key.columns)
            page = select(*key).where(table.c.tenant_id == tenant_id)
            if after is not None:
                page = page.where(tuple_(*key) > tuple_(*after))
            page = page.order_by(*key).limit(batch_size)
            statement = delete(table).where(tuple_(*key).in_(page)).returning(*key)
        deleted = [tuple(row) for row in (await db.execute(statement)).all()]
        await db.commit()
    if table.name == "active_queue_sessions":
        return len(deleted), None
    return len(deleted), (max(deleted) if deleted else after)


async def _purge_rows(
    tenant_id: str, deadline: float, result: TenantPurgeCycleResult
) -> bool:
    """Delete the tenant's rows table by table; False if the deadline cut it short."""
    batch_size = settings.TENANT_API.PURGE_BATCH_SIZE
    for table in purge_delete_order():
        after: tuple[Any, ...] | None = None
        while True:
            if time.monotonic() >= deadline:
                return False
            count, after = await _delete_batch(tenant_id, table, after)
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
        pending = (
            (
                await db.execute(
                    select(models.TenantPurgeNamespace.namespace)
                    .where(
                        models.TenantPurgeNamespace.tenant_id == tenant_id,
                        models.TenantPurgeNamespace.deleted_at.is_(None),
                    )
                    .order_by(models.TenantPurgeNamespace.namespace)
                )
            )
            .scalars()
            .all()
        )
    for namespace in pending:
        if time.monotonic() >= deadline:
            return False
        if external is not None:
            # ai: a missing namespace is a no-op in every backend; other errors raise and the next cycle retries.
            await external.delete_namespace(namespace)
        async with service_db("tenant_purge.namespace_deleted") as db:
            await db.execute(
                models.TenantPurgeNamespace.__table__.update()
                .where(
                    models.TenantPurgeNamespace.tenant_id == tenant_id,
                    models.TenantPurgeNamespace.namespace == namespace,
                )
                .values(deleted_at=func.now())
            )
            await db.commit()
        result.namespaces_deleted += 1
    return True


async def _flush_cache(tenant_id: str) -> None:
    """Delete every cache key the tenant owns."""
    # ai: the cache's tenant middleware prefixes keys and patterns with the bound tenant, so bind it.
    token = tenant_context.set(tenant_id)
    try:
        await cache.delete_match(cache_key_namespace() + ":*")
    finally:
        tenant_context.reset(token)


async def run_tenant_purge_cycle() -> TenantPurgeCycleResult:
    """Advance every requested deletion as far as this cycle's time budget allows."""
    result = TenantPurgeCycleResult()
    deadline = time.monotonic() + TENANT_PURGE_TIME_BUDGET_SECONDS
    async with service_db("tenant_purge.list", read_only=True) as db:
        tenant_ids = await tenant_crud.list_deleting_tenants(
            db, TENANT_PURGE_TENANTS_PER_CYCLE
        )
    for tenant_id in tenant_ids:
        result.tenants_seen += 1
        await _snapshot_namespaces(tenant_id)
        if not await _purge_rows(tenant_id, deadline, result):
            result.timed_out = True
            break
        if not await _delete_namespaces(tenant_id, deadline, result):
            result.timed_out = True
            break
        await _flush_cache(tenant_id)
        async with service_db("tenant_purge.finish") as db:
            if await tenant_crud.finish_tenant_deletion(db, tenant_id):
                result.tenants_completed += 1
    return result
