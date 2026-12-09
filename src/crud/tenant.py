"""CRUD for the tenant registry — the above-tenant provisioning surface.

Callers hold a service session (``service_db``): the registry sits above
row-level security by design, and ``tracked_db`` would fail closed because no
tenant is bound while the tenant is being created.

Create never mutates (same id + different fields is a conflict); the
mutation doors are ``update_tenant``, whose reach is the allowlist on
``schemas.TenantUpdate``, and ``request_tenant_purge``, which only ever sets
the purge fence and the derivation pause.
"""

import datetime
import functools
import logging

from sqlalchemy import Select, Table, func, literal, select, union_all
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from src import models, schemas
from src.db import Base
from src.exceptions import ConflictException, ResourceNotFoundException
from src.utils.types import GetOrCreateResult
from src.vector_store.tenant_namespace import evict_prefix

logger = logging.getLogger(__name__)

VECTOR_CORRELATION_ID_UNIQUE_INDEX = "uq_tenants_vector_correlation_id"

# ai: the purge-status read stops counting each table here, so polling stays cheap
# on a tenant with millions of rows; the control plane only needs "zero yet?".
PURGE_STATUS_COUNT_CAP = 1000

# ai: tables with a tenant_id that are not tenant data — the registry row itself
# and the purge's own bookkeeping, which purge_status reports separately.
_NOT_TENANT_DATA = frozenset({"tenants", "tenant_purge_namespaces"})


def _is_vector_correlation_id_conflict(exc: IntegrityError) -> bool:
    """Whether ``exc`` is a violation of the unique index on
    ``vector_correlation_id`` rather than some other constraint."""
    diag = getattr(exc.orig, "diag", None)
    return getattr(diag, "constraint_name", None) == VECTOR_CORRELATION_ID_UNIQUE_INDEX


def _vector_correlation_id_conflict() -> ConflictException:
    # ai: deliberately names neither tenant — the caller already knows its own
    # key, and the other holder's id is not the caller's to learn.
    return ConflictException("vector_correlation_id is already held by another tenant")


async def get_tenant(
    db: AsyncSession, tenant_id: str, *, for_update: bool = False
) -> models.Tenant:
    """Fetch a tenant row or raise 404; ``for_update`` takes a row lock."""
    tenant = await db.get(models.Tenant, tenant_id, with_for_update=for_update)
    if tenant is None:
        raise ResourceNotFoundException(f"Tenant {tenant_id} not found")
    return tenant


async def get_or_create_tenant(
    db: AsyncSession,
    tenant_id: str,
    vector_correlation_id: str | None,
) -> GetOrCreateResult[models.Tenant]:
    """Idempotent create.

    A retry with identical fields returns the existing row; the same
    tenant_id with different fields is a conflict — this API never mutates
    an existing tenant (changing a tenant's fields is out of scope here).
    """

    def _matching_or_conflict(existing: models.Tenant) -> models.Tenant:
        if existing.vector_correlation_id == vector_correlation_id:
            return existing
        raise ConflictException(
            f"Tenant {tenant_id} already exists with different fields"
        )

    existing = await db.get(models.Tenant, tenant_id)
    if existing is not None:
        return GetOrCreateResult(
            resource=_matching_or_conflict(existing), created=False
        )

    tenant = models.Tenant(
        tenant_id=tenant_id,
        vector_correlation_id=vector_correlation_id,
    )
    db.add(tenant)
    try:
        await db.commit()
    except IntegrityError as exc:
        await db.rollback()
        # Lost the create race to a concurrent retry of the same provisioning
        # call — apply the same idempotency contract to the winner's row.
        # ai: re-read before inspecting the constraint, so a same-tenant retry
        # stays idempotent whichever of the two unique indexes Postgres reports.
        existing = await db.get(models.Tenant, tenant_id)
        if existing is None and _is_vector_correlation_id_conflict(exc):
            raise _vector_correlation_id_conflict() from None
        if existing is None:  # pragma: no cover - delete raced the retry
            # region ai
            # Reachable only when a DELETE of this tenant_id commits between
            # our failed INSERT and this re-read. A typed 409 keeps the
            # caller's retry loop alive; re-raising the IntegrityError would
            # surface as an opaque 500.
            # endregion
            raise ConflictException(
                f"Tenant {tenant_id} creation raced a concurrent delete; retry"
            ) from None
        return GetOrCreateResult(
            resource=_matching_or_conflict(existing), created=False
        )
    logger.info("Created tenant %s", tenant_id)
    return GetOrCreateResult(resource=tenant, created=True)


async def list_paused_tenant_ids(db: AsyncSession) -> list[str]:
    """Ids of the tenants whose derivation is paused, sorted."""
    result = await db.execute(
        select(models.Tenant.tenant_id)
        # ai: bare column, not IS TRUE — matches the partial index predicate exactly.
        .where(models.Tenant.derivation_paused)
        .order_by(models.Tenant.tenant_id)
    )
    return list(result.scalars().all())


async def update_tenant(
    db: AsyncSession,
    tenant_id: str,
    *,
    derivation_paused: bool | None,
    vector_correlation_id: str | None = None,
) -> models.Tenant:
    """Apply the allowlisted fields to an existing tenant; 404 if unknown.

    Additive to the create contract: ``get_or_create_tenant`` still never
    mutates, so a provisioning retry keeps its same-fields-or-409 guarantee.
    The two fields mutate differently: ``derivation_paused`` is idempotent —
    re-asserting the value a row already holds is a 200, so a control plane
    that retries never trips a conflict. ``vector_correlation_id`` is
    set-once — a ``NULL`` row accepts a value (200), an equal value is a
    no-op (200), and a row that already holds a different value is a 409, as
    is a value another tenant already holds; both fields, when present, apply
    in one commit.
    """
    # region ai
    # The row is locked for the read-compare-write. Without the lock two
    # concurrent PATCHes could both read NULL, the first commit its value, and
    # the second overwrite it with no 409 — set-once would hold in the code
    # and not in the database. Under the lock the second waits, re-reads the
    # committed value, and conflicts.
    # endregion
    tenant = await get_tenant(db, tenant_id, for_update=True)
    needs_update = False
    # region ai
    # A purging tenant is frozen except for re-asserting the pause. The pause
    # must hold until the tenant is gone: a control plane that re-syncs its own
    # pause bit onto a purging tenant would otherwise let billable work claim
    # rows mid-purge. And a vector key set mid-purge would name namespaces the
    # purge recorded nothing for.
    # endregion
    if tenant.purge_requested_at is not None and (
        derivation_paused is False or vector_correlation_id is not None
    ):
        raise ConflictException(
            f"Tenant {tenant_id} is being purged; only derivation_paused=true "
            + "may be set"
        )
    if derivation_paused is not None and tenant.derivation_paused != derivation_paused:
        logger.info(
            "Tenant %s derivation_paused %s -> %s",
            tenant_id,
            tenant.derivation_paused,
            derivation_paused,
        )
        tenant.derivation_paused = derivation_paused
        needs_update = True
    if vector_correlation_id is not None:
        if tenant.vector_correlation_id is None:
            logger.info(
                "Tenant %s vector_correlation_id set to %s",
                tenant_id,
                vector_correlation_id,
            )
            tenant.vector_correlation_id = vector_correlation_id
            needs_update = True
        elif tenant.vector_correlation_id != vector_correlation_id:
            raise ConflictException(
                f"Tenant {tenant_id} vector_correlation_id is already set and "
                + "cannot be changed"
            )
    if needs_update:
        try:
            await db.commit()
        except IntegrityError as exc:
            await db.rollback()
            if _is_vector_correlation_id_conflict(exc):
                raise _vector_correlation_id_conflict() from None
            raise
    return tenant


async def delete_tenant(db: AsyncSession, tenant_id: str) -> None:
    """Delete an EMPTY tenant: the last step of a purge, or the removal of a
    tenant that never held data."""
    # region ai
    # Not eviction: every partitioned tenant table FKs tenants.tenant_id with no
    # ON DELETE action, so Postgres refuses the delete while dependent rows
    # exist and we surface that as a 409. A populated tenant is removed by
    # purging it first (request_tenant_purge); this delete then runs last.
    #
    # Row lock: without it a purge requested between this read and the DELETE
    # would be missed (the DELETE waits on the purge's row lock, then re-checks
    # its WHERE and removes the tenant anyway).
    # endregion
    tenant = await get_tenant(db, tenant_id, for_update=True)
    # region ai
    # The FK refusal below covers only tables that FK tenants. The queue
    # tables (queue, active_queue_sessions, queue_item_batches) carry
    # tenant_id as plain attribution with no FK, and an external vector store
    # and the cache are outside Postgres, so for a purged tenant the purge
    # status is the completeness check. A tenant never purged skips it. Most
    # refusals are "still running", decided from the completion marker
    # without counting any table.
    # endregion
    if tenant.purge_requested_at is not None:
        status = (
            await _purge_status(db, tenant)
            if tenant.purge_completed_at is not None
            else None
        )
        if status is None or not status.done:
            raise ConflictException(
                f"Tenant {tenant_id} is still being purged; poll its purge "
                + "status until done before deleting it"
            )
    await db.delete(tenant)
    try:
        await db.commit()
    except IntegrityError as exc:
        await db.rollback()
        raise ConflictException(
            f"Tenant {tenant_id} is not empty; only tenants without data can "
            + "be deleted here"
        ) from exc
    # ai: the id may be registered again with another key; see tenant_namespace.
    evict_prefix(tenant_id)
    logger.info("Deleted tenant %s", tenant_id)


@functools.cache
def purge_tracked_tables() -> tuple[Table, ...]:
    """Every table holding tenant data: each table with a ``tenant_id``
    column, whether or not it has an FK to tenants, sorted by name."""
    # ai: derived from the metadata, not listed, so a new tenant table is counted
    # (and so holds up the final delete) without anyone remembering to add it.
    return tuple(
        sorted(
            (
                table
                for table in Base.metadata.tables.values()
                if "tenant_id" in table.columns and table.name not in _NOT_TENANT_DATA
            ),
            key=lambda table: table.name,
        )
    )


async def _rows_remaining(db: AsyncSession, tenant_id: str) -> dict[str, int]:
    """Rows left per table for the tenant, capped; tables with none are omitted."""
    # region ai
    # One round trip: a UNION ALL of capped counts. Each branch binds tenant_id,
    # which leads the primary key of every partitioned table (and prunes it to
    # one partition) and leads an index on queue and queue_item_batches.
    # active_queue_sessions has no tenant_id index and is scanned, which is
    # fine: it holds one row per work unit in flight.
    # Runs on a service session, so RLS does not apply and the explicit
    # predicate is the scope.
    # endregion
    branches: list[Select[tuple[str, int]]] = []
    for table in purge_tracked_tables():
        capped = (
            select(literal(1))
            .select_from(table)
            .where(table.c.tenant_id == tenant_id)
            .limit(PURGE_STATUS_COUNT_CAP)
            .subquery()
        )
        branches.append(
            select(
                literal(table.name).label("table_name"),
                select(func.count()).select_from(capped).scalar_subquery().label("n"),
            )
        )
    result = await db.execute(union_all(*branches))
    return {row.table_name: row.n for row in result if row.n}


async def _purge_status(
    db: AsyncSession, tenant: models.Tenant
) -> schemas.TenantPurgeStatus:
    rows_remaining = await _rows_remaining(db, tenant.tenant_id)
    namespaces_remaining = (
        await db.execute(
            select(func.count())
            .select_from(models.TenantPurgeNamespace)
            .where(
                models.TenantPurgeNamespace.tenant_id == tenant.tenant_id,
                models.TenantPurgeNamespace.deleted_at.is_(None),
            )
        )
    ).scalar_one()
    done = (
        tenant.purge_requested_at is not None
        and tenant.purge_completed_at is not None
        and not rows_remaining
        and namespaces_remaining == 0
    )
    return schemas.TenantPurgeStatus(
        tenant_id=tenant.tenant_id,
        requested_at=tenant.purge_requested_at,
        completed_at=tenant.purge_completed_at,
        rows_remaining=rows_remaining,
        namespaces_remaining=namespaces_remaining,
        done=done,
    )


async def get_tenant_purge_status(
    db: AsyncSession, tenant_id: str
) -> schemas.TenantPurgeStatus:
    """The tenant's purge progress; 404 if unknown. A tenant with no purge
    requested reports ``requested_at: null`` and ``done: false``."""
    return await _purge_status(db, await get_tenant(db, tenant_id))


async def request_tenant_purge(
    db: AsyncSession, tenant_id: str
) -> schemas.TenantPurgeStatus:
    """Set the purge fence and pause derivation; 404 if unknown.

    Idempotent: a repeat keeps the first ``purge_requested_at`` and re-asserts
    the pause. The fence is one-way; nothing clears it, and the tenant leaves
    only through ``delete_tenant`` once the purge is done.
    """
    # ai: row lock so a concurrent PATCH unpausing derivation serializes behind us
    # and then sees the fence (update_tenant refuses it).
    tenant = await get_tenant(db, tenant_id, for_update=True)
    if tenant.purge_requested_at is None or not tenant.derivation_paused:
        if tenant.purge_requested_at is None:
            tenant.purge_requested_at = datetime.datetime.now(datetime.UTC)
            logger.info("Tenant %s purge requested", tenant_id)
        tenant.derivation_paused = True
    # ai: commit even when nothing changed, to release the row lock before counting.
    await db.commit()
    return await _purge_status(db, tenant)
