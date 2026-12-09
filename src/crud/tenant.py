"""CRUD for the tenant registry — the above-tenant provisioning surface.

Callers hold a service session (``service_db``): the registry sits above
row-level security by design, and ``tracked_db`` would fail closed because no
tenant is bound while the tenant is being created.

Create never mutates (same id + different fields is a conflict); the
mutation doors are ``update_tenant``, whose reach is the allowlist on
``schemas.TenantUpdate``, and ``delete_tenant``, which only ever sets the
deletion fence and the derivation pause.
"""

import datetime
import logging

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.exceptions import ConflictException, ResourceNotFoundException
from src.utils.types import GetOrCreateResult

logger = logging.getLogger(__name__)

VECTOR_CORRELATION_ID_UNIQUE_INDEX = "uq_tenants_vector_correlation_id"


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
    an existing tenant (changing a tenant's fields is out of scope here). A
    tenant whose deletion is pending is a conflict too, whatever the fields.
    """

    def _matching_or_conflict(existing: models.Tenant) -> models.Tenant:
        # region ai
        # A tenant whose deletion was requested is fenced, paused and about to
        # be purged. Returning it as an idempotent create would tell a
        # re-provisioning caller it holds a live tenant; refuse until the
        # purge finishes and the id reads as 404.
        # endregion
        if existing.purge_requested_at is not None:
            raise ConflictException(
                f"Tenant {tenant_id} is being deleted; retry once it is gone"
            )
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
    # A tenant being deleted is frozen except for re-asserting the pause. The pause
    # must hold until the tenant is gone: a control plane that re-syncs its own
    # pause bit onto a purging tenant would otherwise let billable work claim
    # rows mid-purge. And a vector key set mid-purge would name namespaces the
    # purge recorded nothing for.
    # endregion
    if tenant.purge_requested_at is not None and (
        derivation_paused is False or vector_correlation_id is not None
    ):
        raise ConflictException(
            f"Tenant {tenant_id} is being deleted; only derivation_paused=true "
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


async def delete_tenant(db: AsyncSession, tenant_id: str) -> models.Tenant:
    """Request the tenant's deletion; 404 if unknown. Idempotent.

    Asynchronous: this sets the one-way deletion fence and pauses derivation,
    and the purge reconciler then deletes the tenant's data and, last, its
    tenants row. The tenant reads as 404 once it is gone.
    """
    # region ai
    # The fence is purge_requested_at: once set it is never cleared. A repeat
    # keeps the first timestamp and re-asserts the pause. The row lock makes a
    # concurrent PATCH serialize behind this and then see the fence, which it
    # refuses to undo (update_tenant).
    # endregion
    tenant = await get_tenant(db, tenant_id, for_update=True)
    if tenant.purge_requested_at is None:
        tenant.purge_requested_at = datetime.datetime.now(datetime.UTC)
        logger.info("Tenant %s deletion requested", tenant_id)
    tenant.derivation_paused = True
    await db.commit()
    return tenant
