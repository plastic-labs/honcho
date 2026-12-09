"""Tenant registry API — the above-tenant provisioning surface.

The operator's provisioning system (a control plane in a hosted deployment)
creates a tenant here before any tenant-scoped credential or write can
exist, flips the few per-tenant facts honcho mirrors for it (``PATCH``,
allowlisted in ``schemas.TenantUpdate``), and purges it (``POST /{id}/purge``)
before its final ``DELETE``. Authentication is a service secret,
not a JWT — see ``require_tenant_api``.
"""

import hmac
import logging
from typing import Annotated

from fastapi import APIRouter, Depends, Header, Path, Query, Response

from src import schemas
from src.config import settings
from src.crud import tenant as tenant_crud
from src.dependencies import service_db
from src.exceptions import (
    AuthenticationException,
    DisabledException,
    ValidationException,
)
from src.models import DEFAULT_TENANT_ID

logger = logging.getLogger(__name__)


async def require_tenant_api(
    x_tenant_api_key: Annotated[str | None, Header()] = None,
) -> None:
    # region ai
    # The above-tenant auth plane. This router cannot use require_auth: under
    # MULTI_TENANT every JWT must carry a tenant claim, and at creation time the
    # tenant does not exist to be claimed. Fail-closed twice over — the API is
    # disabled unless MULTI_TENANT is on AND the secret is configured, and the
    # header must match in constant time. The two planes never mix: JWTs
    # authenticate within a tenant; this secret authenticates the registry.
    # Compared as bytes: compare_digest rejects non-ASCII str (a raw high-byte
    # header would 500 instead of 401), while bytes have no such restriction.
    # endregion
    if not settings.MULTI_TENANT or not settings.TENANT_API.SECRET:
        raise DisabledException(
            "The tenant API is disabled: it requires MULTI_TENANT and a "
            + "configured TENANT_API_SECRET"
        )
    if not x_tenant_api_key or not hmac.compare_digest(
        x_tenant_api_key.encode("utf-8"), settings.TENANT_API.SECRET.encode("utf-8")
    ):
        logger.warning("Tenant API request rejected: invalid or missing key")
        raise AuthenticationException("Invalid tenant API key")


router = APIRouter(
    prefix="/tenants",
    tags=["tenants"],
    dependencies=[Depends(require_tenant_api)],
)


# region ai
# Every route that returns a row validates it into the response schema INSIDE
# the session block. service_db's teardown rolls back and closes: the rollback
# expires the ORM instance and the close detaches it, and FastAPI serializes
# only after the block has exited — so returning the ORM object raised
# DetachedInstanceError as a 500 on every path that had a transaction open at
# exit (get, the create retry, update). The test harness's session stand-in
# mirrors that teardown so this stays pinned.
# endregion


@router.post("", response_model=schemas.Tenant)
async def create_tenant(body: schemas.TenantCreate, response: Response):
    """Idempotently create a tenant: 201 created, 200 already-exists-identical,
    409 exists-with-different-fields or a vector_correlation_id another tenant
    holds."""
    async with service_db("tenants.create") as db:
        result = await tenant_crud.get_or_create_tenant(
            db,
            tenant_id=body.tenant_id,
            vector_correlation_id=body.vector_correlation_id,
        )
        response.status_code = 201 if result.created else 200
        return schemas.Tenant.model_validate(result.resource)


@router.get("", response_model=schemas.TenantIdList)
async def list_tenants(derivation_paused: Annotated[bool, Query()]):
    """List the ids of tenants with derivation paused (the control plane's
    reconciliation read against its own record). The filter is required and
    must be true: this is not a general, unpaginated tenant listing."""
    if not derivation_paused:
        raise ValidationException("only derivation_paused=true is supported")
    async with service_db("tenants.list", read_only=True) as db:
        return schemas.TenantIdList(
            tenant_ids=await tenant_crud.list_paused_tenant_ids(db)
        )


@router.get("/{tenant_id}", response_model=schemas.Tenant)
async def get_tenant(tenant_id: Annotated[str, Path()]):
    """Fetch a tenant row (the provisioner's reconciliation read)."""
    async with service_db("tenants.get", read_only=True) as db:
        return schemas.Tenant.model_validate(
            await tenant_crud.get_tenant(db, tenant_id)
        )


@router.patch("/{tenant_id}", response_model=schemas.Tenant)
async def update_tenant(tenant_id: Annotated[str, Path()], body: schemas.TenantUpdate):
    """Set an allowlisted mutable field: 200 (idempotent), 404 unknown tenant,
    409 changing an already-set vector_correlation_id or setting one another
    tenant holds, 409 anything but derivation_paused=true on a tenant being
    purged, 422 for any field outside the allowlist, an empty body, or a null
    value."""
    # ai: exclude_none too — `{"derivation_paused": null}` names the field but sets nothing.
    if not body.model_dump(exclude_unset=True, exclude_none=True):
        raise ValidationException("PATCH body names no mutable field")
    async with service_db("tenants.update") as db:
        return schemas.Tenant.model_validate(
            await tenant_crud.update_tenant(
                db,
                tenant_id,
                derivation_paused=body.derivation_paused,
                vector_correlation_id=body.vector_correlation_id,
            )
        )


def _refuse_default_tenant(tenant_id: str, action: str) -> None:
    if tenant_id == DEFAULT_TENANT_ID:
        raise ValidationException(
            f"The {DEFAULT_TENANT_ID!r} tenant is the single-tenant bootstrap "
            + f"row and cannot be {action}"
        )


@router.post(
    "/{tenant_id}/purge", response_model=schemas.TenantPurgeStatus, status_code=202
)
async def request_tenant_purge(tenant_id: Annotated[str, Path()]):
    """Request a purge of everything the tenant owns: 202 with the purge
    status (idempotent), 404 unknown tenant, 422 for the default tenant. Sets a
    one-way purge fence and pauses derivation, which PATCH can no longer
    resume; the purge reconciler deletes the data. Poll ``GET`` on this path
    until ``done``, then ``DELETE`` the tenant."""
    _refuse_default_tenant(tenant_id, "purged")
    async with service_db("tenants.purge") as db:
        return await tenant_crud.request_tenant_purge(db, tenant_id)


@router.get("/{tenant_id}/purge", response_model=schemas.TenantPurgeStatus)
async def get_tenant_purge_status(tenant_id: Annotated[str, Path()]):
    """Report what is left of a tenant's data: 200, 404 unknown tenant."""
    async with service_db("tenants.purge_status", read_only=True) as db:
        return await tenant_crud.get_tenant_purge_status(db, tenant_id)


@router.delete("/{tenant_id}", status_code=204)
async def delete_tenant(tenant_id: Annotated[str, Path()]) -> None:
    """Delete an empty tenant: 409 if it still has data, or if a purge was
    requested and is not done. This is both the provisioning rollback and
    the purge's last step."""
    _refuse_default_tenant(tenant_id, "deleted")
    async with service_db("tenants.delete") as db:
        await tenant_crud.delete_tenant(db, tenant_id)
