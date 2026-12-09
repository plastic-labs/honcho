"""Route tests for the tenant registry API — see src/routers/tenants.py.

The tenants router sits ABOVE tenant scope: it has its own service-secret auth
plane (``require_tenant_api``) instead of ``require_auth``, and it talks to the
database through ``service_db`` (patched onto the per-test engine by conftest's
``mock_tracked_db``, like every other service_db import site).
"""

from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from nanoid import generate as generate_nanoid
from sqlalchemy import delete as sa_delete
from sqlalchemy import func, update
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.config import settings
from src.crud import tenant as tenant_crud
from src.db import Base
from src.main import app
from src.utils.work_unit import TASK_TYPES

# A stable, non-empty service secret for the enabled cases. Constant-time
# comparison against this is the whole of the tenant API's auth check.
SECRET = "test-tenant-api-secret"
HEADER = "X-Tenant-Api-Key"


@pytest.fixture
def enabled(monkeypatch: pytest.MonkeyPatch) -> str:
    """Turn the tenant API on (MULTI_TENANT + a configured secret) and return it."""
    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    monkeypatch.setattr(settings.TENANT_API, "SECRET", SECRET)
    return SECRET


def _create_body(
    tenant_id: str,
    tier: str = "shared",
    vector_correlation_id: str | None = None,
) -> dict[str, Any]:
    return {
        "tenant_id": tenant_id,
        "tier": tier,
        "vector_correlation_id": (
            f"vec-{tenant_id}"
            if vector_correlation_id is None
            else vector_correlation_id
        ),
    }


def test_the_tenant_api_is_absent_from_the_public_schema():
    """The published OpenAPI spec documents the public API only."""
    paths = app.openapi()["paths"]

    assert not [path for path in paths if path.startswith("/v3/tenants")]


# ---------------------------------------------------------------------------
# Auth plane: disabled / unauthorized matrix
# ---------------------------------------------------------------------------


def test_disabled_when_multi_tenant_off(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    """Flag off is a hard 405 even with the correct secret in the header."""
    monkeypatch.setattr(settings, "MULTI_TENANT", False)
    monkeypatch.setattr(settings.TENANT_API, "SECRET", SECRET)

    response = client.post(
        "/v3/tenants",
        json=_create_body(generate_nanoid()),
        headers={HEADER: SECRET},
    )
    assert response.status_code == 405, response.text


def test_disabled_when_secret_unset(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    """MULTI_TENANT on but no configured secret → still disabled (405)."""
    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    monkeypatch.setattr(settings.TENANT_API, "SECRET", None)

    response = client.post(
        "/v3/tenants",
        json=_create_body(generate_nanoid()),
        headers={HEADER: SECRET},
    )
    assert response.status_code == 405, response.text


def test_missing_header_unauthorized(
    client: TestClient,
    enabled: str,  # pyright: ignore[reportUnusedParameter]
):
    """Enabled but no header → 401."""
    response = client.post("/v3/tenants", json=_create_body(generate_nanoid()))
    assert response.status_code == 401, response.text


def test_wrong_header_unauthorized(client: TestClient, enabled: str):
    """Enabled but wrong secret → 401."""
    response = client.post(
        "/v3/tenants",
        json=_create_body(generate_nanoid()),
        headers={HEADER: enabled + "-nope"},
    )
    assert response.status_code == 401, response.text


def test_non_ascii_header_bytes_unauthorized(
    client: TestClient,
    enabled: str,  # pyright: ignore[reportUnusedParameter]
):
    """A raw high-byte header value must 401, never 500.

    compare_digest rejects non-ASCII str with TypeError; the guard compares
    bytes so hostile raw bytes fail closed as a clean auth mismatch. httpx
    blocks non-ASCII header *strings* client-side, so send bytes directly.
    """
    response = client.get(
        f"/v3/tenants/{generate_nanoid()}", headers={HEADER.encode(): b"caf\xe9"}
    )
    assert response.status_code == 401


# ---------------------------------------------------------------------------
# Create: idempotency contract
# ---------------------------------------------------------------------------


def test_create_tenant(client: TestClient, enabled: str):
    """Happy path: a fresh tenant is created with 201 and echoes its fields."""
    tenant_id = generate_nanoid()
    response = client.post(
        "/v3/tenants",
        json=_create_body(tenant_id, tier="dedicated", vector_correlation_id="vec-1"),
        headers={HEADER: enabled},
    )
    assert response.status_code == 201, response.text
    data = response.json()
    assert data["tenant_id"] == tenant_id
    assert "tier" not in data
    assert data["vector_correlation_id"] == "vec-1"
    assert "created_at" in data


def test_create_tenant_idempotent_identical(client: TestClient, enabled: str):
    """Re-POSTing identical fields returns the existing row with 200, not 201."""
    tenant_id = generate_nanoid()
    body = _create_body(tenant_id, tier="shared", vector_correlation_id="vec-2")

    first = client.post("/v3/tenants", json=body, headers={HEADER: enabled})
    assert first.status_code == 201, first.text

    second = client.post("/v3/tenants", json=body, headers={HEADER: enabled})
    assert second.status_code == 200, second.text
    assert second.json()["tenant_id"] == tenant_id
    assert second.json() == first.json()


def test_create_tenant_ignores_tier(client: TestClient, enabled: str):
    """``tier`` is deprecated: a retry that sends another value, or none, still matches."""
    tenant_id = generate_nanoid()

    first = client.post(
        "/v3/tenants",
        json=_create_body(tenant_id, tier="shared"),
        headers={HEADER: enabled},
    )
    assert first.status_code == 201, first.text

    other_tier = client.post(
        "/v3/tenants",
        json=_create_body(tenant_id, tier="dedicated"),
        headers={HEADER: enabled},
    )
    assert other_tier.status_code == 200, other_tier.text

    body = _create_body(tenant_id)
    del body["tier"]
    no_tier = client.post("/v3/tenants", json=body, headers={HEADER: enabled})
    assert no_tier.status_code == 200, no_tier.text
    assert no_tier.json() == first.json()


def test_create_tenant_conflict_key_held_by_another_tenant(
    client: TestClient, enabled: str
):
    """A second tenant cannot take a vector_correlation_id another tenant holds:
    the key names vector-store namespaces, so sharing it would share vectors.
    The 409 names neither tenant, and the second tenant is not created."""
    key = f"vec-{generate_nanoid()}"
    holder, newcomer = generate_nanoid(), generate_nanoid()

    first = client.post(
        "/v3/tenants",
        json=_create_body(holder, vector_correlation_id=key),
        headers={HEADER: enabled},
    )
    assert first.status_code == 201, first.text

    conflict = client.post(
        "/v3/tenants",
        json=_create_body(newcomer, vector_correlation_id=key),
        headers={HEADER: enabled},
    )
    assert conflict.status_code == 409, conflict.text
    assert "another tenant" in conflict.text
    assert holder not in conflict.text
    assert (
        client.get(f"/v3/tenants/{newcomer}", headers={HEADER: enabled}).status_code
        == 404
    )

    # The holder's own identical retry is unaffected: still the idempotent 200.
    retry = client.post(
        "/v3/tenants",
        json=_create_body(holder, vector_correlation_id=key),
        headers={HEADER: enabled},
    )
    assert retry.status_code == 200, retry.text


def test_create_tenant_invalid_id(client: TestClient, enabled: str):
    """A tenant_id violating RESOURCE_NAME_PATTERN (a ':') is a 422."""
    response = client.post(
        "/v3/tenants",
        json=_create_body("bad:id"),
        headers={HEADER: enabled},
    )
    assert response.status_code == 422, response.text


@pytest.mark.parametrize("tenant_id", sorted(TASK_TYPES))
def test_create_tenant_rejects_task_type_ids(
    client: TestClient, enabled: str, tenant_id: str
):
    """A tenant_id equal to a work-unit task type is reserved: 422."""
    response = client.post(
        "/v3/tenants",
        json=_create_body(tenant_id),
        headers={HEADER: enabled},
    )
    assert response.status_code == 422, response.text


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"vector_correlation_id": None},
        {"vector_correlation_id": ""},
        {"vector_correlation_id": "a:b"},
        {"vector_correlation_id": "x" * 129},
    ],
    ids=["missing", "null", "empty", "bad_pattern", "too_long"],
)
def test_create_requires_vector_correlation_id(
    client: TestClient, enabled: str, overrides: dict[str, Any]
):
    """A missing, null, empty, out-of-pattern, or over-length key is a 422 — no row is stored."""
    tenant_id = generate_nanoid()
    body: dict[str, Any] = {"tenant_id": tenant_id, "tier": "dedicated"} | overrides

    response = client.post("/v3/tenants", json=body, headers={HEADER: enabled})
    assert response.status_code == 422, response.text

    missing = client.get(f"/v3/tenants/{tenant_id}", headers={HEADER: enabled})
    assert missing.status_code == 404, missing.text


def test_create_tenant_invalid_tier(client: TestClient, enabled: str):
    """A tier outside the two accepted values ('shared'/'dedicated') is a 422."""
    response = client.post(
        "/v3/tenants",
        json=_create_body(generate_nanoid(), tier="bogus"),
        headers={HEADER: enabled},
    )
    assert response.status_code == 422, response.text


# ---------------------------------------------------------------------------
# Read
# ---------------------------------------------------------------------------


def test_get_tenant(client: TestClient, enabled: str):
    """GET returns the created tenant's fields with 200."""
    tenant_id = generate_nanoid()
    created = client.post(
        "/v3/tenants",
        json=_create_body(tenant_id, tier="shared", vector_correlation_id="vec-3"),
        headers={HEADER: enabled},
    )
    assert created.status_code == 201, created.text

    response = client.get(f"/v3/tenants/{tenant_id}", headers={HEADER: enabled})
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["tenant_id"] == tenant_id
    assert "tier" not in data
    assert data["vector_correlation_id"] == "vec-3"


def test_get_tenant_missing(client: TestClient, enabled: str):
    """GET on an unknown tenant is a 404."""
    response = client.get(f"/v3/tenants/{generate_nanoid()}", headers={HEADER: enabled})
    assert response.status_code == 404, response.text


# ---------------------------------------------------------------------------
# Delete
# ---------------------------------------------------------------------------


def test_delete_empty_tenant(client: TestClient, enabled: str):
    """An empty tenant deletes with 204 and is then gone (404 on GET)."""
    tenant_id = generate_nanoid()
    created = client.post(
        "/v3/tenants",
        json=_create_body(tenant_id),
        headers={HEADER: enabled},
    )
    assert created.status_code == 201, created.text

    deleted = client.delete(f"/v3/tenants/{tenant_id}", headers={HEADER: enabled})
    assert deleted.status_code == 204, deleted.text

    gone = client.get(f"/v3/tenants/{tenant_id}", headers={HEADER: enabled})
    assert gone.status_code == 404, gone.text


def test_delete_default_tenant_forbidden(client: TestClient, enabled: str):
    """The bootstrap 'default' tenant cannot be deleted → 422."""
    response = client.delete(
        f"/v3/tenants/{models.DEFAULT_TENANT_ID}", headers={HEADER: enabled}
    )
    assert response.status_code == 422, response.text


def test_delete_missing_tenant(client: TestClient, enabled: str):
    """DELETE on an unknown tenant is a 404."""
    response = client.delete(
        f"/v3/tenants/{generate_nanoid()}", headers={HEADER: enabled}
    )
    assert response.status_code == 404, response.text


@pytest.mark.asyncio
async def test_delete_non_empty_tenant_conflict(
    client: TestClient, enabled: str, db_session: AsyncSession
):
    """A tenant with a dependent row (a Workspace) refuses deletion with 409.

    The tenant-scoped tables FK ``tenants.tenant_id`` with no ON DELETE action,
    so Postgres refuses the delete and the CRUD layer surfaces it as a conflict.
    """
    tenant_id = generate_nanoid()
    db_session.add(models.Tenant(tenant_id=tenant_id))
    # Workspace.name is unique within a tenant; id defaults to a 21-char nanoid.
    db_session.add(models.Workspace(name=generate_nanoid(), tenant_id=tenant_id))
    await db_session.commit()

    response = client.delete(f"/v3/tenants/{tenant_id}", headers={HEADER: enabled})
    assert response.status_code == 409, response.text

    # The tenant survived the refused delete.
    still_there = client.get(f"/v3/tenants/{tenant_id}", headers={HEADER: enabled})
    assert still_there.status_code == 200, still_there.text


# ---------------------------------------------------------------------------
# PATCH: the registry's one mutation door, and its allowlist
# ---------------------------------------------------------------------------


def _patch(
    client: TestClient, enabled: str, tenant_id: str, body: dict[str, Any]
) -> httpx.Response:
    return client.patch(
        f"/v3/tenants/{tenant_id}", json=body, headers={HEADER: enabled}
    )


def _created(client: TestClient, enabled: str, tenant_id: str) -> dict[str, Any]:
    response = client.post(
        "/v3/tenants", json=_create_body(tenant_id), headers={HEADER: enabled}
    )
    assert response.status_code == 201, response.text
    return response.json()


def test_create_echoes_derivation_paused_false(client: TestClient, enabled: str):
    assert _created(client, enabled, generate_nanoid())["derivation_paused"] is False


def test_create_rejects_a_mutable_field_instead_of_dropping_it(
    client: TestClient, enabled: str
):
    """Seeding a pause is create -> PATCH; a pause passed to create must not vanish."""
    body = _create_body(generate_nanoid()) | {"derivation_paused": True}
    response = client.post("/v3/tenants", json=body, headers={HEADER: enabled})
    assert response.status_code == 422, response.text


def test_patch_pauses_resumes_and_is_idempotent(client: TestClient, enabled: str):
    tenant_id = generate_nanoid()
    _created(client, enabled, tenant_id)

    paused = client.patch(
        f"/v3/tenants/{tenant_id}",
        json={"derivation_paused": True},
        headers={HEADER: enabled},
    )
    assert paused.status_code == 200, paused.text
    assert paused.json()["derivation_paused"] is True
    assert paused.json()["tenant_id"] == tenant_id

    # Retrying callers re-assert: the held value is a 200, not a 409.
    again = client.patch(
        f"/v3/tenants/{tenant_id}",
        json={"derivation_paused": True},
        headers={HEADER: enabled},
    )
    assert again.status_code == 200, again.text
    assert again.json() == paused.json()

    # The read path sees it, and the create contract still holds.
    assert (
        client.get(f"/v3/tenants/{tenant_id}", headers={HEADER: enabled}).json()[
            "derivation_paused"
        ]
        is True
    )
    retry_create = client.post(
        "/v3/tenants", json=_create_body(tenant_id), headers={HEADER: enabled}
    )
    assert retry_create.status_code == 200, retry_create.text

    resumed = client.patch(
        f"/v3/tenants/{tenant_id}",
        json={"derivation_paused": False},
        headers={HEADER: enabled},
    )
    assert resumed.status_code == 200, resumed.text
    assert resumed.json()["derivation_paused"] is False


@pytest.mark.asyncio
async def test_patch_vector_correlation_id_is_set_once(
    client: TestClient, enabled: str, db_session: AsyncSession
):
    """vector_correlation_id is set-once: NULL -> value is 200, value -> the same
    value is idempotent 200, value -> a different value is 409, and it is still
    refused a null or out-of-pattern value like every other allowlisted field.

    Create requires the field, so the route cannot produce a NULL-keyed row;
    this seeds one directly — the shape a tenant registered before the control
    plane sent keys would have.
    """
    tenant_id = generate_nanoid()
    db_session.add(models.Tenant(tenant_id=tenant_id))
    await db_session.commit()

    def current() -> dict[str, Any]:
        return client.get(f"/v3/tenants/{tenant_id}", headers={HEADER: enabled}).json()

    v = f"vec-{generate_nanoid()}"
    w = f"vec-{generate_nanoid()}"

    first = _patch(client, enabled, tenant_id, {"vector_correlation_id": v})
    assert first.status_code == 200, first.text
    assert first.json()["vector_correlation_id"] == v
    assert current()["vector_correlation_id"] == v

    # Re-asserting the value the row already holds is idempotent.
    again = _patch(client, enabled, tenant_id, {"vector_correlation_id": v})
    assert again.status_code == 200, again.text
    assert again.json()["vector_correlation_id"] == v

    # A different value is refused outright — the key never changes once set.
    conflict = _patch(client, enabled, tenant_id, {"vector_correlation_id": w})
    assert conflict.status_code == 409, conflict.text
    assert current()["vector_correlation_id"] == v

    # Still refused a null or out-of-pattern value, like every other field.
    assert (
        _patch(client, enabled, tenant_id, {"vector_correlation_id": None}).status_code
        == 422
    )
    assert (
        _patch(
            client, enabled, tenant_id, {"vector_correlation_id": "bad:pattern"}
        ).status_code
        == 422
    )

    # One body may set both allowlisted fields at once.
    combined = _patch(
        client,
        enabled,
        tenant_id,
        {"derivation_paused": True, "vector_correlation_id": v},
    )
    assert combined.status_code == 200, combined.text
    assert combined.json()["derivation_paused"] is True
    assert combined.json()["vector_correlation_id"] == v

    # A body that trips the 409 applies nothing — the pause beside the bad key
    # is not half-committed. Otherwise a control plane retrying a repair could
    # flip a pause it never meant to.
    half = _patch(
        client,
        enabled,
        tenant_id,
        {"derivation_paused": False, "vector_correlation_id": w},
    )
    assert half.status_code == 409, half.text
    after = current()
    assert after["derivation_paused"] is True
    assert after["vector_correlation_id"] == v


@pytest.mark.asyncio
async def test_patch_vector_correlation_id_held_by_another_tenant_is_409(
    client: TestClient, enabled: str, db_session: AsyncSession
):
    """Setting a NULL key to one another tenant already holds is a 409, not a
    500, and leaves the row unchanged; two tenants may both still be NULL."""
    holder = generate_nanoid()
    key = _created(client, enabled, holder)["vector_correlation_id"]

    unset_a, unset_b = generate_nanoid(), generate_nanoid()
    db_session.add_all(
        [
            models.Tenant(tenant_id=unset_a),
            models.Tenant(tenant_id=unset_b),
        ]
    )
    await db_session.commit()

    conflict = _patch(client, enabled, unset_a, {"vector_correlation_id": key})
    assert conflict.status_code == 409, conflict.text
    assert holder not in conflict.text
    unchanged = client.get(f"/v3/tenants/{unset_a}", headers={HEADER: enabled})
    assert unchanged.json()["vector_correlation_id"] is None


def test_patch_unknown_tenant_is_404(client: TestClient, enabled: str):
    response = client.patch(
        f"/v3/tenants/{generate_nanoid()}",
        json={"derivation_paused": True},
        headers={HEADER: enabled},
    )
    assert response.status_code == 404, response.text


@pytest.mark.parametrize(
    "body",
    [
        {"tier": "enterprise"},
        {"tenant_id": "someone-else"},
        {"created_at": "2026-01-01T00:00:00Z"},
        {"derivation_paused": True, "tier": "enterprise"},
        {},
        {"derivation_paused": None},
    ],
    ids=[
        "tier",
        "tenant_id",
        "created_at",
        "mixed",
        "empty",
        "null",
    ],
)
def test_patch_rejects_everything_outside_the_allowlist(
    client: TestClient, enabled: str, body: dict[str, Any]
):
    """Anything outside the allowlist is a 422, and a mixed body is refused whole.

    ``vector_correlation_id``'s own 409-on-change half lives in
    ``test_patch_vector_correlation_id_is_set_once`` — it IS on the allowlist,
    just with set-once semantics instead of full mutability. Refusing a mixed
    body whole rather than partially applying it matters: otherwise a client
    could learn that a pause "worked" while its tier change was dropped.
    """
    tenant_id = generate_nanoid()
    before = _created(client, enabled, tenant_id)

    response = client.patch(
        f"/v3/tenants/{tenant_id}", json=body, headers={HEADER: enabled}
    )
    assert response.status_code == 422, response.text

    after = client.get(f"/v3/tenants/{tenant_id}", headers={HEADER: enabled}).json()
    assert after == before


def test_patch_requires_the_service_secret(client: TestClient, enabled: str):
    # enabled must be set up after client: the startup validator refuses to boot
    # with MULTI_TENANT on and auth off, and a usefixtures mark would run first.
    del enabled
    response = client.patch(
        f"/v3/tenants/{generate_nanoid()}", json={"derivation_paused": True}
    )
    assert response.status_code == 401, response.text


# ---------------------------------------------------------------------------
# GET ?derivation_paused=true: the control plane's reconciliation read
# ---------------------------------------------------------------------------


def _paused_ids(client: TestClient, enabled: str) -> list[str]:
    response = client.get(
        "/v3/tenants",
        params={"derivation_paused": "true"},
        headers={HEADER: enabled},
    )
    assert response.status_code == 200, response.text
    return response.json()["tenant_ids"]


def test_list_paused_tracks_the_patched_bit(client: TestClient, enabled: str):
    # Other tests' tenants rows outlive them, so assert membership, not the whole list.
    paused_id, live_id = generate_nanoid(), generate_nanoid()
    _created(client, enabled, paused_id)
    _created(client, enabled, live_id)
    client.patch(
        f"/v3/tenants/{paused_id}",
        json={"derivation_paused": True},
        headers={HEADER: enabled},
    )

    listed = _paused_ids(client, enabled)
    assert paused_id in listed
    assert live_id not in listed
    assert listed == sorted(listed)

    client.patch(
        f"/v3/tenants/{paused_id}",
        json={"derivation_paused": False},
        headers={HEADER: enabled},
    )
    assert paused_id not in _paused_ids(client, enabled)


@pytest.mark.parametrize(
    "params",
    [{}, {"derivation_paused": "false"}],
    ids=["no-filter", "false"],
)
def test_list_requires_the_paused_filter(
    client: TestClient, enabled: str, params: dict[str, str]
):
    """Not a general tenant listing: the one supported filter is required."""
    response = client.get("/v3/tenants", params=params, headers={HEADER: enabled})
    assert response.status_code == 422, response.text


def test_list_requires_the_service_secret(client: TestClient, enabled: str):
    # enabled must be set up after client: the startup validator refuses to boot
    # with MULTI_TENANT on and auth off, and a usefixtures mark would run first.
    del enabled
    response = client.get("/v3/tenants", params={"derivation_paused": "true"})
    assert response.status_code == 401, response.text


# ---------------------------------------------------------------------------
# Purge: the fence, the status read, and the final delete
# ---------------------------------------------------------------------------


def _purge(client: TestClient, enabled: str, tenant_id: str) -> httpx.Response:
    return client.post(f"/v3/tenants/{tenant_id}/purge", headers={HEADER: enabled})


def _purge_status(client: TestClient, enabled: str, tenant_id: str) -> dict[str, Any]:
    response = client.get(f"/v3/tenants/{tenant_id}/purge", headers={HEADER: enabled})
    assert response.status_code == 200, response.text
    return response.json()


async def _finish_purge(db_session: AsyncSession, tenant_id: str) -> None:
    """Stand in for the purge reconciler's last step."""
    await db_session.execute(
        update(models.Tenant)
        .where(models.Tenant.tenant_id == tenant_id)
        .values(purge_completed_at=func.now())
    )
    await db_session.execute(
        update(models.TenantPurgeNamespace)
        .where(models.TenantPurgeNamespace.tenant_id == tenant_id)
        .values(deleted_at=func.now())
    )
    await db_session.commit()


async def _seed_active_session(db_session: AsyncSession, tenant_id: str) -> str:
    """A claim row (a table with no FK to tenants) for the tenant; returns its key."""
    key = f"{tenant_id}:{generate_nanoid()}"
    db_session.add(models.ActiveQueueSession(work_unit_key=key, tenant_id=tenant_id))
    return key


def test_purge_sets_the_fence_pauses_and_is_idempotent(
    client: TestClient, enabled: str
):
    tenant_id = generate_nanoid()
    _created(client, enabled, tenant_id)

    first = _purge(client, enabled, tenant_id)
    assert first.status_code == 202, first.text
    status = first.json()
    assert status["tenant_id"] == tenant_id
    assert status["requested_at"] is not None
    assert status["completed_at"] is None
    # Nothing has been purged yet, but the reconciler hasn't finished either.
    assert status["done"] is False

    tenant = client.get(f"/v3/tenants/{tenant_id}", headers={HEADER: enabled}).json()
    assert tenant["derivation_paused"] is True
    assert tenant["purge_requested_at"] == status["requested_at"]

    # A repeat keeps the first request time.
    again = _purge(client, enabled, tenant_id)
    assert again.status_code == 202, again.text
    assert again.json()["requested_at"] == status["requested_at"]


def test_purge_unknown_tenant_is_404(client: TestClient, enabled: str):
    assert _purge(client, enabled, generate_nanoid()).status_code == 404
    response = client.get(
        f"/v3/tenants/{generate_nanoid()}/purge", headers={HEADER: enabled}
    )
    assert response.status_code == 404, response.text


def test_purge_default_tenant_forbidden(client: TestClient, enabled: str):
    response = _purge(client, enabled, models.DEFAULT_TENANT_ID)
    assert response.status_code == 422, response.text


def test_purge_requires_the_service_secret(client: TestClient, enabled: str):
    tenant_id = generate_nanoid()
    _created(client, enabled, tenant_id)
    assert client.post(f"/v3/tenants/{tenant_id}/purge").status_code == 401
    assert client.get(f"/v3/tenants/{tenant_id}/purge").status_code == 401


def test_status_of_a_tenant_never_purged(client: TestClient, enabled: str):
    tenant_id = generate_nanoid()
    _created(client, enabled, tenant_id)

    status = _purge_status(client, enabled, tenant_id)
    assert status["requested_at"] is None
    assert status["done"] is False


@pytest.mark.asyncio
async def test_status_counts_only_the_purged_tenants_rows(
    client: TestClient, enabled: str, db_session: AsyncSession
):
    """Rows are counted per table, including tables with no FK to tenants, and
    a second tenant with colliding names is never counted."""
    purged, other = generate_nanoid(), generate_nanoid()
    shared_name = generate_nanoid()
    for tenant_id in (purged, other):
        db_session.add(models.Tenant(tenant_id=tenant_id))
        await db_session.flush()
        db_session.add(models.Workspace(name=shared_name, tenant_id=tenant_id))
        await _seed_active_session(db_session, tenant_id)
    db_session.add(models.TenantPurgeNamespace(tenant_id=purged, namespace="ns-a"))
    await db_session.commit()

    assert _purge(client, enabled, purged).status_code == 202
    status = _purge_status(client, enabled, purged)
    assert status["rows_remaining"] == {"active_queue_sessions": 1, "workspaces": 1}
    assert status["namespaces_remaining"] == 1


@pytest.mark.asyncio
async def test_status_counts_stop_at_the_cap(
    client: TestClient,
    enabled: str,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(tenant_crud, "PURGE_STATUS_COUNT_CAP", 2)
    tenant_id = generate_nanoid()
    db_session.add(models.Tenant(tenant_id=tenant_id))
    await db_session.flush()
    for _ in range(3):
        await _seed_active_session(db_session, tenant_id)
    await db_session.commit()

    status = _purge_status(client, enabled, tenant_id)
    assert status["rows_remaining"] == {"active_queue_sessions": 2}


def test_patch_cannot_resume_derivation_of_a_purging_tenant(
    client: TestClient, enabled: str
):
    tenant_id = generate_nanoid()
    _created(client, enabled, tenant_id)
    assert _purge(client, enabled, tenant_id).status_code == 202

    resumed = _patch(client, enabled, tenant_id, {"derivation_paused": False})
    assert resumed.status_code == 409, resumed.text
    # Re-asserting the pause is still the idempotent 200.
    paused = _patch(client, enabled, tenant_id, {"derivation_paused": True})
    assert paused.status_code == 200, paused.text


@pytest.mark.asyncio
async def test_delete_waits_for_every_part_of_done(
    client: TestClient, enabled: str, db_session: AsyncSession
):
    """Each condition of done holds up the final delete on its own: the
    reconciler's completion marker, a row in a table with no FK to tenants
    (which the FK refusal alone would miss), and a namespace not yet deleted."""
    tenant_id = generate_nanoid()
    db_session.add(models.Tenant(tenant_id=tenant_id))
    await db_session.flush()
    session_key = await _seed_active_session(db_session, tenant_id)
    db_session.add(models.TenantPurgeNamespace(tenant_id=tenant_id, namespace="ns-a"))
    await db_session.commit()
    assert _purge(client, enabled, tenant_id).status_code == 202

    def delete() -> httpx.Response:
        return client.delete(f"/v3/tenants/{tenant_id}", headers={HEADER: enabled})

    # 1. Not yet marked complete.
    assert delete().status_code == 409

    # 2. Marked complete, namespaces deleted, but a no-FK row remains.
    await _finish_purge(db_session, tenant_id)
    assert _purge_status(client, enabled, tenant_id)["done"] is False
    assert delete().status_code == 409

    # 3. Rows gone, marked complete, but a namespace is not yet deleted.
    await db_session.execute(
        sa_delete(models.ActiveQueueSession).where(
            models.ActiveQueueSession.work_unit_key == session_key
        )
    )
    db_session.add(models.TenantPurgeNamespace(tenant_id=tenant_id, namespace="ns-b"))
    await db_session.commit()
    status = _purge_status(client, enabled, tenant_id)
    assert status["namespaces_remaining"] == 1
    assert status["done"] is False
    assert delete().status_code == 409

    # 4. Nothing left.
    await _finish_purge(db_session, tenant_id)
    status = _purge_status(client, enabled, tenant_id)
    assert status == {
        "tenant_id": tenant_id,
        "requested_at": status["requested_at"],
        "completed_at": status["completed_at"],
        "rows_remaining": {},
        "namespaces_remaining": 0,
        "done": True,
    }
    assert delete().status_code == 204
    gone = client.get(f"/v3/tenants/{tenant_id}/purge", headers={HEADER: enabled})
    assert gone.status_code == 404, gone.text


@pytest.mark.asyncio
async def test_a_tenant_never_purged_deletes_without_a_status_check(
    client: TestClient, enabled: str
):
    tenant_id = generate_nanoid()
    _created(client, enabled, tenant_id)
    deleted = client.delete(f"/v3/tenants/{tenant_id}", headers={HEADER: enabled})
    assert deleted.status_code == 204, deleted.text


def test_patch_cannot_set_a_vector_key_on_a_purging_tenant(
    client: TestClient, enabled: str
):
    """A key set mid-purge would name namespaces the purge recorded nothing for."""
    tenant_id = generate_nanoid()
    response = client.post(
        "/v3/tenants",
        json={"tenant_id": tenant_id, "vector_correlation_id": f"vec-{tenant_id}"},
        headers={HEADER: enabled},
    )
    assert response.status_code == 201, response.text
    assert _purge(client, enabled, tenant_id).status_code == 202

    same_key = _patch(
        client, enabled, tenant_id, {"vector_correlation_id": f"vec-{tenant_id}"}
    )
    assert same_key.status_code == 409, same_key.text


def test_status_tracks_every_table_with_a_tenant_id():
    """Coverage, not a list: every table carrying tenant_id is counted, so a new
    one holds up the final delete without being registered anywhere."""
    tracked = {table.name for table in tenant_crud.purge_tracked_tables()}
    expected = {
        table.name
        for table in Base.metadata.tables.values()
        if "tenant_id" in table.columns
    } - tenant_crud._NOT_TENANT_DATA  # pyright: ignore[reportPrivateUsage]
    assert tracked == expected
    # The tables the FK refusal cannot see are the reason the status check exists.
    assert {"queue", "active_queue_sessions", "queue_item_batches"} <= tracked
