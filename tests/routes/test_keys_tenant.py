"""POST /v3/keys under MULTI_TENANT: a minted key carries the minting admin's tenant."""

import pytest
from fastapi.security import HTTPAuthorizationCredentials
from fastapi.testclient import TestClient
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.config import settings
from src.security import JWTParams, auth, create_jwt, verify_jwt


def _as_admin(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, *, tn: str | None
) -> TestClient:
    monkeypatch.setattr(settings.AUTH, "USE_AUTH", True)
    monkeypatch.setattr(settings.AUTH, "JWT_SECRET", "test-secret")
    client.headers["Authorization"] = f"Bearer {create_jwt(JWTParams(ad=True, tn=tn))}"
    return client


@pytest.mark.asyncio
async def test_multi_tenant_key_carries_the_callers_tenant_and_authenticates(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, db_session: AsyncSession
):
    """Under MULTI_TENANT auth rejects a tenant-less token, so the minted key must
    carry the minting admin's tenant to be usable at all."""
    # The tenant fence refuses tokens for an unregistered tenant.
    await db_session.execute(
        pg_insert(models.Tenant).values(tenant_id="tenant-t").on_conflict_do_nothing()
    )
    await db_session.commit()
    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    _as_admin(client, monkeypatch, tn="tenant-t")

    response = client.post("/v3/keys", params={"workspace_id": "ws-t"})

    assert response.status_code == 200, response.text
    key = response.json()["key"]
    assert verify_jwt(key).tn == "tenant-t"
    params = await auth(
        credentials=HTTPAuthorizationCredentials(scheme="Bearer", credentials=key),
        workspace_name="ws-t",
    )
    assert params.tn == "tenant-t"


def test_single_tenant_key_carries_no_tenant(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    """Flag off the key carries no tenant claim, even when the minting admin's
    token has one."""
    monkeypatch.setattr(settings, "MULTI_TENANT", False)
    _as_admin(client, monkeypatch, tn="tenant-t")

    response = client.post("/v3/keys", params={"workspace_id": "ws-t"})

    assert response.status_code == 200, response.text
    # Assert the claims, not the encoded token: JWTParams.t defaults to a
    # second-truncated utc_now_iso(), so comparing two independently minted tokens
    # fails whenever the two mints straddle a second boundary.
    minted = verify_jwt(response.json()["key"])
    assert minted.tn is None
    assert minted.w == "ws-t"
