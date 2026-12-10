"""The purge fence: once a tenant's purge is requested, nothing does work for it.

Four places hold it: the API (``require_auth`` via ``utils.tenant_fence``), the
deriver's claim and in-unit fetches (``crud.deriver.not_paused_clause``), and the
cross-tenant sweeps that find work by scanning rows (``crud.tenant.live_tenant_clause``).
"""

from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient
from nanoid import generate as generate_nanoid
from sqlalchemy import func, null, select
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.config import settings
from src.crud.ingest_refresh import refresh_due_clause
from src.crud.tenant import live_tenant_clause
from src.deriver.ingest_enqueue import sweep_due_clause
from src.deriver.queue_manager import QueueManager
from src.dreamer import dream_due
from src.reconciler import sync_vectors
from src.security import JWTParams, create_jwt
from src.utils import tenant_fence
from tests.deriver.conftest import SeedWorkUnit


async def _register(db: AsyncSession, *, purging: bool) -> str:
    """A tenants row with an id unique to this test (the rows outlive the table clear)."""
    tenant_id = f"t-fence-{generate_nanoid(size=8)}"
    db.add(
        models.Tenant(
            tenant_id=tenant_id,
            derivation_paused=purging,
            purge_requested_at=func.now() if purging else None,
        )
    )
    await db.commit()
    return tenant_id


# ---------------------------------------------------------------------------
# The claim
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_purging_tenants_work_never_claims_even_exempt_work(
    db_session: AsyncSession,
    seed_work_unit: SeedWorkUnit,
    batch_gate_settings: Callable[..., None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    batch_gate_settings(workers=10)
    purging = await _register(db_session, purging=True)
    live = await _register(db_session, purging=False)
    for tenant_id in (purging, live):
        await seed_work_unit(
            f"{tenant_id}:deletion:workspace:session:resource",
            task_type="deletion",
            tenant_id=tenant_id,
            with_messages=False,
        )
        await seed_work_unit(
            f"{tenant_id}:webhook:workspace",
            task_type="webhook",
            tenant_id=tenant_id,
            with_messages=False,
        )

    claimed = await QueueManager().get_and_claim_work_units()

    assert set(claimed) == {
        f"{live}:deletion:workspace:session:resource",
        f"{live}:webhook:workspace",
    }


@pytest.mark.asyncio
async def test_work_for_a_tenant_with_no_row_never_claims(
    db_session: AsyncSession,
    seed_work_unit: SeedWorkUnit,
    batch_gate_settings: Callable[..., None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A follow-up enqueued by a unit that outlived its tenant's deletion has
    no tenants row behind it (queue's tenant_id has no FK), and must not run."""
    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    batch_gate_settings(workers=10)
    gone = f"t-gone-{generate_nanoid(size=8)}"
    live = await _register(db_session, purging=False)
    for tenant_id in (gone, live):
        await seed_work_unit(
            f"{tenant_id}:webhook:workspace",
            task_type="webhook",
            tenant_id=tenant_id,
            with_messages=False,
        )

    claimed = await QueueManager().get_and_claim_work_units()

    assert set(claimed) == {f"{live}:webhook:workspace"}


@pytest.mark.asyncio
async def test_tenant_less_rows_are_never_fenced(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The purge itself runs in the tenant-less lane."""
    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    assert (await db_session.execute(select(live_tenant_clause(null())))).scalar()


def test_the_fence_is_inert_flag_off() -> None:
    assert str(live_tenant_clause(models.QueueItem.tenant_id)) == "true"


# ---------------------------------------------------------------------------
# The sweeps
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "clause",
    [refresh_due_clause, sweep_due_clause],
    ids=["organize-refresh", "ingest-sweep"],
)
def test_the_enqueueing_sweeps_skip_purging_tenants(
    clause: Callable[[], Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    assert "purge_requested_at" in str(clause())


class _CapturingDb:
    """Records the statements a function runs and answers each with no rows."""

    def __init__(self) -> None:
        self.statements: list[str] = []

    async def execute(self, statement: Any, *_args: Any, **_kwargs: Any) -> Any:
        self.statements.append(str(statement))

        class _Empty:
            def all(self) -> list[Any]:
                return []

            def scalars(self) -> "_Empty":
                return self

        return _Empty()

    async def scalar(self, statement: Any, *_args: Any, **_kwargs: Any) -> Any:
        self.statements.append(str(statement))
        return None


@pytest.mark.asyncio
async def test_the_dream_poll_skips_purging_tenants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    monkeypatch.setattr(settings.DREAM, "ENABLED", True)
    db = _CapturingDb()
    await dream_due.list_due_dreams(db)  # pyright: ignore[reportArgumentType]
    assert "purge_requested_at" in db.statements[0]


@pytest.mark.asyncio
async def test_vector_sync_skips_purging_tenants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A purging tenant's pending embeddings neither schedule a sync nor get synced."""
    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    db = _CapturingDb()
    await sync_vectors.has_pending_work(db)  # pyright: ignore[reportArgumentType]
    await sync_vectors._get_documents_needing_sync(db)  # pyright: ignore[reportPrivateUsage, reportArgumentType]
    await sync_vectors._get_message_embeddings_needing_sync(db)  # pyright: ignore[reportPrivateUsage, reportArgumentType]
    pending_checks = [s for s in db.statements if "sync_state" in s]
    assert pending_checks
    assert all("purge_requested_at" in s for s in pending_checks)


# ---------------------------------------------------------------------------
# The API
# ---------------------------------------------------------------------------


def _as_tenant_admin(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tenant_id: str
) -> None:
    monkeypatch.setattr(settings.AUTH, "USE_AUTH", True)
    monkeypatch.setattr(settings.AUTH, "JWT_SECRET", "test-secret")
    client.headers["Authorization"] = (
        f"Bearer {create_jwt(JWTParams(ad=True, tn=tenant_id))}"
    )


@pytest.mark.asyncio
async def test_a_purging_tenants_token_stops_working(
    client: TestClient, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    tenant_fence.reset_tenant_fence()
    purging = await _register(db_session, purging=True)
    live = await _register(db_session, purging=False)

    _as_tenant_admin(client, monkeypatch, purging)
    refused = client.post("/v3/keys", params={"workspace_id": "ws"})
    assert refused.status_code == 404, refused.text

    _as_tenant_admin(client, monkeypatch, live)
    allowed = client.post("/v3/keys", params={"workspace_id": "ws"})
    assert allowed.status_code == 200, allowed.text


@pytest.mark.asyncio
async def test_the_api_fence_lags_by_at_most_its_ttl(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A copy younger than the TTL is served as is; the settle window covers the lag."""
    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    monkeypatch.setattr(settings.TENANT_API, "PURGE_FENCE_TTL_SECONDS", 3600)
    tenant_fence.reset_tenant_fence()
    tenant_id = await _register(db_session, purging=False)
    assert await tenant_fence.is_tenant_refused(tenant_id) is False

    tenant = await db_session.get(models.Tenant, tenant_id)
    assert tenant is not None
    tenant.purge_requested_at = func.now()
    await db_session.commit()

    assert await tenant_fence.is_tenant_refused(tenant_id) is False
    monkeypatch.setattr(settings.TENANT_API, "PURGE_FENCE_TTL_SECONDS", 0)
    assert await tenant_fence.is_tenant_refused(tenant_id) is True
    tenant_fence.reset_tenant_fence()


@pytest.mark.asyncio
async def test_the_api_fence_is_inert_flag_off() -> None:
    assert await tenant_fence.is_tenant_refused("anything") is False


# ---------------------------------------------------------------------------
# The API: unregistered tenants, including ones already deleted
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_unregistered_tenants_token_is_refused(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tenant whose deletion finished (no row) answers 404, not the 409s and
    empty 200s its foreign-key refusals would otherwise produce."""
    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    tenant_fence.reset_tenant_fence()
    _as_tenant_admin(client, monkeypatch, f"t-gone-{generate_nanoid(size=8)}")

    for method, path, body in [
        ("POST", "/v3/workspaces", {"id": "ws"}),
        ("POST", "/v3/workspaces/ws/peers/list", {}),
        ("POST", "/v3/workspaces/ws/search", {"query": "q"}),
    ]:
        response = client.request(method, path, json=body)
        assert response.status_code == 404, (path, response.text)


@pytest.mark.asyncio
async def test_a_tenant_registered_after_a_miss_is_served_at_once(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Misses are not cached, so a stale process never refuses a new tenant."""
    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    tenant_fence.reset_tenant_fence()
    tenant_id = f"t-new-{generate_nanoid(size=8)}"
    assert await tenant_fence.is_tenant_refused(tenant_id) is True

    db_session.add(models.Tenant(tenant_id=tenant_id))
    await db_session.commit()

    assert await tenant_fence.is_tenant_refused(tenant_id) is False


@pytest.mark.asyncio
async def test_the_registered_memo_is_bounded(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    monkeypatch.setattr(tenant_fence, "REGISTERED_MEMO_MAX", 2)
    tenant_fence.reset_tenant_fence()
    tenant_ids = [await _register(db_session, purging=False) for _ in range(3)]

    for tenant_id in tenant_ids:
        assert await tenant_fence.is_tenant_refused(tenant_id) is False

    # The oldest was evicted; the two most recent remain.
    assert list(tenant_fence._registered) == tenant_ids[1:]  # pyright: ignore[reportPrivateUsage]
    tenant_fence.reset_tenant_fence()


@pytest.mark.asyncio
async def test_a_deleted_tenant_is_refused_once_its_memo_entry_expires(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bounded staleness the memo allows after a tenant's row is removed."""
    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    tenant_fence.reset_tenant_fence()
    tenant_id = await _register(db_session, purging=False)
    assert await tenant_fence.is_tenant_refused(tenant_id) is False

    tenant = await db_session.get(models.Tenant, tenant_id)
    assert tenant is not None
    await db_session.delete(tenant)
    await db_session.commit()

    assert await tenant_fence.is_tenant_refused(tenant_id) is False  # memoized
    monkeypatch.setattr(tenant_fence, "REGISTERED_MEMO_TTL_SECONDS", 0)
    assert await tenant_fence.is_tenant_refused(tenant_id) is True
    tenant_fence.reset_tenant_fence()
