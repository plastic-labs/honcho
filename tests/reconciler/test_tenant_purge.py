"""The tenant purge reconciler — see src/reconciler/tenant_purge.py."""

import datetime
from dataclasses import dataclass
from typing import Any, Literal

import pytest
from nanoid import generate as generate_nanoid
from sqlalchemy import func, update
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.cache.client import cache, cache_key_namespace
from src.config import settings
from src.crud import tenant as tenant_crud
from src.db import Base, tenant_context
from src.dependencies import service_db
from src.reconciler import tenant_purge
from src.reconciler.scheduler import RECONCILER_TASKS
from src.vector_store import tenant_namespace

WS, PEER_A, PEER_B, SESSION = "same-ws", "alice", "bob", "same-session"


class FakeVectorStore:
    """Names namespaces like the real stores (prefix-led) and records deletes."""

    def __init__(self) -> None:
        self.deleted: list[str] = []

    async def get_vector_namespace(
        self,
        namespace_type: Literal["document", "message"],
        workspace_name: str,
        observer: str | None = None,
        observed: str | None = None,
        *,
        prefix: str | None = None,
    ) -> str:
        parts = [prefix, namespace_type, workspace_name, observer, observed]
        return ".".join(part for part in parts if part)

    async def delete_namespace(self, namespace: str) -> None:
        self.deleted.append(namespace)


@pytest.fixture
def vectors(monkeypatch: pytest.MonkeyPatch) -> FakeVectorStore:
    store = FakeVectorStore()
    monkeypatch.setattr(tenant_purge, "get_external_vector_store", lambda: store)
    tenant_namespace.reset_prefix_cache()
    return store


@pytest.fixture
def multi_tenant(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    # A purge requested a minute ago has already settled at 1 s.
    monkeypatch.setattr(settings.TENANT_API, "PURGE_SETTLE_SECONDS", 1)


async def _seed_tenant(
    db: AsyncSession, tenant_id: str, *, purge: bool, member: str = PEER_A
) -> None:
    """One of everything a tenant owns, under names shared by both tenants."""
    requested = (
        datetime.datetime.now(datetime.UTC) - datetime.timedelta(minutes=1)
        if purge
        else None
    )
    db.add(
        models.Tenant(
            tenant_id=tenant_id,
            vector_correlation_id=f"vec-{tenant_id}",
            purge_requested_at=requested,
            derivation_paused=purge,
        )
    )
    await db.flush()
    db.add(models.Workspace(tenant_id=tenant_id, name=WS))
    await db.flush()
    db.add_all(
        [
            models.Peer(tenant_id=tenant_id, workspace_name=WS, name=PEER_A),
            models.Peer(tenant_id=tenant_id, workspace_name=WS, name=PEER_B),
            models.Session(tenant_id=tenant_id, workspace_name=WS, name=SESSION),
            models.WebhookEndpoint(
                tenant_id=tenant_id, workspace_name=WS, url="https://example.com/h"
            ),
        ]
    )
    await db.flush()
    db.add(
        models.SessionPeer(
            tenant_id=tenant_id,
            workspace_name=WS,
            session_name=SESSION,
            peer_name=member,
        )
    )
    message = models.Message(
        tenant_id=tenant_id,
        workspace_name=WS,
        session_name=SESSION,
        peer_name=PEER_A,
        content="hello",
        seq_in_session=1,
    )
    collection = models.Collection(
        tenant_id=tenant_id, workspace_name=WS, observer=PEER_A, observed=PEER_B
    )
    db.add_all([message, collection])
    await db.flush()
    documents = [
        models.Document(
            tenant_id=tenant_id,
            workspace_name=WS,
            observer=PEER_A,
            observed=PEER_B,
            content=f"conclusion {i}",
            session_name=SESSION,
        )
        for i in range(2)
    ]
    db.add_all(documents)
    await db.flush()
    db.add_all(
        [
            models.MessageEmbedding(
                tenant_id=tenant_id,
                workspace_name=WS,
                session_name=SESSION,
                peer_name=PEER_A,
                message_id=message.public_id,
                content="hello",
            ),
            models.DocumentSource(
                tenant_id=tenant_id,
                workspace_name=WS,
                derived_id=documents[1].id,
                source_id=documents[0].id,
            ),
            models.ConclusionSourceMessage(
                tenant_id=tenant_id,
                workspace_name=WS,
                conclusion_id=documents[0].id,
                message_id=message.public_id,
            ),
        ]
    )
    run_id = generate_nanoid()
    db.add(
        models.DreamRun(
            tenant_id=tenant_id,
            id=run_id,
            workspace_name=WS,
            observer=PEER_A,
            observed=PEER_B,
        )
    )
    receipt = models.WriteReceipt(
        tenant_id=tenant_id, workspace_name=WS, session_id=generate_nanoid()
    )
    db.add(receipt)
    await db.flush()
    db.add_all(
        [
            models.DreamRunChange(
                tenant_id=tenant_id, run_id=run_id, workspace_name=WS, kind="created"
            ),
            models.WriteReceiptEntry(
                tenant_id=tenant_id,
                receipt_id=receipt.id,
                kind="summary_short",
                message_id=message.id,
            ),
            models.QueueItem(
                tenant_id=tenant_id,
                work_unit_key=f"{tenant_id}:summary:{WS}:{SESSION}",
                task_type="summary",
                payload={},
                workspace_name=WS,
            ),
            models.ActiveQueueSession(
                tenant_id=tenant_id,
                work_unit_key=f"{tenant_id}:summary:{WS}:{SESSION}",
            ),
        ]
    )
    await db.commit()


@pytest.fixture
def tenants() -> tuple[str, str]:
    """(purged, kept): fresh ids per test, because tenant rows outlive tests."""
    suffix = generate_nanoid(size=8)
    return f"purge-{suffix}", f"keep-{suffix}"


async def _seed_both(db: AsyncSession, tenants: tuple[str, str]) -> None:
    purged, kept = tenants
    await _seed_tenant(db, purged, purge=True)
    # ai: the test database's dedicated schema keeps a tenant-less unique key on
    # session_peers, so the kept tenant's membership uses the other peer.
    await _seed_tenant(db, kept, purge=False, member=PEER_B)


@dataclass
class _State:
    gone: bool
    remaining: list[str]


async def _state(tenant_id: str) -> _State:
    """Whether the tenant row is gone, and which tables still hold its data."""
    async with service_db("test.purge_state", read_only=True) as db:
        tenant = await db.get(models.Tenant, tenant_id)
        remaining = await tenant_crud.tenant_data_remaining(db, tenant_id)
    return _State(gone=tenant is None, remaining=sorted(remaining))


async def _cache_set(tenant_id: str, key: str) -> None:
    token = tenant_context.set(tenant_id)
    try:
        await cache.set(cache_key_namespace() + key, "v")
    finally:
        tenant_context.reset(token)


async def _cache_get(tenant_id: str, key: str) -> Any:
    token = tenant_context.set(tenant_id)
    try:
        return await cache.get(cache_key_namespace() + key)
    finally:
        tenant_context.reset(token)


@pytest.mark.asyncio
async def test_purge_deletes_one_tenant_and_nothing_else(
    db_session: AsyncSession,
    tenants: tuple[str, str],
    vectors: FakeVectorStore,
    multi_tenant: None,  # pyright: ignore[reportUnusedParameter]
):
    await _seed_both(db_session, tenants)
    purged, kept = tenants
    kept_before = await _state(kept)
    for tenant_id in (purged, kept):
        await _cache_set(tenant_id, ":v2:workspace:same-ws")

    result = await tenant_purge.run_tenant_purge_cycle()

    assert result.tenants_completed == 1
    purged_state = await _state(purged)
    assert purged_state.remaining == []
    assert purged_state.gone
    # One message namespace for the workspace, one document namespace per collection.
    assert sorted(vectors.deleted) == [
        f"vec-{purged}.document.{WS}.{PEER_A}.{PEER_B}",
        f"vec-{purged}.message.{WS}",
    ]
    assert await _cache_get(purged, ":v2:workspace:same-ws") is None

    # The other tenant, with the same names everywhere, is untouched.
    kept_after = await _state(kept)
    assert not kept_after.gone
    assert kept_after.remaining == kept_before.remaining
    assert len(kept_before.remaining) >= 15
    assert await _cache_get(kept, ":v2:workspace:same-ws") == "v"


@pytest.mark.asyncio
async def test_completion_waits_for_the_settle_window(
    db_session: AsyncSession,
    tenants: tuple[str, str],
    vectors: FakeVectorStore,  # pyright: ignore[reportUnusedParameter]
    multi_tenant: None,  # pyright: ignore[reportUnusedParameter]
    monkeypatch: pytest.MonkeyPatch,
):
    await _seed_both(db_session, tenants)
    purged, _kept = tenants
    monkeypatch.setattr(settings.TENANT_API, "PURGE_SETTLE_SECONDS", 3600)

    result = await tenant_purge.run_tenant_purge_cycle()

    state = await _state(purged)
    assert result.tenants_completed == 0
    assert state.remaining == []
    assert not state.gone
    async with service_db("test.pending", read_only=True) as db:
        assert await tenant_purge.has_pending_purge(db) is True


@pytest.mark.asyncio
async def test_an_interrupted_purge_resumes(
    db_session: AsyncSession,
    tenants: tuple[str, str],
    vectors: FakeVectorStore,  # pyright: ignore[reportUnusedParameter]
    multi_tenant: None,  # pyright: ignore[reportUnusedParameter]
    monkeypatch: pytest.MonkeyPatch,
):
    """A cycle that dies part way leaves the data to say where it stopped."""
    await _seed_both(db_session, tenants)
    purged, _kept = tenants
    monkeypatch.setattr(settings.TENANT_API, "PURGE_BATCH_SIZE", 1)
    real_delete_batch = tenant_purge._delete_batch  # pyright: ignore[reportPrivateUsage]
    calls = 0

    async def crash_after_a_few(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls > 5:
            raise RuntimeError("worker died")
        return await real_delete_batch(*args, **kwargs)

    monkeypatch.setattr(tenant_purge, "_delete_batch", crash_after_a_few)
    with pytest.raises(RuntimeError):
        await tenant_purge.run_tenant_purge_cycle()
    assert (await _state(purged)).remaining  # part way

    monkeypatch.setattr(tenant_purge, "_delete_batch", real_delete_batch)
    result = await tenant_purge.run_tenant_purge_cycle()

    assert result.tenants_completed == 1
    assert (await _state(purged)).gone


@pytest.mark.asyncio
async def test_completion_refuses_residue_that_landed_after_the_pass(
    db_session: AsyncSession,
    tenants: tuple[str, str],
    vectors: FakeVectorStore,  # pyright: ignore[reportUnusedParameter]
    multi_tenant: None,  # pyright: ignore[reportUnusedParameter]
    monkeypatch: pytest.MonkeyPatch,
):
    await _seed_both(db_session, tenants)
    purged, _kept = tenants
    monkeypatch.setattr(settings.TENANT_API, "PURGE_SETTLE_SECONDS", 3600)
    await tenant_purge.run_tenant_purge_cycle()

    # A write that slipped past a stale fence, after the pass.
    async with service_db("test.residue") as db:
        db.add(
            models.ActiveQueueSession(
                tenant_id=purged, work_unit_key=f"{purged}:late:{generate_nanoid()}"
            )
        )
        await db.execute(
            update(models.Tenant)
            .where(models.Tenant.tenant_id == purged)
            .values(purge_requested_at=func.now() - datetime.timedelta(hours=2))
        )
        await db.commit()

    async with service_db("test.complete") as db:
        assert await tenant_crud.finish_tenant_deletion(db, purged) is False

    # The next cycle deletes it and completes.
    result = await tenant_purge.run_tenant_purge_cycle()
    assert result.tenants_completed == 1
    assert (await _state(purged)).gone


@pytest.mark.asyncio
async def test_no_pending_purge_without_a_request(db_session: AsyncSession):
    db_session.add(models.Tenant(tenant_id=generate_nanoid()))
    await db_session.commit()
    async with service_db("test.pending", read_only=True) as db:
        assert await tenant_purge.has_pending_purge(db) is False


def test_delete_order_covers_every_tenant_table():
    ordered = [table.name for table in tenant_purge.purge_delete_order()]
    tracked = {table.name for table in tenant_crud.purge_tracked_tables()}
    assert len(ordered) == len(set(ordered))
    # queue_item_batches is trigger-maintained and drains with the queue.
    assert set(ordered) == tracked - {"queue_item_batches"}
    assert ordered[:2] == ["queue", "active_queue_sessions"]


def test_delete_order_deletes_children_before_parents():
    ordered = [table.name for table in tenant_purge.purge_delete_order()]
    position = {name: index for index, name in enumerate(ordered)}
    by_name = {table.name: table for table in Base.metadata.tables.values()}
    for name in ordered:
        for fk in by_name[name].foreign_keys:
            parent = fk.column.table.name
            if parent in position and parent != name:
                assert position[parent] > position[name], f"{name} -> {parent}"


def test_the_scheduler_runs_the_purge():
    task = RECONCILER_TASKS["tenant_purge"]
    assert task.work_unit_key == tenant_purge.TENANT_PURGE_WORK_UNIT_KEY
    assert task.has_pending is tenant_purge.has_pending_purge


def test_unset_settle_window_is_the_fence_ttl_plus_the_stale_claim_timeout(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(settings.TENANT_API, "PURGE_SETTLE_SECONDS", None)
    monkeypatch.setattr(settings.TENANT_API, "PURGE_FENCE_TTL_SECONDS", 10)
    monkeypatch.setattr(settings.DERIVER, "STALE_SESSION_TIMEOUT_MINUTES", 5)
    assert tenant_crud.purge_settle_seconds() == 310


@pytest.mark.asyncio
async def test_a_deleted_tenant_recreated_with_another_key_resolves_the_new_one(
    db_session: AsyncSession,
    tenants: tuple[str, str],
    vectors: FakeVectorStore,  # pyright: ignore[reportUnusedParameter]
    multi_tenant: None,  # pyright: ignore[reportUnusedParameter]
):
    """Removing the tenant row evicts its cached vector key (in this process),
    so a recreated id never routes to the old key's namespaces."""
    await _seed_both(db_session, tenants)
    purged, _kept = tenants
    assert await tenant_namespace.prefix_for_tenant(purged) == f"vec-{purged}"

    await tenant_purge.run_tenant_purge_cycle()
    async with service_db("test.recreate") as db:
        db.add(models.Tenant(tenant_id=purged, vector_correlation_id="new-key"))
        await db.commit()

    assert await tenant_namespace.prefix_for_tenant(purged) == "new-key"


def test_every_table_with_a_tenant_id_is_purged():
    """Coverage, not a list: a new tenant table is purged, and holds up the
    tenant row's removal, without being registered anywhere."""
    tracked = {table.name for table in tenant_crud.purge_tracked_tables()}
    with_tenant_id = {
        table.name
        for table in Base.metadata.tables.values()
        if "tenant_id" in table.columns
    }
    assert tracked == with_tenant_id - {"tenants", "tenant_purge_namespaces"}
    # The tables with no FK to tenants, which the row delete's FK check can't see.
    assert {"queue", "active_queue_sessions", "queue_item_batches"} <= tracked
