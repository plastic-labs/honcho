"""The tenant purge reconciler — see src/reconciler/tenant_purge.py."""

import datetime
from dataclasses import dataclass
from typing import Any, Literal

import pytest
from nanoid import generate as generate_nanoid
from prometheus_client import REGISTRY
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
    vectors: FakeVectorStore,
    multi_tenant: None,  # pyright: ignore[reportUnusedParameter]
    monkeypatch: pytest.MonkeyPatch,
):
    await _seed_both(db_session, tenants)
    purged, _kept = tenants
    monkeypatch.setattr(settings.TENANT_API, "PURGE_SETTLE_SECONDS", 3600)

    result = await tenant_purge.run_tenant_purge_cycle()

    state = await _state(purged)
    assert result.tenants_completed == 0
    # Rows go at once; namespaces wait for the window, since a unit already in
    # flight can still write vectors until then.
    assert state.remaining == ["tenant_purge_namespaces"]
    assert not state.gone
    assert vectors.deleted == []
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
    crashed = await tenant_purge.run_tenant_purge_cycle()
    assert crashed.tenants_failed == 1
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


@pytest.mark.asyncio
async def test_a_namespace_written_again_after_deletion_is_deleted_again(
    db_session: AsyncSession,  # pyright: ignore[reportUnusedParameter]  # ai: its teardown clears the tables
    tenants: tuple[str, str],
    multi_tenant: None,  # pyright: ignore[reportUnusedParameter]
):
    """Recording a namespace that is already marked deleted clears the mark, so
    vectors a late writer put back are deleted too."""
    purged, _kept = tenants
    async with service_db("test.ns") as db:
        db.add(models.Tenant(tenant_id=purged))
        await db.flush()
        db.add(
            models.TenantPurgeNamespace(
                tenant_id=purged, namespace="ns-a", deleted_at=func.now()
            )
        )
        await db.commit()
        await tenant_purge._record_namespaces(db, purged, ["ns-a"])  # pyright: ignore[reportPrivateUsage]
        await db.commit()
        row = await db.get(models.TenantPurgeNamespace, (purged, "ns-a"))
        assert row is not None
        await db.refresh(row)
        assert row.deleted_at is None


@pytest.mark.asyncio
async def test_a_collection_created_after_the_snapshot_is_still_recorded(
    db_session: AsyncSession,
    tenants: tuple[str, str],
    vectors: FakeVectorStore,
    multi_tenant: None,  # pyright: ignore[reportUnusedParameter]
    monkeypatch: pytest.MonkeyPatch,
):
    """Namespaces are recorded from the delete batches themselves, so a row the
    snapshot never saw is still recorded as it goes."""
    await _seed_both(db_session, tenants)
    purged, _kept = tenants

    async def snapshot_saw_nothing(*_args: Any) -> None:
        return None

    monkeypatch.setattr(tenant_purge, "_snapshot_namespaces", snapshot_saw_nothing)
    result = await tenant_purge.run_tenant_purge_cycle()

    assert result.tenants_completed == 1
    assert sorted(vectors.deleted) == [
        f"vec-{purged}.document.{WS}.{PEER_A}.{PEER_B}",
        f"vec-{purged}.message.{WS}",
    ]


@pytest.mark.asyncio
async def test_recording_many_namespaces_stays_under_the_parameter_cap(
    db_session: AsyncSession,  # pyright: ignore[reportUnusedParameter]  # ai: its teardown clears the tables
    tenants: tuple[str, str],
    multi_tenant: None,  # pyright: ignore[reportUnusedParameter]
):
    """40k namespaces is 80k parameters in one statement, past the protocol cap."""
    purged, _kept = tenants
    async with service_db("test.many") as db:
        db.add(models.Tenant(tenant_id=purged))
        await db.flush()
        await tenant_purge._record_namespaces(  # pyright: ignore[reportPrivateUsage]
            db, purged, [f"ns-{i}" for i in range(40_000)]
        )
        await db.commit()
        recorded = await tenant_crud.tenant_data_remaining(db, purged)
    assert recorded == ["tenant_purge_namespaces"]


@pytest.mark.asyncio
async def test_one_failing_tenant_does_not_hold_up_the_others(
    db_session: AsyncSession,
    tenants: tuple[str, str],
    vectors: FakeVectorStore,  # pyright: ignore[reportUnusedParameter]
    multi_tenant: None,  # pyright: ignore[reportUnusedParameter]
    monkeypatch: pytest.MonkeyPatch,
):
    purged, kept = tenants
    await _seed_tenant(db_session, purged, purge=True)
    await _seed_tenant(db_session, kept, purge=True, member=PEER_B)
    real_advance = tenant_purge._advance  # pyright: ignore[reportPrivateUsage]
    # The older request fails every time.
    oldest = (await _oldest_deleting())[0]

    async def fail_the_oldest(tenant_id: str, *args: Any) -> Any:
        if tenant_id == oldest:
            raise RuntimeError("vector store down")
        return await real_advance(tenant_id, *args)

    monkeypatch.setattr(tenant_purge, "_advance", fail_the_oldest)
    result = await tenant_purge.run_tenant_purge_cycle()

    assert result.tenants_failed == 1
    assert result.tenants_completed == 1
    other = kept if oldest == purged else purged
    assert (await _state(other)).gone
    assert not (await _state(oldest)).gone


@pytest.mark.asyncio
async def test_a_tenant_that_failed_goes_behind_the_others_and_is_counted(
    db_session: AsyncSession,
    tenants: tuple[str, str],
    vectors: FakeVectorStore,  # pyright: ignore[reportUnusedParameter]
    multi_tenant: None,  # pyright: ignore[reportUnusedParameter]
    monkeypatch: pytest.MonkeyPatch,
):
    purged, kept = tenants
    await _seed_tenant(db_session, purged, purge=True)
    await _seed_tenant(db_session, kept, purge=True, member=PEER_B)
    monkeypatch.setattr(tenant_purge, "_failed_last_cycle", set[str]())
    oldest = (await _oldest_deleting())[0]
    order: list[str] = []

    async def always_fail_the_oldest(tenant_id: str, *_args: Any) -> Any:
        order.append(tenant_id)
        if tenant_id == oldest:
            raise RuntimeError("vector store down")
        return False

    monkeypatch.setattr(tenant_purge, "_advance", always_fail_the_oldest)
    failures = REGISTRY.get_sample_value(
        "tenant_purge_failures_total", {"namespace": str(settings.METRICS.NAMESPACE)}
    )
    await tenant_purge.run_tenant_purge_cycle()
    first = list(order)
    order.clear()
    await tenant_purge.run_tenant_purge_cycle()

    assert first[0] == oldest
    assert order[-1] == oldest
    assert order[0] != oldest
    assert (
        REGISTRY.get_sample_value(
            "tenant_purge_failures_total",
            {"namespace": str(settings.METRICS.NAMESPACE)},
        )
        == (failures or 0) + 2
    )


async def _oldest_deleting() -> list[str]:
    async with service_db("test.oldest", read_only=True) as db:
        return [
            tenant_id for tenant_id, _ in await tenant_crud.list_deleting_tenants(db, 1)
        ]


@pytest.mark.asyncio
async def test_an_orphaned_batch_row_does_not_hold_the_tenant_row(
    db_session: AsyncSession,  # pyright: ignore[reportUnusedParameter]  # ai: its teardown clears the tables
    tenants: tuple[str, str],
    multi_tenant: None,  # pyright: ignore[reportUnusedParameter]
):
    """queue_item_batches is trigger-maintained and never deleted from directly,
    so a row left by trigger drift must not count as data remaining."""
    purged, _kept = tenants
    async with service_db("test.orphan") as db:
        db.add(models.Tenant(tenant_id=purged))
        await db.flush()
        db.add(
            models.QueueItemBatch(
                work_unit_key=f"{purged}:summary:ws:s",
                tenant_id=purged,
                task_type="summary",
                pending_count=1,
                total_tokens=1,
                oldest_created_at=func.now(),
            )
        )
        await db.commit()
        assert await tenant_crud.tenant_data_remaining(db, purged) == []


def test_a_settle_window_shorter_than_the_fence_ttl_is_refused():
    from pydantic import ValidationError

    from src.config import TenantApiSettings

    with pytest.raises(ValidationError):
        TenantApiSettings(PURGE_FENCE_TTL_SECONDS=10, PURGE_SETTLE_SECONDS=5)
    assert TenantApiSettings(PURGE_FENCE_TTL_SECONDS=10, PURGE_SETTLE_SECONDS=10)


@pytest.mark.asyncio
async def test_the_purge_age_gauge_tracks_the_oldest_pending_deletion(
    db_session: AsyncSession,
    tenants: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
):
    """Refreshed on every scheduler tick, not from the cycle, so it drops back
    to 0 once nothing is pending rather than keeping the last age it saw."""
    monkeypatch.setattr(settings.METRICS, "ENABLED", True)
    purged, _kept = tenants
    await _seed_tenant(db_session, purged, purge=True)

    def age() -> float | None:
        return REGISTRY.get_sample_value(
            "tenant_purge_oldest_pending_age_seconds",
            {"namespace": str(settings.METRICS.NAMESPACE)},
        )

    await tenant_purge.record_tenant_purge_pending()
    pending_age = age()
    assert pending_age is not None and pending_age >= 60

    await db_session.execute(
        update(models.Tenant)
        .where(models.Tenant.tenant_id == purged)
        .values(purge_requested_at=None)
    )
    await db_session.commit()
    await tenant_purge.record_tenant_purge_pending()
    assert age() == 0.0
