"""Tests for the outstanding-work value, the poller and the JSON route."""

import asyncio
import time
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException

from src import schemas
from src.backlog import (
    DeriverMetricsPoller,
    DeriverMetricsSnapshot,
    active_work_seconds,
    outstanding_work_seconds,
)
from src.config import settings
from src.dreamer.dream_due import DueDream
from src.models import DEFAULT_TENANT_ID
from src.routers import deriver_metrics


def _due_dreams(count: int) -> list[DueDream]:
    return [
        DueDream(
            workspace_name=f"workspace-{i}",
            observer=f"peer-{i}",
            observed=f"peer-{i}",
            dream_type=schemas.DreamType.OMNI,
            session_name=f"session-{i}",
            tenant_id=DEFAULT_TENANT_ID,
        )
        for i in range(count)
    ]


class TestScaleSignal:
    def test_nothing_outstanding_reads_zero(self):
        assert outstanding_work_seconds(schemas.DeriverMetrics(), dreams_due=0) == 0.0

    def test_claimable_work_reports_the_active_value(self):
        stats = schemas.DeriverMetrics(eligible_work_units=1)

        assert outstanding_work_seconds(stats, dreams_due=0) == active_work_seconds()

    def test_work_in_flight_still_reports_the_active_value(self):
        """A row claimed a moment ago has a small age and would read as idle."""
        stats = schemas.DeriverMetrics(
            claimed_work_units=1, pending_items=1, oldest_pending_age_seconds=2.0
        )

        assert outstanding_work_seconds(stats, dreams_due=0) == active_work_seconds()

    def test_waiting_batch_reports_its_real_age(self):
        """The real age is what tells a caller how close the flush is."""
        stats = schemas.DeriverMetrics(
            pending_items=3, oldest_pending_age_seconds=1234.0
        )

        assert outstanding_work_seconds(stats, dreams_due=0) == 1234.0

    def test_embeddings_due_an_attempt_report_the_active_value(self):
        stats = schemas.DeriverMetrics(embeddings_pending=5, embeddings_pending_due=5)

        assert outstanding_work_seconds(stats, dreams_due=0) == active_work_seconds()

    def test_embeddings_inside_their_retry_wait_do_not(self):
        """Otherwise one permanently failing row holds the value up for hours."""
        stats = schemas.DeriverMetrics(embeddings_pending=5)

        assert outstanding_work_seconds(stats, dreams_due=0) == 0.0

    def test_a_due_dream_reports_the_active_value(self):
        assert (
            outstanding_work_seconds(schemas.DeriverMetrics(), dreams_due=1)
            == active_work_seconds()
        )

    def test_active_value_is_positive(self):
        assert active_work_seconds() > 0


@pytest.mark.asyncio
class TestPoller:
    async def test_refresh_publishes_a_snapshot(self):
        stats = schemas.DeriverMetrics(eligible_work_units=2, pending_items=4)
        poller = DeriverMetricsPoller()

        with (
            patch(
                "src.backlog.crud.get_deriver_metrics",
                AsyncMock(return_value=stats),
            ),
            patch(
                "src.backlog.list_due_dreams", AsyncMock(return_value=_due_dreams(3))
            ),
        ):
            await poller.refresh()

        snapshot = poller.snapshot
        assert snapshot.measured_at is not None
        assert snapshot.stats.eligible_work_units == 2
        assert snapshot.dreams_due == 3
        assert snapshot.signal_seconds == active_work_seconds()

    async def test_dream_query_runs_on_its_own_spacing(self):
        """The dream query is the expensive one, so it must not run every pass."""
        stats = schemas.DeriverMetrics()
        poller = DeriverMetricsPoller()
        dream_count = AsyncMock(return_value=_due_dreams(1))

        with (
            patch(
                "src.backlog.crud.get_deriver_metrics",
                AsyncMock(return_value=stats),
            ),
            patch("src.backlog.list_due_dreams", dream_count),
        ):
            await poller.refresh()
            await poller.refresh()

        assert dream_count.await_count == 1
        assert poller.snapshot.dreams_due == 1

    async def test_a_failed_dream_query_is_retried_on_the_next_pass(self):
        """Advancing the deadline first would republish the old count for a whole interval."""
        stats = schemas.DeriverMetrics()
        poller = DeriverMetricsPoller()
        dream_count = AsyncMock(side_effect=[RuntimeError("db down"), _due_dreams(4)])

        with (
            patch(
                "src.backlog.crud.get_deriver_metrics",
                AsyncMock(return_value=stats),
            ),
            patch("src.backlog.list_due_dreams", dream_count),
        ):
            with pytest.raises(RuntimeError):
                await poller.refresh()
            await poller.refresh()

        assert dream_count.await_count == 2
        assert poller.snapshot.dreams_due == 4

    async def test_a_failed_pass_leaves_the_previous_snapshot_alone(self):
        """A half-finished pass must never be published as a measurement."""
        stats = schemas.DeriverMetrics(eligible_work_units=1)
        poller = DeriverMetricsPoller()

        with (
            patch(
                "src.backlog.crud.get_deriver_metrics",
                AsyncMock(return_value=stats),
            ),
            patch("src.backlog.list_due_dreams", AsyncMock(return_value=[])),
        ):
            await poller.refresh()

        first = poller.snapshot

        with (
            patch(
                "src.backlog.crud.get_deriver_metrics",
                AsyncMock(side_effect=RuntimeError("db down")),
            ),
            pytest.raises(RuntimeError),
        ):
            await poller.refresh()

        assert poller.snapshot is first

    async def test_api_scheduler_enqueues_due_dreams(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(settings.DERIVER, "SCHEDULER", "api")
        stats = schemas.DeriverMetrics()
        poller = DeriverMetricsPoller()
        due = _due_dreams(2)
        enqueue = AsyncMock()

        with (
            patch(
                "src.backlog.crud.get_deriver_metrics",
                AsyncMock(return_value=stats),
            ),
            patch("src.backlog.list_due_dreams", AsyncMock(return_value=due)),
            patch("src.backlog.enqueue_dream", enqueue),
        ):
            await poller.refresh()

        assert enqueue.await_count == 2
        first_call = enqueue.await_args_list[0]
        assert first_call.args == (due[0].workspace_name,)
        assert first_call.kwargs["observer"] == due[0].observer
        assert first_call.kwargs["observed"] == due[0].observed
        assert first_call.kwargs["dream_type"] == due[0].dream_type
        assert first_call.kwargs["session_name"] == due[0].session_name
        # The session is for configuration; message search reads the sessions
        # the explicit conclusions came from.
        assert first_call.kwargs["session_scoped"] is False

    async def test_api_scheduler_does_not_reenqueue_from_the_cached_list(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(settings.DERIVER, "SCHEDULER", "api")
        stats = schemas.DeriverMetrics()
        poller = DeriverMetricsPoller()
        enqueue = AsyncMock()

        with (
            patch(
                "src.backlog.crud.get_deriver_metrics",
                AsyncMock(return_value=stats),
            ),
            patch(
                "src.backlog.list_due_dreams",
                AsyncMock(return_value=_due_dreams(1)),
            ),
            patch("src.backlog.enqueue_dream", enqueue),
        ):
            await poller.refresh()
            await poller.refresh()

        assert enqueue.await_count == 1

    async def test_deriver_scheduler_enqueues_nothing(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(settings.DERIVER, "SCHEDULER", "deriver")
        stats = schemas.DeriverMetrics()
        poller = DeriverMetricsPoller()
        enqueue = AsyncMock()

        with (
            patch(
                "src.backlog.crud.get_deriver_metrics",
                AsyncMock(return_value=stats),
            ),
            patch(
                "src.backlog.list_due_dreams",
                AsyncMock(return_value=_due_dreams(1)),
            ),
            patch("src.backlog.enqueue_dream", enqueue),
        ):
            await poller.refresh()

        assert enqueue.await_count == 0
        assert poller.snapshot.dreams_due == 1

    async def test_one_failed_enqueue_does_not_stop_the_rest(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(settings.DERIVER, "SCHEDULER", "api")
        stats = schemas.DeriverMetrics()
        poller = DeriverMetricsPoller()
        enqueue = AsyncMock(side_effect=[RuntimeError("db down"), None])

        with (
            patch(
                "src.backlog.crud.get_deriver_metrics",
                AsyncMock(return_value=stats),
            ),
            patch(
                "src.backlog.list_due_dreams",
                AsyncMock(return_value=_due_dreams(2)),
            ),
            patch("src.backlog.enqueue_dream", enqueue),
        ):
            await poller.refresh()

        assert enqueue.await_count == 2


@pytest.mark.asyncio
class TestEmbeddingCounts:
    @pytest.mark.parametrize("scheduler", ["api", "deriver"])
    async def test_embeddings_are_counted_only_on_the_dream_tick(
        self, monkeypatch: pytest.MonkeyPatch, scheduler: str
    ):
        monkeypatch.setattr(settings.DERIVER, "SCHEDULER", scheduler)
        poller = DeriverMetricsPoller()
        metrics = AsyncMock(
            side_effect=[
                schemas.DeriverMetrics(embeddings_pending=7, embeddings_pending_due=3),
                schemas.DeriverMetrics(eligible_work_units=1),
            ]
        )

        with (
            patch("src.backlog.crud.get_deriver_metrics", metrics),
            patch("src.backlog.list_due_dreams", AsyncMock(return_value=[])),
        ):
            await poller.refresh()
            await poller.refresh()

        assert [c.kwargs["count_embeddings"] for c in metrics.await_args_list] == [
            True,
            False,
        ]
        stats = poller.snapshot.stats
        assert stats.eligible_work_units == 1
        assert (stats.embeddings_pending, stats.embeddings_pending_due) == (7, 3)


@pytest.mark.asyncio
class TestDeriverMetricsRoute:
    async def test_serves_the_cached_snapshot(self):
        poller = DeriverMetricsPoller()
        poller._snapshot = DeriverMetricsSnapshot(  # pyright: ignore[reportPrivateUsage]
            signal_seconds=1800.0,
            dreams_due=1,
            stats=schemas.DeriverMetrics(eligible_work_units=2, pending_items=5),
            measured_at=time.time(),
        )
        deriver_metrics.set_deriver_metrics_poller(poller)
        try:
            body = await deriver_metrics.get_deriver_metrics_response()
        finally:
            deriver_metrics.set_deriver_metrics_poller(None)

        assert body["outstanding_work_seconds"] == 1800.0
        assert body["eligible_work_units"] == 2
        assert body["pending_items"] == 5
        assert body["dreams_due"] == 1

    async def test_errors_before_the_first_pass(self):
        """A 503 tells the caller there is no measurement; a 0 would be a lie."""
        deriver_metrics.set_deriver_metrics_poller(DeriverMetricsPoller())
        try:
            with pytest.raises(HTTPException) as excinfo:
                await deriver_metrics.get_deriver_metrics_response()
        finally:
            deriver_metrics.set_deriver_metrics_poller(None)

        assert excinfo.value.status_code == 503

    async def test_serves_an_old_snapshot_with_its_age(self):
        """The caller decides what is too old, from measurement_age_seconds."""
        poller = DeriverMetricsPoller()
        poller._snapshot = DeriverMetricsSnapshot(  # pyright: ignore[reportPrivateUsage]
            signal_seconds=7.0,
            measured_at=time.time() - 3600,
        )
        deriver_metrics.set_deriver_metrics_poller(poller)
        try:
            body = await deriver_metrics.get_deriver_metrics_response()
        finally:
            deriver_metrics.set_deriver_metrics_poller(None)

        assert body["outstanding_work_seconds"] == 7.0
        assert body["measurement_age_seconds"] >= 3600

    async def test_errors_when_no_poller_is_registered(self):
        deriver_metrics.set_deriver_metrics_poller(None)

        with pytest.raises(HTTPException) as excinfo:
            await deriver_metrics.get_deriver_metrics_response()

        assert excinfo.value.status_code == 503


@pytest.mark.asyncio
class TestLifespanScheduler:
    async def _run_lifespan(self) -> AsyncMock:
        from src import main as main_module

        scheduler = AsyncMock()

        with (
            patch.object(main_module, "initialize_telemetry_async", AsyncMock()),
            patch.object(main_module, "register_db_pool_collector"),
            patch.object(main_module, "register_db_query_instrumentation"),
            patch.object(main_module, "register_db_connection_instrumentation"),
            patch.object(main_module, "validate_embedding_schema", AsyncMock()),
            patch.object(main_module, "validate_queue_item_batches", AsyncMock()),
            patch.object(main_module, "init_cache", AsyncMock()),
            patch.object(main_module, "close_cache", AsyncMock()),
            patch.object(main_module, "shutdown_telemetry", AsyncMock()),
            patch.object(main_module, "engine", AsyncMock()),
            patch.object(main_module, "DeriverMetricsPoller", return_value=AsyncMock()),
            patch.object(main_module, "ReconcilerScheduler", return_value=scheduler),
            patch.object(main_module, "set_reconciler_scheduler"),
            patch(
                "src.vector_store.close_external_vector_store",
                AsyncMock(),
            ),
        ):
            async with main_module.lifespan(main_module.app):
                pass

        return scheduler

    async def test_api_scheduler_runs_the_reconciler(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(settings.DERIVER, "SCHEDULER", "api")

        scheduler = await self._run_lifespan()

        assert scheduler.start.await_count == 1
        assert scheduler.shutdown.await_count == 1

    async def test_deriver_scheduler_leaves_the_reconciler_off(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(settings.DERIVER, "SCHEDULER", "deriver")

        scheduler = await self._run_lifespan()

        assert scheduler.start.await_count == 0
        assert scheduler.shutdown.await_count == 0


@pytest.fixture
async def shared_fleet(monkeypatch: pytest.MonkeyPatch):
    """A process-local store standing in for Redis: shared by every poller here."""
    from src.cache.client import fleet_cache

    monkeypatch.setattr(settings.DERIVER, "SCHEDULER", "api")
    await fleet_cache.close()
    fleet_cache.setup("mem://?check_interval=0")
    try:
        yield fleet_cache
    finally:
        await fleet_cache.close()


@pytest.mark.asyncio
class TestFleetCoordination:
    """Under DERIVER_SCHEDULER=api one replica measures and the others serve its result."""

    @staticmethod
    def _patches(measure: AsyncMock, enqueue: AsyncMock) -> tuple[Any, ...]:
        return (
            patch("src.backlog.crud.get_deriver_metrics", measure),
            patch(
                "src.backlog.list_due_dreams", AsyncMock(return_value=_due_dreams(2))
            ),
            patch("src.backlog.enqueue_dream", enqueue),
        )

    @pytest.mark.usefixtures("shared_fleet")
    async def test_one_replica_measures_and_the_other_serves_its_snapshot(self):
        measure = AsyncMock(return_value=schemas.DeriverMetrics(eligible_work_units=7))
        enqueue = AsyncMock()
        leader, follower = DeriverMetricsPoller(), DeriverMetricsPoller()
        first, second, third = self._patches(measure, enqueue)
        with first, second, third:
            await leader.refresh()
            await follower.refresh()

        assert measure.await_count == 1
        assert enqueue.await_count == 2  # the leader's due dreams, once
        assert follower.snapshot.stats.eligible_work_units == 7
        assert follower.snapshot.dreams_due == leader.snapshot.dreams_due == 2
        assert follower.snapshot.measured_at == leader.snapshot.measured_at

    @pytest.mark.usefixtures("shared_fleet")
    async def test_the_leaseholder_keeps_the_lease(self):
        measure = AsyncMock(return_value=schemas.DeriverMetrics())
        leader, follower = DeriverMetricsPoller(), DeriverMetricsPoller()
        first, second, third = self._patches(measure, AsyncMock())
        with first, second, third:
            await leader.refresh()
            await follower.refresh()
            await leader.refresh()
            await follower.refresh()

        assert measure.await_count == 2  # both by the leader

    async def test_the_holder_recognises_its_lease_as_redis_returns_it(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """Redis hands set_lock's value back raw (bytes), and get() can't unpickle it."""
        from src.cache.client import fleet_cache

        monkeypatch.setattr(settings.DERIVER, "SCHEDULER", "api")
        poller = DeriverMetricsPoller()
        holder = poller._holder  # pyright: ignore[reportPrivateUsage]
        expire = AsyncMock()
        monkeypatch.setattr(fleet_cache, "set_lock", AsyncMock(return_value=False))
        monkeypatch.setattr(fleet_cache, "get", AsyncMock(return_value=None))
        monkeypatch.setattr(
            fleet_cache, "get_raw", AsyncMock(return_value=holder.encode())
        )
        monkeypatch.setattr(fleet_cache, "expire", expire)

        assert await poller._hold_lease()  # pyright: ignore[reportPrivateUsage]
        expire.assert_awaited_once()

    async def test_another_replica_takes_over_when_the_lease_is_gone(
        self, shared_fleet: Any
    ):
        from src.cache.client import fleet_key

        measure = AsyncMock(return_value=schemas.DeriverMetrics())
        leader, follower = DeriverMetricsPoller(), DeriverMetricsPoller()
        first, second, third = self._patches(measure, AsyncMock())
        with first, second, third:
            await leader.refresh()
            await shared_fleet.delete(fleet_key("deriver_metrics_lease"))
            await follower.refresh()

        assert measure.await_count == 2
        assert follower._leading  # pyright: ignore[reportPrivateUsage]

    @pytest.mark.usefixtures("shared_fleet")
    async def test_shutdown_hands_the_lease_over(self):
        measure = AsyncMock(return_value=schemas.DeriverMetrics())
        leader, follower = DeriverMetricsPoller(), DeriverMetricsPoller()
        first, second, third = self._patches(measure, AsyncMock())
        with first, second, third:
            await leader.start()
            await asyncio.sleep(0.05)
            await leader.shutdown()
            await follower.refresh()

        assert follower._leading  # pyright: ignore[reportPrivateUsage]

    async def test_without_coordination_every_replica_measures(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        from src.cache.client import fleet_cache

        monkeypatch.setattr(settings.DERIVER, "SCHEDULER", "api")
        monkeypatch.setattr(
            fleet_cache, "set_lock", AsyncMock(side_effect=ConnectionError("down"))
        )
        measure = AsyncMock(return_value=schemas.DeriverMetrics())
        first, second, third = self._patches(measure, AsyncMock())
        with first, second, third:
            await DeriverMetricsPoller().refresh()
            await DeriverMetricsPoller().refresh()

        assert measure.await_count == 2

    async def test_the_deriver_scheduler_never_coordinates(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        from src.cache.client import fleet_cache

        monkeypatch.setattr(settings.DERIVER, "SCHEDULER", "deriver")
        set_lock = AsyncMock()
        monkeypatch.setattr(fleet_cache, "set_lock", set_lock)
        measure = AsyncMock(return_value=schemas.DeriverMetrics())
        first, second, third = self._patches(measure, AsyncMock())
        with first, second, third:
            await DeriverMetricsPoller().refresh()

        set_lock.assert_not_awaited()
        assert measure.await_count == 1


@pytest.mark.asyncio
async def test_the_fleet_cache_raises_redis_errors(monkeypatch: pytest.MonkeyPatch):
    """The shared pool's CACHE_URL says suppress=true; the fleet client overrides it.

    Suppressed, a failed set_lock returns False, which the poller reads as another
    replica holding the lease, so no replica would clean up stale claims.
    """
    from src.cache import client

    setup_kwargs: dict[str, Any] = {}

    def capture(_url: str, **kwargs: Any) -> None:
        setup_kwargs.update(kwargs)

    monkeypatch.setattr(
        settings.CACHE, "URL", "redis://localhost:6379?suppress=true&socket_timeout=5"
    )
    monkeypatch.setattr(client.fleet_cache, "setup", capture)
    monkeypatch.setattr(client.fleet_cache, "close", AsyncMock())
    monkeypatch.setattr(client.fleet_cache, "enable", lambda: None)

    await client._setup_fleet_cache(redis=True)  # pyright: ignore[reportPrivateUsage]

    assert setup_kwargs["suppress"] is False
