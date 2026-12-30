"""What the worker queues once a peer card rebuild ends, and when that may start."""

from datetime import timedelta
from typing import Any
from unittest.mock import patch

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from src import crud, models
from src.crud.deriver import cleanup_stale_work_units, stale_claim_cutoff
from src.crud.peer_card import REBUILD_RETRY_DELAYS, clear_peer_cards
from src.deriver.enqueue import insert_card_rebuilds
from src.deriver.queue_manager import QueueManager, WorkerOwnership


async def test_the_worker_queues_the_rebuild_a_running_one_kept_out(
    db_session: AsyncSession, sample_data: tuple[models.Workspace, models.Peer]
) -> None:
    workspace, peer = sample_data[0].name, sample_data[1].name
    db_session.add(
        models.Collection(workspace_name=workspace, observer=peer, observed=peer)
    )
    await db_session.flush()
    document = models.Document(
        workspace_name=workspace, observer=peer, observed=peer, content="a chef"
    )
    db_session.add(document)
    await crud.set_peer_card(
        db_session, workspace, ["Chef"], observer=peer, observed=peer
    )
    await insert_card_rebuilds(db_session, workspace, [(peer, peer)])
    await db_session.commit()
    target = document.id

    qm = QueueManager()
    [(key, aqs_id)] = (await qm.get_and_claim_work_units()).items()
    qm.worker_ownership["w"] = WorkerOwnership(work_unit_key=key, aqs_id=aqs_id)
    ran: list[int] = []

    async def process(item: Any) -> None:
        ran.append(item.id)
        if len(ran) == 1:
            await crud.delete_document_by_id(db_session, workspace, target)
            waiting = await db_session.scalars(select(models.QueueItem.id))
            assert waiting.all() == ran
        else:
            guard = await crud.get_peer_card_guard(
                db_session, workspace, observer=peer, observed=peer
            )
            await crud.finish_card_rebuild(
                db_session, workspace, guard, observer=peer, observed=peer
            )
            await db_session.commit()

    with patch("src.deriver.queue_manager.process_item", side_effect=process):
        await qm.process_work_unit(key, "w")

    assert len(ran) == 2


async def test_a_failed_rebuild_waits_in_the_database_not_in_the_worker(
    db_session: AsyncSession, sample_data: tuple[models.Workspace, models.Peer]
) -> None:
    workspace, peer = sample_data[0].name, sample_data[1].name
    db_session.add(
        models.Collection(workspace_name=workspace, observer=peer, observed=peer)
    )
    await crud.set_peer_card(
        db_session, workspace, ["Chef"], observer=peer, observed=peer
    )
    await clear_peer_cards(db_session, workspace, [(peer, peer)])
    await db_session.commit()
    ran: list[int] = []

    async def fail(item: Any) -> None:
        ran.append(item.id)
        guard = await crud.get_peer_card_guard(
            db_session, workspace, observer=peer, observed=peer
        )
        await crud.start_card_rebuild(
            db_session, workspace, guard, observer=peer, observed=peer
        )
        await db_session.commit()

    async def work() -> None:
        """What a deriver that just started does: nothing is kept between calls."""
        qm = QueueManager()
        for key, aqs_id in (await qm.get_and_claim_work_units()).items():
            qm.worker_ownership["w"] = WorkerOwnership(work_unit_key=key, aqs_id=aqs_id)
            await qm.process_work_unit(key, "w")
        # The slot is free, and nothing is left to run in this process.
        assert (qm.get_total_owned_work_units(), qm.active_tasks) == (0, set())

    async def pass_time(seconds: float) -> None:
        await db_session.execute(
            update(models.ActiveQueueSession).values(
                last_updated=models.ActiveQueueSession.last_updated
                - timedelta(seconds=seconds)
            )
        )
        await db_session.commit()
        await cleanup_stale_work_units(db_session)

    with patch("src.deriver.queue_manager.process_item", side_effect=fail):
        await work()
        for runs, delay in enumerate(REBUILD_RETRY_DELAYS, start=1):
            assert len(ran) == runs
            due = await db_session.scalar(
                select(models.ActiveQueueSession.last_updated)
            )
            assert due is not None
            left = (due - stale_claim_cutoff()).total_seconds()
            assert delay - 10 < left <= delay
            await pass_time(delay - 10)
            await work()
            assert len(ran) == runs
            await pass_time(10)
            await work()
        # The third failure is the last, and it holds nothing.
        await work()

    assert len(ran) == 3
    assert (await db_session.scalars(select(models.ActiveQueueSession.id))).all() == []
