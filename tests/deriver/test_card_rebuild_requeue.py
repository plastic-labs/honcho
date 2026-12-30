"""A deletion during a peer card rebuild gets a rebuild of its own once that one ends."""

from typing import Any
from unittest.mock import patch

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src import crud, models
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
