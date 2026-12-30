"""Deleting a conclusion or session clears the peer cards it may have fed, and rebuilds them."""

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from nanoid import generate as generate_nanoid
from sqlalchemy import delete, func, select, text, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from src import crud, models
from src.config import settings
from src.crud.ingest_fence import take_workspace_fence
from src.crud.peer_card import (
    CARD_CLEARED_BY_DELETION,
    REBUILD_RETRY_DELAYS,
    PeerCardGuard,
    PeerCardState,
    clear_peer_cards,
    construct_peer_card_label,
    count_cards_to_clear,
)
from src.db import tenant_context
from src.deriver.enqueue import enqueue_dream, insert_card_rebuilds
from src.dreamer.orchestrator import process_dream
from src.dreamer.working_memory import NOTES_KEY
from src.llm import HonchoLLMCallResponse
from src.schemas import DreamType
from src.utils.agent_tools import create_tool_executor
from src.utils.queue_payload import DreamPayload

NAME = "IDENTITY: Name: Ann"
ROLE = "ATTRIBUTE: Role: Chef"
BRIEF = "INSTRUCTION: Be brief"


@pytest.fixture(autouse=True)
def _no_metrics(  # pyright: ignore[reportUnusedFunction]
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(settings.METRICS, "ENABLED", False)


class Cards:
    """A workspace whose first peer observes itself and Bo."""

    def __init__(self, db: AsyncSession, workspace: str, peer: str, bo: str) -> None:
        self.db: AsyncSession = db
        self.workspace: str = workspace
        self.peer: str = peer
        self.bo: str = bo

    @property
    def url(self) -> str:
        return f"/v3/workspaces/{self.workspace}"

    async def session(self) -> str:
        name = str(generate_nanoid())
        self.db.add(models.Session(name=name, workspace_name=self.workspace))
        await self.db.commit()
        return name

    async def conclusion(
        self,
        session: str | None = None,
        *,
        observed: str | None = None,
        source: str | None = None,
    ) -> str:
        document = models.Document(
            workspace_name=self.workspace,
            observer=self.peer,
            observed=observed or self.peer,
            content=str(generate_nanoid()),
            session_name=session,
            level="deductive" if source else "explicit",
        )
        self.db.add(document)
        await self.db.flush()
        if source:
            self.db.add(
                models.DocumentSource(
                    derived_id=document.id,
                    source_id=source,
                    position=0,
                    workspace_name=self.workspace,
                )
            )
        await self.db.commit()
        return document.id

    async def write(
        self, card: list[str], *, observed: str | None = None, **kwargs: Any
    ) -> None:
        write = await crud.set_peer_card(
            self.db,
            self.workspace,
            card,
            observer=self.peer,
            observed=observed or self.peer,
            **kwargs,
        )
        await self.db.commit()
        await write.post_commit()

    async def write_before_upgrade(self, card: list[str]) -> None:
        """Leave the card as a release that didn't record its writers left it."""
        await self.db.execute(
            update(models.Peer)
            .where(models.Peer.workspace_name == self.workspace)
            .where(models.Peer.name == self.peer)
            .values(internal_metadata={"peer_card": card})
        )
        await self.db.commit()

    async def state(self, observed: str | None = None) -> PeerCardState:
        self.db.expire_all()
        return await crud.get_peer_card_state(
            self.db,
            self.workspace,
            observer=self.peer,
            observed=observed or self.peer,
        )

    async def delete(self, conclusion: str) -> None:
        await crud.delete_document_by_id(self.db, self.workspace, conclusion)

    async def rebuilds(self) -> list[DreamPayload]:
        rows = await self.db.scalars(
            select(models.QueueItem)
            .where(models.QueueItem.workspace_name == self.workspace)
            .order_by(models.QueueItem.id)
        )
        return [DreamPayload.model_validate(row.payload) for row in rows]

    async def queued(self) -> models.QueueItem | None:
        return await self.db.scalar(
            select(models.QueueItem)
            .where(
                models.QueueItem.workspace_name == self.workspace,
                models.QueueItem.processed.is_(False),
            )
            .order_by(models.QueueItem.id)
            .limit(1)
        )


@pytest.fixture
async def cards(
    db_session: AsyncSession, sample_data: tuple[models.Workspace, models.Peer]
) -> Cards:
    workspace, peer = sample_data
    bo = models.Peer(name=str(generate_nanoid()), workspace_name=workspace.name)
    db_session.add(bo)
    await db_session.flush()
    db_session.add_all(
        models.Collection(
            workspace_name=workspace.name, observer=peer.name, observed=observed
        )
        for observed in (peer.name, bo.name)
    )
    await db_session.commit()
    return Cards(db_session, workspace.name, peer.name, bo.name)


class Model:
    """Stands in for the LLM of a rebuild: writes `card`, after running `meanwhile`."""

    def __init__(self, card: list[str]) -> None:
        self.card: list[str] = card
        self.prompts: list[str] = []
        self.answers: list[str] = []
        self.meanwhile: Callable[[], Awaitable[None]] | None = None
        self.always: Callable[..., Awaitable[Any]] | None = None
        # How long the worker is told to hold back what each run left queued.
        self.delays: list[float] = []

    @classmethod
    def failing(cls, call: Callable[..., Awaitable[Any]]) -> "Model":
        """A model that never answers."""
        model = cls([])
        model.always = call
        return model

    async def __call__(self, **kwargs: Any) -> HonchoLLMCallResponse[str]:
        self.prompts.append(kwargs["messages"][1]["content"])
        if self.always is not None:
            await self.always()
        if self.meanwhile is not None:
            meanwhile, self.meanwhile = self.meanwhile, None
            await meanwhile()
        self.answers.append(
            await kwargs["tool_executor"]("update_peer_card", {"content": self.card})
        )
        return HonchoLLMCallResponse(
            content="DONE", input_tokens=1, output_tokens=1, finish_reasons=["stop"]
        )

    async def rebuild(self, cards: Cards) -> int:
        """Drain the queue as a worker does. Returns how many items it took."""
        taken = 0
        while item := await cards.queued():
            with patch("src.dreamer.specialists.honcho_llm_call", new=self):
                await process_dream(
                    DreamPayload.model_validate(item.payload), cards.workspace
                )
            item.processed = True
            await cards.db.commit()
            self.delays.append(
                await crud.requeue_card_rebuild(
                    cards.db, cards.workspace, observer=cards.peer, observed=cards.peer
                )
            )
            await cards.db.commit()
            taken += 1
        return taken


async def test_a_conclusion_delete_clears_the_card_everywhere_it_is_read(
    client: TestClient, cards: Cards
) -> None:
    target = await cards.conclusion()
    await cards.conclusion()
    await cards.write([NAME, ROLE])
    card_url = f"{cards.url}/peers/{cards.peer}/card"
    # Reading it first puts it in the cache.
    assert client.get(card_url).json() == {"peer_card": [NAME, ROLE]}

    url = f"{cards.url}/conclusions/{target}"
    preview = client.delete(url, params={"dry_run": "true"}).json()
    assert preview["would_delete"]["peer_cards"] == 1
    assert client.get(card_url).json() == {"peer_card": [NAME, ROLE]}
    assert client.delete(url).status_code == 204

    assert client.get(card_url).json() == {"peer_card": []}
    context = client.get(f"{cards.url}/peers/{cards.peer}/context").json()
    assert context["peer_card"] == []
    [rebuild] = await cards.rebuilds()
    assert (rebuild.dream_type, rebuild.rebuild) == ("card_refresh", True)
    assert rebuild.trigger_reason == CARD_CLEARED_BY_DELETION


async def test_only_cards_that_lost_a_conclusion_are_cleared(cards: Cards) -> None:
    target = await cards.conclusion()
    await cards.write([NAME])
    await cards.write([ROLE], observed=cards.bo)

    await cards.delete(target)

    assert (await cards.state()).card == []
    about_bo = await cards.state(cards.bo)
    assert (about_bo.card, about_bo.epoch) == ([ROLE], None)


async def test_a_session_delete_clears_the_cards_of_derived_conclusions_too(
    cards: Cards,
) -> None:
    session = await cards.session()
    source = await cards.conclusion(session)
    await cards.conclusion(observed=cards.bo, source=source)
    await cards.write([NAME])
    await cards.write([ROLE], observed=cards.bo)
    preview = await crud.preview_session_deletion(cards.db, cards.workspace, session)
    await cards.db.rollback()

    await crud.delete_session(cards.db, cards.workspace, session)

    assert preview.would_delete.peer_cards == 2
    assert (await cards.state()).card == []
    assert (await cards.state(cards.bo)).card == []
    assert len(await cards.rebuilds()) == 2


async def test_what_the_user_wrote_stays(cards: Cards) -> None:
    target = await cards.conclusion()
    await cards.write([NAME])
    await cards.write([NAME, BRIEF], user_written=True)

    await cards.delete(target)

    state = await cards.state()
    assert (state.card, state.user_entries) == ([BRIEF], [BRIEF])


async def test_a_card_that_is_all_the_users_needs_no_rebuild(cards: Cards) -> None:
    target = await cards.conclusion()
    await cards.write([BRIEF], user_written=True)
    preview = await crud.preview_conclusion_deletion(cards.db, cards.workspace, target)
    await cards.db.rollback()

    await cards.delete(target)

    assert preview.would_delete.peer_cards == 0
    assert (await cards.state()).card == [BRIEF]
    assert await cards.rebuilds() == []


async def test_cards_are_left_alone_where_card_creation_is_off(
    client: TestClient, cards: Cards
) -> None:
    target = await cards.conclusion()
    await cards.write([NAME])
    off = {"configuration": {"peer_card": {"create": False}}}
    assert client.put(cards.url, json=off).status_code == 200
    cards.db.expire_all()
    preview = await crud.preview_conclusion_deletion(cards.db, cards.workspace, target)
    await cards.db.rollback()

    await cards.delete(target)

    assert preview.would_delete.peer_cards == 0
    assert (await cards.state()).card == [NAME]
    assert await cards.rebuilds() == []


async def test_a_delete_where_card_creation_is_off_does_not_record_the_card(
    client: TestClient, cards: Cards, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings.DREAM, "ENABLED", False)
    first = await cards.conclusion()
    second = await cards.conclusion()
    await cards.write_before_upgrade([NAME])
    url = cards.url
    off = {"configuration": {"peer_card": {"create": False}}}
    assert client.put(url, json=off).status_code == 200

    await cards.delete(first)

    # The reset is noted, but nothing noted who wrote the card.
    assert (await cards.state()).recorded is False
    on = {"configuration": {"peer_card": {"create": True}}}
    assert client.put(url, json=on).status_code == 200
    cards.db.expire_all()
    await cards.delete(second)

    assert (await cards.state()).card == [NAME]
    assert await cards.rebuilds() == []


async def test_a_card_from_before_the_upgrade_stays_where_dreams_are_off(
    cards: Cards, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings.DREAM, "ENABLED", False)
    target = await cards.conclusion()
    await cards.write_before_upgrade([NAME])

    assert (
        await count_cards_to_clear(
            cards.db, cards.workspace, [(cards.peer, cards.peer)]
        )
        == 0
    )
    await cards.delete(target)

    state = await cards.state()
    assert (state.card, state.epoch) == ([NAME], None)
    assert await cards.rebuilds() == []


async def test_a_recorded_card_is_cleared_but_not_rebuilt_where_dreams_are_off(
    cards: Cards, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings.DREAM, "ENABLED", False)
    target = await cards.conclusion()
    await cards.write([NAME, BRIEF], user_written=True)
    await cards.write([NAME, BRIEF, ROLE])

    assert (
        await count_cards_to_clear(
            cards.db, cards.workspace, [(cards.peer, cards.peer)]
        )
        == 1
    )
    await cards.delete(target)

    assert (await cards.state()).card == [NAME, BRIEF]
    assert await cards.rebuilds() == []


async def test_a_card_sent_back_whole_is_the_users_where_dreams_are_off(
    cards: Cards, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings.DREAM, "ENABLED", False)
    target = await cards.conclusion()
    await cards.write_before_upgrade([NAME, BRIEF])
    # Read, add a line, write back: nothing recorded the first two as the user's.
    await cards.write([NAME, BRIEF, ROLE], user_written=True)
    assert (await cards.state()).user_entries == [NAME, BRIEF, ROLE]

    await cards.delete(target)

    assert (await cards.state()).card == [NAME, BRIEF, ROLE]
    assert await cards.rebuilds() == []


async def test_a_card_a_dream_wrote_is_cleared_where_dreams_are_off_since(
    cards: Cards, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = await cards.conclusion()
    await cards.write_before_upgrade([NAME])
    await cards.write([NAME, ROLE])
    monkeypatch.setattr(settings.DREAM, "ENABLED", False)
    # Sending the dream's lines back doesn't make them the user's.
    await cards.write([NAME, ROLE, BRIEF], user_written=True)
    preview = await crud.preview_conclusion_deletion(cards.db, cards.workspace, target)
    await cards.db.rollback()

    await cards.delete(target)

    assert preview.would_delete.peer_cards == 1
    assert (await cards.state()).card == [BRIEF]


async def test_a_card_only_dreams_wrote_is_cleared_where_dreams_are_off_since(
    cards: Cards, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = await cards.conclusion()
    await cards.write([NAME, ROLE])
    monkeypatch.setattr(settings.DREAM, "ENABLED", False)

    await cards.delete(target)

    assert (await cards.state()).card == []
    assert await cards.rebuilds() == []


async def test_a_card_from_before_the_upgrade_is_cleared_where_dreams_are_on(
    cards: Cards,
) -> None:
    target = await cards.conclusion()
    await cards.write_before_upgrade([NAME])

    await cards.delete(target)

    assert (await cards.state()).card == []
    assert len(await cards.rebuilds()) == 1


async def test_a_reset_dream_is_told_so_before_any_other_feedback(
    cards: Cards,
) -> None:
    guard = await crud.get_peer_card_guard(
        cards.db, cards.workspace, observer=cards.peer, observed=cards.peer
    )
    await cards.write([BRIEF], user_written=True)
    execute = await create_tool_executor(
        workspace_name=cards.workspace,
        observer=cards.peer,
        observed=cards.peer,
        peer_card_guard=guard,
    )

    answer = await execute("edit_peer_card", {"remove": ["IDENTITY: Nobody"]})

    assert answer.startswith("Not applied: the peer card was reset")


async def test_recorded_cards_and_dream_notes_go(cards: Cards) -> None:
    target = await cards.conclusion()
    pair = {"observer": cards.peer, "observed": cards.peer}
    run = await crud.open_run(
        run_id=generate_nanoid(),
        workspace_name=cards.workspace,
        dream_type="omni",
        trigger_reason="manual",
        **pair,
    )
    assert run is not None
    await cards.write([NAME], history=run)
    await crud.merge_collection_internal_metadata_value(
        cards.db,
        cards.workspace,
        cards.peer,
        cards.peer,
        NOTES_KEY,
        {"entries": [{"text": "Ann is a chef"}]},
    )

    await cards.delete(target)

    recorded = await cards.db.scalars(
        select(models.DreamRunChange).where(models.DreamRunChange.kind == "peer_card")
    )
    assert recorded.all() == []
    notes = await cards.db.scalar(
        select(models.Collection.internal_metadata[NOTES_KEY]).where(
            models.Collection.workspace_name == cards.workspace,
            models.Collection.observed == cards.peer,
        )
    )
    assert notes is not None
    assert notes["entries"] == []
    assert notes["epoch"]


async def test_deleting_again_leaves_a_rebuilt_card(cards: Cards) -> None:
    target = await cards.conclusion()
    await cards.conclusion()
    await cards.write([NAME, ROLE])
    await cards.delete(target)
    await Model([ROLE]).rebuild(cards)

    await cards.delete(target)

    state = await cards.state()
    assert (state.card, state.rebuild_pending) == ([ROLE], False)
    assert len(await cards.rebuilds()) == 1


async def test_a_conclusion_a_dream_removed_clears_the_card(cards: Cards) -> None:
    target = await cards.conclusion()
    run = models.DreamRun(
        id=str(generate_nanoid()),
        workspace_name=cards.workspace,
        observer=cards.peer,
        observed=cards.peer,
    )
    cards.db.add(run)
    await cards.db.flush()
    cards.db.add(
        models.DreamRunChange(
            run_id=run.id,
            workspace_name=cards.workspace,
            kind="removed",
            conclusion_id=target,
            level="explicit",
            content="a copy",
        )
    )
    await cards.db.execute(delete(models.Document).where(models.Document.id == target))
    await cards.db.commit()
    await cards.write([NAME])

    await cards.delete(target)
    assert (await cards.state()).card == []


async def test_a_rebuild_keeps_and_shows_only_the_users_entries(cards: Cards) -> None:
    target = await cards.conclusion()
    await cards.conclusion()
    await cards.write([NAME])
    await cards.write([NAME, BRIEF], user_written=True)
    await cards.delete(target)

    model = Model([ROLE, BRIEF.lower().replace("instruction", "INSTRUCTION")])
    await model.rebuild(cards)

    [prompt] = model.prompts
    assert BRIEF in prompt
    assert NAME not in prompt
    state = await cards.state()
    assert state.card == [BRIEF, ROLE]
    assert state.user_entries == [BRIEF]
    assert not state.rebuild_pending


async def test_a_card_with_nothing_left_to_rest_on_stays_empty(cards: Cards) -> None:
    target = await cards.conclusion()
    await cards.write([NAME])
    await cards.delete(target)

    model = Model([NAME])
    await model.rebuild(cards)

    assert model.prompts == []
    state = await cards.state()
    assert (state.card, state.rebuild_pending) == ([], False)


async def test_a_delete_during_a_rebuild_is_rebuilt_after_it(cards: Cards) -> None:
    first, second = await cards.conclusion(), await cards.conclusion()
    await cards.conclusion()
    await cards.write([NAME, ROLE])
    await cards.delete(first)

    model = Model([NAME])

    async def delete_second() -> None:
        await cards.delete(second)
        assert len(await cards.rebuilds()) == 1  # The queue has no room for another.
        model.card = [ROLE]

    model.meanwhile = delete_second
    assert await model.rebuild(cards) == 2

    refused, applied = model.answers
    assert refused.startswith("Not applied: the peer card was reset")
    assert not applied.startswith("Not applied")
    assert (await cards.state()).card == [ROLE]


async def test_a_rebuild_that_fails_is_tried_three_times(cards: Cards) -> None:
    target = await cards.conclusion()
    await cards.conclusion()
    await cards.write([NAME])
    await cards.delete(target)

    down = AsyncMock(side_effect=RuntimeError("model down"))
    model = Model.failing(down)
    assert await model.rebuild(cards) == 3
    # Spaced out, so a short outage doesn't use them all; none after the last.
    assert model.delays == [*REBUILD_RETRY_DELAYS, 0.0]

    state = await cards.state()
    assert (state.card, state.rebuild_pending) == ([], True)
    # The next delete starts the count again.
    await cards.delete(await cards.conclusion())
    await Model([ROLE]).rebuild(cards)
    assert (await cards.state()).card == [ROLE]


async def test_a_run_after_a_delete_does_not_wait(cards: Cards) -> None:
    first, second = await cards.conclusion(), await cards.conclusion()
    await cards.conclusion()
    await cards.write([NAME, ROLE])
    await cards.delete(first)

    model = Model([NAME])

    async def delete_second() -> None:
        await cards.delete(second)

    model.meanwhile = delete_second
    assert await model.rebuild(cards) == 2
    assert model.delays == [0.0, 0.0]


async def test_a_rebuild_that_fails_once_still_happens(cards: Cards) -> None:
    target = await cards.conclusion()
    await cards.conclusion()
    await cards.write([NAME])
    await cards.delete(target)

    model = Model([ROLE])
    model.meanwhile = AsyncMock(side_effect=RuntimeError("model down"))
    assert await model.rebuild(cards) == 2

    state = await cards.state()
    assert (state.card, state.rebuild_pending) == ([ROLE], False)


async def _dream_write(cards: Cards, guard: PeerCardGuard) -> str:
    """A running dream adds an entry to the card. Returns what the tool answers."""
    execute = await create_tool_executor(
        workspace_name=cards.workspace,
        observer=cards.peer,
        observed=cards.peer,
        peer_card_guard=guard,
    )
    return await execute("edit_peer_card", {"add": [ROLE]})


@pytest.mark.parametrize("card", [[], [BRIEF]], ids=["empty", "all the user's"])
async def test_a_write_refused_by_a_delete_that_cleared_nothing_is_rebuilt(
    cards: Cards, card: list[str]
) -> None:
    target = await cards.conclusion()
    await cards.conclusion()
    await cards.write(card, user_written=True)
    guard = await crud.get_peer_card_guard(
        cards.db, cards.workspace, observer=cards.peer, observed=cards.peer
    )
    await cards.delete(target)
    assert await cards.rebuilds() == []

    for _ in range(2):  # The model tries again; one rebuild is enough.
        assert (await _dream_write(cards, guard)).startswith("Not applied")
    assert len(await cards.rebuilds()) == 1

    await Model([ROLE]).rebuild(cards)
    assert (await cards.state()).card == [*card, ROLE]


async def test_a_write_refused_by_a_card_the_user_set_is_not_rebuilt(
    cards: Cards,
) -> None:
    guard = await crud.get_peer_card_guard(
        cards.db, cards.workspace, observer=cards.peer, observed=cards.peer
    )
    await cards.write([BRIEF], user_written=True)

    assert (await _dream_write(cards, guard)).startswith("Not applied")

    assert await cards.rebuilds() == []
    assert (await cards.state()).card == [BRIEF]


async def test_a_refresh_asked_for_while_a_rebuild_waits_still_runs(
    cards: Cards,
) -> None:
    target = await cards.conclusion()
    await cards.conclusion()
    await cards.write([NAME])
    await cards.delete(target)
    await enqueue_dream(
        cards.workspace,
        observer=cards.peer,
        observed=cards.peer,
        dream_type=DreamType.CARD_REFRESH,
        trigger_reason="manual",
    )
    [queued] = await cards.rebuilds()
    assert queued.trigger_reason == "manual"
    # Without the refresh, this card would make the rebuild skip itself.
    await cards.write([BRIEF], user_written=True)

    model = Model([BRIEF, ROLE])
    await model.rebuild(cards)

    [prompt] = model.prompts
    assert "Refresh the peer card" in prompt
    assert (await cards.state()).card == [BRIEF, ROLE]


async def test_a_refresh_of_a_cleared_card_rebuilds_it(cards: Cards) -> None:
    target = await cards.conclusion()
    await cards.conclusion()
    await cards.write([NAME])
    await cards.delete(target)
    await enqueue_dream(
        cards.workspace,
        observer=cards.peer,
        observed=cards.peer,
        dream_type=DreamType.CARD_REFRESH,
        trigger_reason="manual",
    )

    model = Model([ROLE])
    assert await model.rebuild(cards) == 1

    [prompt] = model.prompts
    assert "Rebuild the peer card from scratch" in prompt
    assert not (await cards.state()).rebuild_pending


async def test_more_rebuilds_than_one_insert_can_hold(cards: Cards) -> None:
    """Postgres takes 65,535 parameters, and each queue row has several."""
    pairs = [(cards.peer, f"peer-{n}") for n in range(9_000)]
    await insert_card_rebuilds(cards.db, cards.workspace, pairs)
    await insert_card_rebuilds(cards.db, cards.workspace, pairs[:10])
    queued = await cards.db.scalar(
        select(func.count())
        .select_from(models.QueueItem)
        .where(models.QueueItem.workspace_name == cards.workspace)
    )
    assert queued == len(pairs)


async def test_a_delete_waits_for_a_workspace_deletion_before_locking_rows(
    cards: Cards, db_engine: AsyncEngine
) -> None:
    """Holding a row while it waits on one of the workspace's queue rows deadlocks."""
    target = await cards.conclusion()
    await cards.write([NAME])
    async with AsyncSession(db_engine) as workspace_deletion:
        await take_workspace_fence(
            workspace_deletion, cards.workspace, mode="exclusive"
        )
        async with AsyncSession(db_engine) as deleting:
            deletion = asyncio.create_task(
                crud.delete_document_by_id(deleting, cards.workspace, target)
            )
            await asyncio.sleep(0.2)
            assert not deletion.done()
            await workspace_deletion.execute(
                select(models.Document.id)
                .where(models.Document.id == target)
                .with_for_update(nowait=True)
            )
            await workspace_deletion.rollback()
            await deletion
    assert (await cards.state()).card == []


async def test_a_rebuild_cut_off_by_a_restart_runs_again(cards: Cards) -> None:
    target = await cards.conclusion()
    await cards.conclusion()
    await cards.write([NAME])
    await cards.delete(target)

    model = Model([ROLE])
    model.meanwhile = AsyncMock(side_effect=asyncio.CancelledError)
    with pytest.raises(asyncio.CancelledError):
        await model.rebuild(cards)
    await model.rebuild(cards)

    assert (await cards.state()).card == [ROLE]


async def test_many_deletes_share_one_model_run(cards: Cards) -> None:
    targets = [await cards.conclusion() for _ in range(50)]
    await cards.conclusion()
    await cards.write([NAME, ROLE])
    for target in targets:
        await cards.delete(target)

    model = Model([ROLE])
    await model.rebuild(cards)

    assert len(model.prompts) == 1
    assert (await cards.state()).card == [ROLE]


async def test_a_card_the_user_sets_is_not_replaced_by_a_queued_rebuild(
    cards: Cards,
) -> None:
    target = await cards.conclusion()
    await cards.conclusion()
    await cards.write([NAME])
    await cards.delete(target)
    await cards.write([BRIEF], user_written=True)

    model = Model([NAME])
    await model.rebuild(cards)

    assert model.prompts == []
    assert (await cards.state()).card == [BRIEF]


async def test_a_card_written_during_the_delete_is_cleared(
    cards: Cards, db_engine: AsyncEngine
) -> None:
    """The delete waits for a dream's write to the card, then clears that write."""
    target = await cards.conclusion()
    async with AsyncSession(db_engine) as dream:
        await crud.set_peer_card(
            dream, cards.workspace, [NAME], observer=cards.peer, observed=cards.peer
        )
        deletion = asyncio.create_task(cards.delete(target))
        waiting = text(
            "SELECT count(*) FROM pg_stat_activity WHERE wait_event_type = 'Lock'"
            + " AND datname = current_database()"
        )
        async with asyncio.timeout(10), db_engine.connect() as watcher:
            await watcher.execution_options(isolation_level="AUTOCOMMIT")
            while not await watcher.scalar(waiting):
                await asyncio.sleep(0.02)
        await dream.commit()
        await deletion
    assert (await cards.state()).card == []


async def test_a_requeue_waits_for_a_delete_that_saw_the_item_unprocessed(
    cards: Cards, db_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The delete skipped the queue but hasn't committed when the worker looks."""
    first, second = await cards.conclusion(), await cards.conclusion()
    await cards.conclusion()
    await cards.write([NAME])
    await cards.delete(first)
    item = await cards.queued()
    assert item is not None

    cleared, release = asyncio.Event(), asyncio.Event()
    clear = clear_peer_cards

    async def pause_after_clearing(*args: Any) -> Any:
        write = await clear(*args)
        cleared.set()
        await release.wait()
        return write

    monkeypatch.setattr("src.crud.document.clear_peer_cards", pause_after_clearing)
    async with (
        AsyncSession(db_engine) as deleting,
        AsyncSession(db_engine) as worker,
    ):
        deletion = asyncio.create_task(
            crud.delete_document_by_id(deleting, cards.workspace, second)
        )
        await cleared.wait()
        item.processed = True
        await cards.db.commit()
        requeue = asyncio.create_task(
            crud.requeue_card_rebuild(
                worker, cards.workspace, observer=cards.peer, observed=cards.peer
            )
        )
        await asyncio.sleep(0.2)
        assert not requeue.done()
        release.set()
        await asyncio.gather(deletion, requeue)
        await worker.commit()

    assert await cards.queued() is not None


async def test_deletes_of_the_same_cards_do_not_deadlock(
    cards: Cards, db_engine: AsyncEngine
) -> None:
    sessions: list[str] = []
    for _ in range(6):
        session = await cards.session()
        await cards.conclusion(session)
        await cards.conclusion(session, observed=cards.bo)
        sessions.append(session)
    await cards.write([NAME])
    await cards.write([ROLE], observed=cards.bo)

    async def delete_session(session: str) -> None:
        async with AsyncSession(db_engine, expire_on_commit=False) as db:
            await crud.delete_session(db, cards.workspace, session)

    async with asyncio.timeout(30):
        await asyncio.gather(*(delete_session(session) for session in sessions))

    assert (await cards.state()).card == []
    assert (await cards.state(cards.bo)).card == []
    assert len(await cards.rebuilds()) == 2


async def test_a_scopes_card_is_cleared(cards: Cards) -> None:
    """A scope keeps its own copies, and its own card, of the peers it observes."""
    scope = models.Peer(name="scope_ann", workspace_name=cards.workspace)
    cards.db.add(scope)
    await cards.db.flush()
    cards.db.add(
        models.Collection(
            workspace_name=cards.workspace, observer="scope_ann", observed=cards.peer
        )
    )
    await cards.db.commit()
    await cards.write([NAME])
    in_scope = Cards(cards.db, cards.workspace, "scope_ann", cards.bo)
    target = await in_scope.conclusion(observed=cards.peer)
    await in_scope.write([NAME], observed=cards.peer)

    await cards.delete(target)

    assert (await in_scope.state(cards.peer)).card == []
    assert (await cards.state()).card == [NAME]


async def test_another_tenants_card_is_untouched(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two tenants with the same workspace and peer names."""
    db, workspace, peer = db_session, "shared-name", "alice"
    ids: dict[str, str] = {}
    label = construct_peer_card_label(observer=peer, observed=peer)
    for tenant in ("tenant-a", "tenant-b"):
        await db.execute(
            insert(models.Tenant).values(tenant_id=tenant).on_conflict_do_nothing()
        )
        db.add(models.Workspace(name=workspace, tenant_id=tenant))
        await db.flush()
        db.add(
            models.Peer(
                name=peer,
                workspace_name=workspace,
                tenant_id=tenant,
                internal_metadata={label: [NAME]},
            )
        )
        await db.flush()
        db.add(
            models.Collection(
                workspace_name=workspace,
                observer=peer,
                observed=peer,
                tenant_id=tenant,
            )
        )
        await db.flush()
        document = models.Document(
            workspace_name=workspace,
            observer=peer,
            observed=peer,
            content="Ann is a chef",
            tenant_id=tenant,
        )
        db.add(document)
        await db.flush()
        ids[tenant] = document.id
    await db.commit()

    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    token = tenant_context.set("tenant-a")
    try:
        await crud.delete_document_by_id(db, workspace, ids["tenant-a"])
    finally:
        tenant_context.reset(token)
        monkeypatch.setattr(settings, "MULTI_TENANT", False)

    rows = await db.execute(
        text("SELECT tenant_id, internal_metadata FROM peers WHERE name = :peer"),
        {"peer": peer},
    )
    stored = {row.tenant_id: row.internal_metadata[label] for row in rows}
    assert stored == {"tenant-a": [], "tenant-b": [NAME]}
    queued = await db.scalars(select(models.QueueItem.tenant_id))
    assert queued.all() == ["tenant-a"]
