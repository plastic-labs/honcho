"""`dry_run` on the delete routes: it counts what the delete removes, and removes nothing."""

import asyncio
from collections import Counter
from typing import Any

import pytest
from fastapi.testclient import TestClient
from nanoid import generate as generate_nanoid
from sqlalchemy import func, select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from src import crud, models
from src.config import settings
from src.crud import deletion_plan
from src.db import tenant_context
from src.exceptions import DeletionPreviewTimeoutError
from src.security import JWTParams, create_jwt


class Memory:
    """A workspace with one collection, and helpers to fill it."""

    def __init__(self, db: AsyncSession, workspace: str, peer: str) -> None:
        self.db: AsyncSession = db
        self.workspace: str = workspace
        self.peer: str = peer

    @property
    def url(self) -> str:
        return f"/v3/workspaces/{self.workspace}"

    async def session(self, *, messages: int = 0) -> tuple[str, list[str]]:
        session = models.Session(
            name=str(generate_nanoid()), workspace_name=self.workspace
        )
        self.db.add(session)
        await self.db.flush()
        rows = [
            models.Message(
                session_name=session.name,
                workspace_name=self.workspace,
                peer_name=self.peer,
                content=f"message {i}",
                seq_in_session=i + 1,
            )
            for i in range(messages)
        ]
        self.db.add_all(rows)
        await self.db.commit()
        return session.name, [row.public_id for row in rows]

    async def conclusion(
        self,
        session: str | None,
        *,
        level: str = "explicit",
        sources: list[str] | None = None,
        cites: list[str] | None = None,
        legacy: dict[str, Any] | None = None,
        conclusion_id: str | None = None,
    ) -> str:
        document = models.Document(
            id=conclusion_id or str(generate_nanoid()),
            workspace_name=self.workspace,
            observer=self.peer,
            observed=self.peer,
            content=str(generate_nanoid()),
            session_name=session,
            level=level,
            **(legacy or {}),
        )
        self.db.add(document)
        await self.db.flush()
        self.db.add_all(
            models.DocumentSource(
                derived_id=document.id,
                source_id=source,
                position=i,
                workspace_name=self.workspace,
            )
            for i, source in enumerate(sources or [])
        )
        self.db.add_all(
            models.ConclusionSourceMessage(
                conclusion_id=document.id,
                message_id=message,
                position=i,
                workspace_name=self.workspace,
            )
            for i, message in enumerate(cites or [])
        )
        await self.db.commit()
        return document.id

    async def dream_removes(
        self, conclusion: str, *, sources: list[str] | None = None
    ) -> None:
        """Remove a conclusion as a dream does, then sweep its row as the reconciler does."""
        document = (
            await self.db.scalars(
                select(models.Document).where(models.Document.id == conclusion)
            )
        ).one()
        run = models.DreamRun(
            id=str(generate_nanoid()),
            workspace_name=self.workspace,
            observer=self.peer,
            observed=self.peer,
        )
        self.db.add(run)
        await self.db.flush()
        if sources:
            self.db.add(
                models.DreamRunChange(
                    run_id=run.id,
                    workspace_name=self.workspace,
                    kind="created",
                    conclusion_id=conclusion,
                    level=document.level,
                    source_ids=sources,
                )
            )
        self.db.add(
            models.DreamRunChange(
                run_id=run.id,
                workspace_name=self.workspace,
                kind="removed",
                conclusion_id=conclusion,
                level=document.level,
                content="a copy",
                session_name=document.session_name,
            )
        )
        await self.db.delete(document)
        await self.db.commit()

    async def live(self) -> dict[str, str]:
        """Every live conclusion's level, by ID."""
        rows = await self.db.execute(
            select(models.Document.id, models.Document.level).where(
                models.Document.workspace_name == self.workspace,
                models.Document.deleted_at.is_(None),
            )
        )
        return {row.id: row.level for row in rows}

    async def snapshot(self) -> dict[str, Any]:
        """What a dry run must leave alone."""
        counts: dict[str, Any] = {
            model.__tablename__: await self.db.scalar(
                select(func.count()).select_from(model)
            )
            for model in (
                models.Workspace,
                models.Peer,
                models.Session,
                models.Message,
                models.DocumentSource,
                models.ConclusionSourceMessage,
                models.DreamRunChange,
                models.QueueItem,
            )
        }
        counts["live"] = await self.live()
        counts["active"] = await self.db.scalar(
            select(func.count())
            .select_from(models.Session)
            .where(models.Session.is_active.is_(True))
        )
        return counts


@pytest.fixture
async def memory(
    db_session: AsyncSession, sample_data: tuple[models.Workspace, models.Peer]
) -> Memory:
    workspace, peer = sample_data
    db_session.add(
        models.Collection(
            workspace_name=workspace.name, observer=peer.name, observed=peer.name
        )
    )
    await db_session.commit()
    return Memory(db_session, workspace.name, peer.name)


async def _preview(client: TestClient, memory: Memory, path: str) -> dict[str, Any]:
    """The dry run's `would_delete`, having checked that it changed nothing."""
    before = await memory.snapshot()
    response = client.delete(f"{memory.url}{path}", params={"dry_run": "true"})
    assert response.status_code == 200, response.text
    assert await memory.snapshot() == before
    body = response.json()
    assert body["dry_run"] is True
    return body["would_delete"]


def _conclusions(removed: dict[str, str], *, derived: int = 0) -> dict[str, Any]:
    return {
        "total": len(removed),
        "direct": len(removed) - derived,
        "derived": derived,
        "by_level": dict(Counter(removed.values())),
    }


async def test_session_preview_equals_the_delete(
    client: TestClient, memory: Memory
) -> None:
    session, _ = await memory.session(messages=3)
    other, _ = await memory.session(messages=2)
    await memory.conclusion(session)
    await memory.conclusion(session, level="deductive")
    await memory.conclusion(other)

    preview = await _preview(client, memory, f"/sessions/{session}")

    before = await memory.live()
    result = await crud.delete_session(memory.db, memory.workspace, session)
    after = await memory.live()
    removed = {i: level for i, level in before.items() if i not in after}
    assert len(removed) == 2
    assert preview == {
        "sessions": 1,
        "messages": result.messages_deleted,
        "conclusions": _conclusions(removed),
    }
    assert result.messages_deleted == 3
    assert result.conclusions_deleted == 2


async def test_conclusion_preview_equals_the_delete(
    client: TestClient, memory: Memory
) -> None:
    session, _ = await memory.session()
    target = await memory.conclusion(session)
    await memory.conclusion(session)

    preview = await _preview(client, memory, f"/conclusions/{target}")

    before = await memory.live()
    assert client.delete(f"{memory.url}/conclusions/{target}").status_code == 204
    after = await memory.live()
    removed = {i: level for i, level in before.items() if i not in after}
    assert set(removed) == {target}
    assert preview == {
        "sessions": 0,
        "messages": 0,
        "conclusions": _conclusions(removed),
    }


async def test_conclusion_preview_404s_when_the_delete_would(
    client: TestClient, memory: Memory
) -> None:
    swept = await memory.conclusion(None)
    assert client.delete(f"{memory.url}/conclusions/{swept}").status_code == 204
    await memory.db.execute(text("DELETE FROM documents WHERE id = :id"), {"id": swept})
    await memory.db.commit()
    for conclusion in (swept, "missing"):
        url = f"{memory.url}/conclusions/{conclusion}"
        assert client.delete(url, params={"dry_run": "true"}).status_code == 404
        assert client.delete(url).status_code == 404


async def test_deleting_a_list_succeeds_when_one_took_another(
    client: TestClient, memory: Memory
) -> None:
    premise = await memory.conclusion(None)
    derived = await memory.conclusion(None, level="deductive", sources=[premise])
    kept = await memory.conclusion(None)
    assert client.delete(f"{memory.url}/conclusions/{premise}").status_code == 204

    preview = await _preview(client, memory, f"/conclusions/{derived}")
    assert preview["conclusions"]["total"] == 0
    assert client.delete(f"{memory.url}/conclusions/{derived}").status_code == 204
    assert set(await memory.live()) == {kept}


async def test_workspace_preview_equals_the_delete(
    client: TestClient, memory: Memory
) -> None:
    session, _ = await memory.session(messages=2)
    await memory.conclusion(session)
    await memory.conclusion(None, level="inductive")
    await memory.db.execute(
        text("UPDATE sessions SET is_active = false WHERE name = :name"),
        {"name": session},
    )
    await memory.db.commit()

    preview = await _preview(client, memory, "")

    live = await memory.live()
    result = await crud.delete_workspace(memory.db, memory.workspace)
    assert preview == {
        "peers": result.peers_deleted,
        "sessions": result.sessions_deleted,
        "messages": result.messages_deleted,
        "conclusions": _conclusions(live),
    }
    assert result.conclusions_deleted == 2


async def test_workspace_preview_with_active_sessions_is_a_409_with_counts(
    client: TestClient, memory: Memory
) -> None:
    session, _ = await memory.session(messages=2)
    await memory.conclusion(session)
    before = await memory.snapshot()

    refused = client.delete(memory.url)
    response = client.delete(memory.url, params={"dry_run": "true"})

    assert await memory.snapshot() == before
    assert response.status_code == refused.status_code == 409
    body = response.json()
    assert body["detail"] == refused.json()["detail"]
    counts = body["preview"]["would_delete"]
    assert (counts["sessions"], counts["messages"]) == (1, 2)
    assert counts["conclusions"]["total"] == 1


async def test_preview_of_a_missing_or_deleted_target_is_a_404(
    client: TestClient, memory: Memory
) -> None:
    session, _ = await memory.session()
    assert client.delete(f"{memory.url}/sessions/{session}").status_code == 202
    for url in (
        f"{memory.url}/sessions/{session}",
        f"{memory.url}/sessions/missing",
        "/v3/workspaces/missing-workspace",
    ):
        assert client.delete(url, params={"dry_run": "true"}).status_code == 404


async def test_an_unreadable_dry_run_deletes_nothing(
    client: TestClient, memory: Memory
) -> None:
    session, _ = await memory.session(messages=1)
    conclusion = await memory.conclusion(session)
    before = await memory.snapshot()
    for path in (f"/sessions/{session}", f"/conclusions/{conclusion}", ""):
        for value in ("perhaps", ""):
            response = client.delete(f"{memory.url}{path}?dry_run={value}")
            assert response.status_code == 422, (path, response.text)
    assert await memory.snapshot() == before


async def test_other_query_parameters_are_ignored(
    client: TestClient, memory: Memory
) -> None:
    """The SDKs add their `default_query` to every request, deletes included."""
    session, _ = await memory.session()
    conclusion = await memory.conclusion(session)
    url = f"{memory.url}/conclusions/{conclusion}"
    preview = client.delete(url, params={"dry_run": "true", "team": "a"})
    assert preview.status_code == 200
    assert client.delete(url, params={"team": "a"}).status_code == 204
    assert await memory.live() == {}


async def test_dry_run_false_deletes(client: TestClient, memory: Memory) -> None:
    session, _ = await memory.session()
    conclusion = await memory.conclusion(session)
    response = client.delete(
        f"{memory.url}/conclusions/{conclusion}", params={"dry_run": "false"}
    )
    assert response.status_code == 204
    assert await memory.live() == {}


async def test_a_preview_that_runs_out_of_time_is_a_503(
    client: TestClient, memory: Memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, _ = await memory.session()

    async def slow(db: AsyncSession, *_: Any) -> int:
        await db.execute(text("SELECT pg_sleep(5)"))
        return 0

    monkeypatch.setattr(deletion_plan, "_PREVIEW_BUDGET_MS", 50)
    monkeypatch.setattr(deletion_plan, "_count", slow)
    response = client.delete(
        f"{memory.url}/sessions/{session}", params={"dry_run": "true"}
    )
    assert response.status_code == 503
    assert "Nothing was deleted" in response.json()["detail"]


async def test_a_previews_statements_share_one_time_budget(
    memory: Memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each count fits the budget alone; together they don't."""

    async def slow(db: AsyncSession, *_: Any) -> int:
        await deletion_plan._bound_statement(db)  # pyright: ignore[reportPrivateUsage]
        await db.execute(text("SELECT pg_sleep(0.3)"))
        return 0

    monkeypatch.setattr(deletion_plan, "_PREVIEW_BUDGET_MS", 500)
    monkeypatch.setattr(deletion_plan, "_count", slow)
    with pytest.raises(DeletionPreviewTimeoutError):
        await crud.preview_workspace_deletion(memory.db, memory.workspace)
    await memory.db.rollback()


async def test_a_preview_keeps_a_lower_server_timeout(memory: Memory) -> None:
    await memory.db.execute(text("SET LOCAL statement_timeout = '700ms'"))
    await crud.preview_workspace_deletion(memory.db, memory.workspace)
    left = await memory.db.scalar(
        text("SELECT setting::int FROM pg_settings WHERE name = 'statement_timeout'")
    )
    assert left is not None and 0 < left <= 700
    await memory.db.rollback()


async def _delete_conclusion_and_compare(
    client: TestClient, memory: Memory, target: str, *, derived: int
) -> set[str]:
    """Preview, delete, check they agree, and return what went."""
    preview = await _preview(client, memory, f"/conclusions/{target}")
    before = await memory.live()
    assert client.delete(f"{memory.url}/conclusions/{target}").status_code == 204
    after = await memory.live()
    removed = {i: level for i, level in before.items() if i not in after}
    assert preview["conclusions"] == _conclusions(removed, derived=derived)
    return set(removed)


async def test_a_conclusion_takes_everything_derived_from_it(
    client: TestClient, memory: Memory
) -> None:
    session, _ = await memory.session()
    target = await memory.conclusion(session)
    kept = await memory.conclusion(session)
    # Rests on one deleted source and one live one: it still states the deleted fact.
    child = await memory.conclusion(None, level="deductive", sources=[target, kept])
    grandchild = await memory.conclusion(None, level="inductive", sources=[child])
    await memory.conclusion(None, level="deductive", sources=[kept])

    removed = await _delete_conclusion_and_compare(client, memory, target, derived=2)
    assert removed == {target, child, grandchild}


async def test_a_derived_conclusion_leaves_its_sources(
    client: TestClient, memory: Memory
) -> None:
    source = await memory.conclusion(None)
    target = await memory.conclusion(None, level="deductive", sources=[source])
    removed = await _delete_conclusion_and_compare(client, memory, target, derived=0)
    assert removed == {target}


async def test_a_cycle_of_sources_ends(client: TestClient, memory: Memory) -> None:
    first = await memory.conclusion(None, level="deductive")
    second = await memory.conclusion(None, level="deductive", sources=[first])
    memory.db.add(
        models.DocumentSource(
            derived_id=first, source_id=second, workspace_name=memory.workspace
        )
    )
    await memory.db.commit()
    removed = await _delete_conclusion_and_compare(client, memory, first, derived=1)
    assert removed == {first, second}


@pytest.mark.parametrize("column", ["legacy", "source_ids", "premise_ids"])
async def test_links_still_in_the_old_columns_are_followed(
    client: TestClient, memory: Memory, column: str
) -> None:
    target = await memory.conclusion(None)
    legacy: dict[str, Any] = (
        {"legacy_source_ids": [target]}
        if column == "legacy"
        else {"internal_metadata": {column: [target]}}
    )
    child = await memory.conclusion(None, level="deductive", legacy=legacy)
    grandchild = await memory.conclusion(None, level="inductive", sources=[child])
    await memory.conclusion(None, legacy={"internal_metadata": {column: "not a list"}})

    removed = await _delete_conclusion_and_compare(client, memory, target, derived=2)
    assert removed == {target, child, grandchild}


async def test_a_deleted_link_in_the_chain_is_followed(
    client: TestClient, memory: Memory
) -> None:
    """A dream may have replaced the middle conclusion; what rests on it still stands."""
    target = await memory.conclusion(None)
    middle = await memory.conclusion(None, level="deductive", sources=[target])
    last = await memory.conclusion(None, level="inductive", sources=[middle])
    await memory.db.execute(
        text("UPDATE documents SET deleted_at = now() WHERE id = :id"), {"id": middle}
    )
    await memory.db.commit()
    removed = await _delete_conclusion_and_compare(client, memory, target, derived=1)
    assert removed == {target, last}


async def test_a_link_the_reconciler_swept_is_followed(
    client: TestClient, memory: Memory
) -> None:
    """The middle conclusion's row and its links are gone; only history has them."""
    target = await memory.conclusion(None)
    kept = await memory.conclusion(None)
    middle = await memory.conclusion(None, level="deductive", sources=[target])
    last = await memory.conclusion(None, level="inductive", sources=[middle])
    unrelated = await memory.conclusion(None, level="deductive", sources=[kept])
    await memory.dream_removes(middle, sources=[target])
    await memory.dream_removes(unrelated, sources=[kept])

    removed = await _delete_conclusion_and_compare(client, memory, target, derived=1)
    assert removed == {target, last}
    assert set(await memory.live()) == {kept}


async def test_another_workspace_is_not_reached(
    client: TestClient, memory: Memory
) -> None:
    target = await memory.conclusion(None)
    workspace = models.Workspace(name=str(generate_nanoid()))
    memory.db.add(workspace)
    await memory.db.flush()
    memory.db.add(models.Peer(name=memory.peer, workspace_name=workspace.name))
    await memory.db.flush()
    memory.db.add(
        models.Collection(
            workspace_name=workspace.name, observer=memory.peer, observed=memory.peer
        )
    )
    await memory.db.commit()
    other = Memory(memory.db, workspace.name, memory.peer)
    outside = await other.conclusion(None, level="deductive", sources=[target])

    removed = await _delete_conclusion_and_compare(client, memory, target, derived=0)
    assert removed == {target}
    assert set(await other.live()) == {outside}
    response = client.delete(f"{memory.url}/conclusions/{outside}")
    assert response.status_code == 404
    assert set(await other.live()) == {outside}


async def test_history_copies_of_derived_conclusions_go_too(
    client: TestClient, memory: Memory
) -> None:
    target = await memory.conclusion(None)
    child = await memory.conclusion(None, level="deductive", sources=[target])
    unrelated = await memory.conclusion(None)
    run = models.DreamRun(
        id=str(generate_nanoid()),
        workspace_name=memory.workspace,
        observer=memory.peer,
        observed=memory.peer,
    )
    memory.db.add(run)
    await memory.db.flush()
    for conclusion in (child, unrelated):
        memory.db.add(
            models.DreamRunChange(
                run_id=run.id,
                workspace_name=memory.workspace,
                kind="removed",
                specialist="deduction",
                conclusion_id=conclusion,
                content="a copy",
                level="deductive",
            )
        )
    await memory.db.commit()

    assert client.delete(f"{memory.url}/conclusions/{target}").status_code == 204
    kept = await memory.db.scalars(select(models.DreamRunChange.conclusion_id))
    assert list(kept) == [unrelated]


async def test_a_dreams_own_delete_leaves_derivations(memory: Memory) -> None:
    source = await memory.conclusion(None)
    child = await memory.conclusion(None, level="deductive", sources=[source])
    await crud.delete_documents(
        memory.db,
        memory.workspace,
        [source],
        observer=memory.peer,
        observed=memory.peer,
    )
    await memory.db.commit()
    assert set(await memory.live()) == {child}


async def test_a_session_takes_what_rests_on_it_elsewhere(
    client: TestClient, memory: Memory
) -> None:
    session, messages = await memory.session(messages=2)
    other, other_messages = await memory.session(messages=1)
    stored = await memory.conclusion(session, cites=[messages[0]])
    kept = await memory.conclusion(other, cites=other_messages)
    derived = await memory.conclusion(None, level="deductive", sources=[stored, kept])
    further = await memory.conclusion(None, level="inductive", sources=[derived])
    # Stored under another session, but drawn from this one's messages.
    citing = await memory.conclusion(other, cites=[messages[1], other_messages[0]])
    await memory.conclusion(None, level="deductive", sources=[kept])
    run = models.DreamRun(
        id=str(generate_nanoid()),
        workspace_name=memory.workspace,
        observer=memory.peer,
        observed=memory.peer,
    )
    memory.db.add(run)
    await memory.db.flush()
    memory.db.add_all(
        models.DreamRunChange(
            run_id=run.id,
            workspace_name=memory.workspace,
            kind="removed",
            conclusion_id=conclusion,
            content="a copy",
            level="deductive",
        )
        for conclusion in (derived, kept)
    )
    await memory.db.commit()

    preview = await _preview(client, memory, f"/sessions/{session}")

    before = await memory.live()
    result = await crud.delete_session(memory.db, memory.workspace, session)
    after = await memory.live()
    removed = {i: level for i, level in before.items() if i not in after}
    assert set(removed) == {stored, derived, further, citing}
    assert preview["conclusions"] == _conclusions(removed, derived=3)
    assert result.conclusions_deleted == 4
    copies = await memory.db.scalars(select(models.DreamRunChange.conclusion_id))
    assert list(copies) == [kept]


async def test_a_session_takes_what_rested_on_a_conclusion_a_dream_removed(
    client: TestClient, memory: Memory
) -> None:
    session, _ = await memory.session()
    stored = await memory.conclusion(session)
    derived = await memory.conclusion(None, level="deductive", sources=[stored])
    await memory.dream_removes(stored)

    preview = await _preview(client, memory, f"/sessions/{session}")
    assert preview["conclusions"] == _conclusions({derived: "deductive"}, derived=1)
    result = await crud.delete_session(memory.db, memory.workspace, session)
    assert result.conclusions_deleted == 1
    assert await memory.live() == {}


async def test_a_session_delete_locks_conclusions_in_id_order(
    memory: Memory, db_engine: AsyncEngine
) -> None:
    """Another writer that locks in id order gets past it, not into a deadlock."""
    session, _ = await memory.session()
    first = await memory.conclusion(session, conclusion_id="A" * 21)
    last = await memory.conclusion(
        None, level="deductive", sources=[first], conclusion_id="z" * 21
    )
    lock = text("SELECT id FROM documents WHERE id = :id FOR UPDATE")
    async with AsyncSession(db_engine) as other:
        await other.execute(lock, {"id": first})
        deletion = asyncio.create_task(
            crud.delete_session(memory.db, memory.workspace, session)
        )
        waiting = text(
            "SELECT count(*) FROM pg_stat_activity WHERE wait_event_type = 'Lock'"
            + " AND datname = current_database()"
        )
        # Autocommit: a transaction would keep seeing its first read of this view.
        async with asyncio.timeout(10), db_engine.connect() as watcher:
            await watcher.execution_options(isolation_level="AUTOCOMMIT")
            while not await watcher.scalar(waiting):
                await asyncio.sleep(0.02)
        await other.execute(lock, {"id": last})
        await other.rollback()
        result = await deletion
    assert result.conclusions_deleted == 2


async def test_a_session_of_the_same_name_in_another_workspace_is_untouched(
    client: TestClient, memory: Memory
) -> None:
    session, _ = await memory.session(messages=1)
    await memory.conclusion(session)
    workspace = models.Workspace(name=str(generate_nanoid()))
    memory.db.add(workspace)
    await memory.db.flush()
    memory.db.add_all(
        [
            models.Peer(name=memory.peer, workspace_name=workspace.name),
            models.Session(name=session, workspace_name=workspace.name),
        ]
    )
    await memory.db.flush()
    memory.db.add(
        models.Collection(
            workspace_name=workspace.name, observer=memory.peer, observed=memory.peer
        )
    )
    await memory.db.commit()
    other = Memory(memory.db, workspace.name, memory.peer)
    outside = await other.conclusion(session)

    preview = await _preview(client, memory, f"/sessions/{session}")
    assert preview["conclusions"]["total"] == 1
    await crud.delete_session(memory.db, memory.workspace, session)
    assert set(await other.live()) == {outside}


async def test_another_tenants_conclusions_are_not_reached(
    memory: Memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same names and even a link naming the other tenant's conclusion."""
    db = memory.db
    workspace, session, peer = "shared-name", "shared-session", "alice"
    ids: dict[str, dict[str, str]] = {}
    for tenant in ("tenant-a", "tenant-b"):
        await db.execute(
            insert(models.Tenant).values(tenant_id=tenant).on_conflict_do_nothing()
        )
        db.add(models.Workspace(name=workspace, tenant_id=tenant))
        await db.flush()
        db.add_all(
            [
                models.Peer(name=peer, workspace_name=workspace, tenant_id=tenant),
                models.Session(
                    name=session, workspace_name=workspace, tenant_id=tenant
                ),
            ]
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
        ids[tenant] = {}
        for name, stored_in in (("source", session), ("derived", None)):
            document = models.Document(
                workspace_name=workspace,
                observer=peer,
                observed=peer,
                content=name,
                session_name=stored_in,
                tenant_id=tenant,
            )
            db.add(document)
            await db.flush()
            ids[tenant][name] = document.id
    # Both tenants' derived conclusions name tenant-a's source.
    db.add_all(
        models.DocumentSource(
            derived_id=ids[tenant]["derived"],
            source_id=ids["tenant-a"]["source"],
            workspace_name=workspace,
            tenant_id=tenant,
        )
        for tenant in ids
    )
    await db.commit()

    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    token = tenant_context.set("tenant-a")
    try:
        preview = await crud.preview_session_deletion(db, workspace, session)
        result = await crud.delete_session(db, workspace, session)
    finally:
        tenant_context.reset(token)
        monkeypatch.setattr(settings, "MULTI_TENANT", False)

    assert preview.would_delete.conclusions.total == 2
    assert result.conclusions_deleted == 2
    live = await db.execute(text("SELECT id FROM documents WHERE deleted_at IS NULL"))
    assert {row.id for row in live} == set(ids["tenant-b"].values())


async def test_a_session_key_cannot_delete_or_count_beyond_its_session(
    client: TestClient, memory: Memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings.AUTH, "USE_AUTH", True)
    monkeypatch.setattr(settings.AUTH, "JWT_SECRET", "test-secret")
    reaching, messages = await memory.session(messages=1)
    contained, _ = await memory.session(messages=1)
    other, other_messages = await memory.session(messages=1)
    # Stored under another session, but drawn from the first one's messages.
    await memory.conclusion(other, cites=[messages[0], other_messages[0]])
    await memory.conclusion(contained)
    before = await memory.snapshot()

    def headers(session: str | None) -> dict[str, str]:
        params = JWTParams(w=memory.workspace, s=session)
        return {"Authorization": f"Bearer {create_jwt(params)}"}

    path = f"{memory.url}/sessions/{reaching}"
    for dry_run in (True, False):
        response = client.delete(
            path,
            params={"dry_run": "true"} if dry_run else None,
            headers=headers(reaching),
        )
        assert response.status_code == 401, response.text
    assert await memory.snapshot() == before

    # Within its own session the key still works: nothing outside rests on it.
    response = client.delete(
        f"{memory.url}/sessions/{contained}", headers=headers(contained)
    )
    assert response.status_code == 202, response.text

    # A workspace key reaches the same preview and the same delete.
    response = client.delete(path, params={"dry_run": "true"}, headers=headers(None))
    assert response.status_code == 200, response.text
    assert response.json()["would_delete"]["conclusions"]["derived"] == 1
    response = client.delete(path, headers=headers(None))
    assert response.status_code == 202, response.text


async def test_a_confined_session_delete_leaves_conclusions_elsewhere(
    memory: Memory,
) -> None:
    session, messages = await memory.session(messages=1)
    other, _ = await memory.session()
    own = await memory.conclusion(session, cites=messages)
    # Rests on the session now, though it did not when the route checked.
    elsewhere = await memory.conclusion(other, cites=messages)
    derived = await memory.conclusion(None, level="deductive", sources=[own])

    result = await crud.delete_session(
        memory.db, memory.workspace, session, confined_to_session=True
    )

    assert result.conclusions_deleted == 1
    assert set(await memory.live()) == {elsewhere, derived}


async def test_a_preview_puts_the_transactions_timeout_back(memory: Memory) -> None:
    await memory.db.execute(text("SET LOCAL statement_timeout = '45s'"))
    session, _ = await memory.session()
    await crud.preview_session_deletion(memory.db, memory.workspace, session)
    left = await memory.db.scalar(text("SHOW statement_timeout"))
    assert left == "45s"
    await memory.db.rollback()


async def test_a_slow_preview_does_not_refuse_a_session_keys_delete(
    client: TestClient, memory: Memory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings.AUTH, "USE_AUTH", True)
    monkeypatch.setattr(settings.AUTH, "JWT_SECRET", "test-secret")
    session, _ = await memory.session(messages=1)

    async def too_slow(*_: Any) -> None:
        raise DeletionPreviewTimeoutError()

    monkeypatch.setattr(crud, "preview_session_deletion", too_slow)
    token = create_jwt(JWTParams(w=memory.workspace, s=session))
    headers = {"Authorization": f"Bearer {token}"}
    path = f"{memory.url}/sessions/{session}"

    # The queued delete is confined to the session, so no count is needed.
    assert client.delete(path, headers=headers).status_code == 202
    # A dry run is the count itself.
    response = client.delete(path, params={"dry_run": "true"}, headers=headers)
    assert response.status_code == 503


def test_only_a_confined_deletion_payload_carries_the_flag() -> None:
    from src.utils.queue_payload import create_deletion_payload

    plain = create_deletion_payload("session", "s")
    assert "confined_to_session" not in plain
    assert set(plain) == {"task_type", "deletion_type", "resource_id"}
    assert create_deletion_payload("session", "s", confined_to_session=True)[
        "confined_to_session"
    ]
