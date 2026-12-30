"""Tests for scope backfill-by-copy and removal reconciliation (DEV-1999).

A scope is an observer peer (``scope.<name>``). Adding a session with
pre-existing messages to a scope enqueues a ``scope_backfill`` task; the
handler (``src.deriver.scope_backfill``) copies each observed peer's
explicit-level documents from their global ``(P, P)`` collection into the
scope's ``(scope_peer, P)`` collection, stamping ``copied_from`` for
idempotency, then enqueues a manual omni dream. Removal enqueues
``scope_removal``, which soft-deletes the copies (cascading to dependent
derived documents) and enqueues a card_refresh (rebuild) + omni dream.

These tests exercise the handlers directly (``process_scope_backfill`` /
``process_scope_removal``) against real Collection/Document/Peer rows,
mirroring the fixture style in tests/crud/test_document.py and
tests/dreamer/test_card_refresh.py: rows are created directly via
``db_session`` (never through the cache-backed ``crud.get_or_create_collection``,
which the ``mock_crud_collection_operations`` autouse fixture stubs out to an
unpersisted object for every other test). Fixture data must be *committed*
(not merely flushed) because the handlers run their DB work through
``tracked_db``, which in tests opens a separate session bound to the same
engine (see ``mock_tracked_db_context`` in conftest.py) — a different
connection that cannot see another session's uncommitted writes.
"""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

import pytest
from fastapi.testclient import TestClient
from nanoid import generate as generate_nanoid
from sqlalchemy import func, insert, select, update
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker
from sqlalchemy.sql.dml import Update

from src import crud, models, schemas
from src.deriver import scope_backfill as scope_backfill_mod
from src.deriver.scope_backfill import (
    COPIED_FROM_KEY,
    process_scope_backfill,
    process_scope_removal,
)
from src.dreamer.working_memory import NOTES_KEY
from src.schemas import DreamType
from src.utils.queue_payload import ScopeBackfillPayload, ScopeRemovalPayload
from src.utils.scopes import is_scope_peer, scope_peer_name

_EMBEDDING_DIM = 1536


def _embedding(seed: float = 0.5) -> list[float]:
    return [seed] * _EMBEDDING_DIM


async def _create_peer(db_session: AsyncSession, workspace_name: str) -> models.Peer:
    peer = models.Peer(name=str(generate_nanoid()), workspace_name=workspace_name)
    db_session.add(peer)
    await db_session.commit()
    return peer


async def _create_scope_peer(
    db_session: AsyncSession, workspace_name: str, scope_name: str
) -> models.Peer:
    peer = models.Peer(
        name=scope_peer_name(scope_name),
        workspace_name=workspace_name,
        # The authoritative kind flag lives in internal_metadata, which is not
        # user-writable; `configuration` carries only the observe_me knob.
        internal_metadata={"kind": "scope"},
        configuration={"observe_me": False},
    )
    db_session.add(peer)
    await db_session.commit()
    return peer


async def _create_session(
    db_session: AsyncSession, workspace_name: str
) -> models.Session:
    session = models.Session(name=str(generate_nanoid()), workspace_name=workspace_name)
    db_session.add(session)
    await db_session.commit()
    return session


async def _join_scope(
    db_session: AsyncSession, workspace_name: str, session_name: str, scope_peer: str
) -> None:
    """Record the scope peer's membership, as the scopes routes do.

    The backfill handler refuses to copy into a scope the session has left, so
    tests driving the handler directly must stand the membership row up.
    """
    db_session.add(
        models.SessionPeer(
            workspace_name=workspace_name,
            session_name=session_name,
            peer_name=scope_peer,
        )
    )
    await db_session.commit()


async def _set_left_at(
    db_session: AsyncSession,
    workspace_name: str,
    session_name: str,
    scope_peer: str,
    *,
    left: bool,
) -> None:
    """End (left=True) or resume (left=False) a scope membership, as the routes do.

    The removal handler skips a session that is a member again, so tests driving
    it directly must end the membership first, and re-add before a backfill.
    """
    await db_session.execute(
        update(models.SessionPeer)
        .where(models.SessionPeer.workspace_name == workspace_name)
        .where(models.SessionPeer.session_name == session_name)
        .where(models.SessionPeer.peer_name == scope_peer)
        .values(left_at=func.now() if left else None)
    )
    await db_session.commit()


async def _create_collection(
    db_session: AsyncSession, workspace_name: str, observer: str, observed: str
) -> models.Collection:
    collection = models.Collection(
        workspace_name=workspace_name, observer=observer, observed=observed
    )
    db_session.add(collection)
    await db_session.commit()
    return collection


async def _create_document(
    db_session: AsyncSession,
    workspace_name: str,
    *,
    observer: str,
    observed: str,
    session_name: str | None,
    content: str = "some observation",
    level: str = "explicit",
    embedding: list[float] | None = None,
    internal_metadata: dict[str, Any] | None = None,
    source_ids: list[str] | None = None,
) -> models.Document:
    doc = models.Document(
        workspace_name=workspace_name,
        observer=observer,
        observed=observed,
        content=content,
        level=level,
        session_name=session_name,
        embedding=embedding if embedding is not None else _embedding(),
        internal_metadata=internal_metadata or {},
        source_ids=source_ids,
    )
    db_session.add(doc)
    await db_session.commit()
    return doc


async def _get_docs(
    db_session: AsyncSession,
    workspace_name: str,
    *,
    observer: str,
    observed: str | None = None,
    include_deleted: bool = True,
) -> list[models.Document]:
    stmt = select(models.Document).where(
        models.Document.workspace_name == workspace_name,
        models.Document.observer == observer,
    )
    if observed is not None:
        stmt = stmt.where(models.Document.observed == observed)
    if not include_deleted:
        stmt = stmt.where(models.Document.deleted_at.is_(None))
    result = await db_session.execute(stmt)
    return list(result.scalars().all())


async def _dream_items(
    db_session: AsyncSession, workspace_name: str
) -> list[models.QueueItem]:
    result = await db_session.execute(
        select(models.QueueItem).where(
            models.QueueItem.workspace_name == workspace_name,
            models.QueueItem.task_type == "dream",
        )
    )
    return list(result.scalars().all())


# ---------------------------------------------------------------------------
# 1. Backfill copies exactly the target session's explicit docs
# ---------------------------------------------------------------------------


async def test_backfill_copies_only_target_session_explicit_docs(
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
):
    test_workspace, sender = sample_data
    workspace_name = test_workspace.name
    scope_name = str(generate_nanoid())
    scope_peer = await _create_scope_peer(db_session, workspace_name, scope_name)

    target_session = await _create_session(db_session, workspace_name)
    other_session = await _create_session(db_session, workspace_name)
    await _join_scope(db_session, workspace_name, target_session.name, scope_peer.name)

    await _create_collection(
        db_session, workspace_name, observer=sender.name, observed=sender.name
    )
    # Destination collection: crud.get_or_create_collection is stubbed to an
    # unpersisted object by the autouse mock_crud_collection_operations
    # fixture, so the scope's own collection must already exist for the
    # copied Document rows' FK to resolve.
    await _create_collection(
        db_session, workspace_name, observer=scope_peer.name, observed=sender.name
    )

    # In-scope: the target session's explicit doc.
    target_doc = await _create_document(
        db_session,
        workspace_name,
        observer=sender.name,
        observed=sender.name,
        session_name=target_session.name,
        content="target session explicit fact",
        embedding=_embedding(0.7),
    )
    # Out-of-scope: another session's explicit doc.
    await _create_document(
        db_session,
        workspace_name,
        observer=sender.name,
        observed=sender.name,
        session_name=other_session.name,
        content="other session explicit fact",
    )
    # Out-of-scope: a derived (non-explicit) doc for the target session.
    await _create_document(
        db_session,
        workspace_name,
        observer=sender.name,
        observed=sender.name,
        session_name=target_session.name,
        content="deductive fact",
        level="deductive",
    )

    await process_scope_backfill(
        ScopeBackfillPayload(
            scope_peer=scope_peer.name, session_name=target_session.name
        ),
        workspace_name,
    )

    copies = await _get_docs(
        db_session, workspace_name, observer=scope_peer.name, observed=sender.name
    )
    assert len(copies) == 1
    copy = copies[0]
    assert copy.content == "target session explicit fact"
    assert copy.level == "explicit"
    assert copy.session_name == target_session.name
    assert copy.internal_metadata[COPIED_FROM_KEY] == target_doc.id
    assert list(copy.embedding) == pytest.approx(  # pyright: ignore[reportUnknownMemberType]
        _embedding(0.7)
    )
    assert copy.deleted_at is None


# ---------------------------------------------------------------------------
# 2. Idempotency
# ---------------------------------------------------------------------------


async def test_backfill_copies_carry_their_cited_messages(
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
):
    test_workspace, sender = sample_data
    workspace_name = test_workspace.name
    scope_peer = await _create_scope_peer(
        db_session, workspace_name, str(generate_nanoid())
    )
    session = await _create_session(db_session, workspace_name)
    await _join_scope(db_session, workspace_name, session.name, scope_peer.name)
    messages = [
        models.Message(
            session_name=session.name,
            workspace_name=workspace_name,
            peer_name=sender.name,
            content=f"message {seq}",
            seq_in_session=seq,
        )
        for seq in (1, 2)
    ]
    db_session.add_all(messages)
    await db_session.commit()
    cited = [messages[1].public_id, messages[0].public_id]

    await _create_collection(
        db_session, workspace_name, observer=sender.name, observed=sender.name
    )
    db_session.add(
        models.Document(
            workspace_name=workspace_name,
            observer=sender.name,
            observed=sender.name,
            content="some observation",
            level="explicit",
            session_name=session.name,
            embedding=_embedding(),
            internal_metadata={},
            source_message_ids=cited,
        )
    )
    await db_session.commit()
    await _create_collection(
        db_session, workspace_name, observer=scope_peer.name, observed=sender.name
    )

    await process_scope_backfill(
        ScopeBackfillPayload(scope_peer=scope_peer.name, session_name=session.name),
        workspace_name,
    )

    [copy] = await _get_docs(
        db_session, workspace_name, observer=scope_peer.name, observed=sender.name
    )
    assert copy.source_message_ids == cited


async def test_backfill_processed_twice_is_idempotent(
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
):
    test_workspace, sender = sample_data
    workspace_name = test_workspace.name
    scope_name = str(generate_nanoid())
    scope_peer = await _create_scope_peer(db_session, workspace_name, scope_name)
    session = await _create_session(db_session, workspace_name)
    await _join_scope(db_session, workspace_name, session.name, scope_peer.name)
    await _create_collection(
        db_session, workspace_name, observer=sender.name, observed=sender.name
    )
    await _create_document(
        db_session,
        workspace_name,
        observer=sender.name,
        observed=sender.name,
        session_name=session.name,
    )

    await _create_collection(
        db_session, workspace_name, observer=scope_peer.name, observed=sender.name
    )

    payload = ScopeBackfillPayload(
        scope_peer=scope_peer.name, session_name=session.name
    )
    await process_scope_backfill(payload, workspace_name)
    await process_scope_backfill(payload, workspace_name)

    copies = await _get_docs(
        db_session, workspace_name, observer=scope_peer.name, observed=sender.name
    )
    assert len(copies) == 1


async def test_add_remove_readd_converges_on_one_live_copy(
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
):
    """Add, remove, re-add: the removal soft-deletes the copy and the re-add restores it."""
    test_workspace, sender = sample_data
    workspace_name = test_workspace.name
    scope_name = str(generate_nanoid())
    scope_peer = await _create_scope_peer(db_session, workspace_name, scope_name)
    session = await _create_session(db_session, workspace_name)
    await _join_scope(db_session, workspace_name, session.name, scope_peer.name)
    await _create_collection(
        db_session, workspace_name, observer=sender.name, observed=sender.name
    )
    await _create_document(
        db_session,
        workspace_name,
        observer=sender.name,
        observed=sender.name,
        session_name=session.name,
    )

    await _create_collection(
        db_session, workspace_name, observer=scope_peer.name, observed=sender.name
    )

    backfill_payload = ScopeBackfillPayload(
        scope_peer=scope_peer.name, session_name=session.name
    )
    removal_payload = ScopeRemovalPayload(
        scope_peer=scope_peer.name, session_name=session.name
    )

    # add
    await process_scope_backfill(backfill_payload, workspace_name)
    # remove
    await _set_left_at(
        db_session, workspace_name, session.name, scope_peer.name, left=True
    )
    await process_scope_removal(removal_payload, workspace_name)
    live = await _get_docs(
        db_session,
        workspace_name,
        observer=scope_peer.name,
        observed=sender.name,
        include_deleted=False,
    )
    assert live == []
    # re-add
    await _set_left_at(
        db_session, workspace_name, session.name, scope_peer.name, left=False
    )
    await process_scope_backfill(backfill_payload, workspace_name)

    all_copies = await _get_docs(
        db_session, workspace_name, observer=scope_peer.name, observed=sender.name
    )
    live_copies = [d for d in all_copies if d.deleted_at is None]
    assert len(all_copies) == 1  # restored, not duplicated
    assert len(live_copies) == 1


async def test_readd_refreshes_a_restored_copys_citations(
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
):
    """A copy restored by a re-add picks up citations its source gained meanwhile."""
    test_workspace, sender = sample_data
    workspace_name = test_workspace.name
    scope_peer = await _create_scope_peer(
        db_session, workspace_name, str(generate_nanoid())
    )
    session = await _create_session(db_session, workspace_name)
    await _join_scope(db_session, workspace_name, session.name, scope_peer.name)
    messages = [
        models.Message(
            session_name=session.name,
            workspace_name=workspace_name,
            peer_name=sender.name,
            content=f"message {seq}",
            seq_in_session=seq,
        )
        for seq in (1, 2)
    ]
    db_session.add_all(messages)
    await db_session.commit()
    first, second = messages[0].public_id, messages[1].public_id

    await _create_collection(
        db_session, workspace_name, observer=sender.name, observed=sender.name
    )
    source = models.Document(
        workspace_name=workspace_name,
        observer=sender.name,
        observed=sender.name,
        content="some observation",
        level="explicit",
        session_name=session.name,
        embedding=_embedding(),
        internal_metadata={},
        source_message_ids=[first],
    )
    db_session.add(source)
    await db_session.commit()
    source_id = source.id
    await _create_collection(
        db_session, workspace_name, observer=scope_peer.name, observed=sender.name
    )

    backfill_payload = ScopeBackfillPayload(
        scope_peer=scope_peer.name, session_name=session.name
    )
    await process_scope_backfill(backfill_payload, workspace_name)
    await _set_left_at(
        db_session, workspace_name, session.name, scope_peer.name, left=True
    )
    await process_scope_removal(
        ScopeRemovalPayload(scope_peer=scope_peer.name, session_name=session.name),
        workspace_name,
    )

    # The source is re-derived while its copy sits soft-deleted.
    await db_session.execute(
        insert(models.ConclusionSourceMessage).values(
            conclusion_id=source_id,
            message_id=second,
            position=1,
            workspace_name=workspace_name,
        )
    )
    await db_session.commit()

    await _set_left_at(
        db_session, workspace_name, session.name, scope_peer.name, left=False
    )
    await process_scope_backfill(backfill_payload, workspace_name)

    [copy] = await _get_docs(
        db_session, workspace_name, observer=scope_peer.name, observed=sender.name
    )
    assert copy.deleted_at is None
    assert copy.source_message_ids == [first, second]


async def test_backfill_skips_a_session_that_left_the_scope(
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
):
    """A removal that lands first must not be undone by a queued backfill.

    scope_backfill and scope_removal carry different work-unit keys, so nothing
    orders them: add-then-remove can leave a backfill queued after removal has
    already swept the scope.
    """
    test_workspace, sender = sample_data
    workspace_name = test_workspace.name
    scope_name = str(generate_nanoid())
    scope_peer = await _create_scope_peer(db_session, workspace_name, scope_name)
    session = await _create_session(db_session, workspace_name)
    await _join_scope(db_session, workspace_name, session.name, scope_peer.name)
    await _create_collection(
        db_session, workspace_name, observer=sender.name, observed=sender.name
    )
    await _create_collection(
        db_session, workspace_name, observer=scope_peer.name, observed=sender.name
    )
    await _create_document(
        db_session,
        workspace_name,
        observer=sender.name,
        observed=sender.name,
        session_name=session.name,
    )

    # The session leaves the scope before the queued backfill is drained.
    await db_session.execute(
        update(models.SessionPeer)
        .where(
            models.SessionPeer.workspace_name == workspace_name,
            models.SessionPeer.session_name == session.name,
            models.SessionPeer.peer_name == scope_peer.name,
        )
        .values(left_at=func.now())
    )
    await db_session.commit()

    await process_scope_backfill(
        ScopeBackfillPayload(scope_peer=scope_peer.name, session_name=session.name),
        workspace_name,
    )

    assert (
        await _get_docs(
            db_session, workspace_name, observer=scope_peer.name, observed=sender.name
        )
        == []
    )
    # No status entry either: removal cleared it, and a skipped backfill must
    # not resurrect the session in the scope's status map.
    # Names held as plain strings: expire_all() below would make reading them
    # off the ORM instances trigger a lazy reload mid-assertion.
    scope_peer_name_str, session_name = scope_peer.name, session.name
    db_session.expire_all()
    peer = await db_session.scalar(
        select(models.Peer)
        .where(models.Peer.workspace_name == workspace_name)
        .where(models.Peer.name == scope_peer_name_str)
    )
    assert peer is not None
    assert session_name not in peer.internal_metadata.get("backfill_status", {})


@pytest.mark.asyncio
async def test_copy_chunk_membership_lock_blocks_leave_until_write_commits(
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
    db_engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
):
    """A concurrent leave cannot commit between membership check and inserts."""
    test_workspace, sender = sample_data
    workspace_name = test_workspace.name
    scope_name = str(generate_nanoid())
    scope_peer = await _create_scope_peer(db_session, workspace_name, scope_name)
    session = await _create_session(db_session, workspace_name)
    await _join_scope(db_session, workspace_name, session.name, scope_peer.name)
    await _create_collection(
        db_session, workspace_name, observer=sender.name, observed=sender.name
    )
    await _create_collection(
        db_session, workspace_name, observer=scope_peer.name, observed=sender.name
    )
    source = await _create_document(
        db_session,
        workspace_name,
        observer=sender.name,
        observed=sender.name,
        session_name=session.name,
        content="locked membership fact",
    )

    factory = async_sessionmaker(bind=db_engine, expire_on_commit=False)
    leave_finished = asyncio.Event()
    leave_task_box: dict[str, asyncio.Task[None]] = {}

    async def concurrent_leave() -> None:
        async with factory() as leave_db:
            await leave_db.execute(
                update(models.SessionPeer)
                .where(
                    models.SessionPeer.workspace_name == workspace_name,
                    models.SessionPeer.session_name == session.name,
                    models.SessionPeer.peer_name == scope_peer.name,
                    models.SessionPeer.left_at.is_(None),
                )
                .values(left_at=func.now())
            )
            await leave_db.commit()
        leave_finished.set()

    original_tracked_db = scope_backfill_mod.tracked_db  # pyright: ignore[reportPrivateLocalImportUsage]

    @asynccontextmanager
    async def tracked_db_with_leave_race(
        operation_name: str | None = None, *, read_only: bool = False
    ) -> AsyncGenerator[AsyncSession]:
        async with original_tracked_db(operation_name, read_only=read_only) as db:
            if operation_name == "scope_backfill.write":
                real_scalar = db.scalar
                raced = False

                async def scalar_then_race(statement: Any, *args: Any, **kwargs: Any):
                    nonlocal raced
                    result = await real_scalar(statement, *args, **kwargs)
                    if not raced and result is not None:
                        raced = True
                        leave_task_box["task"] = asyncio.create_task(concurrent_leave())
                        # Leave's UPDATE must block on this txn's row lock.
                        for _ in range(50):
                            await asyncio.sleep(0.01)
                            if leave_task_box["task"].done():
                                break
                        assert not leave_task_box["task"].done()
                    return result

                db.scalar = scalar_then_race  # type: ignore[method-assign]
            yield db

    monkeypatch.setattr(scope_backfill_mod, "tracked_db", tracked_db_with_leave_race)

    ok = await scope_backfill_mod._copy_chunk(  # pyright: ignore[reportPrivateUsage]
        workspace_name,
        scope_peer.name,
        session.name,
        [
            scope_backfill_mod._CopySpec(  # pyright: ignore[reportPrivateUsage]
                observed=sender.name,
                source_id=source.id,
                content=source.content,
                embedding=None,
                internal_metadata={},
                times_derived=1,
                source_ids=None,
                source_message_ids=None,
                session_name=session.name,
            )
        ],
        store_in_postgres=True,
    )
    assert ok is True

    leave_task = leave_task_box["task"]
    await asyncio.wait_for(leave_task, timeout=2.0)
    assert leave_finished.is_set()

    copies = await _get_docs(
        db_session,
        workspace_name,
        observer=scope_peer.name,
        observed=sender.name,
        include_deleted=False,
    )
    assert len(copies) == 1
    assert copies[0].internal_metadata.get(COPIED_FROM_KEY) == source.id

    membership = await db_session.scalar(
        select(models.SessionPeer.left_at).where(
            models.SessionPeer.workspace_name == workspace_name,
            models.SessionPeer.session_name == session.name,
            models.SessionPeer.peer_name == scope_peer.name,
        )
    )
    assert membership is not None


async def test_stale_removal_after_readd_keeps_the_scopes_memory(
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
):
    """A removal queued before a re-add must not run against the re-added session.

    Removal and backfill are separate work units, so a removal can drain after
    the re-add's backfill (two replicas, a retry, a backlog). It used to delete
    the session's restored copy and anything derived since, leaving an active
    member with no memory in the scope (DEV-3197).
    """
    test_workspace, sender = sample_data
    workspace_name = test_workspace.name
    scope_peer = await _create_scope_peer(
        db_session, workspace_name, str(generate_nanoid())
    )
    session = await _create_session(db_session, workspace_name)
    await _join_scope(db_session, workspace_name, session.name, scope_peer.name)
    await _create_collection(
        db_session, workspace_name, observer=sender.name, observed=sender.name
    )
    await _create_document(
        db_session,
        workspace_name,
        observer=sender.name,
        observed=sender.name,
        session_name=session.name,
    )
    await _create_collection(
        db_session, workspace_name, observer=scope_peer.name, observed=sender.name
    )
    backfill_payload = ScopeBackfillPayload(
        scope_peer=scope_peer.name, session_name=session.name
    )
    await process_scope_backfill(backfill_payload, workspace_name)

    # Removed (its removal task is queued), then re-added before that drains.
    await _set_left_at(
        db_session, workspace_name, session.name, scope_peer.name, left=True
    )
    await _set_left_at(
        db_session, workspace_name, session.name, scope_peer.name, left=False
    )
    await process_scope_backfill(backfill_payload, workspace_name)
    # The deriver writes into the scope for a message sent after the re-add,
    # a dream derives from the session's copy, and leaves notes.
    await _create_document(
        db_session,
        workspace_name,
        observer=scope_peer.name,
        observed=sender.name,
        session_name=session.name,
        content="said after the re-add",
    )
    [copy] = [
        d
        for d in await _get_docs(
            db_session,
            workspace_name,
            observer=scope_peer.name,
            observed=sender.name,
            include_deleted=False,
        )
        if d.internal_metadata.get(COPIED_FROM_KEY)
    ]
    await _create_document(
        db_session,
        workspace_name,
        observer=scope_peer.name,
        observed=sender.name,
        session_name=None,
        content="deduced from the session",
        level="deductive",
        source_ids=[copy.id],
    )
    await db_session.execute(
        update(models.Collection)
        .where(
            models.Collection.workspace_name == workspace_name,
            models.Collection.observer == scope_peer.name,
            models.Collection.observed == sender.name,
        )
        .values(internal_metadata={NOTES_KEY: {"entries": [{"id": "n1"}]}})
    )
    await db_session.commit()

    await process_scope_removal(
        ScopeRemovalPayload(scope_peer=scope_peer.name, session_name=session.name),
        workspace_name,
    )

    live = await _get_docs(
        db_session,
        workspace_name,
        observer=scope_peer.name,
        observed=sender.name,
        include_deleted=False,
    )
    assert len(live) == 3  # both explicit docs and the deduction
    notes = await crud.get_collection_internal_metadata_value(
        db_session, workspace_name, scope_peer.name, sender.name, NOTES_KEY
    )
    assert notes == {"entries": [{"id": "n1"}]}
    dreams = await _dream_items(db_session, workspace_name)
    assert not [d for d in dreams if d.payload.get("trigger_reason") == "scope_removal"]
    scope_peer_name_str, session_name = scope_peer.name, session.name
    db_session.expire_all()
    peer = await db_session.scalar(
        select(models.Peer)
        .where(models.Peer.workspace_name == workspace_name)
        .where(models.Peer.name == scope_peer_name_str)
    )
    assert peer is not None
    status = peer.internal_metadata.get("backfill_status", {})
    assert status[session_name]["state"] == "completed"


@pytest.mark.asyncio
async def test_removal_membership_lock_blocks_readd_until_it_commits(
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
    db_engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
):
    """A re-add can't commit between the removal's membership check and its writes.

    The re-add waits on the removal's row lock, then its backfill restores the
    copy the removal soft-deleted, so the two converge on one live copy.
    """
    test_workspace, sender = sample_data
    workspace_name = test_workspace.name
    scope_peer = await _create_scope_peer(
        db_session, workspace_name, str(generate_nanoid())
    )
    session = await _create_session(db_session, workspace_name)
    await _join_scope(db_session, workspace_name, session.name, scope_peer.name)
    await _create_collection(
        db_session, workspace_name, observer=sender.name, observed=sender.name
    )
    await _create_document(
        db_session,
        workspace_name,
        observer=sender.name,
        observed=sender.name,
        session_name=session.name,
    )
    await _create_collection(
        db_session, workspace_name, observer=scope_peer.name, observed=sender.name
    )
    backfill_payload = ScopeBackfillPayload(
        scope_peer=scope_peer.name, session_name=session.name
    )
    await process_scope_backfill(backfill_payload, workspace_name)
    await _set_left_at(
        db_session, workspace_name, session.name, scope_peer.name, left=True
    )

    factory = async_sessionmaker(bind=db_engine, expire_on_commit=False)
    readd_task_box: dict[str, asyncio.Task[None]] = {}

    async def concurrent_readd() -> None:
        """Re-add the session on another connection, as the scopes route does."""
        async with factory() as readd_db:
            await readd_db.execute(
                update(models.SessionPeer)
                .where(
                    models.SessionPeer.workspace_name == workspace_name,
                    models.SessionPeer.session_name == session.name,
                    models.SessionPeer.peer_name == scope_peer.name,
                )
                .values(left_at=None)
            )
            await readd_db.commit()

    original_tracked_db = scope_backfill_mod.tracked_db  # pyright: ignore[reportPrivateLocalImportUsage]

    @asynccontextmanager
    async def tracked_db_with_readd_race(
        operation_name: str | None = None, *, read_only: bool = False
    ) -> AsyncGenerator[AsyncSession]:
        """Start the re-add right after the removal's membership check."""
        async with original_tracked_db(operation_name, read_only=read_only) as db:
            if operation_name == "scope_removal":
                real_scalar = db.scalar
                raced = False

                async def scalar_then_race(statement: Any, *args: Any, **kwargs: Any):
                    """Run the membership check, then start the re-add and confirm it blocks."""
                    nonlocal raced
                    result = await real_scalar(statement, *args, **kwargs)
                    if not raced:
                        raced = True
                        readd_task_box["task"] = asyncio.create_task(concurrent_readd())
                        # The re-add's UPDATE must block on this txn's row lock.
                        for _ in range(50):
                            await asyncio.sleep(0.01)
                            if readd_task_box["task"].done():
                                break
                        assert not readd_task_box["task"].done()
                    return result

                real_commit = db.commit

                async def commit_while_locked() -> None:
                    # Still blocked at the final commit: no step in between
                    # released the lock early.
                    """Confirm the re-add is still blocked when the removal commits."""
                    await asyncio.sleep(0.05)
                    assert not readd_task_box["task"].done()
                    await real_commit()

                db.scalar = scalar_then_race  # type: ignore[method-assign]
                db.commit = commit_while_locked  # type: ignore[method-assign]
            yield db

    monkeypatch.setattr(scope_backfill_mod, "tracked_db", tracked_db_with_readd_race)

    await process_scope_removal(
        ScopeRemovalPayload(scope_peer=scope_peer.name, session_name=session.name),
        workspace_name,
    )
    await asyncio.wait_for(readd_task_box["task"], timeout=2.0)
    monkeypatch.undo()

    # The removal ran to completion before the re-add could commit ...
    assert (
        await _get_docs(
            db_session,
            workspace_name,
            observer=scope_peer.name,
            observed=sender.name,
            include_deleted=False,
        )
        == []
    )
    # ... and the re-add's backfill then restores the copy.
    await process_scope_backfill(backfill_payload, workspace_name)
    live = await _get_docs(
        db_session,
        workspace_name,
        observer=scope_peer.name,
        observed=sender.name,
        include_deleted=False,
    )
    assert len(live) == 1


@pytest.mark.asyncio
async def test_removal_and_session_deletion_do_not_deadlock(
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
    db_engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
):
    """Removal and session deletion take membership and document locks in one order.

    The removal holds the membership lock while deletion starts. Deletion takes
    the membership rows first, so it waits there without holding any document
    the removal needs next. Taking the documents first, as deletion used to,
    would leave each waiting on the other until Postgres aborted one.
    """
    test_workspace, sender = sample_data
    workspace_name = test_workspace.name
    scope_peer = await _create_scope_peer(
        db_session, workspace_name, str(generate_nanoid())
    )
    session = await _create_session(db_session, workspace_name)
    await _join_scope(db_session, workspace_name, session.name, scope_peer.name)
    await _create_collection(
        db_session, workspace_name, observer=sender.name, observed=sender.name
    )
    await _create_document(
        db_session,
        workspace_name,
        observer=sender.name,
        observed=sender.name,
        session_name=session.name,
    )
    await _create_collection(
        db_session, workspace_name, observer=scope_peer.name, observed=sender.name
    )
    await process_scope_backfill(
        ScopeBackfillPayload(scope_peer=scope_peer.name, session_name=session.name),
        workspace_name,
    )
    await _set_left_at(
        db_session, workspace_name, session.name, scope_peer.name, left=True
    )

    factory = async_sessionmaker(bind=db_engine, expire_on_commit=False)
    deletion_box: dict[str, asyncio.Task[Any]] = {}
    session_name = session.name

    async def concurrent_delete() -> None:
        """Delete the session on another connection, as the deletion task does."""
        async with factory() as delete_db:
            await crud.delete_session(delete_db, workspace_name, session_name)

    original_tracked_db = scope_backfill_mod.tracked_db  # pyright: ignore[reportPrivateLocalImportUsage]

    @asynccontextmanager
    async def tracked_db_with_deletion_race(
        operation_name: str | None = None, *, read_only: bool = False
    ) -> AsyncGenerator[AsyncSession]:
        """Start the deletion right after the removal's membership check."""
        async with original_tracked_db(operation_name, read_only=read_only) as db:
            if operation_name == "scope_removal":
                real_scalar = db.scalar
                raced = False

                async def scalar_then_race(statement: Any, *args: Any, **kwargs: Any):
                    """Run the membership check, then start the deletion and give it time to lock."""
                    nonlocal raced
                    result = await real_scalar(statement, *args, **kwargs)
                    if not raced:
                        raced = True
                        deletion_box["task"] = asyncio.create_task(concurrent_delete())
                        # Let deletion get as far as it can before removal goes on.
                        await asyncio.sleep(0.3)
                        assert not deletion_box["task"].done()
                    return result

                db.scalar = scalar_then_race  # type: ignore[method-assign]
            yield db

    monkeypatch.setattr(scope_backfill_mod, "tracked_db", tracked_db_with_deletion_race)

    await process_scope_removal(
        ScopeRemovalPayload(scope_peer=scope_peer.name, session_name=session_name),
        workspace_name,
    )
    await asyncio.wait_for(deletion_box["task"], timeout=10.0)

    remaining = await db_session.scalar(
        select(func.count())
        .select_from(models.Document)
        .where(
            models.Document.workspace_name == workspace_name,
            models.Document.session_name == session_name,
        )
    )
    assert remaining == 0


async def test_removal_and_a_backfill_write_lock_collections_in_one_order(
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
    monkeypatch: pytest.MonkeyPatch,
):
    """A removal and a concurrent copy into the same scope both commit.

    The copy (another session's backfill) bumps the counters of each collection
    it writes, in `observed` order by code point (`record_explicit_documents`).
    The removal resets notes in every collection of the scope, in the same
    order. The copy is held after its first counter update, with that row
    locked, while the removal starts: the removal must wait on that first row
    without holding the copy's next one. Locked in another order, each would
    hold what the other wants next, and Postgres would abort one of them.

    The two observed names sort differently by code point ("Zed" < "amy") than
    under a linguistic collation such as en_US ("amy" < "Zed"), so on a
    database with one this also fails if the removal drops `COLLATE "C"`.
    """
    test_workspace, _ = sample_data
    workspace_name = test_workspace.name
    scope_peer = await _create_scope_peer(
        db_session, workspace_name, str(generate_nanoid())
    )
    observed_names: list[str] = []
    for prefix in ("Zed", "amy"):
        peer = models.Peer(
            name=f"{prefix}-{generate_nanoid(size=8)}", workspace_name=workspace_name
        )
        db_session.add(peer)
        observed_names.append(peer.name)
    await db_session.commit()
    assert sorted(observed_names) == observed_names

    removed = await _create_session(db_session, workspace_name)
    copied = await _create_session(db_session, workspace_name)
    for session_name in (removed.name, copied.name):
        await _join_scope(db_session, workspace_name, session_name, scope_peer.name)
    await _set_left_at(
        db_session, workspace_name, removed.name, scope_peer.name, left=True
    )
    for observed in observed_names:
        await _create_collection(
            db_session, workspace_name, observer=observed, observed=observed
        )
        await _create_collection(
            db_session, workspace_name, observer=scope_peer.name, observed=observed
        )
        await _create_document(
            db_session,
            workspace_name,
            observer=observed,
            observed=observed,
            session_name=copied.name,
            content=f"fact about {observed}",
        )

    removal_box: dict[str, asyncio.Task[None]] = {}
    removed_name, scope_name = removed.name, scope_peer.name

    async def concurrent_removal() -> None:
        await process_scope_removal(
            ScopeRemovalPayload(scope_peer=scope_name, session_name=removed_name),
            workspace_name,
        )

    original_tracked_db = scope_backfill_mod.tracked_db  # pyright: ignore[reportPrivateLocalImportUsage]

    @asynccontextmanager
    async def tracked_db_with_removal_race(
        operation_name: str | None = None, *, read_only: bool = False
    ) -> AsyncGenerator[AsyncSession]:
        """Start the removal right after the copy's first counter update."""
        async with original_tracked_db(operation_name, read_only=read_only) as db:
            if operation_name == "scope_backfill.write":
                real_execute = db.execute

                async def execute_then_race(
                    statement: Any, *args: Any, **kwargs: Any
                ) -> Any:
                    result = await real_execute(statement, *args, **kwargs)
                    if (
                        "task" not in removal_box
                        and isinstance(statement, Update)
                        and getattr(statement.table, "name", None) == "collections"
                    ):
                        removal_box["task"] = asyncio.create_task(concurrent_removal())
                        # Let the removal lock all it can before the copy goes on.
                        await asyncio.sleep(0.5)
                        assert not removal_box["task"].done()
                    return result

                db.execute = execute_then_race  # type: ignore[method-assign]
            yield db

    monkeypatch.setattr(scope_backfill_mod, "tracked_db", tracked_db_with_removal_race)

    await process_scope_backfill(
        ScopeBackfillPayload(scope_peer=scope_name, session_name=copied.name),
        workspace_name,
    )
    assert "task" in removal_box, "the copy never updated a collection's counters"
    await asyncio.wait_for(removal_box["task"], timeout=10.0)

    db_session.expire_all()
    rows = await db_session.execute(
        select(models.Collection.observed, models.Collection.explicit_count).where(
            models.Collection.workspace_name == workspace_name,
            models.Collection.observer == scope_name,
        )
    )
    counts = {observed: count for observed, count in rows.all()}
    assert counts == dict.fromkeys(observed_names, 1)
    for observed in observed_names:
        notes = await crud.get_collection_internal_metadata_value(
            db_session, workspace_name, scope_name, observed, NOTES_KEY
        )
        assert notes is not None and notes["entries"] == []


async def test_a_dream_write_does_not_wait_for_a_removal(
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
    db_engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
):
    """A conclusion written into a scope collection while a removal holds it.

    The removal locks the scope's collections and the session's documents with
    `FOR NO KEY UPDATE`, which an insert's foreign-key check (`FOR KEY SHARE`)
    does not wait on. A dream writing a deduction into one of those collections,
    citing one of those documents, goes ahead while the removal is still open.
    With `FOR UPDATE` it would wait for the removal to commit.
    """
    test_workspace, sender = sample_data
    workspace_name = test_workspace.name
    scope_peer = await _create_scope_peer(
        db_session, workspace_name, str(generate_nanoid())
    )
    removed = await _create_session(db_session, workspace_name)
    await _create_collection(
        db_session, workspace_name, observer=scope_peer.name, observed=sender.name
    )
    removed_doc = await _create_document(
        db_session,
        workspace_name,
        observer=scope_peer.name,
        observed=sender.name,
        session_name=removed.name,
    )
    await _join_scope(db_session, workspace_name, removed.name, scope_peer.name)
    await _set_left_at(
        db_session, workspace_name, removed.name, scope_peer.name, left=True
    )

    factory = async_sessionmaker(bind=db_engine, expire_on_commit=False)
    scope_name, sender_name, removed_id = scope_peer.name, sender.name, removed_doc.id
    written: list[str] = []

    async def dream_write() -> None:
        async with factory() as dream_db:
            result = await crud.create_documents(
                dream_db,
                [
                    schemas.DocumentCreate(
                        content="a deduction written mid-removal",
                        session_name=None,
                        level="deductive",
                        metadata=schemas.DocumentMetadata(
                            message_ids=[],
                            message_created_at="2026-01-01T00:00:00Z",
                        ),
                        embedding=_embedding(0.9),
                        source_ids=[removed_id],
                    )
                ],
                workspace_name,
                observer=scope_name,
                observed=sender_name,
            )
            await dream_db.commit()
            written.extend(doc.content for doc in result.created_documents)

    original_tracked_db = scope_backfill_mod.tracked_db  # pyright: ignore[reportPrivateLocalImportUsage]

    @asynccontextmanager
    async def tracked_db_writing_before_commit(
        operation_name: str | None = None, *, read_only: bool = False
    ) -> AsyncGenerator[AsyncSession]:
        """Run the dream write while the removal holds its locks, before it commits."""
        async with original_tracked_db(operation_name, read_only=read_only) as db:
            if operation_name == "scope_removal":
                real_commit = db.commit

                async def write_then_commit() -> None:
                    await asyncio.wait_for(dream_write(), timeout=5.0)
                    await real_commit()

                db.commit = write_then_commit  # type: ignore[method-assign]
            yield db

    monkeypatch.setattr(
        scope_backfill_mod, "tracked_db", tracked_db_writing_before_commit
    )

    await process_scope_removal(
        ScopeRemovalPayload(scope_peer=scope_name, session_name=removed.name),
        workspace_name,
    )
    assert written == ["a deduction written mid-removal"]


# ---------------------------------------------------------------------------
# 3. Multi-peer session
# ---------------------------------------------------------------------------


async def test_backfill_multi_peer_session_copies_into_right_collections(
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
):
    test_workspace, peer_a = sample_data
    workspace_name = test_workspace.name
    peer_b = await _create_peer(db_session, workspace_name)
    scope_name = str(generate_nanoid())
    scope_peer = await _create_scope_peer(db_session, workspace_name, scope_name)
    session = await _create_session(db_session, workspace_name)
    await _join_scope(db_session, workspace_name, session.name, scope_peer.name)

    for peer in (peer_a, peer_b):
        await _create_collection(
            db_session, workspace_name, observer=peer.name, observed=peer.name
        )
        await _create_collection(
            db_session, workspace_name, observer=scope_peer.name, observed=peer.name
        )
        await _create_document(
            db_session,
            workspace_name,
            observer=peer.name,
            observed=peer.name,
            session_name=session.name,
            content=f"fact about {peer.name}",
        )

    await process_scope_backfill(
        ScopeBackfillPayload(scope_peer=scope_peer.name, session_name=session.name),
        workspace_name,
    )

    copies_a = await _get_docs(
        db_session, workspace_name, observer=scope_peer.name, observed=peer_a.name
    )
    copies_b = await _get_docs(
        db_session, workspace_name, observer=scope_peer.name, observed=peer_b.name
    )
    assert len(copies_a) == 1
    assert copies_a[0].content == f"fact about {peer_a.name}"
    assert len(copies_b) == 1
    assert copies_b[0].content == f"fact about {peer_b.name}"


# ---------------------------------------------------------------------------
# 4. Removal cascade
# ---------------------------------------------------------------------------


async def test_removal_cascades_to_dependent_derived_docs_only(
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
):
    """Removal soft-deletes derived docs resting on the removed copy, and no others."""
    test_workspace, sender = sample_data
    workspace_name = test_workspace.name
    scope_name = str(generate_nanoid())
    scope_peer = await _create_scope_peer(db_session, workspace_name, scope_name)
    session = await _create_session(db_session, workspace_name)
    await _join_scope(db_session, workspace_name, session.name, scope_peer.name)
    await _create_collection(
        db_session, workspace_name, observer=sender.name, observed=sender.name
    )
    await _create_collection(
        db_session, workspace_name, observer=scope_peer.name, observed=sender.name
    )
    await _create_document(
        db_session,
        workspace_name,
        observer=sender.name,
        observed=sender.name,
        session_name=session.name,
    )

    await process_scope_backfill(
        ScopeBackfillPayload(scope_peer=scope_peer.name, session_name=session.name),
        workspace_name,
    )
    [copy] = await _get_docs(
        db_session, workspace_name, observer=scope_peer.name, observed=sender.name
    )

    # A derived doc resting on the copy's evidence -> must be cascaded.
    dependent = await _create_document(
        db_session,
        workspace_name,
        observer=scope_peer.name,
        observed=sender.name,
        session_name=None,
        content="deduction resting on removed evidence",
        level="deductive",
        source_ids=[copy.id],
    )
    # An unrelated derived doc in the same collection -> must survive.
    unrelated = await _create_document(
        db_session,
        workspace_name,
        observer=scope_peer.name,
        observed=sender.name,
        session_name=None,
        content="unrelated deduction",
        level="deductive",
        source_ids=[generate_nanoid()],
    )

    copy_id, dependent_id, unrelated_id = copy.id, dependent.id, unrelated.id

    await _set_left_at(
        db_session, workspace_name, session.name, scope_peer.name, left=True
    )
    await process_scope_removal(
        ScopeRemovalPayload(scope_peer=scope_peer.name, session_name=session.name),
        workspace_name,
    )

    # process_scope_removal runs on a separate tracked_db session (a
    # different connection). Query raw columns rather than full ORM entities
    # so this session's identity map (holding the pre-removal `copy` /
    # `dependent` / `unrelated` instances) can't hand back stale, expired
    # attributes.
    result = await db_session.execute(
        select(models.Document.id, models.Document.deleted_at).where(
            models.Document.workspace_name == workspace_name,
            models.Document.observer == scope_peer.name,
            models.Document.observed == sender.name,
        )
    )
    deleted_at_by_id = {row[0]: row[1] for row in result.all()}
    assert deleted_at_by_id[copy_id] is not None
    assert deleted_at_by_id[dependent_id] is not None
    assert deleted_at_by_id[unrelated_id] is None


# ---------------------------------------------------------------------------
# 5. Dream enqueues
# ---------------------------------------------------------------------------


async def test_backfill_enqueues_manual_omni_dream(
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
):
    test_workspace, sender = sample_data
    workspace_name = test_workspace.name
    scope_name = str(generate_nanoid())
    scope_peer = await _create_scope_peer(db_session, workspace_name, scope_name)
    session = await _create_session(db_session, workspace_name)
    await _join_scope(db_session, workspace_name, session.name, scope_peer.name)
    await _create_collection(
        db_session, workspace_name, observer=sender.name, observed=sender.name
    )
    await _create_collection(
        db_session, workspace_name, observer=scope_peer.name, observed=sender.name
    )
    await _create_document(
        db_session,
        workspace_name,
        observer=sender.name,
        observed=sender.name,
        session_name=session.name,
    )

    await process_scope_backfill(
        ScopeBackfillPayload(scope_peer=scope_peer.name, session_name=session.name),
        workspace_name,
    )

    dreams = await _dream_items(db_session, workspace_name)
    assert len(dreams) == 1
    payload = dreams[0].payload
    assert payload["dream_type"] == DreamType.OMNI.value
    assert payload["observer"] == scope_peer.name
    assert payload["observed"] == sender.name
    assert payload["trigger_reason"] == "scope_backfill"
    assert payload.get("rebuild", False) is False


async def test_removal_enqueues_card_refresh_rebuild_and_omni_dream(
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
):
    """Removal's own dream enqueues, isolated from backfill's.

    The scope's copy is created directly (as if an earlier backfill already
    ran and its dream was drained by the deriver) rather than by calling
    process_scope_backfill first: enqueue_dream dedupes on work_unit_key, so
    a still-pending omni dream from an immediately-preceding backfill would
    silently swallow removal's own omni enqueue and make this test couple to
    that unrelated dedup behavior instead of testing removal in isolation.
    """
    test_workspace, sender = sample_data
    workspace_name = test_workspace.name
    scope_name = str(generate_nanoid())
    scope_peer = await _create_scope_peer(db_session, workspace_name, scope_name)
    session = await _create_session(db_session, workspace_name)
    await _create_collection(
        db_session, workspace_name, observer=scope_peer.name, observed=sender.name
    )
    await _create_document(
        db_session,
        workspace_name,
        observer=scope_peer.name,
        observed=sender.name,
        session_name=session.name,
        internal_metadata={COPIED_FROM_KEY: "some-source-doc-id"},
    )
    observer, observed = scope_peer.name, sender.name
    await crud.set_peer_card(
        db_session,
        workspace_name,
        ["IDENTITY: Name: Ann"],
        observer=observer,
        observed=observed,
    )
    await db_session.commit()
    running_dream = await crud.get_peer_card_guard(
        db_session, workspace_name, observer=observer, observed=observed
    )

    await process_scope_removal(
        ScopeRemovalPayload(scope_peer=scope_peer.name, session_name=session.name),
        workspace_name,
    )

    # Cleared with the conclusions, and a dream that read the old card can't restore it.
    state = await crud.get_peer_card_state(
        db_session, workspace_name, observer=observer, observed=observed
    )
    assert (state.card, state.rebuild_pending) == ([], True)
    assert state.epoch != running_dream.epoch

    dreams = await _dream_items(db_session, workspace_name)
    removal_dreams = [
        d for d in dreams if d.payload.get("trigger_reason") == "scope_removal"
    ]
    assert len(removal_dreams) == 2

    by_type = {d.payload["dream_type"]: d.payload for d in removal_dreams}
    assert DreamType.CARD_REFRESH.value in by_type
    assert DreamType.OMNI.value in by_type
    card_refresh_payload = by_type[DreamType.CARD_REFRESH.value]
    assert card_refresh_payload["rebuild"] is True
    assert card_refresh_payload["observer"] == scope_peer.name
    assert card_refresh_payload["observed"] == sender.name


async def test_removal_clears_dream_notes_but_keeps_the_cursor(
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
):
    """Notes are free text that can describe the removed session, even for a
    peer it left no conclusions about, and unlike the card they can't be
    rebuilt, so removal drops them across the scope."""
    from src.dreamer.working_memory import (
        EPOCH_KEY,
        NOTES_KEY,
        load_map_entries,
        parse_epoch,
    )

    test_workspace, sender = sample_data
    workspace_name = test_workspace.name
    scope_peer = await _create_scope_peer(
        db_session, workspace_name, str(generate_nanoid())
    )
    other_peer = await _create_peer(db_session, workspace_name)
    session = await _create_session(db_session, workspace_name)
    observer, session_name = scope_peer.name, session.name
    # The session left conclusions about the sender only.
    observed_peers = [sender.name, other_peer.name]
    for observed in observed_peers:
        db_session.add(
            models.Collection(
                workspace_name=workspace_name,
                observer=observer,
                observed=observed,
                internal_metadata={
                    NOTES_KEY: {
                        "cursor": {"dreams": 2},
                        "entries": [
                            {
                                "id": "n1",
                                "kind": "map",
                                "specialist": "deduction",
                                "text": "talks mostly about the removed project",
                                "created_dream": 1,
                                "updated_at": "2026-10-01T00:00:00+00:00",
                            }
                        ],
                    }
                },
            )
        )
    await db_session.commit()
    await _create_document(
        db_session,
        workspace_name,
        observer=observer,
        observed=observed_peers[0],
        session_name=session_name,
    )

    await process_scope_removal(
        ScopeRemovalPayload(scope_peer=observer, session_name=session_name),
        workspace_name,
    )

    db_session.expire_all()
    for observed in observed_peers:
        assert (
            await load_map_entries(workspace_name, observer=observer, observed=observed)
            == []
        )
        notes = await crud.get_collection_internal_metadata_value(
            db_session, workspace_name, observer, observed, NOTES_KEY
        )
        assert notes is not None and notes["cursor"] == {"dreams": 2}
        # Dreams that started before the removal can no longer write notes.
        assert parse_epoch(notes) is not None
        assert EPOCH_KEY in notes


async def test_removal_statements_do_not_grow_with_the_scopes_collections(
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
    monkeypatch: pytest.MonkeyPatch,
):
    """A removal runs a fixed number of statements however many collections the
    scope holds. It soft-deletes the session's explicit documents and their
    dependents in every collection that has them, resets notes in all of the
    scope's collections, and refreshes the cache and dreams of only the
    collections that lost documents."""
    from sqlalchemy import event
    from sqlalchemy.engine import Engine

    from src.dreamer.working_memory import EPOCH_KEY, load_map_entries

    test_workspace, sender = sample_data
    workspace_name, sender_name = test_workspace.name, sender.name
    scope_peer = await _create_scope_peer(
        db_session, workspace_name, str(generate_nanoid())
    )
    session = await _create_session(db_session, workspace_name)
    other_session = await _create_session(db_session, workspace_name)
    observer, session_name = scope_peer.name, session.name
    others = [await _create_peer(db_session, workspace_name) for _ in range(30)]
    other_names = [p.name for p in others]
    observed_peers = sorted([sender_name, *other_names])
    for observed in observed_peers:
        await _create_collection(db_session, workspace_name, observer, observed)

    # Two collections hold the session's documents, each with a dependent.
    touched = sorted([sender_name, other_names[0]])
    removed_ids: set[str] = set()
    for observed in touched:
        explicit = await _create_document(
            db_session,
            workspace_name,
            observer=observer,
            observed=observed,
            session_name=session_name,
        )
        dependent = await _create_document(
            db_session,
            workspace_name,
            observer=observer,
            observed=observed,
            session_name=None,
            content="deduction resting on removed evidence",
            level="deductive",
            source_ids=[explicit.id],
        )
        removed_ids |= {explicit.id, dependent.id}
    # Kept: another session's document, and the session's own document in a
    # collection outside the scope.
    kept = await _create_document(
        db_session,
        workspace_name,
        observer=observer,
        observed=sender_name,
        session_name=other_session.name,
    )
    await _create_collection(db_session, workspace_name, sender_name, sender_name)
    global_doc = await _create_document(
        db_session,
        workspace_name,
        observer=sender_name,
        observed=sender_name,
        session_name=session_name,
    )
    kept_id, global_id = kept.id, global_doc.id

    # An untouched collection holds notes from before the removal, and its
    # cached row (warmed here) keeps them, since only touched collections'
    # caches are dropped. The note reader must still see the reset.
    untouched = other_names[1]
    await db_session.execute(
        update(models.Collection)
        .where(
            models.Collection.workspace_name == workspace_name,
            models.Collection.observer == observer,
            models.Collection.observed == untouched,
        )
        .values(
            internal_metadata={
                NOTES_KEY: {
                    "entries": [
                        {
                            "id": "n1",
                            "kind": "map",
                            "specialist": "deduction",
                            "text": "written from the removed session",
                            "created_dream": 1,
                            "updated_at": "2026-10-01T00:00:00+00:00",
                        }
                    ]
                }
            }
        )
    )
    for observed in touched:
        await crud.set_peer_card(
            db_session,
            workspace_name,
            ["IDENTITY: Name: Ann"],
            observer=observer,
            observed=observed,
        )
    await db_session.commit()
    warmed = await crud.get_collection(
        db_session, workspace_name, observer=observer, observed=untouched
    )
    assert warmed.internal_metadata[NOTES_KEY]["entries"]
    assert await load_map_entries(workspace_name, observer=observer, observed=untouched)

    invalidated: list[str] = []

    async def record_invalidation(_ws: str, _observer: str, observed: str) -> None:
        invalidated.append(observed)

    monkeypatch.setattr(
        "src.crud.peer_card.invalidate_collection_cache", record_invalidation
    )
    statements: list[str] = []

    def count(_conn: Any, _cursor: Any, statement: str, *_: Any) -> None:
        statements.append(statement)

    event.listen(Engine, "before_cursor_execute", count)
    try:
        await process_scope_removal(
            ScopeRemovalPayload(scope_peer=observer, session_name=session_name),
            workspace_name,
        )
    finally:
        event.remove(Engine, "before_cursor_execute", count)

    # Every statement, reads included, stays below one per collection: the
    # old per-collection loop ran two per collection.
    assert len(statements) < len(observed_peers), statements

    db_session.expire_all()
    result = await db_session.execute(
        select(models.Document.id, models.Document.deleted_at).where(
            models.Document.workspace_name == workspace_name,
            models.Document.observer.in_([observer, sender_name]),
        )
    )
    deleted = {row[0] for row in result.all() if row[1] is not None}
    assert deleted == removed_ids
    assert kept_id not in deleted and global_id not in deleted

    epochs: set[str] = set()
    for observed in observed_peers:
        notes = await crud.get_collection_internal_metadata_value(
            db_session, workspace_name, observer, observed, NOTES_KEY
        )
        assert notes is not None and notes["entries"] == []
        epochs.add(notes[EPOCH_KEY])
    # One reset for the scope, and another for each card cleared.
    assert len(epochs) == 1 + len(touched)

    assert sorted(invalidated) == touched
    assert (
        await load_map_entries(workspace_name, observer=observer, observed=untouched)
        == []
    )
    removal_dreams = [
        d.payload
        for d in await _dream_items(db_session, workspace_name)
        if d.payload.get("trigger_reason") == "scope_removal"
    ]
    assert sorted((d["observed"], d["dream_type"]) for d in removal_dreams) == sorted(
        (observed, dream_type.value)
        for observed in touched
        for dream_type in (DreamType.CARD_REFRESH, DreamType.OMNI)
    )


# ---------------------------------------------------------------------------
# 6. Status endpoint
# ---------------------------------------------------------------------------


async def test_status_reflects_pending_then_completed(
    client: TestClient,
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
):
    test_workspace, sender = sample_data
    workspace_name = test_workspace.name
    scope_name = str(generate_nanoid())

    response = client.post(
        f"/v3/workspaces/{workspace_name}/scopes", json={"id": scope_name}
    )
    assert response.status_code == 201
    scope_peer_full_name = scope_peer_name(scope_name)

    session_name = str(generate_nanoid())
    response = client.post(
        f"/v3/workspaces/{workspace_name}/sessions",
        json={"id": session_name, "peers": {sender.name: {}}},
    )
    assert response.status_code == 201

    message = models.Message(
        workspace_name=workspace_name,
        session_name=session_name,
        peer_name=sender.name,
        content="hello from before the scope existed",
        public_id=generate_nanoid(),
        seq_in_session=1,
        token_count=5,
    )
    db_session.add(message)
    await db_session.commit()

    # The message's explicit document (normally produced by the deriver) —
    # created directly since the deriver isn't run in this test.
    await _create_collection(
        db_session, workspace_name, observer=sender.name, observed=sender.name
    )
    await _create_document(
        db_session,
        workspace_name,
        observer=sender.name,
        observed=sender.name,
        session_name=session_name,
    )

    response = client.post(
        f"/v3/workspaces/{workspace_name}/scopes/{scope_name}/sessions",
        json={"session_ids": [session_name]},
    )
    assert response.status_code == 204, response.text

    # Destination collection: crud.get_or_create_collection is stubbed to an
    # unpersisted object by the autouse fixture, so it must pre-exist.
    await _create_collection(
        db_session, workspace_name, observer=scope_peer_full_name, observed=sender.name
    )

    status_url = f"/v3/workspaces/{workspace_name}/scopes/{scope_name}/status"
    response = client.get(status_url)
    assert response.status_code == 200, response.text
    backfill_status = response.json()["backfill_status"]
    assert backfill_status[session_name]["state"] == "pending"

    # Simulate the deriver picking up the enqueued task.
    await process_scope_backfill(
        ScopeBackfillPayload(
            scope_peer=scope_peer_full_name, session_name=session_name
        ),
        workspace_name,
    )

    response = client.get(status_url)
    assert response.status_code == 200, response.text
    backfill_status = response.json()["backfill_status"]
    assert backfill_status[session_name]["state"] == "completed"
    assert backfill_status[session_name]["docs_copied"] == 1


async def test_backfill_re_embeds_sources_with_null_embeddings(
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
):
    """Source rows carry no embedding on external-store deployments.

    Phase 2 re-embeds those (embedding API only) and pairs results back with
    strict=True, so a mis-pairing would raise rather than silently mismatch.
    """
    test_workspace, sender = sample_data
    workspace_name = test_workspace.name
    scope_name = str(generate_nanoid())
    scope_peer = await _create_scope_peer(db_session, workspace_name, scope_name)
    session = await _create_session(db_session, workspace_name)
    await _join_scope(db_session, workspace_name, session.name, scope_peer.name)
    await _create_collection(
        db_session, workspace_name, observer=sender.name, observed=sender.name
    )
    await _create_collection(
        db_session, workspace_name, observer=scope_peer.name, observed=sender.name
    )
    source = await _create_document(
        db_session,
        workspace_name,
        observer=sender.name,
        observed=sender.name,
        session_name=session.name,
        content="fact whose vector lives in the external store",
    )
    source.embedding = None
    await db_session.commit()

    await process_scope_backfill(
        ScopeBackfillPayload(scope_peer=scope_peer.name, session_name=session.name),
        workspace_name,
    )

    [copy] = await _get_docs(
        db_session, workspace_name, observer=scope_peer.name, observed=sender.name
    )
    assert copy.embedding is not None
    assert len(copy.embedding) == _EMBEDDING_DIM


async def test_backfill_failure_records_failed_status(
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
    monkeypatch: pytest.MonkeyPatch,
):
    test_workspace, _ = sample_data
    workspace_name = test_workspace.name
    scope_name = str(generate_nanoid())
    scope_peer = await _create_scope_peer(db_session, workspace_name, scope_name)
    session = await _create_session(db_session, workspace_name)

    # Plain strings: the ORM instances are expired below (see the same guard in
    # test_backfill_status_writes_preserve_the_scope_kind_flag).
    scope_peer_name_str, session_name = scope_peer.name, session.name

    async def boom(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("copy phase blew up")

    monkeypatch.setattr("src.deriver.scope_backfill._run_backfill", boom)

    with pytest.raises(RuntimeError):
        await process_scope_backfill(
            ScopeBackfillPayload(
                scope_peer=scope_peer_name_str, session_name=session_name
            ),
            workspace_name,
        )

    db_session.expire_all()
    peer = await db_session.scalar(
        select(models.Peer)
        .where(models.Peer.workspace_name == workspace_name)
        .where(models.Peer.name == scope_peer_name_str)
    )
    assert peer is not None
    assert peer.internal_metadata["backfill_status"][session_name]["state"] == "failed"


# ---------------------------------------------------------------------------
# 7. Route wiring: add-sessions enqueues backfill only when messages exist
# ---------------------------------------------------------------------------


async def test_add_sessions_enqueues_backfill_only_when_session_has_messages(
    client: TestClient,
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
):
    test_workspace, sender = sample_data
    workspace_name = test_workspace.name
    scope_name = str(generate_nanoid())
    assert (
        client.post(
            f"/v3/workspaces/{workspace_name}/scopes", json={"id": scope_name}
        ).status_code
        == 201
    )

    # Session with a pre-existing message.
    session_with_messages = str(generate_nanoid())
    assert (
        client.post(
            f"/v3/workspaces/{workspace_name}/sessions",
            json={"id": session_with_messages, "peers": {sender.name: {}}},
        ).status_code
        == 201
    )
    message = models.Message(
        workspace_name=workspace_name,
        session_name=session_with_messages,
        peer_name=sender.name,
        content="already said something",
        public_id=generate_nanoid(),
        seq_in_session=1,
        token_count=5,
    )
    db_session.add(message)
    await db_session.commit()

    # Empty session, no messages.
    empty_session = str(generate_nanoid())
    assert (
        client.post(
            f"/v3/workspaces/{workspace_name}/sessions",
            json={"id": empty_session},
        ).status_code
        == 201
    )

    response = client.post(
        f"/v3/workspaces/{workspace_name}/scopes/{scope_name}/sessions",
        json={"session_ids": [session_with_messages, empty_session]},
    )
    assert response.status_code == 204, response.text

    result = await db_session.execute(
        select(models.QueueItem).where(
            models.QueueItem.workspace_name == workspace_name,
            models.QueueItem.task_type == "scope_backfill",
        )
    )
    backfill_items = list(result.scalars().all())
    assert len(backfill_items) == 1
    assert backfill_items[0].payload["session_name"] == session_with_messages


# ---------------------------------------------------------------------------
# The scope `kind` flag and the backfill status map share the scope peer's
# internal_metadata. Every write to that column must be a JSONB merge scoped to
# the backfill key; a wholesale assignment would drop the flag and silently turn
# the peer back into an ordinary one — invisible until some later read stopped
# recognising it as a scope.
# ---------------------------------------------------------------------------


async def test_backfill_status_writes_preserve_the_scope_kind_flag(
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
):
    """Status writes must not clobber the authoritative kind flag.

    Both live in internal_metadata, so this pins the one property that makes
    them able to coexist. Covers the whole lifecycle, because a wholesale write
    could be introduced at any single step: pending, completed, then cleared.
    """
    test_workspace, _ = sample_data
    workspace_name = test_workspace.name
    scope_name = str(generate_nanoid())
    session_name = str(generate_nanoid())
    await _create_scope_peer(db_session, workspace_name, scope_name)
    # Held as a plain string: the ORM instance is expired below on every check,
    # so reading an attribute off it would trigger a reload mid-assertion.
    backing_peer = scope_peer_name(scope_name)

    async def assert_still_a_scope(stage: str) -> dict[str, Any]:
        db_session.expire_all()
        refreshed = await db_session.scalar(
            select(models.Peer)
            .where(models.Peer.workspace_name == workspace_name)
            .where(models.Peer.name == backing_peer)
        )
        assert refreshed is not None
        assert is_scope_peer(refreshed.name, refreshed.internal_metadata), (
            f"the peer stopped being a scope after {stage}: "
            f"internal_metadata={refreshed.internal_metadata!r}"
        )
        # And the facade still resolves it, which is what actually breaks:
        # get_scope_or_raise 404s on a peer that has lost the flag.
        resolved = await crud.get_scope_or_raise(db_session, workspace_name, scope_name)
        assert resolved.name == backing_peer
        return refreshed.internal_metadata

    await assert_still_a_scope("creation")

    await crud.update_scope_backfill_status(
        db_session,
        workspace_name,
        backing_peer,
        session_name,
        state="pending",
    )
    await db_session.commit()
    metadata = await assert_still_a_scope("a pending status write")
    assert metadata["backfill_status"][session_name]["state"] == "pending"

    await crud.update_scope_backfill_status(
        db_session,
        workspace_name,
        backing_peer,
        session_name,
        state="completed",
        docs_copied=3,
    )
    await db_session.commit()
    metadata = await assert_still_a_scope("a completed status write")
    assert metadata["backfill_status"][session_name]["docs_copied"] == 3

    await crud.clear_scope_backfill_status(
        db_session, workspace_name, backing_peer, session_name
    )
    await db_session.commit()
    metadata = await assert_still_a_scope("clearing the status")
    assert session_name not in metadata.get("backfill_status", {})


@pytest.mark.asyncio
async def test_backfill_embeds_and_writes_in_bounded_chunks(
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
    monkeypatch: pytest.MonkeyPatch,
):
    """Phases 2-4 run per chunk, so a large session never holds every vector."""
    from src.deriver import scope_backfill
    from src.embedding_client import embedding_client

    test_workspace, sender = sample_data
    workspace_name = test_workspace.name
    scope_name = str(generate_nanoid())
    scope_peer = await _create_scope_peer(db_session, workspace_name, scope_name)
    session = await _create_session(db_session, workspace_name)
    await _join_scope(db_session, workspace_name, session.name, scope_peer.name)
    await _create_collection(
        db_session, workspace_name, observer=sender.name, observed=sender.name
    )
    await _create_collection(
        db_session, workspace_name, observer=scope_peer.name, observed=sender.name
    )
    for i in range(3):
        source = await _create_document(
            db_session,
            workspace_name,
            observer=sender.name,
            observed=sender.name,
            session_name=session.name,
            content=f"fact {i}",
        )
        source.embedding = None
    await db_session.commit()

    batch_sizes: list[int] = []
    seen_specs: list[scope_backfill._CopySpec] = []  # pyright: ignore[reportPrivateUsage]
    peak_live_embeddings = 0
    original_embed = embedding_client.simple_batch_embed
    original_copy_chunk = scope_backfill._copy_chunk  # pyright: ignore[reportPrivateUsage]

    async def recording_embed(texts: list[str], **kwargs: Any) -> list[list[float]]:
        batch_sizes.append(len(texts))
        return await original_embed(texts, **kwargs)

    async def counting_copy_chunk(
        ws_name: str,
        peer_name: str,
        sess_name: str,
        plans: list[scope_backfill._CopySpec],  # pyright: ignore[reportPrivateUsage]
        store_in_postgres: bool,
    ) -> bool:
        nonlocal peak_live_embeddings
        seen_specs.extend(plans)
        result = await original_copy_chunk(
            ws_name, peer_name, sess_name, plans, store_in_postgres
        )
        # Sampled after this chunk syncs but before _run_backfill drops its
        # vectors, so every *earlier* chunk must already be cleared and the
        # live count can never exceed one chunk. That drop is the whole
        # memory bound; without it this peaks at 3 instead of 2.
        peak_live_embeddings = max(
            peak_live_embeddings,
            sum(1 for spec in seen_specs if spec.embedding is not None),
        )
        return result

    monkeypatch.setattr(scope_backfill, "BACKFILL_CHUNK_SIZE", 2)
    monkeypatch.setattr(embedding_client, "simple_batch_embed", recording_embed)
    monkeypatch.setattr(scope_backfill, "_copy_chunk", counting_copy_chunk)

    await process_scope_backfill(
        ScopeBackfillPayload(scope_peer=scope_peer.name, session_name=session.name),
        workspace_name,
    )

    assert batch_sizes == [2, 1]
    assert peak_live_embeddings == 2
    copies = await _get_docs(
        db_session, workspace_name, observer=scope_peer.name, observed=sender.name
    )
    assert len(copies) == 3
    assert all(copy.embedding is not None for copy in copies)
