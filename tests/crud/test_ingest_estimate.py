"""What an import will derive: the tokens the ingest estimate counts."""

import datetime
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient
from nanoid import generate as generate_nanoid
from sqlalchemy import CursorResult, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.crud import ingest as ingest_crud
from src.crud.ingest_estimate import (
    SourceKey,
    Totals,
    first_import,
    pace,
)

NOW = datetime.datetime(2026, 12, 1, tzinfo=datetime.UTC)
DISCORD = SourceKey("discord", "guild1")
GITHUB = SourceKey("github", "org1")
JESS = {"id": "u1", "name": "Jessica"}
MAYA = {"id": "u2", "name": "Maya"}


def _workspace(client: TestClient) -> str:
    name = f"ws-{generate_nanoid(size=10).replace('_', 'a')}"
    response = client.post("/v3/workspaces", json={"id": name, "auto": True})
    assert response.status_code in (200, 201), response.text
    return name


def _record(
    key: SourceKey,
    *,
    author: dict[str, Any] = JESS,
    channel: str = "dev",
    at: datetime.datetime = NOW,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "source": key.source,
        "source_instance": key.source_instance,
        "source_id": f"msg-{generate_nanoid(size=10)}",
        "created_at": at.isoformat(),
        "container": {"id": channel, "name": f"#{channel}"},
        "author": author,
        "content": f"message {generate_nanoid(size=6)} about the rollout plan",
        **extra,
    }


def _ingest(client: TestClient, workspace: str, *records: dict[str, Any]) -> None:
    for start in range(0, len(records), 100):
        response = client.post(
            f"/v3/workspaces/{workspace}/ingest",
            json={"derive": "later", "records": list(records[start : start + 100])},
        )
        assert response.status_code == 200, response.text


async def _ws(db: AsyncSession, workspace: str) -> models.Workspace:
    found = await db.scalar(
        select(models.Workspace).where(models.Workspace.name == workspace)
    )
    assert found is not None
    await db.refresh(found)
    return found


async def _tokens(
    db: AsyncSession,
    workspace: str,
    *,
    source: SourceKey | None = None,
    since: datetime.datetime | None = None,
    author: str | None = None,
) -> int:
    """The stored token count of the workspace's imported messages."""
    record, message = models.IngestRecord, models.Message
    query = (
        select(func.coalesce(func.sum(message.token_count), 0))
        .select_from(record)
        .join(message, message.public_id == record.message_public_id)
        .where(record.workspace_name == workspace, record.derivation != "deleted")
    )
    if source is not None:
        query = query.where(
            record.source == source.source,
            record.source_instance == source.source_instance,
        )
    if since is not None:
        query = query.where(message.created_at > since)
    if author is not None:
        query = query.where(message.peer_name == author)
    return int(await db.scalar(query) or 0)


async def _peer_of(db: AsyncSession, workspace: str, display_name: str) -> str:
    binding = models.IngestPeerBinding
    name = await db.scalar(
        select(binding.peer_name).where(
            binding.workspace_name == workspace,
            binding.display_name == display_name,
        )
    )
    assert name is not None
    return name


async def _session_of(db: AsyncSession, workspace: str, channel: str) -> str:
    binding = models.IngestSessionBinding
    name = await db.scalar(
        select(binding.session_name).where(
            binding.workspace_name == workspace,
            binding.display_name == f"#{channel}",
        )
    )
    assert name is not None
    return name


async def _as_of(db: AsyncSession) -> datetime.datetime:
    return await db.scalar(select(func.now()))  # pyright: ignore[reportReturnType]


async def test_first_import_counts_deferred_tokens_per_source_instance(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    _ingest(client, workspace, _record(DISCORD), _record(DISCORD), _record(GITHUB))
    ws = await _ws(db_session, workspace)

    counted = await first_import(db_session, ws, as_of=await _as_of(db_session))

    assert set(counted) == {DISCORD, GITHUB}
    assert counted[DISCORD].records == 2
    assert counted[GITHUB].records == 1
    assert counted[DISCORD].tokens == await _tokens(
        db_session, workspace, source=DISCORD
    )
    assert counted[GITHUB].tokens == await _tokens(db_session, workspace, source=GITHUB)
    assert counted[DISCORD].tokens > 0


async def test_first_import_leaves_out_an_unmodeled_sender(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    _ingest(client, workspace, _record(DISCORD), _record(DISCORD, author=MAYA))
    maya = await _peer_of(db_session, workspace, "Maya")
    await db_session.execute(
        update(models.Peer)
        .where(models.Peer.workspace_name == workspace, models.Peer.name == maya)
        .values(configuration={"observe_me": False})
    )
    await db_session.commit()
    ws = await _ws(db_session, workspace)

    counted = await first_import(db_session, ws, as_of=await _as_of(db_session))

    assert counted[DISCORD].records == 1
    jess = await _peer_of(db_session, workspace, "Jessica")
    assert counted[DISCORD].tokens == await _tokens(db_session, workspace, author=jess)


async def _set_session_peer(
    db: AsyncSession, workspace: str, session: str, peer: str, config: dict[str, Any]
) -> None:
    table = models.session_peers_table
    result = await db.execute(
        update(table)
        .where(
            table.c.workspace_name == workspace,
            table.c.session_name == session,
            table.c.peer_name == peer,
        )
        .values(configuration=config)
    )
    assert cast(CursorResult[Any], result).rowcount == 1


async def test_session_peer_observe_me_overrides_the_peer(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    _ingest(
        client,
        workspace,
        _record(DISCORD, channel="dev"),
        _record(DISCORD, channel="dev", author=MAYA),
    )
    jess = await _peer_of(db_session, workspace, "Jessica")
    maya = await _peer_of(db_session, workspace, "Maya")
    dev = await _session_of(db_session, workspace, "dev")
    # Jessica: off as a peer, on in #dev. Maya: on as a peer, off in #dev.
    await db_session.execute(
        update(models.Peer)
        .where(models.Peer.workspace_name == workspace, models.Peer.name == jess)
        .values(configuration={"observe_me": False})
    )
    await _set_session_peer(db_session, workspace, dev, jess, {"observe_me": True})
    await _set_session_peer(db_session, workspace, dev, maya, {"observe_me": False})
    await db_session.commit()
    ws = await _ws(db_session, workspace)

    counted = await first_import(db_session, ws, as_of=await _as_of(db_session))

    assert counted[DISCORD].records == 1
    assert counted[DISCORD].tokens == await _tokens(db_session, workspace, author=jess)


async def test_session_with_reasoning_off_is_left_out(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    _ingest(
        client,
        workspace,
        _record(DISCORD, channel="dev"),
        _record(DISCORD, channel="random"),
    )
    random = await _session_of(db_session, workspace, "random")
    await db_session.execute(
        update(models.Session)
        .where(
            models.Session.workspace_name == workspace, models.Session.name == random
        )
        .values(configuration={"reasoning": {"enabled": False}})
    )
    await db_session.commit()
    ws = await _ws(db_session, workspace)

    counted = await first_import(db_session, ws, as_of=await _as_of(db_session))

    assert counted[DISCORD].records == 1


async def test_record_reasoning_overrides_the_session_both_ways(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    _ingest(
        client,
        workspace,
        # Reasoning on for this record, in a session that turns it off.
        _record(
            DISCORD, channel="quiet", configuration={"reasoning": {"enabled": True}}
        ),
        _record(DISCORD, channel="quiet"),
        # Reasoning off for this record, in a modeled session.
        _record(
            DISCORD, channel="dev", configuration={"reasoning": {"enabled": False}}
        ),
        _record(DISCORD, channel="dev"),
    )
    quiet = await _session_of(db_session, workspace, "quiet")
    await db_session.execute(
        update(models.Session)
        .where(models.Session.workspace_name == workspace, models.Session.name == quiet)
        .values(configuration={"reasoning": {"enabled": False}})
    )
    await db_session.commit()
    ws = await _ws(db_session, workspace)

    counted = await first_import(db_session, ws, as_of=await _as_of(db_session))

    assert counted[DISCORD].records == 2


@pytest.mark.parametrize(
    ("observe_me", "counted"),
    [
        ("no", 0),
        ("0", 0),
        (0, 0),
        ("OFF", 0),
        ("yes", 1),
        (1, 1),
        # Values the deriver can't parse count as unset: observed.
        ("maybe", 1),
        (2, 1),
        (" no", 1),
    ],
)
async def test_observe_me_is_read_as_the_deriver_reads_it(
    client: TestClient, db_session: AsyncSession, observe_me: Any, counted: int
) -> None:
    workspace = _workspace(client)
    _ingest(client, workspace, _record(DISCORD))
    jess = await _peer_of(db_session, workspace, "Jessica")
    await db_session.execute(
        update(models.Peer)
        .where(models.Peer.workspace_name == workspace, models.Peer.name == jess)
        .values(configuration={"observe_me": observe_me})
    )
    await db_session.commit()
    ws = await _ws(db_session, workspace)

    counted_now = await first_import(db_session, ws, as_of=await _as_of(db_session))

    assert counted_now.get(DISCORD, Totals(0, 0)).records == counted


async def test_records_stored_after_as_of_are_not_counted(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    _ingest(client, workspace, _record(DISCORD))
    as_of = await _as_of(db_session)
    await db_session.commit()
    _ingest(client, workspace, _record(DISCORD))
    ws = await _ws(db_session, workspace)

    counted = await first_import(db_session, ws, as_of=as_of)

    assert counted[DISCORD].records == 1


async def test_source_filter_counts_whole_sessions_holding_that_source(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    _ingest(
        client,
        workspace,
        _record(DISCORD, session_id="shared"),
        _record(GITHUB, session_id="shared"),
        _record(DISCORD, channel="dev"),
    )
    ws = await _ws(db_session, workspace)

    counted = await first_import(
        db_session, ws, as_of=await _as_of(db_session), source="github"
    )

    assert {key: totals.records for key, totals in counted.items()} == {
        DISCORD: 1,
        GITHUB: 1,
    }


async def test_pace_uses_message_time_not_storage_time(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    _ingest(
        client,
        workspace,
        *(_record(DISCORD, at=NOW - datetime.timedelta(days=day)) for day in range(60)),
    )
    ws = await _ws(db_session, workspace)

    paced = await pace(db_session, ws, days=[30])

    (thirty,) = paced[DISCORD]
    assert thirty.days == 30
    assert thirty.window_end == NOW
    assert thirty.partial is False
    assert thirty.covered_days == 30.0
    assert thirty.records == 30
    tokens = await _tokens(
        db_session, workspace, since=NOW - datetime.timedelta(days=30)
    )
    assert thirty.tokens == tokens
    assert thirty.tokens_per_month == tokens


async def test_pace_window_ends_at_the_newest_message(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    stalled = NOW - datetime.timedelta(days=40)
    _ingest(
        client,
        workspace,
        *(
            _record(DISCORD, at=stalled - datetime.timedelta(days=day))
            for day in range(20)
        ),
    )
    ws = await _ws(db_session, workspace)

    (seven,) = (await pace(db_session, ws, days=[7]))[DISCORD]

    assert seven.window_end == stalled
    assert seven.records == 7
    assert seven.tokens > 0


async def test_short_history_is_partial_and_divides_by_covered_days(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    _ingest(
        client,
        workspace,
        *(_record(DISCORD, at=NOW - datetime.timedelta(days=day)) for day in range(4)),
    )
    ws = await _ws(db_session, workspace)

    (thirty,) = (await pace(db_session, ws, days=[30]))[DISCORD]

    assert thirty.covered_days == 3.0
    assert thirty.partial is True
    assert thirty.tokens_per_month == round(thirty.tokens / 3 * 30)


async def test_single_moment_history_divides_by_one_day(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    _ingest(client, workspace, _record(DISCORD), _record(DISCORD))
    ws = await _ws(db_session, workspace)

    (seven,) = (await pace(db_session, ws, days=[7]))[DISCORD]

    assert seven.covered_days == 1.0
    assert seven.partial is True
    assert seven.tokens_per_month == seven.tokens * 30


async def test_deleted_records_are_not_paced(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    _ingest(client, workspace, _record(DISCORD), _record(GITHUB))
    await db_session.execute(
        update(models.IngestRecord)
        .where(
            models.IngestRecord.workspace_name == workspace,
            models.IngestRecord.source == "github",
        )
        .values(derivation="deleted")
    )
    await db_session.commit()
    ws = await _ws(db_session, workspace)

    paced = await pace(db_session, ws, days=[7])

    assert set(paced) == {DISCORD}


async def test_released_records_still_count_toward_pace(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    _ingest(client, workspace, _record(DISCORD))
    await ingest_crud.release_deferred(db_session, workspace)
    ws = await _ws(db_session, workspace)

    assert await first_import(db_session, ws, as_of=await _as_of(db_session)) == {}
    (seven,) = (await pace(db_session, ws, days=[7]))[DISCORD]
    assert seven.records == 1
