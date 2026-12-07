"""Holding records from new accounts for review after an auto workspace's dry run."""

from typing import Any

import pytest
from fastapi.testclient import TestClient
from nanoid import generate as generate_nanoid
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src import models

DANA = {"id": "u1", "name": "Dana", "email": "dana@team.example"}
SAM = {"id": "u2", "name": "Sam"}
RILEY = {"id": "u3", "name": "Riley"}


def _record(
    n: int,
    author: dict[str, Any] | None,
    content: str,
    source: str = "discord",
    container: str = "chan",
    **extra: Any,
) -> dict[str, Any]:
    return {
        "source": source,
        "source_instance": "acme",
        "source_id": f"{source}-{n}",
        "created_at": f"2026-12-04T10:{n:02d}:00Z",
        "container": {"id": f"{source}-{container}", "name": container},
        "author": author,
        "content": content,
        **extra,
    }


def _send(
    client: TestClient,
    workspace: str,
    *records: dict[str, Any],
    derive: str = "auto",
) -> list[dict[str, Any]]:
    response = client.post(
        f"/v3/workspaces/{workspace}/ingest",
        json={"derive": derive, "records": list(records)},
    )
    assert response.status_code == 200, response.text
    return response.json()["records"]


def _workspace(client: TestClient, **organizer: Any) -> str:
    name = f"ws-{generate_nanoid(size=10).replace('_', 'a')}"
    body: dict[str, Any] = {"id": name, "auto": True}
    if organizer:
        body["configuration"] = {"organizer": organizer}
    response = client.post("/v3/workspaces", json=body)
    assert response.status_code in (200, 201), response.text
    return name


def _derived_workspace(client: TestClient, **organizer: Any) -> str:
    """An auto workspace past its dry run, with Dana's Discord account known."""
    workspace = _workspace(client, **organizer)
    [dana] = _send(client, workspace, _record(1, DANA, "Morning!"), derive="now")
    assert dana["derivation"] in ("pending", "queued"), dana
    return workspace


async def _record_row(db: AsyncSession, record_id: str) -> models.IngestRecord:
    row = await db.scalar(
        select(models.IngestRecord).where(models.IngestRecord.id == record_id)
    )
    assert row is not None
    await db.refresh(row)
    return row


async def _binding(
    db: AsyncSession, workspace: str, key_value: str
) -> models.IngestPeerBinding:
    binding = await db.scalar(
        select(models.IngestPeerBinding).where(
            models.IngestPeerBinding.workspace_name == workspace,
            models.IngestPeerBinding.key_value == key_value,
        )
    )
    assert binding is not None
    await db.refresh(binding)
    return binding


async def _members(db: AsyncSession, workspace: str, session: str) -> set[str]:
    table = models.session_peers_table
    rows = await db.execute(
        select(table.c.peer_name).where(
            table.c.workspace_name == workspace,
            table.c.session_name == session,
            table.c.left_at.is_(None),
        )
    )
    return {name for (name,) in rows.tuples()}


async def _messages(db: AsyncSession, workspace: str) -> int:
    return int(
        await db.scalar(
            select(func.count())
            .select_from(models.Message)
            .where(models.Message.workspace_name == workspace)
        )
        or 0
    )


@pytest.mark.asyncio
async def test_a_new_account_after_the_dry_run_is_held(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _derived_workspace(client)
    held, known = _send(
        client,
        workspace,
        _record(2, SAM, "First post here."),
        _record(3, DANA, "Welcome, Sam."),
    )

    assert held["derivation"] == "held"
    assert held["outcome"] == "created"
    assert held["message_id"] is None
    assert held["peer_id"]
    assert known["derivation"] in ("pending", "queued")
    assert await _messages(db_session, workspace) == 2
    row = await _record_row(db_session, held["record_id"])
    assert row.message_public_id is None
    assert row.held_message is not None
    assert row.held_message["content"] == "First post here."
    assert row.held_message["token_count"] > 0
    assert held["peer_id"] not in await _members(
        db_session, workspace, known["session_id"]
    )
    assert (await _binding(db_session, workspace, "u2")).held_at is not None


@pytest.mark.asyncio
async def test_nothing_is_held_during_the_dry_run(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    [record] = _send(client, workspace, _record(1, SAM, "Hello"))

    assert record["derivation"] == "deferred"
    assert (await _binding(db_session, workspace, "u2")).held_at is None


@pytest.mark.asyncio
async def test_the_batch_that_ends_the_dry_run_holds_no_one(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    [record] = _send(client, workspace, _record(1, SAM, "Hello"), derive="now")

    assert record["derivation"] in ("pending", "queued")
    assert (await _binding(db_session, workspace, "u2")).held_at is None


@pytest.mark.asyncio
async def test_nothing_is_held_when_the_workspace_turns_it_off(
    client: TestClient,
) -> None:
    workspace = _derived_workspace(client, hold_new_accounts=False)
    [record] = _send(client, workspace, _record(2, SAM, "Hello"))

    assert record["derivation"] in ("pending", "queued")


@pytest.mark.asyncio
async def test_explicit_peers_and_bots_are_never_held(client: TestClient) -> None:
    workspace = _derived_workspace(client)
    explicit = {**_record(2, None, "From the app", "app"), "peer_id": "app-user-7"}
    bot = _record(3, {"id": "b1", "name": "Deploy Bot", "bot": True}, "Deployed.")
    sent = _send(client, workspace, explicit, bot)

    assert [r["derivation"] for r in sent] != ["held", "held"]
    assert all(r["derivation"] in ("pending", "queued") for r in sent), sent


@pytest.mark.asyncio
async def test_a_held_account_stays_held_for_its_later_records(
    client: TestClient,
) -> None:
    workspace = _derived_workspace(client)
    _send(client, workspace, _record(2, SAM, "First."))
    [later] = _send(client, workspace, _record(3, SAM, "Second."))

    assert later["derivation"] == "held"


@pytest.mark.asyncio
async def test_a_new_participant_is_held_and_left_out_of_the_session(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _derived_workspace(client)
    [record] = _send(
        client,
        workspace,
        _record(2, DANA, "Riley, can you review?", participants=[RILEY]),
    )

    assert record["derivation"] in ("pending", "queued")
    riley = await _binding(db_session, workspace, "u3")
    assert riley.held_at is not None
    assert riley.peer_name not in await _members(
        db_session, workspace, record["session_id"]
    )


@pytest.mark.asyncio
async def test_a_session_with_held_and_known_records_keeps_both(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _derived_workspace(client)
    before = await _messages(db_session, workspace)
    known, held = _send(
        client,
        workspace,
        _record(2, DANA, "New channel!", container="launch"),
        _record(3, SAM, "Glad to be here.", container="launch"),
    )

    assert known["session_id"] == held["session_id"]
    assert known["derivation"] in ("pending", "queued")
    assert held["derivation"] == "held"
    assert await _messages(db_session, workspace) == before + 1


@pytest.mark.asyncio
async def test_a_session_with_only_held_records_is_kept(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _derived_workspace(client)
    [held] = _send(client, workspace, _record(2, SAM, "Hi", container="intros"))

    assert held["derivation"] == "held"
    session = await db_session.scalar(
        select(models.Session).where(
            models.Session.workspace_name == workspace,
            models.Session.name == held["session_id"],
        )
    )
    assert session is not None


@pytest.mark.asyncio
async def test_a_held_record_takes_edits_and_deletes(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _derived_workspace(client)
    [held] = _send(client, workspace, _record(2, SAM, "Frist post."))
    edit = {
        **_record(2, SAM, "First post."),
        "revised_at": "2026-12-04T11:00:00Z",
    }
    [edited] = _send(client, workspace, edit)

    assert edited["outcome"] == "updated", edited
    assert edited["derivation"] == "held"
    row = await _record_row(db_session, held["record_id"])
    assert row.held_message is not None
    assert row.held_message["content"] == "First post."

    response = client.post(
        f"/v3/workspaces/{workspace}/ingest",
        json={
            "records": [
                {
                    "op": "delete",
                    "source": "discord",
                    "source_instance": "acme",
                    "source_id": "discord-2",
                    "revised_at": "2026-12-04T12:00:00Z",
                }
            ]
        },
    )
    assert response.status_code == 200, response.text
    [deleted] = response.json()["records"]
    assert deleted["outcome"] == "deleted", deleted
    row = await _record_row(db_session, held["record_id"])
    assert row.derivation == "deleted"
    assert row.held_message is None


@pytest.mark.asyncio
async def test_a_derive_now_batch_after_the_dry_run_holds_a_new_account(
    client: TestClient,
) -> None:
    workspace = _derived_workspace(client)
    [record] = _send(client, workspace, _record(2, SAM, "Hello"), derive="now")

    assert record["derivation"] == "held"
