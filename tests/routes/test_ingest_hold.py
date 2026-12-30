"""Holding records from new accounts for review after an auto workspace's dry run."""

import datetime
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from nanoid import generate as generate_nanoid
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src import crud, models
from src.crud.ingest_suggestions import accept_suggestion, subject_key
from src.exceptions import ConflictException
from src.organizer.run import refresh_suggestions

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
    """An auto workspace past every source's dry run, with Dana's Discord account known."""
    workspace = _workspace(client, **organizer)
    [dana] = _send(client, workspace, _record(1, DANA, "Morning!"), derive="now")
    assert dana["derivation"] in ("pending", "queued"), dana
    # The batch ended Discord's dry run; a derive of everything ends the rest.
    derived = client.post(f"/v3/workspaces/{workspace}/ingest/derive")
    assert derived.status_code == 200, derived.text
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


def _release(client: TestClient, workspace: str, *peers: str, verb: str = "release"):
    return client.post(
        f"/v3/workspaces/{workspace}/ingest/{verb}", json={"peers": list(peers)}
    )


def _decisions(client: TestClient, workspace: str) -> list[dict[str, Any]]:
    response = client.get(f"/v3/workspaces/{workspace}/ingest/decisions")
    assert response.status_code == 200, response.text
    return response.json()["items"]


@pytest.mark.asyncio
async def test_release_writes_held_records_under_the_person(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _derived_workspace(client)
    [held] = _send(client, workspace, _record(2, SAM, "First post."))
    before = await _messages(db_session, workspace)

    response = _release(client, workspace, held["peer_id"])

    assert response.status_code == 200, response.text
    assert response.json() == {"peers": [held["peer_id"]], "records": 1}
    assert await _messages(db_session, workspace) == before + 1
    row = await _record_row(db_session, held["record_id"])
    assert row.derivation in ("pending", "queued")
    assert row.held_message is None
    assert row.message_public_id is not None
    message = await db_session.scalar(
        select(models.Message).where(models.Message.public_id == row.message_public_id)
    )
    assert message is not None
    assert message.peer_name == held["peer_id"]
    assert message.content == "First post."
    assert message.created_at.isoformat().startswith("2026-12-04T10:02:00")
    assert held["peer_id"] in await _members(db_session, workspace, held["session_id"])
    assert (await _binding(db_session, workspace, "u2")).held_at is None


@pytest.mark.asyncio
async def test_release_adds_the_account_to_sessions_it_took_part_in(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _derived_workspace(client)
    [record] = _send(
        client, workspace, _record(2, DANA, "Riley, review?", participants=[RILEY])
    )
    riley = await _binding(db_session, workspace, "u3")

    response = _release(client, workspace, riley.peer_name)

    assert response.status_code == 200, response.text
    assert response.json()["records"] == 0
    assert riley.peer_name in await _members(
        db_session, workspace, record["session_id"]
    )


@pytest.mark.asyncio
async def test_release_refuses_a_person_with_nothing_held(client: TestClient) -> None:
    workspace = _derived_workspace(client)
    [dana] = _send(client, workspace, _record(2, DANA, "Still here."))

    response = _release(client, workspace, dana["peer_id"])

    assert response.status_code == 409, response.text
    assert dana["peer_id"] in response.text


@pytest.mark.asyncio
async def test_releasing_twice_writes_nothing_more(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _derived_workspace(client)
    [held] = _send(client, workspace, _record(2, SAM, "First post."))
    assert _release(client, workspace, held["peer_id"]).status_code == 200
    after_first = await _messages(db_session, workspace)

    again = _release(client, workspace, held["peer_id"])

    assert again.status_code == 409, again.text
    assert await _messages(db_session, workspace) == after_first


@pytest.mark.asyncio
async def test_discard_drops_held_records_and_later_ones(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _derived_workspace(client)
    [held] = _send(client, workspace, _record(2, SAM, "Buy cheap watches"))
    before = await _messages(db_session, workspace)

    response = _release(client, workspace, held["peer_id"], verb="discard")

    assert response.status_code == 200, response.text
    assert response.json() == {"peers": [held["peer_id"]], "records": 1}
    row = await _record_row(db_session, held["record_id"])
    assert row.derivation == "discarded"
    assert row.held_message is None
    [later] = _send(client, workspace, _record(3, SAM, "Buy more watches"))
    assert later["derivation"] == "discarded"
    assert (await _record_row(db_session, later["record_id"])).held_message is None
    assert await _messages(db_session, workspace) == before
    binding = await _binding(db_session, workspace, "u2")
    assert (binding.held_at, binding.discarded_at is not None) == (None, True)


@pytest.mark.asyncio
async def test_release_and_discard_are_logged(client: TestClient) -> None:
    workspace = _derived_workspace(client)
    [sam] = _send(client, workspace, _record(2, SAM, "Hi"))
    [spam] = _send(client, workspace, _record(3, {"id": "u9", "name": "Spam"}, "$$$"))
    assert _release(client, workspace, sam["peer_id"]).status_code == 200
    discard = _release(client, workspace, spam["peer_id"], verb="discard")
    assert discard.status_code == 200, discard.text

    logged = [
        (d["action"], d["actor"], d["peer_id"], [a["id"] for a in d["accounts"]])
        for d in _decisions(client, workspace)
    ]
    assert logged == [
        ("discarded", "person", spam["peer_id"], ["u9"]),
        ("released", "person", sam["peer_id"], ["u2"]),
    ]


@pytest.mark.asyncio
async def test_a_reset_keeps_accounts_held(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _derived_workspace(client)
    _send(client, workspace, _record(2, SAM, "First post."))
    response = client.post(f"/v3/workspaces/{workspace}/ingest/reset")
    assert response.status_code == 202, response.text
    for name in response.json()["sessions"]:
        await crud.delete_session(db_session, workspace, name)
    await db_session.commit()

    [again] = _send(client, workspace, _record(2, SAM, "First post."))

    assert again["derivation"] == "held"


@pytest.mark.asyncio
async def test_an_edit_after_release_is_refused(client: TestClient) -> None:
    workspace = _derived_workspace(client)
    [held] = _send(client, workspace, _record(2, SAM, "Frist post."))
    assert _release(client, workspace, held["peer_id"]).status_code == 200

    edit = {**_record(2, SAM, "First post."), "revised_at": "2026-12-04T11:00:00Z"}
    [edited] = _send(client, workspace, edit)

    assert edited["outcome"] == "rejected"
    assert edited["reason"] == "edited_after_derivation"


DANA_LEE = {"id": "g1", "name": "Dana Lee", "email": "dana@team.example"}


async def _suggest(
    db: AsyncSession, workspace: str, *bindings: models.IngestPeerBinding
) -> str:
    """An open, high same-peer suggestion naming the accounts, as a refresh writes."""
    accounts = [
        {
            "subject": b.id,
            "kind": "external",
            "source": b.source,
            "source_instance": b.source_instance,
            "id": b.key_value,
            "display_name": b.display_name,
            "handle": None,
            "records": 1,
        }
        for b in bindings
    ]
    row = models.IngestSuggestion(
        workspace_name=workspace,
        kind="same_peer",
        subject_key=subject_key([b.id for b in bindings]),
        accounts=accounts,
        confidence="high",
        score=0.95,
        evidence=[{"signal": "email", "level": "strong", "detail": "same email"}],
        stage="rules",
        rules_version=1,
        status="open",
        refreshed_at=func.now(),
    )
    db.add(row)
    await db.commit()
    return row.id


@pytest.mark.asyncio
async def test_linking_a_held_account_releases_it_onto_the_person(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _derived_workspace(client)
    dana = (await _binding(db_session, workspace, "u1")).peer_name
    [held] = _send(
        client, workspace, _record(2, DANA_LEE, "PR: fix the parser", "github")
    )

    response = client.post(
        f"/v3/workspaces/{workspace}/ingest/link",
        json={"peers": [dana, held["peer_id"]]},
    )

    assert response.status_code == 200, response.text
    assert response.json()["moved_records"] == 1
    row = await _record_row(db_session, held["record_id"])
    assert row.derivation in ("pending", "queued")
    message = await db_session.scalar(
        select(models.Message).where(models.Message.public_id == row.message_public_id)
    )
    assert message is not None and message.peer_name == dana
    binding = await _binding(db_session, workspace, "g1")
    assert (binding.peer_name, binding.held_at) == (dana, None)
    assert dana in await _members(db_session, workspace, held["session_id"])


@pytest.mark.asyncio
async def test_accepting_keeps_the_established_person(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _derived_workspace(client)
    [held] = _send(
        client, workspace, _record(2, DANA_LEE, "PR: fix the parser", "github")
    )
    dana = await _binding(db_session, workspace, "u1")
    suggestion = await _suggest(
        db_session, workspace, await _binding(db_session, workspace, "g1"), dana
    )

    response = client.post(
        f"/v3/workspaces/{workspace}/ingest/suggestions/{suggestion}/accept"
    )

    assert response.status_code == 200, response.text
    assert response.json()["link"]["peer_id"] == dana.peer_name
    row = await _record_row(db_session, held["record_id"])
    assert row.derivation in ("pending", "queued")


@pytest.mark.asyncio
async def test_the_organizer_may_not_accept_for_a_held_person_after_the_dry_run(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _derived_workspace(client)
    [held] = _send(
        client, workspace, _record(2, DANA_LEE, "PR: fix the parser", "github")
    )
    dana = await _binding(db_session, workspace, "u1")
    suggestion = await _suggest(
        db_session, workspace, await _binding(db_session, workspace, "g1"), dana
    )

    with pytest.raises(ConflictException):
        await accept_suggestion(
            db_session, workspace, suggestion, None, actor="organizer"
        )
    await db_session.rollback()

    status = await db_session.scalar(
        select(models.IngestSuggestion.status).where(
            models.IngestSuggestion.id == suggestion
        )
    )
    assert status == "open"
    assert (await _record_row(db_session, held["record_id"])).derivation == "held"


@pytest.mark.asyncio
async def test_the_organizer_may_not_accept_for_established_people_after_the_dry_run(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    _send(
        client,
        workspace,
        _record(1, DANA, "Morning!"),
        _record(2, DANA_LEE, "PR: fix the parser", "github"),
        derive="now",
    )
    suggestion = await _suggest(
        db_session,
        workspace,
        await _binding(db_session, workspace, "u1"),
        await _binding(db_session, workspace, "g1"),
    )

    with pytest.raises(ConflictException):
        await accept_suggestion(
            db_session, workspace, suggestion, None, actor="organizer"
        )
    await db_session.rollback()
    status = await db_session.scalar(
        select(models.IngestSuggestion.status).where(
            models.IngestSuggestion.id == suggestion
        )
    )
    assert status == "open"


@pytest.mark.asyncio
async def test_two_held_accounts_linked_stay_held(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _derived_workspace(client)
    sam, sam_gh = _send(
        client,
        workspace,
        _record(2, SAM, "Hi"),
        _record(3, {"id": "g2", "name": "sam"}, "PR: docs", "github"),
    )

    response = client.post(
        f"/v3/workspaces/{workspace}/ingest/link",
        json={"peers": [sam["peer_id"], sam_gh["peer_id"]]},
    )

    assert response.status_code == 200, response.text
    for record in (sam, sam_gh):
        assert (await _record_row(db_session, record["record_id"])).derivation == "held"


def _suggestions(client: TestClient, workspace: str, **params: str) -> list[Any]:
    response = client.get(
        f"/v3/workspaces/{workspace}/ingest/suggestions", params=params
    )
    assert response.status_code == 200, response.text
    return response.json()["items"]


@pytest.mark.asyncio
async def test_the_organizer_reads_held_records(client: TestClient) -> None:
    workspace = _derived_workspace(client, apply=False)
    _send(client, workspace, _record(2, DANA_LEE, "PR: fix the parser", "github"))

    await refresh_suggestions(workspace)

    [found] = _suggestions(client, workspace, kind="same_peer")
    assert {a["id"] for a in found["accounts"]} == {"u1", "g1"}
    assert (found["confidence"], found["status"]) == ("high", "open")


@pytest.mark.asyncio
async def test_a_held_account_matching_someone_waits_for_a_person(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _derived_workspace(client, hold_minutes=0)
    [held] = _send(
        client, workspace, _record(2, DANA_LEE, "PR: fix the parser", "github")
    )

    await refresh_suggestions(workspace)

    # After the dry run the organizer links no one: the match is a suggestion,
    # and the account waits for a person past its window.
    assert (await _record_row(db_session, held["record_id"])).derivation == "held"
    [found] = _suggestions(client, workspace, kind="same_peer")
    assert {a["id"] for a in found["accounts"]} == {"u1", "g1"}
    assert (found["confidence"], found["status"]) == ("high", "open")
    assert _suggestions(client, workspace, status="applied") == []


IMPOSTOR = {"id": "u9", "name": "Dana", "email": "dana@team.example"}
RILEY_GH = {"id": "g3", "name": "Riley", "email": "riley@team.example"}
RILEY_LINEAR = {"id": "l3", "name": "Riley", "email": "riley@team.example"}


@pytest.mark.asyncio
async def test_an_account_new_to_a_source_past_its_dry_run_is_never_linked_by_the_organizer(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client, hold_minutes=0)
    # Discord's dry run ends with Dana's batch; GitHub's is still on.
    _send(client, workspace, _record(1, DANA, "Morning!"), derive="now")
    _send(client, workspace, _record(2, RILEY_GH, "PR: docs", "github"))
    [impostor] = _send(client, workspace, _record(3, IMPOSTOR, "Hi, it's Dana"))

    await refresh_suggestions(workspace)

    assert (await _record_row(db_session, impostor["record_id"])).derivation == "held"
    named = [
        s
        for s in _suggestions(client, workspace, kind="same_peer", status="all")
        if "u9" in {a["id"] for a in s["accounts"]}
    ]
    assert named and all(s["status"] == "open" for s in named)
    impostor_binding = await _binding(db_session, workspace, "u9")
    dana_binding = await _binding(db_session, workspace, "u1")
    assert impostor_binding.peer_name != dana_binding.peer_name


@pytest.mark.asyncio
async def test_the_organizer_links_accounts_whose_sources_are_all_in_their_dry_run(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    # Discord's dry run ends; GitHub's and Linear's are still on.
    _send(client, workspace, _record(1, DANA, "Morning!"), derive="now")
    _send(
        client,
        workspace,
        _record(2, RILEY_GH, "PR: docs", "github"),
        _record(3, RILEY_LINEAR, "Filed the docs issue", "linear"),
    )

    await refresh_suggestions(workspace)

    [applied] = _suggestions(client, workspace, status="applied")
    assert {a["id"] for a in applied["accounts"]} == {"g3", "l3"}
    gh = await _binding(db_session, workspace, "g3")
    linear = await _binding(db_session, workspace, "l3")
    assert gh.peer_name == linear.peer_name


@pytest.mark.asyncio
async def test_a_held_account_with_no_match_is_released_after_the_window(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _derived_workspace(client, hold_minutes=0)
    [held] = _send(client, workspace, _record(2, SAM, "First post."))

    await refresh_suggestions(workspace)

    assert (await _record_row(db_session, held["record_id"])).derivation in (
        "pending",
        "queued",
    )
    [released] = [d for d in _decisions(client, workspace) if d["action"] == "released"]
    assert (released["actor"], released["peer_id"]) == ("organizer", held["peer_id"])


@pytest.mark.asyncio
async def test_a_held_account_is_released_when_no_record_text_is_read(
    client: TestClient, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.crud import ingest_suggestions

    # However large the workspace, it is organized: a record past the text
    # budget is still read, without its words, and holds are still settled.
    monkeypatch.setattr(ingest_suggestions, "MAX_POST_TEXT_CHARS", 0)
    workspace = _derived_workspace(client, hold_minutes=0)
    [held] = _send(client, workspace, _record(2, SAM, "First post."))

    await refresh_suggestions(workspace)

    assert (await _record_row(db_session, held["record_id"])).derivation in (
        "pending",
        "queued",
    )


async def _hold_due(db: AsyncSession, workspace: str) -> datetime.datetime | None:
    db.expire_all()
    return await db.scalar(
        select(models.Workspace.organize_hold_due_at).where(
            models.Workspace.name == workspace
        )
    )


@pytest.mark.asyncio
async def test_a_held_account_waits_out_the_window(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _derived_workspace(client)
    [held] = _send(client, workspace, _record(2, SAM, "First post."))

    await refresh_suggestions(workspace)

    assert (await _record_row(db_session, held["record_id"])).derivation == "held"
    held_at = (await _binding(db_session, workspace, "u2")).held_at
    due = await _hold_due(db_session, workspace)
    assert held_at is not None and due is not None
    assert abs((due - held_at) - datetime.timedelta(minutes=60)) < datetime.timedelta(
        seconds=5
    )


@pytest.mark.asyncio
async def test_the_hold_window_is_judged_by_the_database_clock(
    client: TestClient, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A deriver host whose clock runs a day ahead doesn't end a window early."""
    import types

    from src.organizer import run

    workspace = _derived_workspace(client)
    [held] = _send(client, workspace, _record(2, SAM, "First post."))
    ahead = datetime.datetime.now(datetime.UTC) + datetime.timedelta(days=1)

    class _Ahead(datetime.datetime):
        @classmethod
        def now(cls, tz: datetime.tzinfo | None = None) -> "_Ahead":
            return cls.fromtimestamp(ahead.timestamp(), tz)

    monkeypatch.setattr(
        run,
        "datetime",
        types.SimpleNamespace(
            datetime=_Ahead, timedelta=datetime.timedelta, UTC=datetime.UTC
        ),
    )

    await refresh_suggestions(workspace)

    assert (await _record_row(db_session, held["record_id"])).derivation == "held"


def test_a_hold_window_is_elapsed_time_across_a_clock_change() -> None:
    """The database may hand back times in a zone that changes its clocks: a
    window is elapsed time, compared in UTC, never wall-clock time."""
    from zoneinfo import ZoneInfo

    from src.organizer.run import hold_ends

    new_york = ZoneInfo("America/New_York")
    hour = datetime.timedelta(minutes=60)
    # Clocks spring forward at 02:00 on 2026-03-08: 01:50 EST is 06:50 UTC, so
    # at 03:10 EDT only 20 minutes have passed.
    spring = hold_ends(datetime.datetime(2026, 3, 8, 1, 50, tzinfo=new_york), hour)
    assert spring.tzinfo is datetime.UTC
    assert spring == datetime.datetime(2026, 3, 8, 7, 50, tzinfo=datetime.UTC)
    assert spring > datetime.datetime(2026, 3, 8, 3, 10, tzinfo=new_york)
    # Clocks fall back at 02:00 EDT on 2026-11-01: the first 01:30 is EDT.
    fall = hold_ends(datetime.datetime(2026, 11, 1, 1, 30, tzinfo=new_york), hour)
    assert fall == datetime.datetime(2026, 11, 1, 6, 30, tzinfo=datetime.UTC)


@pytest.mark.asyncio
async def test_a_failed_model_call_releases_no_one(
    client: TestClient, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.config import settings

    monkeypatch.setattr(settings.ORGANIZER, "MODEL_ENABLED", True)
    workspace = _derived_workspace(client, hold_minutes=0)
    [held] = _send(client, workspace, _record(2, SAM, "First post."))

    with (
        patch("src.organizer.run.model_reachable", return_value=True),
        patch("src.organizer.roster.propose", AsyncMock(return_value=None)),
    ):
        await refresh_suggestions(workspace)

    assert (await _record_row(db_session, held["record_id"])).derivation == "held"


@pytest.mark.asyncio
async def test_an_oversized_roster_group_doesnt_keep_anyone_held(
    client: TestClient, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.config import settings
    from src.llm.types import HonchoLLMCallResponse
    from src.organizer import roster
    from src.organizer.roster import Group, Groups

    monkeypatch.setattr(settings.ORGANIZER, "MODEL_ENABLED", True)
    workspace = _derived_workspace(client, hold_minutes=0)
    [held] = _send(client, workspace, _record(2, SAM, "First post."))
    # The model answers every refresh with one group too large to be a person.
    oversized = HonchoLLMCallResponse(
        content=Groups(
            groups=[Group(ids=list(range(1, roster.MAX_GROUP + 2)), reason="everyone")]
        ),
        input_tokens=100,
        output_tokens=10,
        finish_reasons=["stop"],
    )

    with (
        patch("src.organizer.run.model_reachable", return_value=True),
        patch(
            "src.organizer.roster.honcho_llm_call",
            AsyncMock(return_value=oversized),
        ),
    ):
        await refresh_suggestions(workspace)

    # The group is dropped, the pass still ran, and Sam, whom nothing names, is
    # released once the window has passed.
    assert (await _record_row(db_session, held["record_id"])).derivation in (
        "pending",
        "queued",
    )


@pytest.mark.asyncio
async def test_an_uncertain_match_stays_held(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _derived_workspace(client, hold_minutes=0)
    # One specific name in common, and nothing else, needs a closer look: `low`.
    _send(client, workspace, _record(2, {**DANA, "name": "Dana Kowalski"}, "Back."))
    [held] = _send(
        client,
        workspace,
        _record(3, {"id": "g3", "name": "Dana Kowalski"}, "PR: docs", "github"),
    )

    await refresh_suggestions(workspace)

    [low] = _suggestions(client, workspace, kind="same_peer")
    assert low["confidence"] == "low"
    assert (await _record_row(db_session, held["record_id"])).derivation == "held"


@pytest.mark.asyncio
async def test_apply_off_leaves_a_held_link_for_a_person(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _derived_workspace(client, apply=False, hold_minutes=0)
    [held] = _send(
        client, workspace, _record(2, DANA_LEE, "PR: fix the parser", "github")
    )

    await refresh_suggestions(workspace)

    [found] = _suggestions(client, workspace, kind="same_peer")
    assert (found["confidence"], found["status"]) == ("high", "open")
    assert (await _record_row(db_session, held["record_id"])).derivation == "held"


@pytest.mark.asyncio
async def test_status_counts_held_records_and_people(client: TestClient) -> None:
    workspace = _derived_workspace(client)
    [held] = _send(client, workspace, _record(2, SAM, "First post here."))

    status = client.get(f"/v3/workspaces/{workspace}/ingest/status")
    assert status.status_code == 200, status.text
    body = status.json()
    assert (body["records"]["held"], body["records"]["discarded"]) == (1, 0)
    assert body["held_tokens"] > 0
    assert body["peers_held"] == 1
    peers = client.get(f"/v3/workspaces/{workspace}/ingest/peers")
    assert peers.status_code == 200, peers.text
    held_by = {p["peer_id"]: p["held"] for p in peers.json()["items"]}
    assert held_by[held["peer_id"]] == 1
    assert sum(held_by.values()) == 1


# --- Final review fixes ----------------------------------------------------


@pytest.mark.asyncio
async def test_a_held_record_sent_later_is_released_deferred(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _derived_workspace(client)
    [held] = _send(client, workspace, _record(2, SAM, "First post."), derive="later")
    assert held["derivation"] == "held"

    assert _release(client, workspace, held["peer_id"]).status_code == 200

    row = await _record_row(db_session, held["record_id"])
    assert (row.derivation, row.held_message) == ("deferred", None)
    assert row.message_public_id is not None


@pytest.mark.asyncio
async def test_settle_releases_only_accounts_the_refresh_assessed(
    client: TestClient, db_session: AsyncSession
) -> None:
    from src.organizer.run import settle_held

    workspace = _derived_workspace(client, hold_minutes=0)
    [held] = _send(client, workspace, _record(2, SAM, "First post."))
    sam = await _binding(db_session, workspace, "u2")
    configuration = {"organizer": {"hold_minutes": 0}}

    unseen = await settle_held(workspace, configuration, assessed=True, accounts=set())
    assert unseen == 0
    assert (await _record_row(db_session, held["record_id"])).derivation == "held"

    seen = await settle_held(workspace, configuration, assessed=True, accounts={sam.id})
    assert seen == 1
    assert (await _record_row(db_session, held["record_id"])).derivation in (
        "pending",
        "queued",
    )


@pytest.mark.asyncio
async def test_a_retried_first_batch_still_holds_no_one(
    client: TestClient, db_session: AsyncSession
) -> None:
    from src import schemas
    from src.crud import ingest as ingest_crud
    from src.crud.ingest_dry_run import end_dry_run

    workspace = _workspace(client)
    # The first attempt ended the dry run in its own transaction, then failed;
    # the request began during the dry run, and its retry says so.
    await end_dry_run(db_session, workspace)
    batch = schemas.IngestBatch.model_validate(
        {"derive": "now", "records": [_record(1, SAM, "Hello")]}
    )

    retried = await ingest_crud.ingest_batch(
        db_session, workspace, batch, began_in_dry_run=frozenset({("discord", "acme")})
    )

    [result] = retried.results
    assert result.derivation == "pending"


@pytest.mark.asyncio
async def test_release_writes_records_in_time_order_across_offsets(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _derived_workspace(client)
    later = {**_record(2, SAM, "Second"), "created_at": "2026-12-04T09:00:00+00:00"}
    earlier = {**_record(3, SAM, "First"), "created_at": "2026-12-04T10:00:00+02:00"}
    [held, _] = _send(client, workspace, later, earlier)

    assert _release(client, workspace, held["peer_id"]).status_code == 200

    rows = await db_session.execute(
        select(models.Message.content)
        .where(
            models.Message.workspace_name == workspace,
            models.Message.peer_name == held["peer_id"],
        )
        .order_by(models.Message.seq_in_session)
    )
    assert [content for (content,) in rows.tuples()] == ["First", "Second"]


@pytest.mark.asyncio
async def test_a_held_record_edit_and_resend_name_its_person(
    client: TestClient,
) -> None:
    workspace = _derived_workspace(client)
    [held] = _send(client, workspace, _record(2, SAM, "Frist post."))

    [resent] = _send(client, workspace, _record(2, SAM, "Frist post."))
    edit = {**_record(2, SAM, "First post."), "revised_at": "2026-12-04T11:00:00Z"}
    [edited] = _send(client, workspace, edit)

    assert resent["outcome"] == "duplicate"
    assert resent["peer_id"] == held["peer_id"]
    assert edited["outcome"] == "updated"
    assert edited["peer_id"] == held["peer_id"]


@pytest.mark.asyncio
async def test_the_peers_list_can_show_only_the_held_ones(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _derived_workspace(client)
    held, _ = _send(
        client,
        workspace,
        _record(2, SAM, "First post here."),
        _record(3, DANA, "Welcome, Sam."),
    )
    url = f"/v3/workspaces/{workspace}/ingest/peers"

    everyone = client.get(url).json()["items"]
    assert len(everyone) == 2
    response = client.get(url, params={"held": "true"})

    assert response.status_code == 200, response.text
    [sam] = response.json()["items"]
    assert (sam["peer_id"], sam["held"]) == (held["peer_id"], 1)
    binding = await _binding(db_session, workspace, "u2")
    assert binding.held_at is not None
    assert datetime.datetime.fromisoformat(sam["held_since"]) == binding.held_at
    dana = next(p for p in everyone if p["peer_id"] != held["peer_id"])
    assert dana["held_since"] is None


@pytest.mark.asyncio
async def test_a_suggestion_already_linked_keeps_no_one_held(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _derived_workspace(client, hold_minutes=0, apply=False)
    sam, sam_gh = _send(
        client,
        workspace,
        _record(2, {**SAM, "email": "sam@team.example"}, "Hi"),
        _record(
            3,
            {"id": "g2", "name": "Sam", "email": "sam@team.example"},
            "PR: docs",
            "github",
        ),
    )
    await refresh_suggestions(workspace)
    # The open suggestion names them both, so they wait for a person.
    [open_] = _suggestions(client, workspace, kind="same_peer")
    assert open_["status"] == "open"
    assert (await _record_row(db_session, sam["record_id"])).derivation == "held"

    linked = client.post(
        f"/v3/workspaces/{workspace}/ingest/link",
        json={"peers": [sam["peer_id"], sam_gh["peer_id"]]},
    )
    assert linked.status_code == 200, linked.text
    await refresh_suggestions(workspace)

    # Linked, the suggestion has nothing left to decide: the window decides.
    for record in (sam, sam_gh):
        assert (await _record_row(db_session, record["record_id"])).derivation in (
            "pending",
            "queued",
        )


async def _dry_run(db: AsyncSession, workspace: str) -> bool:
    """Whether Discord, the source these tests send, is still in its dry run."""
    from src.crud.ingest_dry_run import read_dry_run

    db.expire_all()
    state = await read_dry_run(db, workspace)
    assert state is not None
    return state.on("discord", "acme")


@pytest.mark.asyncio
async def test_the_retry_of_a_failed_batch_that_ended_the_dry_run_holds_no_one(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    _send(client, workspace, _record(1, DANA, "Morning!"), derive="later")
    batch = [_record(2, SAM, "First post here.")]

    # The write fails after the dry run was ended in a transaction of its own.
    with (
        patch(
            "src.crud.ingest.insert_messages_locked",
            AsyncMock(side_effect=RuntimeError("write failed")),
        ),
        pytest.raises(RuntimeError),
    ):
        _send(client, workspace, *batch, derive="now")
    # The request's session here is the test's: roll it back, as a request's
    # own session is after an error.
    await db_session.rollback()
    assert not await _dry_run(db_session, workspace)

    # The client's retry is still the batch that ended it: the initial import.
    [sam] = _send(client, workspace, *batch, derive="now")
    assert sam["derivation"] in ("pending", "queued")
    # Any other batch comes after the dry run.
    [riley] = _send(client, workspace, _record(3, RILEY, "Hello!"), derive="now")
    assert riley["derivation"] == "held"
