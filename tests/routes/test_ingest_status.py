"""Reviewing an import before deriving it: the ingest status, peers and sessions."""

from typing import Any

import pytest
from fastapi.testclient import TestClient
from nanoid import generate as generate_nanoid
from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.config import settings


def _workspace(client: TestClient, *, auto: bool = True) -> str:
    name = f"ws-{generate_nanoid(size=10).replace('_', 'a')}"
    response = client.post("/v3/workspaces", json={"id": name, "auto": auto})
    assert response.status_code in (200, 201), response.text
    return name


def _record(
    n: int, author: dict[str, Any], channel: str, **extra: Any
) -> dict[str, Any]:
    return {
        "source": "discord",
        "source_instance": "guild1",
        "source_id": f"msg-{n}",
        "created_at": f"2026-11-04T10:{n:02d}:00Z",
        "container": {"id": channel, "name": f"#{channel}"},
        "author": author,
        "content": f"message {n}",
        **extra,
    }


JESS = {"id": "u1", "name": "Jessica"}
MAYA = {"id": "u2", "name": "Maya"}
SENTRY = {"id": "u9", "name": "Sentry", "bot": True}


def _import(client: TestClient, workspace: str) -> None:
    """Jessica writes 3, Maya 2, Sentry 1; #dev holds 4, #random 2. Deferred."""
    records = [
        _record(1, JESS, "dev"),
        _record(2, JESS, "dev"),
        _record(3, MAYA, "dev", participants=[JESS]),
        _record(4, SENTRY, "dev"),
        _record(5, JESS, "random"),
        _record(6, MAYA, "random"),
    ]
    response = client.post(
        f"/v3/workspaces/{workspace}/ingest",
        json={"derive": "later", "records": records},
    )
    assert response.status_code == 200, response.text


def _peers(client: TestClient, workspace: str, **params: Any) -> dict[str, Any]:
    response = client.get(f"/v3/workspaces/{workspace}/ingest/peers", params=params)
    assert response.status_code == 200, response.text
    return response.json()


def _sessions(client: TestClient, workspace: str) -> list[dict[str, Any]]:
    response = client.get(f"/v3/workspaces/{workspace}/ingest/sessions")
    assert response.status_code == 200, response.text
    return response.json()["items"]


def _status(client: TestClient, workspace: str) -> dict[str, Any]:
    response = client.get(f"/v3/workspaces/{workspace}/ingest/status")
    assert response.status_code == 200, response.text
    return response.json()


def test_status_counts_an_import_waiting_to_be_derived(client: TestClient) -> None:
    workspace = _workspace(client)
    _import(client, workspace)

    status = _status(client, workspace)

    assert status["records"] == {
        "deferred": 6,
        "pending": 0,
        "queued": 0,
        "derived": 0,
        "failed": 0,
        "deleted": 0,
        "held": 0,
        "discarded": 0,
    }
    assert status["deferred_tokens"] > 0
    assert (status["peers"], status["peers_not_modeled"]) == (3, 1)
    assert (status["sessions"], status["sessions_not_modeled"]) == (2, 0)


async def _receipts(db: AsyncSession, workspace: str) -> dict[str, str]:
    """Each session's receipt id, by session name."""
    rows = await db.execute(
        select(models.IngestRecord.session_name, models.IngestRecord.receipt_id)
        .where(models.IngestRecord.workspace_name == workspace)
        .distinct()
    )
    found: dict[str | None, str | None] = {
        session: receipt for session, receipt in rows.tuples()
    }
    assert all(found.values()), found
    return {k: v for k, v in found.items() if k is not None and v is not None}


async def _settle(db: AsyncSession, receipt_id: str, *statuses: str) -> None:
    """Set the receipt's entries, in id order, to `statuses`; the rest applied."""
    entry = models.WriteReceiptEntry
    ids = list(
        await db.scalars(
            select(entry.id).where(entry.receipt_id == receipt_id).order_by(entry.id)
        )
    )
    assert ids, receipt_id
    for n, entry_id in enumerate(ids):
        await db.execute(
            update(entry)
            .where(entry.id == entry_id)
            .values(status=statuses[n] if n < len(statuses) else "applied")
        )
    await db.commit()


@pytest.mark.asyncio
async def test_status_tells_derived_and_failed_records_from_queued_ones(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    _import(client, workspace)
    derived = client.post(f"/v3/workspaces/{workspace}/ingest/derive", json={})
    assert derived.status_code == 200, derived.text

    def records() -> tuple[int, int, int]:
        r = _status(client, workspace)["records"]
        return r["queued"], r["derived"], r["failed"]

    # Released and queued: every record's work is still in flight.
    assert records() == (6, 0, 0)

    receipts = await _receipts(db_session, workspace)
    sessions = {
        s["display_name"]: s["session_id"] for s in _sessions(client, workspace)
    }
    dev, random = receipts[sessions["#dev"]], receipts[sessions["#random"]]

    await _settle(db_session, dev)
    assert records() == (2, 4, 0)

    # One part of #random's work is still running: in flight, not failed yet.
    await _settle(db_session, random, "failed", "pending")
    assert records() == (2, 4, 0)
    await _settle(db_session, random, "failed")
    assert records() == (0, 4, 2)

    # Retention deleted #dev's receipt: its records were derived long ago.
    await db_session.execute(
        delete(models.WriteReceipt).where(models.WriteReceipt.id == dev)
    )
    await db_session.commit()
    assert records() == (0, 4, 2)


def test_people_list_each_peer_with_its_accounts_most_records_first(
    client: TestClient,
) -> None:
    workspace = _workspace(client)
    _import(client, workspace)

    peers = _peers(client, workspace)["items"]

    assert [(p["display_name"], p["messages"], p["modeled"]) for p in peers] == [
        ("Jessica", 3, True),
        ("Maya", 2, True),
        ("Sentry", 1, False),
    ]
    assert peers[0]["accounts"] == [
        {
            "source": "discord",
            "source_instance": "guild1",
            "id": "u1",
            "display_name": "Jessica",
        }
    ]
    assert peers[0]["peer_id"] != "Jessica"


def test_people_count_and_rank_by_the_records_in_a_window(client: TestClient) -> None:
    workspace = _workspace(client)
    _import(client, workspace)

    since = _peers(client, workspace, since="2026-11-04T10:03:00Z")["items"]
    until = _peers(client, workspace, until="2026-11-04T10:03:00Z")["items"]
    both = _peers(
        client, workspace, since="2026-11-04T10:02:00Z", until="2026-11-04T10:05:00Z"
    )["items"]

    # Maya wrote 3 and 6, Jessica 5 and Sentry 4 from 10:03 on.
    assert since[0]["display_name"] == "Maya"
    assert {p["display_name"]: p["messages"] for p in since} == {
        "Maya": 2,
        "Jessica": 1,
        "Sentry": 1,
    }
    # Before 10:03 only Jessica wrote; the others stay listed, with none.
    assert [(p["display_name"], p["messages"]) for p in until][0] == ("Jessica", 2)
    assert {p["display_name"]: p["messages"] for p in until} == {
        "Jessica": 2,
        "Maya": 0,
        "Sentry": 0,
    }
    # since is inclusive, until exclusive: records 2, 3 and 4.
    assert {p["display_name"]: p["messages"] for p in both} == {
        "Jessica": 1,
        "Maya": 1,
        "Sentry": 1,
    }


def test_a_people_window_without_an_offset_is_utc(client: TestClient) -> None:
    workspace = _workspace(client)
    _import(client, workspace)

    naive = _peers(client, workspace, since="2026-11-04T10:03:00")["items"]
    utc = _peers(client, workspace, since="2026-11-04T10:03:00Z")["items"]

    assert [(p["peer_id"], p["messages"]) for p in naive] == [
        (p["peer_id"], p["messages"]) for p in utc
    ]


def test_a_people_window_that_ends_before_it_starts_is_refused(
    client: TestClient,
) -> None:
    workspace = _workspace(client)

    response = client.get(
        f"/v3/workspaces/{workspace}/ingest/peers",
        params={"since": "2026-11-04T10:03:00Z", "until": "2026-11-04T10:03:00Z"},
    )

    assert response.status_code == 422, response.text


def test_people_page_in_both_pagination_modes(client: TestClient) -> None:
    workspace = _workspace(client)
    _import(client, workspace)

    offset = [p["display_name"] for p in _peers(client, workspace, size=2)["items"]]
    offset += [
        p["display_name"] for p in _peers(client, workspace, size=2, page=2)["items"]
    ]
    first = _peers(client, workspace, size=2, cursor="")
    cursor = [p["display_name"] for p in first["items"]]
    cursor += [
        p["display_name"]
        for p in _peers(client, workspace, size=2, cursor=first["next_page"])["items"]
    ]

    assert offset == cursor == ["Jessica", "Maya", "Sentry"]


def test_sessions_list_each_container_most_records_first(client: TestClient) -> None:
    workspace = _workspace(client)
    _import(client, workspace)

    sessions = _sessions(client, workspace)

    assert [(s["display_name"], s["messages"], s["modeled"]) for s in sessions] == [
        ("#dev", 4, True),
        ("#random", 2, True),
    ]
    assert {(s["source"], s["source_instance"]) for s in sessions} == {
        ("discord", "guild1")
    }


def test_status_shows_edits_made_before_release(client: TestClient) -> None:
    workspace = _workspace(client)
    _import(client, workspace)
    peers = {
        p["display_name"]: p["peer_id"] for p in _peers(client, workspace)["items"]
    }
    sessions = {
        s["display_name"]: s["session_id"] for s in _sessions(client, workspace)
    }

    assert (
        client.put(
            f"/v3/workspaces/{workspace}/peers/{peers['Maya']}",
            json={"configuration": {"observe_me": False}},
        ).status_code
        == 200
    )
    assert (
        client.put(
            f"/v3/workspaces/{workspace}/sessions/{sessions['#random']}",
            json={"configuration": {"reasoning": {"enabled": False}}},
        ).status_code
        == 200
    )

    status = _status(client, workspace)
    assert (status["peers_not_modeled"], status["sessions_not_modeled"]) == (2, 1)
    modeled = {
        p["display_name"]: p["modeled"] for p in _peers(client, workspace)["items"]
    }
    assert modeled == {"Jessica": True, "Maya": False, "Sentry": False}


def test_a_workspace_without_reasoning_models_no_session(client: TestClient) -> None:
    workspace = _workspace(client)
    _import(client, workspace)
    assert (
        client.put(
            f"/v3/workspaces/{workspace}",
            json={"configuration": {"reasoning": {"enabled": False}}},
        ).status_code
        == 200
    )

    assert {s["modeled"] for s in _sessions(client, workspace)} == {False}


@pytest.mark.asyncio
async def test_edits_before_release_change_what_is_derived(
    client: TestClient, db_session: AsyncSession
) -> None:
    """An excluded person is observed by no one; an excluded channel gets summaries only."""
    workspace = _workspace(client)
    _import(client, workspace)
    peers = {
        p["display_name"]: p["peer_id"] for p in _peers(client, workspace)["items"]
    }
    sessions = {
        s["display_name"]: s["session_id"] for s in _sessions(client, workspace)
    }
    client.put(
        f"/v3/workspaces/{workspace}/peers/{peers['Maya']}",
        json={"configuration": {"observe_me": False}},
    )
    client.put(
        f"/v3/workspaces/{workspace}/sessions/{sessions['#random']}",
        json={"configuration": {"reasoning": {"enabled": False}}},
    )

    released = client.post(f"/v3/workspaces/{workspace}/ingest/derive").json()
    assert released == {"pending": 6, "remaining": 0}

    rows = (
        await db_session.execute(
            select(models.QueueItem.session_id, models.QueueItem.payload).where(
                models.QueueItem.workspace_name == workspace,
                models.QueueItem.task_type == "representation",
            )
        )
    ).all()
    observed = {payload["observed"] for _, payload in rows}
    session_ids = await db_session.scalars(
        select(models.Session.id).where(
            models.Session.workspace_name == workspace,
            models.Session.name == sessions["#random"],
        )
    )
    random_id = session_ids.one()

    assert observed == {peers["Jessica"]}
    assert random_id not in {session_id for session_id, _ in rows}
    assert _status(client, workspace)["records"]["deferred"] == 0


def test_status_needs_an_auto_workspace(client: TestClient) -> None:
    regular = _workspace(client, auto=False)
    for path in ("status", "peers", "sessions"):
        assert client.get(f"/v3/workspaces/{regular}/ingest/{path}").status_code == 409
        assert client.get(f"/v3/workspaces/missing-ws/ingest/{path}").status_code == 404


def test_an_empty_auto_workspace_has_an_empty_status(client: TestClient) -> None:
    workspace = _workspace(client)

    assert _status(client, workspace) == {
        "records": {
            "deferred": 0,
            "pending": 0,
            "queued": 0,
            "derived": 0,
            "failed": 0,
            "deleted": 0,
            "held": 0,
            "discarded": 0,
        },
        "deferred_tokens": 0,
        "held_tokens": 0,
        "peers": 0,
        "peers_not_modeled": 0,
        "peers_held": 0,
        "sessions": 0,
        "sessions_not_modeled": 0,
        "sessions_being_deleted": 0,
        "suggestions": {
            "rules": {"high": 0, "low": 0},
            "model": {"high": 0, "low": 0},
            "bots": {"high": 0, "low": 0},
            "noisy_sessions": {"high": 0, "low": 0},
            "refreshing": False,
        },
        "sources": [],
        "dry_runs": [],
    }
    assert _peers(client, workspace)["items"] == []


def test_records_with_explicit_targets_are_reviewed_too(client: TestClient) -> None:
    workspace = _workspace(client)
    response = client.post(
        f"/v3/workspaces/{workspace}/ingest",
        json={
            "derive": "later",
            "records": [
                _record(1, JESS, "dev", peer_id="alice", session_id="planning"),
                _record(2, JESS, "dev", peer_id="alice", session_id="planning"),
            ],
        },
    )
    assert response.status_code == 200, response.text

    peers = {p["peer_id"]: p for p in _peers(client, workspace)["items"]}
    sessions = {s["session_id"]: s for s in _sessions(client, workspace)}

    assert peers["alice"]["messages"] == 2
    assert peers["alice"]["accounts"] == []
    assert sessions["planning"]["messages"] == 2
    assert (
        sessions["planning"]["source"],
        sessions["planning"]["source_instance"],
    ) == (
        "discord",
        "guild1",
    )


def test_a_person_without_accounts_stays_listed_outside_a_window(
    client: TestClient,
) -> None:
    workspace = _workspace(client)
    response = client.post(
        f"/v3/workspaces/{workspace}/ingest",
        json={
            "derive": "later",
            "records": [
                _record(1, JESS, "dev", peer_id="alice", session_id="planning"),
                _record(5, MAYA, "dev"),
            ],
        },
    )
    assert response.status_code == 200, response.text

    peers = _peers(client, workspace, since="2026-11-04T10:03:00Z")["items"]

    assert {p["peer_id"]: p["messages"] for p in peers}["alice"] == 0
    assert len(peers) == 2


@pytest.mark.asyncio
async def test_an_untrusted_binding_lends_no_accounts(
    client: TestClient, db_session: AsyncSession
) -> None:
    """A binding pointing at a peer it didn't create, unconfirmed, is stale."""
    workspace = _workspace(client)
    _import(client, workspace)
    assert client.post(
        f"/v3/workspaces/{workspace}/peers", json={"id": "someone-else"}
    ).status_code in (200, 201)
    await db_session.execute(
        update(models.IngestPeerBinding)
        .where(
            models.IngestPeerBinding.workspace_name == workspace,
            models.IngestPeerBinding.key_value == "u2",
        )
        .values(peer_name="someone-else")
    )
    await db_session.commit()

    peers = {p["peer_id"]: p for p in _peers(client, workspace)["items"]}

    assert "someone-else" not in peers
    # Maya's records still count under the peer that wrote them.
    maya = next(p for p in peers.values() if p["messages"] == 2)
    assert maya["accounts"] == []


@pytest.mark.asyncio
async def test_modeled_follows_how_the_deriver_resolves_reasoning(
    client: TestClient, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = _workspace(client)
    _import(client, workspace)
    sessions = {
        s["display_name"]: s["session_id"] for s in _sessions(client, workspace)
    }
    # The legacy key, still honored by the deriver's configuration resolver.
    await db_session.execute(
        update(models.Session)
        .where(
            models.Session.workspace_name == workspace,
            models.Session.name == sessions["#random"],
        )
        .values(configuration={"deriver": {"enabled": False}})
    )
    await db_session.commit()

    modeled = {s["display_name"]: s["modeled"] for s in _sessions(client, workspace)}
    assert modeled == {"#dev": True, "#random": False}

    monkeypatch.setattr(settings.DERIVER, "ENABLED", False)
    assert {s["modeled"] for s in _sessions(client, workspace)} == {False}
    assert _status(client, workspace)["sessions_not_modeled"] == 2
