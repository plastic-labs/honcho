"""Linking imported accounts into one person: moved in the dry run, else applied on the next import."""

from typing import Any

import pytest
from fastapi.testclient import TestClient
from nanoid import generate as generate_nanoid
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src import crud, models
from src.crud.ingest_dry_run import end_dry_run

ALEX = {"id": "u1", "name": "Alex"}
ALEX_GITHUB = {"id": "g1", "name": "alexdev"}
SAM = {"id": "u2", "name": "Sam"}


def _workspace(client: TestClient, *, auto: bool = True) -> str:
    name = f"ws-{generate_nanoid(size=10).replace('_', 'a')}"
    response = client.post("/v3/workspaces", json={"id": name, "auto": auto})
    assert response.status_code in (200, 201), response.text
    return name


def _record(n: int, author: dict[str, Any], source: str = "discord") -> dict[str, Any]:
    return {
        "source": source,
        "source_instance": "acme",
        "source_id": f"{source}-{n}",
        "created_at": f"2026-11-04T10:{n:02d}:00Z",
        "container": {"id": f"{source}-chan", "name": f"{source} channel"},
        "author": author,
        "content": f"message {n}",
    }


RECORDS = [
    _record(1, ALEX),
    _record(2, SAM),
    _record(3, ALEX),
    _record(4, ALEX_GITHUB, "github"),
    _record(5, ALEX_GITHUB, "github"),
]


def _import(client: TestClient, workspace: str) -> dict[int, dict[str, Any]]:
    response = client.post(
        f"/v3/workspaces/{workspace}/ingest",
        json={"derive": "later", "records": RECORDS},
    )
    assert response.status_code == 200, response.text
    return {r["index"]: r for r in response.json()["records"]}


def _people(client: TestClient, workspace: str) -> dict[str, dict[str, Any]]:
    response = client.get(f"/v3/workspaces/{workspace}/ingest/people")
    assert response.status_code == 200, response.text
    return {p["display_name"]: p for p in response.json()["items"]}


def _link(client: TestClient, workspace: str, *peers: str):
    return client.post(
        f"/v3/workspaces/{workspace}/ingest/link", json={"peers": list(peers)}
    )


async def _reset(client: TestClient, db: AsyncSession, workspace: str) -> list[str]:
    """Reset, then run the deletions the deriver would run."""
    response = client.post(f"/v3/workspaces/{workspace}/ingest/reset")
    assert response.status_code == 202, response.text
    sessions: list[str] = response.json()["sessions"]
    for name in sessions:
        await crud.delete_session(db, workspace, name)
    await db.commit()
    return sessions


def _members(client: TestClient, workspace: str, session: str) -> set[str]:
    response = client.get(f"/v3/workspaces/{workspace}/sessions/{session}/peers")
    assert response.status_code == 200, response.text
    return {p["id"] for p in response.json()["items"]}


def _decisions(client: TestClient, workspace: str, **params: str) -> list[Any]:
    response = client.get(f"/v3/workspaces/{workspace}/ingest/decisions", params=params)
    assert response.status_code == 200, response.text
    return response.json()["items"]


def test_a_link_in_the_dry_run_moves_the_stored_records(client: TestClient) -> None:
    workspace = _workspace(client)
    first = _import(client, workspace)
    people = _people(client, workspace)
    alex, alexdev = people["Alex"]["peer_id"], people["alexdev"]["peer_id"]
    sam = people["Sam"]["peer_id"]
    github = first[3]["session_id"]
    assert _members(client, workspace, github) == {alexdev}

    linked = _link(client, workspace, alex, alexdev)

    assert linked.status_code == 200, linked.text
    assert linked.json()["merged"] == [alexdev]
    assert linked.json()["moved_records"] == 2
    assert linked.json()["sessions"] == [github]
    # The person's own account first: it names the person.
    assert [(a["source"], a["id"]) for a in linked.json()["accounts"]] == [
        ("discord", "u1"),
        ("github", "g1"),
    ]
    people = _people(client, workspace)
    assert "alexdev" not in people
    assert people["Alex"]["messages"] == 4
    assert len(people["Alex"]["accounts"]) == 2
    assert people["Sam"]["peer_id"] == sam  # Sam is untouched
    assert _members(client, workspace, github) == {alex}
    messages = client.post(
        f"/v3/workspaces/{workspace}/sessions/{github}/messages/list", json={}
    ).json()["items"]
    assert {m["peer_id"] for m in messages} == {alex}
    # The next import follows the link too.
    again = _import(client, workspace)
    assert {again[i]["outcome"] for i in range(5)} == {"duplicate"}
    [decision] = _decisions(client, workspace)
    assert (decision["action"], decision["actor"]) == ("linked", "person")
    assert (decision["peer_id"], decision["merged"]) == (alex, [alexdev])
    assert decision["moved_records"] == 2
    assert [(a["id"], a["peer_id"]) for a in decision["accounts"]] == [("g1", alexdev)]


def test_an_unlink_in_the_dry_run_moves_the_records_back(client: TestClient) -> None:
    workspace = _workspace(client)
    first = _import(client, workspace)
    people = _people(client, workspace)
    alex, alexdev = people["Alex"]["peer_id"], people["alexdev"]["peer_id"]
    discord, github = first[0]["session_id"], first[3]["session_id"]
    assert _link(client, workspace, alex, alexdev).status_code == 200

    unlinked = client.post(
        f"/v3/workspaces/{workspace}/ingest/unlink",
        json={
            "peer": alex,
            "account": {"source": "github", "source_instance": "acme", "id": "g1"},
        },
    )

    assert unlinked.status_code == 200, unlinked.text
    assert unlinked.json()["peer_id"] == alexdev
    assert unlinked.json()["moved_records"] == 2
    assert unlinked.json()["sessions"] == [github]
    people = _people(client, workspace)
    assert people["Alex"]["messages"] == 2
    assert people["alexdev"]["messages"] == 2
    # Alex has nothing left in the GitHub session, so leaves it.
    assert _members(client, workspace, github) == {alexdev}
    assert alex in _members(client, workspace, discord)
    unlink, link = _decisions(client, workspace)
    assert (unlink["action"], unlink["peer_id"], unlink["merged"]) == (
        "unlinked",
        alex,
        [alexdev],
    )
    assert link["action"] == "linked"
    assert [d["action"] for d in _decisions(client, workspace, peer_id=alexdev)] == [
        "unlinked",
        "linked",
    ]


def test_an_unlink_keeps_the_person_where_it_still_takes_part(
    client: TestClient,
) -> None:
    workspace = _workspace(client)
    records = [
        *RECORDS,
        # Alex takes part in a GitHub record Sam wrote.
        {**_record(6, SAM, "github"), "participants": [ALEX]},
    ]
    response = client.post(
        f"/v3/workspaces/{workspace}/ingest",
        json={"derive": "later", "records": records},
    )
    assert response.status_code == 200, response.text
    github = response.json()["records"][3]["session_id"]
    people = _people(client, workspace)
    alex, alexdev = people["Alex"]["peer_id"], people["alexdev"]["peer_id"]
    assert _link(client, workspace, alex, alexdev).status_code == 200

    unlinked = client.post(
        f"/v3/workspaces/{workspace}/ingest/unlink",
        json={
            "peer": alex,
            "account": {"source": "github", "source_instance": "acme", "id": "g1"},
        },
    )

    assert unlinked.status_code == 200, unlinked.text
    assert {alex, alexdev} <= _members(client, workspace, github)


@pytest.mark.asyncio
async def test_after_the_dry_run_reset_link_and_import_put_both_accounts_on_one_person(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    first = _import(client, workspace)
    people = _people(client, workspace)
    alex, alexdev = people["Alex"]["peer_id"], people["alexdev"]["peer_id"]
    await end_dry_run(db_session, workspace)

    # Already imported, and the dry run is over: nothing moves, so it's
    # refused until a reset.
    refused = _link(client, workspace, alex, alexdev)
    assert refused.status_code == 409, refused.text
    assert "reset" in refused.json()["detail"].lower()

    sessions = await _reset(client, db_session, workspace)
    assert len(sessions) == 2
    status = client.get(f"/v3/workspaces/{workspace}/ingest/status").json()
    assert status["sessions_being_deleted"] == 0
    linked = _link(client, workspace, alex, alexdev)
    assert linked.status_code == 200, linked.text
    assert linked.json()["merged"] == [alexdev]
    assert linked.json()["moved_records"] == 0

    again = _import(client, workspace)

    assert {again[i]["peer_id"] for i in (0, 2, 3, 4)} == {alex}
    assert again[1]["peer_id"] == first[1]["peer_id"]  # Sam is untouched
    people = _people(client, workspace)
    assert "alexdev" not in people
    assert people["Alex"]["messages"] == 4


@pytest.mark.asyncio
async def test_after_the_dry_run_unlink_waits_for_a_reset(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    _import(client, workspace)
    people = _people(client, workspace)
    alex, alexdev = people["Alex"]["peer_id"], people["alexdev"]["peer_id"]
    assert _link(client, workspace, alex, alexdev).status_code == 200
    await end_dry_run(db_session, workspace)
    account = {"source": "github", "source_instance": "acme", "id": "g1"}

    refused = client.post(
        f"/v3/workspaces/{workspace}/ingest/unlink",
        json={"peer": alex, "account": account},
    )
    assert refused.status_code == 409, refused.text

    await _reset(client, db_session, workspace)
    unlinked = client.post(
        f"/v3/workspaces/{workspace}/ingest/unlink",
        json={"peer": alex, "account": account},
    )
    assert unlinked.status_code == 200, unlinked.text
    assert unlinked.json()["peer_id"] == alexdev
    assert unlinked.json()["moved_records"] == 0

    again = _import(client, workspace)
    assert {again[i]["peer_id"] for i in (3, 4)} == {alexdev}
    assert {again[i]["peer_id"] for i in (0, 2)} == {alex}


def test_a_link_in_the_dry_run_refuses_a_person_with_other_messages(
    client: TestClient,
) -> None:
    workspace = _workspace(client)
    _import(client, workspace)
    people = _people(client, workspace)
    alex, alexdev = people["Alex"]["peer_id"], people["alexdev"]["peer_id"]
    # A record naming alexdev as its explicit author: none of alexdev's own
    # accounts wrote it, so linking can't say whose it is.
    response = client.post(
        f"/v3/workspaces/{workspace}/ingest",
        json={
            "derive": "later",
            "records": [{**_record(9, ALEX_GITHUB, "github"), "peer_id": alexdev}],
        },
    )
    assert response.status_code == 200, response.text
    assert response.json()["records"][0]["outcome"] == "created"

    refused = _link(client, workspace, alex, alexdev)

    assert refused.status_code == 409, refused.text
    assert "aren't records stored for review" in refused.json()["detail"]
    assert _people(client, workspace)["alexdev"]["messages"] == 3


def test_an_own_account_cant_be_unlinked(client: TestClient) -> None:
    workspace = _workspace(client)
    _import(client, workspace)
    alex = _people(client, workspace)["Alex"]["peer_id"]

    response = client.post(
        f"/v3/workspaces/{workspace}/ingest/unlink",
        json={
            "peer": alex,
            "account": {"source": "discord", "source_instance": "acme", "id": "u1"},
        },
    )

    assert response.status_code == 409, response.text


@pytest.mark.asyncio
async def test_only_imported_people_can_be_merged(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    _import(client, workspace)
    alex = _people(client, workspace)["Alex"]["peer_id"]
    await _reset(client, db_session, workspace)
    assert client.post(
        f"/v3/workspaces/{workspace}/peers", json={"id": "hand-made"}
    ).status_code in (200, 201)

    explicit = _link(client, workspace, alex, "hand-made")
    same = _link(client, workspace, alex, alex)
    missing = _link(client, workspace, alex, "nobody")

    assert explicit.status_code == 409, explicit.text
    assert same.status_code in (409, 422), same.text
    assert missing.status_code == 404, missing.text
    # An explicit peer can be the one kept.
    alexdev = _people(client, workspace)["alexdev"]["peer_id"]
    assert _link(client, workspace, "hand-made", alexdev).status_code == 200


@pytest.mark.asyncio
async def test_a_merged_person_cant_be_linked_into(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    _import(client, workspace)
    people = _people(client, workspace)
    alex, alexdev, sam = (people[n]["peer_id"] for n in ("Alex", "alexdev", "Sam"))
    await _reset(client, db_session, workspace)
    assert _link(client, workspace, alex, alexdev).status_code == 200

    response = _link(client, workspace, alexdev, sam)

    assert response.status_code == 409, response.text


@pytest.mark.asyncio
async def test_derived_state_blocks_a_link(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    _import(client, workspace)
    people = _people(client, workspace)
    alex, alexdev = people["Alex"]["peer_id"], people["alexdev"]["peer_id"]
    await _reset(client, db_session, workspace)
    db_session.add(
        models.Collection(workspace_name=workspace, observer=alex, observed=alexdev)
    )
    await db_session.commit()

    response = _link(client, workspace, alex, alexdev)

    assert response.status_code == 409, response.text
    assert "derived" in response.json()["detail"]


@pytest.mark.asyncio
async def test_status_drops_a_reset_import_at_once(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    _import(client, workspace)

    response = client.post(f"/v3/workspaces/{workspace}/ingest/reset")
    assert response.status_code == 202, response.text
    status = client.get(f"/v3/workspaces/{workspace}/ingest/status").json()

    # Deletion hasn't run yet; the sessions are already inactive.
    assert status["records"] == {
        "deferred": 0,
        "pending": 0,
        "queued": 0,
        "derived": 0,
        "failed": 0,
        "deleted": 0,
        "held": 0,
        "discarded": 0,
    }
    assert status["sessions"] == 0
    assert status["sessions_being_deleted"] == 2
    still_there = await db_session.scalar(
        select(models.IngestRecord.id).where(
            models.IngestRecord.workspace_name == workspace
        )
    )
    assert still_there is not None


def test_link_needs_an_auto_workspace(client: TestClient) -> None:
    regular = _workspace(client, auto=False)
    assert _link(client, regular, "a", "b").status_code == 409
    assert client.post(f"/v3/workspaces/{regular}/ingest/reset").status_code == 409


@pytest.mark.asyncio
async def test_records_cant_be_sent_to_a_merged_person(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    _import(client, workspace)
    people = _people(client, workspace)
    alex, alexdev = people["Alex"]["peer_id"], people["alexdev"]["peer_id"]
    await _reset(client, db_session, workspace)
    assert _link(client, workspace, alex, alexdev).status_code == 200

    response = client.post(
        f"/v3/workspaces/{workspace}/ingest",
        json={"records": [{**_record(9, ALEX_GITHUB, "github"), "peer_id": alexdev}]},
    )

    assert response.status_code == 409, response.text


@pytest.mark.asyncio
async def test_a_chained_link_unlinks_back_to_where_the_account_came_from(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    _import(client, workspace)
    people = _people(client, workspace)
    alex, alexdev, sam = (people[n]["peer_id"] for n in ("Alex", "alexdev", "Sam"))
    await _reset(client, db_session, workspace)
    assert _link(client, workspace, alex, alexdev).status_code == 200
    assert _link(client, workspace, sam, alex).status_code == 200

    unlinked = client.post(
        f"/v3/workspaces/{workspace}/ingest/unlink",
        json={
            "peer": sam,
            "account": {"source": "github", "source_instance": "acme", "id": "g1"},
        },
    )

    assert unlinked.status_code == 200, unlinked.text
    assert unlinked.json()["peer_id"] == alexdev


@pytest.mark.asyncio
async def test_an_account_without_an_id_cant_be_linked(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    response = client.post(
        f"/v3/workspaces/{workspace}/ingest",
        json={
            "derive": "later",
            "records": [_record(1, ALEX), _record(2, {"name": "Anonymous"})],
        },
    )
    assert response.status_code == 200, response.text
    people = _people(client, workspace)
    await _reset(client, db_session, workspace)

    linked = _link(
        client, workspace, people["Alex"]["peer_id"], people["Anonymous"]["peer_id"]
    )

    assert linked.status_code == 409, linked.text
    assert "without an ID" in linked.json()["detail"]


@pytest.mark.asyncio
async def test_a_tombstone_doesnt_stop_an_unlink_after_a_reset(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    _import(client, workspace)
    people = _people(client, workspace)
    alex, alexdev = people["Alex"]["peer_id"], people["alexdev"]["peer_id"]
    await _reset(client, db_session, workspace)
    assert _link(client, workspace, alex, alexdev).status_code == 200
    _import(client, workspace)
    # The source deleted one of the linked account's records, in the dry run.
    deleted = client.post(
        f"/v3/workspaces/{workspace}/ingest",
        json={
            "derive": "later",
            "records": [
                {
                    "op": "delete",
                    "source": "github",
                    "source_instance": "acme",
                    "source_id": "github-4",
                }
            ],
        },
    )
    assert deleted.json()["records"][0]["outcome"] == "deleted"

    await _reset(client, db_session, workspace)
    unlinked = client.post(
        f"/v3/workspaces/{workspace}/ingest/unlink",
        json={
            "peer": alex,
            "account": {"source": "github", "source_instance": "acme", "id": "g1"},
        },
    )
    assert unlinked.status_code == 200, unlinked.text


def test_a_link_brings_back_a_kept_person_who_had_left_the_session(
    client: TestClient,
) -> None:
    workspace = _workspace(client)
    first = _import(client, workspace)
    people = _people(client, workspace)
    alex, alexdev = people["Alex"]["peer_id"], people["alexdev"]["peer_id"]
    github = first[3]["session_id"]
    url = f"/v3/workspaces/{workspace}/sessions/{github}/peers"
    assert client.post(url, json={alex: {}}).status_code == 200
    assert client.request("DELETE", url, json=[alex]).status_code == 200
    assert _members(client, workspace, github) == {alexdev}

    assert _link(client, workspace, alex, alexdev).status_code == 200

    # Alex takes alexdev's place there, rather than staying gone.
    assert _members(client, workspace, github) == {alex}


@pytest.mark.asyncio
async def test_an_unlink_that_would_pass_the_observer_limit_is_refused(
    client: TestClient, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.config import settings

    workspace = _workspace(client)
    second = {"id": "u3", "name": "Alex K"}
    response = client.post(
        f"/v3/workspaces/{workspace}/ingest",
        json={
            "derive": "later",
            "records": [_record(1, ALEX), _record(2, second), _record(3, SAM)],
        },
    )
    assert response.status_code == 200, response.text
    session = response.json()["records"][0]["session_id"]
    people = _people(client, workspace)
    alex, alex_k = people["Alex"]["peer_id"], people["Alex K"]["peer_id"]
    members = f"/v3/workspaces/{workspace}/sessions/{session}/peers"
    for peer in (alex, alex_k):
        observing = client.put(
            f"{members}/{peer}/config", json={"observe_others": True}
        )
        assert observing.status_code == 204, observing.text
    assert _link(client, workspace, alex, alex_k).status_code == 200
    # The slot the link freed is taken by someone else.
    carol = client.post(members, json={"carol": {"observe_others": True}})
    assert carol.status_code == 200, carol.text
    monkeypatch.setattr(settings, "SESSION_OBSERVERS_LIMIT", 2)

    unlinked = client.post(
        f"/v3/workspaces/{workspace}/ingest/unlink",
        json={
            "peer": alex,
            "account": {"source": "discord", "source_instance": "acme", "id": "u3"},
        },
    )

    assert unlinked.status_code == 400, unlinked.text
    assert "observers" in unlinked.json()["detail"]
    # The test client shares one session across requests; a request's own
    # session rolls back on an error, as this does.
    await db_session.rollback()
    assert _members(client, workspace, session) == {
        alex,
        people["Sam"]["peer_id"],
        "carol",
    }


def test_an_unlink_that_swaps_one_observer_for_another_is_allowed(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.config import settings

    workspace = _workspace(client)
    first = _import(client, workspace)
    people = _people(client, workspace)
    alex, alexdev = people["Alex"]["peer_id"], people["alexdev"]["peer_id"]
    github = first[3]["session_id"]
    observing = client.put(
        f"/v3/workspaces/{workspace}/sessions/{github}/peers/{alexdev}/config",
        json={"observe_others": True},
    )
    assert observing.status_code == 204, observing.text
    assert _link(client, workspace, alex, alexdev).status_code == 200
    # The session is at the limit: Alex observes in alexdev's place.
    monkeypatch.setattr(settings, "SESSION_OBSERVERS_LIMIT", 1)

    unlinked = client.post(
        f"/v3/workspaces/{workspace}/ingest/unlink",
        json={
            "peer": alex,
            "account": {"source": "github", "source_instance": "acme", "id": "g1"},
        },
    )

    # alexdev comes back and Alex, with nothing of its own there, leaves.
    assert unlinked.status_code == 200, unlinked.text
    assert _members(client, workspace, github) == {alexdev}


def _peers(
    client: TestClient, workspace: str, **options: Any
) -> dict[str, dict[str, Any]]:
    response = client.post(f"/v3/workspaces/{workspace}/peers/list", json=options)
    assert response.status_code == 200, response.text
    return {p["id"]: p for p in response.json()["items"]}


def test_a_linked_away_peer_names_the_peer_it_was_merged_into(
    client: TestClient,
) -> None:
    workspace = _workspace(client)
    _import(client, workspace)
    people = _people(client, workspace)
    alex, alexdev = people["Alex"]["peer_id"], people["alexdev"]["peer_id"]
    sam = people["Sam"]["peer_id"]
    assert {p["merged_into"] for p in _peers(client, workspace).values()} == {None}

    assert _link(client, workspace, alex, alexdev).status_code == 200

    peers = _peers(client, workspace)
    assert peers[alexdev]["merged_into"] == alex
    assert peers[alex]["merged_into"] is None
    assert peers[sam]["merged_into"] is None
    # A single peer response carries it too.
    kept = client.post(f"/v3/workspaces/{workspace}/peers", json={"id": alex})
    assert kept.status_code == 200, kept.text
    assert kept.json()["merged_into"] is None
    updated = client.put(f"/v3/workspaces/{workspace}/peers/{alexdev}", json={})
    assert updated.status_code == 200, updated.text
    assert updated.json()["merged_into"] == alex


def test_the_peer_list_can_leave_out_merged_peers(client: TestClient) -> None:
    workspace = _workspace(client)
    _import(client, workspace)
    people = _people(client, workspace)
    alex, alexdev = people["Alex"]["peer_id"], people["alexdev"]["peer_id"]
    sam = people["Sam"]["peer_id"]
    assert _link(client, workspace, alex, alexdev).status_code == 200

    # The default listing keeps every peer, merged ones included.
    assert {alex, alexdev, sam} <= set(_peers(client, workspace))
    assert {alex, alexdev, sam} <= set(_peers(client, workspace, exclude_merged=False))
    unmerged = _peers(client, workspace, exclude_merged=True)
    assert alexdev not in unmerged
    assert {alex, sam} <= set(unmerged)
    # It combines with the other list options.
    assert (
        set(_peers(client, workspace, exclude_merged=True, filters={"id": alexdev}))
        == set()
    )
    assert set(
        _peers(client, workspace, exclude_merged=True, filters={"id": alex})
    ) == {alex}


def test_an_unlink_clears_merged_into(client: TestClient) -> None:
    workspace = _workspace(client)
    _import(client, workspace)
    people = _people(client, workspace)
    alex, alexdev = people["Alex"]["peer_id"], people["alexdev"]["peer_id"]
    assert _link(client, workspace, alex, alexdev).status_code == 200
    assert _peers(client, workspace)[alexdev]["merged_into"] == alex

    unlinked = client.post(
        f"/v3/workspaces/{workspace}/ingest/unlink",
        json={
            "peer": alex,
            "account": {"source": "github", "source_instance": "acme", "id": "g1"},
        },
    )

    assert unlinked.status_code == 200, unlinked.text
    assert _peers(client, workspace)[alexdev]["merged_into"] is None
    assert alexdev in _peers(client, workspace, exclude_merged=True)
