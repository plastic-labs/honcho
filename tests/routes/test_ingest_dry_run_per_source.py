"""A dry run per source: deriving one source ends only that source's dry run."""

from typing import Any

import pytest
from fastapi.testclient import TestClient
from nanoid import generate as generate_nanoid
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src import crud, models
from src.crud.ingest_dry_run import end_dry_run, read_dry_run

DISCORD = ("discord", "guild1")
GITHUB = ("github", "org1")


def _workspace(client: TestClient, **body: Any) -> str:
    name = f"ws-{generate_nanoid(size=10).replace('_', 'a')}"
    response = client.post("/v3/workspaces", json={"id": name, "auto": True, **body})
    assert response.status_code in (200, 201), response.text
    return name


def _record(
    source_id: str,
    source: tuple[str, str] = DISCORD,
    author: tuple[str, str] = ("user-1", "Jessica"),
    **overrides: Any,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "source": source[0],
        "source_instance": source[1],
        "source_id": source_id,
        "created_at": "2026-11-04T20:47:00Z",
        "revised_at": "2026-11-04T20:47:00Z",
        "container": {"id": f"{source[0]}-chan", "name": f"{source[0]} channel"},
        "author": {"id": author[0], "name": author[1]},
        "content": f"{source[0]} says {source_id}",
    }
    record.update(overrides)
    return record


def _edit(record: dict[str, Any]) -> dict[str, Any]:
    return {**record, "revised_at": "2026-11-05T00:00:00Z", "content": "edited"}


def _delete(source_id: str, source: tuple[str, str] = DISCORD) -> dict[str, Any]:
    return {
        "op": "delete",
        "source": source[0],
        "source_instance": source[1],
        "source_id": source_id,
    }


def _ingest(
    client: TestClient, workspace: str, *records: dict[str, Any], derive: str = "later"
) -> list[dict[str, Any]]:
    response = client.post(
        f"/v3/workspaces/{workspace}/ingest",
        json={"derive": derive, "records": list(records)},
    )
    assert response.status_code == 200, response.text
    return response.json()["records"]


def _derive(client: TestClient, workspace: str, **body: Any) -> dict[str, Any]:
    response = client.post(f"/v3/workspaces/{workspace}/ingest/derive", json=body)
    assert response.status_code == 200, response.text
    return response.json()


async def _state(db: AsyncSession, workspace: str):
    db.expire_all()
    state = await read_dry_run(db, workspace)
    assert state is not None
    await db.commit()
    return state


def _peers(client: TestClient, workspace: str) -> dict[str, str]:
    response = client.get(f"/v3/workspaces/{workspace}/ingest/peers")
    assert response.status_code == 200, response.text
    return {p["display_name"]: p["peer_id"] for p in response.json()["items"]}


# ---------------------------------------------------------------------------
# Which dry runs a derive ends
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_deriving_one_source_ends_only_its_dry_run(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    discord, github = _record("d1"), _record("g1", GITHUB)
    _ingest(client, workspace, discord, github)

    _derive(client, workspace, source="github")

    state = await _state(db_session, workspace)
    assert state.derived_at is None
    assert not state.on(*GITHUB)
    assert state.on(*DISCORD)
    # Discord's waiting record still takes edits and deletes; GitHub's doesn't.
    [edited, refused] = _ingest(client, workspace, _edit(discord), _edit(github))
    assert edited["outcome"] == "updated"
    assert refused["reason"] == "edited_after_derivation"
    [deleted, kept] = _ingest(client, workspace, _delete("d1"), _delete("g1", GITHUB))
    assert deleted["outcome"] == "deleted"
    assert kept["reason"] == "edited_after_derivation"


@pytest.mark.asyncio
async def test_a_source_without_an_instance_ends_every_instance_it_has(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    other = ("github", "org2")
    _ingest(client, workspace, _record("g1", GITHUB), _record("g2", other))

    _derive(client, workspace, source="github")

    state = await _state(db_session, workspace)
    assert not state.on(*GITHUB)
    assert not state.on(*other)
    # An instance the workspace hadn't seen starts in a dry run of its own.
    assert state.on("github", "org3")


@pytest.mark.asyncio
async def test_a_source_instance_ends_that_instance_alone(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    other = ("github", "org2")
    _ingest(client, workspace, _record("g1", GITHUB), _record("g2", other))

    _derive(client, workspace, source="github", source_instance="org1")

    state = await _state(db_session, workspace)
    assert not state.on(*GITHUB)
    assert state.on(*other)


@pytest.mark.asyncio
async def test_a_derive_without_a_source_ends_every_dry_run(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    _ingest(client, workspace, _record("d1"), _record("g1", GITHUB))

    _derive(client, workspace)

    state = await _state(db_session, workspace)
    assert state.derived_at is not None
    assert not state.on(*DISCORD)
    # Sources not seen yet too: the workspace has started deriving.
    assert not state.on("linear", "acme")


@pytest.mark.asyncio
async def test_a_derive_now_batch_ends_only_its_sources_dry_runs(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    [waiting] = _ingest(client, workspace, _record("d1"))

    [now] = _ingest(client, workspace, _record("g1", GITHUB), derive="now")

    assert now["derivation"] in ("pending", "queued")
    state = await _state(db_session, workspace)
    assert not state.on(*GITHUB)
    assert state.on(*DISCORD)
    [edited] = _ingest(client, workspace, _edit(_record("d1")))
    assert edited["outcome"] == "updated"
    assert waiting["derivation"] == "deferred"


@pytest.mark.asyncio
async def test_writing_a_message_by_hand_still_ends_every_dry_run(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    [created] = _ingest(client, workspace, _record("d1"))
    _derive(client, workspace, source="discord")
    response = client.post(
        f"/v3/workspaces/{workspace}/sessions/{created['session_id']}/messages",
        json={"messages": [{"peer_id": created["peer_id"], "content": "by hand"}]},
    )
    assert response.status_code in (200, 201), response.text

    state = await _state(db_session, workspace)
    assert state.derived_at is not None
    assert not state.on(*GITHUB)


# ---------------------------------------------------------------------------
# What follows each source's dry run
# ---------------------------------------------------------------------------


def test_auto_derives_only_sources_past_their_dry_run(client: TestClient) -> None:
    workspace = _workspace(client)
    _ingest(client, workspace, _record("d1"), _record("g1", GITHUB))
    _derive(client, workspace, source="github")

    [github] = _ingest(client, workspace, _record("g2", GITHUB), derive="auto")
    [discord] = _ingest(client, workspace, _record("d2"), derive="auto")

    assert github["derivation"] == "queued"
    assert discord["derivation"] == "deferred"


def test_a_mixed_auto_batch_waits_while_any_of_its_sources_is_in_a_dry_run(
    client: TestClient,
) -> None:
    workspace = _workspace(client)
    _ingest(client, workspace, _record("d1"), _record("g1", GITHUB))
    _derive(client, workspace, source="github")

    results = _ingest(
        client, workspace, _record("g2", GITHUB), _record("d2"), derive="auto"
    )

    assert [r["derivation"] for r in results] == ["deferred", "deferred"]


def test_new_accounts_are_held_only_in_sources_past_their_dry_run(
    client: TestClient,
) -> None:
    workspace = _workspace(client)
    _ingest(client, workspace, _record("d1"), _record("g1", GITHUB))
    _derive(client, workspace, source="github")

    [github] = _ingest(
        client, workspace, _record("g2", GITHUB, ("user-9", "Dana")), derive="auto"
    )
    [discord] = _ingest(
        client, workspace, _record("d2", author=("user-9", "Dana")), derive="auto"
    )

    assert github["derivation"] == "held"
    assert discord["derivation"] == "deferred"


# ---------------------------------------------------------------------------
# Links
# ---------------------------------------------------------------------------


ALEX = ("u1", "Alex")
ALEX_GITHUB = ("g1", "alexdev")


def test_a_link_within_sources_still_in_their_dry_run_moves_records(
    client: TestClient,
) -> None:
    workspace = _workspace(client)
    slack = ("slack", "team1")
    _ingest(
        client,
        workspace,
        _record("d1", author=ALEX),
        _record("s1", slack, author=("s-u1", "alex.s")),
        _record("g1", GITHUB, author=ALEX_GITHUB),
    )
    _derive(client, workspace, source="github")
    peers = _peers(client, workspace)

    linked = client.post(
        f"/v3/workspaces/{workspace}/ingest/link",
        json={"peers": [peers["Alex"], peers["alex.s"]]},
    )

    assert linked.status_code == 200, linked.text
    assert linked.json()["moved_records"] == 1


def test_a_link_with_an_account_past_its_dry_run_waits_for_a_reset(
    client: TestClient,
) -> None:
    workspace = _workspace(client)
    _ingest(
        client,
        workspace,
        _record("d1", author=ALEX),
        _record("g1", GITHUB, author=ALEX_GITHUB),
    )
    _derive(client, workspace, source="github")
    peers = _peers(client, workspace)

    refused = client.post(
        f"/v3/workspaces/{workspace}/ingest/link",
        json={"peers": [peers["Alex"], peers["alexdev"]]},
    )

    assert refused.status_code == 409, refused.text
    assert "reset" in refused.json()["detail"].lower()


def test_an_unlink_in_a_source_still_in_its_dry_run_moves_records_back(
    client: TestClient,
) -> None:
    workspace = _workspace(client)
    slack = ("slack", "team1")
    _ingest(
        client,
        workspace,
        _record("d1", author=ALEX),
        _record("s1", slack, author=("s-u1", "alex.s")),
        _record("g1", GITHUB, author=("g9", "someone")),
    )
    peers = _peers(client, workspace)
    linked = client.post(
        f"/v3/workspaces/{workspace}/ingest/link",
        json={"peers": [peers["Alex"], peers["alex.s"]]},
    )
    assert linked.status_code == 200, linked.text
    _derive(client, workspace, source="github")

    unlinked = client.post(
        f"/v3/workspaces/{workspace}/ingest/unlink",
        json={
            "peer": peers["Alex"],
            "account": {"source": "slack", "source_instance": "team1", "id": "s-u1"},
        },
    )

    assert unlinked.status_code == 200, unlinked.text
    assert unlinked.json()["moved_records"] == 1


# ---------------------------------------------------------------------------
# Reporting, and the workspace's lifetime
# ---------------------------------------------------------------------------


def test_status_and_estimate_report_each_sources_dry_run(client: TestClient) -> None:
    workspace = _workspace(client)
    _ingest(client, workspace, _record("d1"), _record("g1", GITHUB))
    _derive(client, workspace, source="github")

    status = client.get(f"/v3/workspaces/{workspace}/ingest/status").json()
    estimate = client.get(f"/v3/workspaces/{workspace}/ingest/estimate").json()

    assert {
        (d["source"], d["source_instance"], d["dry_run"]) for d in status["dry_runs"]
    } == {
        ("discord", "guild1", True),
        ("github", "org1", False),
    }
    assert {
        (s["source"], s["source_instance"], s["dry_run"]) for s in estimate["sources"]
    } >= {("discord", "guild1", True)}
    # A derive without a source would still end a dry run.
    assert estimate["dry_run"] is True


@pytest.mark.asyncio
async def test_a_workspace_created_again_starts_every_dry_run_over(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    _ingest(client, workspace, _record("g1", GITHUB))
    _derive(client, workspace, source="github")

    await crud.delete_workspace(db_session, workspace)
    await db_session.commit()
    rows = await db_session.scalars(
        select(models.IngestDerivedSource.id).where(
            models.IngestDerivedSource.workspace_name == workspace
        )
    )
    assert list(rows) == []
    response = client.post("/v3/workspaces", json={"id": workspace, "auto": True})
    assert response.status_code in (200, 201), response.text

    assert (await _state(db_session, workspace)).on(*GITHUB)


@pytest.mark.asyncio
async def test_ending_a_source_after_the_whole_dry_run_writes_nothing(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    await end_dry_run(db_session, workspace)

    await end_dry_run(db_session, workspace, [GITHUB])

    rows = await db_session.scalars(
        select(models.IngestDerivedSource.id).where(
            models.IngestDerivedSource.workspace_name == workspace
        )
    )
    assert list(rows) == []
