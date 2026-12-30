"""A dry run per source: deriving one source ends only that source's dry run."""

from typing import Any

import pytest
from fastapi.testclient import TestClient
from nanoid import generate as generate_nanoid
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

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


# ---------------------------------------------------------------------------
# Sessions shared by sources, and retries
# ---------------------------------------------------------------------------


def test_a_waiting_record_freezes_once_its_session_is_being_derived(
    client: TestClient,
) -> None:
    """The deriver reads a session's earlier messages as context."""
    workspace = _workspace(client)
    discord = _record("d1", session_id="shared")
    _ingest(client, workspace, discord)

    _ingest(
        client,
        workspace,
        _record("g1", GITHUB, session_id="shared", created_at="2026-11-04T21:00:00Z"),
        derive="now",
    )

    [edit] = _ingest(client, workspace, _edit(discord))
    [delete] = _ingest(client, workspace, _delete("d1"))
    assert edit["reason"] == delete["reason"] == "edited_after_derivation"


def test_an_unlink_waits_once_a_shared_session_released_the_accounts_records(
    client: TestClient,
) -> None:
    workspace = _workspace(client)
    slack = ("slack", "team1")
    _ingest(
        client,
        workspace,
        _record("d1", author=ALEX, session_id="shared"),
        _record("s1", slack, author=("s-u1", "alex.s")),
        _record("g1", GITHUB, author=("g9", "someone"), session_id="shared"),
    )
    peers = _peers(client, workspace)
    linked = client.post(
        f"/v3/workspaces/{workspace}/ingest/link",
        json={"peers": [peers["alex.s"], peers["Alex"]]},
    )
    assert linked.status_code == 200, linked.text
    # Releases the shared session whole: Alex's Discord record too.
    _derive(client, workspace, source="github")

    refused = client.post(
        f"/v3/workspaces/{workspace}/ingest/unlink",
        json={
            "peer": peers["alex.s"],
            "account": {"source": "discord", "source_instance": "guild1", "id": "u1"},
        },
    )

    assert refused.status_code == 409, refused.text


@pytest.mark.asyncio
async def test_a_retry_exempts_only_the_sources_its_first_attempt_ended(
    client: TestClient, db_session: AsyncSession
) -> None:
    from src import schemas
    from src.crud import ingest as ingest_crud

    workspace = _workspace(client)
    _ingest(client, workspace, _record("d0"), _record("g0", GITHUB))
    _derive(client, workspace, source="github")
    batch = schemas.IngestBatch.model_validate(
        {
            "derive": "now",
            "records": [
                _record("d1", author=("user-8", "Riley")),
                _record("g1", GITHUB, author=("user-9", "Dana")),
            ],
        }
    )
    # The first attempt ended Discord's dry run, then failed to write.
    await end_dry_run(db_session, workspace, [DISCORD])
    await ingest_crud.remember_unwritten_initial_batch(
        db_session, workspace, ingest_crud.batch_fingerprint(batch), [DISCORD]
    )

    retried = await ingest_crud.ingest_batch(db_session, workspace, batch)

    discord, github = retried.results
    assert discord.derivation == "pending"
    assert github.derivation == "held"


@pytest.mark.asyncio
async def test_a_release_ends_an_instance_stored_after_it_read_the_sources(
    client: TestClient, db_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src import schemas
    from src.crud import ingest as ingest_crud
    from src.crud.ingest import IngestRaced

    workspace = _workspace(client)
    _ingest(client, workspace, _record("g1", GITHUB))
    other = ("github", "org2")
    factory = async_sessionmaker(bind=db_engine, expire_on_commit=False)
    from src.crud.ingest_dry_run import workspace_sources as real

    reads = 0

    async def first_read_misses_the_new_instance(*args: Any, **kwargs: Any):
        nonlocal reads
        reads += 1
        found = await real(*args, **kwargs)
        if reads == 1:
            # Another import stores a new instance right after this read.
            async with factory() as other_db:
                batch = schemas.IngestBatch.model_validate(
                    {"derive": "later", "records": [_record("g2", other)]}
                )
                await ingest_crud.ingest_batch(other_db, workspace, batch)
        return found

    monkeypatch.setattr(
        "src.crud.ingest.workspace_sources", first_read_misses_the_new_instance
    )

    # The route retries a raced release; so does this.
    for _ in range(3):
        async with factory() as db:
            try:
                await ingest_crud.release_deferred(db, workspace, source="github")
            except IngestRaced:
                continue
            break

    async with factory() as db:
        state = await _state(db, workspace)
    assert not state.on(*GITHUB)
    assert not state.on(*other)


def test_an_unlink_waits_once_its_records_session_is_being_derived(
    client: TestClient,
) -> None:
    """Another source's record released into the session may have read them."""
    workspace = _workspace(client)
    slack = ("slack", "team1")
    _ingest(
        client,
        workspace,
        _record("d1", author=ALEX, session_id="shared"),
        _record("s1", slack, author=("s-u1", "alex.s")),
    )
    peers = _peers(client, workspace)
    linked = client.post(
        f"/v3/workspaces/{workspace}/ingest/link",
        json={"peers": [peers["alex.s"], peers["Alex"]]},
    )
    assert linked.status_code == 200, linked.text
    _ingest(
        client,
        workspace,
        _record(
            "g1",
            GITHUB,
            author=("g9", "someone"),
            session_id="shared",
            created_at="2026-11-04T21:00:00Z",
        ),
        derive="now",
    )

    refused = client.post(
        f"/v3/workspaces/{workspace}/ingest/unlink",
        json={
            "peer": peers["alex.s"],
            "account": {"source": "discord", "source_instance": "guild1", "id": "u1"},
        },
    )

    assert refused.status_code == 409, refused.text


@pytest.mark.asyncio
async def test_a_retry_keeps_every_source_of_a_wide_batch(
    client: TestClient, db_session: AsyncSession
) -> None:
    from src import schemas
    from src.crud import ingest as ingest_crud

    workspace = _workspace(client)
    sources = [("discord", f"guild{n}") for n in range(60)]
    batch = schemas.IngestBatch.model_validate(
        {"derive": "now", "records": [_record("d1", source) for source in sources]}
    )
    await ingest_crud.remember_unwritten_initial_batch(
        db_session, workspace, ingest_crud.batch_fingerprint(batch), sources
    )

    found = await ingest_crud._unwritten_sources(  # pyright: ignore[reportPrivateUsage]
        db_session, workspace, batch, frozenset(sources)
    )

    assert found == frozenset(sources)
