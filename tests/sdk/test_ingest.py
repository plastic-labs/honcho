"""The SDK's ingest surface: auto workspaces, batched ingest, and derive later."""

import datetime
import json
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from nanoid import generate as generate_nanoid
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from sdks.python.src.honcho.api_types import IngestRecord, PeerConfig
from sdks.python.src.honcho.client import Honcho
from sdks.python.src.honcho.http import AsyncHonchoHTTPClient
from sdks.python.src.honcho.http.exceptions import ConflictError, NotFoundError
from sdks.python.src.honcho.peer import Peer
from src import crud
from src.crud.ingest_dry_run import end_dry_run
from src.organizer.run import refresh_suggestions
from tests.sdk.transport import AppTransport


def _name() -> str:
    return f"sdk-ingest-{generate_nanoid(size=10).replace('_', 'a').lower()}"


def _sdk(client: TestClient, workspace_id: str, *, auto: bool = False) -> Honcho:
    return Honcho(
        workspace_id=workspace_id,
        base_url=str(client.base_url),
        http_client=httpx.Client(
            transport=AppTransport(client),
            base_url=str(client.base_url),
            headers=client.headers,
        ),
        auto=auto,
    )


def _records(count: int) -> Iterator[dict[str, Any]]:
    """A generator, so the SDK has to read it lazily."""
    for n in range(count):
        yield {
            "source": "discord",
            "source_instance": "guild1",
            "source_id": f"msg-{n}",
            "created_at": f"2026-11-04T{10 + n // 60:02d}:{n % 60:02d}:00Z",
            "container": {"id": f"chan-{n % 3}", "name": f"channel {n % 3}"},
            "author": {"id": f"user-{n % 4}", "name": f"Person {n % 4}"},
            "content": f"message {n}",
        }


def _workspace(client: TestClient, workspace_id: str) -> dict[str, Any] | None:
    """The workspace as the server has it, read without creating it."""
    response = client.post(
        "/v3/workspaces/list", json={"filters": {"id": workspace_id}}
    )
    assert response.status_code == 200
    items = response.json()["items"]
    return items[0] if items else None


def test_an_auto_client_creates_an_auto_workspace(client: TestClient) -> None:
    name = _name()
    sdk = _sdk(client, name, auto=True)

    sdk.get_metadata()

    workspace = _workspace(client, name)
    assert workspace is not None
    assert workspace["auto"] is True


def test_an_auto_client_refuses_an_existing_regular_workspace(
    client: TestClient,
) -> None:
    name = _name()
    _sdk(client, name).get_metadata()

    with pytest.raises(ConflictError):
        _sdk(client, name, auto=True).get_metadata()


def test_ingest_sends_every_record_in_batches_and_numbers_them_in_order(
    client: TestClient,
) -> None:
    sdk = _sdk(client, _name(), auto=True)

    result = sdk.ingest(_records(250), derive="later")

    assert [r.index for r in result.records] == list(range(250))
    assert {r.outcome for r in result.records} == {"created"}
    assert {r.derivation for r in result.records} == {"deferred"}
    # Each result belongs to the record at its index.
    messages = {r.message_id for r in result.records}
    assert len(messages) == 250

    again = sdk.ingest(_records(250), derive="later")

    assert {r.outcome for r in again.records} == {"duplicate"}
    assert [r.message_id for r in again.records] == [
        r.message_id for r in result.records
    ]


def test_ingest_derive_releases_every_deferred_record(client: TestClient) -> None:
    sdk = _sdk(client, _name(), auto=True)
    sdk.ingest(_records(120), derive="later")

    released = sdk.ingest_derive()

    assert (released.pending, released.remaining) == (120, 0)
    assert (sdk.ingest_derive().pending, sdk.ingest_derive().remaining) == (0, 0)


def test_ingest_without_auto_does_not_create_the_workspace(
    client: TestClient,
) -> None:
    name = _name()

    with pytest.raises(NotFoundError):
        _sdk(client, name).ingest(_records(1))

    assert _workspace(client, name) is None


def test_ingest_into_a_regular_workspace_is_refused(client: TestClient) -> None:
    sdk = _sdk(client, _name())
    sdk.get_metadata()

    with pytest.raises(ConflictError):
        sdk.ingest(_records(1))


def test_a_client_without_auto_can_ingest_into_an_existing_auto_workspace(
    client: TestClient,
) -> None:
    name = _name()
    _sdk(client, name, auto=True).get_metadata()

    result = _sdk(client, name).ingest([IngestRecord.model_validate(next(_records(1)))])

    assert [r.outcome for r in result.records] == ["created"]


def test_a_bad_record_raises_before_its_batch_is_sent(client: TestClient) -> None:
    name = _name()
    sdk = _sdk(client, name, auto=True)
    records = list(_records(3))
    del records[2]["created_at"]

    with pytest.raises(ValidationError):
        sdk.ingest(records)

    # The workspace was created, but none of the batch was written.
    assert sdk.sessions().total == 0


def test_ingest_of_nothing_sends_nothing(client: TestClient) -> None:
    name = _name()

    assert _sdk(client, name).ingest([]).records == []
    assert _workspace(client, name) is None


def _derive_transport(steps: list[tuple[int, int]]) -> httpx.MockTransport:
    """Answers each derive call with the next (pending, remaining) step."""
    calls = iter(steps)

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/ingest/derive")
        pending, remaining = next(calls)
        return httpx.Response(
            200, content=json.dumps({"pending": pending, "remaining": remaining})
        )

    return httpx.MockTransport(handle)


@pytest.mark.parametrize(
    ("steps", "expected"),
    [
        ([(1000, 1500), (1000, 500), (500, 0)], (2500, 0)),
        # Records still arriving deferred: stop once a call releases nothing.
        ([(1000, 40), (0, 40)], (1000, 40)),
    ],
)
def test_ingest_derive_calls_until_nothing_is_left_to_release(
    steps: list[tuple[int, int]], expected: tuple[int, int]
) -> None:
    sdk = Honcho(
        workspace_id="w",
        base_url="http://honcho.test",
        http_client=httpx.Client(
            transport=_derive_transport(steps), base_url="http://honcho.test"
        ),
    )

    released = sdk.ingest_derive()

    assert (released.pending, released.remaining) == expected


@pytest.mark.asyncio
async def test_async_ingest_and_derive(client: TestClient) -> None:
    sdk = _sdk(client, _name(), auto=True)
    async_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=client.app),
        base_url=str(client.base_url),
        headers=client.headers,
    )
    sdk._async_http = AsyncHonchoHTTPClient(  # pyright: ignore[reportPrivateUsage]
        base_url=str(client.base_url), api_key=None, http_client=async_client
    )
    try:
        result = await sdk.aio.ingest(_records(150), derive="later")
        released = await sdk.aio.ingest_derive()
    finally:
        await async_client.aclose()

    assert [r.index for r in result.records] == list(range(150))
    assert {r.outcome for r in result.records} == {"created"}
    assert (released.pending, released.remaining) == (150, 0)


def test_an_account_that_is_unlinkable_goes_through_the_sdk(
    client: TestClient,
) -> None:
    record = IngestRecord.model_validate(
        {
            "source": "granola",
            "source_instance": "default",
            "source_id": "turn-1",
            "created_at": "2026-11-04T10:00:00Z",
            "container": {"id": "series-1", "name": "Product Sync"},
            "author": {
                "id": "room:1",
                "name": "Product Sync (room)",
                "linkable": False,
            },
            "content": "We'll ship it Friday.",
        }
    )
    assert record.author is not None and record.author.linkable is False

    sdk = _sdk(client, _name(), auto=True)
    sdk.ingest([record.model_dump(mode="json")], derive="later")
    [room] = list(sdk.ingest_peers())
    assert room.display_name == "Product Sync (room)"
    assert room.modeled


def test_review_an_import_before_deriving_it(client: TestClient) -> None:
    sdk = _sdk(client, _name(), auto=True)
    sdk.ingest(_records(12), derive="later")

    status = sdk.ingest_status()
    peers = list(sdk.ingest_peers(size=2))
    sessions = list(sdk.ingest_sessions())

    assert (status.records.deferred, status.peers, status.sessions) == (12, 4, 3)
    assert status.deferred_tokens > 0
    assert [p.messages for p in peers] == [3, 3, 3, 3]
    assert {p.display_name for p in peers} == {f"Person {n}" for n in range(4)}
    assert peers[0].accounts[0].source == "discord"
    assert {s.display_name for s in sessions} == {f"channel {n}" for n in range(3)}
    assert all(p.modeled for p in peers) and all(s.modeled for s in sessions)

    excluded = peers[0]
    sdk.peer(excluded.peer_id).set_configuration(PeerConfig(observe_me=False))

    assert sdk.ingest_status().peers_not_modeled == 1
    assert {p.peer_id for p in sdk.ingest_peers() if not p.modeled} == {
        excluded.peer_id
    }


def test_people_in_a_window(client: TestClient) -> None:
    sdk = _sdk(client, _name(), auto=True)
    sdk.ingest(_records(12), derive="later")

    # Records 0-4 are from before 10:05: Person 0 wrote 0 and 4.
    until = datetime.datetime(2026, 11, 4, 10, 5, tzinfo=datetime.UTC)
    peers = list(sdk.ingest_peers(until=until, size=2))

    assert (peers[0].display_name, peers[0].messages) == ("Person 0", 2)
    assert sorted(p.messages for p in peers) == [1, 1, 1, 2]


@pytest.mark.asyncio
async def test_async_review(client: TestClient) -> None:
    sdk = _sdk(client, _name(), auto=True)
    sdk.ingest(_records(6), derive="later")
    async_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=client.app),
        base_url=str(client.base_url),
        headers=client.headers,
    )
    sdk._async_http = AsyncHonchoHTTPClient(  # pyright: ignore[reportPrivateUsage]
        base_url=str(client.base_url), api_key=None, http_client=async_client
    )
    try:
        status = await sdk.aio.ingest_status()
        peers = (await sdk.aio.ingest_peers()).items
        sessions = (await sdk.aio.ingest_sessions()).items
        # Records 4 and 5 are from 10:04 on: Persons 0 and 1.
        recent = (
            await sdk.aio.ingest_peers(
                since=datetime.datetime(2026, 11, 4, 10, 4, tzinfo=datetime.UTC)
            )
        ).items
    finally:
        await async_client.aclose()

    assert (status.records.deferred, len(peers), len(sessions)) == (6, 4, 3)
    assert {p.display_name: p.messages for p in recent} == {
        "Person 0": 1,
        "Person 1": 1,
        "Person 2": 0,
        "Person 3": 0,
    }


def _two_accounts() -> list[dict[str, Any]]:
    """Alex on Discord, and the same Alex as alexdev on GitHub."""
    return [
        {
            "source": source,
            "source_instance": "acme",
            "source_id": f"{source}-{n}",
            "created_at": f"2026-11-04T10:{n:02d}:00Z",
            "container": {"id": f"{source}-chan", "name": f"{source} channel"},
            "author": author,
            "content": f"message {n}",
        }
        for n, (source, author) in enumerate(
            [
                ("discord", {"id": "u1", "name": "Alex"}),
                ("github", {"id": "g1", "name": "alexdev"}),
            ]
        )
    ]


def test_link_and_unlink_move_stored_records_in_the_dry_run(
    client: TestClient,
) -> None:
    sdk = _sdk(client, _name(), auto=True)
    stored = sdk.ingest(_two_accounts(), derive="later")
    peers = {p.display_name: p.peer_id for p in sdk.ingest_peers()}

    linked = sdk.ingest_link([peers["Alex"], peers["alexdev"]])

    assert linked.merged == [peers["alexdev"]]
    assert linked.moved_records == 1
    assert len(linked.sessions) == 1
    assert {p.display_name for p in sdk.ingest_peers()} == {"Alex"}

    unlinked = sdk.ingest_unlink(
        peers["Alex"], source="github", source_instance="acme", account_id="g1"
    )

    assert unlinked.peer_id == peers["alexdev"]
    assert unlinked.moved_records == 1
    assert [(d.action, d.actor) for d in sdk.ingest_decisions()] == [
        ("unlinked", "person"),
        ("linked", "person"),
    ]
    assert len(list(sdk.ingest_decisions(peer=peers["alexdev"]))) == 2
    # Why the GitHub record is where it is: the link, then the unlink.
    github = stored.records[1].record_id
    assert github is not None
    assert [d.action for d in sdk.ingest_decisions(record_id=github)] == [
        "unlinked",
        "linked",
    ]


def test_a_linked_away_peer_shows_merged_into_and_can_be_left_out(
    client: TestClient,
) -> None:
    sdk = _sdk(client, _name(), auto=True)
    sdk.ingest(_two_accounts(), derive="later")
    peers = {p.display_name: p.peer_id for p in sdk.ingest_peers()}
    alex, alexdev = peers["Alex"], peers["alexdev"]
    sdk.ingest_link([alex, alexdev])

    listed = {p.id: p.merged_into for p in sdk.peers()}
    assert listed[alexdev] == alex
    assert listed[alex] is None
    assert alexdev not in {p.id for p in sdk.peers(exclude_merged=True)}
    # Every page of the list keeps the option.
    assert alexdev not in {p.id for p in sdk.peers(size=1, exclude_merged=True)}
    assert sdk.peer(alexdev).merged_into == alex
    peer = Peer(alexdev, sdk)
    assert peer.merged_into is None  # not fetched yet
    peer.refresh()
    assert peer.merged_into == alex

    sdk.ingest_unlink(alex, source="github", source_instance="acme", account_id="g1")

    peer.refresh()
    assert peer.merged_into is None
    assert alexdev in {p.id for p in sdk.peers(exclude_merged=True)}


@pytest.mark.asyncio
async def test_async_merged_into_and_exclude_merged(client: TestClient) -> None:
    sdk = _sdk(client, _name(), auto=True)
    sdk.ingest(_two_accounts(), derive="later")
    peers = {p.display_name: p.peer_id for p in sdk.ingest_peers()}
    alex, alexdev = peers["Alex"], peers["alexdev"]
    sdk.ingest_link([alex, alexdev])
    async_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=client.app),
        base_url=str(client.base_url),
        headers=client.headers,
    )
    sdk._async_http = AsyncHonchoHTTPClient(  # pyright: ignore[reportPrivateUsage]
        base_url=str(client.base_url), api_key=None, http_client=async_client
    )
    try:
        listed = {p.id: p.merged_into for p in (await sdk.aio.peers()).items}
        unmerged = {p.id for p in (await sdk.aio.peers(exclude_merged=True)).items}
        peer = await sdk.aio.peer(alexdev)
    finally:
        await async_client.aclose()

    assert listed[alexdev] == alex
    assert listed[alex] is None
    assert alexdev not in unmerged
    assert alex in unmerged
    assert peer.merged_into == alex


@pytest.mark.asyncio
async def test_link_after_the_dry_run_waits_for_a_reset(
    client: TestClient, db_session: AsyncSession
) -> None:
    sdk = _sdk(client, _name(), auto=True)
    sdk.ingest(_two_accounts(), derive="later")
    peers = {p.display_name: p.peer_id for p in sdk.ingest_peers()}
    await end_dry_run(db_session, sdk.workspace_id)

    with pytest.raises(ConflictError):
        sdk.ingest_link([peers["Alex"], peers["alexdev"]])

    reset = sdk.ingest_reset()
    for name in reset.sessions:
        await crud.delete_session(db_session, sdk.workspace_id, name)
    await db_session.commit()
    linked = sdk.ingest_link([peers["Alex"], peers["alexdev"]])
    again = sdk.ingest(_two_accounts(), derive="later")

    assert linked.merged == [peers["alexdev"]]
    assert linked.moved_records == 0
    assert {r.peer_id for r in again.records} == {peers["Alex"]}


@pytest.mark.asyncio
async def test_async_undo_of_a_suggestion_the_organizer_applied(
    client: TestClient,
) -> None:
    sdk = _sdk(client, _name(), auto=True)
    records = _two_accounts()
    # Alex names the GitHub account as their own: the rules make that `high`.
    records[0]["content"] = "I'm alexdev on GitHub if you need reviews."
    records[0]["author"]["handle"] = "alex_d"
    records[1]["author"]["handle"] = "alexdev"
    sdk.ingest(records, derive="later")
    await refresh_suggestions(sdk.workspace_id)
    [applied] = list(sdk.ingest_suggestions(status="applied"))
    async_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=client.app),
        base_url=str(client.base_url),
        headers=client.headers,
    )
    sdk._async_http = AsyncHonchoHTTPClient(  # pyright: ignore[reportPrivateUsage]
        base_url=str(client.base_url), api_key=None, http_client=async_client
    )
    try:
        undone = await sdk.aio.ingest_undo_suggestion(applied.id)
        decisions = [d async for d in await sdk.aio.ingest_decisions()]
    finally:
        await async_client.aclose()

    assert undone.suggestion.status == "dismissed"
    assert [u.moved_records for u in undone.unlinked] == [1]
    assert {p.display_name for p in sdk.ingest_peers()} == {"Alex", "alexdev"}
    assert [(d.action, d.actor) for d in decisions] == [
        ("undone", "person"),
        ("applied", "organizer"),
    ]
    assert decisions[1].evidence[0].signal == "self_reference"


def _alerts() -> list[dict[str, Any]]:
    """12 templated alerts in one channel from an account the source doesn't flag."""
    return [
        {
            "source": "discord",
            "source_instance": "acme",
            "source_id": f"alert-{n}",
            "created_at": f"2026-11-04T10:{n:02d}:00Z",
            "container": {"id": "alerts", "name": "alerts"},
            "author": {"id": "b1", "name": "Deploy Bot", "handle": "deploy_bot"},
            "content": f"Deploy finished | **web-{n}** in {n} minutes",
        }
        for n in range(1, 13)
    ]


@pytest.mark.asyncio
async def test_bot_and_noisy_session_suggestions(client: TestClient) -> None:
    from src.organizer.run import refresh_suggestions

    sdk = _sdk(client, _name(), auto=True)
    sdk.ingest(_alerts(), derive="later")
    assert sdk.ingest_refresh_suggestions()
    await refresh_suggestions(sdk.workspace_id)

    [bot] = list(sdk.ingest_suggestions(kind="bot"))
    [noisy] = list(sdk.ingest_suggestions(kind="noisy_session"))
    counts = sdk.ingest_status().suggestions

    assert (bot.kind, bot.confidence, bot.excluded) == ("bot", "high", False)
    assert [a.handle for a in bot.accounts] == ["deploy_bot"]
    assert noisy.accounts == [] and noisy.session is not None
    assert (noisy.session.display_name, noisy.session.records) == ("alerts", 12)
    assert (counts.bots.high, counts.noisy_sessions.low) == (1, 1)
    assert (counts.rules.high, counts.rules.low) == (0, 0)

    accepted = sdk.ingest_accept_suggestion(bot.id)
    assert accepted.link is None and accepted.suggestion.excluded
    assert not any(p.modeled for p in sdk.ingest_peers())


def test_the_organizer_can_be_told_to_only_suggest_and_skip_the_model(
    client: TestClient,
) -> None:
    from sdks.python.src.honcho.api_types import (
        OrganizerConfiguration,
        WorkspaceConfiguration,
    )

    sdk = _sdk(client, _name(), auto=True)
    sdk.ingest(_two_accounts(), derive="later")  # creates it as an auto workspace
    sdk.set_configuration(
        WorkspaceConfiguration(
            organizer=OrganizerConfiguration(apply=False, model_enabled=False)
        )
    )

    organizer = sdk.get_configuration().organizer
    assert organizer is not None
    assert (organizer.apply, organizer.model_enabled) == (False, False)


def test_ingest_estimate_returns_sources_and_total(client: TestClient) -> None:
    sdk = _sdk(client, _name(), auto=True)
    sdk.ingest(_records(12), derive="later")

    estimate = sdk.ingest_estimate(days=[7])

    (source,) = estimate.sources
    assert (source.source, source.source_instance) == ("discord", "guild1")
    assert source.first_import.records == 12
    assert estimate.total.first_import.tokens == source.first_import.tokens > 0
    assert [p.days for p in source.pace] == [7]
    assert estimate.total.pace[0].tokens_per_month == source.pace[0].tokens_per_month
    assert estimate.dry_run is True


def test_ingest_derive_passes_filters_on_every_call() -> None:
    bodies: list[Any] = []
    steps = iter([(1000, 200), (200, 0)])

    def handle(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content) if request.content else None)
        pending, remaining = next(steps)
        return httpx.Response(
            200, content=json.dumps({"pending": pending, "remaining": remaining})
        )

    sdk = Honcho(
        workspace_id="w",
        base_url="http://honcho.test",
        http_client=httpx.Client(
            transport=httpx.MockTransport(handle), base_url="http://honcho.test"
        ),
    )

    released = sdk.ingest_derive(
        source="github",
        source_instance="org1",
        created_before=datetime.datetime(2026, 12, 1, tzinfo=datetime.UTC),
    )

    assert (released.pending, released.remaining) == (1200, 0)
    expected = {
        "source": "github",
        "source_instance": "org1",
        "created_before": "2026-12-01T00:00:00+00:00",
    }
    assert bodies == [expected, expected]


def test_ingest_derive_sends_no_body_without_filters() -> None:
    bodies: list[bytes] = []

    def handle(request: httpx.Request) -> httpx.Response:
        bodies.append(request.content)
        return httpx.Response(200, content=json.dumps({"pending": 0, "remaining": 0}))

    sdk = Honcho(
        workspace_id="w",
        base_url="http://honcho.test",
        http_client=httpx.Client(
            transport=httpx.MockTransport(handle), base_url="http://honcho.test"
        ),
    )

    sdk.ingest_derive()

    assert bodies == [b""]


@pytest.mark.asyncio
async def test_async_ingest_estimate_and_derive_one_source(client: TestClient) -> None:
    sdk = _sdk(client, _name(), auto=True)
    async_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=client.app),
        base_url=str(client.base_url),
        headers=client.headers,
    )
    sdk._async_http = AsyncHonchoHTTPClient(  # pyright: ignore[reportPrivateUsage]
        base_url=str(client.base_url), api_key=None, http_client=async_client
    )
    try:
        await sdk.aio.ingest(_records(5), derive="later")
        estimate = await sdk.aio.ingest_estimate(source="discord")
        released = await sdk.aio.ingest_derive(
            source="discord", created_before=estimate.as_of
        )
    finally:
        await async_client.aclose()

    assert estimate.total.first_import.records == 5
    assert (released.pending, released.remaining) == (5, 0)


def _after_the_dry_run(sdk: Honcho) -> None:
    """Derive Alex's first record, then everything, which ends every dry run."""
    first, _ = _two_accounts()
    sdk.ingest([first], derive="now")
    sdk.ingest_derive()


def test_release_and_discard_held_people(client: TestClient) -> None:
    sdk = _sdk(client, _name(), auto=True)
    _after_the_dry_run(sdk)
    _, github = _two_accounts()
    spam = {**github, "source_id": "github-9", "author": {"id": "g9", "name": "Spam"}}
    held = sdk.ingest([github, spam], derive="auto").records
    assert [r.derivation for r in held] == ["held", "held"]
    listed = list(sdk.ingest_peers(held=True))
    assert {p.peer_id for p in listed} == {r.peer_id for r in held}
    assert all(p.held == 1 and p.held_since is not None for p in listed)

    released = sdk.ingest_release([held[0].peer_id or ""])
    discarded = sdk.ingest_discard([held[1].peer_id or ""])

    assert (released.peers, released.records) == ([held[0].peer_id], 1)
    assert (discarded.peers, discarded.records) == ([held[1].peer_id], 1)
    status = sdk.ingest_status()
    assert (status.records.held, status.records.discarded) == (0, 1)
    with pytest.raises(ConflictError):
        sdk.ingest_release([held[0].peer_id or ""])


@pytest.mark.asyncio
async def test_async_release(client: TestClient) -> None:
    sdk = _sdk(client, _name(), auto=True)
    _after_the_dry_run(sdk)
    _, github = _two_accounts()
    [held] = sdk.ingest([github], derive="auto").records
    async_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=client.app),
        base_url=str(client.base_url),
        headers=client.headers,
    )
    sdk._async_http = AsyncHonchoHTTPClient(  # pyright: ignore[reportPrivateUsage]
        base_url=str(client.base_url), api_key=None, http_client=async_client
    )

    try:
        released = await sdk.aio.ingest_release([held.peer_id or ""])
        status = await sdk.aio.ingest_status()
    finally:
        await async_client.aclose()

    assert released.records == 1
    assert status.peers_held == 0


def test_the_hold_settings_round_trip_through_the_sdk(client: TestClient) -> None:
    from sdks.python.src.honcho.api_types import (
        OrganizerConfiguration,
        WorkspaceConfiguration,
    )

    sdk = _sdk(client, _name(), auto=True)
    sdk.ingest(_two_accounts(), derive="later")
    sdk.set_configuration(
        WorkspaceConfiguration(
            organizer=OrganizerConfiguration(hold_new_accounts=False, hold_minutes=15)
        )
    )

    organizer = sdk.get_configuration().organizer
    assert organizer is not None
    assert (organizer.hold_new_accounts, organizer.hold_minutes) == (False, 15)
