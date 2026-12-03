"""Suggested links: refresh, review, accept (a link) or dismiss, across a reset."""

import datetime
import json
from typing import Any

import pytest
from fastapi.testclient import TestClient
from nanoid import generate as generate_nanoid
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from src import crud, models
from src.crud.ingest_dry_run import end_dry_run
from src.organizer.run import refresh_suggestions

ALEX = {"id": "u1", "name": "Alex", "handle": "alex_d"}
SAM = {"id": "u2", "name": "Sam", "handle": "samwise"}
ALEX_GITHUB = {"id": "g1", "name": "alexdev", "handle": "alexdev"}
# Shares Sam's Discord handle on GitHub, but nothing else says it's Sam.
SAM_GITHUB = {"id": "g2", "name": "samwise", "handle": "samwise"}


# These tests look at what each stage suggests, so the organizer leaves every
# suggestion open; the ones about applying turn it back on.
NO_APPLY = {"organizer": {"apply": False}}


def _workspace(client: TestClient, *, auto: bool = True, apply: bool = False) -> str:
    name = f"ws-{generate_nanoid(size=10).replace('_', 'a')}"
    response = client.post(
        "/v3/workspaces",
        json={
            "id": name,
            "auto": auto,
            **({} if apply else {"configuration": NO_APPLY}),
        },
    )
    assert response.status_code in (200, 201), response.text
    return name


def _record(
    n: int, author: dict[str, Any], content: str, source: str = "discord"
) -> dict[str, Any]:
    return {
        "source": source,
        "source_instance": "acme",
        "source_id": f"{source}-{n}",
        "created_at": f"2026-11-04T10:{n:02d}:00Z",
        "container": {"id": f"{source}-chan", "name": f"{source} channel"},
        "author": author,
        "content": content,
    }


RECORDS = [
    _record(1, ALEX, "Morning! I'm alexdev on GitHub if you need reviews."),
    _record(2, SAM, "Pricing copy is done."),
    _record(3, ALEX_GITHUB, "PR: fix the onboarding link", "github"),
    _record(4, SAM_GITHUB, "PR: bump the parser", "github"),
]


def _import(client: TestClient, workspace: str) -> None:
    response = client.post(
        f"/v3/workspaces/{workspace}/ingest",
        json={"derive": "later", "records": RECORDS},
    )
    assert response.status_code == 200, response.text


def _suggestions(client: TestClient, workspace: str, **params: str) -> list[Any]:
    response = client.get(
        f"/v3/workspaces/{workspace}/ingest/suggestions", params=params
    )
    assert response.status_code == 200, response.text
    return response.json()["items"]


async def _refresh(client: TestClient, workspace: str) -> None:
    """Queue a refresh, then run it as the deriver would."""
    response = client.post(f"/v3/workspaces/{workspace}/ingest/suggestions/refresh")
    assert response.status_code == 202, response.text
    await refresh_suggestions(workspace)


async def _reset(client: TestClient, db: AsyncSession, workspace: str) -> None:
    response = client.post(f"/v3/workspaces/{workspace}/ingest/reset")
    assert response.status_code == 202, response.text
    for name in response.json()["sessions"]:
        await crud.delete_session(db, workspace, name)
    await db.commit()


@pytest.mark.asyncio
async def test_an_accepted_suggestion_links_the_accounts(
    client: TestClient,
) -> None:
    workspace = _workspace(client)
    _import(client, workspace)
    await _refresh(client, workspace)

    [high] = _suggestions(client, workspace, confidence="high")
    assert {(a["source"], a["handle"]) for a in high["accounts"]} == {
        ("discord", "alex_d"),
        ("github", "alexdev"),
    }
    assert (high["stage"], high["confidence"]) == ("rules", "high")
    assert high["evidence"][0]["signal"] == "self_reference"
    assert high["linked"] is False
    # A handle shared across platforms is only worth a look.
    [low] = _suggestions(client, workspace, confidence="low")
    assert {a["handle"] for a in low["accounts"]} == {"samwise"}
    # A stage and a confidence name one group, as `rules:low` does.
    assert _suggestions(client, workspace, stage="rules", confidence="low") == [low]
    assert len(_suggestions(client, workspace, stage="rules")) == 2
    unknown = client.get(
        f"/v3/workspaces/{workspace}/ingest/suggestions", params={"stage": "judge"}
    )
    assert unknown.status_code == 422, unknown.text
    status = client.get(f"/v3/workspaces/{workspace}/ingest/status").json()
    assert status["suggestions"]["rules"] == {"high": 1, "low": 1}

    # Accepting is linking: in the dry run, the stored records move at once.
    url = f"/v3/workspaces/{workspace}/ingest/suggestions/{high['id']}/accept"
    accepted = client.post(url)
    assert accepted.status_code == 200, accepted.text
    body = accepted.json()
    assert body["suggestion"]["status"] == "accepted"
    assert body["suggestion"]["linked"] is True
    peers = {a["peer_id"] for a in high["accounts"]}
    kept = body["link"]["peer_id"]
    assert kept in peers
    assert body["link"]["merged"] == sorted(peers - {kept})
    assert body["link"]["moved_records"] == 1

    people = client.get(f"/v3/workspaces/{workspace}/ingest/people").json()["items"]
    alex = next(p for p in people if p["peer_id"] == kept)
    assert {a["source"] for a in alex["accounts"]} == {"discord", "github"}

    # A refresh never reopens what a person decided.
    await _refresh(client, workspace)
    assert _suggestions(client, workspace, confidence="high") == []
    [kept_accepted] = _suggestions(client, workspace, status="accepted")
    assert kept_accepted["id"] == high["id"]


@pytest.mark.asyncio
async def test_a_dismissed_suggestion_stays_dismissed(client: TestClient) -> None:
    workspace = _workspace(client)
    _import(client, workspace)
    await _refresh(client, workspace)
    [low] = _suggestions(client, workspace, confidence="low")
    base = f"/v3/workspaces/{workspace}/ingest/suggestions/{low['id']}"

    assert low["keeps"] in {a["peer_id"] for a in low["accounts"]}
    dismissed = client.post(f"{base}/dismiss")
    assert dismissed.status_code == 200, dismissed.text
    assert dismissed.json()["status"] == "dismissed"
    # Accepting a dismissed suggestion is refused, so it keeps no one.
    assert dismissed.json()["keeps"] is None
    [listed] = _suggestions(client, workspace, status="dismissed")
    assert listed["keeps"] is None
    await _refresh(client, workspace)
    assert _suggestions(client, workspace, confidence="low") == []
    assert client.post(f"{base}/accept").status_code == 409
    missing = client.post(f"/v3/workspaces/{workspace}/ingest/suggestions/nope/dismiss")
    assert missing.status_code == 404


@pytest.mark.asyncio
async def test_keep_chooses_the_person_and_must_be_one_of_them(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    _import(client, workspace)
    await _refresh(client, workspace)
    [high] = _suggestions(client, workspace, confidence="high")
    await _reset(client, db_session, workspace)
    url = f"/v3/workspaces/{workspace}/ingest/suggestions/{high['id']}/accept"

    assert client.post(url, json={"keep": "someone-else"}).status_code == 409
    github = {a["source"]: a["peer_id"] for a in high["accounts"]}["github"]
    accepted = client.post(url, json={"keep": github})
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["link"]["peer_id"] == github


@pytest.mark.asyncio
async def test_accepting_keeps_the_most_complete_name_and_says_so_first(
    client: TestClient, db_session: AsyncSession
) -> None:
    """A full name is kept over a handle, even with fewer records."""
    workspace = _workspace(client)
    discord_alex = {"id": "u7", "name": "Alex Kim", "handle": "alexk"}
    github_alex = {"id": "g7", "name": "alexkim", "handle": "alexkim"}
    response = client.post(
        f"/v3/workspaces/{workspace}/ingest",
        json={
            "derive": "later",
            "records": [
                _record(1, discord_alex, "I'm alexkim on GitHub."),
                *(_record(10 + n, github_alex, f"PR {n}", "github") for n in range(3)),
            ],
        },
    )
    assert response.status_code == 200, response.text
    await _refresh(client, workspace)
    [high] = _suggestions(client, workspace, confidence="high")
    peers = {a["source"]: a["peer_id"] for a in high["accounts"]}
    assert peers["discord"].startswith("alex-kim-")
    assert high["keeps"] == peers["discord"]

    await _reset(client, db_session, workspace)
    url = f"/v3/workspaces/{workspace}/ingest/suggestions/{high['id']}/accept"
    accepted = client.post(url)
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["link"]["peer_id"] == high["keeps"]
    # Linked: accepting it again would link nothing.
    assert accepted.json()["suggestion"]["keeps"] is None
    [listed] = _suggestions(client, workspace, status="accepted")
    assert listed["keeps"] is None


@pytest.mark.asyncio
async def test_an_account_linked_into_a_full_name_counts_as_that_name(
    client: TestClient, db_session: AsyncSession
) -> None:
    """A person is ranked by its own name, not by the account a suggestion names."""
    workspace = _workspace(client)
    linear_alex = {"id": "l1", "name": "Alex Kim"}
    records = [
        *(_record(n, ALEX, f"Morning {n}") for n in range(1, 4)),
        _record(4, ALEX, "I'm alexdev on GitHub if you need reviews."),
        _record(5, ALEX_GITHUB, "PR: fix the onboarding link", "github"),
        _record(6, linear_alex, "Filed the onboarding bug", "linear"),
    ]

    def send() -> None:
        response = client.post(
            f"/v3/workspaces/{workspace}/ingest",
            json={"derive": "later", "records": records},
        )
        assert response.status_code == 200, response.text

    send()
    people = client.get(f"/v3/workspaces/{workspace}/ingest/people").json()["items"]
    by_source = {p["accounts"][0]["source"]: p["peer_id"] for p in people}
    await _reset(client, db_session, workspace)
    # GitHub's alexdev is linked into Alex Kim by hand.
    linked = client.post(
        f"/v3/workspaces/{workspace}/ingest/link",
        json={"peers": [by_source["linear"], by_source["github"]]},
    )
    assert linked.status_code == 200, linked.text
    send()
    await _refresh(client, workspace)
    [claim] = [
        s
        for s in _suggestions(client, workspace, status="all")
        if {a["id"] for a in s["accounts"]} == {"u1", "g1"}
    ]

    # Discord's Alex has more records, and alexdev is one word too, but
    # alexdev is Alex Kim now.
    assert claim["keeps"] == by_source["linear"]
    await _reset(client, db_session, workspace)
    url = f"/v3/workspaces/{workspace}/ingest/suggestions/{claim['id']}/accept"
    accepted = client.post(url)
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["link"]["peer_id"] == by_source["linear"]


@pytest.mark.asyncio
async def test_suggestions_need_an_auto_workspace(client: TestClient) -> None:
    workspace = _workspace(client, auto=False)
    base = f"/v3/workspaces/{workspace}/ingest/suggestions"
    assert client.post(f"{base}/refresh").status_code == 409
    assert client.get(base).status_code == 409


@pytest.mark.asyncio
async def test_one_waiting_refresh_covers_the_next_request(
    client: TestClient,
) -> None:
    workspace = _workspace(client)
    url = f"/v3/workspaces/{workspace}/ingest/suggestions/refresh"
    assert client.post(url).json() == {"queued": True}
    assert client.post(url).json() == {"queued": False}
    status = client.get(f"/v3/workspaces/{workspace}/ingest/status").json()
    assert status["suggestions"]["refreshing"] is True


@pytest.mark.asyncio
async def test_deleting_the_workspace_deletes_its_suggestions(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    _import(client, workspace)
    await _refresh(client, workspace)
    assert _suggestions(client, workspace)

    await crud.delete_workspace(db_session, workspace)
    await db_session.commit()
    left = await db_session.scalars(
        select(models.IngestSuggestion).where(
            models.IngestSuggestion.workspace_name == workspace
        )
    )
    assert list(left) == []


@pytest.mark.asyncio
async def test_a_participant_only_account_is_matched_on_its_email(
    client: TestClient,
) -> None:
    workspace = _workspace(client)
    records = [
        # Meeting notes name an attendee by email; Slack has the same person.
        {
            **_record(1, {"id": "notes", "name": "Notes"}, "Sync notes", "granola"),
            "participants": [
                {"id": "attendee-1", "name": "Riley O", "email": "Riley@Team.example"}
            ],
        },
        _record(
            2,
            {"id": "s1", "name": "Riley", "email": "riley@team.example"},
            "Shipping today",
            "slack",
        ),  # fmt: skip
    ]
    response = client.post(
        f"/v3/workspaces/{workspace}/ingest",
        json={"derive": "later", "records": records},
    )
    assert response.status_code == 200, response.text
    await _refresh(client, workspace)

    [high] = _suggestions(client, workspace, confidence="high")
    assert {a["id"] for a in high["accounts"]} == {"attendee-1", "s1"}
    assert high["evidence"][0] == {
        "signal": "email",
        "level": "strong",
        "detail": "same email address",
    }
    # The digest is never shown.
    assert "team.example" not in json.dumps(high).casefold()


@pytest.mark.asyncio
async def test_an_explicit_peer_id_matches_a_username_exactly(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    explicit = {
        **_record(1, ALEX, "From the app", "app"),
        "author": None,
        "peer_id": "alex-nguyen-4f2a",
    }
    records = [
        explicit,
        _record(2, {"id": "u9", "name": "Alex", "handle": "alex-nguyen-4f2a"}, "hi"),
    ]
    response = client.post(
        f"/v3/workspaces/{workspace}/ingest",
        json={"derive": "later", "records": records},
    )
    assert response.status_code == 200, response.text
    await _refresh(client, workspace)

    [high] = _suggestions(client, workspace, confidence="high")
    assert {a["source"] for a in high["accounts"]} == {"explicit", "discord"}
    await _reset(client, db_session, workspace)
    accepted = client.post(
        f"/v3/workspaces/{workspace}/ingest/suggestions/{high['id']}/accept"
    )
    assert accepted.status_code == 200, accepted.text
    # The explicit peer can't be merged away: it is kept.
    assert accepted.json()["link"]["peer_id"] == "alex-nguyen-4f2a"


@pytest.mark.asyncio
async def test_a_refresh_writes_nothing_to_a_workspace_deleted_meanwhile(
    client: TestClient, db_session: AsyncSession
) -> None:
    from src.crud.ingest_suggestions import load_inputs, save_suggestions
    from src.organizer.identity import suggest

    workspace = _workspace(client)
    _import(client, workspace)
    old_id = await db_session.scalar(
        select(models.Workspace.id).where(models.Workspace.name == workspace)
    )
    inputs = await load_inputs(db_session, workspace)
    found = suggest(inputs.accounts, inputs.posts)
    assert found

    # Deleted, then made again under the same name, after the refresh read it.
    await crud.delete_workspace(db_session, workspace)
    await db_session.commit()
    _workspace_named(client, workspace)
    written = await save_suggestions(
        db_session, workspace, old_id or "", found, inputs.snapshots,
        datetime.datetime.now(datetime.UTC),
    )  # fmt: skip
    await db_session.commit()
    assert written == 0
    assert _suggestions(client, workspace, status="all") == []


def _workspace_named(client: TestClient, name: str) -> None:
    response = client.post(
        "/v3/workspaces",
        json={"id": name, "auto": True, "configuration": NO_APPLY},
    )
    assert response.status_code in (200, 201), response.text


@pytest.mark.asyncio
async def test_a_refresh_requested_while_one_runs_is_queued_behind_it(
    client: TestClient, db_session: AsyncSession
) -> None:
    from src.deriver.enqueue import insert_organize_task
    from src.utils.queue_payload import create_organize_payload
    from src.utils.work_unit import construct_work_unit_key

    workspace = _workspace(client)
    assert await insert_organize_task(db_session, workspace) is True
    assert await insert_organize_task(db_session, workspace) is False
    # A worker claims it: the running refresh may have read too early.
    key = construct_work_unit_key(workspace, create_organize_payload())
    db_session.add(models.ActiveQueueSession(work_unit_key=key))
    await db_session.flush()
    assert await insert_organize_task(db_session, workspace) is True
    assert await insert_organize_task(db_session, workspace) is False
    await db_session.rollback()


@pytest.mark.asyncio
async def test_status_all_lists_every_state(client: TestClient) -> None:
    workspace = _workspace(client)
    _import(client, workspace)
    await _refresh(client, workspace)
    [low] = _suggestions(client, workspace, confidence="low")
    client.post(f"/v3/workspaces/{workspace}/ingest/suggestions/{low['id']}/dismiss")

    assert {s["status"] for s in _suggestions(client, workspace, status="all")} == {
        "open",
        "dismissed",
    }
    assert len(_suggestions(client, workspace)) == 1  # open, the default


@pytest.mark.asyncio
async def test_accept_keeps_a_peer_link_cant_merge_away(
    client: TestClient, db_session: AsyncSession
) -> None:
    """An account already linked into an explicit peer keeps that peer."""
    workspace = _workspace(client)
    discord_alex = {"id": "u9", "name": "Alex", "handle": "alexn"}
    github_alex = {"id": "g9", "name": "alexn", "handle": "alexn"}
    explicit = {**_record(1, ALEX, "From the app", "app"), "author": None}
    explicit["peer_id"] = "alex-nguyen"
    records = [
        explicit,
        _record(2, discord_alex, "I'm alexn on GitHub, by the way."),
        *(_record(10 + n, github_alex, f"PR {n}", "github") for n in range(3)),
    ]

    def send() -> None:
        response = client.post(
            f"/v3/workspaces/{workspace}/ingest",
            json={"derive": "later", "records": records},
        )
        assert response.status_code == 200, response.text

    send()
    discord_peer = next(
        p["peer_id"]
        for p in client.get(f"/v3/workspaces/{workspace}/ingest/people").json()["items"]
        if any(a["source"] == "discord" for a in p["accounts"])
    )
    await _reset(client, db_session, workspace)
    linked = client.post(
        f"/v3/workspaces/{workspace}/ingest/link",
        json={"peers": ["alex-nguyen", discord_peer]},
    )
    assert linked.status_code == 200, linked.text
    send()
    await _refresh(client, workspace)
    [high] = _suggestions(client, workspace, confidence="high")
    await _reset(client, db_session, workspace)

    # GitHub has more records, but the explicit peer can't be merged away.
    assert high["keeps"] == "alex-nguyen"
    accepted = client.post(
        f"/v3/workspaces/{workspace}/ingest/suggestions/{high['id']}/accept"
    )
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["link"]["peer_id"] == "alex-nguyen"


@pytest.mark.asyncio
async def test_accept_keeps_a_peer_holding_an_account_without_an_id(
    client: TestClient, db_session: AsyncSession
) -> None:
    """Linked into a person known only by name, an account keeps that person."""
    workspace = _workspace(client)
    notes = {
        **_record(1, {"id": "notes", "name": "Notes"}, "Sync notes", "granola"),
        "participants": [{"name": "Riley O"}],
    }
    discord_riley = {"id": "u5", "name": "Riley", "email": "riley@team.example"}
    github_riley = {"id": "g5", "name": "rileyo", "email": "riley@team.example"}
    records = [
        notes,
        _record(2, discord_riley, "Shipping today"),
        *(_record(10 + n, github_riley, f"PR {n}", "github") for n in range(3)),
    ]

    def send() -> None:
        response = client.post(
            f"/v3/workspaces/{workspace}/ingest",
            json={"derive": "later", "records": records},
        )
        assert response.status_code == 200, response.text

    send()
    people = client.get(f"/v3/workspaces/{workspace}/ingest/people").json()["items"]
    by_name = {p["display_name"]: p["peer_id"] for p in people}
    await _reset(client, db_session, workspace)
    linked = client.post(
        f"/v3/workspaces/{workspace}/ingest/link",
        json={"peers": [by_name["Riley O"], by_name["Riley"]]},
    )
    assert linked.status_code == 200, linked.text
    send()
    await _refresh(client, workspace)
    [high] = [
        s
        for s in _suggestions(client, workspace, confidence="high")
        if {a["id"] for a in s["accounts"]} == {"u5", "g5"}
    ]
    await _reset(client, db_session, workspace)

    # GitHub has more records, but the person known by name can't be merged away.
    assert high["keeps"] == by_name["Riley O"]
    accepted = client.post(
        f"/v3/workspaces/{workspace}/ingest/suggestions/{high['id']}/accept"
    )
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["link"]["peer_id"] == by_name["Riley O"]


@pytest.mark.asyncio
async def test_dismissing_one_of_two_claims_lets_the_other_be_high(
    client: TestClient,
) -> None:
    # Two Discord accounts both say they're alexdev on GitHub: accepting both
    # would make them one person, so neither is high until one is dismissed.
    workspace = _workspace(client)
    response = client.post(
        f"/v3/workspaces/{workspace}/ingest",
        json={
            "derive": "later",
            "records": [
                _record(1, ALEX, "I'm alexdev on GitHub"),
                _record(2, SAM, "I'm alexdev on GitHub"),
                _record(3, ALEX_GITHUB, "PR: fix the onboarding link", "github"),
            ],
        },
    )
    assert response.status_code == 200, response.text
    await _refresh(client, workspace)

    def handles(suggestion: Any) -> set[str]:
        return {a["handle"] for a in suggestion["accounts"]}

    claims = [s for s in _suggestions(client, workspace) if "alexdev" in handles(s)]
    assert {s["confidence"] for s in claims} == {"low"}
    [sams] = [s for s in claims if "samwise" in handles(s)]
    base = f"/v3/workspaces/{workspace}/ingest/suggestions"
    assert client.post(f"{base}/{sams['id']}/dismiss").status_code == 200

    await _refresh(client, workspace)
    [high] = _suggestions(client, workspace, confidence="high")
    assert handles(high) == {"alex_d", "alexdev"}


@pytest.mark.asyncio
async def test_a_stored_high_suggestion_a_new_claim_conflicts_with_drops_to_low(
    client: TestClient,
) -> None:
    # Alex says they're alexdev on GitHub: high. Then Sam says the same, so
    # accepting both would make Alex and Sam one person. The suggestion an
    # earlier refresh stored as high drops to low with the conflict, so
    # accepting every high one can't join them.
    workspace = _workspace(client)
    _import(client, workspace)
    await _refresh(client, workspace)
    [high] = _suggestions(client, workspace, confidence="high")
    assert {a["handle"] for a in high["accounts"]} == {"alex_d", "alexdev"}

    response = client.post(
        f"/v3/workspaces/{workspace}/ingest",
        json={
            "derive": "later",
            "records": [_record(5, SAM, "I'm alexdev on GitHub")],
        },
    )
    assert response.status_code == 200, response.text
    await _refresh(client, workspace)

    assert _suggestions(client, workspace, confidence="high") == []
    [alex] = [s for s in _suggestions(client, workspace) if s["id"] == high["id"]]
    assert alex["confidence"] == "low"
    assert "conflict" in {e["signal"] for e in alex["evidence"]}


def _answer(verdict: str, reason: str) -> Any:
    from src.llm.types import HonchoLLMCallResponse
    from src.organizer.judge import Answer

    return HonchoLLMCallResponse(
        content=Answer(verdict=verdict, reason=reason),  # pyright: ignore[reportArgumentType]
        input_tokens=500,
        output_tokens=50,
        finish_reasons=["stop"],
    )


def _roster(*groups: list[tuple[str, str]]) -> Any:
    """A fake roster call grouping accounts by (source, handle), 1,100 tokens a call."""
    from src.llm.types import HonchoLLMCallResponse
    from src.organizer.roster import Group, Groups

    async def reply(**kwargs: Any) -> Any:
        listing = kwargs["prompt"].split("Accounts:\n", 1)[1]
        numbers: dict[tuple[str, str], int] = {}
        for line in listing.splitlines():
            if line.startswith(" "):
                continue
            number, source, names = line.split(" | ")[:3]
            for name in names.split(", "):
                numbers[(source, name)] = int(number)
        found = [
            Group(ids=[numbers[k] for k in group], reason="one person")
            for group in groups
            if all(k in numbers for k in group)
        ]
        return HonchoLLMCallResponse(
            content=Groups(groups=found),
            input_tokens=1000,
            output_tokens=100,
            finish_reasons=["stop"],
        )

    return reply


SAMS = [("discord", "samwise"), ("github", "samwise")]


@pytest.mark.asyncio
async def test_the_roster_links_a_pair_the_rules_leave_low(
    client: TestClient, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import AsyncMock, patch

    from src.config import settings

    monkeypatch.setattr(settings.ORGANIZER, "LEVEL", "medium")
    workspace = _workspace(client)
    _import(client, workspace)
    call = AsyncMock(side_effect=_roster(SAMS))
    with patch("src.organizer.roster.honcho_llm_call", call):
        await _refresh(client, workspace)

    # One call reads every account; the model is the medium one.
    assert call.await_count == 1
    assert call.await_args is not None
    assert call.await_args.kwargs["model_config"].model == "claude-sonnet-5-5"
    [judged] = _suggestions(client, workspace, stage="model")
    assert judged["confidence"] == "high"
    assert {a["handle"] for a in judged["accounts"]} == {"samwise"}
    assert judged["evidence"][-1] == {
        "signal": "model",
        "level": "strong",
        "detail": "one person",
    }
    [rules_high] = _suggestions(client, workspace, stage="rules")
    assert rules_high["confidence"] == "high"
    status = client.get(f"/v3/workspaces/{workspace}/ingest/status")
    assert status.json()["suggestions"]["model"] == {"high": 1, "low": 0}
    cost = await db_session.scalar(
        select(models.IngestSuggestion.organizer_tokens).where(
            models.IngestSuggestion.workspace_name == workspace,
            models.IngestSuggestion.stage == "model",
        )
    )
    assert cost == 1100


@pytest.mark.asyncio
async def test_the_roster_finds_a_pair_the_rules_never_compared(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import AsyncMock, patch

    from src.config import settings

    monkeypatch.setattr(settings.ORGANIZER, "LEVEL", "medium")
    workspace = _workspace(client)
    robin = {"id": "u7", "name": "Robin", "handle": "robin_q"}
    rq = {"id": "g7", "name": "rq77", "handle": "rq77"}
    response = client.post(
        f"/v3/workspaces/{workspace}/ingest",
        json={
            "derive": "later",
            "records": [
                _record(1, robin, "Shipping the parser today"),
                _record(2, rq, "PR: parser rewrite", "github"),
            ],
        },
    )
    assert response.status_code == 200, response.text
    with patch(
        "src.organizer.roster.honcho_llm_call", AsyncMock(side_effect=_roster())
    ):
        await _refresh(client, workspace)
    assert _suggestions(client, workspace) == []  # nothing for the rules or the model

    call = AsyncMock(side_effect=_roster([("discord", "robin_q"), ("github", "rq77")]))
    with patch("src.organizer.roster.honcho_llm_call", call):
        await _refresh(client, workspace)

    [found] = _suggestions(client, workspace)
    assert (found["stage"], found["confidence"]) == ("model", "high")
    assert [e["signal"] for e in found["evidence"]] == ["model"]

    # A later pass that no longer groups them leaves nothing behind it.
    with patch(
        "src.organizer.roster.honcho_llm_call", AsyncMock(side_effect=_roster())
    ):
        await _refresh(client, workspace)
    assert _suggestions(client, workspace) == []


@pytest.mark.asyncio
async def test_a_model_alone_never_links_two_accounts_of_one_source(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import AsyncMock, patch

    from src.config import settings

    monkeypatch.setattr(settings.ORGANIZER, "LEVEL", "medium")
    workspace = _workspace(client)
    casey = {"id": "u8", "name": "Casey", "handle": "casey_7"}
    casey2 = {"id": "u9", "name": "Casey", "handle": "Casey_7"}
    response = client.post(
        f"/v3/workspaces/{workspace}/ingest",
        json={
            "derive": "later",
            "records": [_record(1, casey, "Morning"), _record(2, casey2, "Hi all")],
        },
    )
    assert response.status_code == 200, response.text
    call = AsyncMock(
        side_effect=_roster([("discord", "casey_7"), ("discord", "Casey_7")])
    )
    with patch("src.organizer.roster.honcho_llm_call", call):
        await _refresh(client, workspace)

    [found] = _suggestions(client, workspace)
    assert (found["stage"], found["confidence"]) == ("model", "low")
    assert found["evidence"][-1]["signal"] == "conflict"


@pytest.mark.asyncio
async def test_a_workspace_can_turn_the_model_work_off(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import AsyncMock, patch

    from src.config import settings

    monkeypatch.setattr(settings.ORGANIZER, "LEVEL", "medium")
    workspace = _workspace(client)
    response = client.put(
        f"/v3/workspaces/{workspace}",
        json={"configuration": {"organizer": {"level": "off", "apply": False}}},
    )
    assert response.status_code == 200, response.text
    _import(client, workspace)
    call = AsyncMock(side_effect=_roster(SAMS))
    with patch("src.organizer.roster.honcho_llm_call", call):
        await _refresh(client, workspace)

    call.assert_not_awaited()
    assert _suggestions(client, workspace, stage="model") == []
    assert len(_suggestions(client, workspace, stage="rules", confidence="low")) == 1


@pytest.mark.asyncio
async def test_low_reads_the_roster_with_the_smaller_model(
    client: TestClient,
) -> None:
    from unittest.mock import AsyncMock, patch

    workspace = _workspace(client)
    response = client.put(
        f"/v3/workspaces/{workspace}",
        json={"configuration": {"organizer": {"level": "low", "apply": False}}},
    )
    assert response.status_code == 200, response.text
    _import(client, workspace)
    call = AsyncMock(side_effect=_roster(SAMS))
    with patch("src.organizer.roster.honcho_llm_call", call):
        await _refresh(client, workspace)

    assert call.await_args is not None
    assert call.await_args.kwargs["model_config"].model == "claude-haiku-5-5"
    assert len(_suggestions(client, workspace, stage="model", confidence="high")) == 1


@pytest.mark.asyncio
async def test_at_high_the_judge_settles_what_the_passes_disagree_on(
    client: TestClient, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import AsyncMock, patch

    from src.config import settings

    monkeypatch.setattr(settings.ORGANIZER, "LEVEL", "high")
    workspace = _workspace(client)
    _import(client, workspace)
    answers = iter([_roster(SAMS), _roster()])

    async def one_each(**kwargs: Any) -> Any:
        return await next(answers)(**kwargs)

    passes = AsyncMock(side_effect=one_each)
    judge = AsyncMock(return_value=_answer("same", "samwise on both"))
    with (
        patch("src.organizer.roster.honcho_llm_call", passes),
        patch("src.organizer.judge.honcho_llm_call", judge),
    ):
        await _refresh(client, workspace)

    assert passes.await_count == 2
    # Only one pass grouped Sam's accounts: the judge decides, reading
    # ordinary messages the roster doesn't show.
    assert judge.await_count == 1
    assert judge.await_args is not None
    assert "Pricing copy is done." in judge.await_args.kwargs["prompt"]
    [judged] = _suggestions(client, workspace, stage="model")
    assert judged["confidence"] == "high"
    assert judged["evidence"][-1]["detail"] == "samwise on both"
    cost = await db_session.scalar(
        select(models.IngestSuggestion.organizer_tokens).where(
            models.IngestSuggestion.workspace_name == workspace,
            models.IngestSuggestion.stage == "model",
        )
    )
    # Both roster passes' share, and the judge's call.
    assert cost == 2200 + 550


@pytest.mark.asyncio
async def test_at_high_a_different_verdict_withdraws_the_open_suggestion(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import AsyncMock, patch

    from src.config import settings

    workspace = _workspace(client)
    _import(client, workspace)
    await _refresh(client, workspace)  # model work off: a rules:low pair
    assert len(_suggestions(client, workspace, stage="rules", confidence="low")) == 1

    monkeypatch.setattr(settings.ORGANIZER, "LEVEL", "high")
    # Neither pass groups Sam's accounts, so the judge reads the rules' low pair.
    passes = AsyncMock(side_effect=_roster())
    judge = AsyncMock(return_value=_answer("different", "two people, two projects"))
    with (
        patch("src.organizer.roster.honcho_llm_call", passes),
        patch("src.organizer.judge.honcho_llm_call", judge),
    ):
        await _refresh(client, workspace)

    assert judge.await_count == 1
    assert _suggestions(client, workspace, confidence="low") == []
    assert len(_suggestions(client, workspace, confidence="high")) == 1


@pytest.mark.asyncio
async def test_nothing_is_read_after_a_reset(
    client: TestClient, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import AsyncMock, patch

    from src.config import settings

    workspace = _workspace(client)
    _import(client, workspace)
    await _refresh(client, workspace)
    await _reset(client, db_session, workspace)

    monkeypatch.setattr(settings.ORGANIZER, "LEVEL", "high")
    passes = AsyncMock(side_effect=_roster(SAMS))
    with patch("src.organizer.roster.honcho_llm_call", passes):
        await _refresh(client, workspace)

    passes.assert_not_awaited()
    assert len(_suggestions(client, workspace, stage="rules", confidence="low")) == 1


@pytest.mark.asyncio
async def test_a_pair_the_roster_no_longer_groups_drops_to_low(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import AsyncMock, patch

    from src.config import settings

    monkeypatch.setattr(settings.ORGANIZER, "LEVEL", "medium")
    workspace = _workspace(client)
    _import(client, workspace)
    with patch(
        "src.organizer.roster.honcho_llm_call", AsyncMock(side_effect=_roster(SAMS))
    ):
        await _refresh(client, workspace)
    [judged] = _suggestions(client, workspace, stage="model")
    assert judged["confidence"] == "high"

    with patch(
        "src.organizer.roster.honcho_llm_call", AsyncMock(side_effect=_roster())
    ):
        await _refresh(client, workspace)

    # Accepting every high suggestion must not take a link the model no
    # longer stands behind.
    [sam] = [s for s in _suggestions(client, workspace) if s["id"] == judged["id"]]
    assert sam["confidence"] == "low"


DEPLOY_BOT = {"id": "b1", "name": "Deploy Bot", "handle": "deploy_bot"}


def _alerts_records() -> list[dict[str, Any]]:
    """12 templated alerts in one channel from an unflagged account, then a chat."""
    records = [
        {
            **_record(n, DEPLOY_BOT, f"Deploy finished | **web-{n}** in {n} minutes"),
            "container": {"id": "alerts", "name": "alerts"},
        }
        for n in range(1, 13)
    ]
    records += [
        _record(20 + n, ALEX, text)
        for n, text in enumerate(["Morning!", "Lunch?", "Reviewing the parser PR"])
    ]
    return records


def _import_alerts(client: TestClient, workspace: str) -> None:
    response = client.post(
        f"/v3/workspaces/{workspace}/ingest",
        json={"derive": "later", "records": _alerts_records()},
    )
    assert response.status_code == 200, response.text


@pytest.mark.asyncio
async def test_an_unflagged_bot_and_its_channel_are_suggested_and_excluded(
    client: TestClient,
) -> None:
    workspace = _workspace(client)
    _import_alerts(client, workspace)
    await _refresh(client, workspace)

    [bot] = _suggestions(client, workspace, kind="bot")
    assert bot["confidence"] == "high"
    assert [a["handle"] for a in bot["accounts"]] == ["deploy_bot"]
    # The records are a minute apart: a schedule too.
    assert [e["signal"] for e in bot["evidence"]] == [
        "bot_name",
        "templated",
        "schedule",
    ]
    assert bot["excluded"] is False
    [noisy] = _suggestions(client, workspace, kind="noisy_session")
    assert noisy["confidence"] == "low"  # every record, but fewer than 20
    assert noisy["accounts"] == []
    assert noisy["session"]["display_name"] == "alerts"
    assert noisy["session"]["records"] == 12
    status = client.get(f"/v3/workspaces/{workspace}/ingest/status").json()
    assert status["suggestions"]["bots"] == {"high": 1, "low": 0}
    assert status["suggestions"]["noisy_sessions"] == {"high": 0, "low": 1}
    assert status["suggestions"]["rules"] == {"high": 0, "low": 0}

    base = f"/v3/workspaces/{workspace}/ingest/suggestions"
    refused = client.post(f"{base}/{bot['id']}/accept", json={"keep": "anyone"})
    assert refused.status_code == 422, refused.text
    accepted = client.post(f"{base}/{bot['id']}/accept")
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["link"] is None
    assert accepted.json()["suggestion"]["excluded"] is True
    people = client.get(f"/v3/workspaces/{workspace}/ingest/people").json()["items"]
    [person] = [p for p in people if p["peer_id"] == bot["accounts"][0]["peer_id"]]
    assert person["modeled"] is False

    accepted = client.post(f"{base}/{noisy['id']}/accept")
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["suggestion"]["excluded"] is True
    sessions = client.get(f"/v3/workspaces/{workspace}/ingest/sessions").json()
    [session] = [
        s
        for s in sessions["items"]
        if s["session_id"] == noisy["session"]["session_id"]
    ]
    assert session["modeled"] is False


@pytest.mark.asyncio
async def test_a_dismissed_bot_suggestion_stays_dismissed(client: TestClient) -> None:
    workspace = _workspace(client)
    _import_alerts(client, workspace)
    await _refresh(client, workspace)
    [bot] = _suggestions(client, workspace, kind="bot")
    base = f"/v3/workspaces/{workspace}/ingest/suggestions"
    assert client.post(f"{base}/{bot['id']}/dismiss").status_code == 200

    await _refresh(client, workspace)

    assert _suggestions(client, workspace, kind="bot") == []
    [dismissed] = _suggestions(client, workspace, kind="bot", status="dismissed")
    assert dismissed["id"] == bot["id"]
    people = client.get(f"/v3/workspaces/{workspace}/ingest/people").json()["items"]
    assert all(p["modeled"] for p in people)


@pytest.mark.asyncio
async def test_an_accepted_bot_still_counts_toward_a_noisy_session(
    client: TestClient,
) -> None:
    workspace = _workspace(client)
    _import_alerts(client, workspace)
    await _refresh(client, workspace)
    [bot] = _suggestions(client, workspace, kind="bot")
    base = f"/v3/workspaces/{workspace}/ingest/suggestions"
    assert client.post(f"{base}/{bot['id']}/accept").status_code == 200

    # The accepted bot is excluded now, so the rules no longer suggest it; its
    # records still make the channel noisy as it grows.
    more = [
        {
            **_record(n, DEPLOY_BOT, f"Deploy finished | **web-{n}** in {n} minutes"),
            "container": {"id": "alerts", "name": "alerts"},
        }
        for n in range(40, 50)
    ]
    response = client.post(
        f"/v3/workspaces/{workspace}/ingest", json={"derive": "later", "records": more}
    )
    assert response.status_code == 200, response.text
    await _refresh(client, workspace)

    [noisy] = _suggestions(client, workspace, kind="noisy_session")
    assert noisy["confidence"] == "high"
    assert noisy["evidence"][0]["detail"] == "22 of its 22 records come from bots"


@pytest.mark.asyncio
async def test_a_bot_whose_person_holds_another_account_is_not_excluded(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    _import_alerts(client, workspace)
    await _refresh(client, workspace)
    [bot] = _suggestions(client, workspace, kind="bot")
    # Alex's account is on the bot's person too, as a link would leave it.
    await db_session.execute(
        models.IngestPeerBinding.__table__.update()
        .where(
            models.IngestPeerBinding.workspace_name == workspace,
            models.IngestPeerBinding.key_value == ALEX["id"],
        )
        .values(peer_name=bot["accounts"][0]["peer_id"])
    )
    await db_session.commit()

    base = f"/v3/workspaces/{workspace}/ingest/suggestions"
    refused = client.post(f"{base}/{bot['id']}/accept")

    assert refused.status_code == 409, refused.text
    [still] = _suggestions(client, workspace, kind="bot")
    assert still["status"] == "open"
    assert still["excluded"] is False


@pytest.mark.asyncio
async def test_a_dismissed_bot_does_not_count_toward_a_noisy_session(
    client: TestClient,
) -> None:
    workspace = _workspace(client)
    _import_alerts(client, workspace)
    await _refresh(client, workspace)
    [bot] = _suggestions(client, workspace, kind="bot")
    base = f"/v3/workspaces/{workspace}/ingest/suggestions"
    assert client.post(f"{base}/{bot['id']}/dismiss").status_code == 200

    more = [
        {
            **_record(n, DEPLOY_BOT, f"Deploy finished | **web-{n}** in {n} minutes"),
            "container": {"id": "alerts", "name": "alerts"},
        }
        for n in range(40, 50)
    ]
    response = client.post(
        f"/v3/workspaces/{workspace}/ingest", json={"derive": "later", "records": more}
    )
    assert response.status_code == 200, response.text
    await _refresh(client, workspace)

    # Not raised to high on records a person said aren't a bot's.
    [noisy] = _suggestions(client, workspace, kind="noisy_session")
    assert noisy["confidence"] == "low"
    assert noisy["evidence"][0]["detail"] == "12 of its 12 records come from bots"


@pytest.mark.asyncio
async def test_a_framing_occasional_authors_share_is_not_a_template(
    client: TestClient,
) -> None:
    # One person writes six review comments; three others write one each, to
    # them. Every comment opens with the connector's framing, which makes the
    # person look templated unless the occasional authors count too.
    maintainer = {"id": "m1", "name": "Robin", "handle": "robin"}
    texts = [
        "Looks good, merging",
        "Can you add a test?",
        "Nit: rename this",
        "Thanks!",
        "Rebased on main",
        "Approved",
    ]
    records = [
        {
            **_record(n, maintainer, f"Comment on PR #{n}:\n{text}", "github"),
            # Irregular times: a fixed interval would be a schedule.
            "created_at": f"2026-11-04T{9 + n}:{(n * n * 7) % 60:02d}:00Z",
        }
        for n, text in enumerate(texts, start=1)
    ]
    for n, person in enumerate(
        [ALEX_GITHUB, SAM_GITHUB, {"id": "g3", "name": "kimlee", "handle": "kimlee"}],
        start=10,
    ):
        records.append(
            {
                **_record(
                    n, person, f"Comment on PR #{n}:\n@robin please look", "github"
                ),
                "participants": [maintainer],
            }
        )
    response = client.post(
        f"/v3/workspaces/{_workspace(client)}/ingest",
        json={"derive": "later", "records": records},
    )
    workspace = response.url.path.split("/")[3]
    assert response.status_code == 200, response.text
    await _refresh(client, workspace)

    assert _suggestions(client, workspace, kind="bot") == []


@pytest.mark.asyncio
async def test_the_model_work_is_skipped_without_an_api_key(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import AsyncMock, patch

    from src.config import settings

    monkeypatch.setattr(settings.ORGANIZER, "LEVEL", "medium")
    monkeypatch.setattr(settings.LLM, "ANTHROPIC_API_KEY", None)
    workspace = _workspace(client)
    _import(client, workspace)
    call = AsyncMock(side_effect=_roster(SAMS))
    with patch("src.organizer.roster.honcho_llm_call", call):
        await _refresh(client, workspace)

    call.assert_not_awaited()
    assert _suggestions(client, workspace, stage="model") == []
    assert len(_suggestions(client, workspace, stage="rules", confidence="low")) == 1


def test_a_fallback_with_a_key_keeps_the_model_reachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.config import ConfiguredModelSettings, settings
    from src.organizer.run import model_reachable

    monkeypatch.setattr(settings.LLM, "ANTHROPIC_API_KEY", None)
    monkeypatch.setattr(settings.LLM, "OPENAI_API_KEY", "fake-openai-key")
    config = ConfiguredModelSettings.model_validate(
        {
            "transport": "anthropic",
            "model": "claude-haiku-5-5",
            "fallback": {"transport": "openai", "model": "gpt-5.4-mini"},
        }
    )
    assert model_reachable(config)

    monkeypatch.setattr(settings.LLM, "OPENAI_API_KEY", None)
    assert not model_reachable(config)


@pytest.mark.asyncio
async def test_at_high_a_confident_decision_model_spares_the_llm(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import AsyncMock, patch

    from src.config import DecisionModelSettings, settings
    from src.organizer.decision import Probability

    monkeypatch.setattr(settings.ORGANIZER, "LEVEL", "high")
    monkeypatch.setattr(
        settings.ORGANIZER,
        "DECISION_MODEL",
        DecisionModelSettings(BASE_URL="http://kev.test"),
    )
    workspace = _workspace(client)
    _import(client, workspace)

    async def confident(pairs: Any, *_args: Any, **_kwargs: Any) -> Any:
        return {c.accounts: Probability(same=0.98, tokens=90) for c in pairs}

    llm = AsyncMock(return_value=_answer("unsure", "unused"))
    with (
        patch("src.organizer.roster.honcho_llm_call", AsyncMock(side_effect=_roster())),
        patch("src.organizer.decision.ask", side_effect=confident),
        patch("src.organizer.judge.honcho_llm_call", llm),
    ):
        await _refresh(client, workspace)

    llm.assert_not_awaited()
    [judged] = _suggestions(client, workspace, stage="model")
    assert judged["confidence"] == "high"
    assert "decision model" in judged["evidence"][-1]["detail"]


@pytest.mark.asyncio
async def test_at_high_a_pair_the_decision_model_passes_on_costs_both_calls(
    client: TestClient, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import AsyncMock, patch

    from src.config import DecisionModelSettings, settings
    from src.organizer.decision import Probability

    monkeypatch.setattr(settings.ORGANIZER, "LEVEL", "high")
    monkeypatch.setattr(
        settings.ORGANIZER,
        "DECISION_MODEL",
        DecisionModelSettings(BASE_URL="http://kev.test"),
    )
    workspace = _workspace(client)
    _import(client, workspace)

    async def unsure(pairs: Any, *_args: Any, **_kwargs: Any) -> Any:
        return {c.accounts: Probability(same=0.5, tokens=90) for c in pairs}

    llm = AsyncMock(return_value=_answer("same", "samwise on both"))
    with (
        patch("src.organizer.roster.honcho_llm_call", AsyncMock(side_effect=_roster())),
        patch("src.organizer.decision.ask", side_effect=unsure),
        patch("src.organizer.judge.honcho_llm_call", llm),
    ):
        await _refresh(client, workspace)

    assert llm.await_count == 1
    cost = await db_session.scalar(
        select(models.IngestSuggestion.organizer_tokens).where(
            models.IngestSuggestion.workspace_name == workspace,
            models.IngestSuggestion.stage == "model",
        )
    )
    assert cost == 90 + 550


@pytest.mark.asyncio
async def test_a_model_suggestion_whose_accounts_have_nothing_to_read_stays(
    client: TestClient, db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import AsyncMock, patch

    from src.config import settings

    monkeypatch.setattr(settings.ORGANIZER, "LEVEL", "medium")
    workspace = _workspace(client)
    robin = {"id": "u7", "name": "Robin", "handle": "robin_q"}
    rq = {"id": "g7", "name": "rq77", "handle": "rq77"}
    first = client.post(
        f"/v3/workspaces/{workspace}/ingest",
        json={
            "derive": "later",
            "records": [
                _record(1, robin, "Shipping the parser today"),
                _record(2, rq, "PR: parser rewrite", "github"),
            ],
        },
    )
    assert first.status_code == 200, first.text
    pair = [("discord", "robin_q"), ("github", "rq77")]
    with patch(
        "src.organizer.roster.honcho_llm_call", AsyncMock(side_effect=_roster(pair))
    ):
        await _refresh(client, workspace)
    [found] = _suggestions(client, workspace)

    # After a reset, only someone else's record comes back: the roster runs,
    # but Robin's accounts have nothing to read, so their suggestion stays.
    await _reset(client, db_session, workspace)
    other = client.post(
        f"/v3/workspaces/{workspace}/ingest",
        json={"derive": "later", "records": [_record(3, SAM, "Pricing copy is done.")]},
    )
    assert other.status_code == 200, other.text
    passes = AsyncMock(side_effect=_roster())
    with patch("src.organizer.roster.honcho_llm_call", passes):
        await _refresh(client, workspace)
    assert passes.await_count == 1
    assert [s["id"] for s in _suggestions(client, workspace)] == [found["id"]]


@pytest.mark.asyncio
async def test_at_high_the_judge_never_reads_a_pair_the_rules_make_high(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import AsyncMock, patch

    from src.config import settings

    workspace = _workspace(client)
    _import(client, workspace)
    await _refresh(client, workspace)  # model work off
    [alex] = _suggestions(client, workspace, confidence="high")

    monkeypatch.setattr(settings.ORGANIZER, "LEVEL", "high")
    alexes = [("discord", "alex_d"), ("github", "alexdev")]
    answers = iter([_roster(alexes), _roster()])

    async def one_each(**kwargs: Any) -> Any:
        return await next(answers)(**kwargs)

    judge = AsyncMock(return_value=_answer("different", "two people"))
    with (
        patch("src.organizer.roster.honcho_llm_call", AsyncMock(side_effect=one_each)),
        patch("src.organizer.judge.honcho_llm_call", judge),
    ):
        await _refresh(client, workspace)

    # The passes disagree on Alex's pair, but the rules make it high: only
    # Sam's low pair is judged, and Alex's suggestion keeps its row.
    assert judge.await_count == 1
    assert judge.await_args is not None
    assert "samwise" in judge.await_args.kwargs["prompt"]
    assert [s["id"] for s in _suggestions(client, workspace, confidence="high")] == [
        alex["id"]
    ]


@pytest.mark.asyncio
async def test_a_participant_only_pair_a_later_pass_drops_is_withdrawn(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import AsyncMock, patch

    from src.config import settings

    monkeypatch.setattr(settings.ORGANIZER, "LEVEL", "medium")
    workspace = _workspace(client)
    notes = {
        **_record(1, {"id": "notes", "name": "Notes"}, "Sync notes", "granola"),
        "participants": [{"name": "Riley O"}],
    }
    riley = {"id": "u5", "name": "Riley", "handle": "riley_x"}
    response = client.post(
        f"/v3/workspaces/{workspace}/ingest",
        json={"derive": "later", "records": [notes, _record(2, riley, "Shipping")]},
    )
    assert response.status_code == 200, response.text
    pair = [("granola", "Riley O"), ("discord", "riley_x")]
    with patch(
        "src.organizer.roster.honcho_llm_call", AsyncMock(side_effect=_roster(pair))
    ):
        await _refresh(client, workspace)
    [found] = _suggestions(client, workspace, stage="model")

    # Riley O only ever appears as a participant, but is still in the records.
    with patch(
        "src.organizer.roster.honcho_llm_call", AsyncMock(side_effect=_roster())
    ):
        await _refresh(client, workspace)
    assert found["id"] not in {s["id"] for s in _suggestions(client, workspace)}


@pytest.mark.asyncio
async def test_a_pair_of_participants_only_drops_to_low_when_the_passes_disagree(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import AsyncMock, patch

    from src.config import settings

    monkeypatch.setattr(settings.ORGANIZER, "LEVEL", "medium")
    workspace = _workspace(client)
    notes = {
        **_record(1, {"id": "notes", "name": "Notes"}, "Sync notes", "granola"),
        "participants": [{"name": "Riley O"}],
    }
    issue = {
        **_record(2, SAM, "Filed the parser bug", "linear"),
        "participants": [{"id": "l9", "name": "Riley Quinn"}],
    }
    response = client.post(
        f"/v3/workspaces/{workspace}/ingest",
        json={"derive": "later", "records": [notes, issue]},
    )
    assert response.status_code == 200, response.text
    rileys = [("granola", "Riley O"), ("linear", "Riley Quinn")]
    with patch(
        "src.organizer.roster.honcho_llm_call", AsyncMock(side_effect=_roster(rileys))
    ):
        await _refresh(client, workspace)
    [found] = _suggestions(client, workspace, stage="model")
    assert found["confidence"] == "high"

    # Neither account wrote a record, but both are in the records: a later
    # refresh that no longer stands behind the pair lowers it.
    monkeypatch.setattr(settings.ORGANIZER, "LEVEL", "high")
    answers = iter([_roster(rileys), _roster()])

    async def one_each(**kwargs: Any) -> Any:
        return await next(answers)(**kwargs)

    with patch("src.organizer.roster.honcho_llm_call", AsyncMock(side_effect=one_each)):
        await _refresh(client, workspace)
    [again] = [s for s in _suggestions(client, workspace) if s["id"] == found["id"]]
    assert again["confidence"] == "low"


# ---------------------------------------------------------------------------
# The organizer applying what it is confident about
# ---------------------------------------------------------------------------


def _people(client: TestClient, workspace: str) -> dict[str, dict[str, Any]]:
    response = client.get(f"/v3/workspaces/{workspace}/ingest/people")
    assert response.status_code == 200, response.text
    return {p["display_name"]: p for p in response.json()["items"]}


def _decisions(client: TestClient, workspace: str, **params: str) -> list[Any]:
    response = client.get(f"/v3/workspaces/{workspace}/ingest/decisions", params=params)
    assert response.status_code == 200, response.text
    return response.json()["items"]


@pytest.mark.asyncio
async def test_the_organizer_applies_a_high_link_in_the_dry_run(
    client: TestClient,
) -> None:
    workspace = _workspace(client, apply=True)
    _import(client, workspace)
    before = _people(client, workspace)
    alex, alexdev = before["Alex"]["peer_id"], before["alexdev"]["peer_id"]

    await _refresh(client, workspace)

    [applied] = _suggestions(client, workspace, status="applied")
    assert (applied["stage"], applied["confidence"]) == ("rules", "high")
    assert applied["linked"] is True
    # Only `high` applies: the shared handle stays for a person.
    [low] = _suggestions(client, workspace)
    assert low["confidence"] == "low"
    [decision] = _decisions(client, workspace)
    assert (decision["action"], decision["actor"]) == ("applied", "organizer")
    assert decision["suggestion_id"] == applied["id"]
    # Both names are one word with one record each: the tie keeps either.
    kept, [merged] = decision["peer_id"], decision["merged"]
    assert {kept, merged} == {alex, alexdev}
    assert decision["moved_records"] == 1
    people = {p["peer_id"]: p for p in _people(client, workspace).values()}
    assert merged not in people
    assert people[kept]["messages"] == 2
    assert decision["evidence"][0]["signal"] == "self_reference"
    # Each account as it was: on its own person before the link.
    assert {a["peer_id"] for a in decision["accounts"]} == {alex, alexdev}
    assert _decisions(client, workspace, peer_id=merged) == [decision]


@pytest.mark.asyncio
async def test_a_person_confirms_an_applied_link_by_accepting_it(
    client: TestClient,
) -> None:
    workspace = _workspace(client, apply=True)
    _import(client, workspace)
    await _refresh(client, workspace)
    [applied] = _suggestions(client, workspace, status="applied")
    base = f"/v3/workspaces/{workspace}/ingest/suggestions/{applied['id']}"

    dismissed = client.post(f"{base}/dismiss")
    assert dismissed.status_code == 409, dismissed.text
    assert "undo" in dismissed.json()["detail"]

    accepted = client.post(f"{base}/accept")

    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["suggestion"]["status"] == "accepted"
    assert accepted.json()["link"] is None  # already one person
    confirmed, _ = _decisions(client, workspace)
    assert (confirmed["action"], confirmed["actor"]) == ("accepted", "person")


@pytest.mark.asyncio
async def test_undoing_an_applied_link_gives_each_account_its_records_back(
    client: TestClient,
) -> None:
    workspace = _workspace(client, apply=True)
    _import(client, workspace)
    before = _people(client, workspace)
    await _refresh(client, workspace)
    [applied] = _suggestions(client, workspace, status="applied")

    undone = client.post(
        f"/v3/workspaces/{workspace}/ingest/suggestions/{applied['id']}/undo"
    )

    assert undone.status_code == 200, undone.text
    body = undone.json()
    assert body["suggestion"]["status"] == "dismissed"
    assert body["suggestion"]["linked"] is False
    [_, applied_decision] = _decisions(client, workspace)
    [unlinked] = body["unlinked"]
    assert [unlinked["peer_id"]] == applied_decision["merged"]
    assert unlinked["moved_records"] == 1
    people = _people(client, workspace)
    for name in ("Alex", "alexdev"):
        assert people[name]["peer_id"] == before[name]["peer_id"]
        assert people[name]["messages"] == before[name]["messages"]
    undo, _ = _decisions(client, workspace)
    assert (undo["action"], undo["actor"]) == ("undone", "person")
    assert undo["merged"] == applied_decision["merged"]

    # A person said no: the organizer never applies it again.
    await _refresh(client, workspace)
    assert _suggestions(client, workspace, status="applied") == []
    [kept_dismissed] = _suggestions(client, workspace, status="dismissed")
    assert kept_dismissed["id"] == applied["id"]
    assert "alexdev" in _people(client, workspace)


@pytest.mark.asyncio
async def test_after_the_dry_run_the_organizer_only_suggests(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client, apply=True)
    _import(client, workspace)
    await end_dry_run(db_session, workspace)

    await _refresh(client, workspace)

    [high] = _suggestions(client, workspace, confidence="high")
    assert high["status"] == "open"
    assert _decisions(client, workspace) == []
    assert "alexdev" in _people(client, workspace)


@pytest.mark.asyncio
async def test_undo_takes_back_only_a_link_made_in_the_dry_run(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client, apply=True)
    _import(client, workspace)
    await _refresh(client, workspace)
    [applied] = _suggestions(client, workspace, status="applied")
    [low] = _suggestions(client, workspace)
    base = f"/v3/workspaces/{workspace}/ingest/suggestions"

    still_open = client.post(f"{base}/{low['id']}/undo")
    assert still_open.status_code == 409, still_open.text

    await end_dry_run(db_session, workspace)
    too_late = client.post(f"{base}/{applied['id']}/undo")
    assert too_late.status_code == 409, too_late.text
    assert "dry run" in too_late.json()["detail"]
    assert _suggestions(client, workspace, status="applied") == [applied]


@pytest.mark.asyncio
async def test_undo_with_no_recorded_link_changes_nothing(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client, apply=True)
    _import(client, workspace)
    await _refresh(client, workspace)
    [applied] = _suggestions(client, workspace, status="applied")
    people = _people(client, workspace)
    # A link made before decisions were logged has no row that moved an account.
    await db_session.execute(
        delete(models.IngestDecision).where(
            models.IngestDecision.workspace_name == workspace
        )
    )
    await db_session.commit()

    undone = client.post(
        f"/v3/workspaces/{workspace}/ingest/suggestions/{applied['id']}/undo"
    )

    assert undone.status_code == 409, undone.text
    assert "no recorded link" in undone.json()["detail"]
    assert _suggestions(client, workspace, status="applied") == [applied]
    assert _people(client, workspace) == people


@pytest.mark.asyncio
async def test_undo_takes_back_an_applied_link_a_person_confirmed(
    client: TestClient,
) -> None:
    workspace = _workspace(client, apply=True)
    _import(client, workspace)
    before = _people(client, workspace)
    await _refresh(client, workspace)
    [applied] = _suggestions(client, workspace, status="applied")
    base = f"/v3/workspaces/{workspace}/ingest/suggestions/{applied['id']}"
    assert client.post(f"{base}/accept").status_code == 200

    undone = client.post(f"{base}/undo")

    assert undone.status_code == 200, undone.text
    [unlinked] = undone.json()["unlinked"]
    assert unlinked["moved_records"] == 1
    people = _people(client, workspace)
    for name in ("Alex", "alexdev"):
        assert people[name]["peer_id"] == before[name]["peer_id"]
        assert people[name]["messages"] == before[name]["messages"]


@pytest.mark.asyncio
async def test_undo_gives_back_every_account_the_link_moved(
    client: TestClient,
) -> None:
    workspace = _workspace(client)
    slack = _record(5, {"id": "s1", "name": "a.k"}, "Hello from slack", "slack")
    response = client.post(
        f"/v3/workspaces/{workspace}/ingest",
        json={"derive": "later", "records": [*RECORDS, slack]},
    )
    assert response.status_code == 200, response.text
    before = _people(client, workspace)
    alex, alexdev = before["Alex"]["peer_id"], before["alexdev"]["peer_id"]
    # alexdev already holds the Slack account, from an earlier link.
    linked = client.post(
        f"/v3/workspaces/{workspace}/ingest/link",
        json={"peers": [alexdev, before["a.k"]["peer_id"]]},
    )
    assert linked.status_code == 200, linked.text
    await _refresh(client, workspace)
    [suggestion] = _suggestions(client, workspace, confidence="high")
    base = f"/v3/workspaces/{workspace}/ingest/suggestions/{suggestion['id']}"
    accepted = client.post(f"{base}/accept", json={"keep": alex})
    assert accepted.status_code == 200, accepted.text
    # A person's display name comes from one of its accounts: look people up
    # by ID.
    by_id = {p["peer_id"]: p for p in _people(client, workspace).values()}
    assert len(by_id[alex]["accounts"]) == 3

    undone = client.post(f"{base}/undo")

    assert undone.status_code == 200, undone.text
    assert {u["peer_id"] for u in undone.json()["unlinked"]} == {alexdev}
    by_id = {p["peer_id"]: p for p in _people(client, workspace).values()}
    assert [a["id"] for a in by_id[alex]["accounts"]] == ["u1"]
    assert sorted(a["id"] for a in by_id[alexdev]["accounts"]) == ["g1", "s1"]
    assert by_id[alexdev]["messages"] == 2
    # The Slack account is linked into alexdev again, so it unlinks from there.
    unlinked = client.post(
        f"/v3/workspaces/{workspace}/ingest/unlink",
        json={
            "peer": alexdev,
            "account": {"source": "slack", "source_instance": "acme", "id": "s1"},
        },
    )
    assert unlinked.status_code == 200, unlinked.text
    assert unlinked.json()["peer_id"] == before["a.k"]["peer_id"]


def _unlink(client: TestClient, workspace: str, peer: str, source: str, id_: str):
    return client.post(
        f"/v3/workspaces/{workspace}/ingest/unlink",
        json={
            "peer": peer,
            "account": {"source": source, "source_instance": "acme", "id": id_},
        },
    )


@pytest.mark.asyncio
async def test_accepting_again_after_an_unlink_is_logged_and_undone(
    client: TestClient,
) -> None:
    workspace = _workspace(client)
    _import(client, workspace)
    before = _people(client, workspace)
    alex, alexdev = before["Alex"]["peer_id"], before["alexdev"]["peer_id"]
    await _refresh(client, workspace)
    [suggestion] = _suggestions(client, workspace, confidence="high")
    base = f"/v3/workspaces/{workspace}/ingest/suggestions/{suggestion['id']}"
    assert client.post(f"{base}/accept", json={"keep": alex}).status_code == 200
    assert _unlink(client, workspace, alex, "github", "g1").status_code == 200

    again = client.post(f"{base}/accept", json={"keep": alexdev})

    assert again.status_code == 200, again.text
    latest = _decisions(client, workspace)[0]
    assert (latest["action"], latest["peer_id"]) == ("accepted", alexdev)
    undone = client.post(f"{base}/undo")
    assert undone.status_code == 200, undone.text
    by_id = {p["peer_id"]: p for p in _people(client, workspace).values()}
    assert [a["id"] for a in by_id[alex]["accounts"]] == ["u1"]
    assert [a["id"] for a in by_id[alexdev]["accounts"]] == ["g1"]


@pytest.mark.asyncio
async def test_undo_refuses_to_restore_to_a_person_merged_elsewhere_since(
    client: TestClient,
) -> None:
    workspace = _workspace(client)
    slack = _record(5, {"id": "s1", "name": "a.k"}, "Hello from slack", "slack")
    response = client.post(
        f"/v3/workspaces/{workspace}/ingest",
        json={"derive": "later", "records": [*RECORDS, slack]},
    )
    assert response.status_code == 200, response.text
    before = _people(client, workspace)
    alex, alexdev = before["Alex"]["peer_id"], before["alexdev"]["peer_id"]
    sam = before["Sam"]["peer_id"]
    link = f"/v3/workspaces/{workspace}/ingest/link"
    peers = [alexdev, before["a.k"]["peer_id"]]
    assert client.post(link, json={"peers": peers}).status_code == 200
    await _refresh(client, workspace)
    [suggestion] = _suggestions(client, workspace, confidence="high")
    base = f"/v3/workspaces/{workspace}/ingest/suggestions/{suggestion['id']}"
    assert client.post(f"{base}/accept", json={"keep": alex}).status_code == 200
    # alexdev gets its own account back, then is linked into Sam.
    assert _unlink(client, workspace, alex, "github", "g1").status_code == 200
    assert client.post(link, json={"peers": [sam, alexdev]}).status_code == 200

    undone = client.post(f"{base}/undo")

    assert undone.status_code == 409, undone.text
    assert alexdev in undone.json()["detail"]
