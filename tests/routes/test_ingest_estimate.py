"""GET /ingest/estimate: the tokens an import will derive, per source."""

import datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient
from nanoid import generate as generate_nanoid
from sqlalchemy.ext.asyncio import AsyncSession

from src.config import settings
from src.security import JWTParams, create_jwt

NOW = datetime.datetime(2026, 12, 1, tzinfo=datetime.UTC)


def _workspace(
    client: TestClient, *, auto: bool = True, organizer_apply: bool | None = None
) -> str:
    name = f"ws-{generate_nanoid(size=10).replace('_', 'a')}"
    body: dict[str, Any] = {"id": name, "auto": auto}
    if organizer_apply is not None:
        body["configuration"] = {"organizer": {"apply": organizer_apply}}
    response = client.post("/v3/workspaces", json=body)
    assert response.status_code in (200, 201), response.text
    return name


def _record(source: str, instance: str, *, days_ago: int = 0) -> dict[str, Any]:
    return {
        "source": source,
        "source_instance": instance,
        "source_id": f"msg-{generate_nanoid(size=10)}",
        "created_at": (NOW - datetime.timedelta(days=days_ago)).isoformat(),
        "container": {"id": f"{source}-chan", "name": f"#{source}"},
        "author": {"id": "u1", "name": "Jessica"},
        "content": f"message {generate_nanoid(size=6)} about the rollout plan",
    }


def _import(client: TestClient, workspace: str) -> None:
    records = [
        _record("discord", "guild1"),
        _record("discord", "guild1", days_ago=3),
        _record("github", "org1"),
    ]
    response = client.post(
        f"/v3/workspaces/{workspace}/ingest",
        json={"derive": "later", "records": records},
    )
    assert response.status_code == 200, response.text


def _estimate(client: TestClient, workspace: str, **params: Any) -> dict[str, Any]:
    response = client.get(f"/v3/workspaces/{workspace}/ingest/estimate", params=params)
    assert response.status_code == 200, response.text
    return response.json()


def test_estimate_lists_each_source_with_first_import_and_pace(
    client: TestClient,
) -> None:
    workspace = _workspace(client)
    _import(client, workspace)

    estimate = _estimate(client, workspace)

    assert [(s["source"], s["source_instance"]) for s in estimate["sources"]] == [
        ("discord", "guild1"),
        ("github", "org1"),
    ]
    discord = estimate["sources"][0]
    assert discord["first_import"]["records"] == 2
    assert discord["first_import"]["tokens"] > 0
    assert [p["days"] for p in discord["pace"]] == [7, 30]
    seven = discord["pace"][0]
    assert seven["records"] == 2
    assert seven["partial"] is True
    assert seven["covered_days"] == 3.0
    assert seven["window_end"].startswith("2026-12-01")
    assert seven["tokens_per_month"] == round(seven["tokens"] / 3 * 30)
    assert set(estimate) == {"sources", "total", "as_of", "dry_run"}


def test_estimate_total_sums_sources(client: TestClient) -> None:
    workspace = _workspace(client)
    _import(client, workspace)

    estimate = _estimate(client, workspace, days=[30])

    sources = estimate["sources"]
    total = estimate["total"]
    assert total["first_import"]["records"] == 3
    assert total["first_import"]["tokens"] == sum(
        s["first_import"]["tokens"] for s in sources
    )
    assert total["pace"] == [
        {
            "days": 30,
            "tokens_per_month": sum(s["pace"][0]["tokens_per_month"] for s in sources),
        }
    ]


def test_estimate_source_filter(client: TestClient) -> None:
    workspace = _workspace(client)
    _import(client, workspace)

    estimate = _estimate(client, workspace, source="github")

    assert [s["source"] for s in estimate["sources"]] == ["github"]
    assert estimate["total"]["first_import"]["records"] == 1


def test_estimate_reports_the_dry_run(client: TestClient) -> None:
    workspace = _workspace(client)
    _import(client, workspace)
    assert _estimate(client, workspace)["dry_run"] is True

    response = client.post(f"/v3/workspaces/{workspace}/ingest/derive")
    assert response.status_code == 200, response.text

    after = _estimate(client, workspace)
    assert after["dry_run"] is False
    assert after["total"]["first_import"] == {"records": 0, "tokens": 0}
    assert after["sources"][0]["pace"][0]["records"] == 2


@pytest.mark.parametrize("days", [[0], [366], [1, 2, 3, 4, 5]])
def test_estimate_rejects_bad_days(client: TestClient, days: list[int]) -> None:
    workspace = _workspace(client)
    response = client.get(
        f"/v3/workspaces/{workspace}/ingest/estimate", params={"days": days}
    )
    assert response.status_code == 422, response.text


def test_estimate_collapses_repeated_days(client: TestClient) -> None:
    workspace = _workspace(client)
    _import(client, workspace)

    estimate = _estimate(client, workspace, days=[30, 7, 30])

    assert [p["days"] for p in estimate["total"]["pace"]] == [7, 30]


def test_source_instance_needs_source(client: TestClient) -> None:
    workspace = _workspace(client)
    estimate = client.get(
        f"/v3/workspaces/{workspace}/ingest/estimate",
        params={"source_instance": "guild1"},
    )
    assert estimate.status_code == 422, estimate.text
    derive = client.post(
        f"/v3/workspaces/{workspace}/ingest/derive",
        json={"source_instance": "guild1"},
    )
    assert derive.status_code == 422, derive.text


def test_estimate_needs_an_auto_workspace(client: TestClient) -> None:
    workspace = _workspace(client, auto=False)
    response = client.get(f"/v3/workspaces/{workspace}/ingest/estimate")
    assert response.status_code == 409, response.text


def test_estimate_refuses_peer_and_session_keys(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = _workspace(client)
    monkeypatch.setattr(settings.AUTH, "USE_AUTH", True)
    monkeypatch.setattr(settings.AUTH, "JWT_SECRET", "test-secret")
    url = f"/v3/workspaces/{workspace}/ingest/estimate"

    for refused in (
        JWTParams(w=workspace, p="someone"),
        JWTParams(w=workspace, s="some-session"),
        JWTParams(w="another-workspace"),
    ):
        client.headers["Authorization"] = f"Bearer {create_jwt(refused)}"
        assert client.get(url).status_code == 401, refused

    client.headers["Authorization"] = f"Bearer {create_jwt(JWTParams(w=workspace))}"
    assert client.get(url).status_code == 200


def test_derive_body_filters_by_source(client: TestClient) -> None:
    workspace = _workspace(client)
    _import(client, workspace)

    response = client.post(
        f"/v3/workspaces/{workspace}/ingest/derive", json={"source": "github"}
    )

    assert response.status_code == 200, response.text
    assert response.json() == {"pending": 1, "remaining": 0}
    assert _estimate(client, workspace)["total"]["first_import"]["records"] == 2


async def test_derive_body_created_before(
    client: TestClient, db_session: AsyncSession
) -> None:
    workspace = _workspace(client)
    _import(client, workspace)
    as_of = _estimate(client, workspace)["as_of"]
    # Requests here share one session; a deployed read runs in autocommit, so the
    # next request's transaction starts after the estimate.
    await db_session.commit()
    response = client.post(
        f"/v3/workspaces/{workspace}/ingest",
        json={"derive": "later", "records": [_record("discord", "guild1")]},
    )
    assert response.status_code == 200, response.text

    released = client.post(
        f"/v3/workspaces/{workspace}/ingest/derive", json={"created_before": as_of}
    )

    assert released.status_code == 200, released.text
    assert released.json()["pending"] == 3
    assert released.json()["remaining"] == 0
    left = _estimate(client, workspace)["total"]["first_import"]["records"]
    assert left == 1


def test_derive_without_a_body_is_unchanged(client: TestClient) -> None:
    workspace = _workspace(client)
    _import(client, workspace)

    response = client.post(f"/v3/workspaces/{workspace}/ingest/derive")

    assert response.status_code == 200, response.text
    assert response.json() == {"pending": 3, "remaining": 0}


@pytest.mark.asyncio
async def test_estimate_counts_the_accounts_the_organizer_linked(
    client: TestClient,
) -> None:
    from src.organizer.run import refresh_suggestions

    workspace = _workspace(client)
    records = [
        {
            **_record("discord", "guild1"),
            "author": {"id": "u1", "name": "Dana", "email": "dana@team.example"},
        },
        {
            **_record("github", "org1"),
            "author": {"id": "g1", "name": "Dana Lee", "email": "dana@team.example"},
        },
        _record("github", "org1"),
    ]
    response = client.post(
        f"/v3/workspaces/{workspace}/ingest",
        json={"derive": "later", "records": records},
    )
    assert response.status_code == 200, response.text

    await refresh_suggestions(workspace)

    linked = {
        s["source"]: s["organizer_linked"]
        for s in _estimate(client, workspace)["sources"]
    }
    assert linked == {"discord": 1, "github": 1}
    # One the person accepted is theirs, not the organizer's.
    [applied] = client.get(
        f"/v3/workspaces/{workspace}/ingest/suggestions",
        params={"status": "applied"},
    ).json()["items"]
    accepted = client.post(
        f"/v3/workspaces/{workspace}/ingest/suggestions/{applied['id']}/accept"
    )
    assert accepted.status_code == 200, accepted.text
    linked = {
        s["source"]: s["organizer_linked"]
        for s in _estimate(client, workspace)["sources"]
    }
    assert linked == {"discord": 0, "github": 0}


@pytest.mark.asyncio
async def test_estimate_counts_the_accounts_an_organizer_link_carried_along(
    client: TestClient,
) -> None:
    from src.organizer.run import refresh_suggestions

    workspace = _workspace(client, organizer_apply=False)
    records = [
        {
            **_record("discord", "guild1"),
            "author": {"id": "u1", "name": "Dana", "email": "dana@team.example"},
        },
        {
            **_record("github", "org1"),
            "author": {"id": "g1", "name": "Dana Lee", "email": "dana@team.example"},
        },
        {**_record("slack", "team1"), "author": {"id": "s1", "name": "dl"}},
    ]
    response = client.post(
        f"/v3/workspaces/{workspace}/ingest",
        json={"derive": "later", "records": records},
    )
    assert response.status_code == 200, response.text
    peers = {
        a["id"]: p["peer_id"]
        for p in client.get(f"/v3/workspaces/{workspace}/ingest/peers").json()["items"]
        for a in p["accounts"]
    }
    # A person links the Slack account into Dana's Discord person by hand.
    linked = client.post(
        f"/v3/workspaces/{workspace}/ingest/link",
        json={"peers": [peers["u1"], peers["s1"]]},
    )
    assert linked.status_code == 200, linked.text
    # Then the organizer merges that person, Slack account and all, into the
    # GitHub one, whose fuller name ("Dana Lee") is kept.
    configured = client.put(
        f"/v3/workspaces/{workspace}",
        json={"configuration": {"organizer": {"apply": True}}},
    )
    assert configured.status_code == 200, configured.text

    await refresh_suggestions(workspace)

    counts = {
        s["source"]: s["organizer_linked"]
        for s in _estimate(client, workspace)["sources"]
    }
    assert counts["slack"] == 1
    assert counts["discord"] == 1 and counts["github"] == 1
