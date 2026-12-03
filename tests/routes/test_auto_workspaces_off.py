"""With auto workspaces off, a server offers neither auto workspaces nor ingest."""

import pytest
from fastapi.testclient import TestClient
from nanoid import generate as generate_nanoid

from src.config import settings


@pytest.fixture(autouse=True)
def _auto_workspaces_off(monkeypatch: pytest.MonkeyPatch) -> None:  # pyright: ignore[reportUnusedFunction]
    monkeypatch.setattr(settings.EXPERIMENTAL, "AUTO_WORKSPACES_ENABLED", False)


def _name() -> str:
    return f"ws-{generate_nanoid(size=10).replace('_', 'a')}"


def test_they_are_off_by_default() -> None:
    from src.config import ExperimentalSettings

    # The declared default: constructing the settings would read the local
    # environment, .env and config.toml, which may turn them on.
    assert ExperimentalSettings.model_fields["AUTO_WORKSPACES_ENABLED"].default is False


def test_no_workspace_can_be_created_auto(client: TestClient) -> None:
    name = _name()
    refused = client.post("/v3/workspaces", json={"id": name, "auto": True})
    assert refused.status_code == 405, refused.text
    assert "EXPERIMENTAL_AUTO_WORKSPACES_ENABLED" in refused.json()["detail"]
    # Nothing was created, and a plain workspace is unaffected.
    plain = client.post("/v3/workspaces", json={"id": name})
    assert plain.status_code == 201, plain.text
    assert plain.json()["auto"] is False


def test_an_existing_auto_workspace_still_answers_get_or_create(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # SDK clients made with `auto=True` send it on every ensure-workspace call.
    name = _name()
    monkeypatch.setattr(settings.EXPERIMENTAL, "AUTO_WORKSPACES_ENABLED", True)
    created = client.post("/v3/workspaces", json={"id": name, "auto": True})
    assert created.status_code == 201, created.text
    monkeypatch.setattr(settings.EXPERIMENTAL, "AUTO_WORKSPACES_ENABLED", False)

    again = client.post("/v3/workspaces", json={"id": name, "auto": True})
    assert again.status_code == 200, again.text
    assert again.json()["auto"] is True

    # Asking for auto on an existing plain workspace is still the 409.
    plain = _name()
    assert client.post("/v3/workspaces", json={"id": plain}).status_code == 201
    conflict = client.post("/v3/workspaces", json={"id": plain, "auto": True})
    assert conflict.status_code == 409, conflict.text


def test_every_ingest_route_refuses(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A workspace made auto while they were on.
    name = _name()
    monkeypatch.setattr(settings.EXPERIMENTAL, "AUTO_WORKSPACES_ENABLED", True)
    created = client.post("/v3/workspaces", json={"id": name, "auto": True})
    assert created.status_code in (200, 201), created.text
    monkeypatch.setattr(settings.EXPERIMENTAL, "AUTO_WORKSPACES_ENABLED", False)

    base = f"/v3/workspaces/{name}/ingest"
    record = {
        "source": "discord",
        "source_instance": "acme",
        "source_id": "m1",
        "created_at": "2026-11-04T10:00:00Z",
        "container": {"id": "chan", "name": "general"},
        "author": {"id": "u1", "name": "Alex"},
        "content": "Morning!",
    }
    account = {"source": "discord", "source_instance": "acme", "id": "u1"}
    calls = [
        ("post", base, {"derive": "later", "records": [record]}),
        ("post", f"{base}/derive", None),
        ("get", f"{base}/status", None),
        ("get", f"{base}/people", None),
        ("get", f"{base}/sessions", None),
        ("post", f"{base}/link", {"peers": ["a", "b"]}),
        ("post", f"{base}/unlink", {"peer": "a", "account": account}),
        ("post", f"{base}/reset", None),
        ("get", f"{base}/sync", None),
        ("get", f"{base}/sync/discord/acme", None),
        ("put", f"{base}/sync/discord/acme", {"position": {"after": "m1"}}),
        ("delete", f"{base}/sync/discord/acme", None),
        ("post", f"{base}/suggestions/refresh", None),
        ("get", f"{base}/suggestions", None),
        ("post", f"{base}/suggestions/s1/accept", None),
        ("post", f"{base}/suggestions/s1/dismiss", None),
        ("post", f"{base}/suggestions/s1/undo", None),
        ("get", f"{base}/decisions", None),
    ]
    for method, url, body in calls:
        response = client.request(method, url, json=body)
        assert response.status_code == 405, (url, response.text)
        assert "EXPERIMENTAL_AUTO_WORKSPACES_ENABLED" in response.json()["detail"], url
