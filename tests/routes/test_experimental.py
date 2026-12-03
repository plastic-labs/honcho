"""GET /v3/experimental lists every experimental feature and whether it is on."""

import pytest
from fastapi.testclient import TestClient

from src.config import EXPERIMENTAL_FEATURES, settings


def test_it_lists_every_registered_feature(client: TestClient) -> None:
    response = client.get("/v3/experimental")

    assert response.status_code == 200, response.text
    listed = {f["name"]: f for f in response.json()}
    assert set(listed) == set(EXPERIMENTAL_FEATURES)
    assert (
        listed["auto_workspaces"]["description"]
        == (EXPERIMENTAL_FEATURES["auto_workspaces"])
    )


@pytest.mark.parametrize("on", [True, False])
def test_it_says_whether_each_is_on(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, on: bool
) -> None:
    monkeypatch.setattr(settings.EXPERIMENTAL, "AUTO_WORKSPACES_ENABLED", on)

    response = client.get("/v3/experimental")

    assert response.status_code == 200, response.text
    assert {f["name"]: f["enabled"] for f in response.json()} == {"auto_workspaces": on}


def test_it_needs_a_key(auth_client: TestClient) -> None:
    response = auth_client.get("/v3/experimental")

    kind = getattr(auth_client, "auth_type", None)
    if kind in ("none", "invalid"):
        assert response.status_code == 401, response.text
    else:
        assert response.status_code == 200, (kind, response.text)
