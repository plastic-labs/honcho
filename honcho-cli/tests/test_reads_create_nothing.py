"""Commands that only read or delete never create a workspace, session or peer.

Each runs through the real ``get_client`` and SDK client over a mock transport
that records every request.
"""

from __future__ import annotations

import base64
import json
import os
from typing import Any
from unittest.mock import patch

import click
import httpx
import pytest
import typer
from honcho import Honcho
from honcho_cli.main import app
from typer.testing import CliRunner

pytestmark = pytest.mark.real_lookup

WS = "ws1"
GET_OR_CREATE = {
    "POST /v3/workspaces",
    f"POST /v3/workspaces/{WS}/sessions",
    f"POST /v3/workspaces/{WS}/peers",
    f"POST /v3/workspaces/{WS}/scopes",
}

#: Every command that must not create, with arguments that reach the server.
READS_AND_DELETES = {
    "workspace inspect": [],
    "workspace outline": [],
    "workspace chat": ["q"],
    "workspace search": ["q"],
    "workspace queue-status": [],
    "peer list": [],
    "peer inspect": ["ghost"],
    "peer card": ["ghost"],
    "peer chat": ["q", "-p", "ghost"],
    "peer search": ["q", "-p", "ghost"],
    "peer get-metadata": ["ghost"],
    "peer representation": ["ghost"],
    "session list": [],
    "session inspect": ["ghost"],
    "session view": ["ghost"],
    "session context": ["ghost"],
    "session summaries": ["ghost"],
    "session receipt": ["r1", "ghost"],
    "session peers": ["ghost"],
    "session search": ["q", "ghost"],
    "session representation": ["alice", "ghost"],
    "session get-metadata": ["ghost"],
    "session delete": ["ghost", "--yes"],
    "session remove-peers": ["ghost", "alice"],
    "message list": ["ghost"],
    "message get": ["m1", "-s", "ghost"],
    "conclusion list": ["-p", "ghost"],
    "conclusion search": ["q", "-p", "ghost"],
    "conclusion get": ["c1"],
    "conclusion derived": ["c1"],
    "conclusion delete": ["c1", "-p", "ghost", "--yes"],
    "scope list": [],
    "scope inspect": ["ghost"],
    "scope sessions": ["ghost"],
    "scope add-sessions": ["ghost", "s1"],
    "scope remove-session": ["ghost", "s1"],
    "scope status": ["ghost"],
    "dream list": [],
    "dream inspect": ["d1"],
}

#: Commands that may create, or are covered by tests of their own.
OTHERS = {
    "workspace list",
    "workspace create",
    "workspace delete",
    "workspace replay",
    "peer create",
    "peer set-metadata",
    "peer exclude",
    "peer include",
    "session create",
    "session add-peers",
    "session set-metadata",
    "session exclude",
    "session include",
    "message create",
    "conclusion create",
    "scope create",
}

#: Commands that name a session or peer, which the server says is missing.
NAMES_A_GHOST = [
    name
    for name, args in READS_AND_DELETES.items()
    # Scopes have no get-or-create read, and a receipt outlives its session.
    if "ghost" in args and not name.startswith("scope") and name != "session receipt"
]


class Server:
    """An in-memory API with one workspace at most, and nothing in it."""

    def __init__(
        self,
        *,
        exists: bool = True,
        scoped_key: bool = False,
        not_found: str = "not found",
    ) -> None:
        self.not_found = not_found
        self.exists = exists
        self.scoped_key = scoped_key  # the key cannot list workspaces
        self.requests: list[str] = []
        self.answer = self.__call__

    def __call__(self, request: httpx.Request) -> httpx.Response:
        call = f"{request.method} {request.url.path}"
        self.requests.append(call)
        if call == "POST /v3/workspaces/list" and self.scoped_key:
            return httpx.Response(401, json={"detail": "admin key required"})
        if request.url.path.endswith("/list"):
            items: list[dict[str, Any]] = []
            if call == "POST /v3/workspaces/list" and self.exists:
                items = [
                    {
                        "id": WS,
                        "metadata": {"k": "v"},
                        "configuration": {},
                        "created_at": "2026-01-01T00:00:00Z",
                    }
                ]
            page = {"items": items, "total": len(items), "page": 1, "size": 50}
            return httpx.Response(200, json={**page, "pages": 1})
        return httpx.Response(404, json={"detail": self.not_found})

    @property
    def created(self) -> list[str]:
        return [r for r in self.requests if r in GET_OR_CREATE]

    def honcho(self, **kwargs: Any) -> Honcho:
        url = str(kwargs["base_url"])
        client = httpx.Client(
            transport=httpx.MockTransport(lambda request: self.answer(request)),
            base_url=url,
        )
        return Honcho(**kwargs, http_client=client)


@pytest.fixture(autouse=True)
def _config(tmp_path, monkeypatch):
    f = tmp_path / "config.json"
    f.write_text(json.dumps({"apiKey": "k", "environmentUrl": "http://honcho.test"}))
    monkeypatch.setattr("honcho_cli.config.CONFIG_DIR", tmp_path)
    monkeypatch.setattr("honcho_cli.config.CONFIG_FILE", f)
    monkeypatch.setattr("honcho_cli.commands.setup.CONFIG_FILE", f)
    for name in [k for k in os.environ if k.startswith("HONCHO_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("HONCHO_WORKSPACE_ID", WS)


def _run(server: Server, *args: str):
    with (
        patch("honcho_cli.common.Honcho", server.honcho),
        patch("honcho_cli.commands.setup.Honcho", server.honcho),
        patch("honcho_cli.commands.workspace.Honcho", server.honcho),
    ):
        return CliRunner().invoke(app, [*args, "--json"])


def _run_named(server: Server, name: str):
    return _run(server, *name.split(), *READS_AND_DELETES[name])


def test_every_command_is_listed():
    """A new command has to be sorted into one of the two lists above."""
    root = typer.main.get_command(app)
    assert isinstance(root, click.Group)
    groups = {name.split()[0] for name in READS_AND_DELETES}
    commands = {
        f"{group} {name}"
        for group in groups
        for name in root.commands[group].commands  # pyright: ignore[reportAttributeAccessIssue]
    }
    assert commands == READS_AND_DELETES.keys() | OTHERS


@pytest.mark.parametrize(
    "name", [name for name in READS_AND_DELETES if name != "session receipt"]
)
def test_missing_workspace_is_not_found(name):
    server = Server(exists=False)
    result = _run_named(server, name)
    assert result.exit_code == 1, result.output
    assert "WORKSPACE_NOT_FOUND" in result.output
    assert server.requests == ["POST /v3/workspaces/list"]


@pytest.mark.parametrize("name", NAMES_A_GHOST)
def test_missing_session_or_peer_is_not_created(name):
    server = Server()
    result = _run_named(server, name)
    assert result.exit_code == 1, result.output
    assert "NOT_FOUND" in result.output
    assert server.created == []


@pytest.mark.parametrize(
    "name",
    # Reading a workspace's settings without listing workspaces is a
    # get-or-create, the only one a scoped key still sends.
    [name for name in READS_AND_DELETES if name != "workspace inspect"],
)
def test_scoped_key_never_creates(name):
    """With a key that cannot list workspaces, the server answers the read.

    It can still list this workspace's sessions and peers.
    """
    server = Server(exists=False, scoped_key=True)
    _run_named(server, name)
    assert server.created == []
    # The read itself was sent, not only the lookup.
    assert set(server.requests) - {"POST /v3/workspaces/list"}


def test_receipt_of_a_deleted_workspace_reaches_the_server():
    """Receipts outlive their workspace, so its existence isn't checked."""
    server = Server(exists=False)
    result = _run_named(server, "session receipt")
    assert "RECEIPT_NOT_FOUND" in result.output  # this server has no receipts
    assert server.requests == [f"GET /v3/workspaces/{WS}/sessions/ghost/receipts/r1"]


@pytest.mark.parametrize(
    ("detail", "code"),
    [
        (f"Workspace {WS} not found", "WORKSPACE_NOT_FOUND"),
        ("Not Found", "UNSUPPORTED_SERVER"),
    ],
)
def test_outline_tells_a_missing_workspace_from_a_missing_route(detail, code):
    server = Server(exists=False, scoped_key=True, not_found=detail)
    result = _run_named(server, "workspace outline")
    assert result.exit_code == 1
    assert code in result.output


@pytest.mark.parametrize("key", ["workspace", "peer", "invalid"])
def test_doctor_with_a_key_that_cannot_list_workspaces(key, monkeypatch):
    """A narrow key still passes, and is said not to confirm the workspace."""
    monkeypatch.setenv("HONCHO_PEER_ID", "alice")
    server = Server(exists=False, scoped_key=True)
    refused = {
        "workspace": (),
        "peer": ("/sessions/list", "/peers/list", "/queue/status"),
        "invalid": ("/",),
    }[key]

    def answer(request: httpx.Request) -> httpx.Response:
        response = server(request)
        path = request.url.path
        if any(r == "/" or path.endswith(r) for r in refused):
            return httpx.Response(401, json={"detail": "not permissioned"})
        if path.endswith("/card"):
            return httpx.Response(200, json={"peer_card": ["likes tea"]})
        if path.endswith("/peers/list"):
            return httpx.Response(401, json={"detail": "not permissioned"})
        return response

    monkeypatch.setattr(server, "answer", answer)
    checks = json.loads(_run(server, "doctor").stdout)["checks"]
    by_name = {c["check"]: c for c in checks}
    valid = key != "invalid"
    assert by_name["Workspace reachable"]["ok"] is valid
    assert ("can't confirm" in by_name["Workspace reachable"]["detail"]) is valid
    assert by_name["Peer exists"]["ok"] is valid
    assert server.created == []


@pytest.mark.parametrize("narrow", [{}, {"p": "alice"}, {"s": "chat"}])
@pytest.mark.parametrize("workspace", [WS, "other"])
def test_doctor_fails_a_key_for_another_workspace(workspace, narrow, monkeypatch):
    """The server still lists its experimental features to such a key."""
    claims = json.dumps({"t": "", "w": workspace, **narrow}).encode()
    payload = base64.urlsafe_b64encode(claims).decode().rstrip("=")
    monkeypatch.setenv("HONCHO_API_KEY", f"e30.{payload}.sig")
    server = Server(scoped_key=True)

    def answer(request: httpx.Request) -> httpx.Response:
        response = server(request)
        if request.url.path == "/v3/experimental":
            return httpx.Response(200, json=[])
        if workspace == WS and not narrow:
            return response
        return httpx.Response(401, json={"detail": "not permissioned"})

    monkeypatch.setattr(server, "answer", answer)
    result = _run(server, "doctor")
    checks = {c["check"]: c for c in json.loads(result.stdout)["checks"]}
    assert checks["Workspace reachable"]["ok"] is (workspace == WS)
    assert server.created == []


def test_workspace_inspect_reads_settings_from_the_list():
    server = Server()
    result = _run(server, "workspace", "inspect", WS)
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["metadata"] == {"k": "v"}
    assert server.created == []


@pytest.mark.parametrize("exists", [True, False])
def test_doctor_creates_nothing(exists, monkeypatch):
    monkeypatch.setenv("HONCHO_PEER_ID", "ghost")
    server = Server(exists=exists)
    result = _run(server, "doctor")
    checks = {c["check"]: c for c in json.loads(result.stdout)["checks"]}
    assert checks["Workspace reachable"]["ok"] is exists
    assert checks["Peer exists"]["ok"] is False
    assert server.created == []
