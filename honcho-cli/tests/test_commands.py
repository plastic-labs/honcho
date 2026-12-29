"""Command-level tests: init flow, destructive confirms, JSON output contract, exit codes.

Uses Typer's CliRunner against the real `app`. stdout is not a TTY under
CliRunner, so `use_json()` returns True and the CLI emits JSON —
which is exactly what scripts and agents consume.
"""

from __future__ import annotations

import json
import os
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest
from honcho import (
    Message,
    NotFoundError,
    SessionContext,
    SessionSummaries,
    Summary,
    WorkspaceOutline,
)
from honcho.api_types import (
    PeerResponse,
    QueueStatusResponse,
    SessionQueueStatus,
    WriteReceipt,
    WriteReceiptEntry,
)
from honcho_cli.commands.session import _next_page_command
from honcho_cli.main import app
from typer.testing import CliRunner


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    """Isolated config file + clean HONCHO_* env."""
    f = tmp_path / "config.json"
    monkeypatch.setattr("honcho_cli.config.CONFIG_DIR", tmp_path)
    monkeypatch.setattr("honcho_cli.config.CONFIG_FILE", f)
    monkeypatch.setattr("honcho_cli.commands.setup.CONFIG_FILE", f)
    for k in [k for k in os.environ if k.startswith("HONCHO_")]:
        monkeypatch.delenv(k)
    return f


@pytest.fixture
def runner():
    return CliRunner()


# --------------------------------------------------------------------------- #
# Helpers for `session view` — a fake SDK message, page, and Session


def _view_msg(i: int) -> MagicMock:
    return MagicMock(
        id=f"m{i}",
        peer_id="alice" if i % 2 == 0 else "bob",
        content=f"msg-{i}",
        token_count=i,
        metadata={},
        created_at=f"2026-01-01T00:00:00.{i:03d}Z",
    )


def _fake_page(
    items: list[Any],
    *,
    total: int | None = None,
    page: int | None = None,
    pages: int | None = None,
    has_next: bool = False,
    next_page: MagicMock | None = None,
) -> MagicMock:
    """A stand-in for the SDK's ``SyncPage`` with explicit (non-mock) metadata."""
    fake = MagicMock()
    fake.items = items
    fake.total = total
    fake.page = page
    fake.pages = pages
    fake.has_next_page.return_value = has_next
    fake.get_next_page.return_value = next_page
    return fake


def _fake_session(page: MagicMock) -> MagicMock:
    session = MagicMock()
    session.messages.return_value = page
    return session


def _patch_view(session: MagicMock, *, peer_id: str = ""):
    """Patch `session view`'s client + read-only Session construction."""
    client = MagicMock()
    config = MagicMock(session_id="sess1", workspace_id="ws1", peer_id=peer_id)
    return _nested(
        patch("honcho_cli.commands.session.get_client", return_value=(client, config)),
        patch(
            "honcho_cli.commands.session.existing_session",
            return_value=(session, True),
        ),
    )


def _summary(kind: str) -> Summary:
    return Summary(
        content=f"{kind} summary",
        message_id="m1",
        summary_type=f"honcho_chat_summary_{kind}",
        created_at="2026-01-01T00:00:00Z",
        token_count=3,
    )


@contextmanager
def _nested(*managers):
    with ExitStack() as stack:
        yield [stack.enter_context(m) for m in managers]


# --------------------------------------------------------------------------- #
# 1. `honcho init` end-to-end


class TestInit:
    def test_first_run_writes_exact_shape(self, cfg, runner):
        """First run with --api-key + --base-url writes apiKey + environmentUrl only."""
        with patch(
            "honcho_cli.commands.setup._test_connection", return_value=(True, "OK")
        ):
            result = runner.invoke(
                app,
                [
                    "init",
                    "--api-key",
                    "test-key-123",
                    "--base-url",
                    "http://localhost:8000",
                ],
            )
        assert result.exit_code == 0, result.stderr
        assert json.loads(cfg.read_text()) == {
            "environmentUrl": "http://localhost:8000",
            "apiKey": "test-key-123",
        }

    def test_preserves_foreign_keys(self, cfg, runner):
        """Second run must not clobber sibling-tool keys (`hosts`, `sessions`, ...)."""
        cfg.write_text(
            json.dumps(
                {
                    "apiKey": "old",
                    "environmentUrl": "http://old.example",
                    "hosts": {"claude_code": {"peerName": "user"}},
                    "sessions": {"/Users/user": "home-chat"},
                    "sessionStrategy": "chat-instance",
                }
            )
        )
        with patch(
            "honcho_cli.commands.setup._test_connection", return_value=(True, "OK")
        ):
            result = runner.invoke(
                app,
                [
                    "init",
                    "--api-key",
                    "new-key",
                    "--base-url",
                    "https://api.honcho.dev",
                ],
            )
        assert result.exit_code == 0, result.stderr
        on_disk = json.loads(cfg.read_text())
        assert on_disk["apiKey"] == "new-key"
        assert on_disk["environmentUrl"] == "https://api.honcho.dev"
        assert on_disk["hosts"] == {"claude_code": {"peerName": "user"}}
        assert on_disk["sessions"] == {"/Users/user": "home-chat"}
        assert on_disk["sessionStrategy"] == "chat-instance"


# --------------------------------------------------------------------------- #
# 2. Destructive-confirm guards


def _openapi(*parameters: str) -> httpx.Response:
    delete = {"parameters": [{"name": name} for name in parameters]}
    return httpx.Response(
        200, json={"paths": {"/v3/workspaces/{workspace_id}": {"delete": delete}}}
    )


def _preview(kind: str, target: str, *, derived: int = 0) -> dict[str, Any]:
    return {
        "dry_run": True,
        "target": {"type": kind, "id": target},
        "would_delete": {
            "sessions": 1,
            "messages": 2,
            "conclusions": {
                "total": 3 + derived,
                "direct": 3,
                "derived": derived,
                "by_level": {"explicit": 3 + derived},
            },
            "peer_cards": 2,
        },
    }


class WorkspaceServer:
    """A Honcho API in memory, as an httpx transport, for `workspace delete`.

    Serves the workspace list, the session list and the deletes, and records
    every request. A get-or-create of the workspace (``POST /v3/workspaces``)
    is what the delete command must never send: it would create a missing
    workspace.
    """

    def __init__(
        self,
        workspace_id: str,
        *,
        exists: bool = True,
        sessions: tuple[str, ...] = (),
        scoped_key: bool = False,
        dry_run: bool = True,
        honors_dry_run: bool = True,
    ) -> None:
        self.workspace_id = workspace_id
        self.dry_run = dry_run  # False: a server older than the parameter
        # False: lists the parameter but deletes anyway
        self.honors_dry_run = honors_dry_run
        self.exists = exists
        self.sessions = list(sessions)
        self.scoped_key = scoped_key  # the key cannot list workspaces
        self.requests: list[str] = []

    def client(self):
        """The real SDK client, talking to this server."""
        import honcho

        url = "http://honcho.test"
        return honcho.Honcho(
            base_url=url,
            api_key="k",
            workspace_id=self.workspace_id,
            http_client=httpx.Client(transport=httpx.MockTransport(self), base_url=url),
        )

    def _page(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        return {"items": items, "total": len(items), "page": 1, "size": 100, "pages": 1}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        self.requests.append(f"{request.method} {path}")
        ws_path = f"/v3/workspaces/{self.workspace_id}"
        if path == "/v3/workspaces/list":
            if self.scoped_key:
                return httpx.Response(401, json={"detail": "admin key required"})
            items = (
                [
                    {
                        "id": self.workspace_id,
                        "metadata": {},
                        "configuration": {},
                        "created_at": "2026-01-01T00:00:00Z",
                    }
                ]
                if self.exists
                else []
            )
            return httpx.Response(200, json=self._page(items))
        if path == f"{ws_path}/sessions/list":
            items = [
                {
                    "id": sid,
                    "workspace_id": self.workspace_id,
                    "is_active": True,
                    "metadata": {},
                    "configuration": {},
                    "created_at": "2026-01-01T00:00:00Z",
                }
                for sid in (self.sessions if self.exists else [])
            ]
            return httpx.Response(200, json=self._page(items))
        if path == f"{ws_path}/sessions":  # session get-or-create, as a read
            sid = json.loads(request.content)["id"]
            return httpx.Response(
                200,
                json={
                    "id": sid,
                    "workspace_id": self.workspace_id,
                    "is_active": True,
                    "metadata": {},
                    "configuration": {},
                    "created_at": "2026-01-01T00:00:00Z",
                },
            )
        if path == "/openapi.json":
            return _openapi(*(["dry_run"] if self.dry_run else []))
        if request.method == "DELETE" and path.startswith(ws_path):
            if not self.exists:
                return httpx.Response(404, json={"detail": "Workspace not found"})
            if self.dry_run and self.honors_dry_run and "dry_run" in request.url.params:
                self.requests.pop()
                preview = _preview("workspace", self.workspace_id)
                if self.sessions:
                    conflict = {"detail": "active session(s) remain"}
                    return httpx.Response(409, json={**conflict, "preview": preview})
                return httpx.Response(200, json=preview)
            return httpx.Response(202, json={"message": "accepted"})
        return httpx.Response(
            500, json={"detail": f"unexpected {request.method} {path}"}
        )

    @property
    def created_workspace(self) -> bool:
        return "POST /v3/workspaces" in self.requests


class TestDestructiveConfirm:
    def _delete(self, server: WorkspaceServer, *args: str, input: str | None = None):
        client = server.client()
        with (
            patch(
                "honcho_cli.commands.workspace.get_client",
                return_value=(client, MagicMock()),
            ),
            patch("honcho_cli.commands.workspace._with_workspace", return_value=client),
        ):
            return CliRunner().invoke(
                app, ["workspace", "delete", server.workspace_id, *args], input=input
            )

    def test_workspace_delete_aborts_on_no(self, cfg):
        """`workspace delete` without --yes: 'n' at prompt → no delete, non-zero exit."""
        server = WorkspaceServer("ws1")
        result = self._delete(server, input="n\n")
        assert result.exit_code != 0
        assert server.requests == ["POST /v3/workspaces/list"]

    @pytest.mark.parametrize(
        "args", [(), ("--yes",), ("--dry-run",), ("--cascade", "--yes")]
    )
    def test_workspace_delete_missing_is_not_found_and_creates_nothing(self, cfg, args):
        """A missing workspace fails before the prompt, and is never created."""
        server = WorkspaceServer("missing", exists=False)
        result = self._delete(server, *args)
        assert result.exit_code == 1
        assert "WORKSPACE_NOT_FOUND" in result.output
        assert server.requests == ["POST /v3/workspaces/list"]

    def test_workspace_delete_dry_run_lists_sessions_without_creating(self, cfg):
        server = WorkspaceServer("ws1", sessions=("s1", "s2"))
        result = self._delete(server, "--dry-run")
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["session_ids"] == ["s1", "s2"]
        assert "note" not in data
        assert not server.created_workspace
        assert not any(r.startswith("DELETE") for r in server.requests)

    def test_workspace_delete_existing_with_yes_deletes(self, cfg):
        server = WorkspaceServer("ws1", sessions=("s1",))
        result = self._delete(server, "--cascade", "--yes")
        assert result.exit_code == 0, result.output
        assert not server.created_workspace
        assert server.requests[-2:] == [
            "DELETE /v3/workspaces/ws1/sessions/s1",
            "DELETE /v3/workspaces/ws1",
        ]

    def test_workspace_delete_scoped_key_missing_is_not_found(self, cfg):
        """A key that cannot list workspaces gets the delete's own 404."""
        server = WorkspaceServer("missing", exists=False, scoped_key=True)
        result = self._delete(server, "--yes")
        assert result.exit_code == 1
        assert "WORKSPACE_NOT_FOUND" in result.output
        assert not server.created_workspace

    def test_workspace_delete_scoped_key_dry_run_says_unverified(self, cfg):
        server = WorkspaceServer("missing", exists=False, scoped_key=True)
        result = self._delete(server, "--dry-run")
        assert result.exit_code == 0, result.output
        assert "could not confirm" in json.loads(result.output)["note"]
        assert not server.created_workspace

    def test_workspace_dry_run_has_the_servers_counts(self, cfg):
        server = WorkspaceServer("ws")
        plan = json.loads(self._delete(server, "--dry-run").output)
        assert plan["would_delete"]["messages"] == 2
        assert "blocked" not in plan
        assert not any(r.startswith("DELETE") for r in server.requests)

    def test_workspace_dry_run_says_active_sessions_block_it(self, cfg):
        server = WorkspaceServer("ws", sessions=("s1",))
        plan = json.loads(self._delete(server, "--dry-run").output)
        assert "--cascade" in plan["blocked"]
        assert plan["would_delete"]["conclusions"]["total"] == 3
        assert plan["session_ids"] == ["s1"]

        cascading = json.loads(self._delete(server, "--dry-run", "--cascade").output)
        assert "blocked" not in cascading
        assert cascading["would_delete"] == plan["would_delete"]

    def test_workspace_dry_run_never_deletes_on_an_older_server(self, cfg):
        server = WorkspaceServer("ws", sessions=("s1",), dry_run=False)
        result = self._delete(server, "--dry-run")
        assert result.exit_code == 0, result.output
        plan = json.loads(result.output)
        assert plan["session_ids"] == ["s1"]
        assert "would_delete" not in plan
        assert "counts_unavailable" in plan
        assert not any(r.startswith("DELETE") for r in server.requests)

    def test_workspace_dry_run_that_deleted_exits_non_zero(self, cfg):
        """A server that ignores `dry_run` must not look like a harmless preview."""
        server = WorkspaceServer("ws", honors_dry_run=False)
        result = self._delete(server, "--dry-run")
        assert result.exit_code == 1, result.output
        assert "DELETED_WITHOUT_CONFIRMATION" in result.output
        assert "counts_unavailable" not in result.output

    def test_session_delete_aborts_on_no(self, cfg, runner):
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )
        session = MagicMock()
        client = MagicMock()
        client.session.return_value = session
        config = MagicMock(session_id="s1", workspace_id="ws1")
        with patch(
            "honcho_cli.commands.workspace.get_client", return_value=(client, config)
        ):
            result = runner.invoke(app, ["session", "delete", "s1"], input="n\n")
        assert result.exit_code != 0
        session.delete.assert_not_called()


class ResourceServer:
    """A Honcho API in memory, as an httpx transport, holding sessions and peers.

    Answers the workspace get-or-create, the session and peer lists, and
    session deletes, and records every request. Any other request gets a 500.
    ``POST .../sessions`` and ``POST .../peers`` are the get-or-create calls a
    read or a delete must never send.
    """

    WS = "ws1"
    T0 = "2026-01-01T00:00:00Z"

    def __init__(
        self,
        *,
        sessions: dict[str, dict[str, Any]] | None = None,
        peers: dict[str, dict[str, Any]] | None = None,
        scoped_key: bool = False,
        dry_run: bool = True,
        honors_dry_run: bool = True,
    ) -> None:
        self.dry_run = dry_run  # False: a server older than the parameter
        # False: lists the parameter but deletes anyway, like a hosted gateway
        # that is not yet refusing a dry run it cannot honor
        self.honors_dry_run = honors_dry_run
        self.sessions = dict(sessions or {})  # id -> metadata
        self.peers = dict(peers or {})
        self.scoped_key = scoped_key  # the key cannot list sessions or peers
        self.requests: list[str] = []

    def client(self):
        """The real SDK client, talking to this server."""
        import honcho

        url = "http://honcho.test"
        return honcho.Honcho(
            base_url=url,
            api_key="k",
            workspace_id=self.WS,
            http_client=httpx.Client(transport=httpx.MockTransport(self), base_url=url),
        )

    def _session(self, sid: str, metadata: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": sid,
            "workspace_id": self.WS,
            "is_active": True,
            "metadata": metadata,
            "configuration": {},
            "created_at": self.T0,
        }

    def _peer(self, pid: str, metadata: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": pid,
            "workspace_id": self.WS,
            "metadata": metadata,
            "configuration": {},
            "created_at": self.T0,
        }

    @staticmethod
    def _page(items: list[dict[str, Any]]) -> dict[str, Any]:
        return {"items": items, "total": len(items), "page": 1, "size": 50, "pages": 1}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        self.requests.append(f"{request.method} {path}")
        base = f"/v3/workspaces/{self.WS}"
        body = json.loads(request.content) if request.content else {}
        wanted = (body.get("filters") or {}).get("id")
        if path == "/v3/workspaces":
            return httpx.Response(
                200,
                json={
                    "id": self.WS,
                    "metadata": {},
                    "configuration": {},
                    "created_at": self.T0,
                },
            )
        if path in (f"{base}/sessions/list", f"{base}/peers/list"):
            if self.scoped_key:
                return httpx.Response(403, json={"detail": "workspace key required"})
            if path.endswith("sessions/list"):
                items = [self._session(k, v) for k, v in self.sessions.items()]
            else:
                items = [self._peer(k, v) for k, v in self.peers.items()]
            return httpx.Response(
                200, json=self._page([i for i in items if wanted in (None, i["id"])])
            )
        if path == f"{base}/sessions":  # get-or-create
            sid = body["id"]
            return httpx.Response(
                200, json=self._session(sid, self.sessions.setdefault(sid, {}))
            )
        if path == f"{base}/peers":  # get-or-create
            pid = body["id"]
            return httpx.Response(
                200, json=self._peer(pid, self.peers.setdefault(pid, {}))
            )
        if path.startswith(f"{base}/sessions/") and path.endswith(
            ("/peers", "/messages/list")
        ):  # the prompt's session summary
            return httpx.Response(200, json=self._page([]))
        if path == "/openapi.json":
            return _openapi(*(["dry_run"] if self.dry_run else []))
        if (
            request.method == "DELETE"
            and self.dry_run
            and self.honors_dry_run
            and "dry_run" in request.url.params
        ):
            self.requests.pop()
            kind, target = path.removeprefix(f"{base}/").split("/")
            return httpx.Response(
                200, json=_preview(kind.removesuffix("s"), target, derived=4)
            )
        if request.method == "DELETE" and path.startswith(f"{base}/conclusions/"):
            return httpx.Response(204)
        if request.method == "DELETE" and path.startswith(f"{base}/sessions/"):
            sid = path.rsplit("/", 1)[1]
            if self.sessions.pop(sid, None) is None:
                return httpx.Response(404, json={"detail": "Session not found"})
            return httpx.Response(202, json={"message": "accepted"})
        return httpx.Response(
            500, json={"detail": f"unexpected {request.method} {path}"}
        )

    @property
    def created(self) -> list[str]:
        """The session and peer get-or-create requests this server received."""
        base = f"POST /v3/workspaces/{self.WS}"
        return [r for r in self.requests if r in (f"{base}/sessions", f"{base}/peers")]


@pytest.mark.real_lookup
class TestReadsDoNotCreate:
    """Read-only session and peer commands, and `session delete`, never create.

    They used ``client.session(id)``/``client.peer(id)`` and ``get_metadata()``,
    which are get-or-create calls: asking about a mistyped ID created it.
    """

    def _run(self, server: ResourceServer, *args: str, input: str | None = None):
        client = server.client()
        config = MagicMock(workspace_id=server.WS, session_id="", peer_id="")
        with (
            patch(
                "honcho_cli.commands.session.get_client", return_value=(client, config)
            ),
            patch("honcho_cli.commands.peer.get_client", return_value=(client, config)),
            patch(
                "honcho_cli.commands.conclusion.get_client",
                return_value=(client, config),
            ),
        ):
            return CliRunner().invoke(app, list(args), input=input)

    @pytest.mark.parametrize(
        "args",
        [
            ["session", "inspect", "ghost"],
            ["session", "view", "ghost"],
            ["session", "context", "ghost"],
            ["session", "summaries", "ghost"],
            ["session", "peers", "ghost"],
            ["session", "search", "q", "ghost"],
            ["session", "representation", "alice", "ghost"],
            ["session", "get-metadata", "ghost"],
            ["session", "delete", "ghost", "--yes"],
            ["session", "delete", "ghost"],
        ],
    )
    def test_missing_session_is_not_found(self, cfg, args):
        server = ResourceServer(sessions={"s1": {}})
        result = self._run(server, *args, input="y\n")
        assert result.exit_code == 1, result.output
        assert "SESSION_NOT_FOUND" in result.output
        assert server.created == []
        assert not any(r.startswith("DELETE") for r in server.requests)
        assert "ghost" not in server.sessions

    @pytest.mark.parametrize(
        "args",
        [
            ["peer", "inspect", "ghost"],
            ["peer", "card", "ghost"],
            ["peer", "chat", "q", "-p", "ghost"],
            ["peer", "search", "q", "-p", "ghost"],
            ["peer", "get-metadata", "ghost"],
            ["peer", "representation", "ghost"],
        ],
    )
    def test_missing_peer_is_not_found(self, cfg, args):
        server = ResourceServer(peers={"alice": {}})
        result = self._run(server, *args)
        assert result.exit_code == 1, result.output
        # `peer chat` reports NOT_FOUND through its own chat error handler.
        assert "NOT_FOUND" in result.output
        assert server.created == []
        assert "ghost" not in server.peers

    def test_session_list_for_a_missing_peer_is_not_found(self, cfg):
        server = ResourceServer(peers={"alice": {}})
        result = self._run(server, "session", "list", "--peer", "ghost")
        assert result.exit_code == 1, result.output
        assert "PEER_NOT_FOUND" in result.output
        assert server.created == []

    def test_get_metadata_reads_existing_without_get_or_create(self, cfg):
        server = ResourceServer(sessions={"s1": {"k": "v"}}, peers={"alice": {"a": 1}})
        result = self._run(server, "session", "get-metadata", "s1")
        assert result.exit_code == 0, result.output
        assert json.loads(result.output)["metadata"] == {"k": "v"}
        result = self._run(server, "peer", "get-metadata", "alice")
        assert result.exit_code == 0, result.output
        assert json.loads(result.output)["metadata"] == {"a": 1}
        assert server.created == []

    def test_scope_peer_is_not_looked_up(self, cfg):
        """Scope peers are left out of the peer list, so they skip the lookup."""
        from honcho_cli.lookup import existing_peer

        server = ResourceServer(peers={"alice": {}})
        peer, checked = existing_peer(server.client(), "scope.team")
        assert (peer.id, checked) == ("scope.team", False)
        assert server.requests == []

    @pytest.mark.parametrize(
        "command",
        [
            ("session", "delete", "s1"),
            ("conclusion", "delete", "c1", "--observer", "alice"),
        ],
    )
    def test_delete_dry_run_only_counts(self, cfg, command):
        server = ResourceServer(sessions={"s1": {}}, peers={"alice": {}})
        result = self._run(server, *command, "--dry-run")
        assert result.exit_code == 0, result.output
        counts = json.loads(result.output)["would_delete"]["conclusions"]
        assert (counts["total"], counts["derived"]) == (7, 4)
        assert not any(r.startswith("DELETE") for r in server.requests)
        assert server.created == []

        older = ResourceServer(sessions={"s1": {}}, peers={"alice": {}}, dry_run=False)
        result = self._run(older, *command, "--dry-run")
        assert result.exit_code == 1
        assert not any(r.startswith("DELETE") for r in older.requests)

    @pytest.mark.parametrize(
        "command",
        [
            ("session", "delete", "s1"),
            ("conclusion", "delete", "c1", "--observer", "alice"),
        ],
    )
    def test_prompt_preview_that_deleted_stops_before_the_confirm(self, cfg, command):
        """A server that ignores `dry_run` has deleted by the time of the prompt."""
        server = ResourceServer(
            sessions={"s1": {}}, peers={"alice": {}}, honors_dry_run=False
        )
        with (
            patch("honcho_cli.commands.session.use_json", return_value=False),
            patch("honcho_cli.commands.conclusion.use_json", return_value=False),
        ):  # the prompt's preview only shows on a terminal
            result = self._run(server, *command, input="y\n")
        assert result.exit_code == 1
        assert "DELETED_WITHOUT_CONFIRMATION" in result.output
        assert "Delete " not in result.output  # no confirm prompt was shown

    @pytest.mark.parametrize(
        "command",
        [
            ("session", "delete", "s1", "--dry-run"),
            ("conclusion", "delete", "c1", "--observer", "alice", "--dry-run"),
        ],
    )
    def test_dry_run_that_deleted_exits_non_zero(self, cfg, command):
        """A server that ignores `dry_run` must not look like a harmless preview."""
        server = ResourceServer(
            sessions={"s1": {}}, peers={"alice": {}}, honors_dry_run=False
        )
        result = self._run(server, *command)
        assert result.exit_code == 1, result.output
        assert "DELETED_WITHOUT_CONFIRMATION" in result.output
        assert "UNKNOWN_ERROR" not in result.output

    def test_session_delete_existing_deletes(self, cfg):
        server = ResourceServer(sessions={"s1": {}})
        result = self._run(server, "session", "delete", "s1", "--yes")
        assert result.exit_code == 0, result.output
        assert server.created == []
        assert server.requests[-1] == f"DELETE /v3/workspaces/{server.WS}/sessions/s1"

    def test_scoped_key_falls_back_to_the_server(self, cfg):
        """A key that cannot list sessions reads metadata as before."""
        server = ResourceServer(sessions={"s1": {"k": "v"}}, scoped_key=True)
        result = self._run(server, "session", "get-metadata", "s1")
        assert result.exit_code == 0, result.output
        assert json.loads(result.output)["metadata"] == {"k": "v"}

    def test_scoped_key_delete_of_missing_session_is_the_servers_404(self, cfg):
        server = ResourceServer(scoped_key=True)
        result = self._run(server, "session", "delete", "ghost", "--yes")
        assert result.exit_code == 1, result.output
        assert "SESSION_NOT_FOUND" in result.output
        assert server.created == []


# --------------------------------------------------------------------------- #
# 3. JSON output contract — scripts pipe these


class TestJsonContract:
    def test_workspace_list_json_array_shape(self, cfg, runner):
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )
        client = MagicMock()
        client.workspaces.return_value = ["ws-a", "ws-b"]
        with patch(
            "honcho_cli.commands.workspace.get_client",
            return_value=(client, MagicMock()),
        ):
            result = runner.invoke(app, ["workspace", "list"])
        assert result.exit_code == 0, result.stderr
        assert json.loads(result.stdout) == [{"id": "ws-a"}, {"id": "ws-b"}]

    def test_workspace_search_preserves_full_content_in_json_mode(self, cfg, runner):
        cfg.write_text(
            json.dumps(
                {
                    "apiKey": "k",
                    "environmentUrl": "http://localhost:8000",
                    "workspace_id": "ws1",
                }
            )
        )
        message = MagicMock(
            id="msg1",
            content="x" * 250,
            peer_id="peer1",
            session_id="sess1",
            created_at="2026-01-01T00:00:00Z",
        )
        client = MagicMock()
        client.search.return_value = [message]
        config = MagicMock(workspace_id="ws1")
        with patch(
            "honcho_cli.commands.workspace.get_client", return_value=(client, config)
        ):
            result = runner.invoke(app, ["workspace", "search", "topic", "-w", "ws1"])
        assert result.exit_code == 0, result.stderr
        payload = json.loads(result.stdout)
        assert payload == [
            {
                "id": "msg1",
                "content": "x" * 250,
                "peer_id": "peer1",
                "session_id": "sess1",
                "created_at": "2026-01-01T00:00:00Z",
            }
        ]

    def test_workspace_chat_json_object_shape(self, cfg, runner):
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )
        client = MagicMock()
        client.chat.return_value = "across both peers"
        config = MagicMock(workspace_id="ws1", session_id="sess1")
        with patch(
            "honcho_cli.commands.workspace.get_client", return_value=(client, config)
        ):
            result = runner.invoke(
                app,
                [
                    "workspace",
                    "chat",
                    "what themes?",
                    "-w",
                    "ws1",
                    "-s",
                    "sess1",
                    "-r",
                    "low",
                ],
            )
        assert result.exit_code == 0, result.stderr
        assert json.loads(result.stdout) == {
            "workspace_id": "ws1",
            "query": "what themes?",
            "response": "across both peers",
        }
        client.chat.assert_called_once_with(
            "what themes?",
            session="sess1",
            reasoning_level="low",
        )

    def test_workspace_chat_forwards_single_scope(self, cfg, runner):
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )
        client = MagicMock()
        client.chat.return_value = "scoped"
        config = MagicMock(workspace_id="ws1", session_id="")
        with patch(
            "honcho_cli.commands.workspace.get_client", return_value=(client, config)
        ):
            result = runner.invoke(
                app,
                [
                    "workspace",
                    "chat",
                    "what themes?",
                    "-w",
                    "ws1",
                    "--scope",
                    "therapy",
                ],
            )
        assert result.exit_code == 0, result.stderr
        client.chat.assert_called_once_with(
            "what themes?",
            session=None,
            reasoning_level=None,
            scope="therapy",
        )

    def test_workspace_chat_forwards_scope_allowlist(self, cfg, runner):
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )
        client = MagicMock()
        client.chat.return_value = "allowlist"
        config = MagicMock(workspace_id="ws1", session_id="")
        with patch(
            "honcho_cli.commands.workspace.get_client", return_value=(client, config)
        ):
            result = runner.invoke(
                app,
                [
                    "workspace",
                    "chat",
                    "what themes?",
                    "-w",
                    "ws1",
                    "--scope",
                    "therapy",
                    "--scope",
                    "work,home",
                ],
            )
        assert result.exit_code == 0, result.stderr
        client.chat.assert_called_once_with(
            "what themes?",
            session=None,
            reasoning_level=None,
            scope=["therapy", "work", "home"],
        )

    def test_peer_chat_forwards_sessions_allowlist(self, cfg, runner):
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )
        peer = MagicMock()
        peer.chat.return_value = "from those sessions"
        client = MagicMock()
        client.peer.return_value = peer
        config = MagicMock(workspace_id="ws1", peer_id="alice", session_id="")
        with patch(
            "honcho_cli.commands.peer.get_client", return_value=(client, config)
        ):
            result = runner.invoke(
                app,
                [
                    "peer",
                    "chat",
                    "what happened?",
                    "-w",
                    "ws1",
                    "-p",
                    "alice",
                    "--sessions",
                    "s1,s2",
                ],
            )
        assert result.exit_code == 0, result.stderr
        peer.chat.assert_called_once_with(
            "what happened?",
            target=None,
            session=None,
            reasoning_level=None,
            sessions=["s1", "s2"],
        )

    def test_message_get_returns_single_json_object(self, cfg, runner):
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )
        msg = MagicMock(
            id="msg1",
            peer_id="peer1",
            content="hello",
            token_count=7,
            metadata={"kind": "demo"},
            created_at="2026-01-01T00:00:00Z",
        )
        session = MagicMock()
        session.get_message.return_value = msg
        client = MagicMock()
        client.session.return_value = session
        config = MagicMock(session_id="sess1", workspace_id="ws1")
        with patch(
            "honcho_cli.commands.message.get_client", return_value=(client, config)
        ):
            result = runner.invoke(
                app, ["message", "get", "msg1", "-s", "sess1", "-w", "ws1"]
            )
        assert result.exit_code == 0, result.stderr
        assert json.loads(result.stdout) == {
            "id": "msg1",
            "peer_id": "peer1",
            "content": "hello",
            "token_count": 7,
            "metadata": {"kind": "demo"},
            "created_at": "2026-01-01T00:00:00Z",
        }

    def test_message_create_prints_the_write_receipt(self, cfg, runner):
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )
        msg = MagicMock(
            id="msg1",
            peer_id="peer1",
            content="hello",
            token_count=7,
            created_at="2026-01-01T00:00:00Z",
            receipt_id="r1",
        )
        session = MagicMock()
        session.add_messages.return_value = [msg]
        client = MagicMock()
        client.session.return_value = session
        config = MagicMock(session_id="sess1", workspace_id="ws1")
        with patch(
            "honcho_cli.commands.message.get_client", return_value=(client, config)
        ):
            result = runner.invoke(
                app,
                ["message", "create", "hello", "-p", "peer1", "-s", "sess1", "--json"],
            )
        assert result.exit_code == 0, result.stderr
        assert json.loads(result.stdout)["receipt_id"] == "r1"

    @pytest.mark.parametrize("last", ["0", "-5"])
    def test_message_list_rejects_non_positive_last(self, cfg, runner, last):
        """Non-positive --last silently returned an empty list via slice semantics."""
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )
        config = MagicMock(session_id="sess1", workspace_id="ws1", peer_id="")
        with patch(
            "honcho_cli.commands.message.get_client", return_value=(MagicMock(), config)
        ) as get_client:
            result = runner.invoke(
                app,
                ["message", "list", "sess1", "--last", last, "-w", "ws1"],
            )
        assert result.exit_code == 1
        assert json.loads(result.stderr)["error"]["code"] == "INVALID_FLAGS"
        get_client.assert_not_called()

    def test_session_view_json_is_chronological_window(self, cfg, runner):
        """`session view` returns the most recent N messages oldest→newest by default."""
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )

        # Server returns newest-first when reverse=True (m4, m3, m2, m1, m0).
        page = _fake_page([_view_msg(i) for i in range(4, -1, -1)], total=5)
        session = _fake_session(page)

        with _patch_view(session):
            result = runner.invoke(
                app,
                ["session", "view", "sess1", "--last", "3", "-w", "ws1", "--json"],
            )

        assert result.exit_code == 0, result.stderr
        payload = json.loads(result.stdout)
        # Most recent 3 (m4,m3,m2) flipped to chronological: m2, m3, m4.
        assert [m["id"] for m in payload] == ["m2", "m3", "m4"]
        assert [m["content"] for m in payload] == ["msg-2", "msg-3", "msg-4"]
        session.messages.assert_called_once()
        assert session.messages.call_args.kwargs["reverse"] is True

    def test_session_view_rejects_all_with_last(self, cfg, runner):
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )
        config = MagicMock(session_id="sess1", workspace_id="ws1", peer_id="")
        with patch(
            "honcho_cli.commands.session.get_client", return_value=(MagicMock(), config)
        ):
            result = runner.invoke(
                app,
                ["session", "view", "sess1", "--all", "--last", "10", "-w", "ws1"],
            )
        assert result.exit_code == 1
        assert json.loads(result.stderr)["error"]["code"] == "INVALID_FLAGS"

    def test_session_view_page_fetches_exact_server_page(self, cfg, runner):
        """`--page N --size M` hits the API page directly (oldest-first)."""
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )

        # Page 2 contents, already chronological.
        page = _fake_page(
            [_view_msg(i) for i in (50, 51, 52)],
            total=120,
            page=2,
            pages=3,
            has_next=True,
        )
        session = _fake_session(page)

        with _patch_view(session):
            result = runner.invoke(
                app,
                [
                    "session",
                    "view",
                    "sess1",
                    "--page",
                    "2",
                    "--size",
                    "50",
                    "-w",
                    "ws1",
                    "--json",
                ],
            )

        assert result.exit_code == 0, result.stderr
        payload = json.loads(result.stdout)
        assert [m["id"] for m in payload] == ["m50", "m51", "m52"]
        session.messages.assert_called_once_with(
            filters=None,
            page=2,
            size=50,
            reverse=False,
        )

    def test_session_view_page_with_reverse_pages_from_newest(self, cfg, runner):
        """`--reverse --page N` pages from the newest end, not the oldest one flipped."""
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )
        page = _fake_page([_view_msg(i) for i in (9, 8, 7)], total=30, page=1, pages=10)
        session = _fake_session(page)

        with _patch_view(session):
            result = runner.invoke(
                app,
                [
                    "session",
                    "view",
                    "sess1",
                    "--page",
                    "1",
                    "--reverse",
                    "-w",
                    "ws1",
                    "--json",
                ],
            )

        assert result.exit_code == 0, result.stderr
        assert session.messages.call_args.kwargs["reverse"] is True
        # Server order is preserved: no local flip on top of a reversed fetch.
        assert [m["id"] for m in json.loads(result.stdout)] == ["m9", "m8", "m7"]

    def test_session_view_rejects_page_with_last(self, cfg, runner):
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )
        config = MagicMock(session_id="sess1", workspace_id="ws1", peer_id="")
        with patch(
            "honcho_cli.commands.session.get_client", return_value=(MagicMock(), config)
        ):
            result = runner.invoke(
                app,
                [
                    "session",
                    "view",
                    "sess1",
                    "--page",
                    "2",
                    "--last",
                    "10",
                    "-w",
                    "ws1",
                ],
            )
        assert result.exit_code == 1
        assert json.loads(result.stderr)["error"]["code"] == "INVALID_FLAGS"

    @pytest.mark.parametrize(
        "args",
        [
            ["--size", "10"],  # --size requires --page
            ["--page", "1", "--size", "500"],  # over the server's 100 ceiling
            ["--page", "0"],
            ["--last", "0"],
        ],
    )
    def test_session_view_rejects_bad_flags_before_any_api_call(
        self, cfg, runner, args
    ):
        """Flag validation runs before the client is built, so nothing reaches the API."""
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )
        with patch("honcho_cli.commands.session.get_client") as get_client:
            result = runner.invoke(
                app, ["session", "view", "sess1", *args, "-w", "ws1"]
            )
        assert result.exit_code == 1
        assert json.loads(result.stderr)["error"]["code"] == "INVALID_FLAGS"
        get_client.assert_not_called()

    def test_session_view_does_not_create_the_session(self, cfg, runner):
        """`view` is read-only: it must not use the get-or-create client.session()."""
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )
        session = _fake_session(_fake_page([_view_msg(1)], total=1))
        client = MagicMock()
        config = MagicMock(session_id="sess1", workspace_id="ws1", peer_id="")

        with (
            patch(
                "honcho_cli.commands.session.get_client", return_value=(client, config)
            ),
            patch(
                "honcho_cli.commands.session.existing_session",
                return_value=(session, True),
            ) as lookup,
        ):
            result = runner.invoke(
                app, ["session", "view", "sess1", "-w", "ws1", "--json"]
            )

        assert result.exit_code == 0, result.stderr
        client.session.assert_not_called()
        lookup.assert_called_once_with(client, "sess1")

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            (
                {},
                "honcho session view s1 --page 2 --size 50",
            ),
            (
                {"reverse": True, "show_ids": True},
                "honcho session view s1 --page 2 --size 50 --reverse --ids",
            ),
            (
                {"workspace": "ws2", "peer": "alice"},
                "honcho session view s1 --page 2 --size 50 -w ws2 -p alice",
            ),
        ],
    )
    def test_next_page_command_carries_the_invocation_scope(self, kwargs, expected):
        """A copied hint must land on the same workspace, peer, and ordering."""
        opts: dict[str, Any] = {
            "reverse": False,
            "show_ids": False,
            "workspace": None,
            "peer": None,
            **kwargs,
        }
        assert _next_page_command("s1", 2, 50, **opts) == expected

    @pytest.mark.parametrize(
        ("session_id", "workspace", "expected_fragment"),
        [
            ("has space", None, "'has space'"),
            ("a;rm -rf x", None, "'a;rm -rf x'"),
            ("s1", "ws$(id)", "'ws$(id)'"),
            ("s1", "ws|tee", "'ws|tee'"),
        ],
    )
    def test_next_page_command_shell_quotes_identifiers(
        self, session_id, workspace, expected_fragment
    ):
        """IDs only reject ?#%/\\ and control chars, so spaces and metacharacters reach here."""
        hint = _next_page_command(
            session_id,
            2,
            50,
            reverse=False,
            show_ids=False,
            workspace=workspace,
            peer=None,
        )
        assert expected_fragment in hint

    def test_session_view_hint_carries_group_level_scope(self, cfg, runner):
        """-w/-p also parse at group level, where the command-level params are None."""
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )
        session = _fake_session(_fake_page([_view_msg(1)], total=10, page=1, pages=5))

        with (
            _patch_view(session),
            patch("honcho_cli.output.use_json", return_value=False),
        ):
            result = runner.invoke(
                app,
                ["session", "-w", "ws2", "-p", "alice", "view", "sess1", "--page", "1"],
            )

        assert result.exit_code == 0, result.stderr
        assert "-w ws2" in result.stderr
        assert "-p alice" in result.stderr

    def test_session_view_last_walks_pages_past_the_page_cap(self, cfg, runner):
        """`--last N` above the 100-item server cap keeps walking instead of truncating."""
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )

        # Newest-first pages of 100: m149..m50, then m49..m0.
        second = _fake_page([_view_msg(i) for i in range(49, -1, -1)], total=150)
        first = _fake_page(
            [_view_msg(i) for i in range(149, 49, -1)],
            total=150,
            has_next=True,
            next_page=second,
        )
        session = _fake_session(first)

        with _patch_view(session):
            result = runner.invoke(
                app,
                ["session", "view", "sess1", "--last", "120", "-w", "ws1", "--json"],
            )

        assert result.exit_code == 0, result.stderr
        payload = json.loads(result.stdout)
        assert len(payload) == 120
        # Oldest of the 120-message tail first, newest last.
        assert payload[0]["id"] == "m30"
        assert payload[-1]["id"] == "m149"
        assert session.messages.call_args.kwargs["size"] == 100

    def test_session_summaries_json_nests_summary_objects(self, cfg, runner):
        """Summaries are SDK models; they were emitted as their Python repr string."""
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )
        sess = MagicMock()
        sess.summaries.return_value = SessionSummaries(
            id="sess1", short_summary=_summary("short"), long_summary=None
        )
        client = MagicMock()
        client.session.return_value = sess
        config = MagicMock(session_id="sess1", workspace_id="ws1")
        with patch(
            "honcho_cli.commands.session.get_client", return_value=(client, config)
        ):
            result = runner.invoke(
                app, ["session", "summaries", "sess1", "-w", "ws1", "--json"]
            )
        assert result.exit_code == 0, result.stderr
        assert json.loads(result.stdout) == {
            "session_id": "sess1",
            "short_summary": _summary("short").model_dump(),
            "long_summary": None,
        }

    def test_session_receipt_json_and_wait(self, cfg, runner):
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )
        receipt = WriteReceipt(
            id="r1",
            created_at=datetime(2026, 12, 10, tzinfo=UTC),
            status="applied",
            entries=[
                WriteReceiptEntry(
                    kind="representation",
                    observer="alice",
                    observed="alice",
                    status="applied",
                )
            ],
        )
        sess = MagicMock()
        sess.get_receipt.return_value = receipt
        sess.wait_for_receipt.return_value = receipt
        client = MagicMock()
        config = MagicMock(session_id="sess1", workspace_id="ws1")
        with (
            patch(
                "honcho_cli.commands.session.get_client",
                return_value=(client, config),
            ),
            patch("honcho_cli.commands.session.Session", return_value=sess),
        ):
            result = runner.invoke(
                app, ["session", "receipt", "r1", "sess1", "-w", "ws1", "--json"]
            )
            waited = runner.invoke(
                app,
                ["session", "receipt", "r1", "sess1", "--wait", "30", "--json"],
            )
        assert result.exit_code == 0, result.stderr
        assert json.loads(result.stdout) == receipt.model_dump(mode="json")
        sess.get_receipt.assert_called_once_with("r1")
        assert waited.exit_code == 0, waited.stderr
        sess.wait_for_receipt.assert_called_once_with("r1", timeout=30.0)
        # Read-only: never the get-or-create that would recreate the session.
        client.session.assert_not_called()

    def test_session_inspect_json_nests_summary_objects(self, cfg, runner):
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )
        sess = MagicMock()
        sess.peers.return_value = []
        sess.messages.return_value = _fake_page([], total=0)
        sess.summaries.return_value = SessionSummaries(
            id="sess1", short_summary=_summary("short"), long_summary=_summary("long")
        )
        sess.get_configuration.return_value = None
        client = MagicMock()
        client.session.return_value = sess
        config = MagicMock(session_id="sess1", workspace_id="ws1")
        with patch(
            "honcho_cli.commands.session.get_client", return_value=(client, config)
        ):
            result = runner.invoke(
                app, ["session", "inspect", "sess1", "-w", "ws1", "--json"]
            )
        assert result.exit_code == 0, result.stderr
        assert json.loads(result.stdout)["summaries"] == {
            "short": _summary("short").model_dump(),
            "long": _summary("long").model_dump(),
        }

    def test_session_context_json_nests_summary_and_messages(self, cfg, runner):
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )
        message = Message(
            id="m1",
            content="hello",
            peer_id="alice",
            session_id="sess1",
            workspace_id="ws1",
            metadata={},
            created_at=datetime(2026, 1, 1, tzinfo=UTC),
            token_count=1,
        )
        sess = MagicMock()
        sess.context.return_value = SessionContext(
            session_id="sess1",
            messages=[message],
            summary=_summary("short"),
            peer_representation=None,
            peer_card=None,
        )
        client = MagicMock()
        client.session.return_value = sess
        config = MagicMock(session_id="sess1", workspace_id="ws1")
        with patch(
            "honcho_cli.commands.session.get_client", return_value=(client, config)
        ):
            result = runner.invoke(
                app, ["session", "context", "sess1", "-w", "ws1", "--json"]
            )
        assert result.exit_code == 0, result.stderr
        assert json.loads(result.stdout) == {
            "session_id": "sess1",
            "summary": _summary("short").model_dump(),
            "peer_representation": None,
            "peer_card": None,
            "messages": [
                {
                    "id": "m1",
                    "peer_id": "alice",
                    "content": "hello",
                    "token_count": 1,
                    "metadata": {},
                    "created_at": "2026-01-01 00:00:00+00:00",
                }
            ],
        }

    def test_workspace_queue_status_json_nests_session_status(self, cfg, runner):
        cfg.write_text(
            json.dumps(
                {
                    "apiKey": "k",
                    "environmentUrl": "http://localhost:8000",
                    "workspace_id": "ws1",
                }
            )
        )
        counts = {
            "total_work_units": 3,
            "completed_work_units": 1,
            "failed_work_units": 1,
            "in_progress_work_units": 0,
            "pending_work_units": 1,
        }
        client = MagicMock()
        client.queue_status.return_value = QueueStatusResponse(
            **counts,
            sessions={"sess1": SessionQueueStatus(session_id="sess1", **counts)},
        )
        config = MagicMock(workspace_id="ws1", session_id="")
        with patch(
            "honcho_cli.commands.workspace.get_client", return_value=(client, config)
        ):
            result = runner.invoke(
                app, ["workspace", "queue-status", "-w", "ws1", "--json"]
            )
        assert result.exit_code == 0, result.stderr
        assert json.loads(result.stdout) == {
            **counts,
            "sessions": {"sess1": {"session_id": "sess1", **counts}},
        }

    @pytest.mark.parametrize("flags", [[], ["--full"]])
    def test_workspace_outline(
        self, cfg, runner, monkeypatch: pytest.MonkeyPatch, flags: list[str]
    ):
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )
        data: dict[str, Any] = {
            "content": 'Workspace "ws1"\n\nPeers (recent)\n- "[bold]al" | 2 sessions',
            "totals": {"peers": 1, "sessions": 0, "scopes": 0},
            "peers": [{"id": "[bold]al", "session_count": 2, "last_message_at": None}],
            "scopes": [],
            "sessions": [],
        }
        client = MagicMock()
        client.outline.return_value = WorkspaceOutline.model_validate(data)
        config = MagicMock(workspace_id="ws1")
        with patch(
            "honcho_cli.commands.workspace.get_client", return_value=(client, config)
        ):
            command = ["workspace", "outline", "-w", "ws1", *flags]
            piped = runner.invoke(app, command)
            monkeypatch.setattr("honcho_cli.output.is_tty", lambda: True)
            terminal = runner.invoke(app, command)
            as_json = runner.invoke(app, [*command, "--json"])

        assert terminal.exit_code == 0, terminal.stderr
        assert terminal.stdout == data["content"] + "\n"
        assert json.loads(piped.stdout) == json.loads(as_json.stdout) == data
        for call in client.outline.call_args_list:
            assert call.kwargs == {"full": bool(flags)}

    def test_workspace_outline_on_an_older_server(self, cfg, runner):
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )
        client = MagicMock()
        client.outline.side_effect = NotFoundError("Not Found")
        with patch(
            "honcho_cli.commands.workspace.get_client",
            return_value=(client, MagicMock(workspace_id="ws1")),
        ):
            result = runner.invoke(app, ["workspace", "outline", "-w", "ws1"])
        assert result.exit_code == 1
        error = json.loads(result.stderr)["error"]
        assert error["code"] == "UNSUPPORTED_SERVER"
        assert "Upgrade" in error["message"]


# --------------------------------------------------------------------------- #
# 4. Exit codes on error


class TestExitCodes:
    def test_no_workspace_scoped_exits_nonzero_with_code(self, cfg, runner):
        """Running a workspace-scoped command with no workspace → NO_WORKSPACE on stderr, exit 1."""
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )
        result = runner.invoke(app, ["peer", "list"])
        assert result.exit_code == 1
        assert json.loads(result.stderr)["error"]["code"] == "NO_WORKSPACE"

    def test_not_found_exits_nonzero_with_code(self, cfg, runner):
        """SDK NotFoundError → structured error, exit 1."""
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )
        client = MagicMock()
        client.peer.return_value.get_card.side_effect = NotFoundError("not found")
        config = MagicMock(peer_id="missing", session_id="", workspace_id="ws1")
        with patch(
            "honcho_cli.commands.peer.get_client", return_value=(client, config)
        ):
            result = runner.invoke(app, ["peer", "inspect", "missing", "-w", "ws1"])
        assert result.exit_code == 1
        assert json.loads(result.stderr)["error"]["code"] == "PEER_NOT_FOUND"

    def test_workspace_chat_invalid_reasoning_exits_nonzero(self, cfg, runner):
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )
        result = runner.invoke(
            app, ["workspace", "chat", "what themes?", "-w", "ws1", "-r", "nope"]
        )
        assert result.exit_code == 1
        assert json.loads(result.stderr)["error"]["code"] == "INVALID_REASONING"

    def test_workspace_chat_scope_and_session_are_exclusive(self, cfg, runner):
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )
        config = MagicMock(workspace_id="ws1", session_id="sess1")
        with patch(
            "honcho_cli.commands.workspace.get_client",
            return_value=(MagicMock(), config),
        ):
            result = runner.invoke(
                app,
                [
                    "workspace",
                    "chat",
                    "q",
                    "-w",
                    "ws1",
                    "-s",
                    "sess1",
                    "--scope",
                    "therapy",
                ],
            )
        assert result.exit_code == 1
        assert json.loads(result.stderr)["error"]["code"] == "INCOMPATIBLE_FLAGS"

    def test_peer_chat_scope_and_sessions_are_exclusive(self, cfg, runner):
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )
        config = MagicMock(workspace_id="ws1", peer_id="alice", session_id="")
        with patch(
            "honcho_cli.commands.peer.get_client", return_value=(MagicMock(), config)
        ):
            result = runner.invoke(
                app,
                [
                    "peer",
                    "chat",
                    "q",
                    "-w",
                    "ws1",
                    "-p",
                    "alice",
                    "--scope",
                    "therapy",
                    "--sessions",
                    "s1",
                ],
            )
        assert result.exit_code == 1
        assert json.loads(result.stderr)["error"]["code"] == "INCOMPATIBLE_FLAGS"

    def test_workspace_chat_env_session_conflict_names_the_variable(self, cfg, runner):
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )
        # session_id populated but no -s typed: it came from HONCHO_SESSION_ID
        config = MagicMock(workspace_id="ws1", session_id="ambient")
        with patch(
            "honcho_cli.commands.workspace.get_client",
            return_value=(MagicMock(), config),
        ):
            result = runner.invoke(
                app, ["workspace", "chat", "q", "-w", "ws1", "--scope", "therapy"]
            )
        assert result.exit_code == 1
        err = json.loads(result.stderr)["error"]
        assert err["code"] == "INCOMPATIBLE_FLAGS"
        assert "--scope was not applied" in err["message"]
        assert "'ambient' by HONCHO_SESSION_ID" in err["message"]
        assert "env -u HONCHO_SESSION_ID" in err["message"]

    def test_workspace_chat_bad_scope_keeps_server_message(self, cfg, runner):
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )
        client = MagicMock()
        client.chat.side_effect = NotFoundError(
            "Scope no-such-scope not found in workspace ws1"
        )
        config = MagicMock(workspace_id="ws1", session_id="")
        with patch(
            "honcho_cli.commands.workspace.get_client", return_value=(client, config)
        ):
            result = runner.invoke(
                app,
                ["workspace", "chat", "q", "-w", "ws1", "--scope", "no-such-scope"],
            )
        assert result.exit_code == 1
        err = json.loads(result.stderr)["error"]
        assert err["code"] == "NOT_FOUND"
        assert err["message"] == "Scope no-such-scope not found in workspace ws1"


# --------------------------------------------------------------------------- #
# `honcho scope` — CRUD over the scopes routes, fail-closed name resolution


class TestScopeCommands:
    def test_scope_create_with_sessions_json_shape(self, cfg, runner):
        """create → client.scope(name, metadata) then add_sessions with the flattened CSV list."""
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )
        scope = MagicMock(
            id="therapy", metadata={"team": "care"}, created_at="2026-01-01T00:00:00Z"
        )
        client = MagicMock()
        client.scope.return_value = scope
        with patch(
            "honcho_cli.commands.scope.get_client",
            return_value=(client, MagicMock(workspace_id="ws1")),
        ):
            result = runner.invoke(
                app,
                [
                    "scope",
                    "create",
                    "therapy",
                    "-w",
                    "ws1",
                    "--metadata",
                    '{"team": "care"}',
                    "--sessions",
                    "s1,s2",
                    "--sessions",
                    "s3",
                ],
            )
        assert result.exit_code == 0, result.stderr
        assert json.loads(result.stdout) == {
            "id": "therapy",
            "metadata": {"team": "care"},
            "created_at": "2026-01-01T00:00:00Z",
            "added_sessions": ["s1", "s2", "s3"],
        }
        client.scope.assert_called_once_with("therapy", metadata={"team": "care"})
        scope.add_sessions.assert_called_once_with(["s1", "s2", "s3"])

    def test_scope_inspect_unknown_name_fails_closed(self, cfg, runner):
        """inspect never calls the get-or-create `client.scope()`; a miss is SCOPE_NOT_FOUND, exit 1."""
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )
        client = MagicMock()
        client.scopes.return_value = [MagicMock(id="work")]
        with patch(
            "honcho_cli.commands.scope.get_client",
            return_value=(client, MagicMock(workspace_id="ws1")),
        ):
            result = runner.invoke(app, ["scope", "inspect", "therapy", "-w", "ws1"])
        assert result.exit_code == 1
        err = json.loads(result.stderr)["error"]
        assert err["code"] == "SCOPE_NOT_FOUND"
        assert "honcho scope create therapy" in err["message"]
        client.scope.assert_not_called()


# --------------------------------------------------------------------------- #
# Peers linked into another peer (auto workspaces)


class TestPeerMergedInto:
    @staticmethod
    def _peers() -> list[PeerResponse]:
        created = "2026-01-01T00:00:00Z"
        return [
            PeerResponse.model_validate(
                {"id": "alex", "workspace_id": "ws1", "created_at": created}
            ),
            PeerResponse.model_validate(
                {
                    "id": "alexdev",
                    "workspace_id": "ws1",
                    "created_at": created,
                    "merged_into": "alex",
                }
            ),
        ]

    def _list(self, cfg, runner, peers: list[PeerResponse], *args: str):
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )
        client = MagicMock()
        client.peers.return_value = MagicMock(
            has_next_page=lambda: False, _raw_items=peers
        )
        config = MagicMock(workspace_id="ws1", session_id="")
        with patch(
            "honcho_cli.commands.peer.get_client", return_value=(client, config)
        ):
            return runner.invoke(app, ["peer", "list", "-w", "ws1", *args])

    def test_peer_list_json_shows_merged_into(self, cfg, runner):
        result = self._list(cfg, runner, self._peers(), "--json")
        assert result.exit_code == 0, result.stderr
        assert {p["id"]: p["merged_into"] for p in json.loads(result.stdout)} == {
            "alex": None,
            "alexdev": "alex",
        }

    def test_peer_list_table_shows_merged_into_only_when_a_peer_is_merged(
        self, cfg, runner
    ):
        with patch("honcho_cli.commands.peer.print_result") as printed:
            self._list(cfg, runner, self._peers())
            self._list(cfg, runner, self._peers()[:1])
        merged, plain = (c.kwargs["columns"] for c in printed.call_args_list)
        assert merged == ["id", "metadata", "merged_into", "created_at"]
        assert plain == ["id", "metadata", "created_at"]

    def test_peer_inspect_shows_merged_into(self, cfg, runner):
        cfg.write_text(
            json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
        )
        client = MagicMock()
        peer = client.peer.return_value
        peer.merged_into = "alex"
        peer.get_card.return_value = None
        peer.get_configuration.return_value = None
        peer.sessions.return_value = _fake_page([], total=0)
        peer.conclusions.list.return_value = _fake_page([], total=0)
        config = MagicMock(peer_id="alexdev", session_id="", workspace_id="ws1")
        with patch(
            "honcho_cli.commands.peer.get_client", return_value=(client, config)
        ):
            result = runner.invoke(
                app, ["peer", "inspect", "alexdev", "-w", "ws1", "--json"]
            )
        assert result.exit_code == 0, result.stderr
        assert json.loads(result.stdout)["merged_into"] == "alex"
