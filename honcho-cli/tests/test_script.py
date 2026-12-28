"""`honcho script`: reads run, writes and missing IDs are refused, limits hold."""

from __future__ import annotations

import json
import os

import httpx
import pytest
from honcho_cli.main import app
from honcho_cli.script import is_read
from typer.testing import CliRunner

WS = "/v3/workspaces/w"
PEER = {"id": "ana", "workspace_id": "w", "created_at": "2026-01-01T00:00:00Z"}


@pytest.fixture
def sent(tmp_path, monkeypatch) -> list[tuple[str, str]]:
    """Requests that reached the server, which knows one peer and no sessions."""
    for k in [k for k in os.environ if k.startswith("HONCHO_")]:
        monkeypatch.delenv(k)
    monkeypatch.setattr("honcho_cli.config.CONFIG_DIR", tmp_path)
    monkeypatch.setattr("honcho_cli.config.CONFIG_FILE", tmp_path / "config.json")
    monkeypatch.setenv("HONCHO_BASE_URL", "http://honcho.test")
    monkeypatch.setenv("HONCHO_API_KEY", "k")
    monkeypatch.setenv("HONCHO_WORKSPACE_ID", "w")
    monkeypatch.setenv("HONCHO_EXPERIMENTAL", "1")
    requests: list[tuple[str, str]] = []

    def answer(self, method, url, **kwargs):
        path = httpx.URL(url).path
        requests.append((method, path))
        wanted = ((kwargs.get("json") or {}).get("filters") or {}).get("id")
        items = (
            [PEER] if path.endswith("/peers/list") and wanted in (None, "ana") else []
        )
        body = {"items": items, "total": len(items), "page": 1, "size": 50, "pages": 1}
        return httpx.Response(200, json=body, request=httpx.Request(method, url))

    monkeypatch.setattr(httpx.Client, "request", answer)
    return requests


def run(source: str, *args: str):
    return CliRunner().invoke(app, ["script", *args, "-"], input=source)


def test_a_script_reads_and_creates_nothing(sent):
    result = run("print([p.id for p in honcho.peers()], honcho.peer('ana').id)")

    assert result.exit_code == 0, result.output
    assert result.stdout == "['ana'] ana\n"
    assert set(sent) == {("POST", f"{WS}/peers/list")}


@pytest.mark.parametrize("kind", ["peer", "session"])
def test_a_missing_id_is_an_error_not_created(sent, kind):
    result = run(f"honcho.{kind}('ghost')")

    assert result.exit_code == 1
    assert f"No {kind} 'ghost'" in result.stderr
    assert sent == [("POST", f"{WS}/{kind}s/list")]


@pytest.mark.parametrize(
    "write",
    [
        "honcho.set_metadata({'a': 1})",
        "honcho.delete_workspace('w')",
        "honcho.scope('s')",
        "honcho.schedule_dream('ana')",
        "honcho.peer('ana').set_card(['x'])",
        "honcho.peer('ana', metadata={'a': 1})",
        "honcho.peer('ana').conclusions.create([{'content': 'x'}])",
        "honcho.aio",
    ],
)
def test_writes_are_refused_before_they_are_sent(sent, write):
    result = run(write)

    assert result.exit_code == 1
    assert json.loads(result.stderr)["error"]["code"] == "SCRIPT_FAILED"
    assert all(path == f"{WS}/peers/list" for _, path in sent)


def test_get_or_create_routes_are_not_reads():
    for path in ("/v3/workspaces", f"{WS}/peers", f"{WS}/sessions", f"{WS}/scopes"):
        assert not is_read("POST", path)
    assert is_read("POST", f"{WS}/sessions/s/messages/list")
    assert not is_read("POST", f"{WS}/sessions/s/messages")


def test_the_call_limit_covers_parallel_calls(sent):
    result = run(
        "parallel(lambda _: list(honcho.peers()), range(9))", "--max-calls", "5"
    )

    assert result.exit_code == 1
    assert "more than 5 Honcho calls" in result.stderr
    assert len(sent) == 5


def test_long_output_is_cut_and_says_so(sent):
    result = run("print('x' * 100)", "--max-chars", "10")

    assert result.stdout.startswith("x" * 10 + "\n[91 more characters cut")


def test_output_before_a_failure_is_kept_with_the_line(sent):
    result = run("print('found')\n1 / 0")

    assert result.exit_code == 1
    assert result.stdout == "found\n"
    assert "ZeroDivisionError: division by zero (line 2)" in result.stderr


def test_it_is_off_without_the_experimental_switch(sent, monkeypatch):
    monkeypatch.delenv("HONCHO_EXPERIMENTAL")

    result = run("print(1)")

    assert result.exit_code == 1
    assert "EXPERIMENTAL" in result.stderr
    assert sent == []
