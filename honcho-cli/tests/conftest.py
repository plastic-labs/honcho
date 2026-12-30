"""Shared test fixtures."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from honcho_cli import common
from honcho_cli.lookup import existing_workspace
from honcho_cli.output import set_json_mode


@pytest.fixture(autouse=True)
def _reset_cli_globals():
    """Reset process-global CLI state between tests.

    ``_global_overrides`` (set by ``-w``/``-p``/``-s`` flags) and the JSON-mode
    flag are module globals that leak across tests otherwise — a workspace set
    by one test would silently satisfy the next test's workspace check.
    """
    yield
    common._global_overrides.update(workspace=None, peer=None, session=None)
    set_json_mode(False)


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "real_lookup: run the real existence lookup instead of the stub",
    )


@pytest.fixture(autouse=True)
def _stub_existence_lookups(request: pytest.FixtureRequest, monkeypatch):
    """Resolve sessions and peers through the mocked client, as before the lookups.

    Most command tests hand the CLI a ``MagicMock`` client and set
    ``client.session.return_value`` or ``client.peer.return_value``. The real
    lookups page through ``client.sessions()``/``client.peers()``, which a
    ``MagicMock`` never ends. Tests of the lookups themselves are marked
    ``real_lookup`` and talk to a real SDK client over a mock transport.
    """
    for module in ("workspace", "setup"):
        monkeypatch.setattr(
            f"honcho_cli.commands.{module}.existing_workspace",
            lambda client: (
                None if isinstance(client, MagicMock) else existing_workspace(client)
            ),
        )
    if request.node.get_closest_marker("real_lookup"):
        return
    monkeypatch.setattr(
        "honcho_cli.commands.session.existing_session",
        lambda client, sid: (client.session(sid), False),
    )
    monkeypatch.setattr(
        "honcho_cli.commands.session.existing_peer",
        lambda client, pid: (client.peer(pid), False),
    )
    monkeypatch.setattr(
        "honcho_cli.commands.peer.existing_peer",
        lambda client, pid: (client.peer(pid), False),
    )
    monkeypatch.setattr(
        "honcho_cli.commands.message.existing_session",
        lambda client, sid: (client.session(sid), False),
    )
    monkeypatch.setattr(
        "honcho_cli.commands.conclusion.existing_peer",
        lambda client, pid: (client.peer(pid), False),
    )
