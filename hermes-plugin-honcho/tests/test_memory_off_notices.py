"""The user hears when Honcho memory is off: an unreachable server, a config that can't be read, a missing SDK."""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
import types
from types import SimpleNamespace

import pytest
from hermes_plugin_honcho import HonchoMemoryProvider
from honcho.http.exceptions import ConnectionError as HonchoConnectionError


def _cfg():
    return SimpleNamespace(
        enabled=True,
        api_key="k",
        base_url="http://127.0.0.1:9",
        timeout=None,
        host="hermes",
        raw={},
        resolve_session_name=lambda **kw: "chat-1",
    )


def _provider_whose_init_fails(monkeypatch, **init_kwargs):
    """Initialized against a server that refuses the connection; on_turn_start reports it."""
    cfg = _cfg()
    outcome = {"error": HonchoConnectionError("Connection refused")}

    def session_init(self, cfg, session_id, **kwargs):
        if outcome.get("hang") is not None:
            outcome["hang"].wait(timeout=10)
        if outcome["error"] is not None:
            raise outcome["error"]
        self._manager = SimpleNamespace(honcho=None)
        self._session_initialized = True

    monkeypatch.setattr(
        "hermes_plugin_honcho.client.HonchoClientConfig.from_global_config",
        lambda: cfg,
    )
    monkeypatch.setattr(HonchoMemoryProvider, "_do_session_init", session_init)
    monkeypatch.setattr(
        HonchoMemoryProvider, "_wait_for_first_recall", lambda *a, **k: False
    )
    provider = HonchoMemoryProvider()
    provider.initialize("chat-1", **init_kwargs)
    provider._init_thread.join(timeout=5)
    return provider, outcome


def test_cli_warns_once_when_the_server_cannot_be_reached_and_says_when_it_is_back(
    monkeypatch,
):
    """A wrong port used to leave the chat silent; only `hermes honcho status` said FAILED (#1361)."""
    warnings, statuses = [], []
    provider, outcome = _provider_whose_init_fails(
        monkeypatch,
        platform="cli",
        warning_callback=warnings.append,
        status_callback=statuses.append,
    )
    provider.on_turn_start(1, "hi")
    provider.on_turn_start(2, "hi")
    assert len(warnings) == 1
    assert "could not reach Honcho at http://127.0.0.1:9" in warnings[0]
    assert "Connection refused" in warnings[0]

    outcome["error"] = None
    provider._start_session_init_background()
    provider._init_thread.join(timeout=5)
    provider.on_turn_start(3, "hi")
    assert statuses == ["Honcho memory resumed: saving and recall are back on."]


def test_a_retry_that_fails_another_way_is_not_reported_as_resumed(monkeypatch):
    """The server comes back but answers setup with an error: memory is still off."""
    warnings, statuses = [], []
    provider, outcome = _provider_whose_init_fails(
        monkeypatch,
        platform="cli",
        warning_callback=warnings.append,
        status_callback=statuses.append,
    )
    provider.on_turn_start(1, "hi")
    outcome["error"] = RuntimeError("HTTP 500")
    provider._start_session_init_background()
    provider._init_thread.join(timeout=5)
    provider.on_turn_start(2, "hi")
    assert len(warnings) == 1
    assert statuses == []


def test_a_turn_does_not_wait_on_a_retry_once_setup_has_failed(monkeypatch, caplog):
    """During an outage where requests hang, each turn would otherwise spend the whole wait on a fresh retry."""
    provider, outcome = _provider_whose_init_fails(monkeypatch, platform="cli")
    outcome["hang"] = threading.Event()
    try:
        started = time.monotonic()
        provider.sync_turn("hi", "there")
        assert time.monotonic() - started < 2
        assert provider._init_running()
        assert provider._sync_thread is None
        assert "still running" not in caplog.text
    finally:
        outcome["hang"].set()
        provider._init_thread.join(timeout=5)


def test_other_surfaces_get_a_hermes_notice(monkeypatch):
    """Off the CLI there is no warning line: Hermes v1.0.5 passes notice_callback to every surface (#1361, #1749)."""
    from agent.credits_tracker import AgentNotice

    notices = []
    provider, outcome = _provider_whose_init_fails(
        monkeypatch, platform="telegram", notice_callback=notices.append
    )
    provider.on_turn_start(1, "hi")
    outcome["error"] = None
    provider._start_session_init_background()
    provider._init_thread.join(timeout=5)
    provider.on_turn_start(2, "hi")

    assert [type(n) for n in notices] == [AgentNotice, AgentNotice]
    paused, resumed = notices
    assert (paused.level, paused.kind) == ("warn", "sticky")
    assert "could not reach Honcho" in paused.text
    assert (resumed.level, resumed.kind) == ("success", "ttl")
    assert paused.key == resumed.key == "honcho.memory"  # the second replaces the first


def test_is_available_says_why_the_config_could_not_be_read(monkeypatch, caplog):
    """It used to return False and log nothing, e.g. for a key read with no profile scope bound (#1749)."""

    def unreadable():
        raise RuntimeError("HONCHO_API_KEY read with no secret scope bound")

    monkeypatch.setattr(
        "hermes_plugin_honcho.client.HonchoClientConfig.from_global_config",
        unreadable,
    )
    provider = HonchoMemoryProvider()
    with caplog.at_level(logging.WARNING):
        assert provider.is_available() is False
    assert "no secret scope bound" in caplog.text
    assert "no secret scope bound" in provider.unavailable_reason()


def test_a_deleted_working_directory_leaves_the_machine_scope(monkeypatch):
    """resolve_agent_cwd() raises when the directory is gone; init used to abort (#1538)."""

    def deleted():
        raise FileNotFoundError(2, "No such file or directory")

    from hermes_plugin_honcho.client import session_scopes

    monkeypatch.setattr("agent.runtime_cwd.resolve_agent_cwd", deleted)
    assert HonchoMemoryProvider._resolve_scopes(platform="cli") == session_scopes(None)


def test_import_error_names_the_plugin_directory_shadowing_the_sdk(monkeypatch):
    """When the plugins directory is on sys.path, `import honcho` finds the plugin itself (#1431)."""
    from hermes_plugin_honcho import client

    shadow = types.ModuleType("honcho")
    shadow.__file__ = os.path.join(os.path.dirname(client.__file__), "__init__.py")
    monkeypatch.setitem(sys.modules, "honcho", shadow)
    with pytest.raises(ImportError) as err:
        client._build_client(_cfg())
    assert "cannot import name 'Honcho'" in str(err.value)
    assert "this plugin's own directory" in str(err.value)
