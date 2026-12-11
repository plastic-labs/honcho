"""API-server sessions (#1627): Hermes opens every one as user "api", so every caller of /v1/runs and
/v1/chat/completions would share one user peer and one memory. The first turn's author decides instead."""

import contextlib
from unittest.mock import MagicMock, patch

import pytest
from hermes_plugin_honcho import HonchoMemoryProvider
from hermes_plugin_honcho.client import HonchoClientConfig


@pytest.fixture
def started():
    """initialize() a provider with a fake manager class; yields (provider, manager_cls)."""
    cfg = HonchoClientConfig(api_key="k", enabled=True)  # no peerName, not pinned
    manager = MagicMock()
    manager.get_peer_card.return_value = []
    manager.dialectic_query.return_value = ""
    with contextlib.ExitStack() as stack:
        for target, value in (
            ("hermes_plugin_honcho.client.HonchoClientConfig.from_global_config", cfg),
            ("hermes_plugin_honcho.client.get_honcho_client", MagicMock()),
            ("hermes_plugin_honcho.client.session_scopes", []),
            ("hermes_plugin_honcho.session_scopes", []),
        ):
            stack.enter_context(patch(target, return_value=value))
        manager_cls = stack.enter_context(
            patch(
                "hermes_plugin_honcho.session.HonchoSessionManager",
                return_value=manager,
            )
        )
        provider = HonchoMemoryProvider()

        def _start(platform):
            provider.initialize(
                session_id="api-session-1", platform=platform, user_id="api"
            )
            return provider, manager_cls

        yield _start
        for thread in (provider._init_thread, provider._prefetch_thread):
            if thread is not None:
                thread.join(timeout=5)


def _user_peer_name(provider, manager_cls):
    provider._init_thread.join(timeout=5)
    manager_cls.assert_called_once()
    return manager_cls.call_args.kwargs["runtime_user_peer_name"]


def test_init_waits_for_the_first_turn(started):
    provider, manager_cls = started("api_server")

    assert provider._init_thread is None
    manager_cls.assert_not_called()
    # A tool call before the first turn does not open the session under "api" either.
    assert provider._ensure_session() is False
    manager_cls.assert_not_called()


def test_a_human_author_becomes_the_sessions_user(started):
    provider, manager_cls = started("api_server")

    provider.on_turn_start(
        1, "remember that I prefer tea", author_id="alice", author_name="Alice"
    )

    assert _user_peer_name(provider, manager_cls) == "alice"


@pytest.mark.parametrize(
    "author",
    [{}, {"author_id": "bot:scheduler", "author_is_bot": True}],
    ids=["no-author", "bot-author"],
)
def test_without_a_human_author_the_session_keeps_the_api_user(started, author):
    """A single-user /v1/chat/completions setup names no author; it keeps its memory as before."""
    provider, manager_cls = started("api_server")

    provider.on_turn_start(1, "hello there", **author)

    assert _user_peer_name(provider, manager_cls) == "api"


def test_only_the_first_turn_decides(started):
    provider, manager_cls = started("api_server")
    provider.on_turn_start(1, "hi, it's alice", author_id="alice")
    assert _user_peer_name(provider, manager_cls) == "alice"

    provider.on_turn_start(2, "and this is bob", author_id="bob")

    manager_cls.assert_called_once()


def test_other_platforms_start_at_initialize(started):
    provider, manager_cls = started("telegram")

    assert _user_peer_name(provider, manager_cls) == "api"
