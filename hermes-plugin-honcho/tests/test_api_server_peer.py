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

    assert _user_peer_name(provider, manager_cls) == "api:alice"


@pytest.mark.parametrize(
    "author_id", ["uid:1000", "7654321"], ids=["owner-id", "alias-key"]
)
def test_an_author_id_cannot_claim_the_owners_peer(author_id, monkeypatch):
    """The author id is the API caller's word. Filed as api:<id>, it can't match the machine owner's id or a
    userPeerAliases key, which both resolve to the owner."""
    from hermes_plugin_honcho import session_peers
    from hermes_plugin_honcho.session import HonchoSessionManager

    monkeypatch.setattr(session_peers, "machine_owner_id", lambda: "uid:1000")
    cfg = HonchoClientConfig(
        api_key="k",
        enabled=True,
        peer_name="owner",
        user_peer_aliases={"7654321": "owner"},
    )
    mgr = HonchoSessionManager(
        honcho=MagicMock(), config=cfg, runtime_user_peer_name=f"api:{author_id}"
    )

    assert mgr._resolve_user_peer_id("api-session-1") not in {"owner", "7654321"}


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
    assert _user_peer_name(provider, manager_cls) == "api:alice"

    provider.on_turn_start(2, "and this is bob", author_id="bob")

    manager_cls.assert_called_once()


def test_other_platforms_start_at_initialize(started):
    provider, manager_cls = started("telegram")

    assert _user_peer_name(provider, manager_cls) == "api"


@pytest.mark.parametrize(
    "author_id",
    ["uid:1000", "7654321", "alice"],
    ids=["owner-id", "alias-key", "plain"],
)
def test_sync_turn_files_an_api_caller_under_the_same_id_as_the_session(
    author_id, monkeypatch
):
    """The write path must agree with the session's user (api:<id>): the raw id would hit the alias or owner
    lookup in resolve_author_peer_id and save the caller's messages under the owner's peer."""
    from hermes_plugin_honcho import session_peers
    from hermes_plugin_honcho.session import HonchoSessionManager

    monkeypatch.setattr(session_peers, "machine_owner_id", lambda: "uid:1000")
    cfg = HonchoClientConfig(
        api_key="k",
        enabled=True,
        peer_name="owner",
        user_peer_aliases={"7654321": "owner"},
    )
    mgr = HonchoSessionManager(
        honcho=MagicMock(), config=cfg, runtime_user_peer_name=f"api:{author_id}"
    )
    written = []
    session = MagicMock()
    session.add_message.side_effect = (
        lambda role, text, author_peer_id=None, no_observe=False: written.append(
            (role, author_peer_id, no_observe)
        )
    )
    monkeypatch.setattr(mgr, "get_or_create", lambda *a, **k: session)
    monkeypatch.setattr(mgr, "save", lambda s: None)

    provider = HonchoMemoryProvider()
    provider._config = cfg
    provider._manager = mgr
    provider._session_key = "api-session-1"
    provider._session_initialized = True
    provider._api_server = True

    provider.sync_turn(
        "hello there", "hi", turn_author={"id": author_id, "name": "Mallory"}
    )
    provider._sync_thread.join(timeout=5)

    # The caller is the session's own user: no per-message author, so never the owner's peer.
    assert written == [("user", None, False), ("assistant", None, False)]
    assert mgr._resolve_user_peer_id("api-session-1") not in {"owner", "7654321"}
