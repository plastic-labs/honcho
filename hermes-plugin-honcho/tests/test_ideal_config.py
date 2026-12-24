"""The fixed behaviour of the ideal plugin configuration (DEV-3258): one Honcho session per Hermes chat joined to
its scopes, every peer observing only itself, the directives and the user's card at session start, and recall
through ``honcho_chat``."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from hermes_plugin_honcho import HonchoMemoryProvider
from hermes_plugin_honcho.client import HonchoClientConfig
from hermes_plugin_honcho.session import HonchoSessionManager


@pytest.mark.parametrize(
    "existing", [False, True], ids=["new-session", "session-with-messages"]
)
def test_a_session_joins_its_scopes_once_and_every_peer_observes_only_itself(existing):
    client = MagicMock()
    sdk_session = client.session.return_value
    sdk_session.messages.return_value = SimpleNamespace(
        items=[object()] if existing else []
    )
    cfg = HonchoClientConfig(
        api_key="k", enabled=True, peer_name="user", ai_peer="hermes"
    )
    with patch("hermes_plugin_honcho.session.get_honcho_client", return_value=client):
        mgr = HonchoSessionManager(config=cfg, scopes=["project", "laptop"])
        mgr.get_or_create("chat-1")

    # Scopes only reach a session that has no messages yet; sending them again would copy its memory twice.
    scoped = [c for c in client.session.call_args_list if "scopes" in c.kwargs]
    assert scoped == (
        [] if existing else [(("chat-1",), {"scopes": ["project", "laptop"]})]
    )
    (user, user_cfg), (ai, ai_cfg) = sdk_session.add_peers.call_args[0][0]
    assert [(c.observe_me, c.observe_others) for c in (user_cfg, ai_cfg)] == [
        (True, False),
        (True, False),
    ]
    # A session that already had messages may hold older flags, so they are set explicitly.
    assert sdk_session.set_peer_configuration.call_count == (2 if existing else 0)


def _initialized(card, **init_kwargs):
    cfg = HonchoClientConfig(api_key="k", enabled=True, peer_name="user")
    manager = MagicMock()
    manager.get_peer_card.return_value = card
    manager.dialectic_query.return_value = ""
    provider = HonchoMemoryProvider()
    with (
        patch(
            "hermes_plugin_honcho.client.HonchoClientConfig.from_global_config",
            return_value=cfg,
        ),
        patch(
            "hermes_plugin_honcho.client.get_honcho_client", return_value=MagicMock()
        ),
        patch(
            "hermes_plugin_honcho.session.HonchoSessionManager", return_value=manager
        ) as manager_cls,
        patch(
            "hermes_plugin_honcho.client.session_scopes",
            return_value=["project", "laptop"],
        ),
        patch(
            "hermes_plugin_honcho.session_scopes", return_value=["project", "laptop"]
        ),
    ):
        provider.initialize(session_id="20260412_171002_69bb38", **init_kwargs)
        provider._init_thread.join(timeout=5)
    if provider._prefetch_thread:
        provider._prefetch_thread.join(timeout=5)
    return provider, manager, manager_cls


def test_session_start_injects_the_directives_and_the_users_card():
    provider, manager, manager_cls = _initialized(
        ["Name: user", "Prefers short answers"]
    )

    block = provider.system_prompt_block()

    assert manager_cls.call_args.kwargs["scopes"] == ["project", "laptop"]
    assert "call `honcho_chat`" in block and "`project`, `laptop`" in block
    assert "adds a note about the user" in block
    assert block.endswith("User profile: Name: user; Prefers short answers")
    manager.get_peer_card.assert_called_once_with(provider._session_key)


def test_honcho_chat_asks_about_the_user_or_the_workspace():
    provider, manager, _ = _initialized([])
    manager.dialectic_query.return_value = "user answer"
    manager.workspace_chat.return_value = "workspace answer"

    user = json.loads(
        provider.handle_tool_call(
            "honcho_chat", {"query": "what do I prefer?", "scope": "project"}
        )
    )
    workspace = json.loads(
        provider.handle_tool_call(
            "honcho_chat", {"query": "who works here?", "workspace": True}
        )
    )

    assert (user["result"], workspace["result"]) == ("user answer", "workspace answer")
    _, kwargs = manager.dialectic_query.call_args
    assert (kwargs["peer"], kwargs["reasoning_level"], kwargs["scope"]) == (
        "user",
        "medium",
        "project",
    )
    manager.workspace_chat.assert_called_once_with(
        "who works here?", reasoning_level="medium", scope=None
    )


@pytest.mark.parametrize(
    "switch, gateway_key, same_session",
    [
        ({"reset": True, "reason": "new"}, None, False),
        ({"reason": "resume"}, None, False),
        ({"reason": "compression"}, None, True),
        ({"reset": True, "reason": "new"}, "agent:main:telegram:dm:42", False),
    ],
    ids=["/new", "/resume", "compression", "gateway-/new"],
)
def test_a_new_chat_gets_its_own_session(switch, gateway_key, same_session):
    """A Hermes chat is one Honcho session: /new, /resume and /branch open another, in a chat the gateway routes
    too, and compression continues it."""
    provider, _, _ = _initialized(
        [], **({"gateway_session_key": gateway_key} if gateway_key else {})
    )
    before = provider._session_key

    provider.on_session_switch(
        "20260412_180000_aaaaaa", parent_session_id="20260412_171002_69bb38", **switch
    )

    assert (provider._session_key == before) is same_session
    if not same_session:
        assert (
            provider._session_key == "20260412_180000_aaaaaa"
            and provider._last_dialectic_turn == -999
        )


def test_new_during_session_init_keeps_the_new_chats_session():
    """/new while the background init is still running: the init must not put the old chat's key back, or the new
    chat's messages would land in the previous session."""
    import threading

    cfg = HonchoClientConfig(api_key="k", enabled=True, peer_name="user")
    release, manager = threading.Event(), MagicMock()
    manager.get_peer_card.return_value, manager.dialectic_query.return_value = [], ""

    def slow_manager(**_):
        release.wait(5)
        return manager

    provider = HonchoMemoryProvider()
    with (
        patch(
            "hermes_plugin_honcho.client.HonchoClientConfig.from_global_config",
            return_value=cfg,
        ),
        patch(
            "hermes_plugin_honcho.client.get_honcho_client", return_value=MagicMock()
        ),
        patch(
            "hermes_plugin_honcho.session.HonchoSessionManager",
            side_effect=slow_manager,
        ),
        patch("hermes_plugin_honcho.session_scopes", return_value=[]),
    ):
        provider.initialize(session_id="20260412_171002_69bb38")
        provider.on_session_switch("20260412_180000_aaaaaa", reset=True, reason="new")
        release.set()
        provider._init_thread.join(timeout=5)

    assert provider._session_key == "20260412_180000_aaaaaa"
    manager.get_or_create.assert_called_once_with("20260412_180000_aaaaaa")


def test_auto_recall_off_leaves_honcho_to_its_tools():
    cfg = HonchoClientConfig(
        api_key="k", enabled=True, peer_name="user", auto_recall=False
    )
    manager = MagicMock()
    manager.get_peer_card.return_value = ["Name: user"]
    provider = HonchoMemoryProvider()
    with (
        patch(
            "hermes_plugin_honcho.client.HonchoClientConfig.from_global_config",
            return_value=cfg,
        ),
        patch(
            "hermes_plugin_honcho.client.get_honcho_client", return_value=MagicMock()
        ),
        patch(
            "hermes_plugin_honcho.session.HonchoSessionManager", return_value=manager
        ),
        patch("hermes_plugin_honcho.session_scopes", return_value=[]),
    ):
        provider.initialize(session_id="20260412_171002_69bb38")
        provider._init_thread.join(timeout=5)

    provider.on_turn_start(1, "what should I work on today?")
    injected = provider.prefetch("what should I work on today?")
    provider.queue_prefetch("what should I work on today?")

    assert injected == "" and manager.dialectic_query.call_count == 0
    block = provider.system_prompt_block()
    assert "adds a note about the user" not in block and block.endswith(
        "User profile: Name: user"
    )


def test_running_out_of_credits_is_told_while_it_lasts_and_tools_say_why(monkeypatch):
    """Honcho answers 402 when the account is out of credits. Recall and saves fail silently otherwise, so every
    turn tells the model (to tell the user, once) and a tool call names the cause instead of an empty answer."""
    from honcho.http.exceptions import APIError

    client = MagicMock()
    client.session.return_value.messages.return_value = SimpleNamespace(items=[])
    client.peer.return_value.chat.side_effect = APIError("Payment Required", status=402)
    cfg = HonchoClientConfig(
        api_key="k", enabled=True, peer_name="user", ai_peer="hermes"
    )
    # For the whole test: the manager drops the peers it cached on a client it no longer gets back.
    monkeypatch.setattr(
        "hermes_plugin_honcho.session.get_honcho_client", lambda *a, **k: client
    )
    manager = HonchoSessionManager(config=cfg)
    manager.get_or_create("chat-1")
    provider = HonchoMemoryProvider()
    provider._config, provider._manager, provider._session_key = cfg, manager, "chat-1"
    provider._session_initialized = True

    tool = json.loads(
        provider.handle_tool_call("honcho_chat", {"query": "what do I prefer?"})
    )
    manager._authed_call(
        "peer setup", lambda: None
    )  # unbilled calls still succeed; they prove nothing about credits
    first, second = (
        provider.prefetch("next question here"),
        provider.prefetch("and another one"),
    )

    assert "out of credits" in tool["error"]
    assert "out of credits (HTTP 402)" in first and "app.honcho.dev" in first
    assert second == first and "If you have not already told the user" in first

    # On the CLI Hermes prints a warning line itself: once when memory pauses, and a status line when it resumes.
    warnings, statuses = [], []
    provider._warning_callback, provider._status_callback = (
        warnings.append,
        statuses.append,
    )
    provider.on_turn_start(5, "next")
    provider.on_turn_start(6, "next")
    client.peer.return_value.chat.side_effect = None
    client.peer.return_value.chat.return_value = "answer"
    manager.dialectic_query("chat-1", "q")
    provider.on_turn_start(7, "next")
    assert (
        len(warnings) == 1
        and "out of credits" in warnings[0]
        and "app.honcho.dev" in warnings[0]
    )
    assert statuses == ["Honcho memory resumed: saving and recall are back on."]


def test_memory_files_go_to_honcho_once_per_profile(tmp_path):
    """Every chat is a new, empty session, so "upload when the session is empty" would send MEMORY.md and USER.md
    with every chat. They go the first time Honcho runs in a profile, as its owner, and the host block records it.
    A session that isn't the owner's uploads nothing and leaves the next one to try."""
    from hermes_plugin_honcho.client import HonchoClientConfig as Cfg

    (tmp_path / "memories").mkdir()
    (tmp_path / "memories" / "USER.md").write_text("Prefers short answers.")
    path = tmp_path / "honcho.json"
    path.write_text(
        json.dumps(
            {
                "hosts": {
                    "hermes": {"apiKey": "k", "peerName": "user", "schemaVersion": 2}
                }
            }
        )
    )

    def start(owner_upload_result):
        cfg = Cfg.from_global_config(host="hermes", config_path=path)
        cfg.hermes_home = tmp_path
        manager = MagicMock()
        manager.get_peer_card.return_value, manager.dialectic_query.return_value = (
            [],
            "",
        )
        manager.migrate_memory_files.return_value = owner_upload_result
        provider = HonchoMemoryProvider()
        with (
            patch(
                "hermes_plugin_honcho.client.HonchoClientConfig.from_global_config",
                return_value=cfg,
            ),
            patch(
                "hermes_plugin_honcho.client.get_honcho_client",
                return_value=MagicMock(),
            ),
            patch(
                "hermes_plugin_honcho.session.HonchoSessionManager",
                return_value=manager,
            ),
            patch("hermes_plugin_honcho.session_scopes", return_value=[]),
        ):
            provider.initialize(session_id="20260412_171002_69bb38")
            provider._init_thread.join(timeout=5)
        return manager.migrate_memory_files.call_count

    assert (
        start(owner_upload_result=False) == 1
    )  # a gateway user's session: nothing recorded
    assert "memoryFilesUploaded" not in json.loads(path.read_text())["hosts"]["hermes"]
    assert start(owner_upload_result=True) == 1  # the owner's first session uploads
    assert json.loads(path.read_text())["hosts"]["hermes"]["memoryFilesUploaded"]
    assert start(owner_upload_result=True) == 0  # every later chat: never again
