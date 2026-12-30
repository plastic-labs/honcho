"""``machineTurns: agent-only`` keeps an automated run's prompt out of the human's memory (#1346)."""

import json
from types import SimpleNamespace

import pytest
from gateway import session_finite
from hermes_plugin_honcho import HonchoMemoryProvider
from hermes_plugin_honcho.client import HonchoClientConfig
from hermes_plugin_honcho.config_schema import CONFIG_SCHEMA

REPLY = ("assistant", "assistant reply")
PROMPT = ("user", "check the build")


def _config(tmp_path, **block) -> HonchoClientConfig:
    path = tmp_path / "honcho.json"
    path.write_text(json.dumps({"hosts": {"hermes": {"apiKey": "k", **block}}}))
    return HonchoClientConfig.from_global_config(config_path=path)


def _saved(tmp_path, platform="cli", author=None, **block) -> list[tuple[str, str]]:
    """What one turn stores."""
    provider = HonchoMemoryProvider()
    provider._config = _config(tmp_path, **block)
    provider._platform = platform
    messages = _store_into(provider)
    provider.sync_turn(PROMPT[1], REPLY[1], turn_author=author)
    provider._sync_thread.join(timeout=5)
    return messages


def _store_into(provider: HonchoMemoryProvider) -> list[tuple[str, str]]:
    """Give ``provider`` a ready session; the returned list collects what it writes."""
    messages: list[tuple[str, str]] = []
    provider._session_key = "chat"
    provider._session_initialized = True
    provider._manager = SimpleNamespace(
        get_or_create=lambda key, **kw: SimpleNamespace(
            add_message=lambda role, text, **kw: messages.append((role, text))
        ),
        resolve_author_peer_id=lambda *a, **kw: "coder" if kw.get("is_bot") else None,
        assistant_peer_id=lambda: "hermes",
        save=lambda session: None,
    )
    return messages


@pytest.fixture
def one_shot():
    """The mark Hermes' gateway puts on a ``chat -q`` turn."""
    token = session_finite._finite_turn.set(True)
    yield
    session_finite._finite_turn.reset(token)


def test_a_one_shot_run_keeps_only_the_reply(tmp_path, one_shot):
    assert _saved(tmp_path, machineTurns="agent-only") == [REPLY]


def test_a_one_shot_run_outside_the_gateway_keeps_only_the_reply(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_SINGLE_QUERY_SESSION", "1")
    assert _saved(tmp_path, machineTurns="agent-only") == [REPLY]


def test_a_chat_a_person_is_typing_in_is_unchanged(tmp_path):
    """``chat -q`` in a terminal opens an interactive chat, which Hermes doesn't mark as one-shot."""
    assert _saved(tmp_path, machineTurns="agent-only") == [PROMPT, REPLY]


@pytest.mark.parametrize("value", [{}, {"machineTurns": "full"}, {"machineTurns": "x"}])
def test_the_default_saves_the_whole_turn(tmp_path, one_shot, value):
    assert _saved(tmp_path, **value) == [PROMPT, REPLY]


@pytest.mark.parametrize("platform", ["webhook", "msgraph_webhook", "cron"])
def test_webhook_and_cron_turns_keep_only_the_reply(tmp_path, platform):
    assert _saved(tmp_path, platform, machineTurns="agent-only") == [REPLY]


def test_a_kanban_turn_keeps_only_the_reply_even_from_its_dispatcher(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("hermes_cli.plugin_session.session_source", lambda: "kanban")
    dispatcher = {"id": "kanban:dispatcher", "name": "kanban", "is_bot": True}
    assert _saved(tmp_path, author=dispatcher, machineTurns="agent-only") == [REPLY]


def test_another_bots_one_shot_message_stays_under_that_bot(tmp_path, one_shot):
    bot = {"id": "bot:coder", "name": "coder", "is_bot": True}
    assert _saved(tmp_path, author=bot, machineTurns="agent-only") == [PROMPT, REPLY]


@pytest.mark.parametrize(
    "context",
    [
        {"platform": "cron", "agent_context": "cron"},
        {"platform": "telegram", "agent_context": "cron"},
        {"platform": "cron", "agent_context": "primary"},
    ],
)
@pytest.mark.parametrize("value, active", [("agent-only", True), ("full", False)])
def test_cron_runs_join_honcho_only_when_opted_in(
    tmp_path, monkeypatch, value, active, context
):
    config = _config(tmp_path, machineTurns=value)
    monkeypatch.setattr(
        HonchoClientConfig, "from_global_config", lambda *a, **k: config
    )
    started = []
    monkeypatch.setattr(
        HonchoMemoryProvider,
        "_start_session_init_background",
        lambda self, **kw: started.append(1),
    )
    provider = HonchoMemoryProvider()
    provider.initialize("cron_1", **context)

    assert bool(started) is active
    assert provider._writes_enabled() is active
    assert provider._auto_recall() is False

    messages = _store_into(provider)
    provider.sync_turn(PROMPT[1], REPLY[1])
    if active:
        provider._sync_thread.join(timeout=5)
    assert messages == ([REPLY] if active else [])


def test_the_panel_offers_both_values():
    field = next(f for f in CONFIG_SCHEMA.fields if f.key == "machineTurns")
    assert field.allowed_values() == {"full", "agent-only"}
    assert field.default == "full"
