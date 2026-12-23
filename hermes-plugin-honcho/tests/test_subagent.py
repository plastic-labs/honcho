"""A Hermes sub-agent gets no Honcho session.

With ``compression.checkpoint_required`` on, Hermes starts the memory provider for every sub-agent but never syncs
its turns, so each one left an empty session behind.
"""

import json
from unittest.mock import MagicMock

import pytest
from hermes_plugin_honcho import HonchoMemoryProvider


@pytest.mark.parametrize(
    "context",
    [
        {"platform": "subagent", "agent_context": "subagent"},
        {"platform": "subagent"},
        {"platform": "cli", "agent_context": "subagent"},
    ],
)
def test_a_sub_agent_makes_no_honcho_call(monkeypatch, context):
    monkeypatch.setenv("HONCHO_API_KEY", "k")
    get_client = MagicMock()
    monkeypatch.setattr("hermes_plugin_honcho.client.get_honcho_client", get_client)
    provider = HonchoMemoryProvider()

    provider.initialize("child", parent_session_id="parent", **context)
    provider.on_turn_start(1, "Summarize the repo.")
    provider.prefetch("Summarize the repo.")
    provider.sync_turn("Summarize the repo.", "Done.")
    provider.queue_prefetch("Summarize the repo.")
    reply = json.loads(provider.handle_tool_call("honcho_chat", {"query": "who?"}))
    provider.shutdown()

    get_client.assert_not_called()
    assert provider._init_thread is None
    assert provider.system_prompt_block() == ""
    assert "sub-agent" in reply["error"]


def test_the_parent_chat_still_starts_honcho(monkeypatch):
    monkeypatch.setenv("HONCHO_API_KEY", "k")
    started = []
    monkeypatch.setattr(
        HonchoMemoryProvider,
        "_start_session_init_background",
        lambda self, **kw: started.append(1),
    )
    HonchoMemoryProvider().initialize("chat", platform="cli", agent_context="primary")
    assert started == [1]
