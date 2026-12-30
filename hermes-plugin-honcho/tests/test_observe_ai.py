"""``observeAi``: whether Honcho models the agent's own peer (#1707). Every peer joins a session observing
only itself; with ``observeAi: false`` the agent's peer joins unobserved. On the server a session-level flag
overrides the peer's own, so the join is the only place it can be turned off."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from hermes_constants import get_hermes_home
from hermes_plugin_honcho.client import HonchoClientConfig
from hermes_plugin_honcho.host_config import migrate_host
from hermes_plugin_honcho.session import HonchoSessionManager


def _config(**block) -> HonchoClientConfig:
    path = get_hermes_home() / "honcho.json"
    path.write_text(
        json.dumps(
            {
                "hosts": {
                    "hermes": {
                        "apiKey": "k",
                        "peerName": "user",
                        "aiPeer": "hermes",
                        "schemaVersion": 2,
                        **block,
                    }
                }
            }
        )
    )
    return HonchoClientConfig.from_global_config(host="hermes", config_path=path)


def _joins(cfg, *, existing):
    """(peer id, observe_me, observe_others) for each peer joined to a new chat's session, and for each
    peer whose flags were set explicitly (a session that already had messages)."""
    client = MagicMock()
    sdk_session = client.session.return_value
    sdk_session.messages.return_value = SimpleNamespace(
        items=[object()] if existing else []
    )
    client.peer.side_effect = lambda peer_id, **kw: SimpleNamespace(id=peer_id)
    with patch("hermes_plugin_honcho.session.get_honcho_client", return_value=client):
        HonchoSessionManager(config=cfg).get_or_create("chat-1")
    joined = [
        (peer.id, c.observe_me, c.observe_others)
        for peer, c in sdk_session.add_peers.call_args[0][0]
    ]
    configured = [
        (call.args[0].id, call.args[1].observe_me, call.args[1].observe_others)
        for call in sdk_session.set_peer_configuration.call_args_list
    ]
    return joined, configured


@pytest.mark.parametrize("existing", [False, True], ids=["new", "with-messages"])
def test_by_default_every_peer_observes_itself(existing):
    joined, configured = _joins(_config(), existing=existing)

    assert joined == [("user", True, False), ("hermes", True, False)]
    assert configured == (joined if existing else [])


@pytest.mark.parametrize("value", [False, "false", "off"])
@pytest.mark.parametrize("existing", [False, True], ids=["new", "with-messages"])
def test_observe_ai_false_joins_the_agent_unobserved(existing, value):
    cfg = _config(observeAi=value)
    assert cfg.observe_ai is False

    joined, configured = _joins(cfg, existing=existing)

    # The user is still modelled; nobody reasons about the agent's own messages.
    assert joined == [("user", True, False), ("hermes", False, False)]
    # A session created before the setting holds observe_me true for the agent: it is reset.
    assert configured == (joined if existing else [])


def test_an_explicit_1_2_0_ai_observe_me_false_carries_over():
    own = get_hermes_home() / "honcho.json"
    for old, want in (
        ({"observation": {"ai": {"observeMe": False, "observeOthers": True}}}, False),
        ({"observation": {"ai": {"observeMe": True}}}, None),
        # The mode presets don't carry over: 1.3.0 observes every peer unless told not to.
        ({"observationMode": "unified"}, None),
    ):
        own.write_text(json.dumps({"hosts": {"hermes": {"apiKey": "k", **old}}}))
        Path(f"{own}.pre-schema-2.bak").unlink(missing_ok=True)
        migrate_host(own, "hermes")
        block = json.loads(own.read_text())["hosts"]["hermes"]

        assert block.get("observeAi") is want, old
        assert "observation" not in block and "observationMode" not in block
