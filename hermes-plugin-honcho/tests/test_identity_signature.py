"""``HonchoMemoryProvider.identity_signature()``: the identity-mapping values the gateway folds
into its agent-cache key, read from honcho.json without touching the network."""

import json
import os

import pytest
from hermes_plugin_honcho import HonchoMemoryProvider


@pytest.fixture
def honcho_json(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    path = tmp_path / "honcho.json"

    def _write(**values):
        path.write_text(json.dumps({"apiKey": "k", **values}))
        return path

    return _write


def test_signature_uses_neutral_keys(honcho_json):
    honcho_json(
        workspace="team",
        peerName="eri",
        aiPeer="hermes",
        pinUserPeer=True,
        runtimePeerPrefix="tg_",
        userPeerAliases={"222": "bob", "111": "alice"},
        a2aSessions=False,
    )

    sig = HonchoMemoryProvider().identity_signature()

    assert sig == {
        "workspace": "team",
        "user_identity": "eri",
        "agent_identity": "hermes",
        "pin_user_identity": True,
        "runtime_identity_prefix": "tg_",
        "user_identity_aliases": [("111", "alice"), ("222", "bob")],
        "a2a_sessions": False,
    }
    assert not any(k.startswith("honcho") for k in sig)


def test_signature_tracks_edits_to_the_file(honcho_json):
    provider = HonchoMemoryProvider()
    honcho_json(peerName="eri", pinUserPeer=True)
    assert provider.identity_signature()["pin_user_identity"] is True

    honcho_json(peerName="eri", pinUserPeer=False)
    assert provider.identity_signature()["pin_user_identity"] is False


def test_signature_tracks_a_same_size_edit_that_keeps_the_mtime(honcho_json):
    """A peer renamed to one of the same length, written within the filesystem's timestamp
    granularity (or on a mount that keeps mtimes), leaves size and mtime unchanged (#1600)."""
    provider = HonchoMemoryProvider()
    path = honcho_json(peerName="alice")
    before = path.stat()
    assert provider.identity_signature()["user_identity"] == "alice"

    honcho_json(peerName="bobby")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = path.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)

    assert provider.identity_signature()["user_identity"] == "bobby"


def test_signature_never_touches_the_network(honcho_json, network_attempts):
    honcho_json(peerName="eri")
    HonchoMemoryProvider().identity_signature()
    assert network_attempts == []
