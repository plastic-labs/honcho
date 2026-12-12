"""Persisted profile precedence when enabling or cloning Honcho."""

import json
from types import SimpleNamespace

import pytest
from hermes_plugin_honcho import cli
from hermes_plugin_honcho.client import HonchoClientConfig


@pytest.mark.parametrize(
    "default,own,expected",
    [
        ({"observationOptOutPhrases": ["default"]}, {}, ["default"]),
        ({"observationOptOutPhrases": []}, {}, []),
        ({"observationOptOutPhrases": None}, {}, None),
        (
            {"observationOptOutPhrases": ["default"]},
            {"observationOptOutPhrases": []},
            [],
        ),
        (
            {"observationOptOutPhrases": ["default"]},
            {"observationOptOutPhrases": None},
            None,
        ),
        ({}, {}, ["profile root"]),
    ],
)
def test_fresh_enable_uses_explicit_host_before_root(
    monkeypatch, tmp_path, default, own, expected
):
    default_home = tmp_path / "default"
    profile_home = tmp_path / "profile"
    default_home.mkdir()
    profile_home.mkdir()
    default_path, path = default_home / "honcho.json", profile_home / "honcho.json"
    default_path.write_text(
        json.dumps(
            {
                "observationOptOutPhrases": ["default root"],
                "hosts": {"hermes": {"apiKey": "default-secret", **default}},
            }
        )
    )
    path.write_text(
        json.dumps(
            {
                "observationOptOutPhrases": ["profile root"],
                "hosts": {
                    "hermes_work": {"apiKey": "own-secret", **own},
                    "hermes_other": {"apiKey": "other-secret"},
                },
            }
        )
    )
    monkeypatch.setattr(cli, "_get_default_hermes_home", lambda: default_home)
    monkeypatch.setattr(cli, "_config_path", lambda: path)
    monkeypatch.setattr(cli, "_host_key", lambda: "hermes_work")
    monkeypatch.setattr(cli, "_ensure_peer_exists", lambda *a: False)
    cli.cmd_enable(SimpleNamespace())
    saved = json.loads(path.read_text())
    block = saved["hosts"]["hermes_work"]
    assert block["observationOptOutPhrases"] == expected
    assert block["schemaVersion"] == 2 and block["apiKey"] == "own-secret"
    assert saved["hosts"]["hermes_other"] == {"apiKey": "other-secret"}
    assert HonchoClientConfig.from_global_config(
        host="hermes_work", config_path=path
    ).observation_opt_out_phrases == (expected or [])
    assert (
        json.loads(default_path.read_text())["hosts"]["hermes"]["apiKey"]
        == "default-secret"
    )


def test_marked_profile_ignores_root_and_inherits_explicit_default(
    monkeypatch, tmp_path
):
    default_home, profile_home = tmp_path / "default", tmp_path / "profile"
    default_home.mkdir()
    profile_home.mkdir()
    (default_home / "honcho.json").write_text(
        json.dumps(
            {
                "hosts": {
                    "hermes": {
                        "schemaVersion": 2,
                        "apiKey": "default-secret",
                        "observationOptOutPhrases": None,
                    }
                }
            }
        )
    )
    path = profile_home / "honcho.json"
    path.write_text(
        json.dumps(
            {
                "observationOptOutPhrases": ["root"],
                "hosts": {"hermes_work": {"schemaVersion": 2, "apiKey": "own-secret"}},
            }
        )
    )
    monkeypatch.setattr(cli, "_get_default_hermes_home", lambda: default_home)
    monkeypatch.setattr(cli, "_config_path", lambda: path)
    monkeypatch.setattr(cli, "_host_key", lambda: "hermes_work")
    monkeypatch.setattr(cli, "_ensure_peer_exists", lambda *a: False)
    cli.cmd_enable(SimpleNamespace())
    block = json.loads(path.read_text())["hosts"]["hermes_work"]
    assert (
        "observationOptOutPhrases" in block
        and block["observationOptOutPhrases"] is None
    )
    assert block["apiKey"] == "own-secret"
