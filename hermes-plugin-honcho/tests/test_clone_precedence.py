"""Clone preserves explicit defaults, and a profile's root over a default root."""

import json

import pytest
from hermes_cli import profiles
from hermes_plugin_honcho import cli
from hermes_plugin_honcho.client import HonchoClientConfig


@pytest.mark.parametrize(
    "default,expected",
    [
        ({"observationOptOutPhrases": ["default host"]}, ["default host"]),
        ({"observationOptOutPhrases": []}, []),
        ({"observationOptOutPhrases": None}, None),
        ({}, ["profile root"]),
    ],
)
def test_clone_persists_precedence_without_default_credentials(
    monkeypatch, tmp_path, default, expected
):
    default_home, profile_home = tmp_path / "default", tmp_path / "profile"
    default_home.mkdir()
    profile_home.mkdir()
    (default_home / "honcho.json").write_text(
        json.dumps(
            {
                "observationOptOutPhrases": ["default root"],
                "hosts": {"hermes": {"apiKey": "default-secret", **default}},
            }
        )
    )
    path = profile_home / "honcho.json"
    path.write_text(
        json.dumps(
            {
                "observationOptOutPhrases": ["profile root"],
                "hosts": {"hermes_other": {"apiKey": "other-secret"}},
            }
        )
    )
    monkeypatch.setattr(cli, "_get_default_hermes_home", lambda: default_home)
    monkeypatch.setattr(profiles, "get_profile_dir", lambda name: profile_home)
    monkeypatch.setattr(cli, "_ensure_peer_exists", lambda *a: False)
    assert cli.clone_honcho_for_profile("work")
    saved = json.loads(path.read_text())
    block = saved["hosts"]["hermes_work"]
    assert block["observationOptOutPhrases"] == expected
    assert (
        block["schemaVersion"] == 2 and "apiKey" not in block and "oauth" not in block
    )
    assert saved["hosts"]["hermes_other"] == {"apiKey": "other-secret"}
    assert HonchoClientConfig.from_global_config(
        host="hermes_work", config_path=path
    ).observation_opt_out_phrases == (expected or [])


@pytest.mark.parametrize("local", [["local phrase"], [], None])
@pytest.mark.parametrize("default", [[], None])
def test_clone_preserves_dotted_profile_value(monkeypatch, tmp_path, local, default):
    default_home, profile_home = tmp_path / "default", tmp_path / "profile"
    default_home.mkdir()
    profile_home.mkdir()
    (default_home / "honcho.json").write_text(
        json.dumps(
            {
                "hosts": {
                    "hermes": {
                        "apiKey": "default-secret",
                        "observationOptOutPhrases": default,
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
                "hosts": {"hermes.work": {"observationOptOutPhrases": local}},
            }
        )
    )
    monkeypatch.setattr(cli, "_get_default_hermes_home", lambda: default_home)
    monkeypatch.setattr(profiles, "get_profile_dir", lambda name: profile_home)
    monkeypatch.setattr(cli, "_ensure_peer_exists", lambda *a: False)
    assert cli.clone_honcho_for_profile("work")
    block = json.loads(path.read_text())["hosts"]["hermes_work"]
    assert block["observationOptOutPhrases"] == local
    assert "apiKey" not in block and "oauth" not in block
