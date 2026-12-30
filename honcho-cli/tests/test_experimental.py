"""The CLI and the server's experimental features: `doctor` lists the ones
that are on, and a feature that is off is a FEATURE_DISABLED error."""

from __future__ import annotations

import json
import os
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import typer
from honcho import APIError, NotFoundError
from honcho.api_types import ExperimentalFeature
from honcho_cli.commands.workspace import _handle_error
from honcho_cli.main import app
from honcho_cli.output import set_json_mode
from typer.testing import CliRunner


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    """An isolated config file and no HONCHO_* environment."""
    f = tmp_path / "config.json"
    monkeypatch.setattr("honcho_cli.config.CONFIG_DIR", tmp_path)
    monkeypatch.setattr("honcho_cli.config.CONFIG_FILE", f)
    monkeypatch.setattr("honcho_cli.commands.setup.CONFIG_FILE", f)
    for k in [k for k in os.environ if k.startswith("HONCHO_")]:
        monkeypatch.delenv(k)
    return f


@pytest.fixture
def runner():
    return CliRunner()


def _doctor(cfg, runner, client: MagicMock) -> dict[str, Any]:
    cfg.write_text(
        json.dumps({"apiKey": "k", "environmentUrl": "http://localhost:8000"})
    )
    with (
        patch("honcho_cli.commands.setup._test_connection", return_value=(True, "OK")),
        patch("honcho_cli.commands.setup.Honcho", return_value=client),
    ):
        result = runner.invoke(app, ["doctor", "--json"])
    assert result.exit_code == 0, result.stderr
    checks = json.loads(result.stdout)["checks"]
    return {c["check"]: c for c in checks}


def test_doctor_lists_the_features_that_are_on(cfg, runner):
    client = MagicMock()
    client.experimental_features.return_value = [
        ExperimentalFeature(name="auto_workspaces", description="d", enabled=True),
        ExperimentalFeature(name="later_one", description="d", enabled=False),
    ]

    check = _doctor(cfg, runner, client)["Experimental features"]

    assert check == {
        "check": "Experimental features",
        "ok": True,
        "detail": "auto_workspaces on",
    }


def test_doctor_says_none_are_on(cfg, runner):
    client = MagicMock()
    client.experimental_features.return_value = [
        ExperimentalFeature(name="auto_workspaces", description="d", enabled=False),
    ]

    assert _doctor(cfg, runner, client)["Experimental features"]["detail"] == "none on"


def test_doctor_passes_on_a_server_without_the_listing(cfg, runner):
    client = MagicMock()
    client.experimental_features.side_effect = NotFoundError()

    check = _doctor(cfg, runner, client)["Experimental features"]

    assert check["ok"] is True
    assert check["detail"] == "not reported by this server"


def test_doctor_passes_with_an_sdk_too_old_for_the_listing(cfg, runner):
    client = MagicMock(spec=[])  # an installed honcho-ai without experimental_features

    check = _doctor(cfg, runner, client)["Experimental features"]

    assert check["ok"] is True
    assert (
        check["detail"]
        == "not readable with this honcho-ai SDK version; upgrade it to see them"
    )


def test_a_feature_that_is_off_is_feature_disabled(capsys: pytest.CaptureFixture[str]):
    message = (
        "Auto workspaces are off on this server. They're experimental: a self-hosted"
        " server turns them on with EXPERIMENTAL_AUTO_WORKSPACES_ENABLED=true."
    )
    set_json_mode(True)
    try:
        with pytest.raises(typer.Exit) as exited:
            _handle_error(APIError(message, status=405), "workspace", "ws1")
    finally:
        set_json_mode(False)

    assert exited.value.exit_code == 1
    error = json.loads(capsys.readouterr().err)["error"]
    assert error["code"] == "FEATURE_DISABLED"
    assert "EXPERIMENTAL_AUTO_WORKSPACES_ENABLED=true" in error["message"]
