"""Mock presets must override nested credentials and remain portable to Compose."""

from __future__ import annotations

import json

from honcho_cli.local.docker import stack_containers_up
from honcho_cli.local.env import read_env_file, render_stack
from honcho_cli.local.profile import LocalProfile


def test_compose_mock_preserves_live_credentials(tmp_path, monkeypatch):
    monkeypatch.setattr("honcho_cli.config.CONFIG_DIR", tmp_path)
    profile = LocalProfile("mock-test", providers="mock")
    profile.dir().mkdir(parents=True)
    profile.config_file().write_text(
        '[deriver]\nworkers = 4\n[deriver.model_config]\ntransport = "anthropic"\nmodel = "live-model"\n'
    )
    render_stack(
        profile,
        extra={"LLM_OPENAI_API_KEY": "live-secret", "DERIVER_WORKERS": "3"},
    )
    live = profile.env_file().read_text()
    assert "live-secret" in live
    mock = read_env_file(profile.dir() / ".mock.env")
    assert "live-secret" not in mock["LLM"]
    assert json.loads(mock["DERIVER"])["WORKERS"] == 3
    compose = profile.compose_file().read_text()
    assert "mock-provider:" in compose
    assert "condition: service_completed_successfully" in compose
    assert "path: .mock.env" in compose
    assert "path: .env" not in compose
    # Returning to live mode removes the services and uses the original env.
    render_stack(profile.overlay(providers="live"))
    assert "mock-provider:" not in profile.compose_file().read_text()
    assert "path: .env" in profile.compose_file().read_text()
    assert "live-secret" in profile.env_file().read_text()


def test_mock_config_exit_does_not_mask_api_failure():
    rows = [
        {"Service": name, "State": "running"}
        for name in ("api", "deriver", "database", "redis", "mock-provider")
    ]
    rows.append({"Service": "mock-config", "State": "exited"})
    assert stack_containers_up(rows, mock=True)
    rows[0]["State"] = "exited"
    assert not stack_containers_up(rows, mock=True)
    assert not stack_containers_up(rows[:4], mock=True)
