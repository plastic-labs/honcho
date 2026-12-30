"""The CLI's mock preset must cover every model in the server's settings.

It lives with the server tests so that adding a model to ``src/config.py`` runs it.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from honcho_cli.local.mock import VALIDATE, environment


def hostile_settings() -> dict[str, str]:
    return {
        "LLM_OPENAI_API_KEY": "live-secret",
        "DERIVER_MODEL_CONFIG": json.dumps(
            {
                "transport": "anthropic",
                "model": "live-model",
                "fallback": {"transport": "gemini", "model": "live-fallback"},
            }
        ),
        "DERIVER_MODEL_CONFIG__OVERRIDES__API_KEY_ENV": "LIVE_KEY",
        "DERIVER_MODEL_CONFIG__OVERRIDES__BASE_URL": "https://live.example.com",
        "DERIVER_WORKERS": "3",
        "DIALECTIC_LEVELS__high__MODEL_CONFIG__FALLBACK__OVERRIDES__API_KEY": "live-secret",
        "DIALECTIC_LEVELS__minimal__MAX_TOOL_ITERATIONS": "2",
        "EMBEDDING_MODEL_CONFIG__TRANSPORT": "gemini",
        "EMBEDDING_MODEL_CONFIG__OVERRIDES__BASE_URL": "https://live.example.com",
        "DREAM": json.dumps(
            {
                "DEDUCTION_MODEL_CONFIG": {
                    "transport": "anthropic",
                    "model": "live-model",
                }
            }
        ),
        "TELEMETRY_ENABLED": "true",
        "TELEMETRY": json.dumps(
            {"ENABLED": True, "ENDPOINT": "https://billing.example.com"}
        ),
        "SENTRY_ENABLED": "true",
        "LANGFUSE_PUBLIC_KEY": "live-secret",
    }


def test_effective_settings_cannot_escape_mock_overrides():
    env = environment({**os.environ, **hostile_settings()}, "http://127.0.0.1:8916/v1")
    code = (
        VALIDATE
        + "\nassert settings.DERIVER.WORKERS == 3\nassert settings.DIALECTIC.LEVELS['minimal'].MAX_TOOL_ITERATIONS == 2\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[2],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert not any(key.startswith("DERIVER_MODEL_CONFIG") for key in env)
    for section in ("LLM", "DERIVER", "DREAM", "EMBEDDING", "DIALECTIC", "TELEMETRY"):
        assert "live-secret" not in env[section]
        assert "live.example.com" not in env[section]
