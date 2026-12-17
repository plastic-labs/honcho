"""Fixtures for the end-to-end tests: a real API and deriver on the mock provider.

These tests drive a running stack over HTTP. ``scripts/run_mock_e2e.py`` starts
one and runs them with ``HONCHO_E2E_URL`` set; without it they skip, so a plain
``pytest tests/`` passes over them.
"""

import os
import uuid

import pytest
from honcho import Honcho

E2E_URL_VAR = "HONCHO_E2E_URL"


@pytest.fixture(scope="session")
def api_url() -> str:
    url = os.environ.get(E2E_URL_VAR)
    if not url:
        pytest.skip(f"{E2E_URL_VAR} is not set; run scripts/run_mock_e2e.py")
    return url


@pytest.fixture
def workspace_id() -> str:
    return f"e2e-{uuid.uuid4().hex[:10]}"


@pytest.fixture
def honcho(api_url: str, workspace_id: str) -> Honcho:
    return Honcho(base_url=api_url, workspace_id=workspace_id, max_retries=0)
