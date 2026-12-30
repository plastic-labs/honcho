"""A throwaway Honcho stack whose every model call goes to the mock provider.

Creates a fresh database on the Postgres server named by ``DB_CONNECTION_URI``,
migrates it, and starts ``src/mock_provider`` and the Honcho API as
subprocesses, plus the deriver when asked. Leaving the ``with`` block stops
them and drops the database. No model provider or API key is needed.

Used by ``scripts/run_ts_sdk_tests.py`` (API only) and
``scripts/run_mock_e2e.py`` (API and deriver).
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values
from sqlalchemy import create_engine
from sqlalchemy.engine.url import make_url

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_URI = "postgresql+psycopg://postgres:postgres@localhost:5432/postgres"
STARTUP_TIMEOUT_SECONDS = 60
# The deriver has no endpoint to poll; it is up once it has stayed up this long.
DERIVER_SETTLE_SECONDS = 3.0


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_for(url: str, proc: subprocess.Popen[bytes], name: str) -> None:
    deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"{name} exited with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2):  # noqa: S310 - localhost only
                return
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            time.sleep(0.2)
    raise RuntimeError(f"{name} did not become ready at {url}")


def _admin_exec(base_uri: str, statement: str) -> None:
    """Run one statement against the server's maintenance database."""
    engine = create_engine(
        make_url(base_uri).set(database="postgres"), isolation_level="AUTOCOMMIT"
    )
    try:
        with engine.connect() as conn:
            conn.exec_driver_sql(statement)
    finally:
        engine.dispose()


def server_env(db_uri: str, mock_url: str) -> dict[str, str]:
    """Honcho's settings for a no-auth, no-cache stack backed by the mock provider."""
    env = {
        **os.environ,
        # src.config loads .env with override=True, which would put a developer's
        # real provider keys and base URLs back over the mock provider below.
        "PYTHON_DOTENV_DISABLED": "1",
        "DB_CONNECTION_URI": db_uri,
        "AUTH_USE_AUTH": "false",
        # The ingest tests need auto workspaces, which are off by default.
        "EXPERIMENTAL_AUTO_WORKSPACES_ENABLED": "true",
        "CACHE_ENABLED": "false",
        "SENTRY_ENABLED": "false",
        "METRICS_ENABLED": "false",
        "TELEMETRY_ENABLED": "false",
        "LANGFUSE_PUBLIC_KEY": "",
        # Only truthiness is checked; keeps a stray module 401ing, not spending.
        "LLM_OPENAI_API_KEY": "mock-provider-not-a-key",
        "LLM_OPENAI_BASE_URL": mock_url,
        "EMBEDDING_MODEL_CONFIG__TRANSPORT": "openai",
        "EMBEDDING_MODEL_CONFIG__MODEL": "mock-embedding",
        "EMBEDDING_MODEL_CONFIG__OVERRIDES__BASE_URL": mock_url,
    }
    for module in (
        "DERIVER",
        "SUMMARY",
        "ORGANIZER",
        "DREAM",
        "DREAM_DEDUCTION",
        "DREAM_INDUCTION",
    ):
        env[f"{module}_MODEL_CONFIG__TRANSPORT"] = "openai"
        env[f"{module}_MODEL_CONFIG__MODEL"] = "mock"
    for level in ("minimal", "low", "medium", "high", "max"):
        env[f"DIALECTIC_LEVELS__{level}__MODEL_CONFIG__TRANSPORT"] = "openai"
        env[f"DIALECTIC_LEVELS__{level}__MODEL_CONFIG__MODEL"] = "mock"
    return env


@dataclass
class MockStack:
    """A running stack. Set ``failed`` to keep the server log after teardown."""

    api_url: str
    log_path: Path
    processes: dict[str, subprocess.Popen[bytes]] = field(default_factory=dict)
    failed: bool = False

    def exited(self) -> dict[str, int]:
        """The processes that have stopped, with their exit codes."""
        return {
            name: code
            for name, proc in self.processes.items()
            if (code := proc.poll()) is not None
        }


def _stop(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


@contextmanager
def mock_stack(
    *, deriver: bool = False, db_prefix: str = "mock"
) -> Generator[MockStack]:
    """Start a stack on a fresh database; stop it and drop the database on exit.

    With ``deriver``, the deriver runs too, with ``DERIVER_FLUSH_ENABLED`` on so a
    small batch is derived at once rather than after the batching window.
    """
    # Same precedence as src.config, which loads .env over the environment.
    base_uri = (
        dotenv_values(PROJECT_ROOT / ".env").get("DB_CONNECTION_URI")
        or os.environ.get("DB_CONNECTION_URI")
        or DEFAULT_DB_URI
    )
    db_name = f"{db_prefix}_{time.strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:4]}"
    db_uri = (
        make_url(base_uri).set(database=db_name).render_as_string(hide_password=False)
    )
    mock_port, api_port = _free_port(), _free_port()
    mock_url = f"http://127.0.0.1:{mock_port}/v1"
    env = server_env(db_uri, mock_url)
    if deriver:
        env["DERIVER_FLUSH_ENABLED"] = "true"

    # Server output would bury the caller's report; keep it in a file for failures.
    log_fd, log_name = tempfile.mkstemp(prefix=f"honcho-{db_prefix}-", suffix=".log")
    stack = MockStack(api_url=f"http://127.0.0.1:{api_port}", log_path=Path(log_name))

    def start(name: str, args: list[str]) -> subprocess.Popen[bytes]:
        proc = subprocess.Popen(
            [sys.executable, *args],
            cwd=PROJECT_ROOT,
            env=env,
            stdout=log_fd,
            stderr=log_fd,
        )
        stack.processes[name] = proc
        return proc

    _admin_exec(base_uri, f'CREATE DATABASE "{db_name}"')
    try:
        subprocess.run(
            [sys.executable, "-m", "src.migrate"],
            cwd=PROJECT_ROOT,
            env=env,
            stdout=log_fd,
            stderr=log_fd,
            check=True,
        )
        uvicorn = ["-m", "uvicorn", "--host", "127.0.0.1", "--log-level", "warning"]
        mock = start(
            "mock provider",
            [*uvicorn, "--port", str(mock_port), "src.mock_provider.main:app"],
        )
        api = start("Honcho API", [*uvicorn, "--port", str(api_port), "src.main:app"])
        _wait_for(f"http://127.0.0.1:{mock_port}/docs", mock, "mock provider")
        _wait_for(f"{stack.api_url}/health", api, "Honcho API")
        if deriver:
            worker = start("deriver", ["-m", "src.deriver"])
            time.sleep(DERIVER_SETTLE_SECONDS)
            if worker.poll() is not None:
                raise RuntimeError(f"deriver exited with code {worker.returncode}")
        yield stack
    except BaseException:
        stack.failed = True
        raise
    finally:
        for proc in reversed(stack.processes.values()):
            _stop(proc)
        os.close(log_fd)
        _admin_exec(base_uri, f'DROP DATABASE IF EXISTS "{db_name}" WITH (FORCE)')
        if stack.failed:
            print(f"Server log kept at {stack.log_path}", file=sys.stderr)
        else:
            stack.log_path.unlink(missing_ok=True)
