import asyncio
import contextlib
import datetime
import logging
import os
import re
import time
import uuid
from collections.abc import AsyncGenerator, Callable
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import jwt
import pytest
import pytest_asyncio
import sentry_sdk
import tiktoken
from alembic import command
from alembic.config import Config
from cashews.picklers import PicklerType
from fastapi import Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from nanoid import generate as generate_nanoid
from sqlalchemy import create_engine, text
from sqlalchemy.engine.url import URL, make_url
from sqlalchemy.exc import OperationalError, ProgrammingError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy_utils import (
    create_database,  # pyright: ignore[reportUnknownVariableType]
    database_exists,  # pyright: ignore[reportUnknownVariableType]
)

from src import models
from src.cache.client import cache
from src.config import settings
from src.db import (
    Base,
    ReadSessionLocal,
    ServiceReadSessionLocal,
    ServiceSessionLocal,
    SessionLocal,
)
from src.dependencies import get_db, get_read_db
from src.exceptions import HonchoException
from src.models import Peer, Workspace
from src.security import JWTParams, create_admin_jwt, create_jwt

# Disable Langfuse for the whole suite before importing src.main so mocked test calls
# never register the exporter against a configured Langfuse backend. Tests that
# exercise Langfuse patch settings.LANGFUSE_PUBLIC_KEY themselves.
settings.LANGFUSE_PUBLIC_KEY = None

from src.main import app  # noqa: E402

# Every tiktoken encoding src/ loads. tiktoken downloads an encoding on first use,
# and conftest runs before pytest-socket blocks non-loopback sockets, so loading
# them here keeps tests that load one lazily from failing on a cold cache (CI).
TIKTOKEN_ENCODINGS = ("cl100k_base", "o200k_base")
for _encoding_name in TIKTOKEN_ENCODINGS:
    tiktoken.get_encoding(_encoding_name)


# Create a custom handler that doesn't get closed prematurely
class TestHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord):
        self.records.append(record)


# Setup logging with our custom handler
test_handler = TestHandler()
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[test_handler],
)
logger = logging.getLogger(__name__)
logging.getLogger("sqlalchemy.engine.Engine").disabled = True

# Test database URL
# TODO use environment variable
DB_URI = (
    settings.DB.CONNECTION_URI
    or "postgresql+psycopg://postgres:postgres@localhost:5432/postgres"
)
CONNECTION_URI = make_url(DB_URI)

# Repo paths for building the test schema via the real migrations (see db_engine).
_REPO_ROOT = Path(__file__).resolve().parent.parent
_ALEMBIC_INI = _REPO_ROOT / "alembic.ini"
_MIGRATIONS_DIR = _REPO_ROOT / "migrations"


class _UntouchableEngine:
    def __getattr__(self, name: str) -> object:
        raise AssertionError(
            f"validator touched the engine ({name!r}) when it should have been a no-op"
        )


def untouchable_engine() -> AsyncEngine:
    """An engine stand-in for validators that must not reach the database.

    Any attribute access — ``connect``, ``begin``, anything — fails the test, so a
    validator that is supposed to be a no-op is proven not to open a connection.
    Typed as ``AsyncEngine`` so call sites read like the real thing; the object
    shares no structure with it, hence the cast through ``object``.
    """
    return cast(AsyncEngine, cast(object, _UntouchableEngine()))


_RUNTIME_MOCK_TEST_BLOCKLIST_PREFIXES = (
    # Benchmarks and migration tests have their own execution/runtime constraints.
    "tests/bench/",
    "tests/alembic/",
    "tests/unified/",
    "tests/live_llm/",
    # Pure llm unit tests should stay isolated from the broader app/runtime fixtures.
    "tests/llm/",
    # Settings validation only; no database or provider calls.
    "tests/test_config.py",
    "tests/test_pytest_configuration.py",
    # LLM transport tests mock providers directly and don't need database/runtime setup.
    "tests/utils/test_length_finish_reason.py",
    "tests/utils/test_clients.py",
    # Session-scope SQL shape — asserts on compiled statements, never executes one.
    "tests/crud/test_session_scope_clauses.py",
    # Pure prompt-rendering tests — string assembly only, no DB needed.
    "tests/deriver/test_prompts.py",
    "tests/utils/test_custom_instructions_prompts.py",
    # Graph rows to columns to an Arrow stream — no DB needed.
    "tests/utils/test_graph_arrow.py",
    # Pure JWT scope tests — operate on src.security directly, no DB needed.
    "tests/test_security.py",
    "tests/test_generate_jwt_script.py",
    # Own-runtime RLS test: stands up its own database, applies the cloud RLS
    # policies, and drives raw SQL under SET ROLE. It needs neither the shared
    # db_engine nor the app-runtime mocks.
    "tests/integration/test_rls_isolation.py",
    # The mock provider is a standalone ASGI app with no database or LLM of its
    # own; the runtime mocks would patch the very seams it exists to replace.
    "tests/mock_provider/",
)

_DB_FREE_TEST_PREFIXES = (
    "tests/llm/",
    "tests/live_llm/",
    "tests/test_config.py",
    "tests/test_pytest_configuration.py",
    "tests/utils/test_length_finish_reason.py",
    "tests/utils/test_clients.py",
    "tests/crud/test_session_scope_clauses.py",
    "tests/deriver/test_prompts.py",
    "tests/utils/test_custom_instructions_prompts.py",
    "tests/utils/test_graph_arrow.py",
    "tests/test_security.py",
    "tests/test_generate_jwt_script.py",
    "tests/mock_provider/",
)

_LIVE_LLM_MARKER = "live_llm"
_LIVE_LLM_SKIP_REASON = "live LLM tests are disabled; pass --live-llm to run them"

# Property tests double the suite's wall time, so the pre-push hook skips them
# and CI opts in. Their bugs stay covered by regression tests in tests/routes/.
_FUZZ_TEST_PREFIX = "tests/property/"
_FUZZ_SKIP_REASON = "property tests are disabled; pass --fuzz to run them"


def _requires_runtime_mocks(nodeid: str) -> bool:
    return not any(
        nodeid.startswith(prefix) for prefix in _RUNTIME_MOCK_TEST_BLOCKLIST_PREFIXES
    )


def _get_nodeid(request: pytest.FixtureRequest) -> str:
    node = getattr(request, "node", None)
    nodeid = getattr(node, "nodeid", "")
    return nodeid if isinstance(nodeid, str) else ""


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--live-llm",
        action="store_true",
        default=False,
        help="Run opt-in live LLM integration tests that call provider APIs.",
    )
    parser.addoption(
        "--fuzz",
        action="store_true",
        default=False,
        help="Run the property-based API fuzzers in tests/property/.",
    )


def pytest_collection_modifyitems(
    config: pytest.Config,
    items: list[pytest.Item],
) -> None:
    run_live = config.getoption("--live-llm")
    run_fuzz = config.getoption("--fuzz")
    skip_live = pytest.mark.skip(reason=_LIVE_LLM_SKIP_REASON)
    skip_fuzz = pytest.mark.skip(reason=_FUZZ_SKIP_REASON)
    for item in items:
        if _LIVE_LLM_MARKER in item.keywords:
            # The suite blocks non-loopback sockets (pytest-socket, see addopts)
            item.add_marker(pytest.mark.enable_socket if run_live else skip_live)
        if not run_fuzz and item.nodeid.startswith(_FUZZ_TEST_PREFIX):
            item.add_marker(skip_fuzz)


_RUN_ID_ENV_VAR = "HONCHO_TEST_RUN_ID"
_RUN_ID_TIME_FORMAT = "%Y%m%d%H%M%S"

# Only a database whose name carries a run-id timestamp this old is swept. Long
# enough that no live suite is ever this stale, short enough that a leak from the
# morning is gone by the afternoon.
_STALE_DB_AGE_SECONDS = 2 * 60 * 60

# test_db_<14-digit timestamp>_<4 hex>[_tag][_gwN] -- only names _get_test_db_url
# minted (the tag is a fixture's own throwaway database, e.g. "fresh"). A pinned
# HONCHO_TEST_RUN_ID deliberately won't match, so it's never swept.
_SWEEPABLE_DB_NAME = re.compile(
    r"^test_db_(\d{14})_[0-9a-f]{4}(?:_[a-z]+)?(?:_gw\d+)?$"
)


_DUMMY_PROVIDER_API_KEY = "test-key-not-a-real-credential"


def pytest_configure(config: pytest.Config) -> None:
    """Per-run setup: run id, placeholder provider keys, and the DB preflight.

    The run id keeps this run's databases apart from any other run's. The xdist
    controller runs this first and its workers inherit its environment, so
    `setdefault` gives every worker in a run the same id. Set the env var
    yourself to pin a stable name. The id leads with a sortable local-time
    timestamp so leaked databases can be aged out (see
    `_sweep_stale_test_databases`).

    Provider API keys are replaced with a placeholder unless --live-llm is set,
    so results don't depend on which keys are in the environment.
    """

    os.environ.setdefault(
        _RUN_ID_ENV_VAR,
        f"{time.strftime(_RUN_ID_TIME_FORMAT)}_{uuid.uuid4().hex[:4]}",
    )

    if not config.getoption("--live-llm"):
        settings.LLM.ANTHROPIC_API_KEY = _DUMMY_PROVIDER_API_KEY
        settings.LLM.OPENAI_API_KEY = _DUMMY_PROVIDER_API_KEY
        settings.LLM.GEMINI_API_KEY = _DUMMY_PROVIDER_API_KEY

    # Workers inherit the controller's env and would each redo this.
    if os.environ.get("PYTEST_XDIST_WORKER") is None:
        if not (
            config.option.collectonly
            or config.option.help
            or config.option.showfixtures
            or config.option.markers
            or _only_db_free_tests_selected(config)
        ):
            _check_test_database_reachable()
        _sweep_stale_test_databases()


def _only_db_free_tests_selected(config: pytest.Config) -> bool:
    """Whether every path on the command line is under a DB-free test prefix."""

    if not config.args:
        return False
    for arg in config.args:
        path = arg.split("::", 1)[0]
        relative = os.path.relpath(os.path.abspath(path), config.rootpath)
        relative = relative.replace(os.sep, "/")
        if os.path.isdir(path):
            relative += "/"
        if not relative.startswith(_DB_FREE_TEST_PREFIXES):
            return False
    return True


def _check_test_database_reachable() -> None:
    """Abort the run with one clear error when the test Postgres is unreachable."""

    url = CONNECTION_URI.set(database="postgres")
    engine = create_engine(url, connect_args={"connect_timeout": 5})
    try:
        with engine.connect():
            pass
    except OperationalError as e:
        reason = str(e.orig or e).strip().splitlines()[0]
        raise pytest.UsageError(
            "Cannot connect to the test Postgres at "
            + f"{url.render_as_string(hide_password=True)}: {reason}\n"
            + "Set DB_CONNECTION_URI to a Postgres server with pgvector."
        ) from None
    finally:
        engine.dispose()


def _get_test_db_url(worker_id: str, *, tag: str | None = None) -> URL:
    """Get a worker-specific test database URL for pytest-xdist parallelism.

    `tag` names a fixture's own throwaway database alongside the suite one (same
    run id and worker suffix, so it is swept by the same rule if a run dies).
    """

    run_id = os.environ.get(_RUN_ID_ENV_VAR, "local")
    tagged = f"_{tag}" if tag else ""
    suffix = "" if worker_id == "master" else f"_{worker_id}"
    return CONNECTION_URI.set(database=f"test_db_{run_id}{tagged}{suffix}")


def _drop_database(db_url: URL) -> None:
    """Drop a test database, evicting any connections still holding it open.

    WITH (FORCE) (pg13+) is what makes this reliable: a pooled connection that
    outlives engine disposal, or an xdist worker killed mid-query, otherwise
    leaves the drop failing with "database is being accessed by other users".
    """

    name = db_url.database
    if not name:
        return

    # Maintenance connection: you cannot drop the database you're connected to.
    engine = create_engine(
        db_url.set(database="postgres"), isolation_level="AUTOCOMMIT"
    )
    try:
        with engine.connect() as conn:
            conn.exec_driver_sql(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
    finally:
        engine.dispose()


def _sweep_stale_test_databases() -> None:
    """Reclaim test databases left behind by runs that died before teardown.

    A run killed by SIGKILL, an IDE stop button, an OOM'd worker or `-x` on a hang
    never reaches the `db_engine` teardown, and since every run mints its own
    database name nothing later reuses (and thus cleans) it.

    Two guards keep this from touching a suite that is currently running, which is
    the whole point of per-run names:

    - the run-id timestamp in the name must be older than `_STALE_DB_AGE_SECONDS`
    - the database must have no backends connected to it right now

    Each covers the other's blind spot: the age check is immune to the race where
    a database has been created but its first worker hasn't connected yet, and the
    connection check catches a genuinely long-running suite. Failure to sweep is
    logged and ignored -- it must never fail a test session.
    """

    cutoff = time.strftime(
        _RUN_ID_TIME_FORMAT, time.localtime(time.time() - _STALE_DB_AGE_SECONDS)
    )

    try:
        engine = create_engine(
            CONNECTION_URI.set(database="postgres"), isolation_level="AUTOCOMMIT"
        )
        try:
            with engine.connect() as conn:
                names = [
                    row[0]
                    for row in conn.exec_driver_sql(
                        "SELECT datname FROM pg_database d "
                        + "WHERE NOT EXISTS ("
                        + "  SELECT 1 FROM pg_stat_activity WHERE datname = d.datname"
                        + ")"
                    )
                ]
        finally:
            engine.dispose()

        for name in names:
            match = _SWEEPABLE_DB_NAME.match(name)
            if match is None or match.group(1) >= cutoff:
                continue
            logger.info(f"Dropping stale test database: {name}")
            _drop_database(CONNECTION_URI.set(database=name))
    except Exception as e:
        logger.warning(f"Could not sweep stale test databases: {e}")


# Test API authorization - no longer needed as module-level constants
# We'll use settings.AUTH directly where needed


def create_test_database(db_url: URL):
    """Helper function create a database if it does not already exist
    uses the `sqlalchemy_utils` library to create the database and takes a DB URL
    as the input

    Args:
        db_url (str): Database URL
    """
    try:
        logger.debug(f"Checking if database exists: {db_url.database}")
        if not database_exists(db_url):
            logger.info(f"Creating test database: {db_url.database}")
            create_database(db_url)
            logger.info(f"Test database created successfully: {db_url.database}")
        else:
            logger.info(f"Database already exists: {db_url.database}")
    except Exception as e:
        logger.error(f"Error creating database: {e}")
        raise


async def setup_test_database(db_url: URL):
    """Helper function to setup the test database
    takes a DB URL as input and returns a SQLAlchemy engine

    Args:
        db_url (str): Database URL

    Returns:
        engine: SQLAlchemy engine
    """
    engine = create_async_engine(db_url, echo=False)
    async with engine.connect() as conn:
        try:
            logger.info(
                "Attempting to create pgvector, pg_trgm and btree_gin extensions..."
            )
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS pg_trgm"))
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS btree_gin"))
            await conn.commit()
            logger.info(
                "pgvector, pg_trgm and btree_gin extensions created successfully."
            )
        except ProgrammingError as e:
            logger.error(f"ProgrammingError: {e}")
            raise RuntimeError(
                "Failed to create pgvector/pg_trgm/btree_gin extensions. Make sure they're installed on the PostgreSQL server."
            ) from e
        except OperationalError as e:
            logger.error(f"OperationalError: {e}")
            raise RuntimeError(
                "Failed to connect to the database. Check your connection settings."
            ) from e
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            raise
    return engine


async def _clear_all_tables(engine: AsyncEngine) -> None:
    """Remove all data from every mapped table between tests.

    Uses DELETE rather than TRUNCATE: TRUNCATE rewrites the relfilenode of every
    table and index it touches, so it costs a flat ~33ms for this schema's 11
    tables / 41 indexes no matter how few rows a test actually wrote. DELETE of
    the same (near-empty) tables, batched into one round trip, is ~3ms. Tables go
    in reverse dependency order so foreign keys are satisfied without CASCADE.

    This does not reset identity sequences, so tests must not assert on absolute
    generated id values -- compare against the ids the test itself created.
    """

    table_names: list[str] = []
    tenants_name: str | None = None
    for table in reversed(Base.metadata.sorted_tables):
        quoted = (
            f'"{table.schema}"."{table.name}"' if table.schema else f'"{table.name}"'
        )
        # Preserve the tenants table: the migration seeds the DEFAULT_TENANT_ID row
        # that every tenant-scoped row FKs to, and it must survive between tests.
        if table.name == "tenants":
            tenants_name = quoted
            continue
        table_names.append(quoted)

    if not table_names:
        return

    statement = "; ".join(f"DELETE FROM {name}" for name in table_names)
    if tenants_name is not None:
        # region ai
        # The preserved tenants rows still carry per-test mutable state: a pause
        # one test set must not exclude that tenant from another test's claim,
        # and a vector_correlation_id one test set must not collide, under the
        # key's unique index, with the same literal key in a later test. A deletion
        # one test requested must not leave another test seeing it pending.
        # endregion
        statement += (
            f"; UPDATE {tenants_name} "
            + "SET derivation_paused = false, vector_correlation_id = NULL, "
            + "purge_requested_at = NULL"
        )
    async with engine.begin() as conn:
        await conn.exec_driver_sql(statement)


@pytest_asyncio.fixture(scope="session")
async def db_engine(worker_id: str):
    test_db_url = _get_test_db_url(worker_id)
    create_test_database(test_db_url)
    engine = await setup_test_database(test_db_url)

    # Force the schema to 'public' for tests
    # Save the original schema to restore later
    original_schema = Base.metadata.schema
    Base.metadata.schema = "public"

    # Update all table schemas to public
    for table in Base.metadata.tables.values():
        table.schema = "public"

    # Build the schema via the real migrations, NOT create_all: the models
    # declare HASH(tenant_id) partitioning, so create_all emits partitioned parents
    # with zero partitions and every insert fails. `alembic upgrade head` builds the
    # non-partitioned schema a self-hoster actually runs, and seeds the
    # DEFAULT_TENANT_ID tenant every tenant-scoped row FKs to. Render the URL with
    # its password (str(URL) masks it as '***', which then fails auth at migrate).
    db_url_str = test_db_url.render_as_string(hide_password=False)
    previous_uri = settings.DB.CONNECTION_URI
    previous_owner_uri = settings.DB.OWNER_CONNECTION_URI
    settings.DB.CONNECTION_URI = db_url_str  # env.py reads the migration URL from here
    settings.DB.OWNER_CONNECTION_URI = None
    try:
        alembic_cfg = Config(str(_ALEMBIC_INI))
        alembic_cfg.set_main_option("script_location", str(_MIGRATIONS_DIR))
        alembic_cfg.set_main_option("sqlalchemy.url", db_url_str)
        await asyncio.to_thread(command.upgrade, alembic_cfg, "head")
    finally:
        settings.DB.CONNECTION_URI = previous_uri
        settings.DB.OWNER_CONNECTION_URI = previous_owner_uri

    # Vector searches here are exact, not approximate. _clear_all_tables uses DELETE,
    # which leaves its rows in an HNSW index until a vacuum. After a few hundred, and
    # an autoanalyze that makes the planner choose that index, a search spends its
    # whole candidate list on them and misses the live rows. A test would then pass
    # or fail by what ran before it. test_pgvector_peer_liveness.py covers HNSW, in
    # a database of its own.
    async with engine.begin() as conn:
        for index in (
            "ix_documents_embedding_hnsw",
            "ix_message_embeddings_embedding_hnsw",
        ):
            await conn.exec_driver_sql(f'DROP INDEX "public"."{index}"')

    # The app's own sessionmakers (tracked_db, workers) use this database too,
    # with the read-only one in AUTOCOMMIT as in production.
    # The cross-tenant service factories (service_db) too: flag-off they are the
    # same single engine in production, and the test database has no RLS.
    app_bind = SessionLocal.kw["bind"]
    app_read_bind = ReadSessionLocal.kw["bind"]
    service_bind = ServiceSessionLocal.kw["bind"]
    service_read_bind = ServiceReadSessionLocal.kw["bind"]
    autocommit_engine = engine.execution_options(isolation_level="AUTOCOMMIT")
    SessionLocal.configure(bind=engine)
    ReadSessionLocal.configure(bind=autocommit_engine)
    ServiceSessionLocal.configure(bind=engine)
    ServiceReadSessionLocal.configure(bind=autocommit_engine)

    try:
        yield engine
    finally:
        SessionLocal.configure(bind=app_bind)
        ReadSessionLocal.configure(bind=app_read_bind)
        ServiceSessionLocal.configure(bind=service_bind)
        ServiceReadSessionLocal.configure(bind=service_read_bind)
        await engine.dispose()

        # Restore original schema
        Base.metadata.schema = original_schema
        for table in Base.metadata.tables.values():
            table.schema = original_schema

        _drop_database(test_db_url)


@pytest_asyncio.fixture(scope="function")
async def db_session(db_engine: AsyncEngine):
    """Create a database session for the scope of a single test function"""
    Session = async_sessionmaker(bind=db_engine, expire_on_commit=False)
    try:
        async with Session() as session:
            try:
                yield session
            finally:
                await session.rollback()
    finally:
        await _clear_all_tables(db_engine)


@pytest_asyncio.fixture(scope="session")
async def fake_cache_session():
    """Set up a taskless in-memory cache once per test session.

    Cashews' normal memory backend starts a periodic expiry task on whichever
    event loop first uses it. Tests use both pytest-asyncio loops and TestClient
    portal loops, so that task can be cancelled when its originating loop closes
    and then leak a CancelledError into the next app startup. Disabling the
    periodic sweep keeps the backend loop-agnostic; expired entries are still
    discarded lazily when read.
    """
    # Store original settings
    original_enabled = settings.CACHE.ENABLED
    original_url = settings.CACHE.URL

    try:
        # Use the same backend from pytest-asyncio and TestClient event loops.
        settings.CACHE.ENABLED = True
        settings.CACHE.URL = "mem://?check_interval=0"
        cache.setup(
            settings.CACHE.URL,
            pickle_type=PicklerType.SQLALCHEMY,
            enable=True,
        )

        yield cache
    finally:
        await cache.close()

        # Restore original settings
        settings.CACHE.ENABLED = original_enabled
        settings.CACHE.URL = original_url


@pytest_asyncio.fixture(scope="function", autouse=True)
async def fake_cache(fake_cache_session: Any):  # pyright: ignore[reportUnusedParameter]
    """Clear cache between tests."""
    # Clear cache before each test
    await cache.clear()

    yield cache

    # Clear cache after each test
    await cache.clear()


@pytest.fixture(scope="function")
async def client(
    db_session: AsyncSession,
    fake_cache_session: Any,  # pyright: ignore[reportUnusedParameter]
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncGenerator[TestClient, Any]:
    """Create a FastAPI TestClient for the scope of a single test function"""

    # Register exception handlers for tests
    @app.exception_handler(HonchoException)
    async def test_exception_handler(  # pyright: ignore
        _: Request, exc: HonchoException
    ):
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail},
        )

    async def override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = override_get_db
    # Read-only routes use get_read_db (AUTOCOMMIT engine) in production; in
    # tests they must see the same per-test database/session as writes, both
    # for isolation and so data written by a test is visible to its reads.
    app.dependency_overrides[get_read_db] = override_get_db

    # No-op the startup embedding-schema and queue_item_batches-trigger
    # validators inside the lifespan. The global `engine` they would inspect
    # points to a DB that isn't migrated in CI (per-worker test DBs are
    # migrated separately by db_engine), and we don't want a validator to
    # dispose the test engine via the lifespan finally block either. Both have
    # dedicated coverage in tests/startup/ against db_engine directly.
    async def _skip_validate(_engine: object) -> None:
        return None

    monkeypatch.setattr("src.main.validate_embedding_schema", _skip_validate)
    monkeypatch.setattr("src.main.validate_queue_item_batches", _skip_validate)

    # fastapi_pagination's lifespan wrapper regenerates and re-patches the whole
    # OpenAPI schema on every startup once `app.openapi_schema` is cached (~80ms).
    # Production starts once; this fixture starts the app per test, so after any
    # test fetches /openapi.json every later client would pay it. Drop the cache
    # so startup stays cheap; a test that needs the schema regenerates it.
    app.openapi_schema = None

    # fastapi_pagination's lifespan wrapper regenerates and re-patches the whole
    # OpenAPI schema on every startup once `app.openapi_schema` is cached (~80ms).
    # Production starts once; this fixture starts the app per test, so after any
    # test fetches /openapi.json every later client would pay it. Drop the cache
    # so startup stays cheap; a test that needs the schema regenerates it.
    app.openapi_schema = None

    with TestClient(app) as c:
        if settings.AUTH.USE_AUTH:
            # give the test client the admin JWT
            c.headers["Authorization"] = f"Bearer {create_admin_jwt()}"
        yield c


def create_invalid_jwt() -> str:
    return jwt.encode({"ad": "invalid"}, "this is not the secret", algorithm="HS256")


class AuthClient(TestClient):
    auth_type: str | None = None


@pytest.fixture(
    params=[
        ("none", None),  # No auth
        ("invalid", create_invalid_jwt),  # Invalid JWT
        ("empty", lambda: create_jwt(JWTParams())),  # Empty JWT
        ("admin", create_admin_jwt),  # Admin JWT
    ]
)
def auth_client(
    client: AuthClient,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
):
    """
    Fixture that provides a client with different authentication states.
    Always ensures USE_AUTH is set to True.
    """
    # Ensure USE_AUTH is always True for this fixture
    monkeypatch.setattr(settings.AUTH, "USE_AUTH", True)
    monkeypatch.setattr(settings.AUTH, "JWT_SECRET", "test-secret")

    # Clear any existing Authorization header
    client.headers.pop("Authorization", None)

    auth_type, token_func = request.param
    client.auth_type = auth_type

    if token_func is not None:
        token = token_func()
        client.headers["Authorization"] = f"Bearer {token}"

    return client


@pytest_asyncio.fixture(scope="function")
async def sample_data(
    db_session: AsyncSession,
) -> AsyncGenerator[tuple[Workspace, Peer], Any]:
    """Helper function to create test data"""
    # Create test app
    test_workspace = models.Workspace(name=str(generate_nanoid()))
    db_session.add(test_workspace)

    # Create test user
    test_peer = models.Peer(
        name=str(generate_nanoid()), workspace_name=test_workspace.name
    )
    db_session.add(test_peer)

    # Commit so data is visible to independent tracked_db sessions.
    # _clear_all_tables handles cleanup between tests.
    await db_session.commit()

    yield test_workspace, test_peer


@pytest_asyncio.fixture
async def auto_data(
    db_session: AsyncSession, sample_data: tuple[Workspace, Peer]
) -> tuple[Workspace, Peer]:
    """`sample_data` with its workspace made an auto workspace, which ingest needs."""
    sample_data[0].auto_enabled_at = datetime.datetime.now(datetime.UTC)
    await db_session.commit()
    return sample_data


@pytest_asyncio.fixture(autouse=True)
async def _reset_fleet_cache():  # pyright: ignore[reportUnusedFunction]
    """Drop the fleet coordination keys around each test.

    Once an app startup has run init_cache, fleet_cache is a process-local store
    that outlives the test. A poller lease left by one test (it lasts three poll
    intervals) would make the next test's poller a follower that never measures.
    """
    from src.cache.client import fleet_cache

    with contextlib.suppress(Exception):
        await fleet_cache.clear()
    yield
    with contextlib.suppress(Exception):
        await fleet_cache.clear()


@pytest.fixture(autouse=True)
def _reset_vector_namespace_cache():  # pyright: ignore[reportUnusedFunction]
    """Drop every memoized tenant namespace prefix around each test.

    The cache is process-global and never expires, so one test's resolved prefix
    would otherwise satisfy or contradict another's assertion depending on run
    order. Several modules outside tests/vector_store/ now resolve real prefixes,
    so this belongs here rather than in any one of them.
    """
    from src.vector_store.tenant_namespace import reset_prefix_cache

    reset_prefix_cache()
    yield
    reset_prefix_cache()


@pytest.fixture(autouse=True)
def _auto_workspaces_on():  # pyright: ignore[reportUnusedFunction]
    """Turn auto workspaces on, as a server that uses ingest does.

    They're off by default; tests/routes/test_auto_workspaces_off.py turns
    them off again to check the server refuses them. Set by hand, not with
    `monkeypatch`: requesting it here would move its teardown after other
    autouse fixtures', which some tests' patches depend on.
    """
    previous = settings.EXPERIMENTAL.AUTO_WORKSPACES_ENABLED
    settings.EXPERIMENTAL.AUTO_WORKSPACES_ENABLED = True
    yield
    settings.EXPERIMENTAL.AUTO_WORKSPACES_ENABLED = previous


@pytest.fixture(autouse=True)
def _tenant_key_guard():  # pyright: ignore[reportUnusedFunction]
    """Fail a test whose code looked up a tenant row by id without its tenant.

    See tests/tenant_key_guard.py. With TENANT_KEY_GUARD_REPORT set to a path,
    violations are appended there instead of failing the test.
    """
    from sqlalchemy import event
    from sqlalchemy.orm import ORMExecuteState
    from sqlalchemy.orm import Session as OrmSession

    from tests.tenant_key_guard import Violation, find_violations

    found: list[Violation] = []

    def _inspect(state: ORMExecuteState) -> None:
        found.extend(find_violations(state))

    event.listen(OrmSession, "do_orm_execute", _inspect)
    try:
        yield
    finally:
        event.remove(OrmSession, "do_orm_execute", _inspect)
    report = os.environ.get("TENANT_KEY_GUARD_REPORT")
    if report:
        with open(report, "a") as handle:
            handle.writelines(f"{violation}\n" for violation in found)
    elif found:
        listing = "\n".join(sorted({str(violation) for violation in found}))
        pytest.fail(f"tenant-key guard:\n{listing}")


@pytest.fixture(autouse=True)
def _reset_sentry_tenant_tag():  # pyright: ignore[reportUnusedFunction]
    """Drop the Sentry tenant_id tag around each test.

    Without a Sentry ASGI middleware scope, require_auth tags the process-wide
    isolation scope, and sentry_sdk.isolation_scope() forks from it, so one
    test's tenant would otherwise leak into another's assertions depending on
    which tests share a worker.
    """
    sentry_sdk.get_isolation_scope().remove_tag("tenant_id")
    yield
    sentry_sdk.get_isolation_scope().remove_tag("tenant_id")


@pytest.fixture(autouse=True)
def mock_langfuse():
    """Mock Langfuse decorator and context during tests"""
    with (
        patch("langfuse.observe") as mock_observe,
    ):
        # Mock the decorator to just return the function
        def return_value(func: Callable[..., Any]):
            return func

        mock_observe.return_value = return_value

        # Disable httpx logging during tests
        logging.getLogger("httpx").setLevel(logging.WARNING)

        yield

        # Clean up logging handlers
        for handler in logging.getLogger().handlers[:]:
            if isinstance(handler, TestHandler):
                handler.close()
                logging.getLogger().removeHandler(handler)


@pytest.fixture(autouse=True)
def organizer_model_work_off():
    """The organizer makes no model calls unless a test turns its model on.

    The server's default is on; a test that wants model work sets
    `settings.ORGANIZER.MODEL_ENABLED` (or a workspace's
    `organizer.model_enabled`) and fakes `src.organizer.roster.honcho_llm_call`.
    Set by hand, not with `monkeypatch`: requesting it here would move its
    teardown after other autouse fixtures', which some tests' cleanup depends on.
    """
    from src.config import settings

    previous = settings.ORGANIZER.MODEL_ENABLED
    settings.ORGANIZER.MODEL_ENABLED = False
    yield
    settings.ORGANIZER.MODEL_ENABLED = previous


@pytest.fixture(autouse=True)
def no_llm_retry_backoff(monkeypatch: pytest.MonkeyPatch):
    """Retry LLM calls immediately instead of after the production backoff.

    `honcho_llm_call` and the tool loop build `wait_exponential(min=4, max=10)`
    at call time, so every test that exercises a retry otherwise sleeps at least
    4s per attempt. Attempt counting and fallback selection are unaffected.
    """
    from tenacity import wait_none

    from src.llm import api, tool_loop

    def no_wait(**_kwargs: object) -> wait_none:
        return wait_none()

    monkeypatch.setattr(api, "wait_exponential", no_wait)
    monkeypatch.setattr(tool_loop, "wait_exponential", no_wait)


def _content_to_embedding(content: str) -> list[float]:
    """Generate a deterministic embedding from content hash.

    This ensures different content produces different embeddings,
    which is critical for deduplication logic to work correctly in tests.
    """
    import hashlib

    # Hash the content to get a deterministic seed
    content_hash = hashlib.sha256(content.encode()).digest()
    vector_dimensions = settings.EMBEDDING.VECTOR_DIMENSIONS
    # Use hash bytes to generate deterministic floats between -1 and 1
    embedding: list[float] = []
    for i in range(vector_dimensions):
        # Use different bytes from hash (cycling through)
        byte_val = content_hash[i % len(content_hash)]
        # Normalize to [-1, 1] range
        embedding.append((byte_val / 255.0) * 2 - 1)
    return embedding


@pytest.fixture(autouse=True)
def mock_openai_embeddings(request: pytest.FixtureRequest):
    """Mock OpenAI embeddings API calls for testing"""
    if not _requires_runtime_mocks(_get_nodeid(request)):
        yield
        return

    with (
        patch("src.embedding_client.embedding_client.embed") as mock_embed,
        patch(
            "src.embedding_client.embedding_client.simple_batch_embed"
        ) as mock_simple_batch_embed,
        patch(
            "src.embedding_client.embedding_client.prepare_chunks"
        ) as mock_prepare_chunks,
        patch("src.embedding_client.embedding_client.batch_embed") as mock_batch_embed,
        patch(
            "src.embedding_client.embedding_client.truncate_to_token_limit",
            side_effect=lambda text: text,  # pyright: ignore[reportUnknownLambdaType]
        ) as mock_truncate,
    ):
        # Mock the embed method to return content-dependent embedding
        def embed_side_effect(content: str) -> list[float]:
            return _content_to_embedding(content)

        mock_embed.side_effect = embed_side_effect

        async def mock_simple_batch_embed_func(
            texts: list[str], **_kwargs: object
        ) -> list[list[float]]:
            return [_content_to_embedding(text) for text in texts]

        mock_simple_batch_embed.side_effect = mock_simple_batch_embed_func

        def mock_prepare_chunks_func(
            id_resource_dict: dict[str, str],
        ) -> dict[str, list[str]]:
            # No real tokenizer in mocks: treat each input as a single chunk.
            return {text_id: [text] for text_id, text in id_resource_dict.items()}

        mock_prepare_chunks.side_effect = mock_prepare_chunks_func

        # Mock the batch_embed method to return content-dependent embeddings
        async def mock_batch_embed_func(
            id_resource_dict: dict[str, str],
        ) -> dict[str, list[list[float]]]:
            return {
                text_id: [_content_to_embedding(content)]
                for text_id, content in id_resource_dict.items()
            }

        mock_batch_embed.side_effect = mock_batch_embed_func

        yield {
            "embed": mock_embed,
            "simple_batch_embed": mock_simple_batch_embed,
            "prepare_chunks": mock_prepare_chunks,
            "batch_embed": mock_batch_embed,
            "truncate_to_token_limit": mock_truncate,
        }


@pytest.fixture(autouse=True)
def mock_vector_store(request: pytest.FixtureRequest):
    """Mock vector store operations for testing"""
    if not _requires_runtime_mocks(_get_nodeid(request)):
        yield
        return

    from unittest.mock import AsyncMock, MagicMock

    from src.vector_store import (
        VectorQueryResult,
        VectorRecord,
        _hash_namespace_components,
    )

    # Create a mock vector store that stores vectors in memory
    vector_storage: dict[str, dict[str, tuple[list[float], dict[str, Any]]]] = {}

    async def mock_upsert_many(namespace: str, vectors: list[VectorRecord]) -> None:
        if namespace not in vector_storage:
            vector_storage[namespace] = {}
        for vector in vectors:
            vector_storage[namespace][vector.id] = (vector.embedding, vector.metadata)
        return

    async def mock_query(
        namespace: str, embedding: list[float], **kwargs: Any
    ) -> list[VectorQueryResult]:
        _ = embedding  # unused in mock
        if namespace not in vector_storage:
            return []

        # Simple mock: return all vectors in the namespace as results
        results: list[VectorQueryResult] = []
        for vec_id, (_vec_embedding, metadata) in vector_storage[namespace].items():
            results.append(
                VectorQueryResult(
                    id=vec_id,
                    score=0.1,  # Mock score
                    metadata=metadata,
                )
            )
        top_k: int = kwargs.get("top_k", 10)
        return results[:top_k]

    async def mock_delete_many(namespace: str, ids: list[str]) -> None:
        if namespace in vector_storage:
            for vec_id in ids:
                vector_storage[namespace].pop(vec_id, None)

    async def mock_delete_namespace(namespace: str) -> None:
        vector_storage.pop(namespace, None)

    # Clear the cache on get_external_vector_store before patching
    from src.vector_store import get_external_vector_store

    get_external_vector_store.cache_clear()  # type: ignore

    # Create the mock vector store
    mock_vs = MagicMock()
    mock_vs.upsert_many = AsyncMock(side_effect=mock_upsert_many)
    mock_vs.query = AsyncMock(side_effect=mock_query)
    mock_vs.delete_many = AsyncMock(side_effect=mock_delete_many)
    mock_vs.delete_namespace = AsyncMock(side_effect=mock_delete_namespace)

    async def mock_get_vector_namespace(
        namespace_type: str,
        workspace_name: str,
        observer: str | None = None,
        observed: str | None = None,
        *,
        prefix: str | None = None,
    ) -> str:
        # Uses real hash function for consistency with production. `prefix` is
        # accepted (and ignored) because production call sites now pass it -- the
        # cross-tenant background paths resolve it via prefix_for_tenant -- but this
        # fixture keeps every test's namespace deterministically "honcho2345",
        # independent of tenancy.
        del prefix
        if namespace_type == "document":
            if observer is None or observed is None:
                raise ValueError(
                    "observer and observed are required for document namespaces"
                )
            return f"honcho2345.doc.{_hash_namespace_components(workspace_name, observer, observed)}"
        if namespace_type == "message":
            return f"honcho2345.msg.{_hash_namespace_components(workspace_name)}"
        raise ValueError(f"Unknown namespace type: {namespace_type}")

    mock_vs.get_vector_namespace = mock_get_vector_namespace

    with (
        patch("src.crud.document.get_external_vector_store", return_value=mock_vs),
        patch("src.crud.workspace.get_external_vector_store", return_value=mock_vs),
        patch("src.crud.session.get_external_vector_store", return_value=mock_vs),
        patch("src.crud.message.get_external_vector_store", return_value=mock_vs),
        patch(
            "src.reconciler.sync_vectors.get_external_vector_store",
            return_value=mock_vs,
        ),
        patch("src.utils.search.get_external_vector_store", return_value=mock_vs),
    ):
        yield mock_vs

        # Clear cache after test as well for cleanliness
        get_external_vector_store.cache_clear()  # type: ignore


@pytest.fixture(autouse=True)
def mock_llm_call_functions(request: pytest.FixtureRequest):
    """Mock LLM functions to avoid needing API keys during tests"""
    if not _requires_runtime_mocks(_get_nodeid(request)):
        yield
        return

    # Create an async generator for streaming responses
    async def mock_stream(*args, **kwargs):  # pyright: ignore[reportUnusedParameter, reportMissingParameterType, reportUnknownParameterType]
        """Mock streaming response that yields chunks"""
        chunks = ["Test ", "streaming ", "response"]
        for chunk in chunks:
            yield chunk

    # Create mock responses for different function types
    # Note: critical_analysis_call was removed as the deriver now uses agentic approach
    # Note: dialectic_call/dialectic_stream were replaced with agentic_chat
    with (
        patch(
            "src.utils.summarizer.create_short_summary", new_callable=AsyncMock
        ) as mock_short_summary,
        patch(
            "src.utils.summarizer.create_long_summary", new_callable=AsyncMock
        ) as mock_long_summary,
        patch(
            "src.routers.peers.agentic_chat", new_callable=AsyncMock
        ) as mock_agentic_chat,
        patch(
            "src.routers.peers.agentic_chat_stream", side_effect=mock_stream
        ) as mock_agentic_chat_stream,
        patch(
            "src.routers.workspaces.workspace_chat", new_callable=AsyncMock
        ) as mock_workspace_chat,
        patch(
            "src.routers.workspaces.workspace_chat_stream", side_effect=mock_stream
        ) as mock_workspace_chat_stream,
    ):
        # Mock return values for different function types
        mock_short_summary.return_value = "Test short summary content"
        mock_long_summary.return_value = "Test long summary content"

        # Mock agentic_chat to return a string (matching actual return type).
        # With a response_model (structured output) the real function returns
        # a JSON string, so mirror that for SDK clients that parse content.
        async def _agentic_chat_response(*_args: object, **kwargs: object) -> str:
            if kwargs.get("response_model") is not None:
                return "{}"
            return "Test dialectic response"

        mock_agentic_chat.side_effect = _agentic_chat_response

        async def _workspace_chat_response(*_args: object, **kwargs: object) -> str:
            if kwargs.get("response_model") is not None:
                return "{}"
            return "Test workspace chat response"

        mock_workspace_chat.side_effect = _workspace_chat_response

        yield {
            "short_summary": mock_short_summary,
            "long_summary": mock_long_summary,
            "agentic_chat": mock_agentic_chat,
            "agentic_chat_stream": mock_agentic_chat_stream,
            "workspace_chat": mock_workspace_chat,
            "workspace_chat_stream": mock_workspace_chat_stream,
        }


@pytest.fixture(autouse=True)
def mock_honcho_llm_call(request: pytest.FixtureRequest):
    """Generic mock for the honcho_llm_call decorator to avoid actual LLM calls during tests"""
    if not _requires_runtime_mocks(_get_nodeid(request)):
        yield
        return

    from unittest.mock import AsyncMock

    from src.utils.representation import (
        # DeductiveObservationBase,
        ExplicitObservationBase,
        PromptRepresentation,
    )

    def create_mock_response(
        response_model: Any = None,
        stream: bool = False,
        return_call_response: bool = False,
    ) -> Any:
        """Create a mock response based on the expected return type"""
        if stream:
            # For streaming responses, return an async mock
            mock_stream = AsyncMock()
            mock_stream.__aiter__.return_value = iter([])
            return mock_stream
        elif response_model:
            # For structured responses, create appropriate mock objects
            if getattr(response_model, "__name__", "") == "ReasoningResponse":
                _rep = PromptRepresentation(
                    explicit=[
                        ExplicitObservationBase(content="Test explicit observation")
                    ],
                    # deductive=[
                    #     DeductiveObservationBase(
                    #         conclusion="Test deductive conclusion",
                    #         premises=["Test premise 1", "Test premise 2"],
                    #     ),
                    # ],
                )
                mock_response = MagicMock(wraps=_rep)
                # Add the _response attribute that contains thinking (used in the actual code)
                mock_response._response = MagicMock()
                mock_response._response.thinking = "Test thinking content"
                return mock_response
            else:
                # Generic response model mock
                mock_response = MagicMock(spec=response_model)
                # Set some default attributes for common use cases
                if hasattr(mock_response, "content"):
                    mock_response.content = "Test response content"
                return mock_response
        elif return_call_response:
            # For CallResponse objects, create a mock with content and usage
            mock_response = MagicMock()
            mock_response.content = "Test response content"
            mock_response.usage = MagicMock()
            mock_response.usage.input_tokens = 100
            mock_response.usage.output_tokens = 50
            return mock_response
        else:
            # For string responses, return a simple string
            return "Test response content"

    # Patch the honcho_llm_call decorator to prevent actual LLM calls at module level
    original_decorator = None
    try:
        import src.llm

        original_decorator = src.llm.honcho_llm_call
        src.llm.honcho_llm_call = lambda *args, **kwargs: lambda func: func  # pyright: ignore[reportUnknownLambdaType]
    except ImportError:
        pass

    def decorator_factory(*args: Any, **kwargs: Any) -> Callable[..., Any]:  # pyright: ignore[reportUnusedParameter]
        """Factory function that creates the mock decorator"""

        def mock_llm_decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            async def async_wrapper(*func_args: Any, **func_kwargs: Any) -> Any:  # pyright: ignore[reportUnusedParameter]
                # Create and return appropriate mock response
                return create_mock_response(
                    response_model=kwargs.get("response_model"),
                    stream=kwargs.get("stream", False),
                    return_call_response=kwargs.get("return_call_response", False),
                )

            def sync_wrapper(*func_args: Any, **func_kwargs: Any) -> Any:  # pyright: ignore[reportUnusedParameter]
                # Create and return appropriate mock response
                return create_mock_response(
                    response_model=kwargs.get("response_model"),
                    stream=kwargs.get("stream", False),
                    return_call_response=kwargs.get("return_call_response", False),
                )

            # Check if the original function is async
            import inspect

            if inspect.iscoroutinefunction(func):
                return async_wrapper
            else:
                return sync_wrapper

        return mock_llm_decorator

    with patch("src.llm.honcho_llm_call", side_effect=decorator_factory):
        yield decorator_factory

    # Restore the original decorator
    if original_decorator:
        try:
            import src.llm

            src.llm.honcho_llm_call = original_decorator
        except ImportError:
            pass


@pytest.fixture(autouse=True)
def use_test_database(request: pytest.FixtureRequest):
    """Create the test database, which `db_engine` also binds the app's sessions to."""
    if _requires_runtime_mocks(_get_nodeid(request)):
        request.getfixturevalue("db_engine")


@pytest.fixture(autouse=True)
def enable_deriver_for_tests(request: pytest.FixtureRequest):
    """Enable deriver globally for tests that need queue processing"""
    if not _requires_runtime_mocks(_get_nodeid(request)):
        yield
        return

    from src.config import settings

    original_value = settings.DERIVER.ENABLED
    settings.DERIVER.ENABLED = True
    yield
    settings.DERIVER.ENABLED = original_value


@pytest.fixture(autouse=True)
def mock_crud_collection_operations(request: pytest.FixtureRequest):
    """Mock CRUD operations that try to commit to database during tests"""
    if not _requires_runtime_mocks(_get_nodeid(request)):
        yield
        return

    from nanoid import generate as generate_nanoid

    from src import models
    from src.utils.types import GetOrCreateResult

    async def mock_get_or_create_collection(
        _: AsyncSession,
        workspace_name: str,
        observer: str,
        observed: str,
    ):
        # Create a mock collection object that doesn't require database commit
        mock_collection = models.Collection(
            observer=observer,
            observed=observed,
            workspace_name=workspace_name,
        )
        mock_collection.id = generate_nanoid()
        return GetOrCreateResult(mock_collection, created=False)

    with patch(
        "src.crud.get_or_create_collection",
        mock_get_or_create_collection,
    ):
        yield
