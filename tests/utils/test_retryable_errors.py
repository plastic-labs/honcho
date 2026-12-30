"""DB-free unit tests for src/utils/retryable_errors.py."""

from typing import cast

import httpx
import httpx2
import pytest
import turbopuffer
from sqlalchemy.exc import DBAPIError, OperationalError

from src.utils.retryable_errors import (
    is_retryable_conflict,
    is_retryable_db_error,
    is_retryable_error,
)


class FakePGError(Exception):
    """Stands in for a driver exception carrying a SQLSTATE."""

    sqlstate: str | None

    def __init__(self, sqlstate: str | None) -> None:
        super().__init__(f"fake pg error ({sqlstate})")
        self.sqlstate = sqlstate


def _dbapi_error(
    sqlstate: str | None,
    *,
    orig: BaseException | None = None,
    connection_invalidated: bool = False,
) -> DBAPIError:
    if orig is None and sqlstate is not None:
        orig = FakePGError(sqlstate)
    return OperationalError(
        "SELECT 1",
        {},
        cast(BaseException, orig),
        connection_invalidated=connection_invalidated,
    )


@pytest.mark.parametrize(
    ("sqlstate", "expected"),
    [
        ("40P01", True),  # deadlock_detected
        ("40001", True),  # serialization_failure
        ("55P03", True),  # lock_not_available
        ("57014", True),  # query_canceled
        ("08006", True),  # connection_failure
        ("23505", False),  # unique_violation
        ("42P01", False),  # undefined_table
        ("22P02", False),  # invalid_text_representation
    ],
)
def test_sqlstate_classification(sqlstate: str, expected: bool):
    exc = _dbapi_error(sqlstate)
    assert is_retryable_db_error(exc) is expected
    assert is_retryable_error(exc) is expected


@pytest.mark.parametrize(
    ("sqlstate", "expected"),
    [
        ("40P01", True),  # deadlock_detected
        ("40001", True),  # serialization_failure
        ("55P03", False),  # lock_not_available: already waited the timeout
        ("57014", False),  # query_canceled: already waited the timeout
        ("08006", False),  # connection_failure
        ("23505", False),  # unique_violation
    ],
)
def test_conflict_classification(sqlstate: str, expected: bool):
    assert is_retryable_conflict(_dbapi_error(sqlstate)) is expected


def test_a_lost_connection_is_not_a_conflict():
    assert not is_retryable_conflict(_dbapi_error(None, connection_invalidated=True))


def test_a_wrapped_deadlock_is_a_conflict():
    wrapper = RuntimeError("enqueue failed")
    wrapper.__cause__ = _dbapi_error("40P01")
    assert is_retryable_conflict(wrapper)


def test_orig_none_is_terminal():
    assert not is_retryable_db_error(_dbapi_error(None))


def test_sqlstate_on_orig_cause():
    """SQLSTATE found by walking orig.__cause__ when orig itself has none."""
    wrapper = Exception("driver wrapper")
    wrapper.__cause__ = FakePGError("40P01")
    assert is_retryable_db_error(_dbapi_error(None, orig=wrapper))


def test_connection_invalidated_is_retryable():
    exc = _dbapi_error(None, connection_invalidated=True)
    assert is_retryable_db_error(exc)


def test_dbapi_error_nested_in_cause_chain():
    outer = RuntimeError("save failed")
    outer.__cause__ = _dbapi_error("40P01")
    assert is_retryable_db_error(outer)
    assert is_retryable_error(outer)


def test_non_db_exceptions_are_not_db_retryable():
    assert not is_retryable_db_error(ValueError("bad input"))
    assert not is_retryable_db_error(httpx.ConnectTimeout("timed out"))


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (httpx.ConnectTimeout("timed out"), True),
        (httpx.ReadTimeout("timed out"), True),
        (httpx.ConnectError("connection refused"), True),
        (ConnectionResetError("reset"), True),
        (TimeoutError(), True),
        (TimeoutError(), True),
        (ValueError("bad input"), False),
        (httpx.HTTPStatusError("401", request=None, response=None), False),  # pyright: ignore[reportArgumentType]
    ],
)
def test_transport_classification(exc: BaseException, expected: bool):
    assert is_retryable_error(exc) is expected
    assert not is_retryable_db_error(exc)


_TPUF_REQUEST = httpx2.Request("POST", "https://tpuf.example/v2/namespaces/ns/query")


def _tpuf_error(
    wrapper: type[turbopuffer.APIConnectionError], cause: BaseException
) -> turbopuffer.APIConnectionError:
    """Build the error the 3.x SDK raises: a wrapper chained ``from err``."""
    error = wrapper(request=_TPUF_REQUEST)
    error.__cause__ = cause
    return error


@pytest.mark.parametrize(
    "exc",
    [
        _tpuf_error(turbopuffer.APIConnectionError, httpx2.ConnectError("refused")),
        _tpuf_error(turbopuffer.APIConnectionError, httpx2.ReadError("reset")),
    ],
)
def test_turbopuffer_transport_errors_are_retryable(exc: BaseException):
    """turbopuffer 3.x runs on httpx2, so its errors don't chain to httpx."""
    assert is_retryable_error(exc)
    assert not is_retryable_db_error(exc)
    wrapper = RuntimeError("semantic dedup lookup failed")
    wrapper.__cause__ = exc
    assert is_retryable_error(wrapper)


def test_turbopuffer_timeout_is_retryable():
    exc = turbopuffer.APITimeoutError(request=_TPUF_REQUEST)
    exc.__cause__ = httpx2.ReadTimeout("timed out")
    assert is_retryable_error(exc)


@pytest.mark.parametrize(
    "cause",
    [
        RuntimeError("Cannot send a request, as the client has been closed."),
        ValueError("certificate verify failed"),
    ],
)
def test_turbopuffer_wrapped_non_transport_errors_are_terminal(cause: Exception):
    """The SDK wraps any send failure as APIConnectionError; only transport
    causes can clear up on a retry."""
    assert not is_retryable_error(_tpuf_error(turbopuffer.APIConnectionError, cause))


def test_transport_error_nested_in_cause_chain():
    """SDK wrappers (e.g. APIConnectionError) chain to httpx via __cause__."""
    wrapper = RuntimeError("provider call failed")
    wrapper.__cause__ = httpx.ConnectError("connection refused")
    assert is_retryable_error(wrapper)
    assert not is_retryable_db_error(wrapper)


def test_cause_cycle_terminates():
    a = RuntimeError("a")
    b = RuntimeError("b")
    a.__cause__ = b
    b.__cause__ = a
    assert not is_retryable_error(a)
