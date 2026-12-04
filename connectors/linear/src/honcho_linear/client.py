"""A small read-only client for Linear's GraphQL API.

It waits out rate limits (Linear's request and complexity budgets), retries
server errors and network failures, and never echoes the key or a response
body in an error.
"""

import contextlib
import logging
import time
from collections.abc import Callable
from typing import Any, cast, final

import httpx

logger = logging.getLogger(__name__)

URL = "https://api.linear.app/graphql"
USER_AGENT = "honcho-linear-connector (https://github.com/plastic-labs/honcho)"
_RETRIES = 6
_MAX_RATE_LIMIT_WAITS = 50
# A wait when Linear says it's rate limited but gives no reset time.
_DEFAULT_WAIT = 60.0
# Spend no more of a budget than the next query needs: below this many
# requests or complexity points left, wait for the reset first.
_LOW_REQUESTS = 5
_LOW_COMPLEXITY = 20_000


@final
class LinearError(Exception):
    """A Linear request failed.

    `retryable` is False when Linear refused it (bad key, no access, a query
    error), True when it kept failing (server errors, timeouts): running again
    later may succeed.
    """

    def __init__(self, status: int, reason: str, *, retryable: bool):
        super().__init__(f"Linear {status or 'error'}: {reason}")
        self.status: int = status
        self.retryable: bool = retryable


def authorization(key: str) -> str:
    """The Authorization header: a personal API key as is, an OAuth token as Bearer."""
    return key if key.startswith("lin_api_") else f"Bearer {key}"


def _codes(errors: list[Any]) -> set[str]:
    found: set[str] = set()
    for e in errors:
        if isinstance(e, dict):
            extensions = cast(dict[str, Any], e).get("extensions")
            if isinstance(extensions, dict):
                code = cast(dict[str, Any], extensions).get("code")
                if code is not None:
                    found.add(str(code))
    return found


def _error_summary(errors: list[Any]) -> str:
    """The first few errors' codes and where they happened.

    Never Linear's message text: it can quote what the query read, and this
    summary reaches logs and `export.json`.
    """
    parts: list[str] = []
    for e in errors[:3]:
        if isinstance(e, dict):
            error = cast(dict[str, Any], e)
            extensions = error.get("extensions")
            code = (
                cast(dict[str, Any], extensions).get("code")
                if isinstance(extensions, dict)
                else None
            )
            kind = str(code or "ERROR")[:40]
            path = error.get("path")
            where = (
                ".".join(str(part) for part in cast(list[Any], path))[:120]
                if isinstance(path, list)
                else ""
            )
            parts.append(f"{kind} at {where}" if where else kind)
    return "; ".join(parts) or "error"


@final
class LinearClient:
    """Runs GraphQL queries with a key that can read the workspace."""

    def __init__(
        self,
        key: str,
        *,
        url: str = URL,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], float] = time.time,
    ):
        self._http = httpx.Client(
            headers={"Authorization": authorization(key), "User-Agent": USER_AGENT},
            transport=transport,
            timeout=60,
        )
        self._url = url
        self._sleep = sleep
        self._now = now
        self.requests: int = 0

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "LinearClient":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _reset_wait(self, response: httpx.Response) -> float:
        """Seconds until the spent budget resets, from Linear's headers.

        Linear gives reset times in epoch milliseconds, one per budget; the
        latest of those that are spent is when a retry can succeed.
        """
        headers = response.headers
        resets: list[float] = []
        for budget in ("Requests", "Complexity"):
            remaining = headers.get(f"X-RateLimit-{budget}-Remaining")
            reset = headers.get(f"X-RateLimit-{budget}-Reset")
            if reset is None:
                continue
            try:
                if remaining is not None and float(remaining) > 0:
                    continue
                resets.append(float(reset) / 1000.0)
            except ValueError:
                continue
        retry_after = headers.get("Retry-After")
        if retry_after is not None:
            with contextlib.suppress(ValueError):
                resets.append(self._now() + float(retry_after))
        if not resets:
            return _DEFAULT_WAIT
        return min(max(max(resets) - self._now() + 1, 1.0), 3600.0)

    def _wait_out_limit(self, response: httpx.Response) -> None:
        wait = self._reset_wait(response)
        logger.info("Linear rate limit reached; waiting %.0fs", wait)
        self._sleep(wait)

    def _pace(self, response: httpx.Response) -> None:
        """Wait for the reset when a budget is nearly spent."""
        headers = response.headers
        resets: list[float] = []
        for budget, floor in (
            ("Requests", _LOW_REQUESTS),
            ("Complexity", _LOW_COMPLEXITY),
        ):
            try:
                remaining = float(headers[f"X-RateLimit-{budget}-Remaining"])
                reset = float(headers[f"X-RateLimit-{budget}-Reset"]) / 1000.0
            except (KeyError, ValueError):
                continue
            if remaining < floor and reset > self._now():
                resets.append(reset)
        if resets:
            wait = min(max(max(resets) - self._now() + 1, 1.0), 3600.0)
            logger.info("Linear rate limit nearly spent; waiting %.0fs", wait)
            self._sleep(wait)

    def query(
        self, query: str, variables: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Run a query and return its `data`."""
        body = {"query": query, "variables": variables or {}}
        failures = 0
        rate_limited = 0
        while True:
            try:
                response = self._http.post(self._url, json=body)
            except httpx.TransportError as error:
                failures += 1
                if failures >= _RETRIES:
                    # The exception's text can include request headers.
                    raise LinearError(0, type(error).__name__, retryable=True) from None
                self._sleep(min(2.0**failures, 30.0))
                continue
            self.requests += 1
            status = response.status_code
            payload: dict[str, Any] | None
            try:
                payload = cast(dict[str, Any], response.json())
            except ValueError:
                payload = None
            errors = cast(list[Any], (payload or {}).get("errors") or [])
            if status == 429 or "RATELIMITED" in _codes(errors):
                rate_limited += 1
                if rate_limited > _MAX_RATE_LIMIT_WAITS:
                    raise LinearError(status, "still rate limited", retryable=True)
                self._wait_out_limit(response)
                continue
            if status >= 500 or payload is None:
                failures += 1
                if failures >= _RETRIES:
                    reason = "server error" if status >= 500 else "unreadable response"
                    raise LinearError(status, reason, retryable=True)
                self._sleep(min(2.0**failures, 30.0))
                continue
            if status == 401 or "AUTHENTICATION_ERROR" in _codes(errors):
                raise LinearError(status, "the key was refused", retryable=False)
            if errors:
                raise LinearError(status, _error_summary(errors), retryable=False)
            if status >= 400:
                raise LinearError(status, "request refused", retryable=False)
            self._pace(response)
            return cast(dict[str, Any], payload.get("data") or {})
