"""A small read-only client for Granola's public API.

It keeps to Granola's rate limit (a burst of 25 requests in 5 seconds, 5 a
second sustained), waits out a 429 (honoring `Retry-After`), retries server
errors and network failures, and never echoes the key or a response's message
in an error: only Granola's error code.
"""

import collections
import contextlib
import logging
import time
from collections.abc import Callable, Mapping
from typing import Any, cast, final

import httpx

logger = logging.getLogger(__name__)

URL = "https://public-api.granola.ai/v1"
USER_AGENT = "honcho-granola-connector (https://github.com/plastic-labs/honcho)"
# The most notes Granola returns to a page.
PAGE_SIZE = 30
_RETRIES = 6
_MAX_RATE_LIMIT_WAITS = 50
# A wait when Granola says it's rate limited but gives no Retry-After.
_DEFAULT_WAIT = 5.0
# Granola's burst limit: this many requests in this many seconds.
_BURST = 25
_WINDOW = 5.0

Json = Mapping[str, Any]


@final
class GranolaError(Exception):
    """A Granola request failed.

    `retryable` is False when Granola refused it (a bad key, a missing scope, a
    bad request), True when it kept failing (server errors, timeouts): running
    again later may succeed. `code` is Granola's error code, when it gave one.
    """

    def __init__(
        self, status: int, reason: str, *, retryable: bool, code: str | None = None
    ):
        super().__init__(f"Granola {status or 'error'}: {reason}")
        self.status: int = status
        self.retryable: bool = retryable
        self.code: str | None = code


def _code(response: httpx.Response) -> str | None:
    """Granola's error code from an error body: an identifier, never its message."""
    try:
        body = response.json()
    except ValueError:
        return None
    if not isinstance(body, dict):
        return None
    code = cast(dict[str, Any], body).get("code")
    if isinstance(code, str) and code.replace("_", "").isalnum():
        return code[:60]
    return None


@final
class GranolaClient:
    """Reads notes with a Granola API key (`grn_...`)."""

    def __init__(
        self,
        key: str,
        *,
        url: str = URL,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], float] = time.monotonic,
    ):
        self._http = httpx.Client(
            headers={"Authorization": f"Bearer {key}", "User-Agent": USER_AGENT},
            transport=transport,
            timeout=60,
        )
        self._url = url.rstrip("/")
        self._sleep = sleep
        self._now = now
        self._sent: collections.deque[float] = collections.deque()
        self.requests: int = 0

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "GranolaClient":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _pace(self) -> None:
        """Wait when the last `_BURST` requests all fell within `_WINDOW` seconds."""
        now = self._now()
        while self._sent and now - self._sent[0] >= _WINDOW:
            self._sent.popleft()
        if len(self._sent) >= _BURST:
            wait = max(self._sent[0] + _WINDOW - now, 0.01)
            self._sleep(wait)
            self._sent.popleft()
        self._sent.append(self._now())

    def _retry_after(self, response: httpx.Response) -> float:
        value = response.headers.get("Retry-After")
        if value is not None:
            with contextlib.suppress(ValueError):
                return min(max(float(value), 1.0), 3600.0)
        return _DEFAULT_WAIT

    def get(self, path: str, params: Mapping[str, str] | None = None) -> Json:
        """GET a path under the API's base URL and return its JSON body."""
        failures = 0
        rate_limited = 0
        while True:
            self._pace()
            try:
                response = self._http.get(f"{self._url}{path}", params=params)
            except httpx.TransportError as error:
                failures += 1
                if failures >= _RETRIES:
                    # The exception's text can include request headers.
                    raise GranolaError(
                        0, type(error).__name__, retryable=True
                    ) from None
                self._sleep(min(2.0**failures, 30.0))
                continue
            self.requests += 1
            status = response.status_code
            if status == 429:
                rate_limited += 1
                if rate_limited > _MAX_RATE_LIMIT_WAITS:
                    raise GranolaError(status, "still rate limited", retryable=True)
                wait = self._retry_after(response)
                logger.info("Granola rate limit reached; waiting %.0fs", wait)
                self._sleep(wait)
                continue
            if status >= 500:
                failures += 1
                if failures >= _RETRIES:
                    raise GranolaError(status, "server error", retryable=True)
                self._sleep(min(2.0**failures, 30.0))
                continue
            code = _code(response) if status >= 400 else None
            if status == 401:
                raise GranolaError(
                    status, "the key was refused", retryable=False, code=code
                )
            if status == 403:
                raise GranolaError(
                    status,
                    "the key's scope doesn't allow this",
                    retryable=False,
                    code=code,
                )
            if status >= 400:
                raise GranolaError(
                    status, code or "request refused", retryable=False, code=code
                )
            try:
                body = response.json()
            except ValueError:
                body = None
            if not isinstance(body, dict):
                failures += 1
                if failures >= _RETRIES:
                    raise GranolaError(status, "unreadable response", retryable=True)
                self._sleep(min(2.0**failures, 30.0))
                continue
            return cast(Json, body)

    def notes(self, *, updated_after: str | None = None) -> list[Json]:
        """Every note the key can see, newest first by creation, page by page.

        With `updated_after`, only the notes updated after then (a deleted
        note's deletion updates it). The list items are summaries: id, title,
        owner and times.
        """
        found: list[Json] = []
        params: dict[str, str] = {"page_size": str(PAGE_SIZE)}
        if updated_after is not None:
            params["updated_after"] = updated_after
        while True:
            page = self.get("/notes", params)
            notes = page.get("notes")
            if isinstance(notes, list):
                found.extend(
                    cast(Json, n)
                    for n in cast(list[Any], notes)
                    if isinstance(n, Mapping)
                )
            cursor = page.get("cursor")
            if not page.get("hasMore") or not isinstance(cursor, str) or not cursor:
                return found
            params = {**params, "cursor": cursor}

    def note(self, note_id: str, *, transcript: bool = False) -> Json | None:
        """A note in full, or None when the key can no longer read it.

        With `transcript`, its transcript too: with the note, or, when it's
        too large for that, a page at a time from the transcript endpoint.
        """
        path = f"/notes/{note_id}"
        try:
            if transcript:
                try:
                    return self.get(path, {"include": "transcript"})
                except GranolaError as error:
                    if error.status != 413:
                        raise
                found = dict(self.get(path))
                found["transcript"] = self._transcript(note_id)
                return found
            return self.get(path)
        except GranolaError as error:
            if error.status == 404:
                return None
            raise

    def _transcript(self, note_id: str) -> list[Json]:
        lines: list[Json] = []
        params: dict[str, str] = {}
        while True:
            page = self.get(f"/notes/{note_id}/transcript", params)
            found = page.get("transcript")
            if isinstance(found, list):
                lines.extend(
                    cast(Json, item)
                    for item in cast(list[Any], found)
                    if isinstance(item, Mapping)
                )
            cursor = page.get("cursor")
            if not page.get("hasMore") or not isinstance(cursor, str) or not cursor:
                return lines
            params = {"cursor": cursor}
