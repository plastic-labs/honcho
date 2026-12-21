"""A small read-only client for Slack's Web API.

It waits out rate limits, retries server errors, and reads every list Slack
pages. Slack answers most failures with HTTP 200 and `"ok": false`; those
raise `SlackError` with Slack's error code, never anything else from the
response.
"""

import contextlib
import email.utils
import logging
import time
from collections.abc import Callable, Iterator
from typing import Any, final

import httpx
from honcho_connector_common.files import FileUnavailable, download

from honcho_slack.mapping import Json, items, obj

logger = logging.getLogger(__name__)

API_BASE = "https://slack.com/api"
PAGE = 200
_RETRIES = 6
_MAX_RATE_LIMIT_WAITS = 200

# Errors that say the request can't succeed as made, whatever is retried.
_REFUSALS = frozenset(
    {
        "account_inactive",
        "channel_not_found",
        "invalid_auth",
        "missing_scope",
        "not_authed",
        "not_in_channel",
        "thread_not_found",
        "token_revoked",
        "user_not_found",
    }
)
TOKEN_ERRORS = frozenset(
    {"account_inactive", "invalid_auth", "not_authed", "token_revoked"}
)


@final
class SlackError(Exception):
    """A Slack request failed.

    `code` is Slack's error code (`not_in_channel`, `missing_scope`), or an
    HTTP status for a failure Slack didn't explain. `retryable` is False when
    Slack refused it, True when it kept failing: running again later may
    succeed.
    """

    def __init__(self, method: str, code: str, *, retryable: bool, needed: str = ""):
        detail = f" (needs {needed})" if needed else ""
        super().__init__(f"Slack {method}: {code}{detail}")
        self.method: str = method
        self.code: str = code
        self.retryable: bool = retryable
        self.needed: str = needed


@final
class SlackClient:
    """Reads a workspace's channels, users and message history."""

    def __init__(
        self,
        token: str,
        *,
        base_url: str = API_BASE,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self._http = httpx.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {token}"},
            transport=transport,
            timeout=30,
        )
        self._sleep = sleep
        self.server_time: float | None = None
        """Slack's clock at its latest answer (its Date header), in epoch seconds."""

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "SlackClient":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def call(self, method: str, params: dict[str, Any] | None = None) -> Json:
        """Call a Web API method and return its answer.

        Rate limits are waited out and don't count as failures (up to
        `_MAX_RATE_LIMIT_WAITS` in a row; any other answer resets the count).
        Server errors and network failures are retried with backoff,
        `_RETRIES` times.

        Raises:
            SlackError: Slack refused the call, or it kept failing.
        """
        failures = 0
        rate_limited = 0
        while True:
            try:
                response = self._http.get(f"/{method}", params=params)
            except httpx.TransportError as error:
                failures += 1
                if failures >= _RETRIES:
                    # The exception's text can include request headers.
                    raise SlackError(
                        method, type(error).__name__, retryable=True
                    ) from None
                self._sleep(min(2.0**failures, 30.0))
                continue
            self._note_time(response)
            if response.status_code == 429:
                rate_limited += 1
                if rate_limited > _MAX_RATE_LIMIT_WAITS:
                    raise SlackError(method, "still rate limited", retryable=True)
                wait = float(response.headers.get("Retry-After") or 1.0)
                logger.info("Rate limited on %s; waiting %.0fs", method, wait)
                self._sleep(wait)
                continue
            if response.status_code >= 500:
                failures += 1
                if failures >= _RETRIES:
                    raise SlackError(method, str(response.status_code), retryable=True)
                self._sleep(min(2.0**failures, 30.0))
                continue
            if response.status_code >= 400:
                raise SlackError(method, str(response.status_code), retryable=False)
            try:
                body = obj(response.json())
            except ValueError:
                raise SlackError(method, "not JSON", retryable=True) from None
            if body.get("error") != "ratelimited":
                rate_limited = 0
            if body.get("ok"):
                return body
            code = str(body.get("error") or "error")[:100]
            if code == "ratelimited":
                # Some methods say so in the body rather than with a 429.
                rate_limited += 1
                if rate_limited > _MAX_RATE_LIMIT_WAITS:
                    raise SlackError(method, "still rate limited", retryable=True)
                self._sleep(float(response.headers.get("Retry-After") or 1.0))
                continue
            needed = body.get("needed")
            raise SlackError(
                method,
                code,
                retryable=code not in _REFUSALS,
                needed=str(needed)[:100] if isinstance(needed, str) else "",
            )

    def _note_time(self, response: httpx.Response) -> None:
        date = response.headers.get("Date")
        if not date:
            return
        with contextlib.suppress(TypeError, ValueError):
            self.server_time = email.utils.parsedate_to_datetime(date).timestamp()

    def _pages(self, method: str, key: str, params: dict[str, Any]) -> Iterator[Json]:
        """Every item of a cursor-paged list."""
        cursor = ""
        while True:
            page = {**params, "limit": PAGE}
            if cursor:
                page["cursor"] = cursor
            body = self.call(method, page)
            yield from items(body.get(key))
            cursor = str(obj(body.get("response_metadata")).get("next_cursor") or "")
            if not cursor:
                return

    def team(self) -> Json:
        """Who the token is: `team_id`, `team`, `user_id` and `bot_id`, and the
        workspace's `url`."""
        return self.call("auth.test")

    def channels(self) -> Iterator[Json]:
        """Public channels, and the private ones the app is in.

        An app without `groups:read` can't list private channels; Slack then
        refuses the whole call, so the public ones are listed on their own.
        """
        params = {
            "types": "public_channel,private_channel",
            "exclude_archived": "false",
        }
        try:
            yield from list(self._pages("conversations.list", "channels", params))
        except SlackError as error:
            if error.code != "missing_scope" or error.needed != "groups:read":
                raise
            yield from self._pages(
                "conversations.list",
                "channels",
                {**params, "types": "public_channel"},
            )

    def channel(self, channel_id: str) -> Json | None:
        """A channel, or None if it's gone or the app can't see it."""
        try:
            return obj(
                self.call("conversations.info", {"channel": channel_id}).get("channel")
            )
        except SlackError as error:
            if error.code == "channel_not_found":
                return None
            raise

    def file(self, url: str) -> bytes:
        """A shared file's bytes, from its `url_private`. Needs `files:read`.

        Raises:
            FileUnavailable: it couldn't be downloaded, or isn't kept by Slack: a
                file shared from elsewhere has a link there, and the token is
                never sent to another host.
        """
        try:
            parsed = httpx.URL(url)
        except httpx.InvalidURL:
            raise FileUnavailable("its download link isn't a URL") from None
        if parsed.scheme != "https" or not parsed.host.endswith(".slack.com"):
            raise FileUnavailable("it isn't stored in Slack")
        response = download(self._http, url, sleep=self._sleep)
        if response.headers["Content-Type"].startswith("text/html"):
            # What Slack answers, with a 200, to a token that can't read files.
            raise FileUnavailable(
                "Slack sent a sign-in page instead; does the app have files:read?"
            )
        return response.content

    def users(self) -> Iterator[Json]:
        """Every account in the workspace, deactivated ones too."""
        return self._pages("users.list", "members", {})

    def user(self, user_id: str) -> Json | None:
        """One account, or None when Slack doesn't know it (another workspace's)."""
        try:
            return obj(self.call("users.info", {"user": user_id}).get("user"))
        except SlackError as error:
            if error.code in ("user_not_found", "missing_scope"):
                return None
            raise

    def bot(self, bot_id: str) -> Json | None:
        """An integration's bot, for the name of what it posts."""
        try:
            return obj(self.call("bots.info", {"bot": bot_id}).get("bot"))
        except SlackError as error:
            if error.code in ("bot_not_found", "missing_scope"):
                return None
            raise

    def history(
        self, channel_id: str, *, oldest: str | None = None, latest: str | None = None
    ) -> Iterator[Json]:
        """A channel's messages, newest first: its replies aren't among them,
        except those also sent to the channel.

        `oldest` and `latest` bound it, both exclusive.
        """
        params: dict[str, Any] = {"channel": channel_id, "inclusive": "false"}
        if oldest is not None:
            params["oldest"] = oldest
        if latest is not None:
            params["latest"] = latest
        return self._pages("conversations.history", "messages", params)

    def replies(
        self, channel_id: str, thread_ts: str, *, oldest: str | None = None
    ) -> Iterator[Json]:
        """A thread's messages, oldest first, its parent first of all."""
        params: dict[str, Any] = {"channel": channel_id, "ts": thread_ts}
        if oldest is not None:
            params["oldest"] = oldest
        return self._pages("conversations.replies", "messages", params)

    def newest_ts(self, channel_id: str) -> str | None:
        """The `ts` of a channel's newest message; None when it has none."""
        body = self.call("conversations.history", {"channel": channel_id, "limit": 1})
        messages = items(body.get("messages"))
        return str(messages[0]["ts"]) if messages else None
