"""A fake Slack Web API, served the way Slack pages it, for the tests."""

import email.utils
from decimal import Decimal
from typing import Any, final
from urllib.parse import parse_qs

import httpx
from honcho_slack.client import SlackClient

TEAM = "T0TEAM"


def user(uid: str, name: str, **extra: Any) -> dict[str, Any]:
    profile = extra.pop("profile", {})
    return {"id": uid, "name": name, "profile": profile, **extra}


def message(ts: str, uid: str | None, text: str, **extra: Any) -> dict[str, Any]:
    found: dict[str, Any] = {"type": "message", "ts": ts, "text": text, **extra}
    if uid is not None:
        found["user"] = uid
    return found


JESS = user(
    "U1JESS",
    "jess",
    real_name="Jess Park",
    profile={
        "display_name": "jess",
        "real_name": "Jess Park",
        "email": "Jess@Team.example",
    },
)
MAYA = user("U2MAYA", "maya", profile={"real_name": "Maya Ortiz"})
CI = user("U9CI", "ci-bot", is_bot=True, profile={"real_name": "CI"})


@final
class FakeSlack:
    """Channels, people and messages, served the way Slack pages them."""

    def __init__(self, page: int = 2) -> None:
        self.page = page
        self.calls: list[str] = []
        self.rate_limit_next: set[str] = set()
        self.refuse: dict[str, str] = {}
        # Slack's clock, sent as each answer's Date header; None sends none.
        self.now: float | None = None
        self.users: list[dict[str, Any]] = [JESS, MAYA, CI]
        self.other_users: dict[str, dict[str, Any]] = {}
        self.bots: dict[str, dict[str, Any]] = {
            "B1DEPLOY": {"id": "B1DEPLOY", "name": "deploys"}
        }
        # Shared files' bytes, by URL, and the requests made for them.
        self.files: dict[str, bytes] = {}
        self.file_requests: list[httpx.Request] = []
        self.channels: list[dict[str, Any]] = [
            {"id": "C1DEV", "name": "dev", "is_member": True},
            {"id": "C2RANDOM", "name": "random", "is_member": False},
            {"id": "G1LEADS", "name": "leads", "is_private": True, "is_member": True},
        ]
        self.history: dict[str, list[dict[str, Any]]] = {
            "C1DEV": [
                message(
                    "1000.000100",
                    "U1JESS",
                    "Morning <@U2MAYA>",
                    reply_count=2,
                    latest_reply="1003.000100",
                    thread_ts="1000.000100",
                ),
                message("1001.000100", "U2MAYA", "joined", subtype="channel_join"),
                message(
                    "1002.000100",
                    None,
                    "Deployed v2",
                    subtype="bot_message",
                    bot_id="B1DEPLOY",
                ),
                message(
                    "1003.000100",
                    "U2MAYA",
                    "Same here, also in the channel",
                    subtype="thread_broadcast",
                    thread_ts="1000.000100",
                    parent_user_id="U1JESS",
                ),
                message(
                    "1004.000100",
                    "U1JESS",
                    "Lunch?",
                    edited={"user": "U1JESS", "ts": "1005.000000"},
                ),
            ],
            "G1LEADS": [message("1000.000500", "U1JESS", "Plans for Q1")],
        }
        self.replies: dict[tuple[str, str], list[dict[str, Any]]] = {
            ("C1DEV", "1000.000100"): [
                message(
                    "1001.500000",
                    "U2MAYA",
                    "Morning! Shipping the parser",
                    thread_ts="1000.000100",
                    parent_user_id="U1JESS",
                ),
                message(
                    "1003.000100",
                    "U2MAYA",
                    "Same here, also in the channel",
                    subtype="thread_broadcast",
                    thread_ts="1000.000100",
                    parent_user_id="U1JESS",
                ),
            ]
        }

    def share(self, fid: str, name: str, body: bytes, **extra: Any) -> dict[str, Any]:
        """A file the fake workspace serves."""
        url = f"https://files.slack.com/files-pri/{TEAM}-{fid}/{name}"
        self.files[url] = body
        return {"id": fid, "name": name, "url_private": url, "size": len(body), **extra}

    def client(self) -> SlackClient:
        return SlackClient(
            "xoxb-test",
            transport=httpx.MockTransport(self.handle),
            sleep=lambda _seconds: None,
        )

    # Serving -------------------------------------------------------------------

    def handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.host != "slack.com":
            self.file_requests.append(request)
            body = self.files.get(str(request.url))
            if body is None:  # what Slack answers a token without files:read
                return httpx.Response(200, html="<html>Sign in</html>")
            return httpx.Response(200, content=body)
        method = request.url.path.rsplit("/", 1)[-1]
        params = {k: v[0] for k, v in parse_qs(request.url.query.decode()).items()}
        self.calls.append(method)
        if method in self.rate_limit_next:
            self.rate_limit_next.discard(method)
            return httpx.Response(429, headers={"Retry-After": "1"})
        if method in self.refuse:
            return httpx.Response(200, json={"ok": False, "error": self.refuse[method]})
        handler = {
            "auth.test": self._auth_test,
            "conversations.list": self._conversations_list,
            "conversations.info": self._conversations_info,
            "conversations.history": self._conversations_history,
            "conversations.replies": self._conversations_replies,
            "users.list": self._users_list,
            "users.info": self._users_info,
            "bots.info": self._bots_info,
        }[method]
        headers: dict[str, str] = {}
        if self.now is not None:
            headers["Date"] = email.utils.formatdate(self.now, usegmt=True)
        return httpx.Response(
            200, json={"ok": True, **handler(params)}, headers=headers
        )

    def _paged(
        self, key: str, found: list[dict[str, Any]], params: dict[str, str]
    ) -> dict[str, Any]:
        start = int(params.get("cursor") or 0)
        size = min(int(params.get("limit") or self.page), self.page)
        page = found[start : start + size]
        more = start + size < len(found)
        return {
            key: page,
            "has_more": more,
            "response_metadata": {"next_cursor": str(start + size) if more else ""},
        }

    def _auth_test(self, _params: dict[str, str]) -> dict[str, Any]:
        return {
            "team_id": TEAM,
            "team": "Team",
            "user_id": "U0APP",
            "bot_id": "B0APP",
            "url": "https://team.slack.com/",
        }

    def _conversations_list(self, params: dict[str, str]) -> dict[str, Any]:
        return self._paged("channels", self.channels, params)

    def _conversations_info(self, params: dict[str, str]) -> dict[str, Any]:
        for channel in self.channels:
            if channel["id"] == params["channel"]:
                return {"channel": channel}
        return {"ok": False, "error": "channel_not_found"}

    def _users_list(self, params: dict[str, str]) -> dict[str, Any]:
        return self._paged("members", self.users, params)

    def _users_info(self, params: dict[str, str]) -> dict[str, Any]:
        found = self.other_users.get(params["user"])
        return {"user": found} if found else {"ok": False, "error": "user_not_found"}

    def _bots_info(self, params: dict[str, str]) -> dict[str, Any]:
        found = self.bots.get(params["bot"])
        return {"bot": found} if found else {"ok": False, "error": "bot_not_found"}

    def _conversations_history(self, params: dict[str, str]) -> dict[str, Any]:
        found = [
            m
            for m in self.history.get(params["channel"], [])
            if _between(m["ts"], params.get("oldest"), params.get("latest"))
        ]
        # Thread replies aren't in a channel's history, except broadcasts.
        found.sort(key=lambda m: Decimal(m["ts"]), reverse=True)
        return self._paged("messages", found, params)

    def _conversations_replies(self, params: dict[str, str]) -> dict[str, Any]:
        key = (params["channel"], params["ts"])
        parent = [m for m in self.history.get(key[0], []) if m["ts"] == key[1]]
        if not parent:
            return {"ok": False, "error": "thread_not_found"}
        replies = [
            m
            for m in self.replies.get(key, [])
            if _between(m["ts"], params.get("oldest"), None)
        ]
        replies.sort(key=lambda m: Decimal(m["ts"]))
        return self._paged("messages", parent + replies, params)


def _between(ts: str, oldest: str | None, latest: str | None) -> bool:
    key = Decimal(ts)
    return (oldest is None or key > Decimal(oldest)) and (
        latest is None or key < Decimal(latest)
    )
