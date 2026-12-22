"""A message write whose reply is lost is stored once (#1294).

Creating messages isn't idempotent. The SDK retried a timed-out write twice and the plugin's writer sent it again,
so one turn Honcho had accepted ended up stored four times. Runs the real SDK over an in-memory server.
"""

import json
import threading
import time

import httpx
import pytest
from hermes_plugin_honcho import session as session_module
from hermes_plugin_honcho.client import HonchoClientConfig
from hermes_plugin_honcho.session import HonchoSession, HonchoSessionManager
from honcho import Honcho


class Server:
    """Stores messages like Honcho. ``faults`` holds one entry per coming write: what happens, and whether the
    messages are committed first."""

    def __init__(self):
        self.stored: list[dict] = []
        self.faults: list[tuple[object, bool]] = []
        self.writes = 0
        self.lookups_down = False

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path, body = request.url.path, json.loads(request.content or b"null")
        if path.endswith("/messages/list"):
            if self.lookups_down:
                raise httpx.ConnectError("down", request=request)
            want = (body or {}).get("filters", {}).get("metadata", {})
            items = [m for m in self.stored if want.items() <= m["metadata"].items()]
            return httpx.Response(
                200,
                json={
                    "items": items[:1],
                    "total": len(items),
                    "page": 1,
                    "size": 1,
                    "pages": 1,
                },
            )
        if path.endswith("/messages"):
            self.writes += 1
            fault, committed = self.faults.pop(0) if self.faults else (None, True)
            created = [self._message(m) for m in body["messages"]] if committed else []
            self.stored += created
            if isinstance(fault, int):
                return httpx.Response(fault, json={"detail": "refused"})
            if fault is not None:
                raise fault("lost", request=request)
            return httpx.Response(201, json=created)
        ident = body.get("id") if isinstance(body, dict) else None
        return httpx.Response(
            200,
            json={
                "id": ident or "x",
                "workspace_id": "ws",
                "metadata": {},
                "configuration": {},
                "created_at": "2026-01-01T00:00:00Z",
                "is_active": True,
            },
        )

    def _message(self, m: dict) -> dict:
        return {
            "id": f"m{len(self.stored)}",
            "content": m["content"],
            "peer_id": m["peer_id"],
            "session_id": "s",
            "workspace_id": "ws",
            "metadata": m.get("metadata") or {},
            "created_at": "2026-01-01T00:00:00Z",
            "token_count": 1,
        }

    @property
    def texts(self) -> list[str]:
        return [m["content"] for m in self.stored]


@pytest.fixture
def server():
    return Server()


@pytest.fixture
def manager(server, monkeypatch):
    client = Honcho(
        api_key="k",
        base_url="http://honcho.test",
        workspace_id="ws",
        http_client=httpx.Client(
            transport=httpx.MockTransport(server), base_url="http://honcho.test"
        ),
    )
    monkeypatch.setattr("honcho.http.client.time.sleep", lambda _s: None)
    monkeypatch.setattr(session_module, "get_honcho_client", lambda *a, **k: client)
    manager = HonchoSessionManager(
        honcho=client, config=HonchoClientConfig(api_key="k", workspace_id="ws")
    )
    manager._shutdown_begun = Waits()
    return manager


class Waits(threading.Event):
    """Records the retry waits instead of sitting through them."""

    def __init__(self):
        super().__init__()
        self.seconds: list[float] = []

    def wait(self, timeout=None):
        self.seconds.append(timeout)
        return self.is_set()


def _turn(session: HonchoSession, user: str = "hello", reply: str = "hi") -> None:
    session.add_message("user", user)
    session.add_message("assistant", reply)


@pytest.fixture
def session():
    s = HonchoSession("k", "alice", "hermes", "s")
    _turn(s)
    return s


@pytest.mark.parametrize(
    "fault, settled_at_once",
    [
        (httpx.ReadTimeout, False),
        (httpx.ReadError, True),
        (httpx.RemoteProtocolError, True),
        (502, True),
    ],
)
def test_a_write_honcho_stored_before_the_reply_was_lost_is_not_resent(
    server, manager, session, fault, settled_at_once
):
    server.faults = [(fault, True)]

    assert manager._flush_session(session) is settled_at_once
    assert manager._flush_session(session) is True

    assert server.texts == ["hello", "hi"]
    assert server.writes == 1
    assert all(m["_synced"] for m in session.messages)


def test_the_background_writer_leaves_one_copy(server, manager, session, monkeypatch):
    monkeypatch.setattr(session_module.time, "sleep", lambda _s: None)
    server.faults = [(httpx.ReadTimeout, True)]

    manager.save(session)
    manager.shutdown()

    assert server.texts == ["hello", "hi"]


def test_a_timed_out_write_honcho_never_stored_is_resent_once(server, manager, session):
    server.faults = [(httpx.ReadTimeout, False)]

    assert manager._flush_session(session) is False
    assert server.writes == 1
    assert manager._flush_session(session) is True

    assert server.texts == ["hello", "hi"]


def test_an_earlier_identical_turn_is_not_mistaken_for_the_lost_one(
    server, manager, session
):
    assert manager._flush_session(session) is True
    _turn(session)
    server.faults = [(httpx.ReadTimeout, False)]

    manager._flush_session(session)
    assert manager._flush_session(session) is True

    assert server.texts == ["hello", "hi"] * 2


def test_a_new_turn_is_sent_without_the_stored_one(server, manager, session):
    server.faults = [(httpx.ReadTimeout, True)]
    manager._flush_session(session)
    _turn(session, "second", "reply")

    assert manager._flush_session(session) is True

    assert server.texts == ["hello", "hi", "second", "reply"]


def test_nothing_is_resent_while_honcho_cannot_be_asked(server, manager, session):
    server.faults = [(httpx.ReadTimeout, True)]
    manager._flush_session(session)
    server.lookups_down = True

    assert manager._flush_session(session) is False
    assert server.writes == 1

    server.lookups_down = False
    assert manager._flush_session(session) is True
    assert server.texts == ["hello", "hi"]


@pytest.mark.parametrize("fault", [429, httpx.ConnectError])
def test_a_refused_write_is_resent_without_asking(server, manager, session, fault):
    server.faults = [(fault, False)]
    server.lookups_down = True

    assert manager._flush_session(session) is True

    assert server.texts == ["hello", "hi"]


@pytest.mark.parametrize("fault", [429, 503, httpx.ConnectError, httpx.ReadError])
def test_the_last_turn_survives_brief_failures_as_hermes_exits(
    server, manager, session, fault
):
    """`chat -q` exits right after its only turn, so no later flush would save it."""
    server.faults = [(fault, False)] * 2
    manager._shutting_down = True

    manager.save(session)

    assert server.texts == ["hello", "hi"]


def test_a_write_honcho_rejects_is_not_retried_within_the_flush(
    server, manager, session
):
    server.faults = [(422, False)]

    assert manager._flush_session(session) is False
    assert server.writes == 1


def test_no_retry_starts_past_the_shutdown_deadline(server, manager, session):
    """Hermes gives the exit flush a fixed budget, which other sessions' writes share."""
    waits = manager._shutdown_begun.seconds
    server.faults = [(503, False)] * 9
    manager._cache[session.key] = session

    manager.flush_all(timeout=0.4)
    assert (server.writes, waits) == (1, [])

    manager.flush_all(timeout=30)
    assert (server.writes, waits) == (4, [0.5, 1.0])


def test_shutdown_ends_the_background_writers_retry_wait(
    server, manager, session, monkeypatch
):
    """The writer holds the session's lock while it waits, and the exit flush needs that lock."""
    monkeypatch.undo()
    monkeypatch.setattr(
        session_module, "get_honcho_client", lambda *a, **k: manager._honcho
    )
    monkeypatch.setattr(session_module, "_WRITE_RETRY_DELAYS", (20.0, 20.0))
    manager._shutdown_begun = threading.Event()
    manager._cache[session.key] = session
    server.faults = [(503, False)]

    manager.save(session)
    deadline = time.monotonic() + 5
    while not server.writes and time.monotonic() < deadline:
        time.sleep(0.01)
    started = time.monotonic()
    manager.shutdown(timeout=5)

    assert time.monotonic() - started < 3
    assert server.texts == ["hello", "hi"]


def test_retries_within_a_flush_are_bounded(server, manager, session):
    server.faults = [(503, False)] * 9

    assert manager._flush_session(session) is False
    assert server.writes == 3


def test_only_message_writes_lose_the_sdk_retries(server, manager, session):
    manager._flush_session(session)

    assert manager.honcho._http.max_retries > 0
