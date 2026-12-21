"""Following a workspace: catch-up from a position, live events, cursors, restarts."""

import datetime
import json
import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

import httpx
import pytest
from honcho_slack.follow import (
    REPLY_LOOKBACK,
    Follower,
    SocketModeEvents,
    _Refused,  # pyright: ignore[reportPrivateUsage]
)
from honcho_slack.mapping import ts_time
from honcho_slack.source import SOURCE

from .fakes import TEAM, FakeSlack
from .fakes import message as msg


@dataclass
class Flushed:
    settled: set[str] = field(default_factory=set)
    held: set[str] = field(default_factory=set)
    error: str | None = None


class FakeSink:
    """The CLI's follow sink, with the sending faked: what was sent, held, saved."""

    def __init__(self, position: dict[str, Any] | None = None) -> None:
        self.stop: threading.Event = threading.Event()
        self.window: datetime.timedelta = datetime.timedelta(hours=1)
        self.state: dict[str, Any] | None = position
        self.pending: list[dict[str, Any]] = []
        self.sent: list[dict[str, Any]] = []
        self.context_ids: list[str] = []
        self.containers: list[str] = []
        self.saved: list[tuple[dict[str, Any], str | None]] = []
        self.held: set[str] = set()
        self.failing: int = 0

    def container(self, name: str) -> None:
        self.containers.append(name)

    def record(self, record: Mapping[str, Any]) -> None:
        self.pending.append(dict(record))

    def context(self, record: Mapping[str, Any]) -> None:
        self.context_ids.append(str(record["source_id"]))

    def flush(self, *, live: bool = True) -> Flushed:
        _ = live
        if self.failing:
            self.failing -= 1
            return Flushed(error="ServerError: 503")
        ready = [r for r in self.pending if r["source_id"] not in self.held]
        self.pending = [r for r in self.pending if r["source_id"] in self.held]
        self.sent.extend(ready)
        return Flushed(
            settled={str(r["source_id"]) for r in ready},
            held={str(r["source_id"]) for r in self.pending},
        )

    def position(self, instance: str) -> dict[str, Any] | None:
        assert instance == TEAM
        return self.state

    def save_position(
        self,
        instance: str,
        position: dict[str, Any],
        *,
        last_record_at: datetime.datetime | None = None,
        error: str | None = None,
    ) -> bool:
        assert instance == TEAM
        _ = last_record_at
        self.state = position
        self.saved.append((position, error))
        return True

    def ids(self) -> list[str]:
        return [str(r["source_id"]) for r in self.sent]

    def cursors(self) -> dict[str, str]:
        assert self.state is not None
        return dict(self.state["channels"])


Step = dict[str, Any] | Callable[[], None] | str


class Script:
    """Live events from a list: events, actions between them, `"overflow"`.

    When the list runs out, it asks the follower to stop.
    """

    def __init__(self, sink: FakeSink, steps: Iterable[Step]) -> None:
        self.sink: FakeSink = sink
        self.steps: list[Step] = list(steps)
        self.overflow: bool = False
        self.queued: list[dict[str, Any]] = []
        self.fail: str | None = None
        self.closed: bool = False

    def start(self) -> None:
        pass

    def get(self, timeout: float) -> dict[str, Any] | None:
        _ = timeout
        while self.steps:
            step = self.steps.pop(0)
            if step == "overflow":
                self.overflow = True
                return None
            if callable(step):
                step()
                continue
            assert isinstance(step, dict)
            return step
        self.sink.stop.set()
        return None

    def take_overflow(self) -> bool:
        overflow, self.overflow = self.overflow, False
        return overflow

    def drain(self) -> list[dict[str, Any]]:
        drained, self.queued = self.queued, []
        return drained

    def failure(self) -> str | None:
        return self.fail

    def close(self) -> None:
        self.closed = True


HELLO: dict[str, Any] = {"type": "hello"}


def ev(kind: str, **data: Any) -> dict[str, Any]:
    return {"type": "event", "event": {"type": kind, **data}}


def posted(channel: str, message: dict[str, Any]) -> dict[str, Any]:
    return ev("message", channel=channel, **message)


class Clock:
    def __init__(self) -> None:
        self.now: float = 0.0

    def __call__(self) -> float:
        return self.now


def follow(
    fake: FakeSlack,
    sink: FakeSink,
    steps: Iterable[Step],
    *,
    channel_ids: set[str] | None = None,
) -> tuple[Follower, Script]:
    script = Script(sink, steps)
    with fake.client() as client:
        follower = Follower(
            client, sink, script, channel_ids=channel_ids, clock=Clock()
        )
        follower.run()
    return follower, script


def sid(channel: str, ts: str) -> str:
    return f"{channel}:{ts}"


DEV_HISTORY = [
    sid("C1DEV", ts)
    for ts in (
        "1000.000100",
        "1001.500000",
        "1002.000100",
        "1003.000100",
        "1004.000100",
    )
]


def test_first_run_reads_the_history_then_follows_live() -> None:
    fake, sink = FakeSlack(), FakeSink()
    live = msg("1010.000100", "U2MAYA", "after the catch-up")

    follow(fake, sink, [HELLO, posted("C1DEV", live)])

    # #dev's history with its thread's replies (the join notice is skipped),
    # then the live message. #leads is private and not named: left out.
    assert sink.ids() == [*DEV_HISTORY, sid("C1DEV", "1010.000100")]
    assert sink.cursors() == {"C1DEV": "1010.000100"}
    assert sink.containers[0] == "#dev"


def test_nothing_is_read_before_the_connection_says_hello() -> None:
    fake, sink = FakeSlack(), FakeSink()

    follow(fake, sink, [])

    assert sink.sent == []
    assert "conversations.history" not in fake.calls


def test_a_restart_carries_on_from_the_saved_position() -> None:
    fake = FakeSlack()
    sink = FakeSink({"channels": {"C1DEV": "1002.000100"}})

    follow(fake, sink, [HELLO])

    assert sink.ids() == [sid("C1DEV", "1003.000100"), sid("C1DEV", "1004.000100")]
    # What came before the position is read again only as the bot filter's context.
    assert sid("C1DEV", "1000.000100") in sink.context_ids
    assert sid("C1DEV", "1003.000100") not in sink.context_ids
    assert sink.cursors() == {"C1DEV": "1004.000100"}


def test_a_catch_up_finds_new_replies_in_a_thread_started_before_the_position() -> None:
    fake = FakeSlack()
    # The thread's parent is two days older than the position, inside the lookback.
    parent_ts = "1000.000100"
    position = Decimal("1004.000100") + 2 * 86_400
    reply_ts = f"{position + 60:.6f}"
    fake.history["C1DEV"][0]["latest_reply"] = reply_ts
    fake.replies[("C1DEV", parent_ts)].append(
        msg(
            reply_ts,
            "U1JESS",
            "Still on it",
            thread_ts=parent_ts,
            parent_user_id="U1JESS",
        )
    )
    sink = FakeSink({"channels": {"C1DEV": f"{position:.6f}"}})

    follow(fake, sink, [HELLO])

    assert sink.ids() == [sid("C1DEV", reply_ts)]
    [reply] = sink.sent
    assert reply["metadata"]["reply_to"] == sid("C1DEV", parent_ts)
    assert datetime.timedelta(days=2) <= REPLY_LOOKBACK


def test_edits_send_the_current_message_and_deletes_send_deletes() -> None:
    fake, sink = FakeSlack(), FakeSink({"channels": {"C1DEV": "1004.000100"}})
    edited = msg(
        "1004.000100",
        "U1JESS",
        "Lunch at noon?",
        edited={"user": "U1JESS", "ts": "1020.000000"},
    )
    before = msg("1003.000100", "U2MAYA", "Same here, also in the channel")
    preview = {
        **before,
        "attachments": [{"from_url": "https://example.com", "text": "A page"}],
    }
    tombstone = msg("1000.000100", None, "", subtype="tombstone")

    follower, _ = follow(
        fake,
        sink,
        [
            HELLO,
            posted("C1DEV", {"subtype": "message_changed", "message": edited}),
            # A change with no edit is a link preview: nothing to send.
            posted(
                "C1DEV",
                {
                    "subtype": "message_changed",
                    "message": preview,
                    "previous_message": before,
                },
            ),
            posted(
                "C1DEV", {"subtype": "message_deleted", "deleted_ts": "1002.000100"}
            ),
            # A thread's parent deleted under its replies leaves a tombstone.
            posted("C1DEV", {"subtype": "message_changed", "message": tombstone}),
        ],
    )

    [edit, *deletes] = sink.sent
    assert (edit["source_id"], edit["content"]) == (
        sid("C1DEV", "1004.000100"),
        "Lunch at noon?",
    )
    assert edit["revised_at"] is not None
    assert [(d["op"], d["source_id"]) for d in deletes] == [
        ("delete", sid("C1DEV", "1002.000100")),
        ("delete", sid("C1DEV", "1000.000100")),
    ]
    assert all(d["source_instance"] == TEAM for d in deletes)
    assert (follower.stats.edits, follower.stats.deletes) == (1, 2)


def test_an_app_rewriting_its_message_is_an_edit_even_without_an_edit_time() -> None:
    fake, sink = FakeSlack(), FakeSink({"channels": {"C1DEV": "1004.000100"}})
    before = msg("1004.000100", "U9CI", "deploy running", bot_id="B1")
    after = {**before, "text": "deploy passed"}

    follow(
        fake,
        sink,
        [
            HELLO,
            posted(
                "C1DEV",
                {
                    "subtype": "message_changed",
                    "message": after,
                    "previous_message": before,
                    "event_ts": "1030.000200",
                },
            ),
        ],
    )

    [edit] = sink.sent
    assert (edit["source_id"], edit["content"]) == (
        sid("C1DEV", "1004.000100"),
        "deploy passed",
    )
    assert edit["revised_at"] == ts_time("1030.000200").isoformat()


def test_a_live_reply_is_a_record_in_its_channel() -> None:
    fake, sink = FakeSlack(), FakeSink({"channels": {"C1DEV": "1004.000100"}})
    reply = msg(
        "1011.000100",
        "U1JESS",
        "Merged",
        thread_ts="1000.000100",
        parent_user_id="U1JESS",
    )

    follow(fake, sink, [HELLO, posted("C1DEV", reply)])

    [record] = sink.sent
    assert record["metadata"]["thread"] == sid("C1DEV", "1000.000100")
    assert record["container"] == {"id": "C1DEV", "name": "dev"}


def test_a_held_record_keeps_the_cursor_behind_it() -> None:
    fake, sink = FakeSlack(), FakeSink()
    sink.held = {sid("C1DEV", "1002.000100")}

    follow(fake, sink, [HELLO])

    # The deploy bot's record waits for a person; the cursor stays before it.
    assert sid("C1DEV", "1002.000100") not in sink.ids()
    assert Decimal(sink.cursors()["C1DEV"]) < Decimal("1002.000100")
    assert Decimal(sink.cursors()["C1DEV"]) >= Decimal("1001.500000")


def test_dropped_events_are_caught_up_from_history_keeping_deletes() -> None:
    fake, sink = FakeSlack(), FakeSink({"channels": {"C1DEV": "1004.000100"}})
    late = msg("1012.000100", "U2MAYA", "posted while the queue was full")
    script_steps: list[Step] = [HELLO]

    def overflow() -> None:
        fake.history["C1DEV"].append(late)
        script.queued = [
            posted("C1DEV", late),
            posted(
                "C1DEV", {"subtype": "message_deleted", "deleted_ts": "1003.000100"}
            ),
            # A thread parent's tombstone is a delete reported as a change.
            posted(
                "C1DEV",
                {
                    "subtype": "message_changed",
                    "message": msg("1002.000100", None, "", subtype="tombstone"),
                },
            ),
        ]

    script_steps += [overflow, "overflow"]
    script = Script(sink, script_steps)
    with fake.client() as client:
        follower = Follower(client, sink, script, clock=Clock())
        follower.run()

    assert sid("C1DEV", "1012.000100") in sink.ids()
    deletes = [r for r in sink.sent if r.get("op") == "delete"]
    assert [d["source_id"] for d in deletes] == [
        sid("C1DEV", "1003.000100"),
        sid("C1DEV", "1002.000100"),
    ]
    assert follower.stats.catch_ups == 2
    assert sink.cursors() == {"C1DEV": "1012.000100"}


def test_joining_a_public_channel_follows_it_from_its_start() -> None:
    fake, sink = FakeSlack(), FakeSink({"channels": {"C1DEV": "1004.000100"}})
    fake.history["C2RANDOM"] = [msg("1000.000900", "U2MAYA", "hello random")]

    def joined() -> None:
        fake.channels[1]["is_member"] = True

    follower, _ = follow(
        fake,
        sink,
        [
            HELLO,
            # Someone else joining changes nothing.
            ev("member_joined_channel", channel="C2RANDOM", user="U2MAYA"),
            joined,
            ev("member_joined_channel", channel="C2RANDOM", user="U0APP"),
        ],
    )

    assert sink.ids() == [sid("C2RANDOM", "1000.000900")]
    assert set(follower.containers) == {"C1DEV", "C2RANDOM"}
    assert sink.cursors()["C2RANDOM"] == "1000.000900"


def test_joining_a_private_channel_follows_it_only_when_named() -> None:
    fake, sink = FakeSlack(), FakeSink({"channels": {"C1DEV": "1004.000100"}})

    follower, _ = follow(
        fake,
        sink,
        [HELLO, ev("member_joined_channel", channel="G1LEADS", user="U0APP")],
    )

    assert "G1LEADS" not in follower.containers
    assert sink.sent == []


def test_a_renamed_channel_keeps_being_followed_under_its_new_name() -> None:
    fake, sink = FakeSlack(), FakeSink({"channels": {"C1DEV": "1004.000100"}})
    live = msg("1013.000100", "U2MAYA", "new name")

    follow(
        fake,
        sink,
        [
            HELLO,
            ev("channel_rename", channel={"id": "C1DEV", "name": "engineering"}),
            posted("C1DEV", live),
        ],
    )

    [record] = sink.sent
    assert record["container"] == {"id": "C1DEV", "name": "engineering"}


def test_a_private_channel_renamed_or_left_is_handled_like_a_public_one() -> None:
    fake, sink = FakeSlack(), FakeSink({"channels": {"C1DEV": "1004.000100"}})

    follower, _ = follow(
        fake,
        sink,
        [
            HELLO,
            ev("group_rename", channel={"id": "C1DEV", "name": "engineering"}),
            posted("C1DEV", msg("1013.000100", "U2MAYA", "new name")),
            ev("group_left", channel="C1DEV"),
            posted("C1DEV", msg("1014.000100", "U2MAYA", "not seen")),
        ],
    )

    [record] = sink.sent
    assert record["container"] == {"id": "C1DEV", "name": "engineering"}
    assert "C1DEV" not in follower.containers


def test_a_channel_the_app_left_is_no_longer_followed() -> None:
    fake, sink = FakeSlack(), FakeSink({"channels": {"C1DEV": "1004.000100"}})

    follower, _ = follow(
        fake,
        sink,
        [
            HELLO,
            ev("channel_left", channel="C1DEV"),
            posted("C1DEV", msg("1014.000100", "U2MAYA", "not seen")),
        ],
    )

    assert sink.sent == []
    assert follower.containers == {}
    # Its cursor is kept, for when the app is added back.
    assert sink.cursors() == {"C1DEV": "1004.000100"}


def test_records_wait_while_honcho_is_failing() -> None:
    fake, sink = FakeSlack(), FakeSink()
    sink.failing = 1

    follow(fake, sink, [HELLO])

    # The first flush failed; nothing was lost, and the next one sent it all.
    assert sink.ids() == DEV_HISTORY
    assert sink.cursors() == {"C1DEV": "1004.000100"}


def test_a_lost_connection_stops_with_its_reason_saved() -> None:
    fake, sink = FakeSlack(), FakeSink()
    script_steps: list[Step] = [HELLO]

    def lose() -> None:
        script.fail = "Slack refused the app-level token (invalid_auth)"

    # One more event after it, so the follower looks again before the script ends.
    script_steps += [lose, ev("channel_rename", channel={"id": "C9", "name": "x"})]
    script = Script(sink, script_steps)
    with fake.client() as client, pytest.raises(SystemExit, match="app-level token"):
        Follower(client, sink, script, clock=Clock()).run()
    assert script.closed
    assert sink.saved[-1][1] == "Slack refused the app-level token (invalid_auth)"


def test_a_refused_token_at_the_start_stops_before_connecting() -> None:
    fake, sink = FakeSlack(), FakeSink()
    fake.refuse["auth.test"] = "invalid_auth"
    script = Script(sink, [HELLO])
    with fake.client() as client, pytest.raises(SystemExit, match="refused the token"):
        Follower(client, sink, script, clock=Clock()).run()


def test_a_named_channel_the_app_isnt_in_stops_at_the_start() -> None:
    fake, sink = FakeSlack(), FakeSink()
    script = Script(sink, [HELLO])
    with fake.client() as client, pytest.raises(SystemExit, match="isn't in #random"):
        Follower(client, sink, script, channel_ids={"C2RANDOM"}, clock=Clock()).run()


def test_follow_needs_the_cli_follow_sink_and_an_app_token(tmp_path: Any) -> None:
    bot = tmp_path / "bot"
    bot.write_text("xoxb-test\n")
    app = tmp_path / "app"
    app.write_text("xoxb-not-an-app-token\n")

    class PlainSink:
        def container(self, name: str) -> None:
            _ = name

        def record(self, record: Mapping[str, Any]) -> None:
            _ = record

    with pytest.raises(SystemExit, match="needs `honcho ingest from slack --follow`"):
        SOURCE.main(["--token-file", str(bot), "--follow"], PlainSink())
    with pytest.raises(SystemExit, match="needs --app-token-file"):
        SOURCE.main(["--token-file", str(bot), "--follow"], FakeSink())
    with pytest.raises(SystemExit, match="app-level token"):
        SOURCE.main(
            ["--token-file", str(bot), "--follow", "--app-token-file", str(app)],
            FakeSink(),
        )
    with pytest.raises(SystemExit, match="goes with --follow"):
        SOURCE.main(
            ["--token-file", str(bot), "--app-token-file", str(app)], PlainSink()
        )
    assert SOURCE.follows


# Socket Mode ----------------------------------------------------------------------


def envelope(kind: str, **payload: Any) -> str:
    return json.dumps({"type": kind, "envelope_id": "E1", "payload": payload})


def test_socket_mode_acknowledges_envelopes_and_queues_followed_events() -> None:
    events = SocketModeEvents("xapp-test")

    assert events.receive(json.dumps({"type": "hello"})) == (None, False)
    message = {"type": "message", "channel": "C1DEV", "ts": "1.0", "text": "hi"}
    ack, reconnect = events.receive(envelope("events_api", event=message))
    assert (json.loads(ack or "{}"), reconnect) == ({"envelope_id": "E1"}, False)
    # An event the follower doesn't read is still acknowledged.
    ack, _ = events.receive(envelope("events_api", event={"type": "reaction_added"}))
    assert ack is not None
    assert events.receive(json.dumps({"type": "disconnect"})) == (None, True)
    assert events.receive("not json") == (None, False)

    assert [e["type"] for e in events.drain()] == ["hello", "event"]


def test_socket_mode_drops_events_past_its_queue_and_says_so() -> None:
    events = SocketModeEvents("xapp-test", size=1)
    message = {"type": "message", "channel": "C1DEV", "ts": "1.0", "text": "hi"}

    events.receive(envelope("events_api", event=message))
    events.receive(envelope("events_api", event=message))

    assert events.take_overflow()
    assert not events.take_overflow()
    assert len(events.drain()) == 1


def _opening(answer: dict[str, Any]) -> SocketModeEvents:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/apps.connections.open")
        assert request.headers["Authorization"] == "Bearer xapp-test"
        return httpx.Response(200, json=answer)

    return SocketModeEvents("xapp-test", transport=httpx.MockTransport(handle))


def test_socket_mode_opens_a_connection_with_the_app_token() -> None:
    events = _opening({"ok": True, "url": "wss://example.test/link"})
    assert events._open_url() == "wss://example.test/link"  # pyright: ignore[reportPrivateUsage]


def test_socket_mode_stops_for_good_on_a_refused_app_token() -> None:
    events = _opening({"ok": False, "error": "not_allowed_token_type"})
    with pytest.raises(_Refused):
        events._open_url()  # pyright: ignore[reportPrivateUsage]

    events = _opening({"ok": False, "error": "invalid_auth"})
    events._run()  # pyright: ignore[reportPrivateUsage]
    assert "refused the app-level token" in (events.failure() or "")


def test_a_catch_up_reads_only_up_to_when_it_began() -> None:
    fake = FakeSlack()
    sink = FakeSink()
    # Posted while the threads are being read: newer than the catch-up's start,
    # so the live events bring it, never the catch-up.
    late_reply = msg(
        "2001.000100",
        "U1JESS",
        "and a reply",
        thread_ts="1000.000100",
        parent_user_id="U1JESS",
    )
    original = fake.handle

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("conversations.replies"):
            fake.replies[("C1DEV", "1000.000100")].append(late_reply)
            fake.history["C1DEV"][0]["latest_reply"] = "2001.000100"
        return original(request)

    fake.handle = handle
    script = Script(sink, [HELLO])
    with fake.client() as client:
        Follower(client, sink, script, clock=Clock(), wall=lambda: 1500.0).run()

    assert sid("C1DEV", "2001.000100") not in sink.ids()
    assert Decimal(sink.cursors()["C1DEV"]) <= Decimal("1500")


def test_a_reconnect_follows_channels_joined_while_disconnected() -> None:
    fake, sink = FakeSlack(), FakeSink({"channels": {"C1DEV": "1004.000100"}})
    fake.history["C2RANDOM"] = [msg("1000.000900", "U2MAYA", "hello random")]

    def joined_while_away() -> None:
        fake.channels[1]["is_member"] = True

    follower, _ = follow(fake, sink, [HELLO, joined_while_away, HELLO])

    assert sink.ids() == [sid("C2RANDOM", "1000.000900")]
    assert set(follower.containers) == {"C1DEV", "C2RANDOM"}


def test_a_reconnect_stops_following_channels_left_while_disconnected() -> None:
    fake, sink = FakeSlack(), FakeSink({"channels": {"C1DEV": "1004.000100"}})

    def left_while_away() -> None:
        fake.channels[0]["is_member"] = False
        fake.history["C1DEV"].append(msg("1030.000100", "U2MAYA", "not read"))

    follower, _ = follow(fake, sink, [HELLO, left_while_away, HELLO])

    assert follower.containers == {}
    assert sink.sent == []


def test_reconnect_backoff_stays_capped_after_many_failures() -> None:
    from honcho_slack.follow import MAX_BACKOFF, backoff

    assert backoff(1) == 2.0
    assert backoff(5_000) == MAX_BACKOFF


def test_a_catch_up_reads_to_slacks_clock_when_this_ones_lags() -> None:
    fake, sink = FakeSlack(), FakeSink({"channels": {"C1DEV": "1004.000100"}})
    # Posted while the follower was down; this machine's clock says it's earlier.
    fake.history["C1DEV"].append(msg("1600.000100", "U2MAYA", "while away"))
    fake.now = 1700.0
    script = Script(sink, [HELLO])
    with fake.client() as client:
        Follower(client, sink, script, clock=Clock(), wall=lambda: 1500.0).run()

    assert sink.ids() == [sid("C1DEV", "1600.000100")]


def test_live_messages_wait_while_a_channels_history_is_unread() -> None:
    fake, sink = FakeSlack(), FakeSink({"channels": {"C1DEV": "1004.000100"}})
    fake.history["C1DEV"].append(msg("1050.000100", "U2MAYA", "from history"))
    fake.refuse["conversations.history"] = "fatal_error"
    clock = Clock()

    def recover() -> None:
        del fake.refuse["conversations.history"]
        clock.now += 61

    script = Script(
        sink,
        [
            HELLO,
            posted("C1DEV", msg("1060.000100", "U1JESS", "live")),
            recover,
            posted("C1DEV", msg("1070.000100", "U1JESS", "later")),
        ],
    )
    with fake.client() as client:
        Follower(client, sink, script, clock=clock).run()

    # History first, then what came live while it couldn't be read.
    assert sink.ids() == [
        sid("C1DEV", "1050.000100"),
        sid("C1DEV", "1060.000100"),
        sid("C1DEV", "1070.000100"),
    ]


def test_socket_mode_stops_for_good_on_an_app_token_missing_its_scope() -> None:
    events = _opening(
        {"ok": False, "error": "missing_scope", "needed": "connections:write"}
    )
    events._run()  # pyright: ignore[reportPrivateUsage]
    assert "refused the app-level token" in (events.failure() or "")


def test_a_message_is_settled_only_once_its_files_are() -> None:
    fake, sink = FakeSlack(), FakeSink()
    ts = "1010.000100"
    live = msg(ts, "U2MAYA", "the plan", files=[fake.share("F1", "plan.md", b"# P")])
    file_id = f"{sid('C1DEV', ts)}:file:F1"
    sink.held = {file_id}
    follow(fake, sink, [HELLO, posted("C1DEV", live)])

    assert sid("C1DEV", ts) in sink.ids()
    # A restart from here reads the message, and so its file, again.
    assert Decimal(sink.cursors()["C1DEV"]) < Decimal(ts)

    sink.held, sink.stop = set(), threading.Event()
    fake.history["C1DEV"].append(live)
    follower, _ = follow(fake, sink, [HELLO])
    assert file_id in sink.ids()
    assert sink.cursors()["C1DEV"] == ts
    assert follower.stats.files == 1


def test_a_deleted_or_edited_message_takes_its_files_with_it() -> None:
    fake, sink = FakeSlack(), FakeSink()
    ts = "1010.000100"
    files = [fake.share(fid, f"{fid}.md", b"text") for fid in ("F1", "F2")]
    live = msg(ts, "U2MAYA", "two files", files=files)
    edited = {**live, "files": files[1:], "edited": {"ts": "1011.000000"}}
    follow(
        fake,
        sink,
        [
            HELLO,
            posted("C1DEV", live),
            ev("message", channel="C1DEV", subtype="message_changed", message=edited),
            ev("message", channel="C1DEV", subtype="message_deleted", deleted_ts=ts),
        ],
    )

    parent = sid("C1DEV", ts)
    deleted = [r["source_id"] for r in sink.sent if r.get("op") == "delete"]
    assert deleted == [f"{parent}:file:F1", parent, f"{parent}:file:F2"]
    # The file still there wasn't downloaded again.
    assert len(fake.file_requests) == 2
