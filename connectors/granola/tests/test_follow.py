"""Following notes: polls since a watermark, edits, deletes, restarts."""

import datetime
import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from honcho.api_types import IngestRecord, IngestRecordDelete, parse_ingest_record
from honcho_granola.follow import GranolaFollower
from honcho_granola.source import SOURCE

from .fakes import (
    DELETED,
    KEY,
    WEEKLY_1_TURNS,
    FakeGranola,
    client_for,
    in_folder,
    line,
)

T0 = datetime.datetime(2026, 11, 20, 12, 0, tzinfo=datetime.UTC)
INSTANCE = "acme"
MARK = "2026-11-20T11:59:00Z"


class Steps(threading.Event):
    """The follower's stop: each wait between polls runs the next action; when
    they run out, it stops."""

    def __init__(self, actions: Iterable[Callable[[], None]]) -> None:
        super().__init__()
        self.actions: list[Callable[[], None]] = list(actions)

    def wait(self, timeout: float | None = None) -> bool:
        _ = timeout
        if self.actions:
            self.actions.pop(0)()
            return False
        self.set()
        return True


@dataclass
class Flushed:
    settled: set[str] = field(default_factory=set)
    held: set[str] = field(default_factory=set)
    error: str | None = None


class FakeSink:
    """The CLI's follow sink, with the sending faked."""

    def __init__(self, actions: Iterable[Callable[[], None]] = ()) -> None:
        self.steps: Steps = Steps(actions)
        self.stop: threading.Event = self.steps
        self.state: dict[str, Any] | None = None
        self.containers: list[str] = []
        self.pending: list[dict[str, Any]] = []
        self.sent: list[dict[str, Any]] = []
        self.saved: list[tuple[dict[str, Any], str | None]] = []
        self.failing: int = 0
        # Records held (a bot record waiting for a person) for this many flushes.
        self.holding: dict[str, int] = {}

    def container(self, name: str) -> None:
        self.containers.append(name)

    def record(self, record: Mapping[str, Any]) -> None:
        self.pending.append(dict(record))

    def flush(self, *, live: bool = True) -> Flushed:
        assert live
        if self.failing:
            self.failing -= 1
            return Flushed(error="ServerError: 503")
        flushed = Flushed()
        kept: list[dict[str, Any]] = []
        for record in self.pending:
            key = str(record["source_id"])
            if self.holding.get(key):
                self.holding[key] -= 1
                flushed.held.add(key)
                kept.append(record)
            else:
                self.sent.append(record)
                flushed.settled.add(key)
        self.pending = kept
        return flushed

    def position(self, instance: str) -> dict[str, Any] | None:
        assert instance == INSTANCE
        return self.state

    def save_position(
        self,
        instance: str,
        position: dict[str, Any],
        *,
        last_record_at: datetime.datetime | None = None,
        error: str | None = None,
    ) -> bool:
        assert instance == INSTANCE
        _ = last_record_at
        self.state = position
        self.saved.append((position, error))
        return True

    def ids(self) -> list[str]:
        return [str(r["source_id"]) for r in self.sent]


def follow(
    fake: FakeGranola,
    sink: FakeSink,
    *,
    times: Iterable[datetime.datetime] = (),
    since: str | None = None,
    transcripts: bool = False,
    folders: tuple[str, ...] = (),
) -> GranolaFollower:
    clock = iter([*times, *(T0 + datetime.timedelta(hours=h) for h in range(10, 20))])
    with client_for(fake) as client:
        follower = GranolaFollower(
            client,
            sink,
            instance=INSTANCE,
            since=since,
            transcripts=transcripts,
            folders=folders,
            now=lambda: next(clock),
        )
        follower.run()
    return follower


def test_the_first_poll_reads_everything_and_saves_a_watermark() -> None:
    fake = FakeGranola()
    sink = FakeSink()

    follow(fake, sink, times=[T0])

    created = sorted(r["source_id"] for r in sink.sent if r.get("op") != "delete")
    assert created == [
        "not_customer000001",
        "not_untitled000001",
        "not_weekly00000001",
        "not_weekly00000002",
    ]
    assert sink.state == {"updated_after": MARK}
    listed = [p for path, p in fake.requests if path == "/v1/notes"]
    assert "updated_after" not in listed[0]


def test_a_follower_keeps_only_the_named_folders() -> None:
    fake = FakeGranola()
    in_folder(fake, "not_weekly00000001", "Weekly sync")
    in_folder(fake, "not_customer000001", "Customer calls")
    sink = FakeSink()

    follow(fake, sink, times=[T0], folders=("Weekly sync",))

    created = sorted(r["source_id"] for r in sink.sent if r.get("op") != "delete")
    assert created == ["not_weekly00000001"]
    assert sink.state == {"updated_after": MARK}


def test_the_first_poll_reads_from_since_when_given() -> None:
    fake = FakeGranola()
    sink = FakeSink()

    follow(fake, sink, times=[T0], since="2026-11-05T18:00:00Z")

    created = sorted(r["source_id"] for r in sink.sent if r.get("op") != "delete")
    assert created == ["not_untitled000001", "not_weekly00000002"]


def test_a_restart_carries_on_from_the_saved_watermark() -> None:
    fake = FakeGranola()
    sink = FakeSink()
    sink.state = {"updated_after": "2026-11-05T18:00:00Z"}

    follow(fake, sink, times=[T0])

    listed = [p for path, p in fake.requests if path == "/v1/notes"]
    assert listed[-1]["updated_after"] == "2026-11-05T18:00:00Z"
    # Each series oldest first; the deleted note changed since then, so its
    # summary is deleted.
    assert sink.ids() == [
        "not_untitled000001",
        "not_weekly00000002",
        "not_deleted0000001",
    ]
    assert sink.sent[-1]["op"] == "delete"
    assert sink.state == {"updated_after": MARK}


def test_an_edited_note_is_sent_again_as_a_revision() -> None:
    fake = FakeGranola()
    sent_before: list[int] = []

    def edit() -> None:
        sent_before.append(len(sink.sent))
        edited = fake.notes["not_weekly00000001"]
        edited["summary_markdown"] = "## Decisions\n- Ship on Monday."
        edited["updated_at"] = "2026-11-20T12:30:00Z"

    sink = FakeSink([edit])
    follow(fake, sink, times=[T0, T0 + datetime.timedelta(hours=1)])

    second = sink.sent[sent_before[0] :]
    # Only the edited note: what was read again unchanged isn't resent.
    assert [r["source_id"] for r in second] == ["not_weekly00000001"]
    assert second[0]["revised_at"] == "2026-11-20T12:30:00.000Z"
    assert second[0]["content"].endswith("Ship on Monday.")
    assert sink.state == {"updated_after": "2026-11-20T12:59:00Z"}


def test_a_deleted_note_deletes_its_summary_and_the_turns_sent() -> None:
    fake = FakeGranola()
    sent_before: list[int] = []

    def delete() -> None:
        sent_before.append(len(sink.sent))
        gone = fake.notes["not_weekly00000001"]
        gone["deleted_at"] = gone["updated_at"] = "2026-11-20T12:30:00Z"

    sink = FakeSink([delete])
    follow(fake, sink, times=[T0, T0 + datetime.timedelta(hours=1)], transcripts=True)

    second = sink.sent[sent_before[0] :]
    assert [r["source_id"] for r in second] == [
        "not_weekly00000001",
        *WEEKLY_1_TURNS,
    ]
    assert {r["op"] for r in second} == {"delete"}
    assert {r["revised_at"] for r in second} == {"2026-11-20T12:30:00.000Z"}


def test_after_a_restart_a_deleted_notes_turns_are_counted_again() -> None:
    fake = FakeGranola()
    gone = fake.notes["not_weekly00000001"]
    gone["deleted_at"] = gone["updated_at"] = "2026-11-20T11:00:00Z"
    sink = FakeSink()
    sink.state = {"updated_after": "2026-11-20T10:00:00Z"}

    follow(fake, sink, times=[T0], transcripts=True)

    assert sink.ids() == [
        "not_weekly00000001",
        *WEEKLY_1_TURNS,
    ]


def test_the_watermark_waits_while_a_record_is_held() -> None:
    fake = FakeGranola()
    sink = FakeSink([lambda: None])
    sink.holding = {"not_customer000001": 1}

    follow(fake, sink, times=[T0, T0 + datetime.timedelta(hours=1)])

    # The first poll's records weren't all settled, so nothing was saved after
    # it; once the held record settles, the watermark moves to the poll that
    # read everything since the last one saved.
    assert sink.saved == [({"updated_after": "2026-11-20T12:59:00Z"}, None)]
    assert sink.ids().count("not_customer000001") == 1


def test_a_failed_send_keeps_the_watermark_until_it_settles() -> None:
    sink = FakeSink()
    sink.failing = 1

    follow(FakeGranola(), sink, times=[T0, T0])

    assert sink.saved[0][0] == {"updated_after": MARK}
    assert len(sink.ids()) == len(set(sink.ids()))


def test_a_failed_poll_is_reported_and_tried_again() -> None:
    fake = FakeGranola()
    sink = FakeSink()
    sink.state = {"updated_after": "2026-11-05T18:00:00Z"}
    fake.failing = {"not_weekly00000002"}

    def recover() -> None:
        fake.failing = set()

    sink.steps.actions = [recover]
    follow(fake, sink, times=[T0, T0 + datetime.timedelta(hours=1)])

    first_position, first_error = sink.saved[0]
    # A note that couldn't be read holds the watermark where it was.
    assert first_position == {"updated_after": "2026-11-05T18:00:00Z"}
    assert first_error is not None and "not_weekly00000002" in first_error
    assert "not_weekly00000002" in sink.ids()
    assert sink.saved[-1] == ({"updated_after": "2026-11-20T12:59:00Z"}, None)


def test_a_refused_key_stops_the_first_poll() -> None:
    fake = FakeGranola()
    fake.rate_limit_next = 0
    fake.refuse = 401

    with pytest.raises(SystemExit) as raised:
        follow(fake, FakeSink(), times=[T0])
    assert "refused" in str(raised.value)


def test_follow_needs_the_clis_follow_sink(tmp_path: Path) -> None:
    key_file = tmp_path / "key"
    key_file.write_text(KEY)

    class Plain:
        def container(self, name: str) -> None:
            del name

        def record(self, record: Mapping[str, Any]) -> None:
            del record

    with pytest.raises(SystemExit) as raised:
        SOURCE.main(["--key-file", str(key_file), "--follow"], Plain())
    assert "--follow needs" in str(raised.value)


def test_every_record_sent_is_a_valid_ingest_record() -> None:
    fake = FakeGranola()

    def delete() -> None:
        gone = fake.notes["not_weekly00000001"]
        gone["deleted_at"] = gone["updated_at"] = "2026-11-20T12:30:00Z"

    sink = FakeSink([delete])
    follow(fake, sink, times=[T0, T0 + datetime.timedelta(hours=1)], transcripts=True)

    parsed = [parse_ingest_record(r) for r in sink.sent]
    assert any(isinstance(r, IngestRecordDelete) for r in parsed)
    assert sum(isinstance(r, IngestRecord) for r in parsed) == 12


def test_a_turn_removed_from_a_transcript_is_deleted() -> None:
    fake = FakeGranola()
    sent_before: list[int] = []

    def shorten() -> None:
        sent_before.append(len(sink.sent))
        edited = fake.notes["not_weekly00000001"]
        edited["transcript"] = edited["transcript"][:-1]
        edited["updated_at"] = "2026-11-20T12:30:00Z"

    sink = FakeSink([shorten])
    follow(fake, sink, times=[T0, T0 + datetime.timedelta(hours=1)], transcripts=True)

    second = sink.sent[sent_before[0] :]
    deletes = [r["source_id"] for r in second if r.get("op") == "delete"]
    assert deletes == [WEEKLY_1_TURNS[-1]]


def test_a_transcript_that_shrinks_and_grows_never_reuses_a_deleted_turns_id() -> None:
    fake = FakeGranola()
    sent_at: list[int] = []

    def shorten() -> None:
        sent_at.append(len(sink.sent))
        edited = fake.notes["not_weekly00000001"]
        edited["transcript"] = edited["transcript"][:-1]
        edited["updated_at"] = "2026-11-20T12:30:00Z"

    def grow() -> None:
        sent_at.append(len(sink.sent))
        edited = fake.notes["not_weekly00000001"]
        edited["transcript"] = [
            *edited["transcript"],
            line("Back again.", "2026-11-03T10:05:00Z", source="microphone"),
        ]
        edited["updated_at"] = "2026-11-20T13:30:00Z"

    sink = FakeSink([shorten, grow])
    follow(
        fake,
        sink,
        times=[T0, T0 + datetime.timedelta(hours=1), T0 + datetime.timedelta(hours=2)],
        transcripts=True,
    )

    deleted = {
        r["source_id"]
        for r in sink.sent
        if r.get("op") == "delete" and r["source_id"].startswith("not_weekly")
    }
    grown = [r for r in sink.sent[sent_at[1] :] if r.get("op") != "delete"]
    turns = [r for r in grown if r["metadata"]["kind"] == "transcript"]
    assert deleted == {WEEKLY_1_TURNS[-1]}
    assert len(turns) == 1
    assert turns[0]["source_id"] not in deleted


def test_a_note_the_key_may_not_read_does_not_hold_the_watermark() -> None:
    fake = FakeGranola()
    fake.forbidden = {"not_customer000001"}
    sink = FakeSink()

    follow(fake, sink, times=[T0])

    assert "not_customer000001" not in sink.ids()
    assert sink.saved
    assert sink.saved[-1][0] == {"updated_after": MARK}
    assert sink.saved[-1][1] is None


def test_a_deleted_note_that_cant_be_read_still_has_its_summary_deleted() -> None:
    fake = FakeGranola()
    gone = fake.notes["not_weekly00000001"]
    gone["deleted_at"] = gone["updated_at"] = "2026-11-20T11:00:00Z"
    fake.forbidden = {"not_weekly00000001"}
    sink = FakeSink()
    sink.state = {"updated_after": "2026-11-20T10:00:00Z"}

    follow(fake, sink, times=[T0], transcripts=True)

    assert "not_weekly00000001" in sink.ids()
    assert sink.saved[-1][0] == {"updated_after": MARK}


def test_the_first_poll_deletes_notes_deleted_since_an_earlier_import() -> None:
    # An import without --follow saves no position, so the first poll can't
    # tell what's already in Honcho: a note deleted since is deleted anyway.
    fake = FakeGranola()
    sink = FakeSink([])
    follow(fake, sink, times=[T0])

    deletes = [r["source_id"] for r in sink.sent if r.get("op") == "delete"]
    assert deletes == [DELETED["id"]]
