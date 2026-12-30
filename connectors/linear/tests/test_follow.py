"""Following teams: polls since a watermark, what comments bring back, restarts."""

import datetime
import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from honcho_linear.follow import LinearFollower
from honcho_linear.source import SOURCE

from .fakes import ALEX, KEY, ORG, SAM, FakeLinear, client_for, comment

T0 = datetime.datetime(2026, 11, 20, 12, 0, tzinfo=datetime.UTC)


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
        # Records the bot filter holds (a bot record no person answered yet).
        self.held: set[str] = set()

    def container(self, name: str) -> None:
        self.containers.append(name)

    def record(self, record: Mapping[str, Any]) -> None:
        self.pending.append(dict(record))

    def flush(self, *, live: bool = True) -> Flushed:
        assert live
        if self.failing:
            self.failing -= 1
            return Flushed(error="ServerError: 503")
        ready = [r for r in self.pending if r["source_id"] not in self.held]
        self.pending = [r for r in self.pending if r["source_id"] in self.held]
        self.sent.extend(ready)
        return Flushed(
            settled={r["source_id"] for r in ready},
            held={r["source_id"] for r in self.pending},
        )

    def position(self, instance: str) -> dict[str, Any] | None:
        assert instance == ORG["id"]
        return self.state

    def save_position(
        self,
        instance: str,
        position: dict[str, Any],
        *,
        last_record_at: datetime.datetime | None = None,
        error: str | None = None,
    ) -> bool:
        assert instance == ORG["id"]
        _ = last_record_at
        self.state = position
        self.saved.append((position, error))
        return True

    def ids(self) -> list[str]:
        return [str(r["source_id"]) for r in self.sent]


def follow(
    fake: FakeLinear,
    sink: FakeSink,
    *,
    keys: list[str] | None = None,
    times: Iterable[datetime.datetime] = (),
    since: str | None = None,
) -> LinearFollower:
    clock = iter([*times, *(T0 + datetime.timedelta(hours=h) for h in range(10, 20))])
    with client_for(fake) as client:
        follower = LinearFollower(
            client,
            keys or ["ENG", "OPS"],
            False,
            sink,
            since=since,
            now=lambda: next(clock),
        )
        follower.run()
    return follower


def test_the_first_poll_reads_everything_and_saves_a_watermark() -> None:
    sink = FakeSink()
    follow(FakeLinear(), sink, times=[T0])

    ids = sink.ids()
    assert {"i-1", "c-3", "u-1", "uc-1", "dc-1"} <= set(ids)
    assert any(i.startswith("p-1:") for i in ids)
    assert len(ids) == len(set(ids))
    mark = {"updated_since": "2026-11-20T11:59:00.000Z"}
    stamp = "2026-11-20T11:59:00.000Z"
    mark = {"updated_since": stamp, "projects_since": stamp}
    # Every project settled: the teams' watermarks cover them.
    assert sink.state == {"teams": {"t-eng": mark, "t-ops": mark}}
    # The project both teams have is sent once, with the first.
    assert sink.containers.count("Launch") == 1


def test_a_later_poll_sends_only_what_changed() -> None:
    fake = FakeLinear()
    sent_before: list[int] = []

    def change() -> None:
        sent_before.append(len(sink.sent))
        fake.issues[2]["updatedAt"] = "2026-11-20T12:30:00.000Z"
        fake.issues[2]["description"] = "Please export CSV and XLSX."
        fake.comments_rest["i-1"].append(
            comment("c-9", "2026-11-20T12:40:00.000Z", "Shipped.", by=ALEX)
        )

    sink = FakeSink([change])
    follow(fake, sink, times=[T0, T0 + datetime.timedelta(hours=1)])

    second = sink.ids()[sent_before[0] :]
    # The edited issue, and the new comment on another; the issue the comment
    # is on is read whole, but what was sent already isn't sent again.
    assert sorted(second) == ["c-9", "i-3"]
    second_poll = sink.saved[-1][0]
    assert second_poll["teams"]["t-eng"]["updated_since"] == "2026-11-20T12:59:00.000Z"


def test_a_restart_carries_on_from_the_saved_watermark() -> None:
    fake = FakeLinear()
    sink = FakeSink()
    stamp = "2026-11-15T00:00:00.000Z"
    sink.state = {"teams": {"t-eng": {"updated_since": stamp, "projects_since": stamp}}}

    follow(fake, sink, keys=["ENG"], times=[T0])

    issue_filters = [v["filter"] for q, v in fake.queries if "issues(first:" in q]
    assert issue_filters[0]["or"][0] == {
        "updatedAt": {"gte": "2026-11-15T00:00:00.000Z"}
    }
    # The project's own text, unchanged since, isn't read again.
    assert not any("description content" in q for q, _ in fake.queries)


def test_a_failed_send_keeps_the_watermark_until_it_settles() -> None:
    sink = FakeSink()
    sink.failing = 1

    follow(FakeLinear(), sink, keys=["ENG"], times=[T0, T0])

    # The first save waited until the records were accepted.
    assert sink.saved[0][0]["teams"]["t-eng"]["updated_since"] == (
        "2026-11-20T11:59:00.000Z"
    )
    assert len(sink.ids()) == len(set(sink.ids()))


def test_an_unreadable_team_is_reported_and_tried_again() -> None:
    fake = FakeLinear()
    fake.forbidden = {"t-eng"}

    def recover() -> None:
        fake.forbidden = set()

    sink = FakeSink([recover])
    follow(fake, sink, times=[T0, T0 + datetime.timedelta(hours=1)])

    assert sink.saved[0][1] is not None and "ENG" in sink.saved[0][1]
    assert "FORBIDDEN" in sink.saved[0][1]
    assert "i-1" in sink.ids()
    assert sink.saved[-1][1] is None


def test_follow_needs_the_clis_follow_sink(tmp_path: Path) -> None:
    key_file = tmp_path / "key"
    key_file.write_text(KEY)

    class Plain:
        def container(self, name: str) -> None:
            del name

        def record(self, record: Mapping[str, Any]) -> None:
            del record

    with pytest.raises(SystemExit) as raised:
        SOURCE.main(["--key-file", str(key_file), "--team", "ENG", "--follow"], Plain())
    assert "--follow needs" in str(raised.value)


def test_mentions_resolve_while_following() -> None:
    sink = FakeSink()
    follow(FakeLinear(), sink, keys=["ENG"], times=[T0])

    by_id = {r["source_id"]: r for r in sink.sent}
    assert [p["id"] for p in by_id["i-1"]["participants"]] == ["u-new", SAM["id"]]


def test_a_project_whose_team_wasnt_read_doesnt_skip_ahead() -> None:
    # ENG's own project, Old, has an update between the saved time and the
    # restart's poll. ENG can't be read on that poll; OPS can. When ENG is read
    # again, Old's update must still come.
    fake = FakeLinear()
    fake.updates.append(
        {
            **fake.updates[0],
            "id": "u-2",
            "body": "Old news.",
            "createdAt": "2026-11-20T12:30:00.000Z",
            "updatedAt": "2026-11-20T12:30:00.000Z",
            "project": {"id": "p-2"},
            "comments": {"pageInfo": {"hasNextPage": False}, "nodes": []},
        }
    )
    fake.forbidden = {"t-eng"}

    def recover() -> None:
        fake.forbidden = set()

    saved = "2026-11-20T11:59:00.000Z"
    sink = FakeSink([recover])
    mark = {"updated_since": saved, "projects_since": saved}
    sink.state = {"teams": {"t-eng": mark, "t-ops": mark}}
    follow(
        fake,
        sink,
        times=[T0 + datetime.timedelta(hours=1), T0 + datetime.timedelta(hours=2)],
    )

    assert "u-2" in sink.ids()


def test_a_project_waiting_on_records_keeps_its_time_for_another_team() -> None:
    # Launch's update is held (a bot record nobody answered yet) when the
    # follower stops: ENG read it, and ENG's watermark doesn't move past it.
    sink = FakeSink()
    sink.held = {"u-1"}
    follow(FakeLinear(), sink, times=[T0])
    assert sink.state is not None
    assert sink.state["projects"] == {"p-1": {"updated_since": None}}
    assert "t-eng" not in sink.state["teams"]  # its read isn't settled
    stamp = "2026-11-20T11:59:00.000Z"
    assert sink.state["teams"]["t-ops"] == {
        "updated_since": stamp,
        "projects_since": stamp,
    }

    # A restart that follows only OPS reads Launch from its own time, not
    # from OPS's watermark, so the held update comes again.
    restarted = FakeSink()
    restarted.state = sink.state
    follow(
        FakeLinear(), restarted, keys=["OPS"], times=[T0 + datetime.timedelta(hours=1)]
    )
    assert "u-1" in restarted.ids()
    # Settled now: the project's entry goes.
    assert restarted.state is not None
    assert "projects" not in restarted.state


def test_a_saved_project_entry_is_read_from_then_dropped() -> None:
    older = "2026-11-05T00:00:00.000Z"
    newer = "2026-11-20T11:59:00.000Z"
    fake = FakeLinear()
    sink = FakeSink()
    sink.state = {
        "teams": {"t-eng": {"updated_since": newer, "projects_since": newer}},
        "projects": {"p-1": {"updated_since": older}},
    }

    follow(fake, sink, keys=["ENG"], times=[T0])

    update_filters = [v["filter"] for q, v in fake.queries if "projectUpdates(" in q]
    assert {"updatedAt": {"gte": older}} in [f["or"][0] for f in update_filters]
    assert "u-1" in sink.ids()  # updated after the project's own time
    assert sink.state is not None
    assert "projects" not in sink.state


def test_a_team_new_to_the_follower_reads_its_projects_from_the_start() -> None:
    sink = FakeSink()
    sink.state = {"teams": {"t-eng": {"updated_since": "2026-11-30T00:00:00.000Z"}}}

    follow(FakeLinear(), sink, keys=["OPS"], times=[T0])

    ids = sink.ids()
    assert "u-1" in ids and any(i.startswith("p-1:") for i in ids)


def test_the_position_doesnt_grow_with_the_number_of_projects() -> None:
    fake = FakeLinear()
    for n in range(500):
        project = dict(fake.projects["p-2"], id=f"p-x{n}", name=f"X{n}")
        fake.projects[project["id"]] = project
    sink = FakeSink()

    follow(fake, sink, keys=["ENG"], times=[T0])

    assert sink.state is not None
    assert "projects" not in sink.state
    assert sink.containers.count("X499") == 1


def test_an_issues_only_run_doesnt_move_the_projects_time() -> None:
    sink = FakeSink()
    with client_for(FakeLinear()) as client:
        clock = iter([T0, *(T0 + datetime.timedelta(hours=h) for h in range(1, 9))])
        LinearFollower(
            client, ["ENG"], False, sink, projects=False, now=lambda: next(clock)
        ).run()
    assert sink.state is not None
    assert sink.state["teams"]["t-eng"] == {"updated_since": "2026-11-20T11:59:00.000Z"}

    # Following projects again reads them from the start, not from the issues'
    # time.
    restarted = FakeSink()
    restarted.state = sink.state
    follow(
        FakeLinear(), restarted, keys=["ENG"], times=[T0 + datetime.timedelta(hours=1)]
    )
    assert "u-1" in restarted.ids()


def test_a_team_saved_without_a_projects_time_reads_its_projects_from_the_start() -> (
    None
):
    sink = FakeSink()
    sink.state = {"teams": {"t-eng": {"updated_since": "2026-11-30T00:00:00.000Z"}}}

    follow(FakeLinear(), sink, keys=["ENG"], times=[T0])

    assert "u-1" in sink.ids()


def test_a_waiting_project_saves_the_time_its_projects_were_read_from() -> None:
    # The team's issues are followed but its projects never were: they're read
    # from the start, and a held record keeps the project at the start too.
    sink = FakeSink()
    sink.held = {"u-1"}
    sink.state = {"teams": {"t-eng": {"updated_since": "2026-11-30T00:00:00.000Z"}}}

    follow(FakeLinear(), sink, keys=["ENG"], times=[T0])

    assert sink.state is not None
    assert sink.state["projects"] == {"p-1": {"updated_since": None}}


def test_a_position_saved_with_one_shared_projects_time_reads_from_it() -> None:
    # Saved before each team kept a projects time: the shared time bounds what
    # a restart without --since reads, instead of the whole history.
    shared = "2026-11-05T00:00:00.000Z"
    newer = "2026-11-20T11:59:00.000Z"
    fake = FakeLinear()
    sink = FakeSink()
    sink.state = {"teams": {"t-eng": {"updated_since": newer}}, "project_since": shared}

    follow(fake, sink, keys=["ENG"], times=[T0])

    update_filters = [v["filter"] for q, v in fake.queries if "projectUpdates(" in q]
    assert update_filters
    assert {"updatedAt": {"gte": shared}} in [f["or"][0] for f in update_filters]
    assert sink.state is not None
    assert sink.state["teams"]["t-eng"]["projects_since"] == newer
    assert "project_since" not in sink.state


def test_the_shared_projects_time_is_kept_for_a_team_that_was_not_followed() -> None:
    # The shared time is saved with each team on load, so a team left out of the
    # first run on the new code still has its bound at the next restart.
    shared = "2026-11-05T00:00:00.000Z"
    newer = "2026-11-20T11:59:00.000Z"
    sink = FakeSink()
    sink.state = {
        "teams": {"t-eng": {"updated_since": newer}, "t-ops": {"updated_since": newer}},
        "project_since": shared,
    }
    follow(FakeLinear(), sink, keys=["ENG"], times=[T0])
    assert sink.state is not None
    assert sink.state["teams"]["t-ops"]["projects_since"] == shared

    fake = FakeLinear()
    restarted = FakeSink()
    restarted.state = sink.state
    follow(fake, restarted, keys=["OPS"], times=[T0])

    update_filters = [v["filter"] for q, v in fake.queries if "projectUpdates(" in q]
    assert update_filters
    assert {"updatedAt": {"gte": shared}} in [f["or"][0] for f in update_filters]
