"""`honcho ingest from linear --follow`: poll teams for what changed.

Every `--interval` (five minutes by default) a poll reads, for each selected
team, what changed since its watermark: the issues updated since or with a
comment changed since, each in full, and in the team's projects the updates and
documents changed or commented on since, and a project's own text if it
changed. It sends what it hasn't sent already. The position it saves in Honcho
is a watermark per team, and an entry for each project still waiting on
records:

* **Watermark:** a poll notes when it starts; once everything it sent for a
  team is settled (accepted by ingest, or a bot record nobody answered), its
  issues and the projects it read, the team's watermarks become that start
  time less a minute, for clock skew: one for its issues, one for its
  projects. Until then they stay where they were, so a restart reads it all
  again. A team that wasn't read keeps its watermarks; a poll that didn't read
  projects (`--no-projects`) keeps the projects one; a team saved without one
  reads its projects from the start.
* **A project waiting on records:** several teams can share a project, and
  it's read with the first selected team that has it. While records of a
  project are unsettled, the project keeps the time it was read from, so a
  restart that follows another team reads it from there. Once they settle the
  entry goes, and the project is read from the watermark of whichever team
  reads it. The position stays small however many projects there are.

A project that joins a followed team is read from the team's watermark: what
it held before then isn't read (an export with `--since` reads it).

A document's new version is new records beside the old (see
`honcho_linear.mapping`), so editing a document while following adds its new
text rather than being refused as an edit.

What it doesn't see: deletions (polling can't). Experimental, like the rest of
ingest.
"""

from __future__ import annotations

import datetime
import hashlib
import logging
import threading
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from honcho_linear.client import LinearClient, LinearError
from honcho_linear.export import (
    SelectionError,
    directory,
    fetch,
    organization,
    records_for,
    select,
    users,
)
from honcho_linear.mapping import Person, Team, obj

logger = logging.getLogger(__name__)

INTERVAL = 300.0
OVERLAP = datetime.timedelta(minutes=1)
FLUSH_RECORDS = 100
MAX_BACKOFF = 600.0
# Records remembered as sent; past this the memory starts afresh (ingest
# takes a record sent again as a duplicate).
MAX_SEEN = 200_000
# How often the workspace's users (who mentions can name) are read again.
USERS_EVERY = 12


def _revision(record: Mapping[str, Any]) -> str:
    """What a record sent before must differ in to be sent again: its text.

    Not its revision time: an issue's comments take the issue's last update as
    theirs (see `comment_record`), and resending them unchanged whenever the
    issue changes would change nothing.
    """
    return hashlib.sha256(str(record["content"]).encode()).hexdigest()


def _utcnow() -> datetime.datetime:
    return datetime.datetime.now(datetime.UTC)


def _stamp(moment: datetime.datetime) -> str:
    """Linear's timestamp format, UTC, as `--since` and `updatedAt` use it."""
    moment = moment.astimezone(datetime.UTC)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{moment.microsecond // 1000:03d}Z"


class Flushed(Protocol):
    settled: set[str]
    held: set[str]
    error: str | None


class FollowSink(Protocol):
    """What `honcho ingest from linear --follow` hands over: `honcho_cli.follow`."""

    stop: threading.Event

    def container(self, name: str) -> None: ...

    def record(self, record: Mapping[str, Any]) -> None: ...

    def flush(self, *, live: bool = True) -> Flushed: ...

    def position(self, instance: str) -> dict[str, Any] | None: ...

    def save_position(
        self,
        instance: str,
        position: dict[str, Any],
        *,
        last_record_at: datetime.datetime | None = None,
        error: str | None = None,
    ) -> bool: ...


FOLLOW_METHODS = ("flush", "position", "save_position")


@dataclass
class _State:
    saved: dict[str, Any]
    """The watermark as saved: what the next poll reads from."""
    next: dict[str, Any] | None = None
    """What to save once everything sent for it is settled."""
    unsettled: set[str] = field(default_factory=set)


@dataclass
class FollowStats:
    records: int = 0
    polls: int = 0
    skipped: Counter[str] = field(default_factory=Counter)


class LinearFollower:
    """Poll the selected teams until the sink's `stop` is set."""

    def __init__(
        self,
        client: LinearClient,
        keys: Sequence[str],
        all_teams: bool,
        sink: FollowSink,
        *,
        interval: float = INTERVAL,
        since: str | None = None,
        keep_github_synced: bool = False,
        projects: bool = True,
        now: Callable[[], datetime.datetime] = _utcnow,
    ) -> None:
        self.client: LinearClient = client
        self.keys: Sequence[str] = keys
        self.all_teams: bool = all_teams
        self.sink: FollowSink = sink
        self.interval: float = interval
        self.since: str | None = since
        self.keep_github_synced: bool = keep_github_synced
        self.projects: bool = projects
        self.now: Callable[[], datetime.datetime] = now
        self.instance: str = ""
        self.stats: FollowStats = FollowStats()
        self.teams: dict[str, _State] = {}
        self._loaded: dict[str, Any] = {}
        # Projects with unsettled records: the time each was read from (None:
        # from the start), and the source IDs still to settle.
        self._waiting: dict[str, str | None] = {}
        self._waiting_keys: dict[str, set[str]] = {}
        # Settled during the poll that's running (by a flush it made midway).
        self._settled_now: set[str] = set()
        self._people: dict[str, Person] = {}
        # What was handed over this run, by source ID: its revision (edit time,
        # else creation time), so a poll that reads it again doesn't resend it.
        self._seen: dict[str, str] = {}
        self._created: dict[str, str] = {}
        self._newest: str | None = None
        self._accounts: dict[str, dict[str, Any]] = {}
        self._problems: dict[str, str] = {}
        self._handed: int = 0
        self._failures: int = 0
        self._saved: tuple[dict[str, Any], str | None] | None = None

    def run(self) -> FollowStats:
        """Poll until stopped; send and save after every poll and at the end.

        Raises SystemExit when the workspace or the teams can't be read at the
        start.
        """
        try:
            self.instance = str(organization(self.client)["id"])
        except (SelectionError, LinearError) as error:
            raise SystemExit(str(error)) from None
        saved = self.sink.position(self.instance) or {}
        self._loaded = dict(obj(saved.get("teams")))
        # A position saved before each team kept a projects time had one shared
        # time for them all. Give each team that has a watermark but no projects
        # time the earlier of the two, so the bound is saved with the team and
        # survives restarts, whether or not this run reads that team's projects.
        legacy = saved.get("project_since")
        if legacy:
            for team_id, entry in self._loaded.items():
                team_saved = dict(obj(entry))
                watermark = team_saved.get("updated_since")
                if watermark and not team_saved.get("projects_since"):
                    team_saved["projects_since"] = min(str(watermark), str(legacy))
                    self._loaded[team_id] = team_saved
        for key, entry in obj(saved.get("projects")).items():
            since = obj(entry).get("updated_since")
            self._waiting[str(key)] = str(since) if since else None
        first = True
        while not self.sink.stop.is_set():
            if self._failures and not self._flush_and_save():
                self._wait(
                    min(MAX_BACKOFF, self.interval * 2 ** min(self._failures, 8))
                )
                continue
            started = self.now()
            try:
                selected = select(self.client, self.keys, self.all_teams)
                if not self._people or self.stats.polls % USERS_EVERY == 0:
                    self._people = directory(users(self.client))
            except (SelectionError, LinearError) as error:
                if first:
                    raise SystemExit(str(error)) from None
                logger.warning("Couldn't list the teams (%s); trying again", error)
                self._problems["(selection)"] = str(error)
                self._wait(self.interval)
                continue
            self._problems.pop("(selection)", None)
            first = False
            projects_seen: set[str] | None = set() if self.projects else None
            for team in selected:
                if self.sink.stop.is_set():
                    break
                self._poll(team, started, projects_seen)
            self._flush_and_save()
            self.stats.polls += 1
            self._wait(self.interval)
        self._flush_and_save()
        return self.stats

    def _wait(self, seconds: float) -> None:
        self.sink.stop.wait(seconds)

    def _poll(
        self,
        team: Team,
        started: datetime.datetime,
        projects_seen: set[str] | None,
    ) -> None:
        self._settled_now.clear()
        state = self.teams.get(team.id)
        if state is None:
            state = _State(saved=dict(obj(self._loaded.get(team.id))))
            self.teams[team.id] = state
        since = state.saved.get("updated_since") or self.since
        # Projects have their own time per team: only a poll that read them
        # moves it, and a position without one reads them from the start.
        projects_since = state.saved.get("projects_since") or self.since
        # A project waiting on records is read from its own time; any other,
        # from this team's watermark.
        project_since = dict(self._waiting)
        before = set(projects_seen) if projects_seen is not None else None
        try:
            fetched = fetch(
                self.client,
                team,
                since,
                projects_seen=projects_seen,
                organization_id=self.instance,
                project_since=project_since,
                project_default=projects_since,
            )
            sessions, skipped = records_for(
                team,
                fetched,
                self.instance,
                self._people,
                self._accounts,
                keep_github_synced=self.keep_github_synced,
            )
        except LinearError as error:
            logger.warning("Couldn't read %s: %s", team.key, error)
            self._problems[team.key] = str(error)
            if before is not None and projects_seen is not None:
                # Its projects can still be read with another team.
                projects_seen.intersection_update(before)
            return
        self._problems.pop(team.key, None)
        self.stats.skipped.update(skipped)
        sent = 0
        sent_for: dict[str, set[str]] = {}
        for place, _, records in sessions:
            if not records:
                continue
            self.sink.container(place.label)
            for record in records:
                key = str(record["source_id"])
                revision = _revision(record)
                if self._seen.get(key) == revision:
                    continue
                if len(self._seen) >= MAX_SEEN:
                    self._seen.clear()
                self._seen[key] = revision
                self._created[key] = str(record["created_at"])
                self.sink.record(record)
                # Sent again after a flush that settled an older revision.
                self._settled_now.discard(key)
                state.unsettled.add(key)
                if not isinstance(place, Team):
                    sent_for.setdefault(place.id, set()).add(key)
                sent += 1
                self._handed += 1
                # While Honcho is failing, the run loop retries with backoff.
                if self._handed >= FLUSH_RECORDS and not self._failures:
                    self._flush_and_save()
        for fetched_project in fetched.projects:
            project_id = fetched_project.project.id
            keys = sent_for.get(project_id, set()) - self._settled_now
            if keys:
                self._waiting.setdefault(
                    project_id, project_since.get(project_id, projects_since)
                )
                self._waiting_keys.setdefault(project_id, set()).update(keys)
            elif project_id not in self._waiting_keys:
                # Read from its own time, with nothing left to wait for.
                self._waiting.pop(project_id, None)
        self._settled_now.clear()
        mark = _stamp(started - OVERLAP)
        state.next = {"updated_since": mark}
        if self.projects:
            state.next["projects_since"] = mark
        elif state.saved.get("projects_since"):
            state.next["projects_since"] = state.saved["projects_since"]
        self.stats.records += sent
        if sent:
            logger.info("%s: %d new or changed records", team.key, sent)

    def _flush_and_save(self) -> bool:
        """Send what's pending, move the watermarks it settled, and save them.

        False when Honcho failed in a way that may pass; what wasn't sent stays
        pending.
        """
        flushed = self.sink.flush(live=True)
        settled = flushed.settled - flushed.held
        for key in settled:
            created = self._created.pop(key, None)
            if created is not None and (self._newest is None or created > self._newest):
                self._newest = created
        self._settled_now |= settled
        for state in self.teams.values():
            state.unsettled -= settled
            if state.next is not None and not state.unsettled:
                state.saved, state.next = state.next, None
        for project_id in list(self._waiting_keys):
            self._waiting_keys[project_id] -= settled
            if not self._waiting_keys[project_id]:
                del self._waiting_keys[project_id]
                self._waiting.pop(project_id, None)
        if flushed.error is not None:
            self._failures += 1
            logger.warning("Couldn't send to Honcho (%s); trying again", flushed.error)
            return False
        if self._failures:
            logger.info("Honcho is answering again")
        self._failures = 0
        self._handed = 0
        self._save()
        return True

    def _save(self) -> None:
        teams = dict(self._loaded)
        teams.update(
            {
                team_id: state.saved
                for team_id, state in self.teams.items()
                if state.saved
            }
        )
        position: dict[str, Any] = {"teams": dict(sorted(teams.items()))}
        if self._waiting:
            position["projects"] = {
                key: {"updated_since": since}
                for key, since in sorted(self._waiting.items())
            }
        problems = [f"{name}: {why}" for name, why in sorted(self._problems.items())]
        error = "; ".join(problems)[:2000] or None
        if self._saved == (position, error):
            return
        newest = (
            datetime.datetime.fromisoformat(self._newest.replace("Z", "+00:00"))
            if self._newest
            else None
        )
        if self.sink.save_position(
            self.instance, position, last_record_at=newest, error=error
        ):
            self._saved = (position, error)


__all__ = ["FOLLOW_METHODS", "FollowSink", "FollowStats", "LinearFollower"]
