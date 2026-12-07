"""`honcho ingest from linear --follow`: poll teams for what changed.

Every `--interval` (five minutes by default) a poll reads, for each selected
team, what changed since its watermark: the issues updated since or with a
comment changed since, each in full, and in the team's projects the updates and
documents changed or commented on since, and a project's own text if it
changed. It sends what it hasn't sent already. The position it saves in Honcho
is a watermark per team, for its issues, and per project:

* **Watermark:** a poll notes when it starts; once everything it sent for a
  team's issues, or for a project, is settled (accepted by ingest, or a bot
  record nobody answered), its watermark becomes that start time less a
  minute, for clock skew. Until then it stays where it was, so a restart reads
  it all again. A project has its own watermark because several teams can
  share it: whichever selected team reads it, it's read from there. A project
  without one (new to this follower) is read in full, or since `--since`.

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
        self.projects_state: dict[str, _State] = {}
        self._loaded: dict[str, Any] = {}
        self._loaded_projects: dict[str, Any] = {}
        self._shared: str | None = None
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
        self._loaded_projects = dict(obj(saved.get("projects")))
        shared = saved.get("project_since")
        self._shared = str(shared) if shared else None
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

    def _state(
        self, states: dict[str, _State], loaded: dict[str, Any], key: str
    ) -> _State:
        state = states.get(key)
        if state is None:
            state = _State(saved=dict(obj(loaded.get(key))))
            states[key] = state
        return state

    def _poll(
        self,
        team: Team,
        started: datetime.datetime,
        projects_seen: set[str] | None,
    ) -> None:
        state = self._state(self.teams, self._loaded, team.id)
        since = state.saved.get("updated_since") or self.since
        # A project with an entry is read from it (a null entry: from the start);
        # one without is read from the shared time, if its team is followed
        # already, else from --since.
        project_since = {
            key: entry.get("updated_since")
            for key, entry in self._project_entries().items()
        }
        project_default = self._shared if state.saved else self.since
        before = set(projects_seen) if projects_seen is not None else None
        try:
            fetched = fetch(
                self.client,
                team,
                since,
                projects_seen=projects_seen,
                organization_id=self.instance,
                project_since=project_since,
                project_default=project_default,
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
        mark = {"updated_since": _stamp(started - OVERLAP)}
        project_states = {
            fp.project.id: self._state(
                self.projects_state, self._loaded_projects, fp.project.id
            )
            for fp in fetched.projects
        }
        sent = 0
        for place, _, records in sessions:
            if not records:
                continue
            owner = state if isinstance(place, Team) else project_states[place.id]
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
                owner.unsettled.add(key)
                sent += 1
                self._handed += 1
                # While Honcho is failing, the run loop retries with backoff.
                if self._handed >= FLUSH_RECORDS and not self._failures:
                    self._flush_and_save()
        state.next = dict(mark)
        for project_state in project_states.values():
            project_state.next = dict(mark)
        self.stats.records += sent
        if sent:
            logger.info("%s: %d new or changed records", team.key, sent)

    def _project_entries(self) -> dict[str, dict[str, Any]]:
        """Each project's watermark, saved or this run's: `updated_since` is
        its time, or `self.since` for one whose first records aren't settled."""
        entries: dict[str, dict[str, Any]] = {
            key: {"updated_since": obj(value).get("updated_since")}
            for key, value in self._loaded_projects.items()
            if "updated_since" in obj(value)
        }
        for key, state in self.projects_state.items():
            if state.saved:
                entries[key] = {"updated_since": state.saved.get("updated_since")}
            else:
                entries[key] = {"updated_since": self.since}
        return entries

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
        for state in [*self.teams.values(), *self.projects_state.values()]:
            state.unsettled -= settled
            if state.next is not None and not state.unsettled:
                state.saved, state.next = state.next, None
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
        entries = self._project_entries()
        stamps = [
            str(e["updated_since"]) for e in entries.values() if e["updated_since"]
        ]
        if self._shared:
            stamps.append(self._shared)
        if stamps:
            # Every project settled to the newest time shares it; only those
            # behind it (unsettled records) keep an entry, so the position
            # stays small however many projects there are.
            self._shared = max(stamps)
        projects = {
            key: entry
            for key, entry in entries.items()
            if entry["updated_since"] != self._shared
        }
        position: dict[str, Any] = {"teams": dict(sorted(teams.items()))}
        if self._shared:
            position["project_since"] = self._shared
        if projects:
            position["projects"] = dict(sorted(projects.items()))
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
