"""`honcho ingest from granola --follow`: poll for notes that changed.

Every `--interval` (five minutes by default) a poll lists the notes updated
since the watermark, reads each one in full, and sends what it hasn't sent
already: a new note, or an edited one (its summary again, with the note's
last update as its revision). The position it saves in Honcho is one
watermark:

* **Watermark:** a poll notes when it starts; once everything it sent is
  settled (accepted by ingest, or a bot record nobody answered), the watermark
  becomes that start time less a minute, for clock skew between here and
  Granola. Until then it stays where it was, so a restart reads it all again.
  The first poll, with no saved position, reads every note, or those updated
  since `--since`.

* **Deletes:** a note listed with `deleted_at` is sent as deletes for its
  summary and the transcript turns sent for it (counted again from the note
  after a restart, when it can still be read). Only a key that can read every
  note in the workspace sees deleted notes, so with a narrower key nothing is
  ever deleted. The first poll sends deletes too, for notes deleted since an
  import made without `--follow`; for a note never imported, ingest keeps only
  a tombstone.

Experimental, like the rest of ingest.
"""

from __future__ import annotations

import datetime
import hashlib
import logging
import threading
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from honcho_granola.client import GranolaClient, GranolaError
from honcho_granola.export import read_notes, sessions
from honcho_granola.mapping import (
    SOURCE,
    Json,
    delete_records,
    items,
    series_of,
    transcript_records,
)
from honcho_granola.options import stamp

logger = logging.getLogger(__name__)

INTERVAL = 300.0
OVERLAP = datetime.timedelta(minutes=1)
FLUSH_RECORDS = 100
MAX_BACKOFF = 600.0
# Records remembered as sent; past this the memory starts afresh (ingest
# takes a record sent again as a duplicate).
MAX_SEEN = 200_000


def _revision(record: Mapping[str, Any]) -> str:
    """What a record sent before must differ in to be sent again: its text."""
    return hashlib.sha256(str(record["content"]).encode()).hexdigest()


def _utcnow() -> datetime.datetime:
    return datetime.datetime.now(datetime.UTC)


class Flushed(Protocol):
    settled: set[str]
    held: set[str]
    error: str | None


class FollowSink(Protocol):
    """What `honcho ingest from granola --follow` hands over: `honcho_cli.follow`."""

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


class GranolaFollower:
    """Poll for notes that changed until the sink's `stop` is set."""

    def __init__(
        self,
        client: GranolaClient,
        sink: FollowSink,
        *,
        instance: str,
        interval: float = INTERVAL,
        since: str | None = None,
        transcripts: bool = False,
        folders: Collection[str] = (),
        shared_accounts: Collection[str] = (),
        now: Callable[[], datetime.datetime] = _utcnow,
    ) -> None:
        self.client: GranolaClient = client
        self.sink: FollowSink = sink
        self.instance: str = instance
        self.interval: float = interval
        self.since: str | None = since
        self.transcripts: bool = transcripts
        self.folders: Collection[str] = folders
        self.shared_accounts: Collection[str] = shared_accounts
        self.now: Callable[[], datetime.datetime] = now
        self.stats: FollowStats = FollowStats()
        self.state: _State = _State(saved={})
        # What was handed over this run, by source ID: its text's hash, so a
        # poll that reads it again doesn't resend it.
        self._seen: dict[str, str] = {}
        self._created: dict[str, str] = {}
        # Notes sent this run, and their transcript turns, so a delete names
        # them all.
        self._sent_notes: set[str] = set()
        self._turns: dict[str, set[str]] = {}
        self._deleted: set[str] = set()
        # Each series' name, from the latest meeting read: (meeting time, name).
        self._names: dict[str, tuple[str, str]] = {}
        self._newest: str | None = None
        self._problems: dict[str, str] = {}
        self._handed: int = 0
        self._failures: int = 0
        self._saved: tuple[dict[str, Any], str | None] | None = None

    def run(self) -> FollowStats:
        """Poll until stopped; send and save after every poll and at the end.

        Raises SystemExit when the key is refused, or the notes can't be
        listed, on the first poll.
        """
        saved = self.sink.position(self.instance) or {}
        mark = saved.get("updated_after")
        self.state = _State(saved={"updated_after": str(mark)} if mark else {})
        self._saved = (self._position(), None)
        first = True
        while not self.sink.stop.is_set():
            if self._failures and not self._flush_and_save():
                self._wait(
                    min(MAX_BACKOFF, self.interval * 2 ** min(self._failures, 8))
                )
                continue
            started = self.now()
            try:
                self._poll(started)
            except GranolaError as error:
                if first or not error.retryable:
                    raise SystemExit(str(error)) from None
                logger.warning("Couldn't list the notes (%s); trying again", error)
                self._problems["(list)"] = str(error)
            first = False
            self._flush_and_save()
            self.stats.polls += 1
            self._wait(self.interval)
        self._flush_and_save()
        return self.stats

    def _wait(self, seconds: float) -> None:
        self.sink.stop.wait(seconds)

    def _hand(self, record: dict[str, Any]) -> None:
        key = str(record["source_id"])
        self.sink.record(record)
        self.state.unsettled.add(key)
        self.stats.records += 1
        self._handed += 1
        # While Honcho is failing, the run loop retries with backoff.
        if self._handed >= FLUSH_RECORDS and not self._failures:
            self._flush_and_save()

    def _poll(self, started: datetime.datetime) -> None:
        since = self.state.saved.get("updated_after") or self.since
        read = read_notes(
            self.client,
            updated_after=since,
            transcripts=self.transcripts,
            folders=self.folders,
        )
        self._problems.pop("(list)", None)
        self.stats.skipped.update(read.skipped)
        sent = 0
        for series, _, records in sessions(
            read.notes,
            self.instance,
            transcripts=self.transcripts,
            names=self._names,
            shared_accounts=self.shared_accounts,
        ):
            self.sink.container(series.name)
            if self.transcripts:
                # Before the check for what changed: a transcript can lose a
                # turn with nothing left in it changed.
                sent += self._drop_vanished_turns(records)
            fresh = [
                r for r in records if self._seen.get(r["source_id"]) != _revision(r)
            ]
            if not fresh:
                continue
            for record in fresh:
                key = str(record["source_id"])
                self._sent_notes.add(str(record["metadata"]["note_id"]))
                if len(self._seen) >= MAX_SEEN:
                    self._seen.clear()
                self._seen[key] = _revision(record)
                self._created[key] = str(record["created_at"])
                self._hand(record)
                sent += 1

        unreadable = dict(read.unreadable)
        # Even on the first poll: an import without --follow saves no
        # position, so nothing says what's already in Honcho. A delete for a
        # note never imported leaves only a tombstone.
        deletes = [
            item for item in read.deleted if str(item["id"]) not in self._deleted
        ]
        if deletes:
            self.sink.container("(deleted notes)")
        for item in deletes:
            note_id = str(item["id"])
            try:
                turns = self._turn_ids(note_id)
            except GranolaError as error:
                if error.retryable or error.status == 401:
                    unreadable[note_id] = str(error)
                    continue
                # Refused for good: the summary is deleted; its turns can't
                # be found, and trying again every poll would hold the
                # watermark for ever.
                logger.warning("Couldn't read %s's turns: %s", note_id, error)
                turns = []
            for record in delete_records(
                note_id, self.instance, turns=turns, at=item.get("deleted_at")
            ):
                self._seen.pop(str(record["source_id"]), None)
                self._hand(record)
                sent += 1
            self._deleted.add(note_id)

        if unreadable:
            ids = ", ".join(sorted(unreadable))
            self._problems["(notes)"] = f"couldn't read {ids}"[:1000]
            logger.warning("Couldn't read %s; reading them again next poll", ids)
            return
        self._problems.pop("(notes)", None)
        # Every note listed was read and handed over: once it all settles, the
        # next poll can start here.
        self.state.next = {"updated_after": stamp(started - OVERLAP)}
        if sent:
            logger.info("%d new, changed or deleted records", sent)

    def _drop_vanished_turns(self, records: Sequence[dict[str, Any]]) -> int:
        """Note each note's turns, and delete the turns sent before that it no
        longer has (a transcript shortened by an update); return how many.
        Known for what this run sent; after a restart only from then on."""
        dropped = 0
        now: dict[str, set[str]] = {}
        for record in records:
            note_id = str(record["metadata"]["note_id"])
            ids = now.setdefault(note_id, set())
            if record["metadata"]["kind"] == "transcript":
                ids.add(str(record["source_id"]))
        for note_id, ids in now.items():
            for key in sorted(self._turns.get(note_id, set()) - ids):
                self._seen.pop(key, None)
                self._hand(
                    {
                        "op": "delete",
                        "source": SOURCE,
                        "source_instance": self.instance,
                        "source_id": key,
                    }
                )
                dropped += 1
            self._turns[note_id] = ids
        return dropped

    def _turn_ids(self, note_id: str) -> list[str]:
        """The transcript turns sent for a note, by source ID: as counted this
        run, else, with transcripts, as many as the note has now."""
        known = self._turns.get(note_id)
        if known is not None or not self.transcripts:
            return sorted(known or ())
        note: Json | None = self.client.note(note_id, transcript=True)
        if note is None:
            return []
        lines = items(note.get("transcript"))
        return [
            str(r["source_id"])
            for r in transcript_records(
                note,
                series_of(note),
                self.instance,
                lines,
                shared_accounts=self.shared_accounts,
            )
        ]

    def _position(self) -> dict[str, Any]:
        return dict(self.state.saved)

    def _flush_and_save(self) -> bool:
        """Send what's pending, move the watermark if it all settled, and save it.

        False when Honcho failed in a way that may pass; what wasn't sent stays
        pending.
        """
        flushed = self.sink.flush(live=True)
        settled = flushed.settled - flushed.held
        for key in settled:
            created = self._created.pop(key, None)
            if created is not None and (self._newest is None or created > self._newest):
                self._newest = created
        self.state.unsettled -= settled
        if self.state.next is not None and not self.state.unsettled:
            self.state.saved, self.state.next = self.state.next, None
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
        position = self._position()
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


__all__ = ["FOLLOW_METHODS", "FollowSink", "FollowStats", "GranolaFollower"]
