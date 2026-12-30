"""Read the notes a Granola key can see and hand their records to a sink.

Every note is read in full (with its transcript, when asked) before any of it
is sent. Notes with the same meeting title are one session (see
`honcho_granola.mapping`); each session's notes are sent oldest first, each
note's summary before its transcript, since the ingest API keeps arrival order
within a session. A deleted note is never exported, and a note that can't be
read is reported and the export is incomplete.
"""

import contextlib
import datetime
import json
import logging
import os
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, final

import httpx
from honcho import BotRecords, filter_bot_records

from honcho_granola.client import GranolaClient, GranolaError
from honcho_granola.mapping import (
    Json,
    Series,
    account,
    items,
    meeting_time,
    note_records,
    obj,
    series_of,
)

logger = logging.getLogger(__name__)


class Sink(Protocol):
    """Where exported records go."""

    def container(self, series: Series, notes: Sequence[str]) -> None:
        """A series' records follow; `notes` are its notes' IDs."""
        ...

    def record(self, record: dict[str, Any]) -> None: ...

    def close(
        self, accounts: Iterable[dict[str, Any]], summary: dict[str, Any]
    ) -> None:
        """The export finished: flush, and keep the accounts and summary."""
        ...


@dataclass
class Read:
    """What a read of the notes found."""

    notes: list[Json] = field(default_factory=list)
    """Each readable note in full, newest first."""
    deleted: list[Json] = field(default_factory=list)
    """Deleted notes, as listed: only a key that reads every note sees them."""
    skipped: Counter[str] = field(default_factory=Counter)
    unreadable: dict[str, str] = field(default_factory=dict)
    """Notes that couldn't be read, by ID, with why."""


def _reads_without_transcript(client: GranolaClient, note_id: str) -> bool:
    """Whether the note itself can be read, though reading it with its
    transcript was refused."""
    try:
        return client.note(note_id) is not None
    except GranolaError:
        return False


def _in_folders(note: Json, folders: Collection[str]) -> bool:
    """Whether the note is in one of `folders` (casefolded names)."""
    return any(
        str(obj(f).get("name") or "").strip().casefold() in folders
        for f in items(note.get("folder_membership"))
    )


def read_notes(
    client: GranolaClient,
    *,
    updated_after: str | None,
    transcripts: bool,
    folders: Collection[str] = (),
) -> Read:
    """List the notes (updated after `updated_after`, if given) and read each
    one in full.

    With `folders`, only notes in one of them (by name, case ignored) are kept.
    Each note is read without its transcript first, to see its folders, and a
    note in none of them is skipped before its transcript is read.

    A note Granola no longer serves (404: unsummarized, or out of the key's
    scope now) or refuses for good (another 4xx) is skipped. One that fails
    in a way that may pass (a timeout, a server error) is noted as unreadable.

    Raises:
        GranolaError: the list couldn't be read, the key was refused, or, with
            `transcripts`, a note it can read has a transcript it can't.
    """
    found = Read()
    wanted = {f.strip().casefold() for f in folders if f.strip()}
    for item in client.notes(updated_after=updated_after):
        note_id = str(item.get("id") or "")
        if not note_id:
            continue
        if item.get("deleted_at"):
            found.deleted.append(item)
            continue
        try:
            if wanted:
                note = client.note(note_id)
                if note is not None and not note.get("deleted_at"):
                    if not _in_folders(note, wanted):
                        found.skipped["outside_folders"] += 1
                        continue
                    if transcripts:
                        note = client.note(note_id, transcript=True)
            else:
                note = client.note(note_id, transcript=transcripts)
        except GranolaError as error:
            if error.status == 401:
                raise
            if (
                error.status == 403
                and transcripts
                and _reads_without_transcript(client, note_id)
            ):
                # The note is readable, its transcript isn't: the key or the
                # workspace has no transcript access, and every note would
                # be refused the same way.
                raise GranolaError(
                    403,
                    "transcripts can't be read with this key (transcript API"
                    + " access may be off for the workspace); run with"
                    + " --no-transcripts, or ask a workspace admin to allow it",
                    retryable=False,
                    code=error.code,
                ) from None
            if not error.retryable:
                # Refused for good (a scope the key lacks, a note gone): it
                # would be refused again, so it's skipped, not waited on.
                logger.warning("Skipping %s: %s", note_id, error)
                found.skipped["refused"] += 1
                continue
            logger.warning("Couldn't read %s: %s", note_id, error)
            found.unreadable[note_id] = str(error)
            continue
        if note is None:
            found.skipped["not_found"] += 1
        elif note.get("deleted_at"):
            found.deleted.append(note)
        else:
            found.notes.append(note)
    return found


def series_names(notes: Iterable[Json], names: dict[str, tuple[str, str]]) -> None:
    """Name each series as its latest meeting wrote it.

    `names` maps a series' ID to the meeting time and name it was last named
    by; this adds to it, keeping the latest.
    """
    for note in notes:
        series = series_of(note)
        when = meeting_time(note)
        known = names.get(series.id)
        if known is None or when >= known[0]:
            names[series.id] = (when, series.name)


def sessions(
    notes: Iterable[Json],
    instance: str,
    *,
    transcripts: bool,
    names: dict[str, tuple[str, str]] | None = None,
    shared_accounts: Collection[str] = (),
) -> list[tuple[Series, list[str], list[dict[str, Any]]]]:
    """Each series' notes as records: one entry per session, the earliest
    first, with its notes' IDs and their records.

    A series is named as its latest meeting wrote it, among these notes and
    those `names` already knows (which this adds to).
    """
    names = {} if names is None else names
    ordered = sorted(notes, key=lambda n: (meeting_time(n), str(n["id"])))
    series_names(ordered, names)
    grouped: dict[str, list[Json]] = {}
    for note in ordered:
        grouped.setdefault(series_of(note).id, []).append(note)
    found: list[tuple[Series, list[str], list[dict[str, Any]]]] = []
    for series_id, group in grouped.items():
        series = Series(id=series_id, name=names[series_id][1])
        records: list[dict[str, Any]] = []
        for note in group:
            records += note_records(
                note,
                series,
                instance,
                transcripts=transcripts,
                shared_accounts=shared_accounts,
            )
        found.append((series, [str(n["id"]) for n in group], records))
    return found


def note_accounts(
    records: Iterable[Mapping[str, Any]], accounts: dict[str, dict[str, Any]]
) -> None:
    """Add every author and participant of these records to `accounts`."""
    for record in records:
        for p in [record.get("author"), *record.get("participants", [])]:
            if p:
                accounts.setdefault(str(p.get("id") or p["name"]), account(p))


@dataclass
class Stats:
    records: int = 0
    notes: int = 0
    series: int = 0
    turns: int = 0
    skipped: Counter[str] = field(default_factory=Counter)
    unreadable: dict[str, str] = field(default_factory=dict)

    @property
    def complete(self) -> bool:
        return not self.unreadable


def export(
    client: GranolaClient,
    make_sink: Callable[[], Sink],
    *,
    instance: str,
    since: str | None = None,
    transcripts: bool = False,
    folders: Collection[str] = (),
    shared_accounts: Collection[str] = (),
    progress: Callable[[str], None] = logger.info,
) -> tuple[Stats, Sink]:
    """Read the notes into a sink, a series at a time.

    The sink is made only once the notes have been listed, so a refused key
    never creates a workspace or an output file. `since` (ISO 8601) keeps the
    notes updated since then, each one whole.
    """
    read = read_notes(
        client, updated_after=since, transcripts=transcripts, folders=folders
    )
    sink = make_sink()
    stats = Stats(unreadable=dict(read.unreadable))
    stats.skipped.update(read.skipped)
    if read.deleted:
        stats.skipped["deleted"] += len(read.deleted)
    accounts: dict[str, dict[str, Any]] = {}
    for series, note_ids, records in sessions(
        read.notes,
        instance,
        transcripts=transcripts,
        shared_accounts=shared_accounts,
    ):
        sink.container(series, note_ids)
        for record in records:
            sink.record(record)
        note_accounts(records, accounts)
        stats.series += 1
        stats.notes += len(note_ids)
        stats.records += len(records)
        stats.turns += sum(
            1 for r in records if r["metadata"].get("kind") == "transcript"
        )
        progress(f"{series.name}: {len(records)} records from {len(note_ids)} notes")

    summary = {
        "source": "granola",
        "source_instance": instance,
        "exported_at": datetime.datetime.now(datetime.UTC).isoformat(),
        "since": since,
        "transcripts": transcripts,
        "records": stats.records,
        "notes": stats.notes,
        "series": stats.series,
        "skipped": dict(stats.skipped),
        "unreadable_notes": stats.unreadable,
        "complete": stats.complete,
        "requests": client.requests,
    }
    sink.close(accounts.values(), summary)
    return stats, sink


def inside_git_worktree(path: Path) -> bool:
    """Whether `path` is inside a git checkout, where exported data could get committed."""
    for parent in [path.resolve(), *path.resolve().parents]:
        if (parent / ".git").exists():
            return True
    return False


class SelectionError(ValueError):
    """The export can't be written as asked."""


@final
class JsonlSink:
    """Writes `records.jsonl`, `accounts.jsonl`, `containers.jsonl` and `export.json`.

    `containers.jsonl` lists each series with its notes' IDs.

    Refuses a directory inside a git checkout unless `allow_git_dir`, so exported
    text doesn't end up committed. The directory is opened once, refusing a
    symlink, and every file is created inside that open directory without
    following symlinks, owner-only, so nothing redirects the writes afterwards.
    """

    def __init__(self, directory: Path, *, allow_git_dir: bool = False):
        if inside_git_worktree(directory) and not allow_git_dir:
            raise SelectionError(
                f"{directory} is inside a git checkout, where exported text"
                + " could be committed. Choose another directory."
            )
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.directory: Path = directory
        self._dir: int = os.open(
            directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        )
        self._records: Any = self._create("records.jsonl")
        self._containers: Any = self._create("containers.jsonl")

    def _create(self, name: str) -> Any:
        # A file left by an earlier export is unlinked, not truncated: it could
        # be a hard link to a file elsewhere, which truncating would overwrite.
        # The new file is created exclusively, so nothing can be swapped in
        # between.
        with contextlib.suppress(FileNotFoundError):
            os.unlink(name, dir_fd=self._dir)
        fd = os.open(
            name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=self._dir,
        )
        return os.fdopen(fd, "w", encoding="utf-8")

    def container(self, series: Series, notes: Sequence[str]) -> None:
        self._containers.write(
            json.dumps(
                {**series.as_container(), "notes": list(notes)}, ensure_ascii=False
            )
            + "\n"
        )

    def record(self, record: dict[str, Any]) -> None:
        self._records.write(json.dumps(record, ensure_ascii=False) + "\n")

    def close(
        self, accounts: Iterable[dict[str, Any]], summary: dict[str, Any]
    ) -> None:
        self._records.close()
        self._containers.close()
        with self._create("accounts.jsonl") as f:
            for item in sorted(accounts, key=lambda a: (str(a["id"]), a["name"])):
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        with self._create("export.json") as f:
            f.write(json.dumps(summary, indent=2) + "\n")
        os.close(self._dir)


class IngestError(Exception):
    """The ingest API refused records."""


def _check_linkable_support(base_url: str) -> None:
    """Refuse to send rooms where `linkable: false` would be lost or rejected.

    The room and the notes account are sent `linkable: false`. An SDK without
    `IngestParticipant.linkable` rejects every record, and a server without it
    drops the flag silently, so a room could then be linked with a person: stop
    before sending anything. The server is read from its OpenAPI schema; one
    that doesn't publish it (or can't be reached here) is taken to be current.
    """
    from honcho.api_types import IngestParticipant

    if "linkable" not in IngestParticipant.model_fields:
        raise IngestError(
            "The installed honcho-ai doesn't support linkable accounts: upgrade it"
        )
    try:
        schema = httpx.get(
            base_url.rstrip("/") + "/openapi.json", timeout=10, follow_redirects=True
        ).json()
        properties = schema["components"]["schemas"]["IngestParticipant"]["properties"]
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return
    if isinstance(properties, dict) and "linkable" not in properties:
        raise IngestError(
            "This Honcho server doesn't support linkable accounts: upgrade it "
            + "before importing meetings"
        )


class _Ingester(Protocol):
    def ingest(self, records: Iterable[Any], *, derive: Any = ...) -> Any: ...


@final
class IngestSink:
    """Sends records through the Python SDK's `ingest()`, deriving later.

    The workspace is created as an auto workspace if it doesn't exist; ingest
    writes only to auto workspaces. Records are sent with `derive: "later"`,
    a series at a time, so nothing is derived until someone calls
    `POST /ingest/derive` (or `honcho ingest derive`).

    `bots` picks the bot records sent (the SDK's `filter_bot_records`). It's
    `all` by default: Granola writes every summary, and no person replies to
    one, so `interacted` would hold every summary back.
    """

    def __init__(
        self,
        base_url: str,
        workspace: str,
        *,
        api_key: str | None = None,
        client: _Ingester | None = None,
        bots: BotRecords = "all",
    ):
        if client is None:
            from honcho import Honcho

            _check_linkable_support(base_url)
            client = Honcho(
                base_url=base_url, api_key=api_key, workspace_id=workspace, auto=True
            )
        self._client: _Ingester = client
        self.workspace: str = workspace
        self.outcomes: Counter[str] = Counter()
        self.rejections: Counter[str] = Counter()
        self.held_back: int = 0
        self._bots: BotRecords = bots
        self._batch: list[dict[str, Any]] = []

    def container(self, series: Series, notes: Sequence[str]) -> None:
        del series, notes
        self._flush()

    def record(self, record: dict[str, Any]) -> None:
        self._batch.append(record)

    def _flush(self) -> None:
        if not self._batch:
            return
        from honcho import HonchoError

        pending, self._batch = self._batch, []
        try:
            batch, held_back = filter_bot_records(pending, keep=self._bots)
            self.held_back += held_back
            if not batch:
                return
            response = self._client.ingest(batch, derive="later")
        except HonchoError as error:
            # Only the status: the SDK's message can quote the records it sent.
            raise IngestError(
                f"Ingest refused a batch: {type(error).__name__} {error.status or ''}".rstrip()
            ) from None
        except ValueError as error:
            # The filter and the SDK validate records; their messages quote them.
            raise IngestError(
                f"A record didn't validate: {type(error).__name__}"
            ) from None
        for result in response.records:
            self.outcomes[str(result.outcome)] += 1
            if result.reason:
                self.rejections[str(result.reason)] += 1

    def close(
        self, accounts: Iterable[dict[str, Any]], summary: dict[str, Any]
    ) -> None:
        # The server keeps what ingest built; accounts and the summary are for
        # file exports.
        del accounts, summary
        self._flush()
