"""Granola notes to Honcho ingest records.

Pure functions over the JSON Granola's public API returns, so they can be
tested without a workspace.

A note's summary is one record, written by Granola's notes account, the same
for every note: memory about the meetings builds up on it, and nothing is read
as if the note's owner had said it. Its
participants are the meeting's people (attendees, the owner, calendar
invitees), with their emails, so ingest's identity rules can tie them to the
same people in other sources. With transcripts, each speaker turn is a record
after the summary, written by the person who spoke when Granola says who that
is, else by the meeting series' room with the label Granola gave: the voices
nobody can name, so memory about what was said in the meeting builds up on the
room, never on a person.

Notes with the same meeting title (the calendar event's, else the note's) are
one container, so one session: a recurring meeting's notes read as one
conversation. A note's private notes are never imported.
"""

import datetime
import hashlib
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

SOURCE = "granola"

# The ingest API's limits, so one note can't get a whole batch refused.
MAX_NAME = 512
MAX_CONTENT = 25_000
MAX_PARTICIPANTS = 100

Json = Mapping[str, Any]
Person = dict[str, Any]

GRANOLA: Person = {"id": "granola:notes", "name": "Granola", "linkable": False}
"""Who writes every summary: Granola's notes, one account for every note, never
the note's owner. It isn't a bot, so memory about the meetings builds up on it,
and nothing is read as if the owner had said what the summary says. It is sent
unlinkable (`linkable: false`), so it is never linked with anyone's account."""

ROOM_SUFFIX = " (room)"


_BLANK_RUNS = re.compile(r"\n{3,}")
_EDGE_PUNCTUATION = re.compile(r"^[\W_]+|[\W_]+$")


def items(value: Any) -> list[Json]:
    """A JSON list of objects, or [] when the field is missing or null."""
    if not isinstance(value, list):
        return []
    return [cast(Json, v) for v in cast(list[Any], value) if isinstance(v, Mapping)]


def obj(value: Any) -> Json:
    """A JSON object, or {} when the field is missing or null."""
    return cast(Json, value) if isinstance(value, Mapping) else {}


def clean(text: Any) -> str:
    """Text as written, without NULs, carriage returns or blank runs."""
    t = text if isinstance(text, str) else ""
    t = t.replace("\x00", "").replace("\r\n", "\n")
    return _BLANK_RUNS.sub("\n\n", t).strip()


def clean_name(value: Any) -> str | None:
    """A usable display name: NUL-free, one line, at most 512 characters."""
    if not isinstance(value, str):
        return None
    name = " ".join(value.replace("\x00", "").split())
    return name[:MAX_NAME] or None


def utc(timestamp: str) -> str:
    """A Granola timestamp in UTC, `2026-11-04T10:00:00.000Z`.

    Records are sorted by this text, so every timestamp is in one zone and one
    precision.
    """
    parsed = datetime.datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=datetime.UTC)
    moment = parsed.astimezone(datetime.UTC)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{moment.microsecond // 1000:03d}Z"


def _utc_or_none(value: Any) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return utc(value)
    except ValueError:
        return None


def _email(value: Any) -> str | None:
    if isinstance(value, str) and "@" in value:
        return value.strip().lower() or None
    return None


def person_id(email: str) -> str:
    """A person's ID: a digest of their email, casefolded.

    Granola gives people no account ID, and an ID is stored as written, so it
    isn't the address itself: ingest keeps an email only as a digest.
    """
    digest = hashlib.sha256(email.strip().casefold().encode()).hexdigest()
    return f"person:{digest[:24]}"


def person(node: Any) -> Person | None:
    """A meeting's person (`{name, email}`): ID from the email, name as given,
    else the email's local part. None when there's neither."""
    node = obj(node)
    email = _email(node.get("email"))
    name = clean_name(node.get("name"))
    if name is None and email is not None:
        name = clean_name(email.split("@", 1)[0])
    if name is None:
        return None
    found: Person = {}
    if email is not None:
        found["id"] = person_id(email)
    found["name"] = name
    if email is not None:
        found["email"] = email
    return found


def owner_of(note: Json) -> Person | None:
    return person(note.get("owner"))


def participants_of(note: Json) -> list[Person]:
    """The meeting's people: its attendees, then its owner if not among them,
    then calendar invitees not among either, one each by email (casefolded)."""
    found: list[Person] = []
    emails: set[str] = set()
    candidates = [
        *items(note.get("attendees")),
        obj(note.get("owner")),
        *items(obj(note.get("calendar_event")).get("invitees")),
    ]
    for candidate in candidates:
        p = person(candidate)
        if p is None:
            continue
        email = p.get("email")
        if email is not None:
            if email in emails:
                continue
            emails.add(email)
        found.append(p)
    return found[:MAX_PARTICIPANTS]


def series_key(title: Any) -> str | None:
    """A meeting title as a series key: casefolded, whitespace collapsed, the
    punctuation around it stripped. None when nothing is left."""
    if not isinstance(title, str):
        return None
    collapsed = " ".join(title.casefold().split())
    key = _EDGE_PUNCTUATION.sub("", collapsed)
    return key or None


@dataclass(frozen=True)
class Series:
    """A meeting series, as a record's container: one session per series."""

    id: str
    name: str

    def as_container(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name}


def room_of(series: Series) -> Person:
    """Who said a transcript turn Granola can't attribute: the series' room.

    One account per series, for every voice nobody can name in it (a shared
    account's microphone, a speaker Granola has no name for). It isn't a bot,
    so memory about what was said in the meeting builds up on it, and it is
    sent unlinkable (`linkable: false`), so it is never credited to, or linked
    with, anyone. The series name is cut so the whole name fits the ingest limit.
    """
    name = series.name[: MAX_NAME - len(ROOM_SUFFIX)].rstrip()
    return {"id": f"room:{series.id}", "name": name + ROOM_SUFFIX, "linkable": False}


def meeting_title(note: Json) -> str | None:
    """The title a series is known by: the calendar event's, else the note's."""
    return clean_name(obj(note.get("calendar_event")).get("event_title")) or clean_name(
        note.get("title")
    )


def meeting_time(note: Json) -> str:
    """When the meeting was: its scheduled start, else the note's creation."""
    scheduled = _utc_or_none(
        obj(note.get("calendar_event")).get("scheduled_start_time")
    )
    return scheduled or utc(str(note["created_at"]))


def series_of(note: Json) -> Series:
    """The series a note belongs to, named as this note writes it.

    A note with no title is its own container.
    """
    title = meeting_title(note)
    key = series_key(title)
    if title is None or key is None:
        day = meeting_time(note)[:10]
        return Series(id=f"note:{note['id']}", name=f"Untitled meeting ({day})")
    digest = hashlib.sha256(key.encode()).hexdigest()[:16]
    return Series(id=f"series:{digest}", name=title)


def _truncated(content: str, metadata: dict[str, Any]) -> str:
    if len(content) > MAX_CONTENT:
        metadata["truncated"] = True
        return content[:MAX_CONTENT]
    return content


def _thread(note: Json) -> str:
    return f"note:{note['id']}"


def summary_record(note: Json, series: Series, instance: str) -> dict[str, Any]:
    """A note's summary: its title and date, then the summary Granola wrote.

    Written by Granola, not by the note's owner; the meeting's people are its
    participants.
    """
    event = obj(note.get("calendar_event"))
    title = clean_name(note.get("title"))
    when = meeting_time(note)
    summary = clean(note.get("summary_markdown")) or clean(note.get("summary_text"))
    header = (
        f"Meeting notes: {title or 'Untitled meeting'}\n"
        + f"Date: {when[:10]} {when[11:16]} UTC"
    )
    metadata: dict[str, Any] = {
        "kind": "summary",
        "note_id": str(note["id"]),
        "thread": _thread(note),
    }
    if title:
        metadata["title"] = title
    url = note.get("web_url")
    if isinstance(url, str) and url:
        metadata["url"] = url
    event_id = event.get("calendar_event_id")
    if isinstance(event_id, str) and event_id:
        metadata["calendar_event_id"] = event_id
    for field, name in (
        ("scheduled_start_time", "scheduled_start"),
        ("scheduled_end_time", "scheduled_end"),
    ):
        moment = _utc_or_none(event.get(field))
        if moment:
            metadata[name] = moment
    content = _truncated(f"{header}\n\n{summary}" if summary else header, metadata)
    return {
        "source": SOURCE,
        "source_instance": instance,
        "source_id": str(note["id"]),
        "created_at": when,
        "revised_at": _utc_or_none(note.get("updated_at")),
        "container": series.as_container(),
        "author": dict(GRANOLA),
        "participants": participants_of(note),
        "content": content,
        "metadata": metadata,
    }


def _shared(owner: Person, shared_accounts: Collection[str]) -> bool:
    email = owner.get("email")
    return bool(email) and str(email).casefold() in {
        str(a).strip().casefold() for a in shared_accounts
    }


def _speaker(
    line: Json, owner: Person | None, by_name: Mapping[str, Person], room: Person
) -> tuple[Person, str | None]:
    """Who said a line, and the label Granola gave when that isn't a person.

    The microphone (or `attribution: me`) is the note's owner (when it isn't a
    shared account, which has no owner here); a speaker Granola
    names is the attendee with that name; anyone else is the meeting's room,
    labeled as Granola labeled them. Nobody is guessed.
    """
    speaker = obj(line.get("speaker"))
    source = speaker.get("source")
    attribution = speaker.get("attribution")
    name = clean_name(speaker.get("name"))
    if owner is not None and (source == "microphone" or attribution == "me"):
        return owner, None
    if name is not None:
        found = by_name.get(name.casefold())
        if found is not None:
            return found, None
    label = (
        name
        or clean_name(speaker.get("diarization_label"))
        or clean_name(attribution)
        or clean_name(source)
        or "unknown"
    )
    return room, label


@dataclass
class _Turn:
    """Consecutive lines by one speaker."""

    author: Person
    label: str | None
    first: Json
    texts: list[str]

    def text(self) -> str:
        """The turn's text, opened with Granola's label when it has one."""
        prefix = f"[{self.label}] " if self.label else ""
        return prefix + "\n".join(self.texts)

    @property
    def size(self) -> int:
        return len(self.text())


def turn_id(note_id: str, key: str) -> str:
    """A transcript turn's source ID: the note's, then the turn's key."""
    return f"{note_id}:turn:{key}"


def turn_key(start: str | None, n: int, taken: Collection[str]) -> str:
    """A turn's key, from when its first line began, so it stays with that
    speech when turns before it come or go: a turn that vanishes is deleted,
    and ingest refuses a deleted record's ID for good, so a transcript that
    shrinks and grows again must not give a later turn a vanished one's ID.
    Without a start time, the turn's number (marked `n`); two turns that began
    together get a suffix."""
    base = re.sub(r"\D", "", start) if start else ""
    base = base or f"n{n:04d}"
    key, extra = base, 1
    while key in taken:
        extra += 1
        key = f"{base}-{extra}"
    return key


def transcript_records(
    note: Json,
    series: Series,
    instance: str,
    lines: Sequence[Json],
    *,
    shared_accounts: Collection[str] = (),
) -> list[dict[str, Any]]:
    """A note's transcript as one record per speaker turn, in time order.

    Consecutive lines by the same speaker are one turn, as long as it fits the
    ingest limit. A turn Granola can't attribute is the series' room's, its text opened
    with Granola's label (`[Speaker B] ...`) and the label in
    `metadata.speaker`.

    `shared_accounts` are emails of room or shared accounts: when one owns the
    note, its microphone picks up the whole room, so those lines are not
    credited to it but to the room, like any speaker Granola can't name.
    """
    owner = owner_of(note)
    if owner is not None and _shared(owner, shared_accounts):
        owner = None
    by_name: dict[str, Person] = {}
    shared: set[str] = set()
    for attendee in items(note.get("attendees")):
        p = person(attendee)
        if p is None:
            continue
        key = str(p["name"]).casefold()
        if key in by_name and by_name[key].get("id") != p.get("id"):
            shared.add(key)  # two attendees go by it: never guess which spoke
        by_name.setdefault(key, p)
    for key in shared:
        del by_name[key]
    fallback = meeting_time(note)
    revised = _utc_or_none(note.get("updated_at"))
    room = room_of(series)

    turns: list[_Turn] = []
    for line in lines:
        text = clean(line.get("text"))
        if not text:
            continue
        author, label = _speaker(line, owner, by_name, room)
        last = turns[-1] if turns else None
        if (
            last is not None
            and last.author == author
            and last.label == label
            and last.size + 1 + len(text) <= MAX_CONTENT
        ):
            last.texts.append(text)
            continue
        turns.append(_Turn(author, label, line, [text]))

    records: list[dict[str, Any]] = []
    keys: set[str] = set()
    for n, turn in enumerate(turns, start=1):
        key = turn_key(_utc_or_none(turn.first.get("start_time")), n, keys)
        keys.add(key)
        metadata: dict[str, Any] = {
            "kind": "transcript",
            "note_id": str(note["id"]),
            "thread": _thread(note),
            "turn": n,
        }
        audio = obj(turn.first.get("speaker")).get("source")
        if isinstance(audio, str) and audio:
            metadata["audio"] = audio
        if turn.label is not None:
            metadata["speaker"] = turn.label
        content = _truncated(turn.text(), metadata)
        records.append(
            {
                "source": SOURCE,
                "source_instance": instance,
                "source_id": turn_id(str(note["id"]), key),
                "created_at": _utc_or_none(turn.first.get("start_time")) or fallback,
                "revised_at": revised,
                "container": series.as_container(),
                "author": dict(turn.author),
                "participants": [],
                "content": content,
                "metadata": metadata,
            }
        )
    return records


def note_records(
    note: Json,
    series: Series,
    instance: str,
    *,
    transcripts: bool,
    shared_accounts: Collection[str] = (),
) -> list[dict[str, Any]]:
    """A note's summary, then, with `transcripts`, its speaker turns."""
    records = [summary_record(note, series, instance)]
    if transcripts:
        records += transcript_records(
            note,
            series,
            instance,
            items(note.get("transcript")),
            shared_accounts=shared_accounts,
        )
    return records


def delete_records(
    note_id: str, instance: str, *, turns: Iterable[str] = (), at: Any = None
) -> list[dict[str, Any]]:
    """Deletes for a note's summary and the transcript turns (by source ID)."""
    revised = _utc_or_none(at)
    ids = [note_id, *turns]
    return [
        {
            "op": "delete",
            "source": SOURCE,
            "source_instance": instance,
            "source_id": source_id,
            "revised_at": revised,
        }
        for source_id in ids
    ]


def account(p: Person) -> dict[str, Any]:
    """What an export keeps about one account, for identity checks."""
    return {
        "id": p.get("id"),
        "name": p["name"],
        "email": p.get("email"),
        "bot": bool(p.get("bot")),
    }
