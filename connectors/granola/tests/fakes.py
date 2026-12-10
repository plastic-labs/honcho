"""A fake Granola public API serving fixed notes, paging where asked, for the tests."""

import copy
import datetime
import itertools
from typing import Any, final

import httpx
from honcho_granola.client import GranolaClient

KEY = "grn_secret_key_value"
BASE = "https://public-api.granola.ai/v1"

ALEX = {"name": "Alex Doe", "email": "Alex@Acme.test"}
SAM = {"name": "Sam Roe", "email": "sam@acme.test"}
PAT = {"name": "Pat Customer", "email": "pat@customer.test"}
PRIVATE = "PRIVATE-SECRET jot"

# The first weekly note's transcript turns, keyed by when each began.
WEEKLY_1_TURNS = [
    "not_weekly00000001:turn:20261103100005000",
    "not_weekly00000001:turn:20261103100020000",
    "not_weekly00000001:turn:20261103100030000",
    "not_weekly00000001:turn:20261103100040000",
    "not_weekly00000001:turn:20261103100050000",
    "not_weekly00000001:turn:20261103100100000",
]


def line(
    text: str,
    at: str,
    *,
    source: str = "speaker",
    attribution: str | None = None,
    label: str | None = None,
    name: str | None = None,
) -> dict[str, Any]:
    """A transcript line, as Granola gives it."""
    speaker: dict[str, Any] = {"source": source}
    if attribution is not None:
        speaker["attribution"] = attribution
    if label is not None:
        speaker["diarization_label"] = label
    if name is not None:
        speaker["name"] = name
    return {"speaker": speaker, "text": text, "start_time": at, "end_time": at}


def note(
    note_id: str,
    created: str,
    updated: str,
    *,
    title: str | None,
    owner: dict[str, Any] = ALEX,
    attendees: list[dict[str, Any]] | None = None,
    event: dict[str, Any] | None = None,
    summary: str | None = "## Notes\n- Talked.",
    summary_text: str = "Notes: talked.",
    transcript: list[dict[str, Any]] | None = None,
    deleted: str | None = None,
) -> dict[str, Any]:
    """A note in full, as `GET /v1/notes/{id}?include=transcript` gives it."""
    return {
        "id": note_id,
        "object": "note",
        "title": title,
        "owner": owner,
        "created_at": created,
        "updated_at": updated,
        "deleted_at": deleted,
        "web_url": f"https://notes.granola.ai/d/{note_id}",
        "calendar_event": event,
        "attendees": attendees if attendees is not None else [],
        "folder_membership": [],
        "space_membership": [],
        "summary_text": summary_text,
        "summary_markdown": summary,
        "private_notes_text": PRIVATE,
        "private_notes_markdown": f"**{PRIVATE}**",
        "attachments": [],
        "transcript": transcript,
    }


def event(
    title: str,
    start: str,
    end: str,
    *,
    invitees: tuple[str, ...] = (),
    event_id: str = "evt-1",
) -> dict[str, Any]:
    return {
        "event_title": title,
        "invitees": [{"email": e} for e in invitees],
        "organiser": "alex@acme.test",
        "calendar_event_id": event_id,
        "scheduled_start_time": start,
        "scheduled_end_time": end,
    }


# The first of a recurring series, with a transcript of every kind of speaker.
WEEKLY_1 = note(
    "not_weekly00000001",
    "2026-11-03T10:05:00Z",
    "2026-11-03T11:00:00Z",
    title="Weekly sync",
    owner=ALEX,
    attendees=[ALEX, SAM],
    event=event(
        "Weekly Sync",
        "2026-11-03T10:00:00Z",
        "2026-11-03T10:30:00Z",
        invitees=("SAM@acme.test", "nia@acme.test"),
        event_id="evt-weekly-1",
    ),
    summary="## Decisions\n- Ship on Friday.",
    transcript=[
        line("Morning all.", "2026-11-03T10:00:05Z", source="microphone"),
        line("Let's start.", "2026-11-03T10:00:10Z", source="microphone"),
        line("Morning.", "2026-11-03T10:00:20Z", attribution="them", name="SAM roe"),
        line("Hi, I'm new.", "2026-11-03T10:00:30Z", label="Speaker C"),
        line("Hello.", "2026-11-03T10:00:40Z", attribution="them"),
        line("Pat here.", "2026-11-03T10:00:50Z", name="Pat Customer"),
        line("Mine too.", "2026-11-03T10:01:00Z", attribution="me"),
    ],
)

# The same series a week later: its title written differently, its transcript
# too large to come with the note.
WEEKLY_2 = note(
    "not_weekly00000002",
    "2026-11-10T10:02:00Z",
    "2026-11-10T11:00:00Z",
    title="weekly sync!",
    owner=SAM,
    attendees=[SAM, ALEX],
    event=event(
        "  Weekly   sync ",
        "2026-11-10T10:00:00Z",
        "2026-11-10T10:30:00Z",
        event_id="evt-weekly-2",
    ),
    summary=None,
    summary_text="Shipped.",
    transcript=[
        line("We shipped.", "2026-11-10T10:00:05Z", source="microphone"),
        line("Nice.", "2026-11-10T10:00:15Z", name="Alex Doe"),
        line("Very nice.", "2026-11-10T10:00:20Z", name="Alex Doe"),
    ],
)

CUSTOMER = note(
    "not_customer000001",
    "2026-11-05T15:00:00Z",
    "2026-11-05T16:00:00Z",
    title="Acme / customer call",
    owner=ALEX,
    attendees=[PAT],
    summary="Pat wants CSV export.",
)

UNTITLED = note(
    "not_untitled000001",
    "2026-11-06T09:00:00Z",
    "2026-11-06T09:30:00Z",
    title=None,
    owner=SAM,
    attendees=[],
    summary="Quick chat.",
)

DELETED = note(
    "not_deleted0000001",
    "2026-11-04T09:00:00Z",
    "2026-11-07T09:00:00Z",
    title="Gone",
    deleted="2026-11-07T09:00:00Z",
)


def _parse(value: str) -> datetime.datetime:
    if len(value) == 10:
        value += "T00:00:00Z"
    parsed = datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=datetime.UTC)
    return parsed


_LISTED = ("id", "object", "title", "owner", "created_at", "updated_at", "deleted_at")


def _error(status: int, code: str) -> httpx.Response:
    return httpx.Response(
        status,
        json={
            "code": code,
            "message": f"secret detail {KEY}",
            "details": {},
            "requestId": "req-1",
            "timestamp": "2026-11-20T00:00:00Z",
        },
    )


@final
class FakeGranola:
    """Serves the connector's requests from fixed notes, two to a page."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, str]]] = []
        self.notes: dict[str, dict[str, Any]] = {
            n["id"]: copy.deepcopy(n)
            for n in (WEEKLY_1, WEEKLY_2, CUSTOMER, UNTITLED, DELETED)
        }
        # Listed but no longer readable: unsummarized, or moved out of scope.
        self.missing: set[str] = set()
        # Transcripts too large to come with the note: paged on their own.
        self.too_large: set[str] = {"not_weekly00000002"}
        self.rate_limit_next: int = 1
        self.refuse: int | None = None
        self.failing: set[str] = set()
        # Notes the key's scope doesn't allow reading: refused for good.
        self.forbidden: set[str] = set()
        # Transcript access switched off for the workspace: every transcript
        # read is refused, though the notes themselves read.
        self.no_transcripts: bool = False
        self.page_size_seen: list[str] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        if request.headers.get("Authorization") != f"Bearer {KEY}":
            return _error(401, "UNAUTHORIZED")
        params = dict(request.url.params)
        path = request.url.path
        self.requests.append((path, params))
        if self.rate_limit_next:
            self.rate_limit_next -= 1
            response = _error(429, "RATE_LIMITED")
            response.headers["Retry-After"] = "2"
            return response
        if self.refuse is not None:
            return _error(self.refuse, "FORBIDDEN")
        if path == "/v1/notes":
            return self._list(params)
        parts = path.removeprefix("/v1/notes/").split("/")
        note_id = parts[0]
        if note_id in self.failing:
            return httpx.Response(503, text="unavailable")
        if note_id in self.forbidden:
            return _error(403, "FORBIDDEN")
        if self.no_transcripts and (
            params.get("include") == "transcript" or len(parts) == 2
        ):
            return _error(403, "FORBIDDEN")
        found = self.notes.get(note_id)
        if found is None or note_id in self.missing:
            return _error(404, "NOTE_NOT_FOUND")
        if len(parts) == 2 and parts[1] == "transcript":
            return self._transcript(found, params)
        body = dict(found)
        if params.get("include") == "transcript":
            if note_id in self.too_large:
                return _error(413, "TRANSCRIPT_TOO_LARGE")
        else:
            body["transcript"] = None
        return httpx.Response(200, json=body)

    def _list(self, params: dict[str, str]) -> httpx.Response:
        self.page_size_seen.append(params.get("page_size", ""))
        found = sorted(self.notes.values(), key=lambda n: n["created_at"], reverse=True)
        if "updated_after" in params:
            since = _parse(params["updated_after"])
            found = [n for n in found if _parse(n["updated_at"]) > since]
        start = int(params.get("cursor") or 0)
        chunk = found[start : start + 2]
        more = start + 2 < len(found)
        return httpx.Response(
            200,
            json={
                "notes": [{k: n[k] for k in _LISTED} for n in chunk],
                "hasMore": more,
                "cursor": str(start + 2) if more else None,
            },
        )

    @staticmethod
    def _transcript(found: dict[str, Any], params: dict[str, str]) -> httpx.Response:
        lines = list(found["transcript"] or [])
        start = int(params.get("cursor") or 0)
        chunk = lines[start : start + 2]
        more = start + 2 < len(lines)
        return httpx.Response(
            200,
            json={
                "transcript": chunk,
                "hasMore": more,
                "cursor": str(start + 2) if more else None,
            },
        )


def client_for(fake: FakeGranola, slept: list[float] | None = None) -> GranolaClient:
    """A client on the fake, with a clock that moves a second per reading."""
    clock = itertools.count(1_000.0)
    return GranolaClient(
        KEY,
        transport=httpx.MockTransport(fake.handle),
        sleep=(slept.append if slept is not None else lambda _s: None),
        now=lambda: float(next(clock)),
    )


def in_folder(fake: "FakeGranola", note_id: str, name: str) -> None:
    """Put a note in one folder, as Granola lists a note's folder membership."""
    fake.notes[note_id]["folder_membership"] = [
        {
            "object": "folder",
            "id": f"fol_{name.replace(' ', '_')}",
            "name": name,
            "parent_folder_id": None,
            "space_id": "spa_team",
        }
    ]
