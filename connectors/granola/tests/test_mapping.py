"""Granola notes to ingest records, without a server."""

import json
from typing import Any

from honcho_granola.mapping import (
    GRANOLA,
    MAX_CONTENT,
    MAX_NAME,
    delete_records,
    note_records,
    participants_of,
    person_id,
    room_of,
    series_key,
    series_of,
    summary_record,
    transcript_records,
    utc,
)

from .fakes import (
    ALEX,
    CUSTOMER,
    PAT,
    PRIVATE,
    SAM,
    UNTITLED,
    WEEKLY_1,
    WEEKLY_1_TURNS,
    WEEKLY_2,
    line,
    note,
)

INSTANCE = "acme"


def _person(p: dict[str, Any]) -> dict[str, Any]:
    email = str(p["email"]).lower()
    return {"id": person_id(email), "name": p["name"], "email": email}


def test_the_summary_is_written_by_granola_not_the_owner() -> None:
    series = series_of(WEEKLY_1)
    record = summary_record(WEEKLY_1, series, INSTANCE)

    assert (
        record["author"]
        == GRANOLA
        == {
            "id": "granola:notes",
            "name": "Granola",
            "linkable": False,
        }
    )
    assert record["source"] == "granola"
    assert record["source_instance"] == INSTANCE
    assert record["source_id"] == "not_weekly00000001"
    assert record["content"] == (
        "Meeting notes: Weekly sync\nDate: 2026-11-03 10:00 UTC\n\n"
        + "## Decisions\n- Ship on Friday."
    )
    # The meeting's scheduled start, and the note's last update as its revision.
    assert record["created_at"] == "2026-11-03T10:00:00.000Z"
    assert record["revised_at"] == "2026-11-03T11:00:00.000Z"
    assert record["metadata"] == {
        "kind": "summary",
        "note_id": "not_weekly00000001",
        "thread": "note:not_weekly00000001",
        "title": "Weekly sync",
        "url": "https://notes.granola.ai/d/not_weekly00000001",
        "calendar_event_id": "evt-weekly-1",
        "scheduled_start": "2026-11-03T10:00:00.000Z",
        "scheduled_end": "2026-11-03T10:30:00.000Z",
    }


def test_participants_are_the_attendees_owner_and_invitees_by_email() -> None:
    record = summary_record(WEEKLY_1, series_of(WEEKLY_1), INSTANCE)
    # The attendees; the owner is one of them; an invitee with only an email
    # counts once, and one who's an attendee in another case doesn't again.
    nia = {"id": person_id("nia@acme.test"), "name": "nia", "email": "nia@acme.test"}
    assert record["participants"] == [_person(ALEX), _person(SAM), nia]


def test_an_owner_who_isnt_an_attendee_is_a_participant() -> None:
    record = summary_record(CUSTOMER, series_of(CUSTOMER), INSTANCE)
    assert record["participants"] == [_person(PAT), _person(ALEX)]
    # No calendar event: the note's own creation time.
    assert record["created_at"] == "2026-11-05T15:00:00.000Z"
    assert "calendar_event_id" not in record["metadata"]


def test_a_person_without_an_email_has_no_id() -> None:
    found = note(
        "not_room0000000001",
        "2026-11-05T15:00:00Z",
        "2026-11-05T15:00:00Z",
        title="Room",
        owner={"name": None, "email": "owner@acme.test"},
        attendees=[{"name": "Board room", "email": None}],
    )
    assert participants_of(found) == [
        {"name": "Board room"},
        {
            "id": person_id("owner@acme.test"),
            "name": "owner",
            "email": "owner@acme.test",
        },
    ]


def test_a_persons_id_is_stable_and_never_the_address() -> None:
    assert person_id("Alex@Acme.test") == person_id("alex@acme.test")
    assert "acme" not in person_id("alex@acme.test")


def test_notes_with_the_same_meeting_title_share_a_container() -> None:
    first, second = series_of(WEEKLY_1), series_of(WEEKLY_2)
    # The calendar event's title, casefolded, whitespace collapsed, and the
    # punctuation around it stripped.
    assert series_key(" Weekly   Sync! ") == series_key("weekly sync") == "weekly sync"
    assert first.id == second.id
    assert first.id.startswith("series:")
    # The name as written.
    assert first.name == "Weekly Sync"
    assert second.name == "Weekly sync"
    assert series_of(CUSTOMER).id != first.id


def test_a_note_without_a_title_is_its_own_container() -> None:
    series = series_of(UNTITLED)
    assert series.id == "note:not_untitled000001"
    assert series.name == "Untitled meeting (2026-11-06)"
    record = summary_record(UNTITLED, series, INSTANCE)
    assert record["content"].startswith("Meeting notes: Untitled meeting\n")
    assert series_key("  !? ") is None


def test_summary_text_stands_in_for_missing_markdown() -> None:
    record = summary_record(WEEKLY_2, series_of(WEEKLY_2), INSTANCE)
    assert record["content"].endswith("\n\nShipped.")


def test_a_long_summary_is_cut_at_the_ingest_limit() -> None:
    long = note(
        "not_long0000000001",
        "2026-11-05T15:00:00Z",
        "2026-11-05T15:00:00Z",
        title="Long",
        summary="x" * (MAX_CONTENT + 10),
    )
    record = summary_record(long, series_of(long), INSTANCE)
    assert len(record["content"]) == MAX_CONTENT
    assert record["metadata"]["truncated"] is True


def test_private_notes_are_never_read() -> None:
    records = note_records(WEEKLY_1, series_of(WEEKLY_1), INSTANCE, transcripts=True)
    assert PRIVATE not in json.dumps(records)


def test_transcripts_are_left_out_unless_asked_for() -> None:
    records = note_records(WEEKLY_1, series_of(WEEKLY_1), INSTANCE, transcripts=False)
    assert [r["source_id"] for r in records] == ["not_weekly00000001"]


def _turns() -> list[dict[str, Any]]:
    return transcript_records(
        WEEKLY_1,
        series_of(WEEKLY_1),
        INSTANCE,
        WEEKLY_1["transcript"],
    )


def test_the_microphone_is_the_owner_and_their_lines_are_one_turn() -> None:
    first = _turns()[0]
    assert first["author"] == _person(ALEX)
    assert first["content"] == "Morning all.\nLet's start."
    assert first["source_id"] == "not_weekly00000001:turn:20261103100005000"
    assert first["created_at"] == "2026-11-03T10:00:05.000Z"
    assert first["revised_at"] == "2026-11-03T11:00:00.000Z"
    assert first["container"] == series_of(WEEKLY_1).as_container()
    assert first["metadata"]["kind"] == "transcript"
    assert first["metadata"]["thread"] == "note:not_weekly00000001"
    assert "speaker" not in first["metadata"]


def test_a_shared_accounts_microphone_is_not_credited_to_it() -> None:
    turns = transcript_records(
        WEEKLY_1,
        series_of(WEEKLY_1),
        INSTANCE,
        WEEKLY_1["transcript"],
        shared_accounts=[str(ALEX["email"]).upper()],
    )
    assert all(t["author"] != _person(ALEX) for t in turns)
    mic = turns[0]
    assert mic["author"] == room_of(series_of(WEEKLY_1))
    assert mic["metadata"]["speaker"] == "microphone"
    assert "Morning all." in mic["content"]
    # A named speaker is still the attendee with that name.
    assert any(t["author"] == _person(SAM) for t in turns)


def test_attribution_me_is_the_owner_too() -> None:
    last = _turns()[-1]
    assert last["author"] == _person(ALEX)
    assert last["content"] == "Mine too."


def test_a_named_speaker_is_the_attendee_with_that_name() -> None:
    second = _turns()[1]
    assert second["author"] == _person(SAM)
    assert second["content"] == "Morning."


def test_any_other_speaker_is_the_meetings_room_with_the_label_granola_gave() -> None:
    turns = _turns()
    by_granola = [t for t in turns if t["author"] == room_of(series_of(WEEKLY_1))]
    # A diarization label, a bare "them", and a name that's no attendee's:
    # each its own turn, never guessed to be a person.
    assert [t["metadata"]["speaker"] for t in by_granola] == [
        "Speaker C",
        "them",
        "Pat Customer",
    ]
    assert [t["content"] for t in by_granola] == [
        "[Speaker C] Hi, I'm new.",
        "[them] Hello.",
        "[Pat Customer] Pat here.",
    ]
    ids = [t["source_id"] for t in turns]
    assert ids == WEEKLY_1_TURNS


def test_a_long_turn_is_split_within_the_ingest_limit() -> None:
    words = "word " * 2_000
    lines = [
        {
            "speaker": {"source": "microphone"},
            "text": words,
            "start_time": f"2026-11-03T10:{m:02d}:00Z",
        }
        for m in range(20)
    ]
    turns = transcript_records(WEEKLY_1, series_of(WEEKLY_1), INSTANCE, lines)
    assert len(turns) > 1
    assert all(len(t["content"]) <= MAX_CONTENT for t in turns)
    assert "".join(t["content"] for t in turns).count("word") == 20 * 2_000


def test_a_deleted_note_becomes_deletes_for_what_was_sent() -> None:
    deletes = delete_records(
        "not_weekly00000001",
        INSTANCE,
        turns=["not_weekly00000001:turn:0001", "not_weekly00000001:turn:0002"],
        at="2026-11-07T09:00:00Z",
    )
    assert deletes == [
        {
            "op": "delete",
            "source": "granola",
            "source_instance": INSTANCE,
            "source_id": source_id,
            "revised_at": "2026-11-07T09:00:00.000Z",
        }
        for source_id in (
            "not_weekly00000001",
            "not_weekly00000001:turn:0001",
            "not_weekly00000001:turn:0002",
        )
    ]


def test_utc_is_one_zone_and_millisecond_precision() -> None:
    assert utc("2026-11-02T08:00:00+02:00") == "2026-11-02T06:00:00.000Z"
    assert utc("2026-11-02T08:00:00.123456Z") == "2026-11-02T08:00:00.123Z"


def test_no_email_is_kept_in_plain_text_in_metadata() -> None:
    # Ingest keeps an account's email only as a digest; metadata is stored as sent.
    series = series_of(WEEKLY_1)
    records = [summary_record(WEEKLY_1, series, INSTANCE), *_turns()]
    assert not any("@" in json.dumps(r["metadata"]) for r in records)


def test_a_name_two_attendees_share_is_never_guessed() -> None:
    sam_other = {"name": "Sam Roe", "email": "sam.roe@other.test"}
    meeting = note(
        "not_twosams000001",
        "2026-11-05T10:00:00Z",
        "2026-11-05T11:00:00Z",
        title="Two Sams",
        attendees=[ALEX, SAM, sam_other],
        transcript=[line("Which Sam?", "2026-11-05T10:00:05Z", name="Sam Roe")],
    )
    [turn] = transcript_records(
        meeting, series_of(meeting), INSTANCE, meeting["transcript"]
    )
    assert turn["author"] == room_of(series_of(meeting))
    assert turn["metadata"]["speaker"] == "Sam Roe"


def test_a_room_is_modeled_and_belongs_to_one_series() -> None:
    # What nobody can be named for builds memory about the meeting series, on
    # an account that is no person: no email to link it to one, not a bot.
    weekly = room_of(series_of(WEEKLY_1))
    # One account per series; its name follows the note, as the container's does.
    assert weekly["id"] == room_of(series_of(WEEKLY_2))["id"]
    assert weekly["name"] == f"{series_of(WEEKLY_1).name} (room)"
    assert "bot" not in weekly
    assert weekly["linkable"] is False  # never linked with anyone
    assert "email" not in weekly
    assert weekly["id"] != GRANOLA["id"]
    assert room_of(series_of(CUSTOMER))["id"] != weekly["id"]


def test_the_notes_account_is_modeled_but_unlinkable() -> None:
    assert "bot" not in GRANOLA
    assert GRANOLA["linkable"] is False


def test_a_rooms_name_fits_the_ingest_limit() -> None:
    long = note(
        "not_longtitle0001",
        "2026-11-05T10:00:00Z",
        "2026-11-05T11:00:00Z",
        title="x" * MAX_NAME,
    )
    room = room_of(series_of(long))
    assert len(room["name"]) <= MAX_NAME
    assert room["name"].endswith(" (room)")


def test_an_untitled_notes_room_is_its_own() -> None:
    room = room_of(series_of(UNTITLED))
    assert room["id"] == f"room:{series_of(UNTITLED).id}"
    assert room["name"].endswith(" (room)")
