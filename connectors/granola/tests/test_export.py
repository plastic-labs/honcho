"""Reading notes through a fake Granola API, into JSONL and ingest."""

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, final

import httpx
import pytest
from honcho import HonchoError
from honcho_granola.__main__ import main
from honcho_granola.client import GranolaClient, GranolaError
from honcho_granola.export import IngestError, IngestSink, JsonlSink, export
from honcho_granola.mapping import GRANOLA, series_of
from honcho_granola.source import SOURCE

from .fakes import (
    CUSTOMER,
    KEY,
    PRIVATE,
    WEEKLY_1,
    WEEKLY_1_TURNS,
    FakeGranola,
    in_folder,
)
from .fakes import client_for as _client

INSTANCE = "acme"


def _read(directory: Path, name: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (directory / name).read_text().splitlines()]


def _export(
    fake: FakeGranola, out: Path, **options: Any
) -> tuple[Any, list[dict[str, Any]]]:
    stats, _ = export(
        _client(fake), lambda: JsonlSink(out), instance=INSTANCE, **options
    )
    return stats, _read(out, "records.jsonl")


def test_export_writes_each_series_as_one_session_in_time_order(tmp_path: Path) -> None:
    fake = FakeGranola()
    slept: list[float] = []
    out = tmp_path / "export"

    stats, _ = export(_client(fake, slept), lambda: JsonlSink(out), instance=INSTANCE)

    records = _read(out, "records.jsonl")
    assert stats.complete
    assert [r["source_id"] for r in records] == [
        "not_weekly00000001",
        "not_weekly00000002",
        "not_customer000001",
        "not_untitled000001",
    ]
    # A deleted note is never exported.
    assert stats.skipped["deleted"] == 1
    assert stats.notes == 4 and stats.series == 3 and stats.records == 4
    weekly = series_of(WEEKLY_1).id
    # One container per series, named as its latest meeting wrote it.
    assert [r["container"] for r in records[:2]] == [
        {"id": weekly, "name": "Weekly sync"}
    ] * 2
    assert all(r["author"] == GRANOLA for r in records)
    assert PRIVATE not in (out / "records.jsonl").read_text()
    # Rate limited once: Granola's Retry-After is waited out.
    assert 2.0 in slept
    # Every page of the list, at the largest page size.
    listed = [p for path, p in fake.requests if path == "/v1/notes"]
    assert [p.get("cursor") for p in listed] == [None, None, "2", "4"]
    assert {p["page_size"] for p in listed} == {"30"}

    containers = _read(out, "containers.jsonl")
    assert [(c["id"], c["name"]) for c in containers] == [
        (weekly, "Weekly sync"),
        (series_of(CUSTOMER).id, "Acme / customer call"),
        ("note:not_untitled000001", "Untitled meeting (2026-11-06)"),
    ]
    assert containers[0]["notes"] == ["not_weekly00000001", "not_weekly00000002"]
    accounts = {a["id"]: a for a in _read(out, "accounts.jsonl")}
    assert accounts["granola:notes"]["bot"] is False
    assert {a["name"] for a in accounts.values()} >= {
        "Granola",
        "Alex Doe",
        "Sam Roe",
        "Pat Customer",
        "nia",
    }
    summary = json.loads((out / "export.json").read_text())
    assert summary["complete"] is True
    assert summary["source_instance"] == INSTANCE
    assert summary["skipped"] == {"deleted": 1}
    assert summary["transcripts"] is False
    assert summary["requests"] > 0


def test_transcripts_come_after_each_summary_with_a_large_one_paged(
    tmp_path: Path,
) -> None:
    fake = FakeGranola()

    stats, records = _export(fake, tmp_path / "export", transcripts=True)

    weekly = [r for r in records if r["container"]["id"] == series_of(WEEKLY_1).id]
    assert [r["source_id"] for r in weekly] == [
        "not_weekly00000001",
        *WEEKLY_1_TURNS,
        "not_weekly00000002",
        "not_weekly00000002:turn:20261110100005000",
        "not_weekly00000002:turn:20261110100015000",
    ]
    assert stats.turns == 8
    # Too large to come with the note: read a page at a time.
    pages = [
        p.get("cursor")
        for path, p in fake.requests
        if path == "/v1/notes/not_weekly00000002/transcript"
    ]
    assert pages == [None, "2"]
    by_id = {r["source_id"]: r for r in weekly}
    # The microphone is the note's owner (Sam), and a named speaker the
    # attendee with that name, their consecutive lines one turn.
    assert (
        by_id["not_weekly00000002:turn:20261110100005000"]["author"]["name"]
        == "Sam Roe"
    )
    second = by_id["not_weekly00000002:turn:20261110100015000"]
    assert second["author"]["name"] == "Alex Doe"
    assert second["content"] == "Nice.\nVery nice."


def _teams_folders(fake: FakeGranola) -> None:
    in_folder(fake, "not_weekly00000001", "Weekly sync")
    in_folder(fake, "not_weekly00000002", "Weekly sync")
    in_folder(fake, "not_customer000001", "Customer calls")


def test_folders_keep_only_notes_in_the_named_folders(tmp_path: Path) -> None:
    fake = FakeGranola()
    _teams_folders(fake)

    stats, records = _export(
        fake, tmp_path / "export", transcripts=True, folders=["weekly SYNC"]
    )

    assert {r["metadata"]["note_id"] for r in records} == {
        "not_weekly00000001",
        "not_weekly00000002",
    }
    assert stats.skipped["outside_folders"] == 2
    # A note outside the folders is never read with its transcript.
    with_transcript = [
        path
        for path, params in fake.requests
        if params.get("include") == "transcript" or path.endswith("/transcript")
    ]
    assert with_transcript
    assert not [p for p in with_transcript if "customer" in p or "untitled" in p]


def test_without_folders_every_note_comes_in(tmp_path: Path) -> None:
    fake = FakeGranola()
    _teams_folders(fake)

    stats, records = _export(fake, tmp_path / "export")

    assert len({r["metadata"]["note_id"] for r in records}) == 4
    assert not stats.skipped["outside_folders"]


def test_since_asks_for_notes_updated_since(tmp_path: Path) -> None:
    fake = FakeGranola()

    _, records = _export(fake, tmp_path / "export", since="2026-11-05T18:00:00Z")

    assert [r["source_id"] for r in records] == [
        "not_untitled000001",
        "not_weekly00000002",
    ]
    listed = [p for path, p in fake.requests if path == "/v1/notes"]
    assert listed[-1]["updated_after"] == "2026-11-05T18:00:00Z"


def test_a_note_that_is_no_longer_readable_is_skipped(tmp_path: Path) -> None:
    fake = FakeGranola()
    fake.missing = {"not_customer000001"}

    stats, records = _export(fake, tmp_path / "export")

    assert stats.complete
    assert stats.skipped["not_found"] == 1
    assert "not_customer000001" not in {r["source_id"] for r in records}


def test_transcripts_refused_for_every_note_stop_the_run_with_a_clear_error(
    tmp_path: Path,
) -> None:
    fake = FakeGranola()
    fake.no_transcripts = True

    with pytest.raises(GranolaError, match="transcripts can't be read"):
        _export(fake, tmp_path / "export", transcripts=True)

    # Without transcripts the same key reads every note.
    stats, _ = _export(fake, tmp_path / "again")
    assert stats.complete
    assert not stats.skipped["refused"]


def test_a_note_that_keeps_failing_makes_the_export_incomplete(tmp_path: Path) -> None:
    fake = FakeGranola()
    fake.failing = {"not_customer000001"}

    stats, records = _export(fake, tmp_path / "export")

    assert not stats.complete
    assert list(stats.unreadable) == ["not_customer000001"]
    # The other notes are still exported.
    assert len(records) == 3


def test_a_refused_key_fails_without_retrying_or_echoing() -> None:
    fake = FakeGranola()
    fake.rate_limit_next = 0
    fake.refuse = 401

    with pytest.raises(GranolaError) as raised:
        _client(fake).notes()
    assert not raised.value.retryable
    assert "refused" in str(raised.value)
    assert KEY not in str(raised.value)
    assert "secret detail" not in str(raised.value)
    assert len(fake.requests) == 1


def test_a_key_without_access_says_so() -> None:
    fake = FakeGranola()
    fake.rate_limit_next = 0
    fake.refuse = 403

    with pytest.raises(GranolaError) as raised:
        _client(fake).notes()
    assert raised.value.status == 403
    assert "scope" in str(raised.value)


def test_server_errors_are_retried_then_reported() -> None:
    calls: list[int] = []

    def handle(request: httpx.Request) -> httpx.Response:
        del request
        calls.append(1)
        return httpx.Response(502, text="bad gateway")

    client = GranolaClient(
        KEY, transport=httpx.MockTransport(handle), sleep=lambda _s: None
    )
    with pytest.raises(GranolaError) as raised:
        client.notes()
    assert raised.value.retryable
    assert len(calls) == 6


def test_a_burst_is_paced_to_granolas_limit() -> None:
    slept: list[float] = []

    def handle(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(200, json={"notes": [], "hasMore": False})

    client = GranolaClient(
        KEY,
        transport=httpx.MockTransport(handle),
        sleep=slept.append,
        now=lambda: 1_000.0,
    )
    for _ in range(26):
        client.notes()
    # 25 requests in five seconds, then a wait for the oldest to leave the window.
    assert slept == [5.0]


def test_the_key_is_sent_as_a_bearer_token() -> None:
    seen: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["Authorization"])
        return httpx.Response(200, json={"notes": [], "hasMore": False})

    GranolaClient(KEY, transport=httpx.MockTransport(handle)).notes()
    assert seen == [f"Bearer {KEY}"]


@final
class _Result:
    def __init__(self, outcome: str, reason: str | None = None) -> None:
        self.outcome: str = outcome
        self.reason: str | None = reason


@final
class _Response:
    def __init__(self, records: list[_Result]) -> None:
        self.records: list[_Result] = records


@final
class _FakeIngester:
    def __init__(self, fail: bool = False) -> None:
        self.batches: list[tuple[list[dict[str, Any]], Any]] = []
        self.fail: bool = fail

    def ingest(self, records: Iterable[Any], *, derive: Any = None) -> _Response:
        batch = list(records)
        self.batches.append((batch, derive))
        if self.fail:
            raise HonchoError("refused: " + json.dumps(batch)[:50], status=422)
        return _Response([_Result("created") for _ in batch])


def test_ingest_sends_a_series_at_a_time_deriving_later() -> None:
    ingester = _FakeIngester()
    sink = IngestSink("http://x", "acme", client=ingester)

    export(_client(FakeGranola()), lambda: sink, instance=INSTANCE)

    assert [len(batch) for batch, _ in ingester.batches] == [2, 1, 1]
    assert {derive for _, derive in ingester.batches} == {"later"}
    assert sink.held_back == 0
    assert sink.outcomes["created"] == 4


def test_with_bots_interacted_the_summaries_still_go() -> None:
    # The notes account isn't a bot: only unattributed turns are bot records.
    ingester = _FakeIngester()
    sink = IngestSink("http://x", "acme", client=ingester, bots="interacted")

    export(_client(FakeGranola()), lambda: sink, instance=INSTANCE)

    assert sink.held_back == 0
    assert sink.outcomes["created"] == 4


def test_a_refused_batch_doesnt_quote_its_records() -> None:
    sink = IngestSink("http://x", "acme", client=_FakeIngester(fail=True))
    with pytest.raises(IngestError) as raised:
        export(_client(FakeGranola()), lambda: sink, instance=INSTANCE)
    assert "Ship" not in str(raised.value)
    assert "422" in str(raised.value)


def _key_file(tmp_path: Path) -> Path:
    key_file = tmp_path / "key"
    key_file.write_text(KEY + "\n")
    return key_file


def test_the_cli_refuses_an_output_directory_inside_git(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    with pytest.raises(SystemExit) as raised:
        main(
            [
                "export",
                "--key-file",
                str(_key_file(tmp_path)),
                "--out",
                str(tmp_path / "out"),
            ]
        )
    assert "git checkout" in str(raised.value)


def _patch_client(
    monkeypatch: pytest.MonkeyPatch, module: str, fake: FakeGranola
) -> None:
    monkeypatch.setattr(
        f"{module}.GranolaClient",
        lambda key: _client(fake) if key == KEY else None,  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    )


def test_the_cli_lists_what_an_export_would_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _patch_client(monkeypatch, "honcho_granola.__main__", FakeGranola())

    code = main(["notes", "--key-file", str(_key_file(tmp_path))])

    assert code == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines == [
        "2026-11-10\tweekly sync!\tSam Roe\tWeekly sync",
        "2026-11-06\t(untitled)\tSam Roe\tUntitled meeting (2026-11-06)",
        "2026-11-05\tAcme / customer call\tAlex Doe\tAcme / customer call",
        "2026-11-03\tWeekly sync\tAlex Doe\tWeekly sync",
    ]


def test_the_cli_exports_to_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _patch_client(monkeypatch, "honcho_granola.__main__", FakeGranola())
    out = tmp_path / "out"

    code = main(
        [
            "export",
            "--key-file",
            str(_key_file(tmp_path)),
            "--instance",
            INSTANCE,
            "--transcripts",
            "--out",
            str(out),
        ]
    )

    assert code == 0
    assert "12 records from 4 notes in 3 series" in capsys.readouterr().out
    assert {r["source_instance"] for r in _read(out, "records.jsonl")} == {INSTANCE}


@final
class _CliSink:
    def __init__(self) -> None:
        self.containers: list[str] = []
        self.records: list[Mapping[str, Any]] = []

    def container(self, name: str) -> None:
        self.containers.append(name)

    def record(self, record: Mapping[str, Any]) -> None:
        self.records.append(record)


def test_the_cli_source_hands_over_each_series(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_client(monkeypatch, "honcho_granola.source", FakeGranola())
    sink = _CliSink()

    code = SOURCE.main(["--key-file", str(_key_file(tmp_path))], sink)

    assert code == 0
    assert sink.containers == [
        "Weekly sync",
        "Acme / customer call",
        "Untitled meeting (2026-11-06)",
    ]
    # Transcripts are read by default: 4 summaries and 8 turns.
    assert len(sink.records) == 12
    assert {r["source_instance"] for r in sink.records} == {"default"}
    # Its records are its content: the CLI's --bots defaults to all for it.
    assert SOURCE.bots == "all"
    assert SOURCE.follows is True


def test_the_cli_source_reads_no_transcripts_when_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_client(monkeypatch, "honcho_granola.source", FakeGranola())
    sink = _CliSink()

    code = SOURCE.main(
        ["--key-file", str(_key_file(tmp_path)), "--no-transcripts"], sink
    )

    assert code == 0
    assert len(sink.records) == 4


def test_the_cli_source_takes_folders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeGranola()
    _teams_folders(fake)
    _patch_client(monkeypatch, "honcho_granola.source", fake)
    sink = _CliSink()

    code = SOURCE.main(
        ["--key-file", str(_key_file(tmp_path)), "--folder", "Weekly sync"], sink
    )

    assert code == 0
    assert sink.containers == ["Weekly sync"]


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--instance", "acme corp"], "--instance"),
        (["--since", "last week"], "--since"),
        (["--interval", "5", "--follow"], "--interval"),
    ],
)
def test_the_sources_option_errors(
    tmp_path: Path, argv: list[str], message: str
) -> None:
    with pytest.raises(SystemExit) as raised:
        SOURCE.main(["--key-file", str(_key_file(tmp_path)), *argv], _CliSink())
    assert message in str(raised.value)


def test_an_empty_key_file_is_refused(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.write_text("\n")
    with pytest.raises(SystemExit) as raised:
        SOURCE.main(["--key-file", str(empty)], _CliSink())
    assert "empty" in str(raised.value)


def _openapi(monkeypatch: pytest.MonkeyPatch, participant: Any) -> None:
    schema = {"components": {"schemas": {"IngestParticipant": participant}}}

    def get(url: str, **kwargs: Any) -> httpx.Response:
        del url, kwargs
        return httpx.Response(200, json=schema)

    monkeypatch.setattr(httpx, "get", get)


def test_a_server_without_linkable_is_refused_before_anything_is_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _openapi(monkeypatch, {"properties": {"name": {}, "bot": {}}})
    with pytest.raises(IngestError, match="server"):
        IngestSink("http://x", "acme")


def test_a_server_with_linkable_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    _openapi(monkeypatch, {"properties": {"name": {}, "linkable": {}}})
    IngestSink("http://x", "acme")


def test_a_server_that_publishes_no_schema_is_taken_to_be_current(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(url: str, **kwargs: Any) -> httpx.Response:
        del url, kwargs
        raise httpx.ConnectError("no route")

    monkeypatch.setattr(httpx, "get", refuse)
    IngestSink("http://x", "acme")


def test_an_sdk_without_linkable_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    from honcho.api_types import IngestParticipant

    fields = {
        k: v for k, v in IngestParticipant.model_fields.items() if k != "linkable"
    }
    monkeypatch.setattr(IngestParticipant, "model_fields", fields)
    with pytest.raises(IngestError, match="honcho-ai"):
        IngestSink("http://x", "acme")
