"""Walking teams through a fake Linear GraphQL API, into JSONL and ingest."""

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, final

import httpx
import pytest
from honcho import HonchoError
from honcho_linear.__main__ import main
from honcho_linear.client import LinearClient, LinearError
from honcho_linear.export import (
    IngestError,
    IngestSink,
    JsonlSink,
    SelectionError,
    export,
    select,
)
from honcho_linear.source import SOURCE

from .fakes import KEY, SAM, FakeLinear
from .fakes import client_for as _client


def _read(directory: Path, name: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (directory / name).read_text().splitlines()]


def test_export_writes_a_team_as_one_session_in_time_order(tmp_path: Path) -> None:
    fake = FakeLinear()
    out = tmp_path / "export"

    stats, _ = export(
        _client(fake), ["ENG"], False, lambda: JsonlSink(out), projects=False
    )

    records = _read(out, "records.jsonl")
    assert stats.complete
    assert [r["source_id"] for r in records] == [
        "c-7",  # written in Linear on an issue synced from GitHub
        "i-3",
        "i-1",
        "c-1",
        "c-2",
        "c-3",  # from the comments' second read
        "i-2",  # 08:00+02:00 is 06:00 UTC, so it sorts by UTC time
        "c-4",
    ]  # c-5 has no text
    assert stats.skipped["empty"] == 1
    # The GitHub connector reads these, with their real authors.
    assert stats.skipped["synced_from_github"] == 3
    times = [r["created_at"] for r in records]
    assert times == sorted(times)
    assert {r["container"]["id"] for r in records} == {"t-eng"}
    assert {r["source_instance"] for r in records} == {"org-1"}
    by_id = {r["source_id"]: r for r in records}

    opened = by_id["i-1"]
    assert opened["content"] == (
        "Opened ENG-1: Crash on login\nIt crashes.\n\n"
        + "See [@sam](https://linear.app/acme/profiles/sam)."
    )
    assert opened["revised_at"] == "2026-11-05T00:00:00.000Z"
    assert opened["author"] == {
        "id": "u-alex",
        "name": "Alex Doe",
        "handle": "alex",
        "aliases": ["alex"],
        "email": "alex@acme.test",
    }
    # The assignee first, then the profile link's person.
    assert [p["id"] for p in opened["participants"]] == ["u-new", "u-sam"]
    assert opened["metadata"] == {
        "team": "ENG",
        "kind": "issue",
        "url": "https://linear.app/acme/issue/ENG-1",
        "issue": "ENG-1",
        "thread": "issue:i-1",
        "state": "In Progress",
        "state_type": "started",
        "project": "Launch",
    }

    reply = by_id["c-2"]
    assert reply["content"] == "Comment on ENG-1:\nOn it, @newbie and `@alex`."
    # The later of its own edit and its issue's last update: an issue moved to
    # another team renames every comment's header.
    assert reply["revised_at"] == "2026-11-05T00:00:00.000Z"
    assert reply["metadata"]["reply_to"] == "c-1"
    # The comment it answers, then the mention; `@alex` in code is no mention.
    assert [p["id"] for p in reply["participants"]] == ["u-sam", "u-new"]

    assert by_id["c-3"]["author"]["id"] == "external:x-1"
    assert "bot" not in by_id["c-3"]["author"]
    assert by_id["i-3"]["author"]["name"] == "Pat Customer"
    assert by_id["i-2"]["author"] == {
        "id": "bot:sentry:Sentry",
        "name": "Sentry",
        "bot": True,
    }
    assert by_id["i-2"]["content"] == "Opened ENG-2: Error spike"
    assert by_id["c-4"]["author"]["bot"] is True

    accounts = {a["id"]: a for a in _read(out, "accounts.jsonl")}
    assert set(accounts) == {
        "u-alex",
        "u-sam",
        "u-new",
        "u-agent",
        "external:x-1",
        "bot:sentry:Sentry",
    }
    assert accounts["u-agent"]["bot"] is True
    # A name that's just an email address gives way to the display name.
    assert accounts["u-new"]["name"] == "newbie"
    assert accounts["u-new"]["email"] == "nia@acme.test"
    containers = _read(out, "containers.jsonl")
    assert containers == [
        {
            "id": "t-eng",
            "name": "ENG team",
            "parent_id": "org-1",
            "kind": "team",
            "key": "ENG",
            "visibility": "public",
            "members": ["u-alex", "u-new", "u-sam"],
        }
    ]
    summary = json.loads((out / "export.json").read_text())
    assert summary["complete"] is True
    assert summary["workspace"] == "acme"
    assert summary["requests"] > 0


def test_github_synced_records_can_be_kept(tmp_path: Path) -> None:
    out = tmp_path / "export"

    stats, _ = export(
        _client(FakeLinear()),
        ["ENG"],
        False,
        lambda: JsonlSink(out),
        keep_github_synced=True,
    )

    by_id = {r["source_id"]: r for r in _read(out, "records.jsonl")}
    assert "synced_from_github" not in stats.skipped
    assert by_id["i-4"]["author"] == {
        "id": "bot:integration:github:gh-1",
        "name": "GitHub",
        "bot": True,
    }
    assert "c-6" in by_id
    assert "c-8" in by_id


def test_since_asks_linear_for_issues_updated_since(tmp_path: Path) -> None:
    fake = FakeLinear()
    out = tmp_path / "export"

    export(
        _client(fake),
        ["ENG"],
        False,
        lambda: JsonlSink(out),
        since="2026-11-04T00:00:00.000Z",
    )

    ids = [
        r["source_id"]
        for r in _read(out, "records.jsonl")
        if r["container"]["id"] == "t-eng"
    ]
    assert ids == ["i-1", "c-1", "c-2", "c-3"]  # a recent issue comes whole
    filters = [v.get("filter") for q, v in fake.queries if "issues(first:" in q]
    since = {"gte": "2026-11-04T00:00:00.000Z"}
    # Updated since, or with a comment changed since.
    assert filters[0] == {
        "or": [{"updatedAt": since}, {"comments": {"some": {"updatedAt": since}}}]
    }


def test_all_teams_means_public_ones_and_private_ones_must_be_named() -> None:
    fake = FakeLinear()

    assert [t.key for t in select(_client(fake), [], True)] == ["ENG", "OPS"]
    assert [t.key for t in select(_client(fake), ["SEC"], True)] == [
        "ENG",
        "OPS",
        "SEC",
    ]


def test_a_bad_selection_makes_no_sink() -> None:
    fake = FakeLinear()
    made: list[str] = []

    def make_sink() -> JsonlSink:
        made.append("sink")
        raise AssertionError("no sink for a bad selection")

    for keys, all_teams in ((["NOPE"], False), ([], False)):
        with pytest.raises(SelectionError):
            export(_client(fake), keys, all_teams, make_sink)
    assert made == []


def test_an_unreadable_team_sends_nothing_and_the_export_is_incomplete(
    tmp_path: Path,
) -> None:
    fake = FakeLinear()
    fake.forbidden = {"t-eng"}
    out = tmp_path / "export"

    stats, _ = export(_client(fake), ["ENG", "OPS"], False, lambda: JsonlSink(out))

    assert not stats.complete
    assert list(stats.unreadable) == ["ENG"]
    # Linear's message can quote data; only its code is kept.
    assert "secret" not in stats.unreadable["ENG"]
    assert "FORBIDDEN at team" in stats.unreadable["ENG"]
    # The project ENG shares with OPS is read with OPS instead.
    assert {r["container"]["id"] for r in _read(out, "records.jsonl")} == {"p-1"}
    assert [c["name"] for c in _read(out, "containers.jsonl")] == ["OPS team", "Launch"]


def test_rate_limits_wait_for_linears_reset() -> None:
    calls: list[int] = []
    slept: list[float] = []

    def handle(request: httpx.Request) -> httpx.Response:
        del request
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(
                400,
                headers={
                    "X-RateLimit-Requests-Remaining": "0",
                    # Epoch milliseconds: 30s after the fake clock's 1000s.
                    "X-RateLimit-Requests-Reset": "1030000",
                },
                json={"errors": [{"extensions": {"code": "RATELIMITED"}}]},
            )
        return httpx.Response(200, json={"data": {"organization": {"id": "o"}}})

    client = LinearClient(
        KEY,
        transport=httpx.MockTransport(handle),
        sleep=slept.append,
        now=lambda: 1_000.0,
    )
    assert client.query("query { organization { id } }") == {
        "organization": {"id": "o"}
    }
    assert slept == [31.0]


def test_a_nearly_spent_budget_waits_before_the_next_query() -> None:
    slept: list[float] = []

    def handle(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            headers={
                "X-RateLimit-Complexity-Remaining": "100",
                "X-RateLimit-Complexity-Reset": "1060000",
            },
            json={"data": {}},
        )

    client = LinearClient(
        KEY,
        transport=httpx.MockTransport(handle),
        sleep=slept.append,
        now=lambda: 1_000.0,
    )
    client.query("query { viewer { id } }")
    assert slept == [61.0]


def test_a_refused_key_fails_without_retrying_or_echoing() -> None:
    calls: list[int] = []

    def handle(request: httpx.Request) -> httpx.Response:
        del request
        calls.append(1)
        return httpx.Response(
            400,
            json={
                "errors": [
                    {"message": KEY, "extensions": {"code": "AUTHENTICATION_ERROR"}}
                ]
            },
        )

    client = LinearClient(
        KEY, transport=httpx.MockTransport(handle), sleep=lambda _s: None
    )
    with pytest.raises(LinearError) as raised:
        client.query("query { viewer { id } }")
    assert not raised.value.retryable
    assert KEY not in str(raised.value)
    assert calls == [1]


def test_server_errors_are_retried_then_reported() -> None:
    calls: list[int] = []

    def handle(request: httpx.Request) -> httpx.Response:
        del request
        calls.append(1)
        return httpx.Response(502, text="bad gateway")

    client = LinearClient(
        KEY, transport=httpx.MockTransport(handle), sleep=lambda _s: None
    )
    with pytest.raises(LinearError) as raised:
        client.query("query { viewer { id } }")
    assert raised.value.retryable
    assert len(calls) == 6


def test_an_oauth_token_is_sent_as_bearer() -> None:
    seen: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["Authorization"])
        return httpx.Response(200, json={"data": {}})

    LinearClient("oauth-token", transport=httpx.MockTransport(handle)).query(
        "query { a }"
    )
    assert seen == ["Bearer oauth-token"]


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


def test_ingest_sends_a_team_at_a_time_deriving_later() -> None:
    fake = FakeLinear()
    ingester = _FakeIngester()
    sink = IngestSink("http://x", "acme", client=ingester)

    export(_client(fake), ["ENG", "OPS"], False, lambda: sink, projects=False)

    assert len(ingester.batches) == 1  # OPS has no issues
    batch, derive = ingester.batches[0]
    assert derive == "later"
    # The agent's comment, which no person answered, is held back.
    assert "c-4" not in {r["source_id"] for r in batch}
    assert sink.held_back == 2  # the agent's comment and Sentry's issue
    assert sink.outcomes["created"] == len(batch)


def test_a_refused_batch_doesnt_quote_its_records() -> None:
    sink = IngestSink("http://x", "acme", client=_FakeIngester(fail=True))
    with pytest.raises(IngestError) as raised:
        export(_client(FakeLinear()), ["ENG"], False, lambda: sink)
    assert "Crash" not in str(raised.value)
    assert "422" in str(raised.value)


def test_the_cli_refuses_an_output_directory_inside_git(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    key_file = tmp_path / "key"
    key_file.write_text(KEY)
    with pytest.raises(SystemExit) as raised:
        main(
            [
                "export",
                "--key-file",
                str(key_file),
                "--team",
                "ENG",
                "--out",
                str(tmp_path / "out"),
            ]
        )
    assert "git checkout" in str(raised.value)


@final
class _CliSink:
    def __init__(self) -> None:
        self.containers: list[str] = []
        self.records: list[Mapping[str, Any]] = []

    def container(self, name: str) -> None:
        self.containers.append(name)

    def record(self, record: Mapping[str, Any]) -> None:
        self.records.append(record)


def test_the_cli_source_hands_over_each_team(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeLinear()
    key_file = tmp_path / "key"
    key_file.write_text(KEY + "\n")
    monkeypatch.setattr(
        "honcho_linear.source.LinearClient",
        lambda key: _client(fake) if key == KEY else None,  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    )
    sink = _CliSink()

    code = SOURCE.main(["--key-file", str(key_file), "--team", "ENG"], sink)

    assert code == 0
    assert sink.containers == ["ENG", "Launch", "Old"]
    assert len([r for r in sink.records if r["container"]["id"] == "t-eng"]) == 8


def test_projects_are_their_own_sessions_with_updates_and_documents(
    tmp_path: Path,
) -> None:
    out = tmp_path / "export"

    stats, _ = export(
        _client(FakeLinear()), ["ENG", "OPS"], False, lambda: JsonlSink(out)
    )

    records = [r for r in _read(out, "records.jsonl") if r["container"]["id"] == "p-1"]
    assert stats.projects == 2  # Launch once, though both teams have it; Old
    assert sorted(r["metadata"]["kind"] for r in records) == [
        "comment",
        "comment",
        "document",
        "document",
        "document",
        "project",
        "project_update",
    ]
    times = [r["created_at"] for r in records]
    assert times == sorted(times)
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_kind.setdefault(r["metadata"]["kind"], []).append(r)

    (project,) = by_kind["project"]
    assert (
        project["content"]
        == "Project Launch\nShip v2.\n\n## Goal\nShip it by @sam's date."
    )
    assert project["source_id"].startswith("p-1:")
    assert project["created_at"] == "2026-11-10T00:00:00.000Z"
    assert [p["id"] for p in project["participants"]] == ["u-sam"]  # the lead
    assert project["metadata"]["project"] == "Launch"

    (update,) = by_kind["project_update"]
    assert update["content"] == "Project update (on track):\nGoing well."
    assert update["metadata"]["health"] == "on track"

    documents = by_kind["document"]
    # Over the ingest limit: split at its headings, each part with the header.
    assert [d["metadata"]["part"] for d in documents] == [1, 2, 3]
    assert all(len(d["content"]) <= 25_000 for d in documents)
    assert documents[0]["content"].startswith(
        "Document: Design (part 1 of 3)\n# Part 1"
    )
    assert documents[1]["content"].startswith(
        "Document: Design (part 2 of 3)\n# Part 2"
    )
    version = documents[0]["metadata"]["version"]
    assert [d["source_id"] for d in documents] == [
        f"d-1:{version}:001",
        f"d-1:{version}:002",
        f"d-1:{version}:003",
    ]
    assert documents[0]["author"]["id"] == "u-alex"
    assert [p["id"] for p in documents[0]["participants"]] == ["u-new"]
    # A private document and a trashed one are never read.
    assert not any(r["metadata"].get("document_id") in ("d-2", "d-3") for r in records)

    comments = {r["source_id"]: r for r in by_kind["comment"]}
    assert comments["uc-1"]["content"] == "Comment on a project update:\nNice."
    assert comments["uc-1"]["metadata"]["project_update"] == "u-1"
    assert comments["dc-1"]["content"] == "Comment on a document:\nLGTM"
    assert comments["dc-1"]["metadata"]["document_id"] == "d-1"

    containers = {c["id"]: c for c in _read(out, "containers.jsonl")}
    assert containers["p-1"]["kind"] == "project"
    assert containers["p-1"]["members"] == ["u-alex", "u-sam"]


def test_a_changed_document_is_a_new_version_beside_the_old(tmp_path: Path) -> None:
    fake = FakeLinear()
    first, second = tmp_path / "first", tmp_path / "second"
    export(_client(fake), ["ENG"], False, lambda: JsonlSink(first))
    fake.documents[0]["content"] = "# Short now"
    fake.documents[0]["updatedAt"] = "2026-11-20T00:00:00.000Z"
    export(_client(fake), ["ENG"], False, lambda: JsonlSink(second))

    def document_ids(directory: Path) -> set[str]:
        return {
            r["source_id"]
            for r in _read(directory, "records.jsonl")
            if r["metadata"]["kind"] == "document"
        }

    before, after = document_ids(first), document_ids(second)
    assert len(before) == 3 and len(after) == 1
    assert not before & after  # a new version, not an edit ingest would refuse
    (new,) = [
        r for r in _read(second, "records.jsonl") if r["metadata"]["kind"] == "document"
    ]
    assert new["created_at"] == "2026-11-20T00:00:00.000Z"
    assert "part" not in new["metadata"]


def test_since_reads_what_changed_in_projects_and_what_was_commented_on(
    tmp_path: Path,
) -> None:
    fake = FakeLinear()
    # An old update, commented on lately.
    fake.updates[0]["updatedAt"] = "2026-01-01T00:00:00.000Z"
    fake.changed_comments = [
        {
            "id": "uc-1",
            "updatedAt": "2026-11-30T00:00:00.000Z",
            "projectUpdate": {"id": "u-1"},
            "documentContent": None,
        }
    ]
    out = tmp_path / "export"

    export(
        _client(fake),
        ["ENG"],
        False,
        lambda: JsonlSink(out),
        since="2026-11-15T00:00:00.000Z",
    )

    ids = {r["source_id"] for r in _read(out, "records.jsonl")}
    # The update comes whole for its new comment; the project's own text and
    # the document, unchanged since, don't come at all.
    assert {"u-1", "uc-1"} <= ids
    assert not any(i.startswith(("p-1:", "d-1:")) for i in ids)
    assert "dc-1" not in ids


def test_projects_can_be_left_out(tmp_path: Path) -> None:
    out = tmp_path / "export"
    stats, _ = export(
        _client(FakeLinear()), ["ENG"], False, lambda: JsonlSink(out), projects=False
    )
    assert stats.projects == 0
    assert {r["container"]["id"] for r in _read(out, "records.jsonl")} == {"t-eng"}


def test_a_person_mentioning_an_agent_by_its_handle_lets_its_record_in() -> None:
    fake = FakeLinear()
    fake.issues[1]["comments"]["nodes"].append(
        {
            **fake.issues[1]["comments"]["nodes"][0],
            "id": "c-6b",
            "createdAt": "2026-11-02T08:00:00.000Z",
            "body": "Thanks @helper, that's it.",
            "user": SAM,
        }
    )
    ingester = _FakeIngester()
    sink = IngestSink("http://x", "acme", client=ingester)

    export(_client(fake), ["ENG"], False, lambda: sink, projects=False)

    sent = {r["source_id"] for batch, _ in ingester.batches for r in batch}
    assert "c-4" in sent  # the agent's comment, answered by name


def test_project_members_past_the_first_page_are_read(tmp_path: Path) -> None:
    fake = FakeLinear()
    fake.projects["p-1"]["members"] = {
        "pageInfo": {"hasNextPage": True, "endCursor": "m2"},
        "nodes": [{"id": "u-alex"}],
    }
    fake.more_members["p-1"] = [{"id": "u-alex"}, {"id": "u-sam"}, {"id": "u-new"}]
    out = tmp_path / "export"

    export(_client(fake), ["ENG"], False, lambda: JsonlSink(out))

    containers = {c["id"]: c for c in _read(out, "containers.jsonl")}
    assert containers["p-1"]["members"] == ["u-alex", "u-new", "u-sam"]
