"""Reading a workspace's channels, and `honcho ingest from slack`."""

import json
from pathlib import Path
from typing import Any

import pytest
from honcho_slack.client import SlackError
from honcho_slack.export import JsonlSink, SelectionError, export, read_channel, select
from honcho_slack.mapping import Container
from honcho_slack.source import SlackSource

from .fakes import TEAM, FakeSlack, message, user


class Collected:
    def __init__(self) -> None:
        self.containers: list[str] = []
        self.records: list[dict[str, Any]] = []
        self.accounts: list[dict[str, Any]] = []
        self.summary: dict[str, Any] = {}

    def container(self, container: Container) -> None:
        self.containers.append(container.id)

    def record(self, record: dict[str, Any]) -> None:
        self.records.append(record)

    def close(self, accounts: Any, summary: dict[str, Any]) -> None:
        self.accounts = list(accounts)
        self.summary = summary


def _export(fake: FakeSlack, **kwargs: Any) -> tuple[Any, Collected]:
    collected = Collected()
    with fake.client() as client:
        stats, _ = export(client, lambda: collected, **kwargs)
    return stats, collected


def test_by_default_only_the_public_channels_the_app_is_in_are_read() -> None:
    fake = FakeSlack()
    with fake.client() as client:
        selection = select(client, None)

    assert [c.id for c in selection.channels] == ["C1DEV"]
    # Left out and said so: the app isn't in it.
    assert [c.id for c in selection.not_joined] == ["C2RANDOM"]


def test_a_private_channel_is_read_only_when_named() -> None:
    fake = FakeSlack()
    with fake.client() as client:
        selection = select(client, {"G1LEADS", "C1DEV"})

    assert [c.id for c in selection.channels] == ["C1DEV", "G1LEADS"]
    assert selection.channels[1].private is True


def test_naming_a_channel_the_app_is_not_in_or_that_is_unknown_is_refused() -> None:
    fake = FakeSlack()
    with fake.client() as client:
        with pytest.raises(SelectionError, match="#random"):
            select(client, {"C2RANDOM"})
        with pytest.raises(SelectionError, match="C9GONE"):
            select(client, {"C9GONE"})


def test_a_channels_history_and_thread_replies_arrive_oldest_first() -> None:
    stats, collected = _export(FakeSlack(page=2))

    assert collected.containers == ["C1DEV"]
    assert [r["source_id"] for r in collected.records] == [
        "C1DEV:1000.000100",  # the thread's parent
        "C1DEV:1001.500000",  # a reply, merged in by time
        "C1DEV:1002.000100",  # an integration's message
        "C1DEV:1003.000100",  # a reply also sent to the channel: once
        "C1DEV:1004.000100",
    ]
    assert stats.records == 5
    assert stats.skipped == {"notice_or_empty": 1}  # the join
    assert stats.complete
    reply = collected.records[1]
    assert reply["metadata"]["reply_to"] == "C1DEV:1000.000100"
    assert collected.records[3]["metadata"]["broadcast"] is True
    assert collected.records[2]["author"] == {
        "id": "B1DEPLOY",
        "name": "deploys",
        "bot": True,
    }
    assert collected.records[4]["revised_at"] is not None


def test_the_accounts_and_summary_are_kept_for_a_file_export() -> None:
    _, collected = _export(FakeSlack())

    by_id = {a["id"]: a for a in collected.accounts}
    assert by_id["U1JESS"]["real_name"] == "Jess Park"
    assert by_id["B1DEPLOY"]["bot"] is True
    assert collected.summary["source_instance"] == TEAM
    assert collected.summary["public_channels_not_joined"] == ["C2RANDOM"]


def test_an_account_from_another_workspace_is_looked_up_once() -> None:
    fake = FakeSlack()
    fake.other_users["U5GUEST"] = user(
        "U5GUEST", "guest", profile={"real_name": "Guest Li"}
    )
    fake.history["C1DEV"] = [
        message("1.000001", "U5GUEST", "hello from the partner team"),
        message("2.000001", "U5GUEST", "again"),
    ]
    _, collected = _export(fake)

    assert {r["author"]["name"] for r in collected.records} == {"Guest Li"}
    assert fake.calls.count("users.info") == 1


def test_rate_limits_are_waited_out() -> None:
    fake = FakeSlack()
    fake.rate_limit_next = {"conversations.history", "users.list"}
    stats, collected = _export(fake)

    assert stats.records == 5
    assert len(collected.records) == 5


def test_a_channel_slack_refuses_is_reported_and_the_rest_still_read() -> None:
    fake = FakeSlack()
    fake.channels[0]["is_member"] = True
    fake.channels[1]["is_member"] = True
    fake.history["C2RANDOM"] = [message("5.000001", "U2MAYA", "hi")]
    real = fake.handle

    def refuse_dev(request: Any) -> Any:
        if "conversations.history" in str(request.url) and "C1DEV" in str(request.url):
            import httpx

            return httpx.Response(200, json={"ok": False, "error": "not_in_channel"})
        return real(request)

    fake.handle = refuse_dev  # type: ignore[method-assign]
    stats, collected = _export(fake)

    assert stats.unreadable == ["C1DEV"]
    assert not stats.complete
    assert [r["source_id"] for r in collected.records] == ["C2RANDOM:5.000001"]


def test_the_limit_counts_records_per_channel() -> None:
    _, collected = _export(FakeSlack(), limit_per_container=2)

    assert [r["source_id"] for r in collected.records] == [
        "C1DEV:1000.000100",
        "C1DEV:1001.500000",
    ]


def test_a_read_after_a_point_finds_new_replies_to_recent_threads() -> None:
    fake = FakeSlack()
    with fake.client() as client:
        newer = read_channel(client, "C1DEV", oldest="1001.000000", threads_since="900")
        without_lookback = read_channel(client, "C1DEV", oldest="1001.000000")

    assert [m["ts"] for m in newer] == [
        "1001.000100",  # the join notice: a message, if not a record
        "1001.500000",
        "1002.000100",
        "1003.000100",
        "1004.000100",
    ]
    # Without looking back, the reply to the older thread isn't found.
    assert "1001.500000" not in [m["ts"] for m in without_lookback]


def test_a_file_export_writes_owner_only_files(tmp_path: Path) -> None:
    out = tmp_path / "export"
    fake = FakeSlack()
    with fake.client() as client:
        export(client, lambda: JsonlSink(out))

    records = [
        json.loads(line) for line in (out / "records.jsonl").read_text().splitlines()
    ]
    assert len(records) == 5
    assert (out / "records.jsonl").stat().st_mode & 0o777 == 0o600
    assert json.loads((out / "export.json").read_text())["complete"] is True


class CliSink:
    def __init__(self) -> None:
        self.containers: list[str] = []
        self.records: list[Any] = []

    def container(self, name: str) -> None:
        self.containers.append(name)

    def record(self, record: Any) -> None:
        self.records.append(record)


def _token(tmp_path: Path) -> str:
    path = tmp_path / "token"
    path.write_text("xoxb-test\n")
    return str(path)


def test_ingest_from_slack_hands_the_cli_each_channel_and_its_records(
    tmp_path: Path,
) -> None:
    fake = FakeSlack()
    source = SlackSource(make_client=lambda _token: fake.client())
    sink = CliSink()

    code = source.main(["--token-file", _token(tmp_path), "--channel", "C1DEV"], sink)

    assert code == 0
    assert sink.containers == ["#dev"]
    assert len(sink.records) == 5


def test_ingest_from_slack_says_when_the_token_is_refused(tmp_path: Path) -> None:
    fake = FakeSlack()
    fake.refuse["auth.test"] = "invalid_auth"
    source = SlackSource(make_client=lambda _token: fake.client())

    with pytest.raises(SystemExit, match="Slack refused the token"):
        source.main(["--token-file", _token(tmp_path)], CliSink())


def test_a_missing_scope_names_the_scope_slack_wants() -> None:
    fake = FakeSlack()
    real = fake.handle

    def missing(request: Any) -> Any:
        if "users.list" in str(request.url):
            import httpx

            return httpx.Response(
                200,
                json={"ok": False, "error": "missing_scope", "needed": "users:read"},
            )
        return real(request)

    fake.handle = missing  # type: ignore[method-assign]
    with fake.client() as client, pytest.raises(SlackError, match="needs users:read"):
        list(client.users())


def test_channels_fall_back_to_public_ones_without_the_private_scope() -> None:
    import httpx

    fake = FakeSlack()
    real = fake.handle
    asked: list[str] = []

    def no_groups(request: Any) -> Any:
        if "conversations.list" in str(request.url):
            types = request.url.params.get("types", "")
            asked.append(types)
            if "private_channel" in types:
                return httpx.Response(
                    200,
                    json={
                        "ok": False,
                        "error": "missing_scope",
                        "needed": "groups:read",
                    },
                )
        return real(request)

    fake.handle = no_groups  # type: ignore[method-assign]
    with fake.client() as client:
        found = list(client.channels())

    assert found
    assert asked[0] == "public_channel,private_channel"
    assert set(asked[1:]) == {"public_channel"}


def test_a_rate_limit_slack_reports_in_the_body_is_waited_out_then_given_up() -> None:
    import httpx
    from honcho_slack.client import SlackClient

    waits: list[float] = []
    calls = {"n": 0}

    def limited(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] <= 3:
            return httpx.Response(
                200,
                json={"ok": False, "error": "ratelimited"},
                headers={"Retry-After": "7"},
            )
        return httpx.Response(200, json={"ok": True, "team_id": TEAM})

    with SlackClient(
        "xoxb-test", transport=httpx.MockTransport(limited), sleep=waits.append
    ) as client:
        assert client.team()["team_id"] == TEAM
    assert waits == [7.0, 7.0, 7.0]

    def always(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"ok": False, "error": "ratelimited"})

    with (
        SlackClient(
            "xoxb-test", transport=httpx.MockTransport(always), sleep=lambda _s: None
        ) as client,
        pytest.raises(SlackError, match="still rate limited"),
    ):
        client.team()


def test_a_broadcast_reply_is_kept_as_its_thread_has_it() -> None:
    fake = FakeSlack()
    # The channel's copy of the broadcast leaves out its attachment.
    full = dict(fake.replies[("C1DEV", "1000.000100")][1])
    full["attachments"] = [{"text": "trace attached"}]
    fake.replies[("C1DEV", "1000.000100")][1] = full
    _, collected = _export(fake)

    [broadcast] = [
        r for r in collected.records if r["source_id"] == "C1DEV:1003.000100"
    ]
    assert broadcast["content"].endswith("trace attached")
    assert broadcast["metadata"]["broadcast"] is True


def test_text_files_follow_their_message_and_the_rest_stay_names(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake = FakeSlack()
    refused = fake.share("F2", "refused.md", b"x")
    del fake.files[refused["url_private"]]
    elsewhere = {
        "id": "F3",
        "name": "drive.md",
        "url_private": "https://docs.example/1",
    }
    fake.history["C1DEV"] = [
        message(
            "1000.000100",
            "U1JESS",
            "The plan, see <#C2RANDOM> and <#G1LEADS>",
            subtype="file_share",
            files=[fake.share("F1", "plan.md", b"# Plan\nShip"), refused, elsewhere],
        ),
        message("1001.000100", "U2MAYA", "after"),
    ]
    stats, collected = _export(fake)

    posted, file, after = collected.records
    # A private channel nobody selected isn't named.
    assert posted["content"] == (
        "The plan, see #random and <#G1LEADS>"
        "\n[file: plan.md]\n[file: refused.md]\n[file: drive.md]"
    )
    link = "https://team.slack.com/archives/C1DEV/p1000000100"
    assert posted["metadata"]["url"] == link
    assert file["source_id"] == "C1DEV:1000.000100:file:F1"
    assert file["content"] == "[attachment: plan.md]\n# Plan\nShip"
    assert file["metadata"]["attachment_of"] == posted["source_id"]
    assert file["metadata"]["url"] == link
    assert after["source_id"] == "C1DEV:1001.000100"
    assert stats.records == 3
    assert "files:read" in caplog.text
    # The token goes to Slack and nowhere else.
    assert [r.url.host for r in fake.file_requests] == ["files.slack.com"] * 2
    assert all("Authorization" in r.headers for r in fake.file_requests)
