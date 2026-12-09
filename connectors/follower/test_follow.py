"""The follower supervisor: configuration, secret files, restarts and logs."""

import asyncio
import os
import stat
import sys
from pathlib import Path

import follow  # pyright: ignore[reportImplicitRelativeImport]  -- a script beside its test
import pytest


def test_followers_build_one_command_per_source() -> None:
    env = {
        "FOLLOW": "discord, github linear",
        "FOLLOW_DISCORD_ARGS": "--guild 42 --channels-file /config/channels.txt",
    }

    built = follow.followers(env)

    assert [f.source for f in built] == ["discord", "github", "linear"]
    assert built[0].command == [
        "honcho",
        "ingest",
        "from",
        "discord",
        "--follow",
        "--guild",
        "42",
        "--channels-file",
        "/config/channels.txt",
    ]
    assert built[1].command == ["honcho", "ingest", "from", "github", "--follow"]


def test_source_args_are_split_like_a_shell() -> None:
    env = {"FOLLOW": "my-source", "FOLLOW_MY_SOURCE_ARGS": "--name 'two words'"}

    (built,) = follow.followers(env)

    assert built.command[-2:] == ["--name", "two words"]


def test_no_sources_means_idle() -> None:
    assert follow.followers({}) == []
    assert follow.followers({"FOLLOW": "  "}) == []


def test_a_source_named_twice_runs_once() -> None:
    assert [f.source for f in follow.followers({"FOLLOW": "slack slack"})] == ["slack"]


def test_secret_files_are_written_private_and_removed_from_env(tmp_path: Path) -> None:
    env = {"SECRET_FILE_DISCORD_TOKEN": "abc\n", "HONCHO_WORKSPACE_ID": "team"}

    rest = follow.write_secret_files(env, tmp_path)

    written = tmp_path / "discord_token"
    assert written.read_text() == "abc\n"
    assert stat.S_IMODE(written.stat().st_mode) == 0o600
    assert rest == {"HONCHO_WORKSPACE_ID": "team"}


def test_delay_doubles_and_resets_after_a_stable_run() -> None:
    assert follow.next_delay(None, ran_for=1) == follow.MIN_DELAY
    assert follow.next_delay(5.0, ran_for=1) == 10.0
    assert follow.next_delay(200.0, ran_for=1) == follow.MAX_DELAY
    assert follow.next_delay(200.0, ran_for=follow.STABLE_SECONDS) == follow.MIN_DELAY


def test_missing_workspace_is_refused_when_following() -> None:
    with pytest.raises(follow.ConfigError, match="HONCHO_WORKSPACE_ID"):
        follow.check({"FOLLOW": "discord"})
    follow.check({})  # idle needs nothing


def _python(code: str) -> list[str]:
    return [sys.executable, "-c", code]


def test_a_follower_that_exits_is_restarted(capsys: pytest.CaptureFixture[str]) -> None:
    starts = 0

    async def scenario() -> None:
        nonlocal starts
        stop = asyncio.Event()

        def started() -> None:
            nonlocal starts
            starts += 1
            if starts == 3:
                stop.set()

        await follow.supervise(
            follow.Follower("demo", _python("print('hello')")),
            dict(os.environ),
            stop,
            delays=lambda _prev, _ran: 0.01,
            on_start=started,
        )

    asyncio.run(scenario())

    assert starts == 3
    out = capsys.readouterr().out
    assert out.count("[demo] hello") >= 2
    assert "[demo] exited with 0; restarting in 0.01s" in out


def test_stop_terminates_a_running_follower() -> None:
    async def scenario() -> float:
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        loop.call_later(0.3, stop.set)
        start = loop.time()
        await follow.supervise(
            follow.Follower("sleepy", _python("import time; time.sleep(60)")),
            dict(os.environ),
            stop,
        )
        return loop.time() - start

    assert asyncio.run(scenario()) < 10


def test_a_line_longer_than_the_reader_limit_does_not_stop_the_supervisor(
    capsys: pytest.CaptureFixture[str],
) -> None:
    starts = 0

    async def scenario() -> None:
        nonlocal starts
        stop = asyncio.Event()

        def started() -> None:
            nonlocal starts
            starts += 1
            if starts == 2:
                stop.set()

        await follow.supervise(
            follow.Follower("loud", _python("print('x' * 200_000); print('after')")),
            dict(os.environ),
            stop,
            delays=lambda _prev, _ran: 0.01,
            on_start=started,
        )

    asyncio.run(scenario())

    assert starts == 2
    out = capsys.readouterr().out
    assert "[loud] after" in out
    assert "[loud] xxxx" in out
