"""Keep `honcho ingest from <source> --follow` running for each configured source.

The container's entry point. Everything comes from the environment:

- `FOLLOW`: the sources to follow, separated by spaces or commas, such as
  `discord github linear`. Empty, the container idles, so imports can be run
  by hand in it (`fly ssh console`, `docker exec`).
- `FOLLOW_<SOURCE>_ARGS`: that source's own options, split like a shell line,
  such as `FOLLOW_DISCORD_ARGS="--guild 123 --token-file /run/secrets/discord"`.
  `<SOURCE>` is the name upper-cased, with `-` as `_`.
- `SECRET_FILE_<NAME>`: written to `/run/secrets/<name>` (lower-cased, mode
  600) at start and removed from the followers' environment, for options that
  take a file, such as `--token-file`. Hosts like Fly hand secrets over as
  environment variables.
- `HONCHO_BASE_URL`, `HONCHO_API_KEY`, `HONCHO_WORKSPACE_ID`: read by the CLI.

A follower that exits is started again after a delay that doubles from 5
seconds to 5 minutes, and resets once a run has lasted 10 minutes; where it
resumes is saved on the Honcho server. Each line a follower prints is prefixed
with its source. SIGTERM and SIGINT stop every follower and exit.

Standard library only: it runs in the same environment as the CLI.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import shlex
import signal
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

SECRETS_DIR = Path("/run/secrets")
SECRET_PREFIX = "SECRET_FILE_"
MIN_DELAY = 5.0
MAX_DELAY = 300.0
# A run this long counts as healthy: the next restart starts from MIN_DELAY.
STABLE_SECONDS = 600.0
# How long a follower gets to exit after SIGTERM before it is killed.
STOP_GRACE_SECONDS = 10.0
# Output: read in chunks; a longer line is printed cut to MAX_LINE_CHARS, and a
# line still unfinished past MAX_PENDING_BYTES is printed as it stands.
READ_CHUNK = 65536
MAX_LINE_CHARS = 10_000
MAX_PENDING_BYTES = 1 << 20


class ConfigError(Exception):
    """The environment can't start the followers."""


@dataclass(frozen=True)
class Follower:
    source: str
    command: list[str]


def _env_name(source: str) -> str:
    return re.sub(r"[^A-Z0-9]", "_", source.upper())


def followers(env: Mapping[str, str]) -> list[Follower]:
    """One follower per source named in `FOLLOW`, in order, each once."""
    sources = [s for s in re.split(r"[\s,]+", env.get("FOLLOW", "")) if s]
    built: list[Follower] = []
    for source in dict.fromkeys(sources):
        args = shlex.split(env.get(f"FOLLOW_{_env_name(source)}_ARGS", ""))
        built.append(
            Follower(source, ["honcho", "ingest", "from", source, "--follow", *args])
        )
    return built


def check(env: Mapping[str, str]) -> None:
    """Refuse to follow without a workspace: the CLI would ask for one and exit."""
    if followers(env) and not env.get("HONCHO_WORKSPACE_ID"):
        raise ConfigError("HONCHO_WORKSPACE_ID is required to follow sources")


def write_secret_files(env: Mapping[str, str], directory: Path) -> dict[str, str]:
    """Write each `SECRET_FILE_<NAME>` to `directory/<name>`; the env without them."""
    rest: dict[str, str] = {}
    for key, value in env.items():
        if not key.startswith(SECRET_PREFIX) or len(key) == len(SECRET_PREFIX):
            rest[key] = value
            continue
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / key[len(SECRET_PREFIX) :].lower()
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(value)
        os.chmod(path, 0o600)
    return rest


def next_delay(previous: float | None, ran_for: float) -> float:
    """Seconds to wait before starting a follower that just exited."""
    if previous is None or ran_for >= STABLE_SECONDS:
        return MIN_DELAY
    return min(max(previous * 2, MIN_DELAY), MAX_DELAY)


def _say(source: str, line: str) -> None:
    print(f"[{source}] {line}", flush=True)


def _text(line: bytes) -> str:
    text = line.decode(errors="replace").rstrip("\r")
    if len(text) <= MAX_LINE_CHARS:
        return text
    return f"{text[:MAX_LINE_CHARS]}… ({len(text) - MAX_LINE_CHARS:,} more characters)"


async def _relay(source: str, stream: asyncio.StreamReader) -> None:
    """Print the follower's output line by line, prefixed with its source.

    Read in chunks rather than with `readline()`, which raises on a line longer
    than the reader's limit; one long line must not stop the supervisor.
    """
    pending = b""
    try:
        while chunk := await stream.read(READ_CHUNK):
            pending += chunk
            *lines, pending = pending.split(b"\n")
            for line in lines:
                _say(source, _text(line))
            if len(pending) > MAX_PENDING_BYTES:
                _say(source, _text(pending))
                pending = b""
        if pending:
            _say(source, _text(pending))
    except Exception as e:  # noqa: BLE001 -- the follower keeps running unrelayed
        _say(source, f"output unreadable: {e!r}")


async def _stop_process(process: asyncio.subprocess.Process) -> None:
    if process.returncode is not None:
        return
    process.terminate()
    try:
        await asyncio.wait_for(process.wait(), STOP_GRACE_SECONDS)
    except TimeoutError:
        process.kill()
        await process.wait()


async def supervise(
    follower: Follower,
    env: Mapping[str, str],
    stop: asyncio.Event,
    *,
    delays: Callable[[float | None, float], float] = next_delay,
    on_start: Callable[[], None] | None = None,
) -> None:
    """Run `follower` until `stop` is set, starting it again whenever it exits."""
    loop = asyncio.get_running_loop()
    delay: float | None = None
    while not stop.is_set():
        started = loop.time()
        try:
            process = await asyncio.create_subprocess_exec(
                *follower.command,
                env=dict(env),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
        except OSError as e:
            code: int | str = f"an error ({e})"
        else:
            if on_start is not None:
                on_start()
            assert process.stdout is not None
            relay = asyncio.create_task(_relay(follower.source, process.stdout))
            stopping = asyncio.create_task(stop.wait())
            exited = asyncio.create_task(process.wait())
            await asyncio.wait({stopping, exited}, return_when=asyncio.FIRST_COMPLETED)
            stopping.cancel()
            if stop.is_set():
                await _stop_process(process)
                await relay
                return
            await relay
            code = exited.result()
        delay = delays(delay, loop.time() - started)
        _say(follower.source, f"exited with {code}; restarting in {delay:g}s")
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), delay)


async def run(env: Mapping[str, str]) -> int:
    """Start every follower and wait for a stop signal."""
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    configured = followers(env)
    if not configured:
        print("FOLLOW is empty: idling, so imports can be run by hand.", flush=True)
        await stop.wait()
        return 0
    for follower in configured:
        _say(follower.source, "following: " + shlex.join(follower.command))
    await asyncio.gather(*(supervise(f, env, stop) for f in configured))
    return 0


def main() -> int:
    try:
        check(os.environ)
        env = write_secret_files(os.environ, SECRETS_DIR)
    except (ConfigError, OSError) as e:
        print(f"follow: {e}", file=sys.stderr, flush=True)
        return 2
    return asyncio.run(run(env))


if __name__ == "__main__":
    sys.exit(main())
