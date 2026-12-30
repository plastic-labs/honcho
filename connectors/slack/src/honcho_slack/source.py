"""`honcho ingest from slack`: this connector as a Honcho CLI source.

Registered under the ``honcho.ingest_sources`` entry point. The CLI owns the
workspace, credentials, bot filtering and sending; this reads the selected
channels and hands their records over, one channel at a time. With
``--follow`` (``honcho ingest from slack --follow``) it then follows the
workspace live: see `honcho_slack.follow`.
"""

import argparse
import logging
import sys
from collections.abc import Callable, Iterable, Mapping
from typing import Any, Protocol

from honcho_slack.client import TOKEN_ERRORS, SlackClient, SlackError
from honcho_slack.export import SelectionError, export
from honcho_slack.follow import (
    FOLLOW_METHODS,
    Follower,
    FollowSink,
    SocketModeEvents,
)
from honcho_slack.mapping import Container
from honcho_slack.options import (
    add_limit_option,
    add_read_options,
    channel_ids,
    read_token,
)

SCOPES = (
    "channels:read, channels:history, users:read, users:read.email and files:read; for"
    + " private channels, groups:read and groups:history"
)


class RecordSink(Protocol):
    """What the CLI hands the source: see `honcho_cli.ingest_sources`."""

    def container(self, name: str) -> None: ...

    def record(self, record: Mapping[str, Any]) -> None: ...


class _ToCli:
    """The export's sink, handing each channel's records to the CLI."""

    def __init__(self, sink: RecordSink) -> None:
        self._sink: RecordSink = sink

    def container(self, container: Container) -> None:
        self._sink.container(f"#{container.name}")

    def record(self, record: dict[str, Any]) -> None:
        self._sink.record(record)

    def close(
        self, accounts: Iterable[dict[str, Any]], summary: dict[str, Any]
    ) -> None:
        _ = accounts, summary


class SlackSource:
    help: str = "A Slack workspace's channels, threads included"
    follows: bool = True

    def __init__(self, make_client: Callable[[str], SlackClient] = SlackClient) -> None:
        self._make_client: Callable[[str], SlackClient] = make_client

    def main(self, argv: list[str], sink: RecordSink) -> int:
        parser = argparse.ArgumentParser(
            prog="honcho ingest from slack",
            description="Read a Slack workspace's channels and import them, each"
            + " thread's replies in its channel. Reads the public channels the app"
            + " is in, or the channels named; a private channel only when named."
            + f" The app needs the bot scopes {SCOPES}. The token is read from a"
            + " file, so it never appears in a command line.",
        )
        add_read_options(parser)
        add_limit_option(parser)
        parser.add_argument(
            "--follow",
            action="store_true",
            help="Catch up from the saved position, then follow the workspace live"
            + " until stopped (passed by `honcho ingest from slack --follow`). Needs"
            + " --app-token-file",
        )
        parser.add_argument(
            "--app-token-file",
            help="With --follow: file holding the app-level token (xapp-...), with"
            + " connections:write, for Socket Mode",
        )
        args = parser.parse_args(argv)
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("websockets").setLevel(logging.WARNING)

        selected = channel_ids(args)
        if args.follow:
            if args.limit_per_container is not None:
                raise SystemExit("--follow and --limit-per-container don't go together")
            if not all(hasattr(sink, name) for name in FOLLOW_METHODS):
                raise SystemExit("--follow needs `honcho ingest from slack --follow`")
            if not args.app_token_file:
                raise SystemExit(
                    "--follow needs --app-token-file: an app-level token (xapp-...)"
                    + " with connections:write, from the app's Basic Information page"
                )
            return self._follow(
                selected,
                read_token(args.token_file),
                read_token(args.app_token_file),
                sink,  # pyright: ignore[reportArgumentType]
            )
        if args.app_token_file:
            raise SystemExit("--app-token-file goes with --follow")
        token = read_token(args.token_file)
        try:
            with self._make_client(token) as client:
                stats, _ = export(
                    client,
                    lambda: _ToCli(sink),
                    channel_ids=selected,
                    limit_per_container=args.limit_per_container,
                )
        except SelectionError as error:
            raise SystemExit(str(error)) from None
        except SlackError as error:
            if error.code in TOKEN_ERRORS:
                raise SystemExit(f"Slack refused the token ({error.code})") from None
            raise SystemExit(str(error)) from None
        print(
            f"read {stats.records} records from {stats.containers} channels",
            file=sys.stderr,
        )
        if stats.skipped:
            print(f"skipped: {dict(stats.skipped)}", file=sys.stderr)
        if not stats.complete:
            print(
                f"INCOMPLETE: {len(stats.unreadable)} unreadable channels",
                file=sys.stderr,
            )
            return 1
        return 0

    def _follow(
        self,
        selected: set[str] | None,
        token: str,
        app_token: str,
        sink: FollowSink,
    ) -> int:
        if not app_token.startswith("xapp-"):
            raise SystemExit(
                "--app-token-file should hold an app-level token (xapp-...), not a"
                + " bot token"
            )
        with self._make_client(token) as client:
            stats = Follower(
                client, sink, SocketModeEvents(app_token), channel_ids=selected
            ).run()
        print(
            f"followed: {stats.records} new records, {stats.files} attached files,"
            + f" {stats.edits} edits,"
            + f" {stats.deletes} deletes; {stats.catch_ups} catch-ups",
            file=sys.stderr,
        )
        return 0


SOURCE = SlackSource()
