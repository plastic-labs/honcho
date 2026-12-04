"""`honcho ingest from slack`: this connector as a Honcho CLI source.

Registered under the ``honcho.ingest_sources`` entry point. The CLI owns the
workspace, credentials, bot filtering and sending; this reads the selected
channels and hands their records over, one channel at a time.
"""

import argparse
import logging
import sys
from collections.abc import Callable, Iterable, Mapping
from typing import Any, Protocol

from honcho_slack.client import TOKEN_ERRORS, SlackClient, SlackError
from honcho_slack.export import SelectionError, export
from honcho_slack.mapping import Container
from honcho_slack.options import (
    add_limit_option,
    add_read_options,
    channel_ids,
    read_token,
)

SCOPES = (
    "channels:read, channels:history, users:read and users:read.email; for private"
    + " channels, groups:read and groups:history"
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
        args = parser.parse_args(argv)
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        logging.getLogger("httpx").setLevel(logging.WARNING)

        selected = channel_ids(args)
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


SOURCE = SlackSource()
