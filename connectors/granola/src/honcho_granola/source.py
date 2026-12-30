"""`honcho ingest from granola`: this connector as a Honcho CLI source.

Registered under the ``honcho.ingest_sources`` entry point. The CLI owns the
workspace, credentials, bot filtering and sending; this reads the notes the
key can see and hands their records over, a meeting series at a time. With
``--follow`` (``honcho ingest from granola --follow``) it then polls for notes
that changed: see `honcho_granola.follow`.

A transcript turn nobody can be named for is a bot record that no person
replies to, so the bot filter would drop it. `bots` tells the CLI to send them
all unless `--bots` says otherwise.
"""

import argparse
import logging
import sys
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Protocol

from honcho_granola.client import GranolaClient, GranolaError
from honcho_granola.export import export
from honcho_granola.follow import FOLLOW_METHODS, FollowSink, GranolaFollower
from honcho_granola.mapping import Series
from honcho_granola.options import (
    add_content_options,
    add_read_options,
    add_since_option,
    parse_instance,
    parse_since,
    read_key,
)


class RecordSink(Protocol):
    """What the CLI hands the source: see `honcho_cli.ingest_sources`."""

    def container(self, name: str) -> None: ...

    def record(self, record: Mapping[str, Any]) -> None: ...


class _ToCli:
    """The export's sink, handing each series' records to the CLI."""

    def __init__(self, sink: RecordSink) -> None:
        self._sink: RecordSink = sink

    def container(self, series: Series, notes: Sequence[str]) -> None:
        del notes
        self._sink.container(series.name)

    def record(self, record: dict[str, Any]) -> None:
        self._sink.record(record)

    def close(
        self, accounts: Iterable[dict[str, Any]], summary: dict[str, Any]
    ) -> None:
        _ = accounts, summary


class GranolaSource:
    help: str = "Granola meeting notes: their summaries and what was said"
    follows: bool = True
    bots: str = "all"

    def main(self, argv: list[str], sink: RecordSink) -> int:
        parser = argparse.ArgumentParser(
            prog="honcho ingest from granola",
            description="Read the Granola meeting notes a key can see, and import"
            + " them: each note's summary, written by Granola, and what was said"
            + " (--no-transcripts for summaries only; --folder to keep only some"
            + " folders' notes). Use a workspace key, or a personal"
            + " key with only the Public notes scope, so only notes shared with the"
            + " workspace come in. The key is read from a file, so it never appears"
            + " in a command line.",
        )
        add_read_options(parser)
        add_since_option(parser)
        add_content_options(parser)
        parser.add_argument(
            "--follow",
            action="store_true",
            help="Carry on from the saved position, then poll for notes that changed"
            + " until stopped (passed by `honcho ingest from granola --follow`)",
        )
        parser.add_argument(
            "--interval",
            type=int,
            default=300,
            help="With --follow: seconds between polls (default 300, at least 30)",
        )
        args = parser.parse_args(argv)
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        logging.getLogger("httpx").setLevel(logging.WARNING)

        instance = parse_instance(args.instance)
        since = parse_since(args.since)
        if args.follow:
            if args.interval < 30:
                raise SystemExit("--interval must be at least 30 seconds")
            if not all(hasattr(sink, name) for name in FOLLOW_METHODS):
                raise SystemExit("--follow needs `honcho ingest from granola --follow`")
            return _follow(args, read_key(args.key_file), instance, since, sink)  # pyright: ignore[reportArgumentType]
        key = read_key(args.key_file)
        try:
            with GranolaClient(key) as client:
                stats, _ = export(
                    client,
                    lambda: _ToCli(sink),
                    instance=instance,
                    since=since,
                    transcripts=args.transcripts,
                    folders=args.folder,
                    shared_accounts=args.shared_account,
                )
        except GranolaError as error:
            raise SystemExit(str(error)) from None
        print(
            f"read {stats.records} records from {stats.notes} notes"
            + f" in {stats.series} series",
            file=sys.stderr,
        )
        if stats.skipped:
            print(f"skipped: {dict(stats.skipped)}", file=sys.stderr)
        if not stats.complete:
            print(
                f"INCOMPLETE: couldn't read {', '.join(sorted(stats.unreadable))}",
                file=sys.stderr,
            )
            return 1
        return 0


def _follow(
    args: argparse.Namespace,
    key: str,
    instance: str,
    since: str | None,
    sink: FollowSink,
) -> int:
    with GranolaClient(key) as client:
        stats = GranolaFollower(
            client,
            sink,
            instance=instance,
            interval=float(args.interval),
            since=since,
            transcripts=args.transcripts,
            folders=args.folder,
            shared_accounts=args.shared_account,
        ).run()
    print(
        f"followed: {stats.records} new, changed or deleted records"
        + f" in {stats.polls} polls",
        file=sys.stderr,
    )
    return 0


SOURCE = GranolaSource()
