"""`honcho ingest from linear`: this connector as a Honcho CLI source.

Registered under the ``honcho.ingest_sources`` entry point. The CLI owns the
workspace, credentials, bot filtering and sending; this reads the selected
teams and hands their records over, one team or project at a time. With
``--follow`` (``honcho ingest from linear --follow``) it then polls them for
what changed: see `honcho_linear.follow`.
"""

import argparse
import logging
import sys
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Protocol

from honcho_linear.client import LinearClient, LinearError
from honcho_linear.export import SelectionError, export
from honcho_linear.follow import FOLLOW_METHODS, FollowSink, LinearFollower
from honcho_linear.mapping import Place
from honcho_linear.options import (
    add_content_options,
    add_read_options,
    add_since_option,
    parse_since,
    read_key,
)


class RecordSink(Protocol):
    """What the CLI hands the source: see `honcho_cli.ingest_sources`."""

    def container(self, name: str) -> None: ...

    def record(self, record: Mapping[str, Any]) -> None: ...


class _ToCli:
    """The export's sink, handing each team's records to the CLI."""

    def __init__(self, sink: RecordSink) -> None:
        self._sink: RecordSink = sink

    def container(self, place: Place, members: Sequence[str]) -> None:
        del members
        self._sink.container(place.label)

    def record(self, record: dict[str, Any]) -> None:
        self._sink.record(record)

    def close(
        self, accounts: Iterable[dict[str, Any]], summary: dict[str, Any]
    ) -> None:
        _ = accounts, summary


class LinearSource:
    help: str = "Linear teams: issues, projects, project updates and documents"
    follows: bool = True

    def main(self, argv: list[str], sink: RecordSink) -> int:
        parser = argparse.ArgumentParser(
            prog="honcho ingest from linear",
            description="Read Linear teams' issues, projects, project updates and"
            + " documents, and import them."
            + " `--all-teams` reads public teams only; name a private team with"
            + " `--team`. The key is read from a file, so it never appears in a"
            + " command line.",
        )
        add_read_options(parser)
        add_since_option(parser)
        add_content_options(parser)
        parser.add_argument(
            "--follow",
            action="store_true",
            help="Carry on from the saved position, then poll for what changed until"
            + " stopped (passed by `honcho ingest from linear --follow`)",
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

        since = parse_since(args.since)
        if args.follow:
            if args.interval < 30:
                raise SystemExit("--interval must be at least 30 seconds")
            if not all(hasattr(sink, name) for name in FOLLOW_METHODS):
                raise SystemExit("--follow needs `honcho ingest from linear --follow`")
            return _follow(args, read_key(args.key_file), since, sink)  # pyright: ignore[reportArgumentType]
        key = read_key(args.key_file)
        try:
            with LinearClient(key) as client:
                stats, _ = export(
                    client,
                    args.team or [],
                    args.all_teams,
                    lambda: _ToCli(sink),
                    since=since,
                    keep_github_synced=args.keep_github_synced,
                    projects=not args.no_projects,
                )
        except (SelectionError, LinearError) as error:
            raise SystemExit(str(error)) from None
        print(
            f"read {stats.records} records from {stats.teams} teams"
            + f" and {stats.projects} projects",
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
    args: argparse.Namespace, key: str, since: str | None, sink: FollowSink
) -> int:
    with LinearClient(key) as client:
        stats = LinearFollower(
            client,
            args.team or [],
            args.all_teams,
            sink,
            interval=float(args.interval),
            since=since,
            keep_github_synced=args.keep_github_synced,
            projects=not args.no_projects,
        ).run()
    print(
        f"followed: {stats.records} new or changed records in {stats.polls} polls",
        file=sys.stderr,
    )
    return 0


SOURCE = LinearSource()
