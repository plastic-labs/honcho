"""Command line: list a workspace's channels, or export their history to files.

Experimental: ingest, and this connector, may change or stop working without
notice.

    honcho-slack channels --token-file F [--channel ID ...]
    honcho-slack export --token-file F [--channel ID ...] --out DIR

The token is the app's bot token, read from a file so it never appears in a
command line or shell history. To import into Honcho, run
`honcho ingest from slack`, or `honcho ingest import DIR/records.jsonl`.
"""

import argparse
import logging
import sys
from pathlib import Path

from honcho_slack.client import TOKEN_ERRORS, SlackClient, SlackError
from honcho_slack.export import JsonlSink, SelectionError, Sink, export, select
from honcho_slack.mapping import Container
from honcho_slack.options import (
    add_limit_option,
    add_read_options,
    channel_ids,
    read_token,
)


def _channels(args: argparse.Namespace) -> int:
    with SlackClient(read_token(args.token_file)) as client:
        selection = select(client, channel_ids(args))
    for channel in selection.channels:
        kind = "private" if channel.private else "public"
        print(f"{channel.id}\t#{channel.name}\t{kind}{_archived(channel)}")
    for channel in selection.not_joined:
        print(
            f"{channel.id}\t#{channel.name}\tpublic{_archived(channel)},"
            + " the app isn't in it"
        )
    return 0


def _archived(channel: Container) -> str:
    return ", archived" if channel.archived else ""


def _export(args: argparse.Namespace) -> int:
    out = Path(args.out)

    def make_sink() -> Sink:
        return JsonlSink(out, allow_git_dir=args.allow_git_dir)

    with SlackClient(read_token(args.token_file)) as client:
        stats, _ = export(
            client,
            make_sink,
            channel_ids=channel_ids(args),
            limit_per_container=args.limit_per_container,
        )
    print(
        f"wrote {stats.records} records from {stats.containers} channels to {out}",
        file=sys.stderr,
    )
    if not stats.complete:
        print(
            f"INCOMPLETE: {len(stats.unreadable)} unreadable channels", file=sys.stderr
        )
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="honcho-slack", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("channels", help="List the channels an export reads")
    add_read_options(listing)
    exporting = commands.add_parser("export", help="Export history to JSONL files")
    add_read_options(exporting)
    add_limit_option(exporting)
    exporting.add_argument("--out", required=True, help="Directory for the files")
    exporting.add_argument(
        "--allow-git-dir",
        action="store_true",
        help="Allow an output directory inside a git checkout",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        return _channels(args) if args.command == "channels" else _export(args)
    except SelectionError as error:
        raise SystemExit(str(error)) from None
    except SlackError as error:
        if error.code in TOKEN_ERRORS:
            raise SystemExit(f"Slack refused the token ({error.code})") from None
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    sys.exit(main())
