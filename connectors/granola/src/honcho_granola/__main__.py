"""Command line: list the notes an export would read, or export them.

Experimental: ingest, and this connector, may change or stop working without
notice.

    honcho-granola notes --key-file F [--since DATE]
    honcho-granola export --key-file F [--since DATE] [--folder NAME ...]
        [--no-transcripts] --out DIR
    honcho-granola export --key-file F [--since DATE] [--folder NAME ...] \\
        --ingest-url URL --workspace NAME [--api-key-env VAR]

The key is read from a file so it never appears in a command line or shell
history. Use a workspace key, or a personal key with only the Public notes
scope, so only notes shared with the workspace come in.
"""

import argparse
import logging
import os
import sys
from pathlib import Path

from honcho_granola.client import GranolaClient, GranolaError
from honcho_granola.export import (
    IngestError,
    IngestSink,
    JsonlSink,
    SelectionError,
    Sink,
    export,
    inside_git_worktree,
    read_notes,
    series_names,
)
from honcho_granola.mapping import clean_name, meeting_time, obj, series_of
from honcho_granola.options import (
    add_content_options,
    add_read_options,
    add_since_option,
    parse_instance,
    parse_since,
    read_key,
)


def _notes(args: argparse.Namespace) -> int:
    with GranolaClient(read_key(args.key_file)) as client:
        read = read_notes(
            client, updated_after=parse_since(args.since), transcripts=False
        )
    names: dict[str, tuple[str, str]] = {}
    series_names(read.notes, names)
    for note in read.notes:
        owner = obj(note.get("owner"))
        print(
            "\t".join(
                [
                    meeting_time(note)[:10],
                    clean_name(note.get("title")) or "(untitled)",
                    clean_name(owner.get("name")) or str(owner.get("email") or ""),
                    names[series_of(note).id][1],
                ]
            )
        )
    if read.deleted:
        print(f"{len(read.deleted)} deleted notes skipped", file=sys.stderr)
    if read.unreadable:
        print(f"couldn't read {', '.join(sorted(read.unreadable))}", file=sys.stderr)
        return 1
    return 0


def _export(args: argparse.Namespace) -> int:
    # Checked before anything is read; the sink checks again when it opens.
    out = Path(args.out).expanduser() if args.out else None
    if out is not None and inside_git_worktree(out) and not args.allow_git_dir:
        raise SystemExit(
            f"{args.out} is inside a git checkout, where exported text could be"
            + " committed. Choose another directory, or pass --allow-git-dir."
        )
    key = read_key(args.key_file)
    since = parse_since(args.since)
    instance = parse_instance(args.instance)

    def make_sink() -> Sink:
        if out is not None:
            return JsonlSink(out, allow_git_dir=args.allow_git_dir)
        api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
        return IngestSink(
            args.ingest_url, args.workspace, api_key=api_key, bots=args.bots
        )

    with GranolaClient(key) as client:
        stats, sink = export(
            client,
            make_sink,
            instance=instance,
            since=since,
            transcripts=args.transcripts,
            folders=args.folder,
            shared_accounts=args.shared_account,
        )
    print(f"{stats.records} records from {stats.notes} notes in {stats.series} series")
    if stats.skipped:
        print(f"skipped: {dict(stats.skipped)}")
    if isinstance(sink, IngestSink):
        print(f"ingest outcomes: {dict(sink.outcomes)}")
        if sink.held_back:
            print(f"{sink.held_back} bot records held back (--bots {args.bots})")
        if sink.rejections:
            print(f"rejections: {dict(sink.rejections)}")
    failed = False
    if not stats.complete:
        print(f"INCOMPLETE: couldn't read {', '.join(sorted(stats.unreadable))}")
        failed = True
    if isinstance(sink, IngestSink) and sink.rejections:
        print(f"REJECTED: {sum(sink.rejections.values())} records")
        failed = True
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="honcho-granola",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    listing = sub.add_parser(
        "notes", help="List the notes an export would read: date, title, owner, series"
    )
    add_read_options(listing)
    add_since_option(listing)

    exporting = sub.add_parser(
        "export", help="Export meeting notes (and transcripts) as ingest records"
    )
    add_read_options(exporting)
    add_since_option(exporting)
    add_content_options(exporting)
    target = exporting.add_mutually_exclusive_group(required=True)
    target.add_argument("--out", help="Directory for the JSONL files")
    target.add_argument("--ingest-url", help="Honcho base URL to send records to")
    exporting.add_argument("--workspace", help="Workspace for --ingest-url")
    exporting.add_argument(
        "--api-key-env", help="Environment variable holding the Honcho API key"
    )
    exporting.add_argument(
        "--allow-git-dir", action="store_true", help="Allow --out inside a git checkout"
    )
    exporting.add_argument(
        "--bots",
        choices=("interacted", "all", "none"),
        default="all",
        help="Bot records sent with --ingest-url: all (default), since Granola"
        + " writes every summary and no person replies to one; interacted sends"
        + " only those a person replied to or mentioned the bot about. --out"
        + " always writes every record.",
    )

    args = parser.parse_args(argv)
    if args.command == "export" and args.ingest_url and not args.workspace:
        parser.error("--ingest-url needs --workspace")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        return _notes(args) if args.command == "notes" else _export(args)
    except (SelectionError, GranolaError, IngestError) as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    sys.exit(main())
