"""Command line: list the teams an export would read, or export them.

Experimental: ingest, and this connector, may change or stop working without
notice.

    honcho-linear teams --key-file F (--team KEY ... | --all-teams)
    honcho-linear export --key-file F (--team KEY ... | --all-teams) [--since DATE] --out DIR
    honcho-linear export --key-file F (--team KEY ... | --all-teams) [--since DATE] \\
        --ingest-url URL --workspace NAME [--api-key-env VAR]

The key is read from a file so it never appears in a command line or shell
history. A personal API key (Settings, Account, Security & access) reads what
its user can see. `--all-teams` reads public teams only; name a private team
with `--team` to read it.
"""

import argparse
import logging
import os
import sys
from pathlib import Path

from honcho_linear.client import LinearClient, LinearError
from honcho_linear.export import (
    IngestError,
    IngestSink,
    JsonlSink,
    SelectionError,
    Sink,
    export,
    inside_git_worktree,
    select,
)
from honcho_linear.options import (
    add_content_options,
    add_read_options,
    add_since_option,
    parse_since,
    read_key,
)


def _teams(args: argparse.Namespace) -> int:
    with LinearClient(read_key(args.key_file)) as client:
        selected = select(client, args.team or [], args.all_teams)
    for team in selected:
        print(f"{team.key}\t{team.visibility}\t{team.name}")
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

    def make_sink() -> Sink:
        if out is not None:
            return JsonlSink(out, allow_git_dir=args.allow_git_dir)
        api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
        return IngestSink(
            args.ingest_url, args.workspace, api_key=api_key, bots=args.bots
        )

    with LinearClient(key) as client:
        stats, sink = export(
            client,
            args.team or [],
            args.all_teams,
            make_sink,
            since=since,
            keep_github_synced=args.keep_github_synced,
            projects=not args.no_projects,
        )
    print(
        f"{stats.records} records from {stats.teams} teams"
        + f" and {stats.projects} projects"
    )
    if stats.skipped:
        print(f"skipped: {dict(stats.skipped)}")
    if isinstance(sink, IngestSink):
        print(f"ingest outcomes: {dict(sink.outcomes)}")
        if sink.held_back:
            print(
                f"{sink.held_back} bot records held back (--bots {args.bots});"
                + " --bots all sends them"
            )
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
        prog="honcho-linear",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    listing = sub.add_parser("teams", help="List the teams an export would read")
    add_read_options(listing)

    exporting = sub.add_parser(
        "export", help="Export issues, projects and documents as ingest records"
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
        default="interacted",
        help="Bot records sent with --ingest-url: interacted (default) sends only"
        + " those a person replied to or mentioned the bot about. --out always"
        + " writes every record; `honcho ingest import --bots` filters a file.",
    )

    args = parser.parse_args(argv)
    if args.command == "export" and args.ingest_url and not args.workspace:
        parser.error("--ingest-url needs --workspace")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        return _teams(args) if args.command == "teams" else _export(args)
    except (SelectionError, LinearError, IngestError) as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    sys.exit(main())
