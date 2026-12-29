"""Ingest commands: import, from, status, suggestions, decisions, derive, reset, link, unlink.

Experimental, and off unless `HONCHO_EXPERIMENTAL=1` is set (see
`honcho_cli.experimental`).

Load a connector's export into an auto workspace without deriving it, review
what it became, exclude what shouldn't be modeled, then derive:

    honcho workspace create acme --auto
    honcho ingest import records.jsonl -w acme
    honcho ingest status -w acme
    honcho peer exclude 3 -w acme
    honcho ingest derive -w acme --watch

Two accounts of one person (a dry run shows them apart) are linked, then the
import runs again: `honcho ingest reset`, `honcho ingest link 1 2`,
`honcho ingest import`. A link changes who an account maps to; it never moves
what was already imported.

Changes made before `ingest derive` apply to what is derived: configuration is
read when records are released. Needs a workspace or admin key.
"""

from __future__ import annotations

import datetime
import json
import signal
import sys
import time
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from typing import Any, NoReturn, TypeVar, cast

import typer
from honcho import (
    ConflictError,
    Honcho,
    NotFoundError,
    Peer,
    Session,
    filter_bot_records,
)
from honcho.api_types import (
    IngestEstimateResponse,
    IngestRecord,
    IngestRecordDelete,
    IngestStatusResponse,
    PeerConfig,
    ReasoningConfiguration,
    SessionConfiguration,
    parse_ingest_record,
)
from pydantic import ValidationError
from rich.table import Table
from rich.text import Text

from honcho_cli import ingest_sources
from honcho_cli._help import HonchoTyperGroup
from honcho_cli.commands.workspace import _handle_error
from honcho_cli.common import add_common_options, get_client, handle_cmd_flags
from honcho_cli.experimental import experimental
from honcho_cli.experimental import require as require_experimental
from honcho_cli.follow import FollowConflict, FollowRecordError, FollowSink
from honcho_cli.ingest_refs import (
    resolve,
    save_listing,
    save_suggestions,
    saved_suggestion,
)
from honcho_cli.output import print_error, print_json, status, stdout_console, use_json
from honcho_cli.replay import read_only

app = typer.Typer(
    cls=HonchoTyperGroup,
    help="Experimental: import source records into an auto workspace, review them,"
    + " and derive. Off by default: set HONCHO_EXPERIMENTAL=1.",
)
add_common_options(app)

# Records read from the file per `ingest` call; the SDK sends 100 per request.
CHUNK = 1000

T = TypeVar("T")


def _credential(client: Honcho) -> str:
    """The client's API key, which keys the saved numbering by tenant."""
    return getattr(client._http, "api_key", None) or ""  # pyright: ignore[reportPrivateUsage]


def _ingest_error(e: Exception, workspace_id: str) -> NoReturn:
    if isinstance(e, NotFoundError):
        print_error(
            "WORKSPACE_NOT_FOUND",
            f"Workspace '{workspace_id}' not found. Create it with"
            + f" `honcho workspace create {workspace_id} --auto`.",
            {"workspace": workspace_id},
        )
        raise typer.Exit(1)
    if isinstance(e, ConflictError):
        print_error(
            "NOT_AUTO_WORKSPACE",
            f"Workspace '{workspace_id}' isn't an auto workspace. Ingest writes only"
            + " to auto workspaces: create one with `honcho workspace create NAME --auto`.",
            {"workspace": workspace_id},
        )
        raise typer.Exit(1)
    _handle_error(e, "workspace", workspace_id)
    raise typer.Exit(1)


def _lines(path: str) -> Iterator[tuple[int, str]]:
    if path == "-":
        yield from enumerate(sys.stdin, start=1)
        return
    try:
        with open(path, encoding="utf-8") as handle:
            yield from enumerate(handle, start=1)
    except OSError as e:
        print_error("FILE_ERROR", f"Can't read {path}: {e.strerror}", {"file": path})
        raise typer.Exit(1) from None


def _records(path: str) -> Iterator[IngestRecord | IngestRecordDelete]:
    """Each non-blank line as a validated record; a bad line stops the import."""
    for number, line in _lines(path):
        if not line.strip():
            continue
        try:
            yield parse_ingest_record(json.loads(line))
        except (ValueError, ValidationError) as e:
            detail = (
                e.errors(include_url=False, include_input=False)[0]["msg"]
                if isinstance(e, ValidationError)
                else str(e)
            )
            print_error(
                "INVALID_RECORD",
                f"Line {number} isn't a valid ingest record: {detail}",
                {"line": number},
            )
            raise typer.Exit(1) from None


def _chunks(items: Iterable[T], size: int) -> Iterator[list[T]]:
    chunk: list[T] = []
    for item in items:
        chunk.append(item)
        if len(chunk) == size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


_DERIVE_HELP = (
    "later (default): store without deriving until `honcho ingest derive`;"
    + " now: derive as records arrive, which ends their source's dry run; auto:"
    + " later during the source's dry run, now after it"
)
_BOTS_HELP = (
    "Bot records to import. interacted (default): only those a person replied to"
    + " or mentioned the bot about; all; none"
)


def _check_choices(derive: str, bots: str) -> None:
    if derive not in ("now", "later", "auto"):
        print_error("INVALID_ARGUMENT", "--derive must be 'now', 'later' or 'auto'")
        raise typer.Exit(1)
    if bots not in ("interacted", "all", "none"):
        print_error("INVALID_ARGUMENT", "--bots must be 'interacted', 'all' or 'none'")
        raise typer.Exit(1)


def _hold_back(
    records: Iterable[IngestRecord | IngestRecordDelete], bots: str
) -> tuple[Iterable[IngestRecord | IngestRecordDelete], int]:
    """The records to send, and how many bot records `bots` holds back.

    With `all` the records stream through; otherwise they're read whole, since
    a reply can come after what it answers.
    """
    if bots == "all":
        return records, 0
    return filter_bot_records(
        records, keep="interacted" if bots == "interacted" else "none"
    )


class _Sender:
    """Sends records in batches and tallies what ingest made of them."""

    def __init__(self, client: Honcho, derive: str) -> None:
        self.client = client
        self.derive = derive
        self.outcomes: Counter[str] = Counter()
        self.reasons: Counter[str] = Counter()
        self.sessions: set[str] = set()
        self.authors: set[str] = set()
        self.sent = 0
        self.held_back = 0

    def send(self, records: Iterable[IngestRecord | IngestRecordDelete]) -> None:
        for chunk in _chunks(records, CHUNK):
            result = self.client.ingest(chunk, derive=self.derive)  # pyright: ignore[reportArgumentType]
            for record in result.records:
                self.outcomes[record.outcome] += 1
                if record.reason:
                    self.reasons[record.reason] += 1
                if record.session_id:
                    self.sessions.add(record.session_id)
                if record.peer_id:
                    self.authors.add(record.peer_id)
            self.sent += len(chunk)
            if not use_json():
                status(f"sent {self.sent:,} records")

    def stored_before(self) -> None:
        """Say what was stored before a failure; a second import is safe."""
        if self.sent:
            status(
                f"{self.sent:,} records were stored before this; importing again is safe."
            )

    def summary(self, workspace: str) -> dict[str, Any]:
        return {
            "workspace": workspace,
            "records": self.sent,
            "created": self.outcomes["created"],
            "updated": self.outcomes["updated"],
            "deleted": self.outcomes["deleted"],
            "duplicate": self.outcomes["duplicate"],
            "rejected": self.outcomes["rejected"],
            "rejected_reasons": dict(self.reasons),
            "bot_records_held_back": self.held_back,
            "sessions": len(self.sessions),
            "authors": len(self.authors),
            "derive": self.derive,
        }


def _print_import_summary(summary: dict[str, Any], bots: str) -> None:
    if use_json():
        print_json(summary)
        return
    sent = summary["records"]
    changed = "".join(
        f"{summary[key]:,} {key} · " for key in ("updated", "deleted") if summary[key]
    )
    stdout_console.print(
        f"{sent:,} records: {summary['created']:,} created · {changed}"
        + f"{summary['duplicate']:,} duplicate · {summary['rejected']:,} rejected"
    )
    for reason, count in Counter(summary["rejected_reasons"]).most_common():
        stdout_console.print(f"  rejected, {reason}: {count:,}")
    stdout_console.print(
        f"{summary['sessions']:,} sessions, {summary['authors']:,} authors"
    )
    held_back = summary["bot_records_held_back"]
    if held_back:
        stdout_console.print(
            f"{held_back:,} bot records held back"
            + (" (no one interacted with them)" if bots == "interacted" else "")
            + "; `--bots all` imports them"
        )
    if summary["derive"] == "later":
        status(
            "Nothing is derived yet. Review with `honcho ingest status`, exclude what"
            + " shouldn't be modeled, then run `honcho ingest derive`."
        )


# Invalid lines `import --check` lists before it stops listing them.
CHECK_ERRORS_SHOWN = 20

# The server's default MAX_MESSAGE_SIZE: the most characters a record's content
# can have. A server can set another; `--check` checks against the default.
DEFAULT_MAX_CONTENT = 25_000


def _check_file(path: str, bots: str) -> None:
    """Validate every line of an import without sending anything."""
    valid: list[IngestRecord] = []
    deletes = 0
    errors: list[dict[str, Any]] = []
    invalid = 0
    for number, line in _lines(path):
        if not line.strip():
            continue
        try:
            record = parse_ingest_record(json.loads(line))
            if isinstance(record, IngestRecordDelete):
                deletes += 1
                continue
            if len(record.content) > DEFAULT_MAX_CONTENT:
                raise ValueError(
                    f"content: {len(record.content):,} characters, over the server's"
                    + f" default limit of {DEFAULT_MAX_CONTENT:,} (MAX_MESSAGE_SIZE)"
                )
            valid.append(record)
        except (ValueError, ValidationError) as e:
            invalid += 1
            if len(errors) < CHECK_ERRORS_SHOWN:
                errors.append({"line": number, "error": _validation_message(e)})
    _, held_back = _hold_back(valid, bots)
    sources = Counter(f"{r.source}:{r.source_instance}" for r in valid)
    summary: dict[str, Any] = {
        "valid": invalid == 0,
        "records": len(valid) + deletes + invalid,
        "deletes": deletes,
        "invalid": invalid,
        "errors": errors,
        "sources": dict(sources),
        "containers": len(
            {
                (r.source, r.source_instance, r.container.id)
                for r in valid
                if r.container
            }
        ),
        "authors": len(
            {
                (r.source, r.source_instance, r.author.id or r.author.name)
                for r in valid
                if r.author
            }
        ),
        "bot_records": sum(1 for r in valid if r.author is not None and r.author.bot),
        "bot_records_held_back": held_back,
        "would_send": len(valid) + deletes - held_back,
    }
    if use_json():
        print_json(summary)
    else:
        for error in errors:
            stdout_console.print(f"line {error['line']}: {error['error']}")
        if invalid > len(errors):
            stdout_console.print(f"… and {invalid - len(errors):,} more invalid lines")
        stdout_console.print(
            f"{summary['records']:,} records: {len(valid) + deletes:,} valid"
            + (f" ({deletes:,} deletes)" if deletes else "")
            + f" · {invalid:,} invalid"
        )
        for source, count in sources.most_common():
            stdout_console.print(f"  {source}: {count:,}")
        stdout_console.print(
            f"{summary['containers']:,} containers, {summary['authors']:,} authors,"
            + f" {summary['bot_records']:,} bot records ({held_back:,} held back"
            + f" with --bots {bots})"
        )
        if invalid == 0:
            status("Valid. Nothing was sent: run it again without --check to import.")
    if invalid:
        raise typer.Exit(1)


def _validation_message(e: Exception) -> str:
    if isinstance(e, ValidationError):
        error = e.errors(include_url=False, include_input=False)[0]
        where = ".".join(str(part) for part in error["loc"])
        return f"{where}: {error['msg']}" if where else error["msg"]
    return str(e)


@app.command("import")
@experimental
def import_records(
    file: str = typer.Argument(
        help="JSONL file of ingest records, one per line (`-` reads stdin)"
    ),
    derive: str = typer.Option("later", "--derive", help=_DERIVE_HELP),
    bots: str = typer.Option("interacted", "--bots", help=_BOTS_HELP),
    check: bool = typer.Option(
        False,
        "--check",
        help="Validate every line and report what would be sent; send nothing",
    ),
    workspace: str | None = typer.Option(
        None, "--workspace", "-w", help="Override workspace ID"
    ),
    json_output: bool = typer.Option(False, "--json", help="Force JSON output"),
) -> None:
    """Import source records, such as a connector's `records.jsonl`.

    Each record becomes a message; its container picks the session and its
    author and participants the peers. Records already imported come back as
    duplicates, so running the same import again is safe.

    Bot records no person interacted with are held back by default: nothing is
    derived about a bot, but its text is read as context around the peers, so
    unanswered bot posts cost tokens. The file is read whole first, since a
    reply can come after what it answers. `--bots all` imports them too.

    `--check` validates every line against the ingest record format without a
    workspace or credentials, and sends nothing.
    """
    handle_cmd_flags(json_output=json_output, workspace=workspace)
    _check_choices(derive, bots)
    if check:
        _check_file(file, bots)
        return
    client, config = get_client()
    wid = config.workspace_id

    records, held_back = _hold_back(_records(file), bots)
    sender = _Sender(client, derive)
    sender.held_back = held_back
    try:
        sender.send(records)
    except typer.Exit:
        sender.stored_before()
        raise
    except Exception as e:
        sender.stored_before()
        _ingest_error(e, wid)

    _print_import_summary(sender.summary(wid), bots)


class _SourceSink:
    """Takes a source's records a container at a time, and sends each container's
    records once it's complete, so bot records are judged against the replies
    and mentions around them."""

    def __init__(self, sender: _Sender, bots: str) -> None:
        self.sender = sender
        self.bots = bots
        self.containers = 0
        self._name = "(before any container)"
        self._buffer: list[IngestRecord | IngestRecordDelete] = []

    def container(self, name: str) -> None:
        self.flush()
        self.containers += 1
        self._name = name

    def record(self, record: Mapping[str, Any]) -> None:
        try:
            self._buffer.append(parse_ingest_record(record))
        except ValidationError as e:
            raise _SourceRecordError(self._name, _validation_message(e)) from None

    def flush(self) -> None:
        if not self._buffer:
            return
        kept, held_back = _hold_back(self._buffer, self.bots)
        self._buffer = []
        self.sender.held_back += held_back
        self.sender.send(kept)


class _SourceRecordError(Exception):
    def __init__(self, container: str, message: str) -> None:
        super().__init__(f"{container}: {message}")
        self.container = container


def _source_bots(loaded: ingest_sources.IngestSource) -> str:
    """The `--bots` default for a source: its own `bots`, else interacted."""
    value = getattr(loaded, "bots", None)
    return value if isinstance(value, str) else "interacted"


def _list_sources(*, as_text: bool = False) -> None:
    rows: list[dict[str, str]] = []
    for name, point in ingest_sources.installed().items():
        try:
            help_text = ingest_sources.load(point).help
        except ingest_sources.SourceError as e:
            help_text = f"(unavailable: {e})"
        rows.append({"source": name, "help": help_text, "entry_point": point.value})
    if use_json() and not as_text:
        print_json(rows)
        return
    if not rows:
        stdout_console.print(
            "No ingest sources are installed. Install a connector package, or pipe any"
            + " exporter's JSONL into `honcho ingest import -`."
        )
        return
    table = Table(show_header=True, header_style="bold")
    table.add_column("Source")
    table.add_column("Reads")
    for row in rows:
        table.add_row(row["source"], row["help"])
    stdout_console.print(table)
    status("Run `honcho ingest from SOURCE --help` for a source's own options.")


@app.command(
    "from",
    context_settings={
        "allow_extra_args": True,
        "ignore_unknown_options": True,
        # `--help` after the source name is the source's own help.
        "help_option_names": [],
    },
)
def import_from(
    ctx: typer.Context,
    source: str | None = typer.Argument(
        None, help="An installed source; leave it out to list them"
    ),
    derive: str | None = typer.Option(
        None, "--derive", help=_DERIVE_HELP + " (default: later; auto with --follow)"
    ),
    bots: str | None = typer.Option(
        None,
        "--bots",
        help=_BOTS_HELP + " (a source whose bot records are its content sets its own)",
    ),
    follow: bool = typer.Option(
        False,
        "--follow",
        help="Catch up from the saved position, then follow the source live until"
        + " stopped (Ctrl-C); for sources that can",
    ),
    bot_window: int = typer.Option(
        60,
        "--bot-window",
        help="With --follow: minutes a bot record waits for a person to interact",
    ),
    workspace: str | None = typer.Option(
        None, "--workspace", "-w", help="Override workspace ID"
    ),
    json_output: bool = typer.Option(False, "--json", help="Force JSON output"),
) -> None:
    """Experimental: import straight from an installed connector, such as `github`.

    The source's own options follow its name: `honcho ingest from github --help`
    shows them. Records are sent the way `ingest import` sends a file: deriving
    later, and holding back bot records no person interacted with, judged one
    container at a time. With `--follow`, a source that can follows its source
    live: it catches up from the position it saved, then sends new records,
    edits and deletes as they happen, deriving `auto` (later during the
    source's dry run, as they arrive after it), until stopped. `--derive`, `--bots`, `--follow`,
    `--bot-window`, `-w` and `--json` are this command's own; everything else
    goes to the source.
    """
    handle_cmd_flags(json_output=json_output, workspace=workspace)
    argv = list(ctx.args)
    # Help, this command's or a source's, needs no opt-in, workspace or
    # credentials, as `--help` on the other ingest commands doesn't.
    asked_for_help = (source in ("-h", "--help") and not argv) or (
        source is None and argv in (["-h"], ["--help"])
    )
    if asked_for_help:
        stdout_console.print(ctx.get_help())
        _list_sources(as_text=True)
        return
    named = source is not None and not source.startswith("-")
    if source is not None and named and any(arg in ("-h", "--help") for arg in argv):
        code = _run_source(_load_source(source), argv, None)
        raise typer.Exit(code)

    require_experimental()
    if source is None and not argv:
        _list_sources()
        return
    if source is None or not named:
        # A source option before the name: Click took it for the name.
        print_error(
            "INVALID_ARGUMENT",
            "Name the source first: `honcho ingest from SOURCE [its options]`."
            + " `honcho ingest from` lists the installed sources.",
        )
        raise typer.Exit(1)
    derive = derive or ("auto" if follow else "later")
    loaded = _load_source(source)
    bots = bots or _source_bots(loaded)
    _check_choices(derive, bots)
    if follow:
        if not getattr(loaded, "follows", False):
            print_error(
                "CANT_FOLLOW",
                f"'{source}' can only import its history, not follow it: drop --follow.",
                {"source": source},
            )
            raise typer.Exit(1)
        if bot_window < 1:
            print_error("INVALID_ARGUMENT", "--bot-window must be at least 1 minute")
            raise typer.Exit(1)

    client, config = get_client()
    wid = config.workspace_id
    # Refuse before a long read, rather than when the first batch is sent.
    try:
        client.ingest_status()
    except Exception as e:
        _ingest_error(e, wid)

    if follow:
        raise typer.Exit(
            _follow(loaded, source, argv, client, wid, derive, bots, bot_window)
        )

    sender = _Sender(client, derive)
    sink = _SourceSink(sender, bots)
    try:
        code = _run_source(loaded, argv, sink)
        sink.flush()
    except _SourceRecordError as e:
        sender.stored_before()
        print_error(
            "INVALID_RECORD",
            f"'{source}' produced a record that isn't a valid ingest record, in {e}",
            {"source": source, "container": e.container},
        )
        raise typer.Exit(1) from None
    except typer.Exit:
        sender.stored_before()
        raise
    except Exception as e:
        sender.stored_before()
        _ingest_error(e, wid)

    summary = sender.summary(wid)
    summary["source"] = source
    summary["containers"] = sink.containers
    _print_import_summary(summary, bots)
    if code:
        raise typer.Exit(code)


def _follow(
    loaded: ingest_sources.IngestSource,
    source: str,
    argv: list[str],
    client: Honcho,
    wid: str,
    derive: str,
    bots: str,
    bot_window: int,
) -> int:
    """Run a source in follow mode until it stops; return its exit code.

    The first Ctrl-C (or SIGTERM) asks the source to stop: it flushes and saves
    its position. A second one stops at once.
    """
    sink = FollowSink(
        client,
        source,
        derive=derive,
        bots=bots,
        window=datetime.timedelta(minutes=bot_window),
    )

    def ask_to_stop(signum: int, _frame: Any) -> None:
        if sink.stop.is_set():
            raise KeyboardInterrupt
        sink.stop.set()
        status("Stopping: sending what's pending and saving the position…")

    previous = {
        sig: signal.signal(sig, ask_to_stop) for sig in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        code = _run_source(loaded, [*argv, "--follow"], sink)  # pyright: ignore[reportArgumentType]
    except FollowConflict as e:
        print_error("SYNC_CONFLICT", str(e), {"source": source})
        return 1
    except FollowRecordError as e:
        print_error(
            "INVALID_RECORD",
            f"'{source}' produced a record that isn't a valid ingest record, in {e}",
            {"source": source, "container": e.container},
        )
        return 1
    except KeyboardInterrupt:
        status(
            "Stopped without saving the latest position; it carries on from the last one."
        )
        return 130
    except Exception as e:
        _ingest_error(e, wid)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    summary = {
        "workspace": wid,
        "source": source,
        "records": sink.sent,
        **{
            key: sink.outcomes[key]
            for key in ("created", "updated", "deleted", "duplicate", "rejected")
        },
        "rejected_reasons": dict(sink.reasons),
        "bot_records_held_back": sink.held_back,
        "derive": derive,
    }
    if use_json():
        print_json(summary)
    else:
        stdout_console.print(
            f"{sink.sent:,} records sent: "
            + " · ".join(
                f"{summary[key]:,} {key}"
                for key in ("created", "updated", "deleted", "duplicate", "rejected")
            )
        )
    return code


def _load_source(source: str) -> ingest_sources.IngestSource:
    """The installed source by that name, or an error and exit 1."""
    point = ingest_sources.installed().get(source)
    if point is None:
        names = ", ".join(ingest_sources.installed()) or "none"
        print_error(
            "UNKNOWN_SOURCE",
            f"No ingest source named '{source}' is installed (installed: {names}).",
            {"source": source},
        )
        raise typer.Exit(1)
    try:
        return ingest_sources.load(point)
    except ingest_sources.SourceError as e:
        print_error("SOURCE_UNAVAILABLE", f"'{source}': {e}", {"source": source})
        raise typer.Exit(1) from None


def _run_source(
    loaded: ingest_sources.IngestSource,
    argv: list[str],
    sink: _SourceSink | None,
) -> int:
    """Run a source's `main`, turning its own exits (argparse's `--help` and
    usage errors, or a message) into an exit code."""
    try:
        return loaded.main(argv, sink if sink is not None else _NoSink())
    except SystemExit as exit_:
        if exit_.code is None:
            return 0
        if isinstance(exit_.code, int):
            return exit_.code
        print_error("SOURCE_ERROR", str(exit_.code))
        return 1


class _NoSink:
    """For a source run that only prints its help: records are an error."""

    def container(self, name: str) -> None:
        raise RuntimeError("a source run for --help must not read anything")

    def record(self, record: Mapping[str, Any]) -> None:
        raise RuntimeError("a source run for --help must not read anything")


def _first(items: Iterable[T], limit: int) -> list[T]:
    taken: list[T] = []
    for item in items:
        if len(taken) == limit:
            break
        taken.append(item)
    return taken


def _ago(moment: datetime.datetime) -> str:
    """How long ago, roughly: `3 min ago`."""
    when = moment if moment.tzinfo else moment.replace(tzinfo=datetime.UTC)
    seconds = max(0, int((datetime.datetime.now(datetime.UTC) - when).total_seconds()))
    for unit, size in (("d", 86400), ("h", 3600), ("min", 60)):
        if seconds >= size:
            return f"{seconds // size} {unit} ago"
    return f"{seconds} s ago"


def _modeled(modeled: bool) -> Text:
    return Text("yes", style="green") if modeled else Text("no", style="yellow")


def _open_suggestions(st: IngestStatusResponse) -> str:
    """The open suggestions by kind, such as "2 same peer · 1 bot"; "" for none."""
    counts = st.suggestions
    kinds = (
        ("same peer", (counts.rules, counts.model)),
        ("bot", (counts.bots,)),
        ("noisy session", (counts.noisy_sessions,)),
    )
    parts: list[str] = []
    for name, groups in kinds:
        total = sum(g.high + g.low for g in groups)
        high = sum(g.high for g in groups)
        if total:
            parts.append(f"{total:,} {name} ({high:,} high)")
    return " · ".join(parts)


def _print_held(held_peers: list[Any]) -> None:
    """The held peers, who each is, and the three ways to settle them."""
    table = Table(
        title=f"Held for review ({len(held_peers):,})",
        show_header=True,
        header_style="bold",
    )
    table.add_column("peer", no_wrap=True)
    table.add_column("accounts", overflow="fold")
    table.add_column("held", justify="right")
    table.add_column("since")
    for p in held_peers:
        table.add_row(
            p.peer_id,
            ", ".join(f"{a.source} {a.display_name or a.id or ''}" for a in p.accounts),
            _n_records(p.held),
            f"held {_ago(p.held_since)}" if p.held_since else "",
        )
    stdout_console.print(table)
    stdout_console.print(
        "Unless someone acts, each is released as a new peer once the hold window"
        + " has passed, or waits while an open suggestion names it. Put one on an"
        + " existing peer with `honcho ingest link <peer> <held peer>` (the first is kept), write it as"
        + " a new peer now with `honcho ingest release <peer>`, or drop its"
        + " records with `honcho ingest discard <peer>`."
    )


def _print_status(
    st: IngestStatusResponse,
    peers: list[Any],
    sessions: list[Any],
    first_import_tokens: int | None = None,
    held_peers: list[Any] | None = None,
) -> None:
    r = st.records
    outcomes = ""
    if _reports_outcomes(r):
        outcomes = f" · {r.derived:,} derived" + (
            f" · {r.failed:,} failed" if r.failed else ""
        )
    stdout_console.print(
        f"Records: {r.deferred:,} deferred · {r.pending:,} pending · {r.queued:,} queued"
        + outcomes
        + (f" · {r.deleted:,} deleted" if r.deleted else "")
    )
    if r.deferred:
        if first_import_tokens is None:
            # A server without the estimate: every deferred token, modeled or not.
            stdout_console.print(f"{st.deferred_tokens:,} tokens waiting to be derived")
        else:
            stdout_console.print(
                f"First import: {first_import_tokens:,} tokens to derive. Run"
                + " `honcho ingest estimate` for the breakdown"
            )
    if r.held:
        who = "1 new peer" if st.peers_held == 1 else f"{st.peers_held:,} new peers"
        stdout_console.print(
            f"{_n_records(r.held)} from {who} held for review"
            + f" ({st.held_tokens:,} tokens)"
        )
        if held_peers:
            _print_held(held_peers)
    if r.discarded:
        stdout_console.print(f"{_n_records(r.discarded)} discarded")
    if st.dry_runs:
        on = [f"{d.source}/{d.source_instance}" for d in st.dry_runs if d.dry_run]
        ended = [
            f"{d.source}/{d.source_instance}" for d in st.dry_runs if not d.dry_run
        ]
        stdout_console.print(
            "Dry run: "
            + " · ".join(
                ([f"on for {', '.join(on)}"] if on else [])
                + ([f"ended for {', '.join(ended)}"] if ended else [])
            )
        )
    if st.sessions_being_deleted:
        stdout_console.print(
            f"{st.sessions_being_deleted:,} sessions still being deleted by a reset"
        )
    if found := _open_suggestions(st):
        stdout_console.print(
            f"Open suggestions: {found}; review them with"
            + " `honcho ingest suggestions --no-refresh`"
        )

    people_table = Table(
        title=f"Peers ({st.peers:,}, {st.peers_not_modeled:,} not modeled)",
        show_header=True,
        header_style="bold",
    )
    people_table.add_column("#", justify="right", style="dim")
    people_table.add_column("name", overflow="fold")
    people_table.add_column("peer", no_wrap=True)
    people_table.add_column("accounts", style="dim", overflow="fold")
    people_table.add_column("messages", justify="right")
    people_table.add_column("held", justify="right")
    people_table.add_column("modeled")
    for number, p in enumerate(peers, start=1):
        accounts = ", ".join(dict.fromkeys(a.source for a in p.accounts)) + (
            f" ({len(p.accounts)})" if len(p.accounts) > 1 else ""
        )
        people_table.add_row(
            str(number),
            p.display_name or "",
            p.peer_id,
            accounts,
            f"{p.messages:,}",
            f"{p.held:,}" if p.held else "",
            _modeled(p.modeled),
        )
    stdout_console.print(people_table)
    if len(peers) < st.peers:
        status(f"showing {len(peers)} of {st.peers:,} peers; --limit for more")

    sessions_table = Table(
        title=f"Sessions ({st.sessions:,}, {st.sessions_not_modeled:,} not modeled)",
        show_header=True,
        header_style="bold",
    )
    sessions_table.add_column("#", justify="right", style="dim")
    sessions_table.add_column("name", overflow="fold")
    sessions_table.add_column("session", no_wrap=True)
    sessions_table.add_column("source", style="dim")
    sessions_table.add_column("messages", justify="right")
    sessions_table.add_column("modeled")
    for number, s in enumerate(sessions, start=1):
        sessions_table.add_row(
            str(number),
            s.display_name or "",
            s.session_id,
            s.source,
            f"{s.messages:,}",
            _modeled(s.modeled),
        )
    stdout_console.print(sessions_table)
    if len(sessions) < st.sessions:
        status(f"showing {len(sessions)} of {st.sessions:,} sessions; --limit for more")
    if st.sources:
        sources_table = Table(
            title=f"Synced sources ({len(st.sources):,})",
            show_header=True,
            header_style="bold",
        )
        sources_table.add_column("source", no_wrap=True)
        sources_table.add_column("last sync")
        sources_table.add_column("newest record")
        sources_table.add_column("error", overflow="fold")
        for source in st.sources:
            sources_table.add_row(
                f"{source.source}/{source.source_instance}",
                _ago(source.last_synced_at),
                _ago(source.last_record_at) if source.last_record_at else "",
                Text(source.error, style="red") if source.error else "",
            )
        stdout_console.print(sources_table)
    if r.deferred:
        status(
            "Exclude with `honcho peer exclude N` or `honcho session exclude N`,"
            + " then run `honcho ingest derive`."
        )


@app.command("status")
@experimental
def ingest_status(
    limit: int = typer.Option(
        50, "--limit", help="Peers and sessions to list, most records first"
    ),
    workspace: str | None = typer.Option(
        None, "--workspace", "-w", help="Override workspace ID"
    ),
    json_output: bool = typer.Option(False, "--json", help="Force JSON output"),
) -> None:
    """What the workspace's imports became: records, peers and sessions.

    Peers and sessions are numbered, most records first; `honcho peer exclude
    N` and `honcho session exclude N` take those numbers.
    """
    handle_cmd_flags(json_output=json_output, workspace=workspace)
    if limit < 1:
        print_error("INVALID_ARGUMENT", "--limit must be positive")
        raise typer.Exit(1)
    client, config = get_client()
    wid = config.workspace_id
    size = min(limit, 100)
    try:
        st = client.ingest_status()
        peers = _first(client.ingest_peers(size=size), limit)
        sessions = _first(client.ingest_sessions(size=size), limit)
        # Held peers often have few records, so the list above can miss them.
        # A server without the `held` filter lists everyone: keep the held.
        held_peers = (
            [p for p in client.ingest_peers(held=True, size=100) if p.held]
            if st.records.held
            else []
        )
    except Exception as e:
        _ingest_error(e, wid)
    save_listing(
        str(client.base_url),
        _credential(client),
        wid,
        [p.peer_id for p in peers],
        [s.session_id for s in sessions],
    )
    if use_json():
        print_json(
            {
                "status": st.model_dump(mode="json"),
                "peers": [p.model_dump(mode="json") for p in peers],
                "sessions": [s.model_dump(mode="json") for s in sessions],
                "held_peers": [p.model_dump(mode="json") for p in held_peers],
            }
        )
        return
    first_import_tokens: int | None = None
    if st.records.deferred:
        try:
            first_import_tokens = client.ingest_estimate(
                days=[7]
            ).total.first_import.tokens
        except Exception:
            first_import_tokens = None
    _print_status(st, peers, sessions, first_import_tokens, held_peers)


# How long `derive --watch` waits without progress before explaining why.
STALL_SECONDS = 90


def _dry_run_notice(estimate: IngestEstimateResponse, source: str | None) -> str:
    """What the derive ends: the dry runs still on that it takes, by name."""
    ending = [
        f"{s.source}/{s.source_instance}"
        for s in estimate.sources
        if s.dry_run and (source is None or s.source == source)
    ]
    if not estimate.dry_run:
        return ""
    if estimate.sources and not any(
        "dry_run" in s.model_fields_set for s in estimate.sources
    ):
        # A server from before the dry run per source: its sources say nothing of
        # their own, and its derive ends every source's dry run, for good.
        return (
            "This ends the dry run for the whole workspace: waiting records can no"
            + " longer be edited, and followers set to --derive auto start deriving"
            + " new ones."
        )
    effect = (
        "waiting records can no longer be edited, and followers set to --derive"
        + " auto start deriving new ones."
    )
    if source is None:
        # Every source's dry run ends, ones the estimate doesn't list included:
        # a followed source with nothing waiting, or one not imported yet.
        named = f": {', '.join(ending)}, and" if ending else ","
        notice = (
            f"This ends the dry run of every source{named} any not listed here"
            + f" (nothing waiting, or not imported yet): {effect}"
        )
    elif ending:
        notice = (
            f"This ends the dry run of {', '.join(ending)}: {effect}"
            + " Other sources stay in theirs."
        )
    else:
        notice = (
            "This ends the dry run of sources not imported yet. Other sources stay"
            + " in theirs."
        )
    linked = [
        f"{s.organizer_linked:,} {'account' if s.organizer_linked == 1 else 'accounts'}"
        + f" of {s.source}/{s.source_instance}"
        for s in estimate.sources
        if s.dry_run and s.organizer_linked and (source is None or s.source == source)
    ]
    if linked:
        notice += (
            f" The organizer linked {', '.join(linked)} on its own, and once"
            + " derived a link can't be taken back: check them first with"
            + " `honcho ingest suggestions --no-refresh --status applied`."
        )
    return notice


def _print_estimate(estimate: IngestEstimateResponse) -> None:
    """The estimate as a table: a row per source instance, then the total."""
    windows = [p.days for p in estimate.total.pace]
    table = Table(show_edge=False, pad_edge=False)
    table.add_column("Source")
    table.add_column("Records", justify="right")
    table.add_column("Tokens", justify="right")
    for days in windows:
        table.add_column(f"Per month ({days}d)", justify="right")
    partial = False
    for source in estimate.sources:
        paces: list[str] = []
        for pace in source.pace:
            partial = partial or pace.partial
            paces.append(f"{pace.tokens_per_month:,}" + ("*" if pace.partial else ""))
        table.add_row(
            f"{source.source} · {source.source_instance}",
            f"{source.first_import.records:,}",
            f"{source.first_import.tokens:,}",
            *paces,
        )
    total = estimate.total
    table.add_row(
        Text("Total", style="bold"),
        f"{total.first_import.records:,}",
        f"{total.first_import.tokens:,}",
        *(f"{p.tokens_per_month:,}" for p in total.pace),
    )
    stdout_console.print(table)
    stdout_console.print(
        "Records and tokens: the first import, waiting to be derived. Only what"
        + " will be modeled is counted."
    )
    stdout_console.print(
        "Per month (Nd): tokens a month at the pace of the source's last N days"
        + " of messages."
    )
    if partial:
        stdout_console.print(
            "* Less history than the window: the pace is over the days it covers."
        )


@app.command("estimate")
@experimental
def estimate_cost(
    days: list[int] | None = typer.Option(
        None, "--days", help="A pace window in days (repeatable; default 7 and 30)"
    ),
    source: str | None = typer.Option(None, "--source", help="Only this source"),
    source_instance: str | None = typer.Option(
        None, "--source-instance", help="With --source: only this instance of it"
    ),
    workspace: str | None = typer.Option(
        None, "--workspace", "-w", help="Override workspace ID"
    ),
    json_output: bool = typer.Option(False, "--json", help="Force JSON output"),
) -> None:
    """The tokens deriving will use, per source.

    The first import: records waiting to be derived and their tokens. Going
    forward: tokens per month at the pace of the last 7 and 30 days, by the
    messages' own times, so you can see what keeping each source current costs
    as its traffic changes. Only what will be modeled is counted.
    """
    handle_cmd_flags(json_output=json_output, workspace=workspace)
    if source_instance is not None and source is None:
        print_error("INVALID_ARGUMENT", "--source-instance needs --source")
        raise typer.Exit(1)
    client, config = get_client()
    wid = config.workspace_id
    try:
        estimate = client.ingest_estimate(
            days=days or None, source=source, source_instance=source_instance
        )
    except Exception as e:
        _ingest_error(e, wid)
    if use_json():
        print_json(estimate.model_dump(mode="json"))
        return
    _print_estimate(estimate)


@app.command("derive")
@experimental
def derive_records(
    watch: bool = typer.Option(
        False, "--watch", help="Follow the queue until derivation finishes"
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Don't ask for confirmation"),
    source: str | None = typer.Option(
        None,
        "--source",
        help="Derive only the sessions holding this source's records, whole",
    ),
    source_instance: str | None = typer.Option(
        None, "--source-instance", help="With --source: only this instance of it"
    ),
    workspace: str | None = typer.Option(
        None, "--workspace", "-w", help="Override workspace ID"
    ),
    json_output: bool = typer.Option(False, "--json", help="Force JSON output"),
) -> None:
    """Derive the records imported with `--derive later`.

    Shows the estimate and asks before releasing anything; `--yes` skips the
    question, and is needed without a terminal. Releases only what the estimate
    counted: records arriving while you read it wait for the next derive. Any
    derive ends the dry run of what it takes: with `--source`, that source's
    instances; without, every source's. Exclusions made before this apply;
    changes made after it only affect records released later.
    """
    handle_cmd_flags(json_output=json_output, workspace=workspace)
    if source_instance is not None and source is None:
        print_error("INVALID_ARGUMENT", "--source-instance needs --source")
        raise typer.Exit(1)
    if not yes and use_json():
        print_error("CONFIRMATION_REQUIRED", "Pass --yes to derive without a prompt.")
        raise typer.Exit(1)
    client, config = get_client()
    wid = config.workspace_id
    estimate = None
    deferred = 0
    try:
        try:
            estimate = client.ingest_estimate(
                source=source, source_instance=source_instance
            )
        except NotFoundError:
            # A missing workspace, or a server older than the estimate. Status
            # tells them apart: it raises for the workspace, answers for the server.
            deferred = client.ingest_status().records.deferred
            if source is not None:
                print_error(
                    "ESTIMATE_UNSUPPORTED",
                    "--source needs a server that has `ingest estimate`; derive"
                    + " everything without it, or upgrade the server.",
                )
                raise typer.Exit(1) from None
        if estimate is not None:
            first = estimate.total.first_import
            # Nothing will be modeled, but unmodeled records may still wait. With
            # --source, the estimate is the whole scope: the status count covers
            # every source, and a derive without one ends every source's dry run.
            nothing = first.records == 0 and (
                source is not None or client.ingest_status().records.deferred == 0
            )
        else:
            nothing = deferred == 0
    except Exception as e:
        if isinstance(e, typer.Exit):
            raise
        _ingest_error(e, wid)
    if nothing:
        if watch:
            _watch(client, 0)
        elif use_json():
            print_json({"pending": 0, "remaining": 0})
        else:
            stdout_console.print("Nothing to derive.")
        return
    if not yes:
        if estimate is not None:
            _print_estimate(estimate)
            if notice := _dry_run_notice(estimate, source):
                stdout_console.print(notice)
            total = estimate.total.first_import
            question = f"Derive {total.records:,} records ({total.tokens:,} tokens)?"
        else:
            question = f"Derive {deferred:,} deferred records?"
        typer.confirm(question, abort=True)
    try:
        released = client.ingest_derive(
            source=source,
            source_instance=source_instance,
            created_before=estimate.as_of if estimate is not None else None,
        )
    except Exception as e:
        _ingest_error(e, wid)
    if not watch:
        if use_json():
            print_json(released.model_dump())
            return
        stdout_console.print(f"Released {released.pending:,} records for derivation.")
        if released.remaining:
            status(
                f"{released.remaining:,} are still deferred (records still arriving)."
            )
        status(
            "Follow progress with `honcho ingest derive --watch` or `honcho workspace queue-status`."
        )
        return
    _watch(client, released.pending)


def _reports_outcomes(records: Any) -> bool:
    """Whether the server told derived and failed records from queued ones.

    An older server counts both as `queued`, and an older SDK has no such fields.
    """
    return "derived" in getattr(records, "model_fields_set", set())


def _watch(client: Honcho, released: int) -> None:
    if not use_json():
        stdout_console.print(f"Released {released:,} records for derivation.")
    first = client.ingest_status().records
    if _reports_outcomes(first):
        _watch_records(client, released, first)
    else:
        _watch_queue(client, released, first.pending)


def _watch_records(client: Honcho, released: int, first: Any) -> None:
    """Follow this workspace's released records until none is in flight."""
    r = first
    last_left: int | None = None
    last_change = time.monotonic()
    explained = False
    try:
        while True:
            left = r.pending + r.queued
            settled = left == 0
            if settled:
                # A receipt can settle while some of its queue rows still run (a
                # failure is recorded on the first errored row), so finish only
                # once the queue is empty too.
                queue = client.queue_status()
                left = queue.pending_work_units + queue.in_progress_work_units
                if left == 0:
                    break
            if left != last_left:
                last_left, last_change = left, time.monotonic()
                if not use_json():
                    failed = f" · {r.failed:,} failed" if r.failed else ""
                    if settled:
                        # `left` counts queue work units here, not records.
                        status(
                            f"{r.derived:,} derived{failed} · all records settled,"
                            f" waiting on {left:,} queue work units"
                        )
                    else:
                        status(f"{r.derived:,} derived{failed} · {left:,} to go")
            elif not explained and time.monotonic() - last_change > STALL_SECONDS:
                explained = True
                queue = client.queue_status()
                if queue.in_progress_work_units:
                    status(
                        "The rest is still running; a unit that fails is retried,"
                        + " which can take a while."
                    )
                else:
                    status(
                        "The rest may be waiting to batch: the server derives a small"
                        + " group of messages once it has waited a while (30 minutes"
                        + " by default)."
                    )
            time.sleep(2)
            r = client.ingest_status().records
    except KeyboardInterrupt:
        status("Stopped watching; derivation continues on the server.")
        raise typer.Exit(130) from None
    if use_json():
        print_json(
            {
                "released": released,
                "finished": True,
                "derived": r.derived,
                "failed": r.failed,
            }
        )
    else:
        failed = f", {r.failed:,} failed" if r.failed else ""
        stdout_console.print(
            f"Derivation finished: {r.derived:,} records derived{failed}."
        )


def _watch_queue(client: Honcho, released: int, first_pending: int) -> None:
    """Follow the workspace's queue: for a server that doesn't report derived
    records."""
    pending: int | None = first_pending
    last_left: int | None = None
    last_change = time.monotonic()
    explained = False
    try:
        while True:
            # Released records are queued right away, or by a background sweep
            # when their session was busy; until then they aren't in the queue.
            # Read them first: a sweep between the two reads then shows up in
            # the queue rather than being missed.
            if pending is None:
                pending = client.ingest_status().records.pending
            queue = client.queue_status()
            left = queue.pending_work_units + queue.in_progress_work_units
            if left == 0 and pending == 0:
                break
            if left != last_left:
                last_left, last_change = left, time.monotonic()
                if not use_json():
                    # honcho-ai before failed_work_units has no such field.
                    failed_units: int = getattr(queue, "failed_work_units", 0)
                    failed = f" · {failed_units:,} failed" if failed_units else ""
                    status(
                        f"{queue.completed_work_units:,} done{failed} · {left:,} to go"
                    )
            elif not explained and time.monotonic() - last_change > STALL_SECONDS:
                explained = True
                status(
                    "The rest may be waiting to batch: the server derives a small"
                    + " group of messages once it has waited a while (30 minutes by"
                    + " default)."
                )
            time.sleep(2)
            pending = None
    except KeyboardInterrupt:
        status("Stopped watching; derivation continues on the server.")
        raise typer.Exit(130) from None
    if use_json():
        print_json({"released": released, "finished": True})
    else:
        stdout_console.print("Derivation finished.")


# ---------------------------------------------------------------------------
# Exclusions, registered as `honcho peer exclude/include` and
# `honcho session exclude/include`.
# ---------------------------------------------------------------------------


def _note_derived(client: Honcho) -> None:
    """Say that an exclusion doesn't undo what was already derived."""
    try:
        r = client.ingest_status().records
        released = r.queued + getattr(r, "derived", 0) + getattr(r, "failed", 0)
    except Exception:
        return
    if released:
        status(
            "Applies to records not yet released; conclusions already derived"
            + " stay as they are."
        )


def set_peer_modeled(ref: str, modeled: bool) -> None:
    """Turn derivation about an imported peer off or on (`observe_me`)."""
    client, config = get_client()
    wid = config.workspace_id
    try:
        peers = [(p.peer_id, p.display_name) for p in client.ingest_peers(size=100)]
    except Exception as e:
        _ingest_error(e, wid)
    peer_id = resolve(
        ref,
        kind="peers",
        base_url=str(client.base_url),
        credential=_credential(client),
        workspace_id=wid,
        candidates=peers,
    )
    try:
        # `observe_me` is a peer's only configuration, so nothing else to keep.
        # The listing just found the workspace, so the update mustn't create it.
        with read_only(client):
            Peer(peer_id, client).set_configuration(PeerConfig(observe_me=modeled))
    except Exception as e:
        _handle_error(e, "peer", peer_id)
    name = dict(peers).get(peer_id)
    if use_json():
        print_json({"peer_id": peer_id, "display_name": name, "modeled": modeled})
        return
    label = f"{name} ({peer_id})" if name else peer_id
    stdout_console.print(f"{label}: {'modeled' if modeled else 'not modeled'}")
    _note_derived(client)


def set_session_modeled(ref: str, modeled: bool) -> None:
    """Turn reasoning for an imported session off or on; summaries continue."""
    client, config = get_client()
    wid = config.workspace_id
    try:
        listed = [
            (s.session_id, s.display_name) for s in client.ingest_sessions(size=100)
        ]
    except Exception as e:
        _ingest_error(e, wid)
    session_id = resolve(
        ref,
        kind="sessions",
        base_url=str(client.base_url),
        credential=_credential(client),
        workspace_id=wid,
        candidates=listed,
    )
    try:
        # Read through the list, which never creates; the update replaces the
        # whole configuration, so everything else in it is sent back as is.
        # The listing just found the workspace, so neither the read nor the
        # update may create it.
        with read_only(client):
            # The page yields Session objects (see the SDK's sessions transform).
            sessions = cast(
                "Iterable[Session]", client.sessions(filters={"id": session_id})
            )
            session = next(iter(sessions), None)
            if session is None:
                print_error(
                    "SESSION_NOT_FOUND",
                    f"Session '{session_id}' no longer exists.",
                    {"session": session_id},
                )
                raise typer.Exit(1)
            current = session.configuration or SessionConfiguration()
            reasoning = (current.reasoning or ReasoningConfiguration()).model_copy(
                update={"enabled": modeled}
            )
            session.set_configuration(
                current.model_copy(update={"reasoning": reasoning})
            )
    except typer.Exit:
        raise
    except Exception as e:
        _handle_error(e, "session", session_id)
    name = dict(listed).get(session_id)
    if use_json():
        print_json({"session_id": session_id, "display_name": name, "modeled": modeled})
        return
    label = f"{name} ({session_id})" if name else session_id
    stdout_console.print(f"{label}: {'modeled' if modeled else 'not modeled'}")
    _note_derived(client)


# ---------------------------------------------------------------------------
# Reset, link, unlink: fixing who is who, applied on the next import.
# ---------------------------------------------------------------------------

RESET_POLL_SECONDS = 2
# How long `ingest reset` waits for the background deletion before giving up.
RESET_WAIT_SECONDS = 600


def _refused(e: Exception, code: str, *, hint: str | None) -> NoReturn:
    """A 409 from link or unlink: say the server's reason, and how to proceed."""
    message = str(e)
    if hint and "reset" in message.lower():
        message += f" Run the same command with {hint} to reset the import first."
    print_error(code, message)
    raise typer.Exit(1)


def _reset(client: Honcho, wid: str, *, yes: bool, wait: bool = True) -> Any:
    """Reset the import, after a confirmation, and wait for the deletion.

    Returns the server's reset response. Raises ``typer.Exit`` when the
    confirmation is missing, the reset fails, or the wait times out.
    """
    if not yes:
        if use_json():
            print_error(
                "CONFIRMATION_REQUIRED", "Pass --yes to reset without a prompt."
            )
            raise typer.Exit(1)
        typer.confirm(
            f"Delete every imported session in '{wid}', with its messages?", abort=True
        )
    try:
        reset = client.ingest_reset()
    except Exception as e:
        _ingest_error(e, wid)
    if not wait:
        return reset
    deadline = time.monotonic() + RESET_WAIT_SECONDS
    try:
        while client.ingest_status().sessions_being_deleted:
            if time.monotonic() > deadline:
                print_error(
                    "RESET_STILL_RUNNING",
                    "Still deleting in the background; check `honcho ingest status`.",
                )
                raise typer.Exit(1)
            time.sleep(RESET_POLL_SECONDS)
    except KeyboardInterrupt:
        status("Stopped waiting; the deletion continues on the server.")
        raise typer.Exit(130) from None
    return reset


def _peers(client: Honcho) -> list[Any]:
    return list(client.ingest_peers(size=100))


@app.command("reset")
@experimental
def reset_import(
    yes: bool = typer.Option(False, "--yes", "-y", help="Don't ask for confirmation"),
    wait: bool = typer.Option(
        True, "--wait/--no-wait", help="Wait until the deletion has finished"
    ),
    workspace: str | None = typer.Option(
        None, "--workspace", "-w", help="Override workspace ID"
    ),
    json_output: bool = typer.Option(False, "--json", help="Force JSON output"),
) -> None:
    """Delete the imported sessions, to import again after a link or a fix.

    Deletes every session holding imported records, with their messages.
    Peers, their exclusions and links stay; session exclusions go with the
    sessions. Use it before anything is derived: the import runs again for free.
    """
    handle_cmd_flags(json_output=json_output, workspace=workspace)
    client, config = get_client()
    wid = config.workspace_id
    reset = _reset(client, wid, yes=yes, wait=wait)
    if use_json():
        print_json({"sessions": len(reset.sessions), "waited": wait})
        return
    stdout_console.print(f"Reset {len(reset.sessions):,} imported sessions.")
    status("Link or fix what you need, then run `honcho ingest import` again.")


def _n_records(count: int, kind: str = "") -> str:
    """``1 held record`` / ``2 held records``."""
    noun = f"{kind} record" if kind else "record"
    return f"{count:,} {noun}" + ("" if count == 1 else "s")


def _settle_held(refs: list[str], *, discard: bool) -> None:
    """Release or discard the held accounts of the peers REFS name."""
    client, config = get_client()
    wid = config.workspace_id
    try:
        peers = _peers(client)
    except Exception as e:
        _ingest_error(e, wid)
    candidates = [(p.peer_id, p.display_name) for p in peers]
    peer_ids = [
        resolve(
            ref, kind="peers", base_url=str(client.base_url),
            credential=_credential(client), workspace_id=wid, candidates=candidates,
        )
        for ref in refs
    ]  # fmt: skip
    try:
        settled = (
            client.ingest_discard(peer_ids)
            if discard
            else client.ingest_release(peer_ids)
        )
    except ConflictError as e:
        _refused(e, "DISCARD_REFUSED" if discard else "RELEASE_REFUSED", hint=None)
    except Exception as e:
        _ingest_error(e, wid)
    if use_json():
        print_json(settled.model_dump(mode="json"))
        return
    names = dict(candidates)
    who = ", ".join(names.get(p) or p for p in settled.peers)
    held = _n_records(settled.records, "held")
    if discard:
        stdout_console.print(f"Discarded {who}: {held} dropped")
    else:
        stdout_console.print(f"Released {who}: {held} written and queued")


@app.command("release")
@experimental
def release_people(
    refs: list[str] = typer.Argument(
        help="Peers: number from `ingest status`, peer ID, or display name"
    ),
    workspace: str | None = typer.Option(
        None, "--workspace", "-w", help="Override workspace ID"
    ),
    json_output: bool = typer.Option(False, "--json", help="Force JSON output"),
) -> None:
    """Release peers whose new accounts were held for review.

    After the dry run, records from an account the workspace hadn't seen wait,
    unwritten, until someone decides who it is (`honcho ingest status` counts
    them). Releasing writes them as that peer's messages and derives them. To
    put a held account on someone already in the workspace, `honcho ingest
    link` them instead.
    """
    handle_cmd_flags(json_output=json_output, workspace=workspace)
    _settle_held(refs, discard=False)


@app.command("discard")
@experimental
def discard_people(
    refs: list[str] = typer.Argument(
        help="Peers: number from `ingest status`, peer ID, or display name"
    ),
    workspace: str | None = typer.Option(
        None, "--workspace", "-w", help="Override workspace ID"
    ),
    json_output: bool = typer.Option(False, "--json", help="Force JSON output"),
) -> None:
    """Discard peers whose new accounts were held for review.

    Their held records are dropped, and so is every later record from those
    accounts: nothing about them is written or derived.
    """
    handle_cmd_flags(json_output=json_output, workspace=workspace)
    _settle_held(refs, discard=True)


@app.command("link")
@experimental
def link_people(
    refs: list[str] = typer.Argument(
        help="Peers: number from `ingest status`, peer ID, or display name. Without"
        + " --keep, the first is kept"
    ),
    keep: str | None = typer.Option(
        None,
        "--keep",
        help="Keep this peer ID, taken literally (any peer, including one no import"
        + " created); every peer in REFS is linked into it",
    ),
    reset: bool = typer.Option(
        False,
        "--reset",
        help="Reset the import first (deletes the imported sessions and waits); the"
        + " peers are found before the reset, so their numbers stay right",
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Don't ask before --reset"),
    workspace: str | None = typer.Option(
        None, "--workspace", "-w", help="Override workspace ID"
    ),
    json_output: bool = typer.Option(False, "--json", help="Force JSON output"),
) -> None:
    """Treat several imported accounts as one person.

    Every account of the other peers maps to the first. During the dry run
    (before anything is derived) their stored records move to the first peer
    at once. After it, nothing already imported moves, so an import that holds
    their records is reset first: `honcho ingest link 1 24 --reset`, then
    `honcho ingest import` again.
    """
    handle_cmd_flags(json_output=json_output, workspace=workspace)
    if len(refs) + (1 if keep else 0) < 2:
        print_error(
            "INVALID_ARGUMENT",
            "Name at least two peers (the first is kept), or --keep and one more.",
        )
        raise typer.Exit(1)
    client, config = get_client()
    wid = config.workspace_id
    try:
        peers = _peers(client)
    except Exception as e:
        _ingest_error(e, wid)
    candidates = [(p.peer_id, p.display_name) for p in peers]

    def peer(ref: str) -> str:
        return resolve(
            ref,
            kind="peers",
            base_url=str(client.base_url),
            credential=_credential(client),
            workspace_id=wid,
            candidates=candidates,
        )

    # The kept peer can be any peer, including one made by hand that no
    # import created; the server checks that it exists. --keep takes the ID
    # literally, for an ID that reads like a list number or a display name.
    if keep:
        peer_ids = [keep, *(peer(ref) for ref in refs)]
    else:
        first = refs[0]
        listed = {i for i, _ in candidates} | {n.casefold() for _, n in candidates if n}
        kept = (
            peer(first)
            if first.isdigit() or first in listed or first.casefold() in listed
            else first
        )
        peer_ids = [kept, *(peer(ref) for ref in refs[1:])]
    if reset:
        _reset(client, wid, yes=yes)
    try:
        linked = client.ingest_link(peer_ids)
    except ConflictError as e:
        _refused(e, "LINK_REFUSED", hint=None if reset else "--reset")
    except Exception as e:
        _ingest_error(e, wid)
    if use_json():
        print_json(linked.model_dump(mode="json"))
        return
    name = dict(candidates).get(linked.peer_id) or linked.peer_id
    accounts = ", ".join(
        f"{a.source} {a.display_name or a.id}" for a in linked.accounts
    )
    stdout_console.print(f"{name} ({linked.peer_id}) now has: {accounts}")
    if linked.moved_records:
        status(f"Moved {linked.moved_records} stored records to {name}.")
    elif reset:
        status("Run `honcho ingest import` again: their records go to one person.")


@app.command("unlink")
@experimental
def unlink_account(
    peer: str = typer.Argument(help="The peer the account was linked into"),
    account: str = typer.Argument(
        help="The account: its ID or display name in the source, or SOURCE:ID"
    ),
    reset: bool = typer.Option(
        False,
        "--reset",
        help="Reset the import first (deletes the imported sessions and waits)",
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Don't ask before --reset"),
    workspace: str | None = typer.Option(
        None, "--workspace", "-w", help="Override workspace ID"
    ),
    json_output: bool = typer.Option(False, "--json", help="Force JSON output"),
) -> None:
    """Take a linked account back out of a peer.

    During the dry run its stored records go back at once. After it, as for a
    link, an import that holds its records is reset first:
    `honcho ingest unlink 1 alexdev --reset`, then import again.
    """
    handle_cmd_flags(json_output=json_output, workspace=workspace)
    client, config = get_client()
    wid = config.workspace_id
    try:
        peers = _peers(client)
    except Exception as e:
        _ingest_error(e, wid)
    peer_id = resolve(
        peer,
        kind="peers",
        base_url=str(client.base_url),
        credential=_credential(client),
        workspace_id=wid,
        candidates=[(p.peer_id, p.display_name) for p in peers],
    )
    accounts = next(p.accounts for p in peers if p.peer_id == peer_id)

    def named(a: Any, text: str) -> bool:
        return a.id == text or (a.display_name or "").casefold() == text.casefold()

    # The ID or name as given first (an ID can contain ":"), then SOURCE:ID.
    matches = [a for a in accounts if a.id is not None and named(a, account)]
    if not matches and ":" in account:
        source, _, rest = account.partition(":")
        matches = [
            a
            for a in accounts
            if a.id is not None and a.source == source and named(a, rest)
        ]
    if len(matches) != 1:
        print_error(
            "ACCOUNT_NOT_FOUND" if not matches else "AMBIGUOUS",
            f"{'No' if not matches else 'More than one'} account of this peer"
            + f" matches '{account}'.",
            {"accounts": [f"{a.source}:{a.id} ({a.display_name})" for a in accounts]},
        )
        raise typer.Exit(1)
    chosen = matches[0]
    assert chosen.id is not None
    if reset:
        _reset(client, wid, yes=yes)
    try:
        unlinked = client.ingest_unlink(
            peer_id,
            source=chosen.source,
            source_instance=chosen.source_instance,
            account_id=chosen.id,
        )
    except ConflictError as e:
        _refused(e, "UNLINK_REFUSED", hint=None if reset else "--reset")
    except Exception as e:
        _ingest_error(e, wid)
    if use_json():
        print_json(unlinked.model_dump(mode="json"))
        return
    label = f"{chosen.source} {chosen.display_name or chosen.id}"
    if unlinked.moved_records:
        stdout_console.print(
            f"{label} is back on {unlinked.peer_id}, with its"
            + f" {unlinked.moved_records} stored records."
        )
    else:
        stdout_console.print(
            f"{label} goes back to {unlinked.peer_id} from the next import on."
        )


# ---------------------------------------------------------------------------
# Suggested links
# ---------------------------------------------------------------------------

suggestions_app = typer.Typer(
    cls=HonchoTyperGroup,
    help="Experimental: accounts that look like one person, bots and noisy"
    + " sessions, to accept or dismiss.",
)
app.add_typer(suggestions_app, name="suggestions")

REFRESH_POLL_SECONDS = 1
REFRESH_WAIT_SECONDS = 300

# A suggestion's label is the stage that made it and its confidence, such as
# `rules:high`, or `model:high` for a model's verdict on a pair the rules left at
# `low`. Labels name groups to list or accept.
SUGGESTION_STAGES = ("rules", "model")
SUGGESTION_CONFIDENCES = ("high", "low")
SUGGESTION_LABELS = tuple(
    f"{stage}:{confidence}"
    for stage in SUGGESTION_STAGES
    for confidence in SUGGESTION_CONFIDENCES
)
# What a suggestion is about: two accounts that look like one person, an
# account that looks like a bot its source didn't flag, or a session whose
# records come mostly from bots.
SUGGESTION_KINDS = ("same_peer", "bot", "noisy_session")


def _parse_kind(value: str | None) -> str | None:
    """A kind, or None; exits on one that isn't a kind."""
    if value is not None and value not in SUGGESTION_KINDS:
        print_error(
            "INVALID_ARGUMENT",
            f"Unknown suggestion kind {value!r}: use one of "
            + ", ".join(SUGGESTION_KINDS),
        )
        raise typer.Exit(1)
    return value


def _suggestion_label(suggestion: Any) -> str:
    return f"{suggestion.stage}:{suggestion.confidence}"


def _parse_label(value: str) -> tuple[str, str]:
    """A label's stage and confidence; exits on one that isn't a label."""
    if value not in SUGGESTION_LABELS:
        print_error(
            "INVALID_ARGUMENT",
            f"Unknown suggestion label {value!r}: use one of "
            + ", ".join(SUGGESTION_LABELS),
        )
        raise typer.Exit(1)
    stage, confidence = value.split(":")
    return stage, confidence


def _wait_for_refresh(client: Honcho) -> bool:
    """Wait until no refresh is waiting or running; False if it outlasted the wait."""
    deadline = time.monotonic() + REFRESH_WAIT_SECONDS
    try:
        while client.ingest_status().suggestions.refreshing:
            if time.monotonic() > deadline:
                return False
            time.sleep(REFRESH_POLL_SECONDS)
    except KeyboardInterrupt:
        status("Stopped waiting; the refresh continues on the server.")
        raise typer.Exit(130) from None
    return True


def _account_label(account: Any) -> str:
    name = account.display_name or account.id or "?"
    handle = f" ({account.handle})" if account.handle and account.handle != name else ""
    return f"{account.source} {name}{handle}"


def _subject(suggestion: Any) -> str:
    """What a suggestion is about: its accounts, or its session."""
    if suggestion.kind == "noisy_session" and suggestion.session is not None:
        session = suggestion.session
        name = session.display_name or session.session_id
        return f"session {name} ({session.records:,} records)"
    return " + ".join(_account_label(a) for a in suggestion.accounts)


def _print_suggestions(
    found: list[Any], total: int, *, show_status: bool = False
) -> None:
    table = Table(title=f"Suggestions ({total})", show_header=True, header_style="bold")
    table.add_column("#", justify="right", style="dim")
    table.add_column("label")
    if show_status:
        table.add_column("status")
    table.add_column("kind")
    table.add_column("about", overflow="fold")
    # Only same-peer suggestions that accepting would link keep someone.
    show_keeps = any(s.keeps for s in found)
    if show_keeps:
        table.add_column("keeps", overflow="fold")
    table.add_column("why", overflow="fold")
    for number, s in enumerate(found, start=1):
        label = Text(
            _suggestion_label(s), style="green" if s.confidence == "high" else "yellow"
        )
        about = _subject(s)
        if s.linked:
            about += " (already one peer)"
        if s.excluded:
            about += " (already excluded)"
        why = "; ".join(e.detail for e in s.evidence)
        row = [str(number), label]
        if show_status:
            row.append(s.status)
        row += [s.kind.replace("_", " "), about]
        if show_keeps:
            row.append(s.keeps or "")
        table.add_row(*row, why)
    stdout_console.print(table)
    if any(s.status == "applied" for s in found):
        status(
            "The organizer linked the `applied` ones on its own: confirm with"
            + " `honcho ingest suggestions accept N`, or take one back with"
            + " `honcho ingest suggestions undo N`."
        )
    if show_status and any(
        s.kind == "same_peer" and s.status == "dismissed" for s in found
    ):
        status(
            "A dismissed suggestion can't be accepted; to link that pair anyway, use"
            + " `honcho ingest link`."
        )
    if any(s.kind == "same_peer" and s.status == "open" for s in found):
        status(
            "Accept links with `honcho ingest suggestions accept N` (or a label,"
            + " such as `accept rules:high`; it keeps the peer under `keeps`, or"
            + " pass `--keep`). Before anything is derived the records move at"
            + " once; after, add `--reset` and run `honcho ingest import` again."
        )
    if any(s.kind != "same_peer" for s in found):
        status(
            "Accepting a bot or a noisy session stops modeling it:"
            + " `honcho ingest suggestions accept N`."
        )
    if found:
        status("Dismiss with `honcho ingest suggestions dismiss N`.")


@suggestions_app.callback(invoke_without_command=True)
@experimental
def list_suggestions(
    ctx: typer.Context,
    refresh: bool = typer.Option(
        True,
        "--refresh/--no-refresh",
        help="Refresh the suggestions first and wait for it (on by default)",
    ),
    only: str | None = typer.Option(
        None,
        "--only",
        help="Only suggestions with this label: " + ", ".join(SUGGESTION_LABELS),
    ),
    kind: str | None = typer.Option(
        None,
        "--kind",
        help="Only suggestions of this kind: " + ", ".join(SUGGESTION_KINDS),
    ),
    state: str = typer.Option(
        "open", "--status", help="open (default), applied, accepted, dismissed or all"
    ),
    limit: int = typer.Option(
        50, "--limit", help="Suggestions to list, strongest first"
    ),
    include_linked: bool = typer.Option(
        False,
        "--include-linked",
        help="Also list open same-peer suggestions whose accounts are already one"
        + " peer, which leave nothing to decide",
    ),
    workspace: str | None = typer.Option(
        None, "--workspace", "-w", help="Override workspace ID"
    ),
    json_output: bool = typer.Option(False, "--json", help="Force JSON output"),
) -> None:
    """What the organizer noticed about the imports, with the evidence.

    Refreshes the suggestions from the imported records first (run it after
    importing, before a reset), then lists them numbered, strongest first. Each
    has a kind: `same_peer` (accounts from different sources that look like
    one person), `bot` (an account that looks like a bot its source didn't
    flag) or `noisy_session` (a session whose records come mostly from bots).
    Each has a label too: the stage that made it and its confidence. `rules:high`
    ones have evidence to accept at a glance; `rules:low` ones need a closer
    look. Unless it's turned off, a model judges the `rules:low` same-peer ones
    first: `model:high` when it finds them one person, `model:low` when it isn't
    sure. Before anything is derived, the organizer links the `high`
    same-peer ones on its own (status `applied`) unless the workspace's
    `organizer.apply` is false; `--status applied` lists them. Nothing else
    changes until you accept one. An open same-peer suggestion whose accounts
    are already one peer, through other links, leaves nothing to decide and
    isn't listed or counted; `--include-linked` lists it.
    """
    # Before any subcommand runs: `-w` here applies to `accept` and `dismiss` too.
    handle_cmd_flags(json_output=json_output, workspace=workspace)
    if ctx.invoked_subcommand is not None:
        return
    stage, confidence = _parse_label(only) if only else (None, None)
    kind = _parse_kind(kind)
    if state not in ("open", "applied", "accepted", "dismissed", "all"):
        print_error(
            "INVALID_ARGUMENT",
            "--status must be open, applied, accepted, dismissed or all",
        )
        raise typer.Exit(1)
    client, config = get_client()
    wid = config.workspace_id
    try:
        if refresh:
            client.ingest_refresh_suggestions()
            if not _wait_for_refresh(client):
                status(
                    "Still refreshing (is the deriver running?); showing the"
                    + " suggestions as they are now."
                )
        # Links the organizer made are not open: point to them from the table.
        applied = (
            client.ingest_suggestions(status="applied", size=1).total or 0
            if state == "open" and not use_json()
            else 0
        )
        page = client.ingest_suggestions(
            status=None if state == "all" else state,  # pyright: ignore[reportArgumentType]
            confidence=confidence,  # pyright: ignore[reportArgumentType]
            stage=stage,  # pyright: ignore[reportArgumentType]
            kind=kind,  # pyright: ignore[reportArgumentType]
            include_linked=include_linked,
            size=min(limit, 100),
        )
        found = _first(page, limit)
        total = page.total or len(found)
    except Exception as e:
        _ingest_error(e, wid)
    save_suggestions(
        str(client.base_url), _credential(client), wid, [s.id for s in found]
    )
    if use_json():
        print_json(
            [
                {**s.model_dump(mode="json"), "label": _suggestion_label(s)}
                for s in found
            ]
        )
        return
    _print_suggestions(found, total, show_status=state == "all")
    if applied:
        status(
            f"The organizer linked {applied} on its own; see them with"
            + " `honcho ingest suggestions --no-refresh --status applied`."
        )


def _suggestion_ids(client: Honcho, wid: str, refs: list[str]) -> list[str]:
    return [
        saved_suggestion(str(client.base_url), _credential(client), wid, ref)
        for ref in refs
    ]


@suggestions_app.command("accept")
@experimental
def accept_suggestions(
    refs: list[str] | None = typer.Argument(
        None,
        help="Suggestions: numbers from `ingest suggestions`, IDs, or labels such as"
        + " `rules:high` for every open one with that label",
    ),
    keep: str | None = typer.Option(
        None,
        "--keep",
        help="The peer to keep (one suggestion only). By default the one the"
        + " suggestions list shows under `keeps`",
    ),
    kind: str = typer.Option(
        "same_peer",
        "--kind",
        help="The kind a label accepts: "
        + ", ".join(SUGGESTION_KINDS)
        + " (same_peer by default: a bot or noisy session is accepted by name)",
    ),
    reset: bool = typer.Option(
        False,
        "--reset",
        help="Reset the import first (deletes the imported sessions and waits):"
        + " once something is derived, accepting a link needs the peers without"
        + " imported records",
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Don't ask before --reset"),
    workspace: str | None = typer.Option(
        None, "--workspace", "-w", help="Override workspace ID"
    ),
    json_output: bool = typer.Option(False, "--json", help="Force JSON output"),
) -> None:
    """Accept suggestions.

    Name them by number, by ID, or by label: `rules:high` accepts every open
    same-peer suggestion with that label (`--kind bot` for bots). Accepting a
    same-peer suggestion is `honcho ingest link` for its two peers: before
    anything is derived their stored records move at once; after, reset first
    (`--reset`), accept, then run `honcho ingest import` again. The suggestions
    are found before the reset, so their numbers stay right. Accepting one the
    organizer `applied` confirms it. Accepting a bot stops modeling the account's
    peer, as `honcho peer exclude` does; accepting a noisy session stops
    reasoning about it, as `honcho session exclude` does.
    """
    handle_cmd_flags(json_output=json_output, workspace=workspace)
    if not refs:
        print_error(
            "INVALID_ARGUMENT",
            "Name suggestions to accept: numbers, IDs, or a label such as rules:high.",
        )
        raise typer.Exit(1)
    # Suggestion IDs never contain a colon, so one marks a label.
    labels = [_parse_label(ref) for ref in refs if ":" in ref]
    named = [ref for ref in refs if ":" not in ref]
    if keep and (labels or len(named) != 1):
        print_error("INVALID_ARGUMENT", "--keep goes with exactly one suggestion.")
        raise typer.Exit(1)
    _parse_kind(kind)
    client, config = get_client()
    wid = config.workspace_id
    ids = _suggestion_ids(client, wid, named)
    for stage, confidence in labels:
        try:
            ids += [
                s.id
                for s in client.ingest_suggestions(
                    status="open",
                    stage=stage,  # pyright: ignore[reportArgumentType]
                    confidence=confidence,  # pyright: ignore[reportArgumentType]
                    kind=kind,  # pyright: ignore[reportArgumentType]
                    size=100,
                )
                if not s.linked and not s.excluded
            ]
        except Exception as e:
            _ingest_error(e, wid)
    ids = list(dict.fromkeys(ids))
    if not ids:
        print_error(
            "NOTHING_TO_ACCEPT",
            "No open "
            + ("" if kind == "same_peer" else f"{kind} ")
            + "suggestions with "
            + " or ".join(f"{stage}:{confidence}" for stage, confidence in labels)
            + ".",
        )
        raise typer.Exit(1)
    if reset:
        _reset(client, wid, yes=yes)
    accepted: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []
    # Each accept is its own link: one refused leaves the others done, so keep
    # going and report both.
    for suggestion_id in ids:
        try:
            result = client.ingest_accept_suggestion(suggestion_id, keep=keep)
        except Exception as e:
            failed.append({"suggestion": suggestion_id, "reason": str(e)})
            continue
        accepted.append(result.model_dump(mode="json"))
        if not use_json():
            if result.suggestion.kind == "bot":
                stdout_console.print(f"Not modeled: {_subject(result.suggestion)}")
            elif result.suggestion.kind == "noisy_session":
                stdout_console.print(
                    f"Not reasoned about: {_subject(result.suggestion)}"
                )
            elif result.link is None:
                stdout_console.print(
                    f"Already one person: {_subject(result.suggestion)}"
                )
            else:
                accounts = ", ".join(
                    f"{a.source} {a.display_name or a.id}" for a in result.link.accounts
                )
                moved = (
                    f" ({result.link.moved_records} stored records moved)"
                    if result.link.moved_records
                    else ""
                )
                stdout_console.print(
                    f"{result.link.peer_id} now has: {accounts}{moved}"
                )
    if use_json():
        print_json({"accepted": accepted, "failed": failed})
    else:
        for failure in failed:
            print_error(
                "ACCEPT_REFUSED", f"{failure['suggestion']}: {failure['reason']}"
            )
        if reset and any(a["suggestion"]["kind"] == "same_peer" for a in accepted):
            status("Run `honcho ingest import` again: linked records go to one person.")
    if failed:
        raise typer.Exit(1)


@suggestions_app.command("dismiss")
@experimental
def dismiss_suggestions(
    refs: list[str] = typer.Argument(
        help="Suggestions: numbers from `ingest suggestions`, or IDs"
    ),
    workspace: str | None = typer.Option(
        None, "--workspace", "-w", help="Override workspace ID"
    ),
    json_output: bool = typer.Option(False, "--json", help="Force JSON output"),
) -> None:
    """Dismiss suggestions: nothing changes, and a refresh won't bring them back."""
    handle_cmd_flags(json_output=json_output, workspace=workspace)
    client, config = get_client()
    wid = config.workspace_id
    dismissed: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []
    for suggestion_id in _suggestion_ids(client, wid, refs):
        try:
            result = client.ingest_dismiss_suggestion(suggestion_id)
        except Exception as e:
            failed.append({"suggestion": suggestion_id, "reason": str(e)})
            continue
        dismissed.append(result.model_dump(mode="json"))
        if not use_json():
            stdout_console.print(f"Dismissed: {_subject(result)}")
    if use_json():
        print_json({"dismissed": dismissed, "failed": failed})
    else:
        for failure in failed:
            print_error(
                "DISMISS_REFUSED", f"{failure['suggestion']}: {failure['reason']}"
            )
    if failed:
        raise typer.Exit(1)


@suggestions_app.command("undo")
@experimental
def undo_suggestions(
    refs: list[str] = typer.Argument(
        help="Suggestions: numbers from `ingest suggestions`, or IDs"
    ),
    workspace: str | None = typer.Option(
        None, "--workspace", "-w", help="Override workspace ID"
    ),
    json_output: bool = typer.Option(False, "--json", help="Force JSON output"),
) -> None:
    """Take back links that applied or accepted suggestions made.

    Only before anything is derived. Every account the link moved goes back to
    the peer it was on, with its stored records, and the suggestion is
    dismissed, so the organizer never links that pair again.
    """
    handle_cmd_flags(json_output=json_output, workspace=workspace)
    client, config = get_client()
    wid = config.workspace_id
    undone: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []
    for suggestion_id in _suggestion_ids(client, wid, refs):
        try:
            result = client.ingest_undo_suggestion(suggestion_id)
        except Exception as e:
            failed.append({"suggestion": suggestion_id, "reason": str(e)})
            continue
        undone.append(result.model_dump(mode="json"))
        if not use_json():
            moved = sum(u.moved_records for u in result.unlinked)
            stdout_console.print(
                f"Undone: {_subject(result.suggestion)} ({moved} stored records"
                + " moved back)"
            )
    if use_json():
        print_json({"undone": undone, "failed": failed})
    else:
        for failure in failed:
            print_error("UNDO_REFUSED", f"{failure['suggestion']}: {failure['reason']}")
    if failed:
        raise typer.Exit(1)


@app.command("decisions")
@experimental
def list_decisions(
    peer: str | None = typer.Option(
        None,
        "--peer",
        "-p",
        help="Only decisions about this peer: number from `ingest status`, peer"
        + " ID, or display name",
    ),
    record: str | None = typer.Option(
        None,
        "--record",
        help="Only decisions about the account that wrote this record (its"
        + " record_id from the import): why the record is on the peer it is",
    ),
    limit: int = typer.Option(20, "--limit", help="Decisions to list, newest first"),
    workspace: str | None = typer.Option(
        None, "--workspace", "-w", help="Override workspace ID"
    ),
    json_output: bool = typer.Option(False, "--json", help="Force JSON output"),
) -> None:
    """Who decided who is who, and why: the decision log, newest first.

    Every link the organizer applied, every suggestion you accepted, dismissed
    or undid, every suggestion a refresh promoted to high or dropped (an applied
    link is dropped, and taken back, when its two accounts start talking to
    each other), and every `honcho ingest link` and `unlink`, with the evidence
    as it was when decided.
    """
    handle_cmd_flags(json_output=json_output, workspace=workspace)
    client, config = get_client()
    wid = config.workspace_id
    peer_id = None
    if peer is not None:
        try:
            peers = _peers(client)
        except Exception as e:
            _ingest_error(e, wid)
        candidates = [(p.peer_id, p.display_name) for p in peers]
        known = {i for i, _ in candidates} | {
            (name or "").casefold() for _, name in candidates
        }
        # A peer merged away is no longer listed, but decisions still name
        # them: an ID that isn't listed is taken as it is.
        peer_id = (
            resolve(
                peer,
                kind="peers",
                base_url=str(client.base_url),
                credential=_credential(client),
                workspace_id=wid,
                candidates=candidates,
            )
            if peer.isdigit() or peer in known or peer.casefold() in known
            else peer
        )
    try:
        page = client.ingest_decisions(
            peer=peer_id, record_id=record, size=min(limit, 100)
        )
        found = _first(page, limit)
    except Exception as e:
        # The server's 404 names what is missing: the record, or the workspace.
        if record is not None and isinstance(e, NotFoundError) and "Record" in str(e):
            print_error(
                "RECORD_NOT_FOUND",
                f"Record '{record}' isn't in workspace '{wid}'. Use a record_id"
                + " the import returned.",
                {"record": record, "workspace": wid},
            )
            raise typer.Exit(1) from None
        _ingest_error(e, wid)
    if use_json():
        print_json([d.model_dump(mode="json") for d in found])
        return
    table = Table(
        title=f"Decisions ({len(found)})", show_header=True, header_style="bold"
    )
    table.add_column("when", style="dim")
    table.add_column("who")
    table.add_column("did")
    table.add_column("about", overflow="fold")
    table.add_column("why", overflow="fold")
    for d in found:
        about = " + ".join(_account_label(a) for a in d.accounts)
        if d.action in ("applied", "accepted", "linked") and d.merged:
            about += f" -> {d.peer_id}"
        elif d.action in ("undone", "unlinked", "dropped") and d.merged:
            about += f" -> back to {', '.join(d.merged)}"
        if d.moved_records:
            about += f" ({d.moved_records} records moved)"
        label = (
            d.action if d.stage is None else f"{d.action} ({d.stage}:{d.confidence})"
        )
        table.add_row(
            _ago(d.created_at),
            d.actor,
            label,
            about,
            "; ".join(e.detail for e in d.evidence),
        )
    stdout_console.print(table)
