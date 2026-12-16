"""Options shared by `honcho-granola` and `honcho ingest from granola`."""

import argparse
import datetime
import re
from pathlib import Path

DEFAULT_INSTANCE = "default"
_INSTANCE = re.compile(r"[A-Za-z0-9_-]{1,128}")


def add_read_options(parser: argparse.ArgumentParser) -> None:
    """What to read and with what key: --key-file, --instance."""
    parser.add_argument(
        "--key-file",
        required=True,
        help="File holding a Granola API key (grn_...): a workspace key, or a"
        + " personal key with only the Public notes scope",
    )
    parser.add_argument(
        "--instance",
        default=DEFAULT_INSTANCE,
        help="A name for the Granola workspace the key reads (letters, digits, -"
        + " and _): records and the follow position are kept under it."
        + f" Default: {DEFAULT_INSTANCE}",
    )


def add_content_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--transcripts",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Read each note's transcript too: one record per speaker turn, after"
        + " the note's summary (default). --no-transcripts reads summaries only",
    )
    parser.add_argument(
        "--folder",
        action="append",
        default=[],
        metavar="NAME",
        help="Only notes in this Granola folder (case ignored), repeatable. Notes"
        + " in no named folder aren't read further, transcripts included",
    )
    parser.add_argument(
        "--shared-account",
        action="append",
        default=[],
        metavar="EMAIL",
        help="A room or shared account's email, repeatable. Its microphone hears"
        + " the whole room, so on its notes those transcript lines aren't"
        + " credited to it but to the meeting's room",
    )


def add_since_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--since",
        help="Only notes updated since this date (YYYY-MM-DD) or time (ISO 8601)",
    )


def read_key(path: str) -> str:
    """The key: one line of printable ASCII, never echoed."""
    try:
        key = Path(path).expanduser().read_text(encoding="utf-8").strip()
    except OSError as error:
        raise SystemExit(f"Can't read {path}: {_reason(error)}") from None
    except UnicodeDecodeError:
        raise SystemExit(f"{path} should hold just the key, on one line") from None
    if not key:
        raise SystemExit(f"{path} is empty")
    if not key.isascii() or not key.isprintable() or any(c.isspace() for c in key):
        raise SystemExit(f"{path} should hold just the key, on one line")
    return key


def parse_since(value: str | None) -> str | None:
    """`--since` as an ISO 8601 UTC time to the second: 2026-11-01T00:00:00Z."""
    if value is None:
        return None
    try:
        parsed = datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise SystemExit(f"--since {value!r} isn't a date (YYYY-MM-DD)") from None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=datetime.UTC)
    return stamp(parsed)


def stamp(moment: datetime.datetime) -> str:
    """A time as Granola's `updated_after` takes it: UTC, to the second."""
    return moment.astimezone(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_instance(value: str) -> str:
    """`--instance`: a name ingest accepts as a source instance."""
    if not _INSTANCE.fullmatch(value):
        raise SystemExit(
            f"--instance {value!r} should be letters, digits, - and _ (at most 128)"
        )
    return value


def _reason(error: OSError) -> str:
    return error.strerror or type(error).__name__
