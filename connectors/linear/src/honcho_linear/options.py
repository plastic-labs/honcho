"""Options shared by `honcho-linear` and `honcho ingest from linear`."""

import argparse
import datetime
from pathlib import Path


def add_read_options(parser: argparse.ArgumentParser) -> None:
    """What to read and with what key: --key-file, --team, --all-teams."""
    parser.add_argument(
        "--key-file",
        required=True,
        help="File holding a Linear API key (lin_api_...) or OAuth token",
    )
    parser.add_argument(
        "--team",
        action="append",
        help="A team, by its key (ENG); repeatable. A private team is read only"
        + " when named here",
    )
    parser.add_argument(
        "--all-teams",
        action="store_true",
        help="Every public team in the workspace (not private ones, not retired ones)",
    )


def add_content_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--no-projects",
        action="store_true",
        help="Only issues: leave out the teams' projects, project updates and"
        + " documents",
    )
    parser.add_argument(
        "--keep-github-synced",
        action="store_true",
        help="Also export what Linear's GitHub integration synced in from GitHub"
        + " (skipped by default: the GitHub connector reads the originals, with"
        + " their real authors)",
    )


def add_since_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--since",
        help="Only issues updated since this date (YYYY-MM-DD), each one whole",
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
    """`--since` as an ISO 8601 UTC timestamp: 2026-11-01T00:00:00.000Z."""
    if value is None:
        return None
    try:
        parsed = datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise SystemExit(f"--since {value!r} isn't a date (YYYY-MM-DD)") from None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=datetime.UTC)
    moment = parsed.astimezone(datetime.UTC)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{moment.microsecond // 1000:03d}Z"


def _reason(error: OSError) -> str:
    return error.strerror or type(error).__name__
