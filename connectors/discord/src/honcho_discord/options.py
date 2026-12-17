"""Options shared by `honcho-discord` and `honcho ingest from discord`."""

import argparse
import datetime
from pathlib import Path

from honcho_discord.follow import snowflake_at


def add_read_options(parser: argparse.ArgumentParser) -> None:
    """What to read and with what token: --token-file, --guild, --channel(s)."""
    parser.add_argument(
        "--token-file", required=True, help="File holding the bot token"
    )
    parser.add_argument("--guild", required=True, help="Server (guild) ID")
    parser.add_argument("--channel", action="append", help="Channel ID; repeatable")
    parser.add_argument(
        "--channels-file", help="File of channel IDs, one per line; # comments"
    )


def add_limit_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--limit-per-container", type=int, help="At most this many records per channel"
    )


def add_since_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--since",
        help="Only messages sent since this date (YYYY-MM-DD, UTC). With --follow"
        + " it bounds a channel's first read; after that the saved position is used",
    )


def since_after(value: str | None) -> int:
    """`--since` as the message ID to read after: the first one made at it."""
    if value is None:
        return 0
    try:
        parsed = datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise SystemExit(f"--since {value!r} isn't a date (YYYY-MM-DD)") from None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=datetime.UTC)
    # Read after the ID just before it, so a message made at that instant counts.
    return max(0, snowflake_at(parsed) - 1)


def read_token(path: str) -> str:
    """The bot token: one line of printable ASCII, never echoed."""
    try:
        token = Path(path).expanduser().read_text(encoding="utf-8").strip()
    except OSError as error:
        raise SystemExit(f"Can't read {path}: {_reason(error)}") from None
    except UnicodeDecodeError:
        raise SystemExit(f"{path} should hold just the token, on one line") from None
    if not token:
        raise SystemExit(f"{path} is empty")
    if (
        not token.isascii()
        or not token.isprintable()
        or any(c.isspace() for c in token)
    ):
        raise SystemExit(f"{path} should hold just the token, on one line")
    return token


def channel_ids(args: argparse.Namespace) -> set[str] | None:
    """The channels asked for, or None to export every channel.

    A channels file that lists nothing is an error, not "everything".
    """
    if not args.channel and not args.channels_file:
        return None
    ids = set(args.channel or [])
    if args.channels_file:
        try:
            text = Path(args.channels_file).expanduser().read_text(encoding="utf-8")
        except OSError as error:
            raise SystemExit(
                f"Can't read {args.channels_file}: {_reason(error)}"
            ) from None
        except UnicodeDecodeError:
            raise SystemExit(f"{args.channels_file} isn't a text file") from None
        for line in text.splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                ids.add(line)
    if not ids:
        raise SystemExit(f"{args.channels_file} lists no channel IDs")
    return ids


def _reason(error: OSError) -> str:
    return error.strerror or type(error).__name__
