"""Options shared by `honcho-slack` and `honcho ingest from slack`."""

import argparse
from pathlib import Path


def add_read_options(parser: argparse.ArgumentParser) -> None:
    """What to read and with what token: --token-file, --channel(s)."""
    parser.add_argument(
        "--token-file",
        required=True,
        help="File holding the app's bot token (xoxb-...)",
    )
    parser.add_argument(
        "--channel",
        action="append",
        help="Channel ID; repeatable. A private channel is read only when named"
        + " here. Default: every public channel the app is in",
    )
    parser.add_argument(
        "--channels-file", help="File of channel IDs, one per line; # comments"
    )


def add_limit_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--limit-per-container",
        type=int,
        help="At most this many records per channel, oldest first",
    )


def read_token(path: str) -> str:
    """A token: one line of printable ASCII, never echoed."""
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
    """The channels asked for, or None for every public channel the app is in.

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
