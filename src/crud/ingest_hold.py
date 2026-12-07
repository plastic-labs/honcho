"""Holding records from new accounts for review after an auto workspace's dry run.

After the dry run, an account first seen is held (`ingest_peer_bindings.held_at`)
while the workspace's policy is on: its records are stored on the ingest side
only (`derivation = 'held'`, the message in `held_message`), with no message,
no session membership and no embedding, so nothing reads them until the account
is linked into a person, released, or discarded. Experimental.
"""

import datetime
from typing import Any, cast

from src.config import settings


def _organizer(configuration: dict[str, Any] | None) -> dict[str, object]:
    organizer = (configuration or {}).get("organizer")
    return cast(dict[str, object], organizer) if isinstance(organizer, dict) else {}


def holds_new_accounts(configuration: dict[str, Any] | None) -> bool:
    """The workspace's `organizer.hold_new_accounts` if set, else the server's
    `ORGANIZER_HOLD_NEW_ACCOUNTS`."""
    value = _organizer(configuration).get("hold_new_accounts")
    return value if isinstance(value, bool) else settings.ORGANIZER.HOLD_NEW_ACCOUNTS


def hold_window(configuration: dict[str, Any] | None) -> datetime.timedelta:
    """How long a held account no suggestion names waits before it's released:
    the workspace's `organizer.hold_minutes` if set, else the server's
    `ORGANIZER_HOLD_MINUTES`."""
    value = _organizer(configuration).get("hold_minutes")
    minutes = (
        value
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0
        else settings.ORGANIZER.HOLD_MINUTES
    )
    return datetime.timedelta(minutes=minutes)


__all__ = ["hold_window", "holds_new_accounts"]
