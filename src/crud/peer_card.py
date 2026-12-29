from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, cast

from nanoid import generate as generate_nanoid
from sqlalchemy import ColumnElement, func, literal, select, update
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import CursorResult
from sqlalchemy.ext.asyncio import AsyncSession

from src import exceptions, models, schemas
from src.cache.client import safe_cache_delete
from src.crud.dream_history import (
    DreamHistoryTarget,
    erase_peer_card_history,
    record_peer_card,
)
from src.crud.peer import (
    get_or_create_peers,
    get_peer,
    peer_cache_key,
    reject_scope_observed,
)
from src.utils.sanitization import strip_nul
from src.utils.types import PostCommit

logger = logging.getLogger(__name__)

# On the observer's `internal_metadata`, one object per observed peer. Must not end in
# `_peer_card`: keys that do are read as cards.
PEER_CARD_STATE_KEY = "peer_card_state"


@dataclass(frozen=True, slots=True)
class PeerCardGuard:
    """What a dream saw of a card when it started. It may write only while this holds.

    Its prompt keeps what it read then, so once the card has been reset, by a deletion
    or by a card set through the API, writing would bring the old text back.
    """

    # The epoch the card had; None if it was never reset.
    epoch: str | None


class PeerCardResetError(Exception):
    """The card was reset after the dream writing it started. Nothing was written."""


@dataclass(frozen=True, slots=True)
class PeerCardState:
    """A card as its row holds it, with who wrote what."""

    card: list[str] | None = None
    # Changes whenever the card is reset; see `PeerCardGuard`.
    epoch: str | None = None
    # Entries on the card that came from the API rather than a dream.
    user_entries: list[str] = field(default_factory=list)


def peer_card_entry_key(line: str) -> str:
    """Case- and whitespace-insensitive identity of a peer card entry."""
    return " ".join(line.lower().split())


def _entries_in(entries: list[str], others: list[str]) -> list[str]:
    """The entries that are also among `others`."""
    keys = {peer_card_entry_key(line) for line in others}
    return [line for line in entries if peer_card_entry_key(line) in keys]


async def get_peer_card_state(
    db: AsyncSession,
    workspace_name: str,
    *,
    observer: str,
    observed: str,
    for_update: bool = False,
) -> PeerCardState:
    """Read a card and its state from the row, never the peer cache.

    `for_update` locks the row until the transaction ends. A missing observer reads as
    a card that was never written.
    """
    label = construct_peer_card_label(observer=observer, observed=observed)
    stmt = (
        select(
            models.Peer.internal_metadata[label],
            models.Peer.internal_metadata[PEER_CARD_STATE_KEY][observed],
        )
        .where(models.Peer.workspace_name == workspace_name)
        .where(models.Peer.name == observer)
    )
    if for_update:
        # What the UPDATE itself takes, so foreign-key checks on the peer don't wait.
        stmt = stmt.with_for_update(key_share=True)
    row = (await db.execute(stmt)).one_or_none()
    if row is None:
        return PeerCardState()
    card, state = cast(tuple[list[str] | None, dict[str, Any] | None], tuple(row))
    state = state or {}
    return PeerCardState(
        card=card,
        epoch=state.get("epoch"),
        user_entries=state.get("user_entries") or [],
    )


async def get_peer_card_guard(
    db: AsyncSession, workspace_name: str, *, observer: str, observed: str
) -> PeerCardGuard:
    """The guard for a dream about to start. Take it before reading anything else."""
    state = await get_peer_card_state(
        db, workspace_name, observer=observer, observed=observed
    )
    return PeerCardGuard(epoch=state.epoch)


async def get_peer_card(
    db: AsyncSession,
    workspace_name: str,
    *,
    observer: str,
    observed: str,
    use_cache: bool = True,
) -> list[str] | None:
    """
    Get peer card from internal_metadata.

    The peer card is returned for the observer/observed relationship.

    Args:
        db: Database session
        workspace_name: Name of the workspace
        observed: Peer name of the peer described in the peer card
        observer: Peer name of the observer
        use_cache: Read through the peer cache. A dream reads the row instead: a
            cached card older than its `PeerCardGuard` would pass the guard

    Returns:
        The peer's card text if present, otherwise None.

    Raises:
        ResourceNotFoundException: If the peer does not exist.
    """
    peer = await get_peer(db, workspace_name, observer)
    if not use_cache:
        state = await get_peer_card_state(
            db, workspace_name, observer=observer, observed=observed
        )
        return state.card
    return cast(
        list[str] | None,
        peer.internal_metadata.get(
            construct_peer_card_label(observer=observer, observed=observed)
        ),
    )


async def set_peer_card(
    db: AsyncSession,
    workspace_name: str,
    peer_card: list[str],
    *,
    observer: str,
    observed: str,
    history: DreamHistoryTarget | None = None,
    guard: PeerCardGuard | None = None,
    user_written: bool = False,
) -> PostCommit:
    """
    Set peer card for a peer, in the caller's transaction.

    If observer_name is provided, the peer card is set for the observer/observed relationship.
    Does not commit: the caller commits, then runs ``post_commit()`` on the
    result to invalidate the peer cache.

    Args:
        db: Database session
        workspace_name: Name of the workspace
        peer_card: List of strings to set as the peer card
        observed: Peer name of the peer described in the peer card
        observer: Peer name of the observer
        history: When set, record the card before and after to this dream run
            in the same transaction
        guard: Set for a dream's write: refuse it if the card was reset since the
            dream started
        user_written: The card came through the API. Its new entries are recorded as
            the user's, running dreams can no longer write the card, and the cards
            dreams recorded for this representation are deleted, so text the user
            replaced does not stay readable in history

    Returns:
        The cache work to run after the caller commits.

    Raises:
        PeerCardResetError: If `guard` no longer holds
    """
    # A scope may be the card's *observer* — the Dreamer writes (scope, observed)
    # cards — but never its subject. Authoritative here rather than only in the
    # route, so the Dreamer and agent-tool paths are covered too, and in the same
    # transaction as the JSONB write below.
    #
    # A *missing* reserved name is refused as well: only the observer is resolved
    # below, so a card keyed on `scope.future` would otherwise persist while that
    # peer does not exist and retroactively describe the scope once created.
    await reject_scope_observed(
        db,
        workspace_name,
        [observed],
        action="No peer card is ever formed about a scope.",
    )

    # jsonb rejects NUL in strings. Only the bytes are removed; what counts as a
    # valid entry is the caller's call (the API may set `[]` or free-form lines).
    peer_card = strip_nul(peer_card)

    # Ensure the peer exists (get-or-create)
    peers_result = await get_or_create_peers(
        db, workspace_name, [schemas.PeerSpec(name=observer)]
    )

    label = construct_peer_card_label(observer=observer, observed=observed)
    # Locked so no write or reset can land between this read and the update.
    stored = await get_peer_card_state(
        db, workspace_name, observer=observer, observed=observed, for_update=True
    )
    if guard is not None and guard.epoch != stored.epoch:
        raise PeerCardResetError(
            f"The peer card of {observed} by {observer} was reset during the dream"
        )
    if history is not None:
        await record_peer_card(
            db, history, workspace_name, before=stored.card, after=peer_card
        )

    # An entry leaves `user_entries` when it leaves the card. One already on the card
    # stays whoever's it was: a user who reads the card, removes a line and sends the
    # rest back did not write the rest.
    user_entries = _entries_in(peer_card, stored.user_entries)
    epoch = stored.epoch
    if user_written:
        epoch = str(generate_nanoid())
        kept = _entries_in(peer_card, stored.card or [])
        user_entries += [
            line for line in peer_card if line not in kept and line not in user_entries
        ]

    patch: dict[str, Any] = {label: peer_card}
    if epoch != stored.epoch or user_entries != stored.user_entries:
        patch[PEER_CARD_STATE_KEY] = {
            observed: {"epoch": epoch, "user_entries": user_entries}
        }
    stmt = (
        update(models.Peer)
        .where(models.Peer.workspace_name == workspace_name)
        .where(models.Peer.name == observer)
        .values(internal_metadata=_merged_metadata(patch))
    )
    result = cast(CursorResult[Any], await db.execute(stmt))
    if result.rowcount == 0:
        raise exceptions.ResourceNotFoundException(
            f"Peer {observer} not found in workspace {workspace_name}"
        )
    if user_written:
        await erase_peer_card_history(
            db, workspace_name, observer=observer, observed=observed
        )

    async def on_commit() -> None:
        await peers_result.post_commit()
        # Invalidate cache - read-through pattern
        await safe_cache_delete(peer_cache_key(workspace_name, observer))

    return PostCommit(on_commit)


def _merged_metadata(patch: dict[str, Any]) -> ColumnElement[Any]:
    """The peer's `internal_metadata` with `patch` merged in, server-side.

    Card states merge per observed peer, so the other cards' states are kept.
    """
    metadata = models.Peer.internal_metadata
    states = patch.get(PEER_CARD_STATE_KEY)
    if states is None:
        return metadata.op("||")(patch)
    cards = {key: value for key, value in patch.items() if key != PEER_CARD_STATE_KEY}
    stored_states = func.coalesce(
        metadata[PEER_CARD_STATE_KEY], func.jsonb_build_object()
    )
    return metadata.op("||")(literal(cards, JSONB)).op("||")(
        func.jsonb_build_object(
            PEER_CARD_STATE_KEY, stored_states.op("||")(literal(states, JSONB))
        )
    )


async def get_peer_card_for_update(
    db: AsyncSession,
    workspace_name: str,
    *,
    observer: str,
    observed: str,
) -> list[str] | None:
    """
    Read a peer card from the database and lock the observer's row.

    For a read-modify-write of the card: the caller computes the new card and
    writes it with ``set_peer_card`` in the same transaction, so no concurrent
    write can land in between. Reads the row, not the peer cache.

    Args:
        db: Database session (a write session; the lock is held until commit)
        workspace_name: Name of the workspace
        observer: Peer name of the observer
        observed: Peer name of the peer described in the peer card

    Returns:
        The card, or None when there is none or the observer does not exist yet.
    """
    label = construct_peer_card_label(observer=observer, observed=observed)
    card = await db.scalar(
        select(models.Peer.internal_metadata[label])
        .where(models.Peer.workspace_name == workspace_name)
        .where(models.Peer.name == observer)
        .with_for_update()
    )
    return cast(list[str] | None, card)


def construct_peer_card_label(*, observer: str, observed: str) -> str:
    if observer == observed:
        return "peer_card"
    return f"{observed}_peer_card"
