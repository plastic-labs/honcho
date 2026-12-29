from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import Any, cast

from nanoid import generate as generate_nanoid
from sqlalchemy import SQLColumnExpression, func, literal, select, update
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import CursorResult
from sqlalchemy.ext.asyncio import AsyncSession

from src import exceptions, models, schemas
from src.cache.client import safe_cache_delete
from src.config import settings
from src.crud.collection import (
    invalidate_collection_cache,
    merge_collection_internal_metadata_value,
)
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
from src.crud.workspace import get_workspace
from src.utils.config_helpers import get_configuration
from src.utils.sanitization import strip_nul
from src.utils.types import PostCommit

logger = logging.getLogger(__name__)

# On the observer's `internal_metadata`, one object per observed peer. Must not end in
# `_peer_card`: keys that do are read as cards.
PEER_CARD_STATE_KEY = "peer_card_state"

# `trigger_reason` of the rebuild a deletion queues.
CARD_CLEARED_BY_DELETION = "deletion"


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
    # A deletion cleared the card and nothing has rebuilt it since.
    rebuild_pending: bool = False
    # The epoch the last rebuild started from. If a deletion has cleared the card since,
    # that rebuild no longer counts.
    rebuild_tried: str | None = None

    @property
    def rebuild_unstarted(self) -> bool:
        return self.rebuild_pending and self.rebuild_tried != self.epoch

    def as_metadata(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "user_entries": self.user_entries,
            "rebuild_pending": self.rebuild_pending,
            "rebuild_tried": self.rebuild_tried,
        }

    def without_dream_entries(self) -> list[str]:
        """What is left of the card once a deletion clears it."""
        return _entries_in(self.card or [], self.user_entries)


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
        rebuild_pending=bool(state.get("rebuild_pending")),
        rebuild_tried=state.get("rebuild_tried"),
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
) -> list[str] | None:
    """
    Get peer card from internal_metadata.

    The peer card is returned for the observer/observed relationship.

    Args:
        db: Database session
        workspace_name: Name of the workspace
        observed: Peer name of the peer described in the peer card
        observer: Peer name of the observer

    Returns:
        The peer's card text if present, otherwise None.

    Raises:
        ResourceNotFoundException: If the peer does not exist.
    """
    peer = await get_peer(db, workspace_name, observer)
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
    state = replace(stored, user_entries=user_entries)
    if user_written:
        kept = _entries_in(peer_card, stored.card or [])
        user_entries += [
            line for line in peer_card if line not in kept and line not in user_entries
        ]
        # The user's card is the card: a rebuild still queued must not replace it.
        state = PeerCardState(epoch=str(generate_nanoid()), user_entries=user_entries)

    written = await _write_card(
        db,
        workspace_name,
        observer=observer,
        observed=observed,
        card=peer_card,
        state=state if state != stored else None,
    )
    if not written:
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


async def _write_card(
    db: AsyncSession,
    workspace_name: str,
    *,
    observer: str,
    observed: str,
    card: list[str] | None = None,
    state: PeerCardState | None = None,
) -> bool:
    """Merge a card, its state, or both into the observer's row, server-side.

    None leaves that part as stored. Returns whether the observer exists.
    """
    metadata: SQLColumnExpression[Any] = models.Peer.internal_metadata
    if card is not None:
        label = construct_peer_card_label(observer=observer, observed=observed)
        metadata = metadata.op("||")(literal({label: card}, JSONB))
    if state is not None:
        # Merged per observed peer, so the states of the observer's other cards stay.
        states = func.coalesce(
            models.Peer.internal_metadata[PEER_CARD_STATE_KEY],
            func.jsonb_build_object(),
        ).op("||")(literal({observed: state.as_metadata()}, JSONB))
        metadata = metadata.op("||")(
            func.jsonb_build_object(PEER_CARD_STATE_KEY, states)
        )
    result = cast(
        CursorResult[Any],
        await db.execute(
            update(models.Peer)
            .where(models.Peer.workspace_name == workspace_name)
            .where(models.Peer.name == observer)
            .values(internal_metadata=metadata)
        ),
    )
    return result.rowcount > 0


async def _configuration(
    db: AsyncSession, workspace_name: str
) -> schemas.ResolvedConfiguration:
    return get_configuration(None, None, await get_workspace(db, workspace_name))


def _rebuilds_cards(configuration: schemas.ResolvedConfiguration) -> bool:
    return (
        settings.DREAM.ENABLED
        and configuration.dream.enabled
        and configuration.peer_card.create
    )


async def count_cards_to_clear(
    db: AsyncSession, workspace_name: str, pairs: Iterable[tuple[str, str]]
) -> int:
    """How many cards `clear_peer_cards` would take entries from."""
    if not (await _configuration(db, workspace_name)).peer_card.create:
        return 0
    count = 0
    for observer, observed in pairs:
        state = await get_peer_card_state(
            db, workspace_name, observer=observer, observed=observed
        )
        count += len(state.without_dream_entries()) < len(state.card or [])
    return count


async def clear_peer_cards(
    db: AsyncSession, workspace_name: str, pairs: Iterable[tuple[str, str]]
) -> PostCommit:
    """Clear the cards that may state something a deletion removed, and queue rebuilds.

    For the (observer, observed) pairs that lost a conclusion. Entries don't record what
    they rest on, so every entry goes but the user's own. Where card creation is off, the
    cards are the user's to manage and stay as they are.

    Dream notes go too: they are free text that later dreams read. Running dreams can
    write neither back.

    In the caller's transaction, after it has locked or deleted its conclusions and
    before it touches dream history. The caller erases the recorded cards with
    `erase_conclusion_history`, commits, then runs ``post_commit()`` on the result.
    """
    # Imported here: both import crud.
    from src.deriver.enqueue import insert_card_rebuilds
    from src.dreamer.working_memory import EPOCH_KEY, NOTES_KEY

    # The order every writer of several of these rows takes them in.
    ordered = sorted(pairs)
    if not ordered:
        return PostCommit()

    configuration = await _configuration(db, workspace_name)
    # Collections before peers, the order workspace deletion takes them in.
    for observer, observed in ordered:
        await merge_collection_internal_metadata_value(
            db,
            workspace_name,
            observer,
            observed,
            NOTES_KEY,
            {"entries": [], EPOCH_KEY: str(generate_nanoid())},
            commit=False,
        )
    rebuilds: list[tuple[str, str]] = []
    for observer, observed in ordered:
        stored = await get_peer_card_state(
            db, workspace_name, observer=observer, observed=observed, for_update=True
        )
        left = stored.card or []
        if configuration.peer_card.create:
            left = stored.without_dream_entries()
        cleared = len(left) < len(stored.card or [])
        # An earlier deletion's rebuild may have read what this one removes.
        rebuild = cleared or stored.rebuild_pending
        await _write_card(
            db,
            workspace_name,
            observer=observer,
            observed=observed,
            card=left if cleared else None,
            state=replace(
                stored, epoch=str(generate_nanoid()), rebuild_pending=rebuild
            ),
        )
        if rebuild and _rebuilds_cards(configuration):
            rebuilds.append((observer, observed))
    await insert_card_rebuilds(db, workspace_name, rebuilds)

    async def on_commit() -> None:
        for observer in {observer for observer, _ in ordered}:
            await safe_cache_delete(peer_cache_key(workspace_name, observer))
        for observer, observed in ordered:
            await invalidate_collection_cache(workspace_name, observer, observed)

    return PostCommit(on_commit)


async def start_card_rebuild(
    db: AsyncSession,
    workspace_name: str,
    guard: PeerCardGuard,
    *,
    observer: str,
    observed: str,
) -> bool:
    """Note that a rebuild runs from `guard`. Returns whether a cleared card awaits it.

    Not if the card was reset since `guard`: that rebuild couldn't write it, and
    `requeue_card_rebuild` queues another. The caller commits.
    """
    stored = await get_peer_card_state(
        db, workspace_name, observer=observer, observed=observed, for_update=True
    )
    if not stored.rebuild_pending or stored.epoch != guard.epoch:
        return False
    await _write_card(
        db,
        workspace_name,
        observer=observer,
        observed=observed,
        state=replace(stored, rebuild_tried=stored.epoch),
    )
    return True


async def requeue_card_rebuild(
    db: AsyncSession, workspace_name: str, *, observer: str, observed: str
) -> None:
    """Queue the rebuild a deletion couldn't, because one was queued or running.

    The queue holds one unprocessed dream per card and type, so this runs after a
    `card_refresh` is marked processed. It waits for a deletion that saw it unprocessed:
    that deletion locks the card's row before it reads the queue. A rebuild that started
    and failed is not queued again. The caller commits.
    """
    from src.deriver.enqueue import insert_card_rebuilds

    stored = await get_peer_card_state(
        db, workspace_name, observer=observer, observed=observed, for_update=True
    )
    if stored.rebuild_unstarted and _rebuilds_cards(
        await _configuration(db, workspace_name)
    ):
        await insert_card_rebuilds(db, workspace_name, [(observer, observed)])


async def finish_card_rebuild(
    db: AsyncSession,
    workspace_name: str,
    guard: PeerCardGuard,
    *,
    observer: str,
    observed: str,
) -> None:
    """Note that a cleared card was rebuilt, unless it was reset again since `guard`.

    The caller commits.
    """
    stored = await get_peer_card_state(
        db, workspace_name, observer=observer, observed=observed, for_update=True
    )
    if stored.rebuild_pending and stored.epoch == guard.epoch:
        await _write_card(
            db,
            workspace_name,
            observer=observer,
            observed=observed,
            state=replace(stored, rebuild_pending=False),
        )


def construct_peer_card_label(*, observer: str, observed: str) -> str:
    if observer == observed:
        return "peer_card"
    return f"{observed}_peer_card"
