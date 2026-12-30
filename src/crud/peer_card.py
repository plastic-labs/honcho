from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from itertools import groupby
from operator import itemgetter
from typing import Any, cast

from nanoid import generate as generate_nanoid
from sqlalchemy import (
    SQLColumnExpression,
    any_,
    func,
    literal,
    select,
    update,
)
from sqlalchemy import cast as sql_cast
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TEXT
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
from src.crud.ingest_fence import take_workspace_fence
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

# `trigger_reason` of the rebuilds `clear_peer_cards` queues.
CARD_CLEARED_BY_DELETION = "deletion"
CARD_CLEARED_BY_SCOPE_REMOVAL = "scope_removal"
# Only a deletion's rebuild is skipped once the card no longer needs one. A
# `scope_removal` row queued before the card state existed has no `rebuild_pending` to
# find, and it must still run: the removal is the reason the card should change.
AUTOMATIC_REBUILD_REASONS = (CARD_CLEARED_BY_DELETION,)

# Runs a cleared card gets before its rebuild is given up on. A later deletion starts
# the count again, and an ordinary dream can still fill the card.
MAX_REBUILD_ATTEMPTS = 3

# Seconds the queued rebuild is held back after the first and the second run failed.
# Spaced so that the attempts cover a short model outage, not three calls in a row.
REBUILD_RETRY_DELAYS = (60.0, 240.0)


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
    # `clear_peer_cards` made the last reset, rather than a card set through the API.
    reset_by_deletion: bool = False
    # The card lost dream entries, or a dream's write, and nothing has rebuilt it since.
    rebuild_pending: bool = False
    # Rebuilds started since the last reset.
    rebuild_attempts: int = 0
    # A dream has written the card since this state is kept.
    dream_written: bool = False
    # The API has set the card since this state is kept.
    user_written: bool = False

    @property
    def recorded(self) -> bool:
        """Whether anything was noted about who wrote the card.

        False for a card last written before this state was kept: its entries can't be
        told from the user's.
        """
        return self.dream_written or self.user_written

    def as_metadata(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "user_entries": self.user_entries,
            "reset_by_deletion": self.reset_by_deletion,
            "rebuild_pending": self.rebuild_pending,
            "rebuild_attempts": self.rebuild_attempts,
            "dream_written": self.dream_written,
            "user_written": self.user_written,
        }

    @classmethod
    def from_metadata(
        cls, card: list[str] | None, state: dict[str, Any] | None
    ) -> PeerCardState:
        state = state or {}
        return cls(
            card=card,
            epoch=state.get("epoch"),
            user_entries=state.get("user_entries") or [],
            reset_by_deletion=bool(state.get("reset_by_deletion")),
            rebuild_pending=bool(state.get("rebuild_pending")),
            rebuild_attempts=state.get("rebuild_attempts") or 0,
            dream_written=bool(state.get("dream_written")),
            user_written=bool(state.get("user_written")),
        )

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
    return PeerCardState.from_metadata(row[0], row[1])


async def _get_peer_card_states(
    db: AsyncSession,
    workspace_name: str,
    pairs: Iterable[tuple[str, str]],
    *,
    for_update: bool = False,
) -> dict[tuple[str, str], PeerCardState]:
    """`get_peer_card_state` for many (observer, observed) pairs, in one query.

    `for_update` locks the observers' rows in name order.
    """
    pairs = list(pairs)
    observers = sorted({observer for observer, _ in pairs})
    stmt = (
        select(models.Peer.name, models.Peer.internal_metadata)
        .where(models.Peer.workspace_name == workspace_name)
        # One array parameter: an IN list would hit Postgres's parameter limit.
        .where(models.Peer.name == any_(sql_cast(observers, ARRAY(TEXT))))
        .order_by(models.Peer.name.collate("C"))
    )
    if for_update:
        stmt = stmt.with_for_update(key_share=True)
    metadata: dict[str, dict[str, Any]] = {
        row.name: row.internal_metadata for row in await db.execute(stmt)
    }
    states: dict[tuple[str, str], PeerCardState] = {}
    for observer, observed in pairs:
        stored = metadata.get(observer) or {}
        all_states: dict[str, dict[str, Any]] = stored.get(PEER_CARD_STATE_KEY) or {}
        states[observer, observed] = PeerCardState.from_metadata(
            stored.get(construct_peer_card_label(observer=observer, observed=observed)),
            all_states.get(observed),
        )
    return states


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
    state = replace(stored, user_entries=user_entries, dream_written=True)
    if user_written:
        kept = _entries_in(peer_card, stored.card or [])
        if not stored.recorded and not _rebuilds_cards(
            await _configuration(db, workspace_name)
        ):
            # Nothing has recorded this card, and nothing rebuilds it, so a line
            # sent back with a new one can't be told from the user's: a delete
            # would take it for good. Every line sent counts as the user's.
            kept = []
        user_entries += [
            line for line in peer_card if line not in kept and line not in user_entries
        ]
        # The user's card is the card: a rebuild still queued must not replace it.
        state = PeerCardState(
            epoch=str(generate_nanoid()),
            user_entries=user_entries,
            user_written=True,
        )

    written = await _write_cards(
        db,
        workspace_name,
        observer,
        cards={observed: peer_card},
        states={observed: state} if state != stored else {},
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


async def _write_cards(
    db: AsyncSession,
    workspace_name: str,
    observer: str,
    *,
    cards: Mapping[str, list[str]] | None = None,
    states: Mapping[str, PeerCardState] | None = None,
) -> bool:
    """Merge cards and states, keyed by observed peer, into the observer's row.

    Merged server-side, so what isn't named stays. Returns whether the observer exists.
    """
    metadata: SQLColumnExpression[Any] = models.Peer.internal_metadata
    if cards:
        labelled = {
            construct_peer_card_label(observer=observer, observed=observed): card
            for observed, card in cards.items()
        }
        metadata = metadata.op("||")(literal(labelled, JSONB))
    if states:
        merged = func.coalesce(
            models.Peer.internal_metadata[PEER_CARD_STATE_KEY],
            func.jsonb_build_object(),
        ).op("||")(
            literal(
                {observed: state.as_metadata() for observed, state in states.items()},
                JSONB,
            )
        )
        metadata = metadata.op("||")(
            func.jsonb_build_object(PEER_CARD_STATE_KEY, merged)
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


def _leaves_alone(
    configuration: schemas.ResolvedConfiguration, state: PeerCardState
) -> bool:
    """Whether a delete leaves this card as it is.

    Where card creation is off, the cards are the user's. Where nothing rebuilds them,
    a card last written before its writers were recorded can't be told from the user's,
    and clearing it can't be undone.
    """
    if not configuration.peer_card.create:
        return True
    return not _rebuilds_cards(configuration) and not state.recorded


async def count_cards_to_clear(
    db: AsyncSession, workspace_name: str, pairs: Iterable[tuple[str, str]]
) -> int:
    """How many cards `clear_peer_cards` would take entries from."""
    configuration = await _configuration(db, workspace_name)
    if not configuration.peer_card.create:
        return 0
    states = await _get_peer_card_states(db, workspace_name, pairs)
    return sum(
        not _leaves_alone(configuration, state)
        and len(state.without_dream_entries()) < len(state.card or [])
        for state in states.values()
    )


async def clear_peer_cards(
    db: AsyncSession,
    workspace_name: str,
    pairs: Iterable[tuple[str, str]],
    *,
    trigger_reason: str = CARD_CLEARED_BY_DELETION,
) -> PostCommit:
    """Clear the cards that may state something that was removed, and queue rebuilds.

    For the (observer, observed) pairs that lost a conclusion. Entries don't record what
    they rest on, so every entry goes but the user's own. Where card creation is off, the
    cards are the user's to manage and stay as they are. So does a card last written
    before its writers were recorded, where dreams are off: it can't be told from the
    user's, and nothing would rebuild it.

    Dream notes go too: they are free text that later dreams read. Running dreams can
    write neither back.

    In the caller's transaction, which has taken the workspace fence, then locked or
    deleted its conclusions, and has yet to touch dream history. A deletion then erases
    the recorded cards with `erase_conclusion_history`. The caller commits, then runs
    ``post_commit()`` on the result.
    """
    # Imported here: both import crud.
    from src.deriver.enqueue import insert_card_rebuilds
    from src.dreamer.working_memory import NOTES_KEY, cleared_notes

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
            cleared_notes(),
            commit=False,
        )
    stored = await _get_peer_card_states(db, workspace_name, ordered, for_update=True)
    rebuilds: list[tuple[str, str]] = []
    # One write per observer: each rewrites the row with every card on it.
    for observer, of_observer in groupby(ordered, key=itemgetter(0)):
        cards: dict[str, list[str]] = {}
        states: dict[str, PeerCardState] = {}
        for pair in of_observer:
            observed = pair[1]
            state = stored[pair]
            if configuration.peer_card.create:
                if _leaves_alone(configuration, state):
                    continue
                left = state.without_dream_entries()
                if len(left) < len(state.card or []):
                    cards[observed] = left
            states[observed] = replace(
                state,
                epoch=str(generate_nanoid()),
                reset_by_deletion=True,
                # An earlier deletion's rebuild may have read what this one removes.
                rebuild_pending=observed in cards or state.rebuild_pending,
                rebuild_attempts=0,
            )
            if states[observed].rebuild_pending:
                rebuilds.append(pair)
        if states:
            await _write_cards(db, workspace_name, observer, cards=cards, states=states)
    if _rebuilds_cards(configuration):
        await insert_card_rebuilds(
            db, workspace_name, rebuilds, trigger_reason=trigger_reason
        )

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
    """Count a rebuild from `guard`. Returns whether a cleared card awaits it.

    Not if the card was reset since `guard`: that rebuild couldn't write it, and
    `requeue_card_rebuild` queues another. The caller commits.
    """
    stored = await get_peer_card_state(
        db, workspace_name, observer=observer, observed=observed, for_update=True
    )
    if not stored.rebuild_pending or stored.epoch != guard.epoch:
        return False
    started = replace(stored, rebuild_attempts=stored.rebuild_attempts + 1)
    await _write_cards(db, workspace_name, observer, states={observed: started})
    return True


async def requeue_card_rebuild(
    db: AsyncSession, workspace_name: str, *, observer: str, observed: str
) -> float:
    """Queue the rebuild a card still needs once a `card_refresh` has ended.

    Either that run failed, or a deletion landed while it was queued or running: the
    queue holds one unprocessed dream per card and type, so the deletion couldn't queue
    its own. Call it after the item is marked processed. It waits for a deletion that
    saw the item unprocessed: that deletion locks the card's row before it reads the
    queue. The caller commits.

    Returns how many seconds the caller, which holds the work unit's claim, should keep
    the queued run from starting: 0 unless it follows a failed one.
    """
    from src.deriver.enqueue import insert_card_rebuilds

    # Before the row lock: workspace deletion deletes queue rows before peers, so an
    # insert that waits on one of its queue rows must not hold a peer.
    await take_workspace_fence(db, workspace_name, mode="shared")
    stored = await get_peer_card_state(
        db, workspace_name, observer=observer, observed=observed, for_update=True
    )
    if (
        stored.rebuild_pending
        and stored.rebuild_attempts < MAX_REBUILD_ATTEMPTS
        and _rebuilds_cards(await _configuration(db, workspace_name))
    ):
        await insert_card_rebuilds(db, workspace_name, [(observer, observed)])
        if stored.rebuild_attempts:
            return REBUILD_RETRY_DELAYS[stored.rebuild_attempts - 1]
    return 0.0


async def rebuild_refused_card(
    db: AsyncSession, workspace_name: str, *, observer: str, observed: str
) -> None:
    """Queue a rebuild after a dream's write was refused with `PeerCardResetError`.

    What the dream learned is lost with the write, and a deletion that took nothing off
    the card queued no rebuild. Not after a card set through the API: that card stands.
    Call it in a new transaction. The caller commits.
    """
    from src.deriver.enqueue import insert_card_rebuilds

    # Before the row lock, as in `requeue_card_rebuild`.
    await take_workspace_fence(db, workspace_name, mode="shared")
    stored = await get_peer_card_state(
        db, workspace_name, observer=observer, observed=observed, for_update=True
    )
    if (
        stored.reset_by_deletion
        and not stored.rebuild_pending
        and _rebuilds_cards(await _configuration(db, workspace_name))
    ):
        pending = replace(stored, rebuild_pending=True)
        await _write_cards(db, workspace_name, observer, states={observed: pending})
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
        finished = replace(stored, rebuild_pending=False)
        await _write_cards(db, workspace_name, observer, states={observed: finished})


def construct_peer_card_label(*, observer: str, observed: str) -> str:
    if observer == observed:
        return "peer_card"
    return f"{observed}_peer_card"
