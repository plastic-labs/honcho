from __future__ import annotations

import logging
from typing import Any, cast

from sqlalchemy import select, update
from sqlalchemy.engine import CursorResult
from sqlalchemy.ext.asyncio import AsyncSession

from src import exceptions, models, schemas
from src.crud.dream_history import (
    DreamHistoryTarget,
    erase_peer_card_history,
    record_peer_card,
)
from src.crud.peer import (
    get_or_create_peers,
    get_peer,
    reject_scope_observed,
)
from src.utils.sanitization import strip_nul
from src.utils.types import PostCommit

logger = logging.getLogger(__name__)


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
    return peer_card_from_peer(peer, observed=observed)


def peer_card_from_peer(
    observer_peer: models.Peer, *, observed: str
) -> list[str] | None:
    """
    Read a peer card from an observer peer row that is already loaded.

    Args:
        observer_peer: The observer's peer row
        observed: Peer name of the peer described in the peer card

    Returns:
        The peer's card text if present, otherwise None.
    """
    return cast(
        list[str] | None,
        observer_peer.internal_metadata.get(
            construct_peer_card_label(observer=observer_peer.name, observed=observed)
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
    erase_history: bool = False,
) -> PostCommit:
    """
    Set peer card for a peer, in the caller's transaction.

    If observer_name is provided, the peer card is set for the observer/observed relationship.
    Does not commit: the caller commits, then runs ``post_commit()`` on the
    result.

    Args:
        db: Database session
        workspace_name: Name of the workspace
        peer_card: List of strings to set as the peer card
        observed: Peer name of the peer described in the peer card
        observer: Peer name of the observer
        history: When set, record the card before and after to this dream run
            in the same transaction
        erase_history: Delete the cards dreams recorded for this
            representation, in the same transaction. Set for a card the user
            writes, so text they replaced does not stay readable in history.

    Returns:
        The cache work to run after the caller commits.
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
    if history is not None:
        # Locked so a concurrent write can't land between this read and the
        # update, which would make `before` wrong.
        before = await db.scalar(
            select(models.Peer.internal_metadata[label])
            .where(models.Peer.workspace_name == workspace_name)
            .where(models.Peer.name == observer)
            .with_for_update()
        )
        await record_peer_card(
            db,
            history,
            workspace_name,
            before=cast(list[str] | None, before),
            after=peer_card,
        )

    stmt = (
        update(models.Peer)
        .where(models.Peer.workspace_name == workspace_name)
        .where(models.Peer.name == observer)
        .values(
            internal_metadata=models.Peer.internal_metadata.op("||")({label: peer_card})
        )
    )
    result = cast(CursorResult[Any], await db.execute(stmt))
    if result.rowcount == 0:
        raise exceptions.ResourceNotFoundException(
            f"Peer {observer} not found in workspace {workspace_name}"
        )
    if erase_history:
        await erase_peer_card_history(
            db, workspace_name, observer=observer, observed=observed
        )

    async def on_commit() -> None:
        await peers_result.post_commit()

    return PostCommit(on_commit)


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
    write can land in between.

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
