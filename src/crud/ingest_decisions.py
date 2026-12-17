"""The decision log of an auto workspace: who decided who is who, and why.

Every write here runs inside the transaction that made the decision, so a
decision and its log row commit together or not at all. Rows are only ever
inserted; reading them is `decisions_query`.
"""

from collections.abc import Mapping, Sequence
from typing import Any, Literal

from sqlalchemy import Select, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from src import models, schemas
from src.exceptions import ResourceNotFoundException

Action = Literal[
    "applied",
    "accepted",
    "dismissed",
    "undone",
    "linked",
    "unlinked",
    "promoted",
    "dropped",
    "released",
    "discarded",
]
Actor = Literal["organizer", "person"]

# The subject prefix of an explicit peer's account: it has no binding, so
# suggestions and decisions name it by the peer.
EXPLICIT = "peer:"


async def log_decision(
    db: AsyncSession,
    workspace_name: str,
    *,
    action: Action,
    actor: Actor,
    kind: str = "same_person",
    suggestion: models.IngestSuggestion | None = None,
    peer_name: str | None = None,
    merged: Sequence[str] = (),
    accounts: list[dict[str, Any]] | None = None,
    peers: Mapping[str, str] | None = None,
    moved_records: int = 0,
    moved_bindings: Sequence[dict[str, Any]] = (),
) -> None:
    """Log one decision. A suggestion's accounts, evidence and cost are copied.

    `accounts` is for a decision without a suggestion (a direct link or
    unlink): the accounts it was about, shaped as a suggestion's are. `peers`
    maps a suggestion's account subjects to the person each mapped to before
    the decision, stamped on each account as `peer_id`. `moved_bindings` is,
    for a link, every binding it moved, as `link_peers_logged` reports them.
    """
    if suggestion is not None:
        accounts = [
            {**a, "peer_id": (peers or {}).get(a["subject"])}
            for a in suggestion.accounts
        ]
    db.add(
        models.IngestDecision(
            workspace_name=workspace_name,
            suggestion_id=suggestion.id if suggestion is not None else None,
            kind=suggestion.kind if suggestion is not None else kind,
            action=action,
            actor=actor,
            peer_name=peer_name,
            merged=list(merged),
            accounts=list(accounts or []),
            confidence=suggestion.confidence if suggestion is not None else None,
            score=suggestion.score if suggestion is not None else None,
            stage=suggestion.stage if suggestion is not None else None,
            evidence=list(suggestion.evidence) if suggestion is not None else [],
            organizer_tokens=suggestion.organizer_tokens
            if suggestion is not None
            else 0,
            moved_records=moved_records,
            moved_bindings=list(moved_bindings),
        )
    )
    await db.flush()


def decisions_query(
    workspace_name: str,
    *,
    peer_name: str | None = None,
    account: str | None = None,
) -> Select[tuple[models.IngestDecision]]:
    """The workspace's decisions, newest first; with `peer_name`, those about that
    person; with `account` (a peer binding's ID), those about that account.

    A decision is about a person when it kept them, merged them, or names one
    of their accounts as it was when decided. It is about an account when it
    names the account, or (a link) moved it.
    """
    table = models.IngestDecision
    query = select(table).where(
        table.tenant_id == models.scoped_tenant_id(),
        table.workspace_name == workspace_name,
    )
    if account is not None:
        query = query.where(
            or_(
                table.accounts.contains([{"subject": account}]),
                table.moved_bindings.contains([{"subject": account}]),
            )
        )
    if peer_name is not None:
        query = query.where(
            or_(
                table.peer_name == peer_name,
                table.merged.contains([peer_name]),
                table.accounts.contains([{"peer_id": peer_name}]),
            )
        )
    return query.order_by(table.created_at.desc(), table.id.desc())


async def record_account(db: AsyncSession, workspace_name: str, record_id: str) -> str:
    """The account that wrote a stored record, as `decisions_query` matches it:
    its peer binding's ID, or for a record sent with an explicit peer_id (which
    has no binding) `EXPLICIT` and the peer's name, as the organizer names it.
    A record with neither gives "", which no decision names.

    Raises:
        ResourceNotFoundException: no such record in the workspace.
    """
    tenant_id = models.scoped_tenant_id()
    record, message = models.IngestRecord, models.Message
    found = (
        await db.execute(
            select(record.author_binding_id, record.message_public_id).where(
                record.tenant_id == tenant_id,
                record.workspace_name == workspace_name,
                record.id == record_id,
            )
        )
    ).one_or_none()
    if found is None:
        raise ResourceNotFoundException(f"Record {record_id} not found")
    author, message_id = found
    if author is not None:
        return author
    if message_id is None:
        return ""
    peer_name = await db.scalar(
        select(message.peer_name).where(
            message.tenant_id == tenant_id,
            message.workspace_name == workspace_name,
            message.public_id == message_id,
        )
    )
    return EXPLICIT + peer_name if peer_name else ""


def to_schema(row: models.IngestDecision) -> schemas.IngestDecision:
    """A logged decision as the API shows it."""
    return schemas.IngestDecision(
        id=row.id,
        suggestion_id=row.suggestion_id,
        kind=schemas.ingest_kind_for_api(row.kind),  # pyright: ignore[reportArgumentType]
        action=row.action,  # pyright: ignore[reportArgumentType]
        actor=row.actor,  # pyright: ignore[reportArgumentType]
        peer_id=row.peer_name,
        merged=list(row.merged),
        accounts=[
            schemas.IngestSuggestionAccount(
                source=a.get("source") or "",
                source_instance=a.get("source_instance") or "",
                id=a.get("id"),
                display_name=a.get("display_name"),
                handle=a.get("handle"),
                peer_id=a.get("peer_id"),
                records=a.get("records", 0),
            )
            for a in row.accounts
        ],
        confidence=row.confidence,  # pyright: ignore[reportArgumentType]
        score=row.score,
        stage=row.stage,  # pyright: ignore[reportArgumentType]
        evidence=[schemas.IngestSuggestionEvidence(**e) for e in row.evidence],
        organizer_tokens=row.organizer_tokens,
        moved_records=row.moved_records,
        created_at=row.created_at,
    )


__all__ = [
    "EXPLICIT",
    "Action",
    "Actor",
    "decisions_query",
    "log_decision",
    "record_account",
    "to_schema",
]
