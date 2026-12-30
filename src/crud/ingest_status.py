"""What an import produced: its records, the peers and sessions they map to.

Read by `GET /v3/workspaces/{workspace_id}/ingest/status`, `/ingest/peers` and
`/ingest/sessions`, so a user can review an import before deriving it.

Peers and sessions come from the records themselves: a peer is the author of
an ingested record or an account an ingest binding maps to them, and a session
holds ingested records. Bindings add the source accounts and names, and only
bindings ingest trusts count (it created the target for that binding, or a
peer confirmed it), the same rule ingest follows when it reuses one.

"Modeled" mirrors what the deriver does with the settings it reads when records
are released: a peer's `observe_me`, and a session's reasoning setting as
`utils.config_helpers.get_configuration` resolves it (the session's, else the
workspace's, else the server default). A session-level `observe_me` for one
member, or a record's own configuration, still overrides them for that member
or record.

Every statement filters each table on `tenant_id` itself: several tables are
named only in joins and aggregates, where the ORM tenant hook doesn't reach.
"""

import datetime
from collections.abc import Iterable
from typing import Any

from sqlalchemy import Select, and_, case, func, literal, null, select, true
from sqlalchemy.dialects.postgresql import JSONB, aggregate_order_by
from sqlalchemy.ext.asyncio import AsyncSession

from src import models, schemas
from src.config import settings
from src.crud.ingest_dry_run import read_dry_run, workspace_sources
from src.crud.ingest_suggestions import refreshing_clause, suggestion_counts
from src.crud.ingest_sync import list_sync_states
from src.exceptions import (
    ConflictException,
    DisabledException,
    ResourceNotFoundException,
)
from src.utils.config_helpers import get_configuration
from src.utils.queue_payload import create_organize_payload
from src.utils.work_unit import construct_work_unit_key


def require_auto_workspaces_enabled() -> None:
    """Refuse (405) while auto workspaces, and with them ingest, are off."""
    if not settings.EXPERIMENTAL.is_on("auto_workspaces"):
        raise DisabledException(
            "Ingest needs auto workspaces, which are off on this server. They're"
            + " experimental: a self-hosted server turns them on with"
            + " EXPERIMENTAL_AUTO_WORKSPACES_ENABLED=true."
        )


async def require_auto_workspace(
    db: AsyncSession, workspace_name: str
) -> models.Workspace:
    """The workspace; refuse one that doesn't exist (404) or isn't auto (409).

    With auto workspaces off on this server, every workspace is refused (405).
    """
    require_auto_workspaces_enabled()
    workspace = await db.scalar(
        select(models.Workspace).where(
            models.Workspace.tenant_id == models.scoped_tenant_id(),
            models.Workspace.name == workspace_name,
        )
    )
    if workspace is None:
        raise ResourceNotFoundException(f"Workspace {workspace_name} not found")
    if workspace.auto_enabled_at is None:
        raise ConflictException(
            f"Workspace {workspace_name} isn't an auto workspace. Ingest writes"
            + " only to auto workspaces: create one with auto: true."
        )
    return workspace


def _in_active_session(record: Any) -> Any:
    """A record whose session is active: a reset marks its sessions inactive at once."""
    session = models.Session
    return (
        select(session.name)
        .where(
            session.tenant_id == record.tenant_id,
            session.workspace_name == record.workspace_name,
            session.name == record.session_name,
            session.is_active.is_(True),
        )
        .exists()
    )


def _owned(target: Any, binding: Any) -> Any:
    """A binding ingest trusts: it created the target, or a person confirmed it."""
    return (
        target.internal_metadata["ingest"]["binding_id"].astext == binding.id
    ) | binding.confirmed_at.is_not(None)


def _first(source: Any, instance: Any, name: Any, *order: Any) -> Any:
    """A group's first (source, instance, name), kept together as one object."""
    return func.jsonb_agg(
        aggregate_order_by(
            func.jsonb_build_object(
                "source", source, "source_instance", instance, "name", name
            ),
            *order,
        )
    ).op("->")(0)


def _peers(
    workspace_name: str,
    *,
    since: datetime.datetime | None = None,
    until: datetime.datetime | None = None,
) -> Any:
    tenant_id = models.scoped_tenant_id()
    binding = models.IngestPeerBinding
    record = models.IngestRecord
    message = models.Message
    peer = models.Peer
    accounts = (
        select(
            binding.peer_name,
            func.jsonb_agg(
                aggregate_order_by(
                    func.jsonb_build_object(
                        "source",
                        binding.source,
                        "source_instance",
                        binding.source_instance,
                        "id",
                        case(
                            (binding.key_kind == "external_id", binding.key_value),
                            else_=None,
                        ),
                        "display_name",
                        binding.display_name,
                    ),
                    # The account the import created the peer for first: it
                    # names the peer, and linked accounts follow.
                    case(
                        (
                            peer.internal_metadata["ingest"]["binding_id"].astext
                            == binding.id,
                            0,
                        ),
                        else_=1,
                    ),
                    binding.created_at,
                    binding.id,
                )
            ).label("accounts"),
        )
        .join(
            peer,
            (peer.tenant_id == binding.tenant_id)
            & (peer.workspace_name == binding.workspace_name)
            & (peer.name == binding.peer_name),
        )
        .where(
            binding.tenant_id == tenant_id,
            binding.workspace_name == workspace_name,
            _owned(peer, binding),
        )
        .group_by(binding.peer_name)
        .subquery("accounts")
    )
    # Who wrote each ingested record is its message's author, which an
    # explicit `peer_id` sets without any binding.
    # The window filters only the count: an author with no binding is listed
    # through this subquery alone, so their row must stay when none of their
    # records falls in the window.
    in_window = [
        *([message.created_at >= since] if since is not None else []),
        *([message.created_at < until] if until is not None else []),
    ]
    count = func.count(record.id)
    if in_window:
        count = count.filter(and_(*in_window))
    written = (
        select(message.peer_name, count.label("messages"))
        .select_from(record)
        .join(
            message,
            (message.tenant_id == record.tenant_id)
            & (message.workspace_name == record.workspace_name)
            & (message.public_id == record.message_public_id),
        )
        .where(
            record.tenant_id == tenant_id,
            record.workspace_name == workspace_name,
            _in_active_session(record),
        )
        .group_by(message.peer_name)
        .subquery("written")
    )
    # Records held for review have no message yet: counted by their account.
    held = (
        select(
            binding.peer_name,
            func.count(record.id).label("held"),
            func.min(binding.held_at).label("held_since"),
        )
        .join(
            binding,
            (binding.tenant_id == record.tenant_id)
            & (binding.id == record.author_binding_id),
        )
        .where(
            record.tenant_id == tenant_id,
            record.workspace_name == workspace_name,
            binding.tenant_id == tenant_id,
            record.derivation == "held",
            _in_active_session(record),
        )
        .group_by(binding.peer_name)
        .subquery("held")
    )
    peer_name = func.coalesce(accounts.c.peer_name, written.c.peer_name)
    return (
        select(
            peer_name.label("peer_id"),
            accounts.c.accounts.op("->")(0)
            .op("->>")("display_name")
            .label("display_name"),
            func.coalesce(accounts.c.accounts, literal([], JSONB)).label("accounts"),
            func.coalesce(written.c.messages, 0).label("messages"),
            func.coalesce(held.c.held, 0).label("held"),
            held.c.held_since,
            func.coalesce(peer.configuration["observe_me"].as_boolean(), True).label(
                "modeled"
            ),
        )
        .select_from(
            accounts.join(
                written, written.c.peer_name == accounts.c.peer_name, full=True
            )
        )
        .outerjoin(held, held.c.peer_name == peer_name)
        .join(
            peer,
            (peer.tenant_id == tenant_id)
            & (peer.workspace_name == workspace_name)
            & (peer.name == peer_name),
        )
        .subquery("peers")
    )


def _sessions(workspace_name: str) -> Any:
    tenant_id = models.scoped_tenant_id()
    binding = models.IngestSessionBinding
    record = models.IngestRecord
    session = models.Session
    held = (
        select(
            record.session_name,
            func.count(record.id).label("messages"),
            _first(
                record.source,
                record.source_instance,
                null(),
                record.created_at,
                record.id,
            ).label("first_record"),
        )
        .where(
            record.tenant_id == tenant_id,
            record.workspace_name == workspace_name,
            record.derivation != "deleted",
        )
        .group_by(record.session_name)
        .subquery("held")
    )
    containers = (
        select(
            binding.session_name,
            _first(
                binding.source,
                binding.source_instance,
                binding.display_name,
                binding.created_at,
                binding.id,
            ).label("first_container"),
        )
        .join(
            session,
            (session.tenant_id == binding.tenant_id)
            & (session.workspace_name == binding.workspace_name)
            & (session.name == binding.session_name),
        )
        .where(
            binding.tenant_id == tenant_id,
            binding.workspace_name == workspace_name,
            _owned(session, binding),
        )
        .group_by(binding.session_name)
        .subquery("containers")
    )
    origin = func.coalesce(containers.c.first_container, held.c.first_record)
    return (
        select(
            held.c.session_name.label("session_id"),
            containers.c.first_container.op("->>")("name").label("display_name"),
            origin.op("->>")("source").label("source"),
            origin.op("->>")("source_instance").label("source_instance"),
            held.c.messages,
            session.configuration.label("configuration"),
        )
        .select_from(held)
        .join(
            session,
            (session.tenant_id == tenant_id)
            & (session.workspace_name == workspace_name)
            & (session.name == held.c.session_name)
            & session.is_active.is_(True),
        )
        .outerjoin(containers, containers.c.session_name == held.c.session_name)
        .subquery("sessions")
    )


def peers_query(
    workspace_name: str,
    *,
    since: datetime.datetime | None = None,
    until: datetime.datetime | None = None,
    held: bool = False,
) -> Select[Any]:
    """The workspace's imported peers, most records first.

    With `since` (inclusive) or `until` (exclusive), each peer's `messages`
    counts only the records whose message is from that window, by the
    message's own time, so the order is by activity in the window. Peers with
    none there stay listed, with 0. With `held`, only peers with records held
    for review.
    """
    peers = _peers(workspace_name, since=since, until=until)
    query = select(peers)
    if held:
        query = query.where(peers.c.held > 0)
    return query.order_by(peers.c.messages.desc(), peers.c.peer_id)


def sessions_query(workspace_name: str) -> Select[Any]:
    """The workspace's imported sessions, most records first.

    Rows carry the session's configuration; `session_summaries` turns them into
    `IngestSessionSummary` with `modeled` resolved as the deriver resolves it.
    """
    sessions = _sessions(workspace_name)
    return select(sessions).order_by(sessions.c.messages.desc(), sessions.c.session_id)


def session_summaries(
    rows: Iterable[Any], workspace: models.Workspace
) -> list[schemas.IngestSessionSummary]:
    """Rows of `sessions_query` as summaries, `modeled` from the deriver's rules."""
    summaries: list[schemas.IngestSessionSummary] = []
    for row in rows:
        resolved = get_configuration(
            None, models.Session(configuration=row.configuration or {}), workspace
        )
        summaries.append(
            schemas.IngestSessionSummary(
                session_id=row.session_id,
                display_name=row.display_name,
                source=row.source,
                source_instance=row.source_instance,
                messages=row.messages,
                modeled=resolved.reasoning.enabled,
            )
        )
    return summaries


async def get_ingest_status(
    db: AsyncSession, workspace: models.Workspace
) -> schemas.IngestStatus:
    """Counts for the workspace's import: records, tokens, peers and sessions."""
    tenant_id = models.scoped_tenant_id()
    workspace_name = workspace.name
    record = models.IngestRecord
    counted = await db.execute(
        select(record.derivation, func.count())
        .where(
            record.tenant_id == tenant_id,
            record.workspace_name == workspace_name,
            _in_active_session(record),
        )
        .group_by(record.derivation)
    )
    by_state: dict[str, int] = {state: count for state, count in counted.tuples()}
    message = models.Message
    deferred_tokens = await db.scalar(
        select(func.coalesce(func.sum(message.token_count), 0))
        .select_from(record)
        .join(
            message,
            (message.tenant_id == record.tenant_id)
            & (message.workspace_name == record.workspace_name)
            & (message.public_id == record.message_public_id),
        )
        .where(
            record.tenant_id == tenant_id,
            record.workspace_name == workspace_name,
            record.derivation == "deferred",
            _in_active_session(record),
        )
    )
    held_tokens = await db.scalar(
        select(
            func.coalesce(func.sum(record.held_message["token_count"].as_integer()), 0)
        ).where(
            record.tenant_id == tenant_id,
            record.workspace_name == workspace_name,
            record.derivation == "held",
            _in_active_session(record),
        )
    )
    peers = _peers(workspace_name)
    people_total, people_off, peers_held = (
        await db.execute(
            select(
                func.count(),
                func.count().filter(peers.c.modeled.is_(False)),
                func.count().filter(peers.c.held > 0),
            ).select_from(peers)
        )
    ).one()
    sessions = session_summaries(
        (await db.execute(sessions_query(workspace_name))).all(), workspace
    )
    being_deleted = await db.scalar(
        select(func.count(func.distinct(record.session_name))).where(
            record.tenant_id == tenant_id,
            record.workspace_name == workspace_name,
            ~_in_active_session(record),
        )
    )
    return schemas.IngestStatus(
        records=schemas.IngestRecordCounts(
            deferred=by_state.get("deferred", 0),
            pending=by_state.get("pending", 0),
            **await _queued_by_outcome(db, workspace_name),
            held=by_state.get("held", 0),
            discarded=by_state.get("discarded", 0),
            # Every tombstone, with or without a session: a reset keeps them.
            deleted=int(
                await db.scalar(
                    select(func.count()).where(
                        record.tenant_id == tenant_id,
                        record.workspace_name == workspace_name,
                        record.derivation == "deleted",
                    )
                )
                or 0
            ),
        ),
        deferred_tokens=int(deferred_tokens or 0),
        held_tokens=int(held_tokens or 0),
        peers=people_total,
        peers_held=peers_held,
        peers_not_modeled=people_off,
        sessions=len(sessions),
        sessions_not_modeled=sum(1 for s in sessions if not s.modeled),
        sessions_being_deleted=int(being_deleted or 0),
        suggestions=await _suggestions(db, workspace_name),
        sources=[
            schemas.IngestSyncSource(
                source=state.source,
                source_instance=state.source_instance,
                last_synced_at=state.last_synced_at,
                last_record_at=state.last_record_at,
                error=state.error,
            )
            for state in await list_sync_states(db, workspace_name)
        ],
        dry_runs=await _dry_runs(db, workspace_name),
    )


async def _dry_runs(
    db: AsyncSession, workspace_name: str
) -> list[schemas.IngestSourceDryRun]:
    """Each source instance the workspace has, and whether its dry run is on."""
    state = await read_dry_run(db, workspace_name)
    if state is None:
        return []
    return [
        schemas.IngestSourceDryRun(
            source=source,
            source_instance=source_instance,
            dry_run=state.on(source, source_instance),
        )
        for source, source_instance in sorted(
            await workspace_sources(db, workspace_name)
        )
    ]


async def _queued_by_outcome(db: AsyncSession, workspace_name: str) -> dict[str, int]:
    """Queued records by how their derivation went: `queued` while in flight,
    `derived` or `failed` once it ended.

    A record's outcome is its write receipt's (crud.write_receipt
    `receipt_status`): in flight while any entry is pending, failed if any
    failed or was cancelled, else derived. A receipt with no entries queued
    nothing to wait for, and one retention deleted ended long ago: both count
    as derived, as does a record queued without a receipt.
    """
    tenant_id = models.scoped_tenant_id()
    record = models.IngestRecord
    entry = models.WriteReceiptEntry
    by_receipt = (
        select(record.receipt_id, func.count().label("records"))
        .where(
            record.tenant_id == tenant_id,
            record.workspace_name == workspace_name,
            record.derivation == "queued",
            _in_active_session(record),
        )
        .group_by(record.receipt_id)
        .subquery("by_receipt")
    )
    # Over no entries every bool_or is null, so the outcome is `derived`.
    outcome = (
        select(
            case(
                (
                    func.bool_or(
                        (entry.status == "pending") & entry.erased_at.is_(None)
                    ),
                    "queued",
                ),
                (func.bool_or(entry.status.in_(("failed", "cancelled"))), "failed"),
                else_="derived",
            ).label("outcome")
        )
        .where(
            entry.tenant_id == tenant_id,
            entry.receipt_id == by_receipt.c.receipt_id,
        )
        .lateral("outcome")
    )
    rows = await db.execute(
        select(outcome.c.outcome, func.sum(by_receipt.c.records))
        .select_from(by_receipt)
        .join(outcome, true())
        .group_by(outcome.c.outcome)
    )
    counts = {"queued": 0, "derived": 0, "failed": 0}
    counts.update({state: int(n) for state, n in rows.tuples()})
    return counts


async def _suggestions(
    db: AsyncSession, workspace_name: str
) -> schemas.IngestSuggestionCounts:
    """Open suggestions by kind, stage and confidence, and whether a refresh is under way."""
    counts = await suggestion_counts(db, workspace_name)
    key = construct_work_unit_key(workspace_name, create_organize_payload())
    refreshing = bool(await db.scalar(select(refreshing_clause(key))))

    def made(kind: str, stage: str) -> schemas.IngestSuggestionStageCounts:
        return schemas.IngestSuggestionStageCounts(
            high=counts.get((kind, stage, "high"), 0),
            low=counts.get((kind, stage, "low"), 0),
        )

    return schemas.IngestSuggestionCounts(
        rules=made("same_peer", "rules"),
        model=made("same_peer", "model"),
        bots=made("bot", "rules"),
        noisy_sessions=made("noisy_session", "rules"),
        refreshing=refreshing,
    )


__all__ = [
    "get_ingest_status",
    "peers_query",
    "require_auto_workspace",
    "require_auto_workspaces_enabled",
    "session_summaries",
    "sessions_query",
]
