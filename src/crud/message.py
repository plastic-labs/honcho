from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from logging import getLogger
from typing import Any

from nanoid import generate as generate_nanoid
from sqlalchemy import ColumnElement, Select, TextClause, and_, or_, select, text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import InstrumentedAttribute

from src import models, schemas
from src.config import settings
from src.crud.lifecycle import (
    live_message_in_session,
    live_message_row,
    live_session_peer_row,
)
from src.db import tenant_context
from src.dependencies import tracked_db
from src.embedding_client import embedding_client
from src.telemetry.events import EmbeddingCallPurpose
from src.utils.filter import apply_filter
from src.utils.path_params import schema_from_path
from src.utils.scopes import is_scope_peer_name
from src.utils.search import (
    VECTOR_CANDIDATE_BATCH,
    VECTOR_PREFILTER_MAX,
    bound_search_statement,
    matching_messages,
    message_text_condition,
    search_budget,
    search_db,
    vector_message_ids_until_filled,
)
from src.utils.types import embedding_call_purpose
from src.vector_store import VectorQueryResult, get_external_vector_store

from .peer import reject_scope_peers
from .session import get_or_create_session

logger = getLogger(__name__)


def _deduplicate_messages(
    messages: Sequence[models.Message], limit: int
) -> list[models.Message]:
    """Deduplicate messages by public_id, preserving input order."""
    seen: set[tuple[str, str]] = set()
    result: list[models.Message] = []
    for msg in messages:
        identity = (msg.tenant_id, msg.public_id)
        if identity not in seen:
            seen.add(identity)
            result.append(msg)
            if len(result) >= limit:
                break
    return result


def _expunge_snippets(
    db: AsyncSession, snippets: list[tuple[list[models.Message], list[models.Message]]]
) -> None:
    """Detach snippet messages from the session, guarding against duplicates."""
    seen: set[int] = set()
    for matches, context in snippets:
        for msg in [*matches, *context]:
            obj_id = id(msg)
            if obj_id in seen:
                continue
            db.expunge(msg)
            seen.add(obj_id)


async def get_peer_session_names(
    db: AsyncSession,
    workspace_name: str,
    peer_name: str,
    *,
    active_only: bool = False,
) -> list[str]:
    """Get all session names where a peer has a membership record.

    By default any membership record (regardless of joined_at/left_at) grants
    visibility to all messages in that session — this is the loose definition
    recall scoping uses.

    Pass ``active_only=True`` for the strict definition (``left_at IS NULL``),
    matching :func:`src.crud.session.is_peer_in_session`. The auth layer must
    use the strict one so that a single peer-scoped key gets the same answer
    whether it names a session directly or via a filter allowlist.

    Args:
        db: Database session
        workspace_name: Name of the workspace
        peer_name: Name of the peer
        active_only: Restrict to sessions the peer has not left

    Returns:
        Distinct session names the peer has a matching membership record in.
    """
    stmt = (
        select(models.SessionPeer.session_name)
        .where(models.SessionPeer.tenant_id == models.scoped_tenant_id())
        .where(models.SessionPeer.workspace_name == workspace_name)
        .where(models.SessionPeer.peer_name == peer_name)
        .where(live_session_peer_row())
        .distinct()
    )
    if active_only:
        stmt = stmt.where(models.SessionPeer.left_at.is_(None))
    result = await db.execute(stmt)
    return [row[0] for row in result.all()]


async def resolve_session_scope(
    db: AsyncSession | None,
    workspace_name: str,
    session_name: str | None,
    session_allowlist: list[str] | None,
    observer: str | None,
    *,
    operation_name: str = "resolve_session_scope",
) -> tuple[list[str] | None, bool]:
    """Resolve the effective session scope for a message query.

    Returns ``(allowed_session_names, deny)``:

    - ``allowed_session_names is None`` — apply no allowlist filter. Either the
      query is unrestricted, or ``session_name`` already pins it to one session.
    - a populated list — restrict the query to exactly these sessions.
    - ``deny=True`` — the caller must return an empty result *without* querying.

    The distinction between ``None`` and an empty list is load-bearing: the
    external vector stores drop an empty ``IN`` clause rather than matching
    nothing, so collapsing the two would fail open. This function therefore
    never returns an empty list — it returns ``deny=True`` instead.

    Touches the database only when an observer lookup is actually required, so
    callers on the external-vector-store path don't check out a connection
    before their network call.

    Args:
        db: Database session to reuse. Pass None to let this function open its
            own short-lived read-only session if (and only if) it needs one.
        workspace_name: Name of the workspace
        session_name: A single pinned session, if the caller named one
        session_allowlist: Optional session allowlist. ``None`` is unrestricted;
            an empty list fails closed.
        observer: When set, scope is limited to this peer's sessions and then
            intersected with ``session_allowlist``
        operation_name: Label for the self-managed DB session, when one is opened

    Returns:
        Tuple of (allowlist to filter on or None, whether to deny outright).
    """
    if session_name:
        # A specific session was requested. Fail closed when the allowlist
        # forbids it — routes guard this too, but other CRUD callers (the
        # dialectic tools) don't, so enforce it at the boundary.
        if session_allowlist is not None and session_name not in session_allowlist:
            return None, True
        if observer is None or not is_scope_peer_name(observer):
            return None, False

    if observer is None:
        if session_allowlist is None:
            return None, False
        allowed = list(session_allowlist)
        return (allowed, False) if allowed else (None, True)

    if db is not None:
        allowed = await get_peer_session_names(
            db, workspace_name, observer, active_only=is_scope_peer_name(observer)
        )
    else:
        async with tracked_db(f"{operation_name}.peer_scope", read_only=True) as own_db:
            allowed = await get_peer_session_names(
                own_db,
                workspace_name,
                observer,
                active_only=is_scope_peer_name(observer),
            )

    if session_name:
        return None, session_name not in allowed

    if session_allowlist is not None:
        scope = set(session_allowlist)
        allowed = [s for s in allowed if s in scope]

    return (allowed, False) if allowed else (None, True)


def observer_scope_clause(
    workspace_name: str,
    observer: str,
    session_column: InstrumentedAttribute[str],
) -> ColumnElement[bool]:
    """Correlated EXISTS restricting ``session_column`` to the observer's sessions.

    The in-database equivalent of filtering on :func:`get_peer_session_names`.
    Prefer it whenever the scope feeds a single SQL statement: a peer's
    membership count is unbounded, and materializing the names turns each one
    into its own bind parameter. The PostgreSQL wire protocol caps parameters
    at 65535 per statement, so a peer in enough sessions produces a query the
    driver cannot serialize at all — and the resulting error carries every
    parameter in its text.

    Ordinary peers retain historical membership visibility. The reserved scope
    namespace requires active membership, including for message tools invoked
    during scoped recall. A removed session must stop granting message access.
    """
    session_peers = models.session_peers_table
    stmt = (
        select(1)
        .select_from(session_peers)
        .where(live_session_peer_row())
        .where(session_peers.c.tenant_id == models.scoped_tenant_id())
        .where(session_peers.c.workspace_name == workspace_name)
        .where(session_peers.c.peer_name == observer)
        .where(session_peers.c.session_name == session_column)
    )
    if is_scope_peer_name(observer):
        stmt = stmt.where(session_peers.c.left_at.is_(None))
    return stmt.correlate_except(session_peers).exists()


def resolve_session_scope_clauses(
    workspace_name: str,
    session_name: str | None,
    session_allowlist: list[str] | None,
    observer: str | None,
    session_column: InstrumentedAttribute[str],
) -> tuple[list[ColumnElement[bool]], bool]:
    """SQL-side counterpart to :func:`resolve_session_scope`.

    Returns ``(clauses, deny)``, where ``clauses`` are ANDed onto the caller's
    statement and ``deny=True`` means return an empty result without querying.
    Unlike :func:`resolve_session_scope` this touches no database and grows no
    bind parameters with the observer's session count — the observer half
    becomes a correlated EXISTS instead of an ``IN`` over fetched names.

    Scoping matches :func:`resolve_session_scope` case for case, with one
    deliberate difference: where that function returns ``deny=True`` because an
    observer's membership (or its intersection with the allowlist) is empty,
    this returns clauses that simply match no rows. Callers reach the same empty
    result, at the cost of running one indexed query that returns nothing.

    ``session_allowlist`` stays an ``IN`` clause: it is caller-supplied and
    therefore bounded, so it carries none of the unbounded-growth risk.

    Args:
        workspace_name: Name of the workspace
        session_name: A single pinned session, if the caller named one. The
            caller applies its own equality filter; this function only checks
            the allowlist permits it.
        session_allowlist: Optional session allowlist. ``None`` is
            unrestricted; an empty list fails closed.
        observer: When set, scope is limited to this peer's sessions
        session_column: The session-name column to scope, e.g.
            ``models.Message.session_name``
    """
    if session_name:
        # Fail closed when the allowlist forbids the pinned session, matching
        # `resolve_session_scope` — routes guard this too, but the dialectic
        # tools reach CRUD directly, so enforce it at the boundary.
        if session_allowlist is not None and session_name not in session_allowlist:
            return [], True
        if observer is None or not is_scope_peer_name(observer):
            return [], False

    clauses: list[ColumnElement[bool]] = []

    if observer is not None:
        clauses.append(observer_scope_clause(workspace_name, observer, session_column))

    if session_allowlist is not None:
        if not session_allowlist:
            return [], True
        clauses.append(session_column.in_(session_allowlist))

    return clauses, False


# Rows in one page of the backward walk in _ids_within_token_limit.
TOKEN_WALK_PAGE_SIZE = 1000


async def _ids_within_token_limit(
    db: AsyncSession, base_conditions: list[ColumnElement[Any]], token_limit: int
) -> list[int]:
    """
    Get the ids of the most recent messages whose token counts add up to at most
    token_limit, newest first.

    Reads (id, token_count) from ix_messages_session_tokens one page at a time,
    newest first. Stops at the first message that does not fit, and does not use
    older messages, also when they are smaller. Because token_count is not
    negative, the running sum does not decrease.

    Args:
        db: Database session
        base_conditions: List of conditions to apply to the base query
        token_limit: Maximum number of tokens to include in the messages

    Returns:
        Message ids, newest first
    """
    stmt = (
        select(models.Message.id, models.Message.token_count)
        .where(models.Message.tenant_id == models.scoped_tenant_id(), *base_conditions)
        .order_by(models.Message.id.desc())
        .limit(TOKEN_WALK_PAGE_SIZE)
    )
    ids: list[int] = []
    running_token_sum = 0
    while True:
        page = stmt.where(models.Message.id < ids[-1]) if ids else stmt
        rows = (await db.execute(page)).all()
        for message_id, token_count in rows:
            running_token_sum += token_count
            if running_token_sum > token_limit:
                return ids
            ids.append(message_id)
        if len(rows) < TOKEN_WALK_PAGE_SIZE:
            return ids


async def _build_merged_snippets(
    db: AsyncSession,
    workspace_name: str,
    matched_messages: list[models.Message],
    context_window: int,
) -> list[tuple[list[models.Message], list[models.Message]]]:
    """
    Group matched messages by session, merge overlapping context ranges, and fetch context.

    Takes a list of matched messages and builds conversation snippets by:
    1. Grouping matches by session name
    2. Sorting matches within each session by sequence number
    3. Merging overlapping context windows to avoid duplicate context
    4. Fetching the full context for each merged range from the database

    Args:
        db: Database session
        workspace_name: Name of the workspace
        matched_messages: List of messages that matched a search query
        context_window: Number of messages before/after each match to include

    Returns:
        List of tuples: (matched_messages_in_range, context_messages)
        Each tuple represents a snippet where context_messages includes all messages
        in the merged range (including the matched messages), ordered chronologically.
    """
    if not matched_messages:
        return []

    session_matches: dict[tuple[str, str], list[models.Message]] = {}
    for msg in matched_messages:
        session_matches.setdefault((msg.tenant_id, msg.session_name), []).append(msg)

    # Build merged ranges per session, then issue a single batched query
    session_ranges: dict[
        tuple[str, str], list[tuple[int, int, list[models.Message]]]
    ] = {}
    for session_key, matches in session_matches.items():
        matches.sort(key=lambda m: m.seq_in_session)

        merged_ranges: list[tuple[int, int, list[models.Message]]] = []
        for match in matches:
            start = match.seq_in_session - context_window
            end = match.seq_in_session + context_window

            if merged_ranges and start <= merged_ranges[-1][1] + 1:
                prev_start, prev_end, prev_matches = merged_ranges[-1]
                merged_ranges[-1] = (
                    prev_start,
                    max(prev_end, end),
                    [*prev_matches, match],
                )
            else:
                merged_ranges.append((start, end, [match]))

        session_ranges[session_key] = merged_ranges

    # One OR-of-ANDs predicate covers every (session, range) pair
    session_predicates = [
        and_(
            models.Message.tenant_id == tenant_id,
            models.Message.session_name == sess_name,
            or_(
                *(
                    models.Message.seq_in_session.between(start_seq, end_seq)
                    for start_seq, end_seq, _ in merged_ranges
                )
            ),
        )
        for (tenant_id, sess_name), merged_ranges in session_ranges.items()
    ]

    context_stmt = (
        select(models.Message)
        .where(models.Message.workspace_name == workspace_name)
        .where(or_(*session_predicates))
        .where(live_message_row())
        .order_by(
            models.Message.tenant_id.asc(),
            models.Message.session_name.asc(),
            models.Message.seq_in_session.asc(),
        )
    )

    await bound_search_statement(db)
    context_result = await db.execute(context_stmt)
    by_session: dict[tuple[str, str], list[models.Message]] = {}
    for msg in context_result.scalars().all():
        by_session.setdefault((msg.tenant_id, msg.session_name), []).append(msg)

    snippets: list[
        tuple[list[models.Message], list[models.Message]]
    ] = []  # list of tuples, each containing query matches and context messages
    for session_key, merged_ranges in session_ranges.items():
        all_context_messages = by_session.get(session_key, [])
        for start_seq, end_seq, range_matches in merged_ranges:
            context_messages = [
                msg
                for msg in all_context_messages
                if start_seq <= msg.seq_in_session <= end_seq
            ]
            snippets.append((range_matches, context_messages))

    return snippets


def _ingest_lock(
    workspace_name: str, session_name: str
) -> tuple[TextClause, dict[str, str]]:
    """The per-session advisory lock that serializes seq_in_session assignment."""
    # region ai
    # Advisory locks are database-wide, not RLS-scoped. Under MULTI_TENANT every
    # tenant has a "default" workspace and session names are customer-chosen, so
    # keying on (workspace, session) alone made unrelated tenants queue behind
    # each other's ingests. The tenant joins the first key flag-on only: flag-off
    # SQL is unchanged, so a self-host rolling deploy never has old and new pods
    # locking different keys for the same session.
    # endregion
    if not settings.MULTI_TENANT:
        return (
            text(
                "SELECT pg_advisory_xact_lock(hashtext(:workspace_name), hashtext(:session_name))"
            ),
            {"workspace_name": workspace_name, "session_name": session_name},
        )
    tenant = tenant_context.get()
    if not tenant:
        raise ValueError(
            "message ingest requires a tenant when MULTI_TENANT is enabled"
        )
    return (
        text(
            "SELECT pg_advisory_xact_lock("
            + "hashtext(:tenant || ':' || :workspace_name), hashtext(:session_name))"
        ),
        {
            "tenant": tenant,
            "workspace_name": workspace_name,
            "session_name": session_name,
        },
    )


@dataclass
class CreateMessagesResult:
    """Messages staged by ``create_messages``, and the work to run once committed."""

    messages: list[models.Message]
    session: models.Session
    on_commit: Callable[[], Awaitable[None]] | None = field(default=None, repr=False)

    async def post_commit(self) -> None:
        """Run the deferred work. Call only after the transaction committed."""
        if self.on_commit is not None:
            await self.on_commit()


async def create_messages(
    db: AsyncSession,
    messages: list[schemas.MessageCreate],
    workspace_name: str,
    session_name: str,
    *,
    internal_metadata: Sequence[dict[str, Any]] | None = None,
) -> CreateMessagesResult:
    """
    Bulk create messages for a session while maintaining order.

    The session, its peers and the messages are staged in the caller's
    transaction. The caller commits, then calls ``post_commit()`` on the result.

    Args:
        db: Database session
        messages: List of messages to create
        workspace_name: Name of the workspace
        session_name: Name of the session to create messages in
        internal_metadata: Internal metadata for each message, in the same
            order as ``messages``, written with the insert

    Returns:
        The created messages, flushed so their ids are assigned, the session
        they were added to, and the session's deferred cache and event work

    Raises:
        ValidationException: If a message is authored by a scope peer
    """
    # Scope peers are silent observers — they can never author messages. Keyed
    # off name+flag so a legacy peer merely occupying the reserved namespace
    # keeps ingesting. Must stay *before* get_or_create_session below: that call
    # would create the scope peer and add it with a default SessionPeerConfig(),
    # clobbering its observe_others=True/observe_me=False membership config.
    await reject_scope_peers(
        db,
        workspace_name,
        (message.peer_name for message in messages),
        action="Scope peers cannot author messages.",
    )

    # Get or create session with peers in messages list
    peers = {
        message.peer_name: schemas.SessionPeerConfigInput() for message in messages
    }
    session_result = await get_or_create_session(
        db,
        session=schema_from_path(
            schemas.SessionCreate, "session_id", session_name, peers=peers
        ),
        workspace_name=workspace_name,
    )

    message_objects = await insert_messages_locked(
        db,
        messages,
        workspace_name,
        session_name,
        internal_metadata=internal_metadata,
    )

    # Flushed here so ids are assigned and an insert error surfaces from this
    # function, not from the caller's commit.
    await db.flush()

    return CreateMessagesResult(
        message_objects,
        session=session_result.resource,
        on_commit=session_result.post_commit,
    )


async def insert_messages_locked(
    db: AsyncSession,
    messages: list[schemas.MessageCreate],
    workspace_name: str,
    session_name: str,
    *,
    internal_metadata: Sequence[dict[str, Any]] | None = None,
    embed: bool = True,
) -> list[models.Message]:
    """Insert messages at the end of a session under its sequence lock. Does not commit.

    Takes the session's ``_ingest_lock`` for the rest of the transaction, assigns
    ``seq_in_session`` in list order after the session's last message, and adds a
    pending embedding row per chunk when embedding is on and ``embed`` is set.
    The session and every author must already exist and be members.

    Args:
        db: Database session, in the transaction that will commit the messages
        messages: Messages to insert, in order
        workspace_name: Name of the workspace
        session_name: Name of the session
        internal_metadata: Internal metadata for each message, in the same
            order as ``messages``, written with the insert
        embed: Whether to add the pending embedding rows now. Ingest leaves them
            out for records it defers, and adds them when they're released.

    Returns:
        The message objects, flushed or pending flush

    Raises:
        ValueError: If ``internal_metadata`` doesn't have one entry per message
    """
    await db.execute(text("SET LOCAL lock_timeout = '5s'"))
    await db.execute(*_ingest_lock(workspace_name, session_name))

    # Get the last sequence number on a session - uses (workspace_name, session_name, seq_in_session) index
    last_seq = (
        await db.scalar(
            select(models.Message.seq_in_session)
            .where(
                models.Message.workspace_name == workspace_name,
                models.Message.session_name == session_name,
            )
            .order_by(models.Message.seq_in_session.desc())
            .limit(1)
        )
        or 0
    )

    if internal_metadata is not None and len(internal_metadata) != len(messages):
        raise ValueError("internal_metadata must have one entry per message")

    # Create list of message objects (this will trigger the before_insert event)
    message_objects: list[models.Message] = []
    for offset, message in enumerate(messages, start=1):
        message_seq_in_session = last_seq + offset
        message_obj = models.Message(
            session_name=session_name,
            peer_name=message.peer_name,
            content=message.content,
            h_metadata=message.metadata or {},
            workspace_name=workspace_name,
            public_id=generate_nanoid(),
            token_count=len(message.encoded_message),
            created_at=message.created_at,  # Use provided created_at if available
            seq_in_session=message_seq_in_session,
            internal_metadata=(
                dict(internal_metadata[offset - 1])
                if internal_metadata is not None
                else {}
            ),
        )
        message_objects.append(message_obj)

    db.add_all(message_objects)

    if embed:
        add_pending_embeddings(
            db,
            workspace_name,
            [
                (m.public_id, m.content, session_name, m.peer_name)
                for m in message_objects
            ],
        )

    return message_objects


def add_pending_embeddings(
    db: AsyncSession,
    workspace_name: str,
    messages: Sequence[tuple[str, str, str, str]],
) -> None:
    """Add a pending embedding row per chunk of each message, when embedding is on.

    ``messages`` are ``(public_id, content, session_name, peer_name)``. The
    content is chunked locally, in chunk order; the reconciler embeds the rows.
    Does not flush or commit.
    """
    if not settings.EMBED_MESSAGES:
        return
    contents = {
        public_id: content
        for public_id, content, _, _ in messages
        if content and content.strip()
    }
    if not contents:
        return
    chunks_by_id = embedding_client.prepare_chunks(contents)
    db.add_all(
        [
            models.MessageEmbedding(
                content=chunk_text,
                message_id=public_id,
                workspace_name=workspace_name,
                session_name=session_name,
                peer_name=peer_name,
                sync_state="pending",
                embedding=None,
            )
            for public_id, _, session_name, peer_name in messages
            for chunk_text in chunks_by_id.get(public_id, [])
        ]
    )


async def get_messages(
    workspace_name: str,
    session_name: str,
    reverse: bool | None = False,
    filters: dict[str, Any] | None = None,
    message_count_limit: int | None = None,
) -> Select[tuple[models.Message]]:
    """
    Get messages from a session. If message_count_limit is provided, the n most
    recent messages will be returned. For a token limit, use get_messages_id_range.

    Args:
        workspace_name: Name of the workspace
        session_name: Name of the session
        reverse: Whether to reverse the order of messages
        filters: Filter to apply to the messages
        message_count_limit: Maximum number of messages to include

    Returns:
        Select statement for the messages
    """
    # Base query with workspace and session filters
    base_conditions = [live_message_in_session(workspace_name, session_name)]

    # Apply message count limit
    if message_count_limit is not None:
        stmt = select(models.Message).where(*base_conditions)
        stmt = apply_filter(stmt, models.Message, filters)
        # For message count limit, we want the most recent N messages
        # So we order by id desc to get most recent, then apply limit
        stmt = stmt.order_by(models.Message.id.desc()).limit(message_count_limit)

        # Apply final ordering based on reverse parameter
        if reverse:
            stmt = stmt.order_by(models.Message.id.desc())
        else:
            stmt = stmt.order_by(models.Message.id.asc())
    else:
        # Default case - no limits applied
        stmt = select(models.Message).where(*base_conditions)
        stmt = apply_filter(stmt, models.Message, filters)
        if reverse:
            stmt = stmt.order_by(models.Message.id.desc())
        else:
            stmt = stmt.order_by(models.Message.id.asc())

    return stmt


async def get_messages_id_range(
    db: AsyncSession,
    workspace_name: str,
    session_name: str,
    start_id: int = 0,
    end_id: int | None = None,
    token_limit: int | None = None,
) -> list[models.Message]:
    """
    Get messages from a session by primary key ID range.
    If end_id is not provided, all messages after and including start_id will be returned.
    If start_id is not provided, start will be beginning of session.

    Note: list is *inclusive* of the end_id message and start_id message.

    Args:
        db: Database session
        workspace_name: Name of the workspace
        session_name: Name of the session
        start_id: Primary key ID of the first message to return
        end_id: Primary key ID of the last message (exclusive)
        token_limit: If set, return only the most recent messages whose token
            counts add up to at most this limit

    Returns:
        List of messages
    """
    if start_id < 0 or (end_id is not None and (start_id >= end_id or end_id <= 0)):
        return []

    base_conditions = [live_message_in_session(workspace_name, session_name)]
    if end_id:
        base_conditions.append(
            and_(models.Message.id >= start_id, models.Message.id < end_id)
        )
    else:
        base_conditions.append(models.Message.id >= start_id)

    if token_limit:
        ids = await _ids_within_token_limit(db, base_conditions, token_limit)
        if not ids:
            return []
        # The ingest lock of the session gives each new message a higher id.
        # Thus this range contains only the messages that the walk counted.
        stmt = (
            select(models.Message)
            .where(*base_conditions, models.Message.id.between(ids[-1], ids[0]))
            .order_by(models.Message.id)
        )
    else:
        stmt = select(models.Message).where(*base_conditions)

    result = await db.execute(stmt)
    return list(result.scalars().all())


async def get_messages_by_seq_range(
    db: AsyncSession,
    workspace_name: str,
    session_name: str,
    start_seq: int = 1,
    end_seq: int | None = None,
    *,
    limit: int | None = None,
) -> list[models.Message]:
    """
    Get messages from a session by seq_in_session range.

    This is useful for getting the last N messages in a session.

    Args:
        db: Database session
        workspace_name: Name of the workspace
        session_name: Name of the session
        start_seq: Sequence number of the first message to return (inclusive)
        end_seq: Sequence number of the last message to return (inclusive)
        limit: At most this many messages, the first in sequence order

    Returns:
        List of messages ordered by seq_in_session
    """
    if start_seq < 1 or (end_seq is not None and start_seq > end_seq):
        return []

    base_conditions = [live_message_in_session(workspace_name, session_name)]

    if end_seq is not None:
        base_conditions.append(
            and_(
                models.Message.seq_in_session >= start_seq,
                models.Message.seq_in_session <= end_seq,
            )
        )
    else:
        base_conditions.append(models.Message.seq_in_session >= start_seq)

    stmt = (
        select(models.Message)
        .where(*base_conditions)
        .order_by(models.Message.seq_in_session.asc())
    )
    if limit is not None:
        stmt = stmt.limit(limit)

    result = await db.execute(stmt)
    return list(result.scalars().all())


async def get_message_seq_in_session(
    db: AsyncSession,
    workspace_name: str,
    session_name: str,
    message_id: int,
) -> int:
    """
    Get the sequence number of a message within a session.

    Args:
        db: Database session
        session_name: Name of the session
        message_id: Primary key ID of the message

    Returns:
        The sequence number of the message (1-indexed)
    """
    stmt = (
        select(models.Message.seq_in_session)
        .where(models.Message.workspace_name == workspace_name)
        .where(models.Message.session_name == session_name)
        .where(models.Message.id == message_id)
    )
    seq: int | None = await db.scalar(stmt)
    return int(seq) if seq is not None else 0


async def get_message(
    db: AsyncSession,
    workspace_name: str,
    session_name: str,
    message_id: str,
) -> models.Message | None:
    stmt = (
        select(models.Message)
        .where(live_message_in_session(workspace_name, session_name))
        .where(models.Message.public_id == message_id)
    )
    result = await db.execute(stmt)
    return result.scalar_one_or_none()


async def update_message(
    db: AsyncSession,
    message: schemas.MessageUpdate,
    workspace_name: str,
    session_name: str,
    message_id: str,
) -> bool:
    honcho_message = await get_message(
        db,
        workspace_name=workspace_name,
        session_name=session_name,
        message_id=message_id,
    )
    if honcho_message is None:
        raise ValueError("Message not found or does not belong to user")
    if (
        message.metadata is not None
    ):  # Need to explicitly be there won't make it empty by default
        honcho_message.h_metadata = message.metadata
    await db.commit()
    # await db.refresh(honcho_message)
    return honcho_message


async def _search_messages_external(
    workspace_name: str,
    query_embedding: list[float],
    limit: int,
    *,
    session_name: str | None = None,
    allowed_session_names: list[str] | None = None,
    after_date: datetime | None = None,
    before_date: datetime | None = None,
) -> list[str]:
    """Message IDs from the external vector store, nearest first.

    The store filters by session; its vectors carry no time. A date window
    holding at most ``VECTOR_PREFILTER_MAX`` messages is named to the store by
    ID, so it ranks only those; a bigger one is applied in Postgres while the
    query widens until ``limit`` messages fall inside it (see
    ``vector_message_ids_until_filled``).
    """
    if limit <= 0:
        return []

    external_vector_store = get_external_vector_store()
    if external_vector_store is None:
        return []

    namespace = await external_vector_store.get_vector_namespace(
        "message", workspace_name
    )

    vector_filters: dict[str, Any] = {}
    if session_name:
        vector_filters["session_name"] = session_name
    elif allowed_session_names is not None:
        vector_filters["session_name"] = {"in": allowed_session_names}

    budget = search_budget()
    # The window lookup binds every session name, one parameter each, so a scope
    # too long for one statement skips it and widens instead.
    scope_fits = allowed_session_names is None or (
        len(allowed_session_names) <= VECTOR_CANDIDATE_BATCH
    )
    if (after_date is not None or before_date is not None) and (
        session_name or scope_fits
    ):
        window = (
            select(models.Message.public_id)
            .where(models.Message.workspace_name == workspace_name)
            .where(live_message_row())
        )
        if session_name:
            window = window.where(models.Message.session_name == session_name)
        elif allowed_session_names is not None:
            window = window.where(
                models.Message.session_name.in_(allowed_session_names)
            )
        if after_date:
            window = window.where(models.Message.created_at >= after_date)
        if before_date:
            window = window.where(models.Message.created_at <= before_date)
        async with search_db("message.search_external_window", budget=budget) as db:
            await bound_search_statement(db)
            named = list(
                (await db.scalars(window.limit(VECTOR_PREFILTER_MAX + 1))).all()
            )
        if not named:
            return []
        if len(named) <= VECTOR_PREFILTER_MAX:
            vector_filters["message_id"] = {"in": named}

    async def query(top_k: int) -> list[VectorQueryResult]:
        return await external_vector_store.query(
            namespace,
            query_embedding,
            top_k=top_k,
            filters=vector_filters if vector_filters else None,
            include_attributes=["message_id"],
        )

    async def keep(message_ids: list[str]) -> list[str]:
        if after_date is None and before_date is None:
            return message_ids
        async with search_db("message.search_external_window", budget=budget) as db:
            await bound_search_statement(db)
            messages = await _fetch_messages_by_ids(
                db,
                workspace_name,
                message_ids,
                after_date=after_date,
                before_date=before_date,
            )
            return [message.public_id for message in messages]

    # Several vectors (chunks) can belong to one message, hence 3x.
    return await vector_message_ids_until_filled(
        query, keep, want=limit, top_k=limit * 3, budget=budget
    )


async def _fetch_messages_by_ids(
    db: AsyncSession,
    workspace_name: str,
    message_ids: list[str],
    *,
    after_date: datetime | None = None,
    before_date: datetime | None = None,
) -> list[models.Message]:
    """Fetch messages by ID, preserving the supplied ordering."""
    fetch_stmt = (
        select(models.Message)
        .where(models.Message.public_id.in_(message_ids))
        .where(models.Message.workspace_name == workspace_name)
        .where(live_message_row())
    )
    if after_date:
        fetch_stmt = fetch_stmt.where(models.Message.created_at >= after_date)
    if before_date:
        fetch_stmt = fetch_stmt.where(models.Message.created_at <= before_date)

    result = await db.execute(fetch_stmt)
    messages_by_id = {msg.public_id: msg for msg in result.scalars().all()}

    return [messages_by_id[mid] for mid in message_ids if mid in messages_by_id]


async def _search_messages_pgvector(
    db: AsyncSession,
    workspace_name: str,
    session_name: str | None,
    *,
    query_embedding: list[float],
    scope_clauses: Sequence[ColumnElement[bool]] = (),
    after_date: datetime | None = None,
    before_date: datetime | None = None,
    limit: int = 10,
    context_window: int = 2,
) -> list[tuple[list[models.Message], list[models.Message]]]:
    """Run semantic message search against pgvector-backed embeddings."""
    # pgvector path: cosine distance in SQL
    # Oversample because a message with multiple embedding chunks can
    # produce duplicate rows; we deduplicate in Python to preserve HNSW
    # index usage (a DISTINCT ON subquery would prevent the index scan).
    match_stmt = (
        select(models.Message)
        .join(
            models.MessageEmbedding,
            and_(
                models.Message.tenant_id == models.MessageEmbedding.tenant_id,
                models.Message.workspace_name == models.MessageEmbedding.workspace_name,
                models.Message.public_id == models.MessageEmbedding.message_id,
            ),
        )
        # Exclude pending rows that haven't been embedded yet: their NULL
        # distance sorts last and would pad the window with unranked messages.
        .where(models.MessageEmbedding.embedding.isnot(None))
        .where(models.MessageEmbedding.workspace_name == workspace_name)
        .where(live_message_row())
        .order_by(models.MessageEmbedding.embedding.cosine_distance(query_embedding))
        .limit(limit * 2)
    )

    if session_name:
        match_stmt = match_stmt.where(
            models.MessageEmbedding.session_name == session_name
        )
    match_stmt = match_stmt.where(*scope_clauses)

    if after_date:
        match_stmt = match_stmt.where(models.Message.created_at >= after_date)
    if before_date:
        match_stmt = match_stmt.where(models.Message.created_at <= before_date)

    result = await db.execute(match_stmt)
    matched_messages = _deduplicate_messages(result.scalars().all(), limit)

    return await _build_merged_snippets(
        db, workspace_name, matched_messages, context_window
    )


async def _semantic_search_messages(
    workspace_name: str,
    session_name: str | None,
    *,
    query_embedding: list[float],
    limit: int = 10,
    context_window: int = 2,
    operation_name: str,
    after_date: datetime | None = None,
    before_date: datetime | None = None,
    observer: str | None = None,
    session_allowlist: list[str] | None = None,
) -> list[tuple[list[models.Message], list[models.Message]]]:
    """Run semantic message search with optional temporal filters.

    When observer is provided and session_name is None, results are
    scoped to sessions the observer has any membership record in. When
    session_allowlist is provided, that membership scope is further
    intersected with the allowlist (fail-closed: empty result on empty
    intersection).
    """
    if settings.VECTOR_STORE.TYPE != "pgvector" and settings.VECTOR_STORE.MIGRATED:
        # External stores filter on attributes, not SQL, so they need the
        # observer's sessions as a materialized name list. db=None: the helper
        # opens its own short-lived session only if it needs an observer
        # lookup, so the vector query stays the first thing that happens when
        # no observer scoping applies.
        allowed_session_names, deny = await resolve_session_scope(
            None,
            workspace_name,
            session_name,
            session_allowlist,
            observer,
            operation_name=operation_name,
        )
        if deny:
            return []

        message_ids = await _search_messages_external(
            workspace_name,
            query_embedding,
            limit,
            session_name=session_name,
            allowed_session_names=allowed_session_names,
            after_date=after_date,
            before_date=before_date,
        )
        if not message_ids:
            return []

        async with tracked_db(operation_name, read_only=True) as db:
            matched_messages = (
                await _fetch_messages_by_ids(
                    db,
                    workspace_name,
                    message_ids,
                    after_date=after_date,
                    before_date=before_date,
                )
            )[:limit]
            snippets = await _build_merged_snippets(
                db, workspace_name, matched_messages, context_window
            )
            _expunge_snippets(db, snippets)
            return snippets

    scope_clauses, deny = resolve_session_scope_clauses(
        workspace_name,
        session_name,
        session_allowlist,
        observer,
        models.MessageEmbedding.session_name,
    )
    if deny:
        return []

    async with tracked_db(operation_name, read_only=True) as db:
        snippets = await _search_messages_pgvector(
            db,
            workspace_name,
            session_name,
            query_embedding=query_embedding,
            scope_clauses=scope_clauses,
            after_date=after_date,
            before_date=before_date,
            limit=limit,
            context_window=context_window,
        )
        _expunge_snippets(db, snippets)
        return snippets


async def search_messages(
    workspace_name: str,
    session_name: str | None,
    query: str,
    limit: int = 10,
    context_window: int = 2,
    embedding: list[float] | None = None,
    observer: str | None = None,
    session_allowlist: list[str] | None = None,
) -> list[tuple[list[models.Message], list[models.Message]]]:
    """
    Search for messages using semantic similarity and return conversation snippets.

    Each result includes matched messages plus surrounding context. Overlapping
    snippets within the same session are merged to avoid repetition.

    Args:
        workspace_name: Name of the workspace
        session_name: Name of the session (optional)
            Deprecated for *scoping*: prefer session_allowlist, which
            intersects with observer membership. This parameter also pins
            the query to one session and bypasses observer scoping, so it
            is not a drop-in equivalent and is not removed.
        query: Search query text
        limit: Maximum number of matching messages to return
        context_window: Number of messages before/after each match to include
        embedding: Optional pre-computed embedding
        observer: When provided and session_name is None, scope results
            to sessions this peer belongs to
        session_allowlist: Optional session allowlist. None is unrestricted; an
            empty list fails closed (empty result); a populated list is
            intersected with the observer's session scope when observer is set

    Returns:
        List of tuples: (matched_messages, context_messages)
        Each snippet may contain multiple matches if they were close together.
        Context messages are ordered chronologically and include the matched messages.
    """
    if embedding is not None:
        query_embedding = embedding
    else:
        # Caller didn't precompute; tag this fallback path as search_messages.
        # Callers that have a more specific intent should set their own
        # context manager before calling and pass the precomputed embedding.
        with embedding_call_purpose(
            EmbeddingCallPurpose.SEARCH_MESSAGES.value,
            workspace_name=workspace_name,
        ):
            query_embedding = await embedding_client.embed(query)
    return await _semantic_search_messages(
        workspace_name,
        session_name,
        query_embedding=query_embedding,
        limit=limit,
        context_window=context_window,
        operation_name="message.search_messages",
        observer=observer,
        session_allowlist=session_allowlist,
    )


async def _grep_messages_internal(
    db: AsyncSession,
    workspace_name: str,
    session_name: str | None,
    text: str,
    limit: int = 10,
    context_window: int = 2,
    scope_clauses: Sequence[ColumnElement[bool]] = (),
) -> list[tuple[list[models.Message], list[models.Message]]]:
    """Internal implementation of exact-text message search."""
    match_stmt = select(models.Message).where(
        models.Message.workspace_name == workspace_name,
        live_message_row(),
    )
    if session_name:
        match_stmt = match_stmt.where(models.Message.session_name == session_name)
    match_stmt = match_stmt.where(*scope_clauses)

    if settings.MULTI_TENANT:
        matched_messages = await matching_messages(
            db, match_stmt, workspace_name, text, use_fts=False, limit=limit
        )
    else:
        match_stmt = (
            match_stmt.where(message_text_condition(text, use_fts=False))
            .order_by(models.Message.created_at.desc())
            .limit(limit)
        )
        await bound_search_statement(db)
        matched_messages = list((await db.execute(match_stmt)).scalars().all())

    return await _build_merged_snippets(
        db, workspace_name, matched_messages, context_window
    )


async def grep_messages(
    workspace_name: str,
    session_name: str | None,
    text: str,
    limit: int = 10,
    context_window: int = 2,
    observer: str | None = None,
    session_allowlist: list[str] | None = None,
) -> list[tuple[list[models.Message], list[models.Message]]]:
    """
    Search for messages containing specific text (case-insensitive substring match).

    Unlike semantic search, this finds EXACT text matches. Useful for finding
    specific names, dates, phrases, or keywords.

    Args:
        workspace_name: Name of the workspace
        session_name: Name of the session (optional - searches all sessions if None)
            Deprecated for *scoping*: prefer session_allowlist, which
            intersects with observer membership. This parameter also pins
            the query to one session and bypasses observer scoping, so it
            is not a drop-in equivalent and is not removed.
        text: Text to search for (case-insensitive)
        limit: Maximum number of matching messages to return
        context_window: Number of messages before/after each match to include
        observer: When provided and session_name is None, scope results
            to sessions this peer belongs to
        session_allowlist: Optional session allowlist. None is unrestricted; an
            empty list fails closed (empty result); a populated list is
            intersected with the observer's session scope when observer is set

    Returns:
        List of tuples: (matched_messages, context_messages)
        Each snippet may contain multiple matches if they were close together.
    """
    scope_clauses, deny = resolve_session_scope_clauses(
        workspace_name,
        session_name,
        session_allowlist,
        observer,
        models.Message.session_name,
    )
    if deny:
        return []

    async with search_db("message.grep_messages") as db:
        snippets = await _grep_messages_internal(
            db,
            workspace_name,
            session_name,
            text,
            limit,
            context_window,
            scope_clauses=scope_clauses,
        )
        _expunge_snippets(db, snippets)
        return snippets


async def get_messages_by_date_range(
    db: AsyncSession,
    workspace_name: str,
    session_name: str | None,
    after_date: datetime | None = None,
    before_date: datetime | None = None,
    limit: int = 20,
    order: str = "desc",
    observer: str | None = None,
    session_allowlist: list[str] | None = None,
) -> list[models.Message]:
    """
    Get messages within a date range.

    Args:
        db: Database session
        workspace_name: Name of the workspace
        session_name: Name of the session (optional - searches all sessions if None)
            Deprecated for *scoping*: prefer session_allowlist, which
            intersects with observer membership. This parameter also pins
            the query to one session and bypasses observer scoping, so it
            is not a drop-in equivalent and is not removed.
        after_date: Return messages after this datetime
        before_date: Return messages before this datetime
        limit: Maximum messages to return
        order: Sort order - 'asc' for oldest first, 'desc' for newest first
        observer: When provided and session_name is None, scope results
            to sessions this peer belongs to
        session_allowlist: Optional session allowlist. None is unrestricted; an
            empty list fails closed (empty result); a populated list is
            intersected with the observer's session scope when observer is set

    Returns:
        List of messages within the date range
    """
    scope_clauses, deny = resolve_session_scope_clauses(
        workspace_name,
        session_name,
        session_allowlist,
        observer,
        models.Message.session_name,
    )
    if deny:
        return []

    stmt = select(models.Message).where(
        models.Message.workspace_name == workspace_name, live_message_row()
    )

    if session_name:
        stmt = stmt.where(models.Message.session_name == session_name)
    stmt = stmt.where(*scope_clauses)
    if after_date:
        stmt = stmt.where(models.Message.created_at >= after_date)
    if before_date:
        stmt = stmt.where(models.Message.created_at <= before_date)

    if order == "asc":
        stmt = stmt.order_by(models.Message.created_at.asc())
    else:
        stmt = stmt.order_by(models.Message.created_at.desc())

    stmt = stmt.limit(limit)

    result = await db.execute(stmt)
    return list(result.scalars().all())


async def search_messages_temporal(
    workspace_name: str,
    session_name: str | None,
    query: str,
    after_date: datetime | None = None,
    before_date: datetime | None = None,
    limit: int = 10,
    context_window: int = 2,
    embedding: list[float] | None = None,
    observer: str | None = None,
    session_allowlist: list[str] | None = None,
) -> list[tuple[list[models.Message], list[models.Message]]]:
    """
    Search for messages using semantic similarity with optional date filtering.

    Combines the power of semantic search with time constraints. Use after_date
    to find recent mentions, or before_date to find what was said before a certain point.

    Args:
        workspace_name: Name of the workspace
        session_name: Name of the session (optional)
            Deprecated for *scoping*: prefer session_allowlist, which
            intersects with observer membership. This parameter also pins
            the query to one session and bypasses observer scoping, so it
            is not a drop-in equivalent and is not removed.
        query: Search query text
        after_date: Only return messages after this datetime
        before_date: Only return messages before this datetime
        limit: Maximum number of matching messages to return
        context_window: Number of messages before/after each match to include
        embedding: Optional pre-computed embedding for the query
        observer: When provided and session_name is None, scope results
            to sessions this peer belongs to
        session_allowlist: Optional session allowlist. None is unrestricted; an
            empty list fails closed (empty result); a populated list is
            intersected with the observer's session scope when observer is set

    Returns:
        List of tuples: (matched_messages, context_messages)
        Each snippet may contain multiple matches if they were close together.
    """
    if embedding is not None:
        query_embedding = embedding
    else:
        # Caller didn't precompute; tag this fallback path as search_messages.
        # Callers that have a more specific intent should set their own
        # context manager before calling and pass the precomputed embedding.
        with embedding_call_purpose(
            EmbeddingCallPurpose.SEARCH_MESSAGES.value,
            workspace_name=workspace_name,
        ):
            query_embedding = await embedding_client.embed(query)
    return await _semantic_search_messages(
        workspace_name,
        session_name,
        query_embedding=query_embedding,
        after_date=after_date,
        before_date=before_date,
        limit=limit,
        context_window=context_window,
        operation_name="message.search_messages_temporal",
        observer=observer,
        session_allowlist=session_allowlist,
    )
