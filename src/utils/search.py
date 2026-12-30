"""
Reciprocal Rank Fusion (RRF) utilities for combining search results.

RRF is a method to combine multiple ranked lists by computing the reciprocal
of each item's rank in each list, then summing these reciprocal ranks.
"""

import asyncio
import logging
import re
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from datetime import date, datetime
from typing import Any, TypeVar

from psycopg.errors import QueryCanceled
from sqlalchemy import (
    TEXT,
    BigInteger,
    ColumnElement,
    DateTime,
    Float,
    Integer,
    Select,
    and_,
    cast,
    func,
    or_,
    select,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql import operators
from sqlalchemy.sql.elements import (
    BinaryExpression,
    BindParameter,
    BooleanClauseList,
    ColumnClause,
    Grouping,
)

from src import models
from src.config import settings
from src.dependencies import tracked_db
from src.embedding_client import EmbeddingTokenLimitError, embedding_client
from src.exceptions import SearchTimeoutError, ValidationException
from src.models import session_peers_table
from src.telemetry.events import EmbeddingCallPurpose
from src.utils.filter import apply_filter
from src.utils.formatting import ILIKE_ESCAPE_CHAR, escape_ilike_pattern
from src.utils.types import embedding_call_purpose
from src.vector_store import VectorQueryResult, get_external_vector_store

logger = logging.getLogger(__name__)

T = TypeVar("T")


_SEARCH_DEADLINE = "search_deadline"


@dataclass
class SearchBudget:
    """The time one search has, shared by every ``search_db`` block it opens.

    ``deadline`` is a ``time.monotonic()`` value, or None with
    ``DB.SEARCH_STATEMENT_TIMEOUT_MS`` at 0 (no limit). The first block lowers it
    to a lower server ``statement_timeout``, counted from that block.
    """

    deadline: float | None
    server_checked: bool = False


def search_budget() -> SearchBudget:
    """The budget for a search that starts now."""
    budget_ms = settings.DB.SEARCH_STATEMENT_TIMEOUT_MS
    return SearchBudget(time.monotonic() + budget_ms / 1000 if budget_ms else None)


@asynccontextmanager
async def search_db(
    operation_name: str,
    *,
    budget: SearchBudget | None = None,
    budget_ms: int | None = None,
) -> AsyncGenerator[AsyncSession]:
    """A session for one message search, bounded by ``DB.SEARCH_STATEMENT_TIMEOUT_MS``.

    The limit is a budget for the whole search, not for each statement: callers
    run ``bound_search_statement`` before each statement, which caps that
    statement at the time the search has left. A server ``statement_timeout``
    lower than the setting is kept. A search that opens several blocks passes
    each the same ``budget`` (from ``search_budget``), so the time counts from the
    search's start and a lower server timeout from its first block.

    Args:
        operation_name: Name of the operation, for the session's tracking
        budget: The budget of a search that opens several blocks
        budget_ms: A budget to use instead of the setting; 0 disables it

    Raises:
        SearchTimeoutError: The search ran out of time.
    """
    # region ai
    # A transaction, not the AUTOCOMMIT read engine, because SET LOCAL needs one
    # to attach to: on the read engine it is a silent no-op. The setting then
    # ends with the transaction however the block exits (tracked_db always rolls
    # back), so it never reaches the next user of the pooled connection, which a
    # session-level SET + RESET could on a cancelled task. The block is
    # SELECT-only and holds no external call, so the transaction is short.
    #
    # The budget is enforced by Postgres (statement_timeout per statement, set to
    # the time remaining), not by cancelling the Python task: a cancelled task
    # does not reliably stop the query on the server, which would leave the
    # runaway running with nothing waiting for it.
    # endregion
    async with tracked_db(operation_name) as db:
        if budget_ms is None:
            budget_ms = settings.DB.SEARCH_STATEMENT_TIMEOUT_MS
        try:
            if budget_ms:
                if budget is not None and budget.server_checked:
                    deadline = budget.deadline
                else:
                    server_ms = await _server_statement_timeout_ms(db)
                    if server_ms:
                        budget_ms = min(budget_ms, server_ms)
                    deadline = time.monotonic() + budget_ms / 1000
                    if budget is not None:
                        if budget.deadline is not None:
                            deadline = min(deadline, budget.deadline)
                        budget.deadline = deadline
                        budget.server_checked = True
                db.info[_SEARCH_DEADLINE] = deadline
                await bound_search_statement(db)
            yield db
        except DBAPIError as e:
            if isinstance(e.orig, QueryCanceled):
                raise SearchTimeoutError() from e
            raise
        finally:
            if budget_ms:
                db.info.pop(_SEARCH_DEADLINE, None)


async def _server_statement_timeout_ms(db: AsyncSession) -> int:
    """The session's ``statement_timeout`` before search sets one, in ms (0 = none)."""
    setting = await db.scalar(
        text("SELECT setting FROM pg_settings WHERE name = 'statement_timeout'")
    )
    return int(setting or 0)


async def bound_search_statement(db: AsyncSession) -> None:
    """Cap the next statement of a ``search_db`` block at the search's remaining time.

    A no-op outside a ``search_db`` block, or with the timeout disabled.

    Raises:
        SearchTimeoutError: The search has no time left.
    """
    info: dict[Any, Any] | None = getattr(db, "info", None)
    deadline = info.get(_SEARCH_DEADLINE) if info is not None else None
    if deadline is None:
        return
    remaining_ms = int((deadline - time.monotonic()) * 1000)
    if remaining_ms <= 0:
        raise SearchTimeoutError()
    await db.execute(
        select(func.set_config("statement_timeout", f"{remaining_ms}ms", True))
    )


def _uses_pgvector_message_search() -> bool:
    """Return True when semantic message search can stay entirely in Postgres."""
    return (
        settings.VECTOR_STORE.TYPE == "pgvector" or not settings.VECTOR_STORE.MIGRATED
    )


def reciprocal_rank_fusion(*ranked_lists: list[T], k: int = 60, limit: int) -> list[T]:
    """
    Combine multiple ranked lists using Reciprocal Rank Fusion (RRF).

    RRF assigns a score to each item based on the formula:
    RRF_score = sum(1 / (k + rank_i)) for all lists where the item appears

    Where:
    - k is a constant (typically 60) that controls the impact of high-ranked items
    - rank_i is the rank of the item in list i (1-indexed)

    Args:
        *ranked_lists: Variable number of ranked lists to combine
        k: RRF constant parameter (default: 60)
        limit: Maximum number of results to return

    Returns:
        list of items ranked by RRF score (highest score first)
    """
    if not ranked_lists:
        return []

    # dictionary to store RRF scores for each item
    rrf_scores: dict[T, float] = {}

    # Process each ranked list
    for ranked_list in ranked_lists:
        for rank, item in enumerate(ranked_list, 1):  # 1-indexed ranking
            if item not in rrf_scores:
                rrf_scores[item] = 0.0
            # Add reciprocal rank contribution from this list
            rrf_scores[item] += 1.0 / (k + rank)

    # Sort items by RRF score (descending order)
    sorted_items = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

    # Extract just the items (not the scores)
    result = [item for item, _ in sorted_items]

    return result[:limit]


# A vector query that leaves too few messages after Postgres's filters is asked
# again for this many times as many vectors, up to this many times.
VECTOR_CANDIDATE_GROWTH = 4
VECTOR_CANDIDATE_WIDENINGS = 4
# No query asks for more vectors than this: a widening is clamped to it, and the
# search stops once it has asked for this many. A first query already above it
# is not widened.
VECTOR_CANDIDATE_MAX_TOP_K = 10_000
# The search's final fetch keeps this many seconds of its budget: a widened round
# runs against the deadline minus this, and a widening starts only with at least
# twice this left.
VECTOR_CANDIDATE_MIN_REMAINING_SECONDS = 5.0
# Candidates handed to Postgres at once: each is a bind parameter, and a
# statement takes at most 65,535.
VECTOR_CANDIDATE_BATCH = 10_000
# A time window over at most this many messages names them to the store, which
# then ranks only those in one query.
VECTOR_PREFILTER_MAX = 5_000
# The filters a message vector carries, under the names search takes them by.
_STORE_FILTER_KEYS = {"session_id": "session_name", "peer_id": "peer_name"}
_WORKSPACE_FILTER_KEYS = frozenset({"workspace_id", "workspace_name"})


def _message_ids_in_order(results: Sequence[VectorQueryResult]) -> list[str]:
    """The message IDs of these vectors, nearest first, each once.

    A long message is stored as several vectors (chunks), all carrying its ID.
    """
    seen: dict[str, None] = {}
    for result in results:
        message_id = result.metadata.get("message_id")
        if message_id and message_id not in seen:
            seen[message_id] = None
    return list(seen)


async def vector_message_ids_until_filled(
    query: Callable[[int], Awaitable[list[VectorQueryResult]]],
    keep: Callable[[list[str]], Awaitable[list[str]]],
    *,
    want: int,
    top_k: int,
    budget: SearchBudget | None = None,
) -> list[str]:
    """The nearest message IDs ``keep`` accepts, widening until ``want`` are kept.

    An external vector store applies only the filters its vectors carry (session,
    author); ``keep`` applies the rest (a time window, metadata, deletions) in
    Postgres and returns the IDs it accepts, in order. When it leaves fewer than
    ``want``, ``query`` runs again with ``VECTOR_CANDIDATE_GROWTH`` times the
    ``top_k``. That stops once ``want`` IDs are kept, the store returns fewer
    vectors than asked (it has no more), it has widened
    ``VECTOR_CANDIDATE_WIDENINGS`` times, it has asked for
    ``VECTOR_CANDIDATE_MAX_TOP_K`` vectors, or ``budget`` has less than twice
    ``VECTOR_CANDIDATE_MIN_REMAINING_SECONDS`` left. A widened round (query and
    filtering) is cut off ``VECTOR_CANDIDATE_MIN_REMAINING_SECONDS`` before
    ``budget``'s deadline, which is lowered to that while it runs and restored
    after, so the caller's own fetch still has that time. A widened query that
    fails, such as one above a store's own ``top_k`` limit, that returns fewer
    vectors than the one before it (an adapter can turn a server error into an
    empty reply), or that runs out of time, leaves the IDs the query before it
    kept.

    ``keep`` gets the candidates in batches of at most ``VECTOR_CANDIDATE_BATCH``,
    in order. At most the first ``top_k`` kept IDs are returned, as many as the
    first query could have, so the caller can fetch them in one statement.

    ``query`` is the external call: run it with no database session open, and
    let ``keep`` open its own.
    """
    first_top_k = top_k
    kept: list[str] = []
    returned = 0
    # The budget's deadline once the first round has used it; a widened round runs
    # against this minus the reserve, so the caller's fetch keeps its time.
    full_deadline: float | None = None
    try:
        for widening in range(VECTOR_CANDIDATE_WIDENINGS + 1):
            try:
                if widening == 0 or budget is None or full_deadline is None:
                    results = await query(top_k)
                else:
                    budget.deadline = (
                        full_deadline - VECTOR_CANDIDATE_MIN_REMAINING_SECONDS
                    )
                    results = await asyncio.wait_for(
                        query(top_k),
                        max(budget.deadline - time.monotonic(), 0),
                    )
            except Exception:
                if widening == 0:
                    raise
                logger.warning(
                    "A widened vector query (top_k=%d) failed; keeping the %d"
                    + " messages the query before it found",
                    top_k,
                    len(kept),
                    exc_info=True,
                )
                return kept[:first_top_k]
            if len(results) < returned:
                logger.warning(
                    "A widened vector query (top_k=%d) returned %d vectors, fewer"
                    + " than the %d before it; keeping the %d messages that query"
                    + " found",
                    top_k,
                    len(results),
                    returned,
                    len(kept),
                )
                return kept[:first_top_k]
            returned = len(results)
            ids = _message_ids_in_order(results)
            round_kept: list[str] = []
            try:
                for start in range(0, len(ids), VECTOR_CANDIDATE_BATCH):
                    round_kept += await keep(
                        ids[start : start + VECTOR_CANDIDATE_BATCH]
                    )
            except SearchTimeoutError:
                if widening == 0:
                    raise
                logger.warning(
                    "Filtering a widened vector query (top_k=%d) ran out of time;"
                    + " keeping the %d messages the query before it found",
                    top_k,
                    len(kept),
                )
                return kept[:first_top_k]
            kept = round_kept
            if widening == 0 and budget is not None:
                full_deadline = budget.deadline
            if len(kept) >= want or len(results) < top_k:
                return kept[:first_top_k]
            if top_k >= VECTOR_CANDIDATE_MAX_TOP_K:
                return kept[:first_top_k]
            if (
                full_deadline is not None
                and full_deadline - time.monotonic()
                < 2 * VECTOR_CANDIDATE_MIN_REMAINING_SECONDS
            ):
                return kept[:first_top_k]
            top_k = min(top_k * VECTOR_CANDIDATE_GROWTH, VECTOR_CANDIDATE_MAX_TOP_K)
        return kept[:first_top_k]
    finally:
        if budget is not None and full_deadline is not None:
            budget.deadline = full_deadline


async def _external_semantic_message_ids(
    workspace_name: str,
    embedding_query: list[float],
    limit: int,
    filters: dict[str, Any] | None,
    peer_perspective_name: str | None,
    budget: SearchBudget | None,
    matching: Select[tuple[models.Message]] | None = None,
) -> list[str]:
    """Up to about ``limit`` message IDs from the external vector store, nearest first.

    Every one passes ``filters`` and the peer perspective, so the store's
    candidates are not cut down afterwards by conditions it never saw. When the
    only one the store can't apply is a time window (``created_at``), which the
    messages' time index answers cheaply, and ``matching`` (the messages the
    filters select) holds at most ``VECTOR_PREFILTER_MAX``, the store is given
    those messages' IDs and ranks only them. Otherwise (metadata, a peer
    perspective, a bigger window) the query widens until enough pass.
    """
    if limit <= 0:
        return []

    external_vector_store = get_external_vector_store()
    if external_vector_store is None:
        return []

    namespace = await external_vector_store.get_vector_namespace(
        "message", workspace_name
    )

    vector_filters: dict[str, Any] = {
        store_key: filters[key]
        for key, store_key in _STORE_FILTER_KEYS.items()
        if filters and key in filters
    }
    postgres_only = {
        key
        for key in filters or {}
        if key not in _STORE_FILTER_KEYS and key not in _WORKSPACE_FILTER_KEYS
    }
    if (
        matching is not None
        and peer_perspective_name is None
        and postgres_only == {"created_at"}
    ):
        async with search_db("search.messages.vector_prefilter", budget=budget) as db:
            await bound_search_statement(db)
            named = list(
                dict.fromkeys(
                    (
                        await db.scalars(
                            matching.with_only_columns(models.Message.public_id).limit(
                                VECTOR_PREFILTER_MAX + 1
                            )
                        )
                    ).all()
                )
            )
        if not named:
            return []
        if len(named) <= VECTOR_PREFILTER_MAX:
            vector_filters["message_id"] = {"in": named}

    async def query(top_k: int) -> list[VectorQueryResult]:
        return await external_vector_store.query(
            namespace,
            embedding_query,
            top_k=top_k,
            filters=vector_filters if vector_filters else None,
            include_attributes=["message_id"],
        )

    async def keep(message_ids: list[str]) -> list[str]:
        async with search_db("search.messages.vector_candidates", budget=budget) as db:
            await bound_search_statement(db)
            messages = await fetch_messages_by_ids(db, message_ids, filters)
            if peer_perspective_name:
                await bound_search_statement(db)
                messages = await _filter_by_peer_perspective(
                    db, messages, workspace_name, peer_perspective_name
                )
            return [message.public_id for message in messages]

    # Several vectors (chunks) can belong to one message, hence 3x.
    return await vector_message_ids_until_filled(
        query, keep, want=limit, top_k=limit * 3, budget=budget
    )


async def fetch_messages_by_ids(
    db: AsyncSession,
    message_ids: list[str],
    filters: dict[str, Any] | None = None,
) -> list[models.Message]:
    """Fetch messages by ID and preserve the input ordering."""
    from src.crud.lifecycle import live_message_row

    if not message_ids:
        return []

    stmt = select(models.Message).where(
        models.Message.public_id.in_(message_ids), live_message_row()
    )
    stmt = apply_filter(stmt, models.Message, filters)

    result = await db.execute(stmt)
    messages = {msg.public_id: msg for msg in result.scalars().all()}

    return [messages[msg_id] for msg_id in message_ids if msg_id in messages]


async def _semantic_search_pgvector(
    db: AsyncSession,
    workspace_name: str,
    embedding_query: list[float],
    limit: int,
    filters: dict[str, Any] | None = None,
) -> list[models.Message]:
    """
    Perform semantic message search using pgvector in Postgres.

    Args:
        db: Database session
        workspace_name: Name of the workspace to search in
        embedding_query: Pre-computed embedding for the search query
        limit: Maximum number of results to return
        filters: Optional filters to apply to the message query

    Returns:
        list of messages ordered by semantic similarity
    """
    from src.crud.lifecycle import live_message_row

    distance_expr = models.MessageEmbedding.embedding.cosine_distance(embedding_query)

    stmt = (
        select(models.Message)
        .join(
            models.MessageEmbedding,
            and_(
                models.Message.tenant_id == models.MessageEmbedding.tenant_id,
                models.Message.workspace_name == models.MessageEmbedding.workspace_name,
                models.Message.public_id == models.MessageEmbedding.message_id,
            ),
        )
        .where(models.MessageEmbedding.embedding.isnot(None))
        .where(models.MessageEmbedding.workspace_name == workspace_name)
        .where(live_message_row())
    )

    if filters:
        internal_filters = filters.copy()
        internal_filters["workspace_id"] = workspace_name
        stmt = apply_filter(stmt, models.Message, internal_filters)

    # Oversample because a message with multiple embedding chunks can
    # produce duplicate rows; we deduplicate in Python to preserve HNSW
    # index usage (a DISTINCT ON subquery would prevent the index scan).
    stmt = stmt.order_by(distance_expr).limit(limit * 2)

    result = await db.execute(stmt)
    seen: set[str] = set()
    deduped: list[models.Message] = []
    for msg in result.scalars().all():
        if msg.public_id not in seen:
            seen.add(msg.public_id)
            deduped.append(msg)
    return deduped[:limit]


async def _filter_by_peer_perspective(
    db: AsyncSession,
    messages: list[models.Message],
    workspace_name: str,
    peer_name: str,
) -> list[models.Message]:
    """
    Filter messages by peer perspective (temporal session membership).

    Only keeps messages from sessions where the peer was a member at the time
    the message was created (between joined_at and left_at).

    Args:
        db: Database session
        messages: List of messages to filter
        workspace_name: Name of the workspace
        peer_name: Name of the peer whose perspective to use

    Returns:
        Filtered list of messages
    """
    from src.crud.lifecycle import live_session_peer_row

    if not messages:
        return []

    # Get all session memberships for this peer in this workspace
    session_memberships_query = (
        select(session_peers_table)
        .where(live_session_peer_row())
        .where(session_peers_table.c.tenant_id == models.scoped_tenant_id())
        .where(session_peers_table.c.workspace_name == workspace_name)
        .where(session_peers_table.c.peer_name == peer_name)
    )
    result = await db.execute(session_memberships_query)
    memberships = result.all()

    # Build a lookup of session -> time windows
    session_windows: dict[tuple[str, str, str], list[tuple[Any, Any]]] = {}
    for membership in memberships:
        session_key = (
            membership.tenant_id,
            membership.workspace_name,
            membership.session_name,
        )
        if session_key not in session_windows:
            session_windows[session_key] = []
        session_windows[session_key].append((membership.joined_at, membership.left_at))

    # Filter messages
    filtered_messages: list[models.Message] = []
    for msg in messages:
        session_key = (msg.tenant_id, msg.workspace_name, msg.session_name)
        if session_key not in session_windows:
            continue

        # Check if message was created during any of the peer's active windows in this session
        for joined_at, left_at in session_windows[session_key]:
            if msg.created_at >= joined_at and (
                left_at is None or msg.created_at <= left_at
            ):
                filtered_messages.append(msg)
                break  # Don't add the same message twice

    return filtered_messages


TEXT_MATCH_PAGE_SIZE = 100


def message_text_condition(query: str, *, use_fts: bool) -> ColumnElement[bool]:
    """The inline predicate that matches messages.content against a search query."""
    pattern = f"%{escape_ilike_pattern(query)}%"
    condition: ColumnElement[bool] = models.Message.content.ilike(
        pattern, escape=ILIKE_ESCAPE_CHAR
    )
    if use_fts:
        condition = or_(
            func.to_tsvector("english", models.Message.content).op("@@")(
                func.plainto_tsquery("english", query)
            ),
            condition,
        )
    return condition


@dataclass(frozen=True)
class MessageTextScope:
    """Conditions every row of a message statement meets, which the search
    function applies alongside the text match. ``None`` imposes nothing.

    ``created_from`` and ``created_to`` are inclusive: a strict bound in the
    statement is passed as the inclusive one, which the statement's own filter
    then tightens. ``windows`` are the memberships of a peer whose perspective
    the search takes, as ``(session, joined_at, left_at)``: a message counts
    only if it was written in one of them.
    """

    sessions: list[str] | None = None
    peers: list[str] | None = None
    created_from: datetime | date | str | None = None
    created_to: datetime | date | str | None = None
    windows: list[tuple[str, datetime, datetime | None]] | None = None


def _ungrouped(clause: ColumnElement[Any]) -> ColumnElement[Any]:
    """``clause`` without the parentheses around it."""
    while isinstance(clause, Grouping):
        inner = clause.element
        if not isinstance(inner, ColumnElement):
            break
        clause = inner
    return clause


def _conjuncts(clause: ColumnElement[Any]) -> Iterator[ColumnElement[Any]]:
    """The terms of ``clause`` that every row it admits must satisfy."""
    clause = _ungrouped(clause)
    if isinstance(clause, BooleanClauseList) and clause.operator is operators.and_:
        for term in clause.clauses:
            yield from _conjuncts(term)
    else:
        yield clause


def _bound_value(term: BinaryExpression[Any]) -> Any:
    right = term.right
    if not isinstance(right, BindParameter):
        return None
    return right.effective_value


def _term_scope(term: ColumnElement[Any]) -> MessageTextScope:
    """What one comparison on a messages column requires of every row."""
    if not isinstance(term, BinaryExpression):
        return MessageTextScope()
    column = term.left
    if (
        not isinstance(column, ColumnClause)
        or column.table is not models.Message.__table__
    ):
        return MessageTextScope()
    value = _bound_value(term)
    operator = term.operator
    if column.name in ("session_name", "peer_name"):
        if operator is operators.eq and isinstance(value, str):
            names = [value]
        elif (
            operator is operators.in_op
            and isinstance(value, list | tuple)
            and all(isinstance(v, str) for v in value)  # pyright: ignore[reportUnknownVariableType]
        ):
            names = [str(v) for v in value]  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
        else:
            return MessageTextScope()
        if column.name == "session_name":
            return MessageTextScope(sessions=names)
        return MessageTextScope(peers=names)
    if column.name == "created_at" and isinstance(value, datetime | date | str):
        created_from = (
            value if operator in (operators.ge, operators.gt, operators.eq) else None
        )
        created_to = (
            value if operator in (operators.le, operators.lt, operators.eq) else None
        )
        return MessageTextScope(created_from=created_from, created_to=created_to)
    return MessageTextScope()


def _instant(value: datetime | date | str) -> datetime | None:
    """A time bound as a datetime that can be ordered, or None if it can't be read."""
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            return None
    return None


def _outermost(
    values: list[datetime | date | str | None], *, earliest: bool
) -> datetime | date | str | None:
    """The earliest (or latest) of the bounds, or None when one is missing or
    they can't all be ordered (an unreadable time, or naive beside aware)."""
    instants: list[tuple[datetime, datetime | date | str]] = []
    for value in values:
        instant = _instant(value) if value is not None else None
        if instant is None:
            return None
        instants.append((instant, value))  # pyright: ignore[reportArgumentType]
    if not instants or len({i.tzinfo is None for i, _ in instants}) > 1:
        return None
    chosen = (
        min(instants, key=lambda pair: pair[0])
        if earliest
        else max(instants, key=lambda pair: pair[0])
    )
    return chosen[1]


def _either(branches: list[MessageTextScope]) -> MessageTextScope:
    """What every row of an OR of ``branches`` meets: the union of the sessions or
    authors every branch names, and the span from the earliest start to the latest
    end every branch bounds. A dimension some branch leaves open stays open."""

    def union(lists: list[list[str] | None]) -> list[str] | None:
        if not lists or any(names is None for names in lists):
            return None
        return list(dict.fromkeys(name for names in lists for name in names or []))

    return MessageTextScope(
        sessions=union([b.sessions for b in branches]),
        peers=union([b.peers for b in branches]),
        created_from=_outermost([b.created_from for b in branches], earliest=True),
        created_to=_outermost([b.created_to for b in branches], earliest=False),
    )


def _clause_scope(clause: ColumnElement[Any]) -> MessageTextScope:
    """What every row ``clause`` admits must meet, read from its top-level AND.

    An OR there contributes what all of its branches share (``_either``); a
    condition under NOT, or on another table or an alias of messages, contributes
    nothing. When a column has several such conditions, the first is used.
    """
    sessions: list[str] | None = None
    peers: list[str] | None = None
    created_from: datetime | date | str | None = None
    created_to: datetime | date | str | None = None
    for term in _conjuncts(clause):
        if isinstance(term, BooleanClauseList) and term.operator is operators.or_:
            found = _either([_clause_scope(branch) for branch in term.clauses])
        else:
            found = _term_scope(term)
        sessions = found.sessions if sessions is None else sessions
        peers = found.peers if peers is None else peers
        created_from = found.created_from if created_from is None else created_from
        created_to = found.created_to if created_to is None else created_to
    return MessageTextScope(sessions, peers, created_from, created_to)


def message_text_scope(stmt: Select[Any]) -> MessageTextScope:
    """The session, author and creation-time conditions of ``stmt`` that hold
    for every row it returns (``_clause_scope``)."""
    where = stmt.whereclause
    if where is None:
        return MessageTextScope()
    return _clause_scope(where)


async def perspective_windows(
    db: AsyncSession, workspace_name: str, peer_name: str
) -> list[tuple[str, datetime, datetime | None]]:
    """The live memberships of ``peer_name`` in the workspace, as
    ``(session, joined_at, left_at)``: the windows the ``peer_perspective`` join
    of ``search`` admits messages from."""
    from src.crud.lifecycle import live_session_peer_row

    membership = session_peers_table.c
    rows = await db.execute(
        select(membership.session_name, membership.joined_at, membership.left_at)
        .where(live_session_peer_row())
        .where(membership.tenant_id == models.scoped_tenant_id())
        .where(membership.workspace_name == workspace_name)
        .where(membership.peer_name == peer_name)
        .order_by(membership.session_name, membership.joined_at)
    )
    return [(row[0], row[1], row[2]) for row in rows.all()]


def message_text_page(
    workspace_name: str,
    query: str,
    *,
    use_fts: bool,
    after: tuple[float, datetime, int] | None,
    limit: int,
    scope: MessageTextScope | None = None,
) -> Select[tuple[int, datetime, float]]:
    """One page of ``(id, created_at, rank)`` from ``message_text_search_page``."""
    pattern = f"%{escape_ilike_pattern(query)}%"
    rank, created_at, id_ = after if after is not None else (None, None, None)
    scope = scope or MessageTextScope()
    timestamp = DateTime(timezone=True)
    windows = scope.windows
    page = (
        getattr(func, settings.DB.SCHEMA)
        .message_text_search_page(
            models.scoped_tenant_id(),
            workspace_name,
            query,
            pattern,
            use_fts,
            cast(scope.sessions, ARRAY(TEXT)),
            cast(scope.peers, ARRAY(TEXT)),
            cast(scope.created_from, timestamp),
            cast(scope.created_to, timestamp),
            cast([w[0] for w in windows] if windows is not None else None, ARRAY(TEXT)),
            cast(
                [w[1] for w in windows] if windows is not None else None,
                ARRAY(timestamp),
            ),
            cast(
                [w[2] for w in windows] if windows is not None else None,
                ARRAY(timestamp),
            ),
            cast(rank, Float),
            cast(created_at, timestamp),
            cast(id_, BigInteger),
            cast(limit, Integer),
        )
        .table_valued("id", "created_at", "rank")
    )
    return select(page.c.id, page.c.created_at, page.c.rank)


async def matching_messages(
    db: AsyncSession,
    stmt: Select[tuple[models.Message]],
    workspace_name: str,
    query: str,
    *,
    use_fts: bool,
    limit: int,
    perspective: str | None = None,
) -> list[models.Message]:
    """The first ``limit`` messages of ``stmt`` whose content matches ``query``,
    under row-level security.

    Pages through the search function's matches in rank order, narrowed by the
    conditions ``message_text_scope`` reads from ``stmt``, and keeps the rows
    ``stmt`` admits. ``perspective`` names the peer whose membership windows
    ``stmt`` joins (``search``'s ``peer_perspective``): the pages are narrowed to
    those windows too.
    """
    found: list[models.Message] = []
    after: tuple[float, datetime, int] | None = None
    scope = message_text_scope(stmt)
    if perspective is not None:
        await bound_search_statement(db)
        windows = await perspective_windows(db, workspace_name, perspective)
        member_sessions = list(dict.fromkeys(window[0] for window in windows))
        if scope.sessions is not None:
            member = set(member_sessions)
            member_sessions = [s for s in scope.sessions if s in member]
        if not member_sessions:
            # The join admits no message of a peer that is in no session.
            return []
        scope = replace(scope, sessions=member_sessions, windows=windows)
    while len(found) < limit:
        await bound_search_statement(db)
        page = (
            await db.execute(
                message_text_page(
                    workspace_name,
                    query,
                    use_fts=use_fts,
                    after=after,
                    limit=TEXT_MATCH_PAGE_SIZE,
                    scope=scope,
                )
            )
        ).all()
        if not page:
            break
        position = {row.id: index for index, row in enumerate(page)}
        await bound_search_statement(db)
        rows = (
            await db.execute(stmt.where(models.Message.id.in_(list(position))))
        ).scalars()
        found.extend(sorted(rows, key=lambda m: position[m.id]))
        if len(page) < TEXT_MATCH_PAGE_SIZE:
            break
        last = page[-1]
        after = (last.rank, last.created_at, last.id)
    return found[:limit]


async def _fulltext_search(
    db: AsyncSession,
    query: str,
    stmt: Select[tuple[models.Message]],
    limit: int,
    workspace_name: str | None = None,
    peer_perspective: str | None = None,
) -> list[models.Message]:
    """
    Perform full-text search using PostgreSQL FTS and ILIKE fallback.

    Args:
        db: Database session
        query: Search query
        stmt: Base SQL query conditions
        limit: Maximum number of results to return
        workspace_name: The workspace the statement is scoped to, if known
        peer_perspective: The peer whose membership windows ``stmt`` joins, if any

    Returns:
        list of messages ordered by text search relevance
    """
    # Check if query contains special characters that FTS might not handle well
    has_special_chars = bool(
        re.search(r'[~`!@#$%^&*()_+=\[\]{};\':"\\|,.<>/?-]', query)
    )

    if settings.MULTI_TENANT and workspace_name is not None:
        return await matching_messages(
            db,
            stmt,
            workspace_name,
            query,
            use_fts=not has_special_chars,
            limit=limit,
            perspective=peer_perspective,
        )

    if has_special_chars:
        # For queries with special characters, use exact string matching (ILIKE)
        search_condition = message_text_condition(query, use_fts=False)
        fulltext_query = stmt.where(search_condition).order_by(
            models.Message.created_at.desc()
        )
    else:
        # For natural language queries, use full text search with ranking
        combined_condition = message_text_condition(query, use_fts=True)

        fulltext_query = stmt.where(combined_condition).order_by(
            # Order by FTS relevance first, then by creation time
            func.coalesce(
                func.ts_rank(
                    func.to_tsvector("english", models.Message.content),
                    func.plainto_tsquery("english", query),
                ),
                0,
            ).desc(),
            models.Message.created_at.desc(),
        )

    fulltext_query = fulltext_query.limit(limit)

    await bound_search_statement(db)
    result = await db.execute(fulltext_query)
    return list(result.scalars().all())


async def search(
    query: str,
    *,
    filters: dict[str, Any] | None = None,
    limit: int = 10,
) -> list[models.Message]:
    """
    Search across message content using a hybrid approach with Reciprocal Rank Fusion (RRF).

    This function combines semantic search and full-text search results using RRF when both
    are available, providing better search results than either method alone.

    Args:
        query: Search query to match against message content
        filters: Optional filters to scope search (must include workspace_id for semantic search).
            Special filter 'peer_perspective' will search across all messages from sessions that the peer is/was a member of,
            filtered by the time window when they were actually in the session.
        limit: Maximum number of results to return

    Returns:
        list of messages that match the search query, ordered by RRF relevance or individual search relevance

    Raises:
        ValidationException: If query exceeds maximum token limit for embeddings
    """
    from src.crud.lifecycle import live_message_row, live_session_peer_row

    # Base query conditions
    stmt = select(models.Message).where(live_message_row())

    # Handle special peer_perspective filter
    peer_perspective_name: str | None = None
    if filters and "peer_perspective" in filters:
        peer_perspective_name = filters["peer_perspective"]
        # Remove from filters dict so apply_filter doesn't try to handle it
        filters = {k: v for k, v in filters.items() if k != "peer_perspective"}
        # Safety: peer_perspective must be scoped to a workspace
        if not filters or (
            "workspace_id" not in filters and "workspace_name" not in filters
        ):
            raise ValidationException(
                "peer_perspective requires a workspace scope (workspace_id or workspace_name)."
            )

        # Join with session_peers_table to get messages from sessions the peer was in
        # Only include messages created during the time window the peer was active
        stmt = stmt.join(
            session_peers_table,
            and_(
                models.Message.tenant_id == session_peers_table.c.tenant_id,
                models.Message.session_name == session_peers_table.c.session_name,
                models.Message.workspace_name == session_peers_table.c.workspace_name,
                models.Message.created_at >= session_peers_table.c.joined_at,
                or_(
                    session_peers_table.c.left_at.is_(None),
                    models.Message.created_at <= session_peers_table.c.left_at,
                ),
            ),
        ).where(
            session_peers_table.c.tenant_id == models.scoped_tenant_id(),
            session_peers_table.c.peer_name == peer_perspective_name,
            live_session_peer_row(),
        )

    stmt = apply_filter(stmt, models.Message, filters)

    workspace_name: str | None = None
    if filters:
        workspace_value = filters.get("workspace_id") or filters.get("workspace_name")
        if isinstance(workspace_value, str):
            workspace_name = workspace_value

    semantic_limit = limit * 4 if peer_perspective_name else limit * 2
    query_embedding: list[float] | None = None
    budget: SearchBudget | None = None
    semantic_message_ids: list[str] | None = None

    if settings.EMBED_MESSAGES and isinstance(workspace_name, str):
        try:
            with embedding_call_purpose(
                EmbeddingCallPurpose.SEARCH_MESSAGES.value,
                workspace_name=workspace_name,
                parent_category="api",
            ):
                query_embedding = await embedding_client.embed(query)
        except EmbeddingTokenLimitError as e:
            raise ValidationException(
                f"Query exceeds maximum token limit of {settings.EMBEDDING.MAX_INPUT_TOKENS}."
            ) from e

        if not _uses_pgvector_message_search():
            budget = search_budget()
            semantic_message_ids = await _external_semantic_message_ids(
                workspace_name,
                query_embedding,
                semantic_limit,
                filters,
                peer_perspective_name,
                budget,
                matching=stmt,
            )

    async def _run_search(active_db: AsyncSession) -> list[models.Message]:
        search_results: list[list[models.Message]] = []

        if (
            settings.EMBED_MESSAGES
            and isinstance(workspace_name, str)
            and query_embedding is not None
        ):
            if _uses_pgvector_message_search():
                await bound_search_statement(active_db)
                semantic_results = await _semantic_search_pgvector(
                    db=active_db,
                    workspace_name=workspace_name,
                    embedding_query=query_embedding,
                    limit=semantic_limit,
                    filters=filters,
                )
            else:
                await bound_search_statement(active_db)
                semantic_results = await fetch_messages_by_ids(
                    db=active_db,
                    message_ids=semantic_message_ids or [],
                    filters=filters,
                )

            if peer_perspective_name:
                await bound_search_statement(active_db)
                semantic_results = await _filter_by_peer_perspective(
                    active_db,
                    semantic_results,
                    workspace_name,
                    peer_perspective_name,
                )

            search_results.append(semantic_results)

        fulltext_results = await _fulltext_search(
            db=active_db,
            query=query,
            stmt=stmt,
            limit=limit * 2,
            workspace_name=workspace_name,
            peer_perspective=peer_perspective_name,
        )
        search_results.append(fulltext_results)

        if len(search_results) > 1:
            return reciprocal_rank_fusion(*search_results, limit=limit)
        if len(search_results) == 1:
            return search_results[0][:limit]
        return []

    async with search_db("search.messages", budget=budget) as managed_db:
        combined_results = await _run_search(managed_db)
        for message in combined_results:
            managed_db.expunge(message)
        return combined_results
