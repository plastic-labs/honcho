import asyncio
import datetime
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from logging import getLogger
from typing import Any, Literal, cast

from sqlalchemy import delete, literal, or_, select, tuple_, union_all, update
from sqlalchemy.engine import CursorResult
from sqlalchemy.exc import DBAPIError, IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql import Select
from sqlalchemy.sql.functions import func

from src import models, schemas
from src.config import settings
from src.crud.collection import (
    get_or_create_collection,
    record_explicit_documents,
)
from src.crud.deletion_plan import (
    conclusion_pairs,
    lock_conclusion_closure,
    require_deletable_conclusion,
    soft_delete_conclusions,
)
from src.crud.dream_history import (
    CreatedConclusion,
    DreamHistoryTarget,
    RemovedConclusion,
    erase_conclusion_history,
    record_created,
    record_removed,
)
from src.crud.ingest_fence import take_workspace_fence
from src.crud.lifecycle import live_document_row, live_message_row
from src.crud.peer import (
    exclude_scope_observers,
    get_peer,
    reject_scope_observed,
)
from src.crud.peer_card import clear_peer_cards
from src.crud.session import get_session
from src.dependencies import tracked_db
from src.embedding_client import EmbeddingTokenLimitError, embedding_client
from src.exceptions import (
    ResourceNotFoundException,
    ValidationException,
    VectorNamespaceUnresolved,
    VectorStoreError,
)
from src.utils.filter import apply_filter
from src.utils.representation import flatten_message_ids
from src.vector_store import (
    VectorRecord,
    VectorStore,
    get_external_vector_store,
)
from src.vector_store.tenant_namespace import prefix_for_tenant

logger = getLogger(__name__)


def build_source_links(
    source_ids: list[str] | None, workspace_name: str
) -> list[models.DocumentSource]:
    """Convert an LLM-provided source_ids list to DocumentSource rows.

    Dedupes (the PK is (derived_id, source_id)) and drops entries that are
    not shaped like document IDs — the model occasionally emits timestamps
    or numeric refs under schema pressure.
    """
    if not source_ids:
        return []
    return [
        models.DocumentSource(source_id=sid, position=i, workspace_name=workspace_name)
        for i, sid in enumerate(dict.fromkeys(source_ids))
        if models.SOURCE_ID_RE.match(sid)
    ]


def build_source_message_links(
    message_ids: list[str] | None, workspace_name: str
) -> list[models.ConclusionSourceMessage]:
    """Convert cited message public ids to ConclusionSourceMessage rows, deduped."""
    if not message_ids:
        return []
    return [
        models.ConclusionSourceMessage(
            message_id=mid, position=i, workspace_name=workspace_name
        )
        for i, mid in enumerate(dict.fromkeys(message_ids))
        if models.SOURCE_ID_RE.match(mid)
    ]


def _merge_citations(
    first: list[str] | None, incoming: list[str] | None
) -> list[str] | None:
    """Union two citation lists, keeping first-seen order; None when both empty."""
    return list(dict.fromkeys([*(first or []), *(incoming or [])])) or None


def get_all_documents(
    workspace_name: str,
    *,
    observer: str,
    observed: str,
    filters: dict[str, Any] | None = None,
    reverse: bool = False,
    limit: int | None = None,
) -> Select[tuple[models.Document]]:
    """
    Get all documents in a collection.

    Returns a Select query for pagination support via apaginate().
    Results are ordered by created_at timestamp.

    Args:
        workspace_name: Name of the workspace
        observer: Name of the observing peer
        observed: Name of the observed peer
        filters: Optional filters to apply
        reverse: Whether to reverse the order (oldest first)

    Returns:
        Select query for documents
    """
    stmt = (
        select(models.Document)
        .where(models.Document.tenant_id == models.scoped_tenant_id())
        .where(models.Document.workspace_name == workspace_name)
        .where(models.Document.observer == observer)
        .where(models.Document.observed == observed)
        .where(live_document_row(workspace_name))
    )

    # Apply additional filters if provided
    stmt = apply_filter(stmt, models.Document, filters)

    # Order by created_at (newest first by default)
    if reverse:
        stmt = stmt.order_by(models.Document.created_at.asc())
    else:
        stmt = stmt.order_by(models.Document.created_at.desc())

    if limit is not None:
        stmt = stmt.limit(limit)

    return stmt


def get_documents_with_filters(
    workspace_name: str,
    *,
    filters: dict[str, Any] | None = None,
    reverse: bool = False,
) -> Select[tuple[models.Document]]:
    """
    Get all documents using custom filters.

    Returns a Select query for pagination support via apaginate().
    Results are ordered by created_at timestamp. Documents whose observer is a
    scope peer are left out (see ``exclude_scope_observers``).

    Args:
        workspace_name: Name of the workspace
        filters: Optional filters to apply
        reverse: Whether to reverse the order (oldest first)

    Returns:
        Select query for documents
    """
    stmt = (
        select(models.Document)
        .where(models.Document.tenant_id == models.scoped_tenant_id())
        .where(models.Document.workspace_name == workspace_name)
        .where(live_document_row(workspace_name))
    )
    stmt = exclude_scope_observers(stmt, models.Document.observer, workspace_name)

    # Apply additional filters if provided
    stmt = apply_filter(stmt, models.Document, filters)

    # created_at is the transaction timestamp, so documents created in the
    # same batch share it -- id keeps pagination deterministic.
    if reverse:
        stmt = stmt.order_by(models.Document.created_at.asc(), models.Document.id.asc())
    else:
        stmt = stmt.order_by(
            models.Document.created_at.desc(), models.Document.id.desc()
        )

    return stmt


async def get_explicit_sessions(
    db: AsyncSession,
    workspace_name: str,
    *,
    observer: str,
    observed: str,
) -> list[models.Session]:
    """The live sessions a collection's explicit conclusions came from.

    The deriver formed those under each session's opt-outs, so these are the
    sessions whose messages already reached this collection.

    Args:
        db: Database session
        workspace_name: Name of the workspace
        observer: The collection's observer
        observed: The collection's observed peer

    Returns:
        The sessions, by name.
    """
    sources = (
        select(models.Document.session_name)
        .where(
            live_document_row(workspace_name),
            models.Document.observer == observer,
            models.Document.observed == observed,
            models.Document.level == "explicit",
            models.Document.session_name.is_not(None),
        )
        .distinct()
        .subquery()
    )
    stmt = (
        select(models.Session)
        .join(sources, models.Session.name == sources.c.session_name)
        .where(
            models.Session.tenant_id == models.scoped_tenant_id(),
            models.Session.workspace_name == workspace_name,
        )
        .order_by(models.Session.name)
    )
    result = await db.execute(stmt)
    return list(result.scalars())


async def query_documents_recent(
    db: AsyncSession,
    workspace_name: str,
    *,
    observer: str,
    observed: str,
    limit: int = 10,
    session_name: str | None = None,
) -> Sequence[models.Document]:
    """
    Query most recent documents.

    Args:
        db: Database session
        workspace_name: Name of the workspace
        observer: Name of the observing peer
        observed: Name of the observed peer
        limit: Maximum number of documents to return
        session_name: Optional session name to filter by

    Returns:
        Sequence of documents ordered by created_at descending
    """
    stmt = select(models.Document).where(
        models.Document.tenant_id == models.scoped_tenant_id(),
        models.Document.workspace_name == workspace_name,
        models.Document.observer == observer,
        models.Document.observed == observed,
        live_document_row(workspace_name),
    )

    if session_name is not None:
        stmt = stmt.where(models.Document.session_name == session_name)

    stmt = stmt.order_by(models.Document.created_at.desc()).limit(limit)

    result = await db.execute(stmt)
    return result.scalars().all()


@dataclass(frozen=True)
class DocumentLevelSummary:
    """Live conclusion counts for one observer/observed pair."""

    counts_by_level: dict[str, int]
    earliest: datetime.datetime | None
    latest: datetime.datetime | None


async def summarize_documents_by_level(
    db: AsyncSession,
    workspace_name: str,
    *,
    observer: str,
    observed: str,
) -> DocumentLevelSummary:
    """Count live documents per level and the span of their creation times."""
    stmt = (
        select(
            models.Document.level,
            func.count(models.Document.id),
            func.min(models.Document.created_at),
            func.max(models.Document.created_at),
        )
        .where(
            models.Document.workspace_name == workspace_name,
            models.Document.observer == observer,
            models.Document.observed == observed,
            live_document_row(workspace_name),
        )
        .group_by(models.Document.level)
    )
    rows = (await db.execute(stmt)).all()
    counts: dict[str, int] = {}
    earliest: datetime.datetime | None = None
    latest: datetime.datetime | None = None
    for level, count, level_min, level_max in rows:
        counts[str(level)] = int(count)
        if level_min is not None and (earliest is None or level_min < earliest):
            earliest = level_min
        if level_max is not None and (latest is None or level_max > latest):
            latest = level_max
    return DocumentLevelSummary(
        counts_by_level=counts, earliest=earliest, latest=latest
    )


async def query_explicit_documents_after(
    db: AsyncSession,
    workspace_name: str,
    *,
    observer: str,
    observed: str,
    after: tuple[datetime.datetime, str] | None,
    since: datetime.datetime | None,
    limit: int,
) -> tuple[Sequence[models.Document], int]:
    """Live explicit documents past a position, oldest first, plus their total.

    `after` is a `(created_at, id)` keyset position; documents strictly past it
    are returned. Without it, `since` (if given) bounds `created_at` instead.
    Ordering ends in `id`, so documents sharing a timestamp are neither skipped
    nor repeated when the caller pages forward from the last one returned.

    `created_at` is the start of the inserting transaction (`now()`), not its
    commit, so a slow writer can commit a document behind a position a caller
    has already paged past, and it is never returned. The document is still in
    memory; it just never appears in a page.
    """
    conditions = [
        models.Document.workspace_name == workspace_name,
        models.Document.observer == observer,
        models.Document.observed == observed,
        models.Document.level == "explicit",
        live_document_row(workspace_name),
    ]
    if after is not None:
        conditions.append(
            tuple_(models.Document.created_at, models.Document.id)
            > tuple_(literal(after[0]), literal(after[1]))
        )
    elif since is not None:
        conditions.append(models.Document.created_at > since)

    total = int(
        await db.scalar(select(func.count(models.Document.id)).where(*conditions)) or 0
    )
    if total == 0:
        return [], 0
    stmt = (
        select(models.Document)
        .where(*conditions)
        .order_by(models.Document.created_at, models.Document.id)
        .limit(limit)
    )
    return (await db.execute(stmt)).scalars().all(), total


async def query_documents_most_derived(
    db: AsyncSession,
    workspace_name: str,
    *,
    observer: str,
    observed: str,
    limit: int = 10,
) -> Sequence[models.Document]:
    """
    Query documents sorted by times_derived (most reinforced first).

    Args:
        db: Database session
        workspace_name: Name of the workspace
        observer: Name of the observing peer
        observed: Name of the observed peer
        limit: Maximum number of documents to return

    Returns:
        Sequence of documents ordered by times_derived descending,
        ties broken by created_at descending (most recent first)
    """
    stmt = (
        select(models.Document)
        .where(
            models.Document.tenant_id == models.scoped_tenant_id(),
            models.Document.workspace_name == workspace_name,
            models.Document.observer == observer,
            models.Document.observed == observed,
            live_document_row(workspace_name),
        )
        .order_by(
            models.Document.times_derived.desc(),
            models.Document.created_at.desc(),
            # created_at is the transaction timestamp, so documents created in
            # the same batch share it -- id keeps the order deterministic.
            models.Document.id,
        )
        .limit(limit)
    )

    result = await db.execute(stmt)
    return result.scalars().all()


def _uses_pgvector() -> bool:
    """Check whether queries should go through pgvector (DB-only) path."""
    return (
        settings.VECTOR_STORE.TYPE == "pgvector" or not settings.VECTOR_STORE.MIGRATED
    )


# Shared by is_rejected_duplicate and create_documents candidate resolution.
_SEMANTIC_DUP_MAX_DISTANCE = 0.05
_SEMANTIC_DUP_TOP_K = 1
_SEMANTIC_CANDIDATE_CONCURRENCY = 8


def _semantic_dup_filters(doc: schemas.DocumentCreate) -> dict[str, Any] | None:
    """Merge scope for semantic dedup: never across levels, never across
    sessions for explicit documents. None when the document has no valid
    merge partner (session-less explicit)."""
    filters: dict[str, Any] = {"level": doc.level}
    if doc.level == "explicit":
        if doc.session_name is None:
            return None
        filters["session_name"] = doc.session_name
    return filters


def _matches_semantic_dup_filters(
    document: models.Document, filters: dict[str, Any]
) -> bool:
    """In-Python mirror of ``_semantic_dup_filters`` applied as SQL.

    Used when candidates were prefetched for a whole batch and so could not be
    narrowed per document in the query itself. Only the equality filters
    ``_semantic_dup_filters`` produces are supported.
    """
    return all(getattr(document, key) == value for key, value in filters.items())


async def query_external_vector_document_ids(
    workspace_name: str,
    observer: str,
    observed: str,
    embedding: list[float],
    top_k: int = 5,
    max_distance: float | None = None,
    filters: dict[str, Any] | None = None,
) -> list[str] | None:
    """Query external vector store for document IDs sorted by similarity.

    No DB session needed — safe to call outside a tracked_db scope.

    Returns:
        Ordered list of document IDs on the external-store path,
        empty list when the external store has no results,
        or None when the pgvector (DB-only) path should be used instead.
    """
    if _uses_pgvector():
        return None

    if top_k <= 0:
        return []

    external_vector_store = get_external_vector_store()
    if external_vector_store is None:
        return []

    namespace = await external_vector_store.get_vector_namespace(
        "document", workspace_name, observer, observed
    )

    vector_filters: dict[str, Any] = {}
    if filters:
        for key in ["level", "session_name"]:
            if key in filters:
                vector_filters[key] = filters[key]

    vector_results = await external_vector_store.query(
        namespace,
        embedding,
        top_k=top_k,
        max_distance=max_distance,
        filters=vector_filters if vector_filters else None,
        include_attributes=False,
    )

    if not vector_results:
        return []

    return [result.id for result in vector_results]


async def fetch_documents_by_ids(
    db: AsyncSession,
    workspace_name: str,
    observer: str,
    observed: str,
    document_ids: list[str],
    filters: dict[str, Any] | None = None,
) -> list[models.Document]:
    """Fetch documents by IDs, preserving input order. DB-only operation."""
    if not document_ids:
        return []

    stmt = (
        select(models.Document)
        .where(models.Document.workspace_name == workspace_name)
        .where(models.Document.observer == observer)
        .where(models.Document.observed == observed)
        .where(live_document_row(workspace_name))
        .where(models.Document.id.in_(document_ids))
    )
    stmt = apply_filter(stmt, models.Document, filters)

    result = await db.execute(stmt)
    documents = {doc.id: doc for doc in result.scalars().all()}

    return [documents[doc_id] for doc_id in document_ids if doc_id in documents]


async def _query_documents_pgvector(
    db: AsyncSession,
    workspace_name: str,
    observer: str,
    observed: str,
    embedding: list[float],
    filters: dict[str, Any] | None,
    max_distance: float | None,
    top_k: int,
) -> list[models.Document]:
    """pgvector similarity search — pure DB operation."""
    stmt = (
        select(models.Document)
        .where(models.Document.workspace_name == workspace_name)
        .where(models.Document.observer == observer)
        .where(models.Document.observed == observed)
        .where(models.Document.embedding.isnot(None))
        .where(live_document_row(workspace_name, peer_pair=(observer, observed)))
    )

    if max_distance is not None:
        stmt = stmt.where(
            models.Document.embedding.cosine_distance(embedding) <= max_distance
        )

    stmt = apply_filter(stmt, models.Document, filters)
    stmt = stmt.order_by(models.Document.embedding.cosine_distance(embedding)).limit(
        top_k
    )

    result = await db.execute(stmt)
    return list(result.scalars().all())


async def query_documents(
    db: AsyncSession | None,
    workspace_name: str,
    query: str,
    *,
    observer: str,
    observed: str,
    filters: dict[str, Any] | None = None,
    max_distance: float | None = None,
    top_k: int = 5,
    embedding: list[float] | None = None,
) -> Sequence[models.Document]:
    """
    Query documents using semantic similarity.

    When *db* is provided the caller owns the session lifetime.  When *db* is
    ``None`` the function opens (and closes) its own short-lived session so that
    no DB connection is held during external vector-store calls.

    Args:
        db: Database session, or None to let the function manage its own
        workspace_name: Name of the workspace
        query: Search query text
        observer: Name of the observing peer
        observed: Name of the observed peer
        filters: Optional filters to apply at vector store level (supports: level, session_name)
        max_distance: Maximum cosine distance for results
        top_k: Number of results to return
        embedding: Optional pre-computed embedding for the query (avoids extra API call if possible)

    Returns:
        Sequence of matching documents
    """
    if top_k <= 0:
        return []

    # Use provided embedding or generate one
    if embedding is None:
        try:
            embedding = await embedding_client.embed(query)
        except EmbeddingTokenLimitError as e:
            raise ValidationException(
                "Query exceeds maximum token limit of "
                + f"{settings.EMBEDDING.MAX_INPUT_TOKENS}."
            ) from e

    if _uses_pgvector():
        # pgvector path — pure DB, open a short session if none provided
        if db is not None:
            return await _query_documents_pgvector(
                db,
                workspace_name,
                observer,
                observed,
                embedding,
                filters,
                max_distance,
                top_k,
            )
        async with tracked_db("query_documents.pgvector", read_only=True) as managed_db:
            docs = await _query_documents_pgvector(
                managed_db,
                workspace_name,
                observer,
                observed,
                embedding,
                filters,
                max_distance,
                top_k,
            )
            for doc in docs:
                managed_db.expunge(doc)
            return docs

    # External vector store — network call first, DB only for the ID fetch
    document_ids = await query_external_vector_document_ids(
        workspace_name=workspace_name,
        observer=observer,
        observed=observed,
        embedding=embedding,
        top_k=top_k,
        max_distance=max_distance,
        filters=filters,
    )

    if not document_ids:
        return []

    if db is not None:
        return await fetch_documents_by_ids(
            db=db,
            workspace_name=workspace_name,
            observer=observer,
            observed=observed,
            document_ids=document_ids,
            filters=filters,
        )
    async with tracked_db("query_documents.fetch", read_only=True) as managed_db:
        docs = await fetch_documents_by_ids(
            db=managed_db,
            workspace_name=workspace_name,
            observer=observer,
            observed=observed,
            document_ids=document_ids,
            filters=filters,
        )
        for doc in docs:
            managed_db.expunge(doc)
        return docs


def _normalize_content(content: str) -> str:
    """Normalize document content for exact-match deduplication.

    Content is compared after trimming surrounding whitespace and lowercasing

    The SQL filter in ``create_documents`` must stay in sync with this:
    ``lower(regexp_replace(content, '^\\s+|\\s+$', '', 'g'))``. Postgres'
    ``trim()`` only strips spaces, so a regex is used to match Python's
    ``str.strip()`` across all whitespace.
    """
    return content.strip().lower()


def _dedup_key(
    content: str, level: str, session_name: str | None
) -> tuple[str, str, str | None]:
    """Build the exact-match dedup key for a document.

    Dedup never crosses levels: a same-content document at a different level is
    a different kind of record (an explicit fact is not interchangeable with a
    deductive conclusion that happens to share its text).

    For **explicit** documents dedup additionally never crosses sessions.
    Explicit documents are session-pure records of what was derived from that
    session's messages — the Scopes copy-by-session model depends on this — so
    a repeat of the same fact in a different session must produce a new
    document in that session rather than reinforce another session's row.
    Derived levels (deductive/inductive/contradiction) are consolidations and
    may still dedup across sessions.
    """
    return (
        _normalize_content(content),
        level,
        session_name if level == "explicit" else None,
    )


@dataclass(frozen=True, slots=True)
class _DocumentRowOp:
    kind: Literal["reinforce", "replace"]
    document_id: str
    incoming_times_derived: int = 1
    # When a reinforce skipped insert and the locked target is gone/deleted,
    # insert this document instead of dropping it.
    fallback_document: schemas.DocumentCreate | None = None


@dataclass
class CreateDocumentsResult:
    created_documents: list[schemas.DocumentCreate] = field(default_factory=list)
    exact_dup_in_batch_count: int = 0
    exact_dup_existing_count: int = 0
    semantic_dup_rejected_count: int = 0
    semantic_dup_replaced_count: int = 0
    on_commit: Callable[[], Awaitable[None]] | None = field(default=None, repr=False)

    async def post_commit(self) -> None:
        """Sync the created documents' vectors. Call only after committing."""
        if self.on_commit is not None:
            await self.on_commit()


async def create_documents(
    db: AsyncSession,
    documents: list[schemas.DocumentCreate],
    workspace_name: str,
    *,
    observer: str,
    observed: str,
    deduplicate: bool = False,
    history: DreamHistoryTarget | None = None,
) -> CreateDocumentsResult:
    """
    Create multiple documents with optional duplicate detection.

    Stages the documents in the caller's transaction and does not commit. The
    caller commits, then runs ``post_commit()`` on the result, which stores the
    embeddings in the external vector store (or marks the rows synced under
    pgvector) and records their sync state in its own transaction.

    The ``deduplicate`` flag additionally enables semantic (cosine-similarity)
    dedup for documents that survive the exact deduplication check. Candidates
    for the whole batch are resolved in one pass before the loop.

    Args:
        db: Database session
        documents: List of document creation schemas
        workspace_name: Name of the workspace
        observer: Name of the observing peer
        observed: Name of the observed peer
        deduplicate: Enable semantic duplicate detection
        history: When set, record the created conclusions, and the existing
            ones that semantic dedup replaced, to this dream run in the same
            transaction

    Returns:
        The DocumentCreate schemas that were actually inserted (excludes
        duplicates and failures), the dedup counts, and the vector sync to run
        after the caller commits.
    """
    honcho_documents: list[models.Document] = []
    accepted_documents: list[schemas.DocumentCreate] = []
    # (document_model, embedding) pairs for the vector sync after the caller commits
    docs_with_embeddings: list[tuple[models.Document, list[float]]] = []

    # Resolve semantic dup candidates for the whole batch up front, then load
    # every candidate row in one query. The per-document decision in the loop
    # below is pure Python, so dedup costs a fixed number of round trips rather
    # than one similarity query per document.
    semantic_candidate_ids: list[list[str]] = [[] for _ in documents]
    semantic_candidates_by_id: dict[str, models.Document] = {}
    if deduplicate:
        if _uses_pgvector():
            try:
                semantic_candidate_ids = await _pgvector_dup_candidates(
                    db,
                    documents,
                    workspace_name,
                    observer=observer,
                    observed=observed,
                )
            except SQLAlchemyError:
                # Dead transaction: continuing would cascade PendingRollbackErrors.
                await db.rollback()
                raise
        else:
            # External store: resolve before the first DB statement so no
            # connection is held open across the network calls.
            resolve_sem = asyncio.Semaphore(_SEMANTIC_CANDIDATE_CONCURRENCY)

            async def _resolve_candidates(
                index: int, doc: schemas.DocumentCreate
            ) -> None:
                filters = _semantic_dup_filters(doc)
                if filters is None or not doc.embedding:
                    return
                async with resolve_sem:
                    try:
                        ids = await query_external_vector_document_ids(
                            workspace_name=workspace_name,
                            observer=observer,
                            observed=observed,
                            embedding=doc.embedding,
                            top_k=_SEMANTIC_DUP_TOP_K,
                            max_distance=_SEMANTIC_DUP_MAX_DISTANCE,
                            filters=filters,
                        )
                    except Exception:
                        logger.exception(
                            "External semantic-candidate resolve failed for %s/%s/%s",
                            workspace_name,
                            observer,
                            observed,
                        )
                        return
                    semantic_candidate_ids[index] = ids or []

            await asyncio.gather(
                *(_resolve_candidates(i, doc) for i, doc in enumerate(documents))
            )

        try:
            semantic_candidates_by_id = await _fetch_dup_candidates_by_id(
                db,
                semantic_candidate_ids,
                workspace_name,
                observer=observer,
                observed=observed,
            )
        except SQLAlchemyError:
            await db.rollback()
            raise

    # exact-content dedup (independent of `deduplicate`): pre-fetch
    # existing live documents whose normalized content matches anything in this
    # batch, scoped to (workspace, observer, observed). The SQL normalization must
    # mirror _normalize_content. Matching is further scoped per-document by
    # level (always) and session (for explicit documents) via _dedup_key.
    batch_normalized: set[str] = {_normalize_content(d.content) for d in documents}
    existing_by_key: dict[tuple[str, str, str | None], models.Document] = {}
    if batch_normalized:
        # The `normalized_content_sql.in_(...)` filter below narrows to the
        # (workspace, observer, observed) partition via the single-column indexes,
        # then evaluates lower(regexp_replace(...)) per row.
        # TODO: add a partial expression index matching
        # this filter exactly
        #     CREATE INDEX ix_documents_normalized_content
        #     ON documents (
        #         workspace_name,
        #         observer,
        #         observed,
        #         (lower(regexp_replace(content, '^\s+|\s+$', '', 'g')))
        #     )
        #     WHERE deleted_at IS NULL;
        normalized_content_sql = func.lower(
            func.regexp_replace(models.Document.content, r"^\s+|\s+$", "", "g")
        )
        existing_result = await db.execute(
            select(models.Document).where(
                models.Document.workspace_name == workspace_name,
                models.Document.observer == observer,
                models.Document.observed == observed,
                models.Document.deleted_at.is_(None),
                normalized_content_sql.in_(batch_normalized),
            )
        )
        for existing_doc in existing_result.scalars():
            # If multiple historical rows share a dedup key, reinforcing
            # one is sufficient; keep the first.
            existing_by_key.setdefault(
                _dedup_key(
                    existing_doc.content,
                    existing_doc.level,
                    existing_doc.session_name,
                ),
                existing_doc,
            )

    # First document seen per dedup key, so exact duplicates within a single
    # inference call collapse to one document. A collapsed duplicate's
    # citations fold into the first one, and into its pending row if any.
    first_in_batch: dict[tuple[str, str, str | None], schemas.DocumentCreate] = {}
    pending_by_key: dict[tuple[str, str, str | None], models.Document] = {}
    # Existing row id -> the incoming document replacing it, by its dedup key.
    replaced_by: dict[
        str, tuple[schemas.DocumentCreate, tuple[str, str, str | None]]
    ] = {}
    row_ops: list[_DocumentRowOp] = []
    pending_times_derived: dict[str, int] = {}

    exact_dup_existing_count = 0
    exact_dup_in_batch_count = 0
    semantic_dup_rejected_count = 0
    semantic_dup_replaced_count = 0
    for index, doc in enumerate(documents):
        try:
            # Session-purity invariant: an explicit document must always carry
            # the session it was derived from. Refuse to write session-less
            # explicit documents rather than silently minting global explicit
            # memory (the Scopes copy-by-session model depends on explicit
            # documents staying session-pure).
            if doc.level == "explicit" and doc.session_name is None:
                logger.error(
                    "Refusing to create explicit document without session_name in %s/%s/%s (session-purity invariant): %r",
                    workspace_name,
                    observer,
                    observed,
                    doc.content[:80],
                )
                continue

            dedup_key = _dedup_key(doc.content, doc.level, doc.session_name)

            # Exact-match dedup, always on:
            # 1) collapse exact duplicates within this batch (drop silently).
            first_doc = first_in_batch.get(dedup_key)
            if first_doc is not None:
                exact_dup_in_batch_count += 1
                first_doc.source_message_ids = _merge_citations(
                    first_doc.source_message_ids, doc.source_message_ids
                )
                pending_doc = pending_by_key.get(dedup_key)
                if pending_doc is not None:
                    # Same validation as the first insert: a malformed id
                    # would fail the check constraints and the whole batch.
                    pending_doc.source_message_links = build_source_message_links(
                        first_doc.source_message_ids, workspace_name
                    )
                continue
            first_in_batch[dedup_key] = doc

            # 2) drop exact duplicates of an existing live document, recording
            #    the re-derivation as reinforcement on the existing row.
            existing_match = existing_by_key.get(dedup_key)
            if existing_match is not None:
                current_td = pending_times_derived.get(
                    existing_match.id, existing_match.times_derived
                )
                pending_times_derived[existing_match.id] = max(
                    current_td + 1, doc.times_derived
                )
                row_ops.append(
                    _DocumentRowOp(
                        "reinforce",
                        existing_match.id,
                        doc.times_derived,
                        fallback_document=doc,
                    )
                )
                exact_dup_existing_count += 1
                continue

            if deduplicate:
                duplicate_result, existing_dup = _resolve_semantic_dup(
                    doc,
                    semantic_candidate_ids[index],
                    semantic_candidates_by_id,
                )
                if (
                    duplicate_result is SemanticRejectionResult.REPLACED_EXISTING
                    and existing_dup is not None
                ):
                    current_td = pending_times_derived.get(
                        existing_dup.id, existing_dup.times_derived
                    )
                    doc.times_derived = max(doc.times_derived, current_td + 1)
                    pending_times_derived[existing_dup.id] = doc.times_derived
                    # The replacement inherits the replaced row's citations,
                    # as it inherits its derivation count.
                    doc.source_message_ids = _merge_citations(
                        existing_dup.source_message_ids, doc.source_message_ids
                    )
                    row_ops.append(_DocumentRowOp("replace", existing_dup.id))
                    replaced_by.setdefault(existing_dup.id, (doc, dedup_key))
                    semantic_dup_replaced_count += 1
                elif (
                    duplicate_result is SemanticRejectionResult.REJECTED
                    and existing_dup is not None
                ):
                    current_td = pending_times_derived.get(
                        existing_dup.id, existing_dup.times_derived
                    )
                    pending_times_derived[existing_dup.id] = max(
                        current_td + 1, doc.times_derived
                    )
                    row_ops.append(
                        _DocumentRowOp(
                            "reinforce",
                            existing_dup.id,
                            doc.times_derived,
                            fallback_document=doc,
                        )
                    )
                    semantic_dup_rejected_count += 1
                    continue

            new_doc = _document_model_from_create(
                doc, workspace_name=workspace_name, observer=observer, observed=observed
            )
            honcho_documents.append(new_doc)
            accepted_documents.append(doc)
            pending_by_key[dedup_key] = new_doc
            if doc.embedding:
                docs_with_embeddings.append((new_doc, doc.embedding))

        except IntegrityError as e:
            await db.rollback()
            raise ValidationException(
                "Failed to create documents due to integrity constraint violation"
            ) from e
        except SQLAlchemyError:
            # Dead transaction: continuing would cascade PendingRollbackErrors.
            await db.rollback()
            raise
        except Exception as e:
            # Per-document failures (bad content, metadata, token overflow).
            logger.error(
                f"Error adding new document to {workspace_name}/{doc.session_name}/{observer}/{observed}: {e}"
            )
            continue

    # A reinforce aimed at a row this batch also replaces would land on the
    # deleted row, or be skipped, depending on op order. Its citations belong
    # to the replacement.
    for op in row_ops:
        if op.kind != "reinforce" or op.fallback_document is None:
            continue
        replacement = replaced_by.get(op.document_id)
        if replacement is None:
            continue
        replacement_doc, replacement_key = replacement
        replacement_doc.source_message_ids = _merge_citations(
            replacement_doc.source_message_ids,
            op.fallback_document.source_message_ids,
        )
        replacement_row = pending_by_key.get(replacement_key)
        if replacement_row is not None:
            replacement_row.source_message_links = build_source_message_links(
                replacement_doc.source_message_ids, workspace_name
            )

    replaced_rows: list[models.Document] = []
    try:
        fallback_docs = await _apply_document_row_updates(
            db,
            row_ops,
            workspace_name=workspace_name,
            observer=observer,
            observed=observed,
            replaced_out=replaced_rows,
        )
        for fallback_doc in fallback_docs:
            new_doc = _document_model_from_create(
                fallback_doc,
                workspace_name=workspace_name,
                observer=observer,
                observed=observed,
            )
            honcho_documents.append(new_doc)
            accepted_documents.append(fallback_doc)
            if fallback_doc.embedding:
                docs_with_embeddings.append((new_doc, fallback_doc.embedding))
        db.add_all(honcho_documents)
        if history is not None:
            await _record_created_history(
                db,
                history,
                workspace_name,
                created=honcho_documents,
                replaced=replaced_rows,
                replaced_by={
                    old_id: pending_by_key.get(key)
                    for old_id, (_, key) in replaced_by.items()
                },
            )
        await record_explicit_documents(db, honcho_documents)
        # Flushed here so an integrity or deadlock error surfaces from this
        # function, not from the caller's commit.
        await db.flush()

    except IntegrityError as e:
        await db.rollback()
        raise ValidationException(
            "Failed to create documents due to integrity constraint violation"
        ) from e
    except DBAPIError:
        # Leave the session clean for the caller (e.g. after a deadlock at the
        # flush); the queue layer classifies and retries.
        await db.rollback()
        raise

    async def on_commit() -> None:
        await _sync_created_documents(
            db,
            docs_with_embeddings,
            workspace_name=workspace_name,
            observer=observer,
            observed=observed,
        )

    return CreateDocumentsResult(
        created_documents=accepted_documents,
        exact_dup_existing_count=exact_dup_existing_count,
        exact_dup_in_batch_count=exact_dup_in_batch_count,
        semantic_dup_rejected_count=semantic_dup_rejected_count,
        semantic_dup_replaced_count=semantic_dup_replaced_count,
        on_commit=on_commit,
    )


async def _sync_created_documents(
    db: AsyncSession,
    docs_with_embeddings: list[tuple[models.Document, list[float]]],
    *,
    workspace_name: str,
    observer: str,
    observed: str,
) -> None:
    """Store committed documents' embeddings and record their sync state.

    Runs after the caller has committed the documents, as their own sync-state
    transaction. If the process dies before this finishes, the documents stay
    in sync_state='pending' and the reconciler re-embeds and syncs them.
    """
    try:
        if docs_with_embeddings:
            doc_ids = [doc.id for doc, _ in docs_with_embeddings]
            external_vector_store = get_external_vector_store()

            # If no external vector store (pgvector mode), mark as synced immediately
            if external_vector_store is None:
                await db.execute(
                    update(models.Document)
                    .where(models.Document.id.in_(doc_ids))
                    .values(
                        sync_state="synced",
                        last_sync_at=func.now(),
                        sync_attempts=0,
                    )
                )
                await db.commit()
            else:
                # External vector store - upsert and track sync state
                namespace = await external_vector_store.get_vector_namespace(
                    "document",
                    workspace_name,
                    observer,
                    observed,
                )

                # Build vector records with metadata for filtering
                vector_records: list[VectorRecord] = []
                for doc, embedding in docs_with_embeddings:
                    vector_records.append(
                        VectorRecord(
                            id=doc.id,
                            embedding=embedding,
                            metadata={
                                "workspace_name": workspace_name,
                                "observer": observer,
                                "observed": observed,
                                "session_name": doc.session_name,
                                "level": doc.level,
                            },
                        )
                    )

                # Upsert to external vector store and update sync state
                try:
                    await external_vector_store.upsert_many(namespace, vector_records)
                    # Success: mark as synced
                    await db.execute(
                        update(models.Document)
                        .where(models.Document.id.in_(doc_ids))
                        .values(
                            sync_state="synced",
                            last_sync_at=func.now(),
                            sync_attempts=0,
                        )
                    )
                    await db.commit()

                except VectorStoreError:
                    # Vector store unavailable - increment sync_attempts for reconciliation
                    logger.warning("Vector store unavailable; leaving docs unsynced")
                    await db.execute(
                        update(models.Document)
                        .where(models.Document.id.in_(doc_ids))
                        .values(
                            sync_attempts=models.Document.sync_attempts + 1,
                            last_sync_at=func.now(),
                        )
                    )
                    await db.commit()

                except Exception:
                    logger.exception("Unexpected error upserting vectors")
                    await db.execute(
                        update(models.Document)
                        .where(models.Document.id.in_(doc_ids))
                        .values(
                            sync_attempts=models.Document.sync_attempts + 1,
                            last_sync_at=func.now(),
                        )
                    )
                    await db.commit()

    except DBAPIError:
        await db.rollback()
        raise


async def soft_delete_session_explicit_documents(
    db: AsyncSession,
    workspace_name: str,
    observer: str,
    session_name: str,
) -> dict[str, list[str]]:
    """Soft-delete one session's live explicit documents in all of `observer`'s collections.

    One statement however many collections the observer has. The rows are
    locked in id order first, as every multi-row writer of documents must. The
    lock is `FOR NO KEY UPDATE`, what the UPDATE itself takes, so a concurrent
    insert whose foreign key names one of these rows doesn't wait. Joins the
    caller's transaction.

    Returns:
        The ids soft-deleted, by `observed`.
    """
    document = models.Document
    tenant_match = document.tenant_id == models.scoped_tenant_id()
    locked_in_order = (
        select(document.id)
        .where(
            tenant_match,
            document.workspace_name == workspace_name,
            document.observer == observer,
            document.session_name == session_name,
            document.level == "explicit",
            document.deleted_at.is_(None),
        )
        .order_by(document.id)
        .with_for_update(key_share=True)
    )
    result = await db.execute(
        update(document)
        .where(tenant_match, document.id.in_(locked_in_order))
        .values(deleted_at=func.now())
        .returning(document.observed, document.id)
        .execution_options(synchronize_session=False)
    )
    by_observed: dict[str, list[str]] = {}
    for observed, document_id in result.all():
        by_observed.setdefault(observed, []).append(document_id)
    return by_observed


async def delete_document(
    db: AsyncSession,
    workspace_name: str,
    document_id: str,
    *,
    observer: str,
    observed: str,
    session_name: str | None = None,
) -> None:
    """
    Soft-delete a document by ID.

    Sets deleted_at timestamp to mark the document as deleted. The reconciliation
    job handles vector store cleanup and hard deletion from the database.

    Args:
        db: Database session
        workspace_name: Name of the workspace
        document_id: ID of the document to delete
        observer: Name of the observing peer (for authorization)
        observed: Name of the observed peer (for authorization)
        session_name: Optional session name to verify document belongs to session

    Raises:
        ResourceNotFoundException: If document not found or doesn't match criteria
    """
    conditions = [
        models.Document.id == document_id,
        models.Document.workspace_name == workspace_name,
        models.Document.observer == observer,
        models.Document.observed == observed,
        models.Document.deleted_at.is_(None),
    ]
    if session_name is not None:
        conditions.append(models.Document.session_name == session_name)

    update_stmt = (
        update(models.Document).where(*conditions).values(deleted_at=func.now())
    )
    result = cast(CursorResult[Any], await db.execute(update_stmt))

    if result.rowcount == 0:
        raise ResourceNotFoundException(
            f"Document {document_id} not found or does not belong to the specified collection/session"
        )

    await db.commit()


async def delete_documents(
    db: AsyncSession,
    workspace_name: str,
    document_ids: Sequence[str],
    *,
    observer: str,
    observed: str,
    session_name: str | None = None,
    history: DreamHistoryTarget | None = None,
) -> list[tuple[str, str]]:
    """
    Soft-delete multiple documents in a single UPDATE ... RETURNING statement.

    Returns (id, level) tuples for rows that actually got deleted — i.e. rows
    that matched the workspace/observer/observed filter and were not already
    soft-deleted. IDs that didn't match are silently skipped; callers can diff
    the returned ids against the input to detect misses.

    With ``history``, the deleted rows' content is recorded to that dream run
    in the same transaction.
    """
    if not document_ids:
        return []

    conditions = [
        models.Document.id.in_(document_ids),
        models.Document.workspace_name == workspace_name,
        models.Document.observer == observer,
        models.Document.observed == observed,
        models.Document.deleted_at.is_(None),
    ]
    if session_name is not None:
        conditions.append(models.Document.session_name == session_name)

    # Locked in id order, as a user's conclusion delete locks its closure: the two
    # overlap, and a plain `IN (...)` update would lock in scan order.
    locked_in_order = (
        select(models.Document.id)
        .where(*conditions)
        .order_by(models.Document.id)
        .with_for_update()
    )
    stmt = (
        update(models.Document)
        .where(models.Document.id.in_(locked_in_order))
        .values(deleted_at=func.now())
        .returning(
            models.Document.id,
            models.Document.level,
            models.Document.content,
            models.Document.session_name,
        )
    )
    result = await db.execute(stmt)
    rows = result.all()
    if history is not None:
        await record_removed(
            db,
            history,
            workspace_name,
            [
                RemovedConclusion(
                    id=row.id,
                    level=row.level,
                    content=row.content,
                    session_name=row.session_name,
                )
                for row in rows
            ],
        )
    await db.commit()
    return [(row.id, row.level) for row in rows]


async def delete_document_by_id(
    db: AsyncSession,
    workspace_name: str,
    document_id: str,
) -> int:
    """
    Soft-delete a document and every document derived from it, erase their history
    copies, and clear the peer cards that may state them.

    Sets deleted_at timestamp to mark the documents as deleted. The reconciliation
    job handles vector store cleanup and hard deletion from the database. Any
    copy Representation History kept of them is deleted in the same transaction,
    so a conclusion a dream already removed can still be erased this way.

    Args:
        db: Database session
        workspace_name: Name of the workspace
        document_id: ID of the document to delete

    Returns:
        The number of live documents deleted

    Raises:
        ResourceNotFoundException: If the workspace has neither a row, live or
            deleted, nor a history copy with this ID
    """
    # Before any row lock, as session and workspace deletion take it: the last deletes
    # queue rows before documents, and `clear_peer_cards` inserts them after.
    await take_workspace_fence(db, workspace_name, mode="shared")
    await require_deletable_conclusion(db, workspace_name, document_id)
    ids = await lock_conclusion_closure(db, workspace_name, document_id)
    pairs = await conclusion_pairs(db, workspace_name, ids)
    deleted = await soft_delete_conclusions(db, workspace_name, ids)
    cards = await clear_peer_cards(db, workspace_name, pairs)

    # After the documents, the order a dream takes them in when it removes one.
    await erase_conclusion_history(db, workspace_name, ids, card_pairs=pairs)
    await db.commit()
    await cards.post_commit()
    return deleted


async def create_observations(
    db: AsyncSession,
    observations: Sequence[schemas.ConclusionCreate],
    workspace_name: str,
) -> list[models.Document]:
    """
    Create multiple observations (documents) from user input.

    This function validates all referenced resources, generates embeddings
    in batch, and creates the documents.

    Args:
        db: Database session
        observations: List of observation creation schemas
        workspace_name: Name of the workspace

    Returns:
        List of created Document objects

    Raises:
        ResourceNotFoundException: If any session or peer is not found
        ValidationException: If embedding generation fails or integrity constraint is violated
    """
    if not observations:
        return []

    # Collect unique sessions and peer pairs to validate
    sessions_to_validate: set[str] = set()
    peers_to_validate: set[str] = set()
    collection_pairs: set[tuple[str, str]] = set()

    for obs in observations:
        if obs.session_id is not None:
            sessions_to_validate.add(obs.session_id)
        peers_to_validate.add(obs.observer_id)
        peers_to_validate.add(obs.observed_id)
        collection_pairs.add((obs.observer_id, obs.observed_id))

    # Validate all sessions exist
    for session_name in sessions_to_validate:
        await get_session(db, session_name, workspace_name)

    # Validate all peers exist
    for peer_name in peers_to_validate:
        await get_peer(db, workspace_name, peer_name)

    # A scope may be an *observer* — that is how scoped conclusions are stored —
    # but it must never be *observed*: scope peers carry observe_me=false and no
    # representation is ever formed of one. Without this, a conclusion about a
    # scope persists and a (observer, scope) collection is created for it.
    #
    # The strict variant because this is an observed position, though defence in
    # depth rather than the active guard: the loop above resolves every peer, so a
    # reserved name that does not exist yet already 404s before reaching here. If
    # that validation ever stops covering observed_id, this still refuses the
    # pre-seeding case instead of persisting a conclusion that a later-created
    # scope would retroactively own.
    await reject_scope_observed(
        db,
        workspace_name,
        {obs.observed_id for obs in observations},
        action="No conclusion is ever formed about a scope.",
    )

    # Get or create all collections. Each commits before the next, and the last
    # before the embedding call below, so no transaction stays open across it.
    for observer, observed in collection_pairs:
        collection_result = await get_or_create_collection(
            db, workspace_name, observer=observer, observed=observed
        )
        await db.commit()
        await collection_result.post_commit()

    # Generate embeddings in batch
    contents = [obs.content for obs in observations]
    try:
        embeddings = await embedding_client.simple_batch_embed(
            contents, on_oversize="truncate"
        )
    except EmbeddingTokenLimitError as e:
        raise ValidationException(str(e)) from e

    # Create document objects and track embeddings for vector store
    honcho_documents: list[models.Document] = []
    # Group observations by collection (observer, observed) for vector store upserts
    collection_embeddings: dict[
        tuple[str, str], list[tuple[models.Document, list[float]]]
    ] = {}

    # Determine if we need to persist embeddings to postgres
    # True when: TYPE=pgvector OR still migrating (dual-write to both stores)
    store_embeddings_in_postgres = (
        settings.VECTOR_STORE.TYPE == "pgvector" or not settings.VECTOR_STORE.MIGRATED
    )

    for obs, embedding in zip(observations, embeddings, strict=True):
        if store_embeddings_in_postgres:
            doc = models.Document(
                workspace_name=workspace_name,
                observer=obs.observer_id,
                observed=obs.observed_id,
                content=obs.content,
                level="explicit",  # Manually created observations are always explicit
                times_derived=1,
                internal_metadata={},  # No message_ids since not derived from messages
                session_name=obs.session_id,
                embedding=embedding,
            )
        else:
            doc = models.Document(
                workspace_name=workspace_name,
                observer=obs.observer_id,
                observed=obs.observed_id,
                content=obs.content,
                level="explicit",  # Manually created observations are always explicit
                times_derived=1,
                internal_metadata={},  # No message_ids since not derived from messages
                session_name=obs.session_id,
            )
        doc.sync_state = "pending"
        honcho_documents.append(doc)

        # Track embedding for vector store (grouped by collection)
        collection_key = (obs.observer_id, obs.observed_id)
        if collection_key not in collection_embeddings:
            collection_embeddings[collection_key] = []
        collection_embeddings[collection_key].append((doc, embedding))

    try:
        db.add_all(honcho_documents)
        await record_explicit_documents(db, honcho_documents)
        await db.commit()
        # Refresh all documents to get generated IDs and timestamps
        for doc in honcho_documents:
            await db.refresh(doc)

        # Store embeddings in external vector store after documents are committed (IDs now available)
        external_vector_store = get_external_vector_store()
        all_doc_ids = [doc.id for doc in honcho_documents]

        # If no external vector store (pgvector mode), mark as synced immediately
        if external_vector_store is None:
            await db.execute(
                update(models.Document)
                .where(models.Document.id.in_(all_doc_ids))
                .values(
                    sync_state="synced",
                    last_sync_at=func.now(),
                    sync_attempts=0,
                )
            )
            await db.commit()
        else:
            # External vector store - upsert each collection's embeddings
            for (
                observer,
                observed,
            ), docs_with_embeddings in collection_embeddings.items():
                namespace = await external_vector_store.get_vector_namespace(
                    "document",
                    workspace_name,
                    observer,
                    observed,
                )

                # Build vector records with metadata for filtering
                vector_records: list[VectorRecord] = []
                doc_ids: list[str] = []
                for doc, embedding in docs_with_embeddings:
                    doc_ids.append(doc.id)
                    vector_records.append(
                        VectorRecord(
                            id=doc.id,
                            embedding=embedding,
                            metadata={
                                "workspace_name": workspace_name,
                                "observer": observer,
                                "observed": observed,
                                "session_name": doc.session_name,
                                "level": doc.level,
                            },
                        )
                    )

                # Upsert to external vector store and update sync state
                try:
                    await external_vector_store.upsert_many(namespace, vector_records)
                    # Success: mark as synced
                    await db.execute(
                        update(models.Document)
                        .where(models.Document.id.in_(doc_ids))
                        .values(
                            sync_state="synced",
                            last_sync_at=func.now(),
                            sync_attempts=0,
                        )
                    )
                    await db.commit()

                except VectorStoreError:
                    logger.warning(
                        "Vector store unavailable for namespace %s; leaving observations unsynced",
                        namespace,
                    )
                    await db.execute(
                        update(models.Document)
                        .where(models.Document.id.in_(doc_ids))
                        .values(
                            sync_attempts=models.Document.sync_attempts + 1,
                            last_sync_at=func.now(),
                        )
                    )
                    await db.commit()

                except Exception:
                    logger.exception(
                        "Unexpected error upserting vectors for %s", namespace
                    )
                    await db.execute(
                        update(models.Document)
                        .where(models.Document.id.in_(doc_ids))
                        .values(
                            sync_attempts=models.Document.sync_attempts + 1,
                            last_sync_at=func.now(),
                        )
                    )
                    await db.commit()

    except IntegrityError as e:
        await db.rollback()
        raise ValidationException(
            "Failed to create observations due to integrity constraint violation"
        ) from e

    logger.debug(
        "Created %d observations in workspace %s",
        len(honcho_documents),
        workspace_name,
    )
    return honcho_documents


def _document_model_from_create(
    doc: schemas.DocumentCreate,
    *,
    workspace_name: str,
    observer: str,
    observed: str,
) -> models.Document:
    metadata_dict = doc.metadata.model_dump(exclude_none=True)
    store_embeddings_in_postgres = (
        settings.VECTOR_STORE.TYPE == "pgvector" or not settings.VECTOR_STORE.MIGRATED
    )
    if store_embeddings_in_postgres and doc.embedding:
        new_doc = models.Document(
            workspace_name=workspace_name,
            observer=observer,
            observed=observed,
            content=doc.content,
            level=doc.level,
            times_derived=doc.times_derived,
            internal_metadata=metadata_dict,
            session_name=doc.session_name,
            embedding=doc.embedding,
            source_links=build_source_links(doc.source_ids, workspace_name),
            source_message_links=build_source_message_links(
                doc.source_message_ids, workspace_name
            ),
        )
    else:
        new_doc = models.Document(
            workspace_name=workspace_name,
            observer=observer,
            observed=observed,
            content=doc.content,
            level=doc.level,
            times_derived=doc.times_derived,
            internal_metadata=metadata_dict,
            session_name=doc.session_name,
            source_links=build_source_links(doc.source_ids, workspace_name),
            source_message_links=build_source_message_links(
                doc.source_message_ids, workspace_name
            ),
        )
    if doc.embedding:
        new_doc.sync_state = "pending"
    return new_doc


async def _apply_document_row_updates(
    db: AsyncSession,
    ops: list[_DocumentRowOp],
    *,
    workspace_name: str,
    observer: str,
    observed: str,
    replaced_out: list[models.Document] | None = None,
) -> list[schemas.DocumentCreate]:
    """Lock target rows by id, apply ops, return fallbacks for vanished targets.

    Rows a `replace` op soft-deletes are appended to ``replaced_out``.
    """
    if not ops:
        return []
    # Deadlock fix: lock in id order (IN-clause order is ignored).
    ids = sorted({op.document_id for op in ops})
    result = await db.execute(
        select(models.Document)
        .where(
            models.Document.id.in_(ids),
            models.Document.workspace_name == workspace_name,
            models.Document.observer == observer,
            models.Document.observed == observed,
        )
        .order_by(models.Document.id)
        .with_for_update()
        # Reload identity-map rows so the Python max() sees concurrent increments.
        .execution_options(populate_existing=True)
    )
    locked = {doc.id: doc for doc in result.scalars()}
    # Read the targets' current citations under the row lock: the selectin
    # collection can predate a concurrent writer's links.
    cite_ids = sorted(
        {
            op.document_id
            for op in ops
            if op.kind == "reinforce"
            and op.fallback_document is not None
            and op.fallback_document.source_message_ids
        }
    )
    existing_citations: dict[str, list[str]] = {doc_id: [] for doc_id in cite_ids}
    if cite_ids:
        citation_rows = await db.execute(
            select(
                models.ConclusionSourceMessage.conclusion_id,
                models.ConclusionSourceMessage.message_id,
            )
            .where(models.ConclusionSourceMessage.conclusion_id.in_(cite_ids))
            .order_by(
                models.ConclusionSourceMessage.conclusion_id,
                models.ConclusionSourceMessage.position,
            )
        )
        for conclusion_id, message_id in citation_rows.all():
            existing_citations[conclusion_id].append(message_id)
    now = datetime.datetime.now(datetime.UTC)
    fallbacks: list[schemas.DocumentCreate] = []
    stale_at_lock = {
        op.document_id
        for op in ops
        if (locked_row := locked.get(op.document_id)) is None
        or locked_row.deleted_at is not None
    }
    for op in ops:
        row = locked.get(op.document_id)
        if op.kind == "replace":
            if row is not None and row.deleted_at is None:
                row.deleted_at = now
                if replaced_out is not None:
                    replaced_out.append(row)
            continue
        # reinforce
        if op.document_id in stale_at_lock:
            if op.fallback_document is not None:
                fallbacks.append(op.fallback_document)
            continue
        if row is None or row.deleted_at is not None:
            # An earlier op in this batch replaced this row.
            continue
        row.times_derived = max(row.times_derived + 1, op.incoming_times_derived)
        if op.fallback_document is not None:
            _append_citations(
                row,
                existing_citations.get(row.id, []),
                op.fallback_document.source_message_ids,
                workspace_name,
            )
    await db.flush()
    return fallbacks


async def _record_created_history(
    db: AsyncSession,
    history: DreamHistoryTarget,
    workspace_name: str,
    *,
    created: list[models.Document],
    replaced: list[models.Document],
    replaced_by: dict[str, models.Document | None],
) -> None:
    """Record a dream's created and dedup-replaced conclusions before commit."""
    # New rows get their ids at flush.
    await db.flush()
    await record_created(
        db,
        history,
        workspace_name,
        [
            CreatedConclusion(
                id=doc.id,
                level=doc.level,
                source_ids=[
                    link.source_id
                    for link in sorted(doc.source_links, key=lambda link: link.position)
                ],
            )
            for doc in created
        ],
    )
    await record_removed(
        db,
        history,
        workspace_name,
        [
            RemovedConclusion(
                id=row.id,
                level=row.level,
                content=row.content,
                session_name=row.session_name,
                replaced_by=(
                    replacement.id
                    if (replacement := replaced_by.get(row.id)) is not None
                    else None
                ),
            )
            for row in replaced
        ],
    )


def _append_citations(
    row: models.Document,
    existing: list[str],
    incoming: list[str] | None,
    workspace_name: str,
) -> None:
    """Add the incoming citations a reinforced row lacks, after its own.

    ``existing`` is updated in place, so a second reinforce of the same row in
    one batch sees the first one's additions.
    """
    for link in build_source_message_links(incoming, workspace_name):
        if link.message_id in existing:
            continue
        link.position = len(existing)
        row.source_message_links.append(link)
        existing.append(link.message_id)


class SemanticRejectionResult(Enum):
    NOT_DUPLICATE = 0
    REPLACED_EXISTING = 1
    REJECTED = 2


def _score_semantic_dup(
    doc: schemas.DocumentCreate, existing_doc: models.Document
) -> SemanticRejectionResult:
    """Pick the survivor between an incoming document and its near-identical match.

    The richer text wins: tokens the other side lacks are weighted ten times a
    shared token, and a tie keeps the incoming document.
    """
    tokens_new = set(
        embedding_client.encoding.encode(doc.content, disallowed_special=())
    )
    tokens_existing = set(
        embedding_client.encoding.encode(existing_doc.content, disallowed_special=())
    )
    unique_new = len(tokens_new - tokens_existing)
    unique_existing = len(tokens_existing - tokens_new)
    score_new = len(tokens_new) + (unique_new * 10)
    score_existing = len(tokens_existing) + (unique_existing * 10)
    if score_new >= score_existing:
        return SemanticRejectionResult.REPLACED_EXISTING
    return SemanticRejectionResult.REJECTED


async def _pgvector_dup_candidates(
    db: AsyncSession,
    documents: list[schemas.DocumentCreate],
    workspace_name: str,
    *,
    observer: str,
    observed: str,
) -> list[list[str]]:
    """Resolve each document's dup candidates in one round trip.

    The pgvector counterpart to the external store's concurrent
    ``query_external_vector_document_ids`` fan-out: the per-document nearest
    neighbour searches are unioned into a single statement. Each leg mirrors
    ``_query_documents_pgvector`` so both vector paths see the same candidates.

    Returns:
        Candidate ids per document, positionally aligned with *documents*.
    """
    candidates: list[list[str]] = [[] for _ in documents]
    legs: list[Select[tuple[int, str]]] = []
    for index, doc in enumerate(documents):
        filters = _semantic_dup_filters(doc)
        if filters is None or not doc.embedding:
            continue
        distance = models.Document.embedding.cosine_distance(doc.embedding)
        leg = (
            select(models.Document.id)
            .where(models.Document.workspace_name == workspace_name)
            .where(models.Document.observer == observer)
            .where(models.Document.observed == observed)
            .where(models.Document.embedding.isnot(None))
            .where(models.Document.deleted_at.is_(None))
            .where(distance <= _SEMANTIC_DUP_MAX_DISTANCE)
        )
        leg = apply_filter(leg, models.Document, filters)
        nearest = leg.order_by(distance).limit(_SEMANTIC_DUP_TOP_K).subquery()
        legs.append(
            cast(
                "Select[tuple[int, str]]",
                select(literal(index).label("batch_index"), nearest.c.id),
            )
        )

    if not legs:
        return candidates

    result = await db.execute(union_all(*legs))
    rows = cast("list[tuple[int, str]]", result.all())
    for batch_index, document_id in rows:
        candidates[batch_index].append(document_id)
    return candidates


async def _fetch_dup_candidates_by_id(
    db: AsyncSession,
    candidate_ids: list[list[str]],
    workspace_name: str,
    *,
    observer: str,
    observed: str,
) -> dict[str, models.Document]:
    """Load every dup candidate the batch referenced with a single query."""
    unique_ids = list({doc_id for ids in candidate_ids for doc_id in ids})
    if not unique_ids:
        return {}
    documents = await fetch_documents_by_ids(
        db=db,
        workspace_name=workspace_name,
        observer=observer,
        observed=observed,
        document_ids=unique_ids,
    )
    return {document.id: document for document in documents}


def _resolve_semantic_dup(
    doc: schemas.DocumentCreate,
    candidate_ids: list[str],
    candidates_by_id: dict[str, models.Document],
) -> tuple[SemanticRejectionResult, models.Document | None]:
    """Classify a semantic duplicate against prefetched candidates.

    Candidates were fetched for the batch as a whole, so the per-document merge
    scope is applied here instead of in SQL. Ids stay in similarity order; the
    closest in-scope candidate wins.
    """
    filters = _semantic_dup_filters(doc)
    if filters is None:
        return SemanticRejectionResult.NOT_DUPLICATE, None

    for candidate_id in candidate_ids:
        existing_doc = candidates_by_id.get(candidate_id)
        if existing_doc is None:
            continue
        if not _matches_semantic_dup_filters(existing_doc, filters):
            continue
        return _score_semantic_dup(doc, existing_doc), existing_doc

    return SemanticRejectionResult.NOT_DUPLICATE, None


async def _semantic_dup_decision(
    db: AsyncSession,
    doc: schemas.DocumentCreate,
    workspace_name: str,
    *,
    observer: str,
    observed: str,
    candidate_document_ids: list[str] | None = None,
) -> tuple[SemanticRejectionResult, models.Document | None]:
    """Classify a semantic duplicate without writing."""
    filters = _semantic_dup_filters(doc)
    if filters is None:
        return SemanticRejectionResult.NOT_DUPLICATE, None

    if candidate_document_ids is not None:
        similar_docs: Sequence[models.Document] = await fetch_documents_by_ids(
            db=db,
            workspace_name=workspace_name,
            observer=observer,
            observed=observed,
            document_ids=candidate_document_ids,
            filters=filters,
        )
    elif _uses_pgvector():
        if not doc.embedding:
            # Match external-store path: never embed under an open session.
            return SemanticRejectionResult.NOT_DUPLICATE, None
        similar_docs = await query_documents(
            db=db,
            workspace_name=workspace_name,
            query=doc.content,
            observer=observer,
            observed=observed,
            filters=filters,
            max_distance=_SEMANTIC_DUP_MAX_DISTANCE,
            top_k=_SEMANTIC_DUP_TOP_K,
            embedding=doc.embedding,
        )
    else:
        return SemanticRejectionResult.NOT_DUPLICATE, None

    if not similar_docs:
        return SemanticRejectionResult.NOT_DUPLICATE, None

    existing_doc = similar_docs[0]
    return _score_semantic_dup(doc, existing_doc), existing_doc


async def is_rejected_duplicate(
    db: AsyncSession,
    doc: schemas.DocumentCreate,
    workspace_name: str,
    *,
    observer: str,
    observed: str,
    candidate_document_ids: list[str] | None = None,
) -> SemanticRejectionResult:
    """Classify a semantic duplicate and apply the corresponding row write."""
    result, existing_doc = await _semantic_dup_decision(
        db,
        doc,
        workspace_name,
        observer=observer,
        observed=observed,
        candidate_document_ids=candidate_document_ids,
    )
    if existing_doc is None:
        return result
    if result is SemanticRejectionResult.REPLACED_EXISTING:
        logger.debug(
            "[DUPLICATE DETECTION] Deleting existing in favor of new. new=%r, existing=%r.",
            doc.content,
            existing_doc.content,
        )
        doc.times_derived = max(doc.times_derived, existing_doc.times_derived + 1)
        # Soft-delete the existing document - reconciliation will clean up vectors and hard-delete
        existing_doc.deleted_at = datetime.datetime.now(datetime.UTC)
        await db.flush()
        return result
    existing_doc.times_derived = func.greatest(
        models.Document.times_derived + 1,
        doc.times_derived,
    )
    await db.flush()
    logger.debug(
        "[DUPLICATE DETECTION] Rejecting new in favor of existing. new=%r, existing=%r.",
        doc.content,
        existing_doc.content,
    )
    return result


async def cleanup_soft_deleted_documents(
    db: AsyncSession,
    external_vector_store: VectorStore,
    batch_size: int = 100,
    older_than_minutes: int = 5,
) -> int:
    """
    Cleanup soft-deleted documents by removing their vectors and database records.

    This function implements a two-phase cleanup process for documents that have been
    soft-deleted (deleted_at is not NULL)

    Args:
        db: Database session for executing queries
        external_vector_store: External vector store instance for deleting vectors
        batch_size: Maximum number of documents to process per call (default 100)
        older_than_minutes: Only process documents soft-deleted more than this many
            minutes ago (default 5).

    Returns:
        Count of documents cleaned up (only those where vector deletion succeeded).
    """
    cutoff = datetime.datetime.now(datetime.UTC) - datetime.timedelta(
        minutes=older_than_minutes
    )

    # Find soft-deleted documents ready for cleanup, oldest first (served by the
    # partial ix_documents_deleted_at). Use FOR UPDATE SKIP LOCKED to prevent
    # multiple deriver instances from processing the same documents simultaneously.
    # region ai
    # The sweep spans tenants, and a tenant whose vector namespace can't be resolved
    # must not strand everyone else: its rows stay eligible, so a batch they fill
    # would clean nothing, and the next cycle would select the same rows. When a
    # batch contains such a tenant, it is excluded and the batch re-selected. Each
    # round excludes at least one more tenant from a batch of at most batch_size
    # rows, so the loop ends; flag-off there is one tenant and at most two rounds.
    # endregion
    prefixes: dict[str, str] = {}
    unresolvable: set[str] = set()
    while True:
        stmt = (
            select(models.Document)
            .where(models.Document.deleted_at.is_not(None))
            .where(models.Document.deleted_at < cutoff)
        )
        if unresolvable:
            stmt = stmt.where(models.Document.tenant_id.not_in(unresolvable))
        stmt = (
            stmt.order_by(models.Document.deleted_at)
            .limit(batch_size)
            .with_for_update(skip_locked=True)
        )
        documents = list((await db.execute(stmt)).scalars().all())
        if not documents:
            await db.rollback()
            return 0

        newly_unresolvable: set[str] = set()
        for tenant_id in {doc.tenant_id for doc in documents} - prefixes.keys():
            try:
                prefixes[tenant_id] = await prefix_for_tenant(tenant_id, db)
            except (VectorNamespaceUnresolved, VectorStoreError):
                logger.warning(
                    "No vector namespace for tenant %s; leaving its soft-deleted documents",
                    tenant_id,
                )
                newly_unresolvable.add(tenant_id)
        if not newly_unresolvable:
            break
        unresolvable |= newly_unresolvable

    # Group by namespace for batch vector deletion
    by_namespace: dict[str, list[models.Document]] = {}
    for doc in documents:
        namespace = await external_vector_store.get_vector_namespace(
            "document",
            doc.workspace_name,
            doc.observer,
            doc.observed,
            prefix=prefixes[doc.tenant_id],
        )
        by_namespace.setdefault(namespace, []).append(doc)

    # Delete from external vector store (per namespace) and track successful deletions
    successfully_deleted_keys: set[tuple[str, str]] = set()
    for namespace, docs in by_namespace.items():
        try:
            await external_vector_store.delete_many(namespace, [d.id for d in docs])
            # Only add to successfully_deleted_keys if vector deletion succeeded
            successfully_deleted_keys.update((d.tenant_id, d.id) for d in docs)
        except Exception as e:
            # Log but continue - vectors may already be deleted or namespace may not exist
            logger.warning(f"Failed to delete vectors from {namespace}: {e}")

    # Only hard delete documents where vector deletion succeeded
    # ai: keyed on (tenant_id, id), the PK — an id-only IN can't seek it and reads every partition's index
    if successfully_deleted_keys:
        await db.execute(
            delete(models.Document).where(
                tuple_(models.Document.tenant_id, models.Document.id).in_(
                    successfully_deleted_keys
                )
            )
        )
        await db.commit()
        logger.debug(
            f"Cleaned up {len(successfully_deleted_keys)} soft-deleted documents"
        )
        return len(successfully_deleted_keys)

    # No documents were successfully deleted from vector store
    # Release FOR UPDATE locks by rolling back the transaction
    await db.rollback()
    return 0


# =============================================================================
# Tree Traversal Functions - For reasoning chain navigation
# =============================================================================


async def get_documents_by_ids(
    db: AsyncSession,
    workspace_name: str,
    document_ids: list[str],
) -> Sequence[models.Document]:
    """
    Get multiple documents by their IDs.

    Args:
        db: Database session
        workspace_name: Workspace identifier
        document_ids: List of document IDs to retrieve

    Returns:
        Sequence of documents found (may be fewer than requested if some IDs don't exist)
    """
    if not document_ids:
        return []
    stmt = select(models.Document).where(
        models.Document.workspace_name == workspace_name,
        models.Document.id.in_(document_ids),
        live_document_row(workspace_name),
    )
    result = await db.execute(stmt)
    return result.scalars().all()


# How far a derived conclusion is followed towards the explicit conclusions it
# rests on: an inductive conclusion's sources, and their sources.
_SOURCE_HOPS = 2


def _batch_message_row_ids(document: models.Document) -> list[int]:
    """Row ids of the messages in the deriver batch a conclusion was formed from."""
    recorded: Any = document.internal_metadata.get("message_ids")
    if not isinstance(recorded, list):
        return []
    return flatten_message_ids(cast(list[int], recorded))


@dataclass(frozen=True)
class ConclusionSourceMessages:
    """The messages one conclusion was drawn from."""

    conclusion_id: str
    content: str
    # Public ids in citation order, without repeats.
    message_ids: list[str]
    # Sessions of the explicit conclusions those messages came through.
    session_names: frozenset[str]


async def get_conclusion_source_messages(
    db: AsyncSession,
    workspace_name: str,
    *,
    observer: str,
    observed: str,
    conclusion_ids: list[str],
) -> list[ConclusionSourceMessages]:
    """Resolve conclusions of one collection to the messages they cite.

    An explicit conclusion cites messages directly; one with no citations
    uses the messages of the deriver batch it was formed from. A derived
    conclusion is followed through its sources, up to `_SOURCE_HOPS` levels
    down, to the explicit conclusions beneath it. Only live conclusions of
    this collection are read, both as requested ids and as sources.

    Args:
        db: Database session
        workspace_name: Name of the workspace
        observer: The collection's observer
        observed: The collection's observed peer
        conclusion_ids: Conclusion ids to resolve

    Returns:
        One entry per requested conclusion found, in request order. A found
        conclusion with no recorded messages has an empty `message_ids`.
    """
    requested = list(dict.fromkeys(conclusion_ids))
    loaded: dict[str, models.Document] = {}
    frontier = requested
    for _ in range(_SOURCE_HOPS + 1):
        if not frontier:
            break
        result = await db.execute(
            select(models.Document).where(
                live_document_row(workspace_name),
                models.Document.observer == observer,
                models.Document.observed == observed,
                models.Document.id.in_(frontier),
            )
        )
        rows = result.scalars().all()
        loaded.update((row.id, row) for row in rows)
        frontier = list(
            dict.fromkeys(
                source_id
                for row in rows
                if row.level != "explicit"
                for source_id in row.source_ids or []
                if source_id not in loaded
            )
        )

    def explicit_beneath(
        document: models.Document, seen: set[str]
    ) -> list[models.Document]:
        if document.id in seen:
            return []
        seen.add(document.id)
        if document.level == "explicit":
            return [document]
        return [
            explicit
            for source_id in document.source_ids or []
            if source_id in loaded
            for explicit in explicit_beneath(loaded[source_id], seen)
        ]

    beneath = {
        conclusion_id: explicit_beneath(loaded[conclusion_id], set())
        for conclusion_id in requested
        if conclusion_id in loaded
    }

    # An explicit conclusion with no citations falls back to the messages of
    # the deriver batch it was formed from, which it records by row id.
    batch_row_ids = {
        explicit.id: _batch_message_row_ids(explicit)
        for explicit_documents in beneath.values()
        for explicit in explicit_documents
        if not explicit.source_message_ids
    }
    row_ids = sorted({row_id for ids in batch_row_ids.values() for row_id in ids})
    public_ids: dict[int, str] = {}
    if row_ids:
        rows = await db.execute(
            select(models.Message.id, models.Message.public_id).where(
                models.Message.tenant_id == models.scoped_tenant_id(),
                models.Message.workspace_name == workspace_name,
                models.Message.id.in_(row_ids),
                live_message_row(),
            )
        )
        public_ids = {row_id: public_id for row_id, public_id in rows.tuples()}

    def message_ids(explicit: models.Document) -> list[str]:
        if explicit.source_message_ids:
            return explicit.source_message_ids
        return [
            public_ids[row_id]
            for row_id in batch_row_ids[explicit.id]
            if row_id in public_ids
        ]

    return [
        ConclusionSourceMessages(
            conclusion_id=conclusion_id,
            content=loaded[conclusion_id].content,
            message_ids=list(
                dict.fromkeys(
                    message_id
                    for explicit in explicit_documents
                    for message_id in message_ids(explicit)
                )
            ),
            session_names=frozenset(
                explicit.session_name
                for explicit in explicit_documents
                if explicit.session_name is not None
            ),
        )
        for conclusion_id, explicit_documents in beneath.items()
    ]


def get_child_observations(
    workspace_name: str,
    parent_id: str,
    *,
    observer: str | None = None,
    observed: str | None = None,
    reverse: bool = False,
) -> Select[tuple[models.Document]]:
    """
    Get all observations that have this document as a source/premise.

    Useful for traversing the reasoning tree upward (source -> derived
    observations). Matches through document_sources, falling back to the
    legacy JSONB column for rows the reconciler has not drained yet.

    Args:
        workspace_name: Workspace identifier
        parent_id: Document ID to find children of
        observer: Optional filter by observer
        observed: Optional filter by observed
        reverse: Whether to reverse the order (oldest first)

    Returns:
        Select query for documents that reference this document as a source,
        for pagination support via apaginate()
    """
    # An entity column, not literal(1): then the tenant predicate hook
    # (models._add_tenant_predicate) adds tenant_id to this subquery.
    linked = (
        select(models.DocumentSource.derived_id)
        .where(
            models.DocumentSource.tenant_id == models.Document.tenant_id,
            models.DocumentSource.derived_id == models.Document.id,
            models.DocumentSource.source_id == parent_id,
        )
        .exists()
    )
    # Undrained rows still carry linkage in the legacy JSONB column.
    stmt = select(models.Document).where(
        models.Document.tenant_id == models.scoped_tenant_id(),
        models.Document.workspace_name == workspace_name,
        or_(linked, models.Document.legacy_source_ids.contains([parent_id])),
        live_document_row(workspace_name),
    )
    if observer:
        stmt = stmt.where(models.Document.observer == observer)
    if observed:
        stmt = stmt.where(models.Document.observed == observed)

    # created_at is the transaction timestamp, so documents created in the
    # same batch share it -- id keeps pagination deterministic.
    if reverse:
        stmt = stmt.order_by(models.Document.created_at.asc(), models.Document.id.asc())
    else:
        stmt = stmt.order_by(
            models.Document.created_at.desc(), models.Document.id.desc()
        )

    return stmt
