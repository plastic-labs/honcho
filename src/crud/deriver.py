from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from logging import getLogger
from typing import Any

from sqlalchemy import (
    ColumnElement,
    Select,
    SQLColumnExpression,
    and_,
    case,
    delete,
    func,
    or_,
    select,
    true,
    union_all,
)
from sqlalchemy.engine import Row
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased
from sqlalchemy.orm.util import AliasedClass

from src import models, schemas
from src.config import settings
from src.crud.tenant import live_tenant_clause
from src.db import tenant_context

logger = getLogger(__name__)


def batch_threshold_clause(
    batch: type[models.QueueItemBatch]
    | AliasedClass[models.QueueItemBatch] = models.QueueItemBatch,
) -> ColumnElement[bool] | None:
    """The token-or-age gate a batch row passes before its unit is claimable, or None when no gate applies."""
    # region ai
    # Typed by task_type on the batch row, never by key prefix — a
    # startswith("representation:") test here silently disabled the gate for
    # every tenant-prefixed key. Non-representation units are always eligible;
    # representation units wait for the token target or the age flush.
    # endregion
    if settings.DERIVER.FLUSH_ENABLED:
        return None

    target_tokens = settings.DERIVER.REPRESENTATION_BATCH_WORK_UNIT_TARGET_TOKENS
    if target_tokens <= 0:
        return None

    threshold: ColumnElement[bool] = batch.total_tokens >= target_tokens

    max_age_seconds = settings.DERIVER.REPRESENTATION_BATCH_MAX_AGE_SECONDS
    if max_age_seconds > 0:
        threshold = or_(
            threshold,
            batch.oldest_created_at <= func.now() - timedelta(seconds=max_age_seconds),
        )

    return or_(batch.task_type != "representation", threshold)


# region ai
# Task types that keep running for a tenant whose derivation is paused. The
# pause exists to stop billable (LLM) work, so everything else is exempt:
# deletion (a customer's delete must not wait on billing), webhooks, scope
# maintenance (row copies plus embedding lookups; the dreams it enqueues are
# themselves paused), and the tenant-less reconciler. An exemption list, not
# a pausable list, so a task type added later is paused until someone decides
# otherwise — the safe direction for billing. tests/deriver/test_derivation_pause.py
# pins that every task type is classified.
# endregion
PAUSE_EXEMPT_TASK_TYPES: frozenset[str] = frozenset(
    {"deletion", "webhook", "scope_backfill", "scope_removal", "reconciler"}
)


def not_paused_clause(
    tenant_id: SQLColumnExpression[str | None],
    task_type: SQLColumnExpression[str] | str,
) -> ColumnElement[bool] | None:
    """Rows whose work may run: the tenant is live, and not paused unless the
    task type is exempt. None flag-off, where nothing is excluded."""
    # region ai
    # The pause seam, applied in SQL wherever the deriver takes work: the claim
    # (before ranking, so a paused whale contributes nothing to any round), the
    # in-unit fetches (so a unit held when the pause lands is released at its
    # next fetch), and the backlog metrics (so KEDA's eligible count and the
    # claim cannot disagree). Read live from tenants.derivation_paused, which
    # the control plane sets through the registry's PATCH: no in-process copy,
    # so no staleness window and no refresh to fail.
    #
    # NOT EXISTS rather than NOT IN: a tenant-less (reconciler) row matches no
    # tenants row and stays eligible by construction, where a bare NOT IN is
    # NULL-false and would silently starve that lane. The probe is served by the
    # partial index ix_tenants_derivation_paused, and the paused set is nearly
    # always empty. Flag-off returns None, so single-tenant SQL is unchanged.
    # endregion
    if not settings.MULTI_TENANT:
        return None
    paused_tenant = (
        select(models.Tenant.tenant_id)
        .where(
            models.Tenant.tenant_id == tenant_id,
            # ai: bare column, not IS TRUE — matches the partial index predicate exactly.
            models.Tenant.derivation_paused,
        )
        .exists()
    )
    # region ai
    # A tenant being deleted, or already gone, gets no work at all, exempt
    # types included: deletion, webhook and scope tasks write rows and vectors
    # the purge is deleting (see live_tenant_clause). The purge itself runs in
    # the tenant-less lane, which that clause always admits.
    # endregion
    live = live_tenant_clause(tenant_id)
    if isinstance(task_type, str):
        if task_type in PAUSE_EXEMPT_TASK_TYPES:
            return live
        return and_(live, ~paused_tenant)
    return and_(live, or_(task_type.in_(PAUSE_EXEMPT_TASK_TYPES), ~paused_tenant))


def unclaimed_work_unit_clause(
    work_unit_key: SQLColumnExpression[str],
) -> ColumnElement[bool]:
    """No claim row exists for this work unit, stale ones included."""
    return (
        ~select(models.ActiveQueueSession.id)
        .where(models.ActiveQueueSession.work_unit_key == work_unit_key)
        .exists()
    )


def active_queue_session_match(
    workspace_name: str,
    session_name: str | None = None,
) -> ColumnElement[bool]:
    """Match claim rows whose work unit belongs to this workspace (and session), flag-aware."""
    # region ai
    # Flag-off keys are {task_type}:{workspace}:{session?}:... — workspace at
    # split position 2, session at position 3. Under MULTI_TENANT tenant-scoped
    # keys gain a {tenant_id}: prefix, shifting both positions by one; rows are
    # additionally pinned to the ambient tenant via the tenant_id attribution
    # column (a position match alone would hit other tenants' rows for a
    # same-named workspace), and tenant-less (reconciler) rows are left to the
    # stale-claim GC that owns them. Fail closed flag-on with no ambient tenant —
    # every caller (API routes via require_auth, the deriver via
    # process_work_unit) is tenant-bound when the flag is on.
    # Known, pre-existing wrinkle both branches inherit: dream keys carry
    # workspace one position deeper ({task}:{dream_type}:{workspace}:...) and
    # scope keys carry session at the peer's position + 1, so those units are
    # missed here and swept by the stale-claim GC instead — unchanged behavior.
    # endregion
    if settings.MULTI_TENANT:
        tenant = tenant_context.get()
        if not tenant:
            raise ValueError(
                f"cannot match claim rows for workspace {workspace_name!r} "
                + "without a tenant when MULTI_TENANT is on"
            )
        workspace_position, session_position = 3, 4
        tenant_match: ColumnElement[bool] | None = (
            models.ActiveQueueSession.tenant_id == tenant
        )
    else:
        workspace_position, session_position = 2, 3
        tenant_match = None

    match: ColumnElement[bool] = (
        func.split_part(
            models.ActiveQueueSession.work_unit_key, ":", workspace_position
        )
        == workspace_name
    )
    if session_name is not None:
        match = and_(
            match,
            func.split_part(
                models.ActiveQueueSession.work_unit_key, ":", session_position
            )
            == session_name,
        )
    if tenant_match is not None:
        match = and_(tenant_match, match)
    return match


def queue_item_tenant_match() -> ColumnElement[bool] | None:
    """Pin a QueueItem row to the ambient tenant, flag-aware; None flag-off (compose conditionally, as claim_rows_query does with batch_threshold_clause, so flag-off SQL is unchanged)."""
    # region ai
    # tenant_id is the authoritative tenant-scoped column for queue rows, not
    # workspace_name or message_id: workspace_name is only unique per tenant
    # (every tenant has a "default" workspace) and message ids are unique
    # only within a tenant, so either can collide across tenants. tenant_id
    # does not. No migration backfills it (e5fe7f8bcf62 adds the column
    # nullable, unfilled); it holds because every tenant-bound writer
    # (src/deriver/enqueue.py's _stamp_tenant_id, the reconciler scheduler,
    # webhooks/events.py) sets it on insert, and any row that predates the
    # column was written flag-off (flag-on needs the column). If an undrained
    # flag-off queue is switched flag-on, those NULL rows are skipped here,
    # never misattributed. Rows with tenant_id
    # IS NULL flag-on are the tenant-less reconciler lane (workspace_name is
    # NULL there too, per the workspace_null_iff_reconciler check) and are
    # left alone here, exactly as active_queue_session_match above leaves
    # reconciler claim rows to the stale-claim GC that owns them. Fail closed
    # flag-on with no ambient tenant, same shape as active_queue_session_match:
    # every caller (API routes via require_auth, the deriver via
    # process_work_unit) is tenant-bound when the flag is on.
    # endregion
    if not settings.MULTI_TENANT:
        return None
    tenant = tenant_context.get()
    if not tenant:
        raise ValueError(
            "cannot match queue rows without a tenant when MULTI_TENANT is on"
        )
    return models.QueueItem.tenant_id == tenant


def queue_ids_locked_in_order(*conditions: ColumnElement[bool]) -> Select[Any]:
    """Ids of the matching queue rows, locked in id order, for an ``id IN (...)`` write.

    A predicate UPDATE or DELETE locks rows in whatever order its plan scans
    them, so two of them over overlapping rows can deadlock. Every multi-row
    write that can overlap another goes through this.
    """
    return (
        select(models.QueueItem.id)
        .where(*conditions)
        .order_by(models.QueueItem.id)
        .with_for_update()
    )


async def delete_queue_items_and_claims(
    db: AsyncSession,
    queue_conditions: Sequence[Sequence[ColumnElement[bool]]],
    claim_condition: ColumnElement[bool],
) -> None:
    """Delete queue rows, then the claim rows on their work units, in the caller's transaction.

    ``queue_conditions`` holds one predicate set per DELETE, run in order.
    Queue rows go first and in id order: a worker marking its batch done
    updates its queue rows (the batch trigger then locks the unit's
    ``queue_item_batches`` row) and then its claim row, so taking the claim
    rows first deadlocks against it.
    """
    tenant_match = queue_item_tenant_match()
    for conditions in queue_conditions:
        where = [*conditions] if tenant_match is None else [*conditions, tenant_match]
        await db.execute(
            delete(models.QueueItem).where(
                models.QueueItem.id.in_(queue_ids_locked_in_order(*where))
            )
        )
    await db.execute(delete(models.ActiveQueueSession).where(claim_condition))


# The claim ranks this many of each tenant's oldest eligible units for each
# worker (see claim_rows_query).
CLAIM_CANDIDATE_FANOUT = 4


def claim_rows_query(limit: int) -> Select[Any]:
    """The claim's locked candidate SELECT: the tenants holding least work in flight first, skipping rows a concurrent claimer holds."""
    # region ai
    # Fairness = round-robin over tenant_id, weighted by the concurrency a
    # tenant already holds. Ranks number each tenant's ELIGIBLE units
    # oldest-first, and the tenant's LIVE claim count is ADDED to that rank, so
    # the ordering key reads "how many units deep is this for its tenant,
    # counting what it is already running". A tenant with two units in flight
    # starts its next one at effective rank 3 and yields to every idle tenant's
    # rank 1 — fairness conserves granted concurrency, not queue position,
    # which is what stops a whale from holding every worker.
    #
    # Ranking over eligible rows ALONE lets a tenant already being processed
    # re-enter at rank 1 every round (it is charged nothing for the unit it
    # holds); moving eligibility OUTSIDE the subquery instead over-charges it,
    # because a claimed rank-1 unit would shadow its tenant's rank-2 and sink
    # it behind every other tenant regardless of how little that tenant holds.
    # The offset is the middle: a tenant is charged for what it holds and
    # nothing else. Stale claims are deliberately not counted — a crashed
    # worker's abandoned claim would otherwise penalize its tenant until the
    # GC reaps it.
    #
    # NULLs group as one partition, so the tenant-less reconciler lane is a
    # bucket in the rotation (its offset joins NULL-safely, hence IS NOT
    # DISTINCT FROM) and a flag-off deployment (every tenant_id NULL) adds one
    # constant offset to every row, leaving plain oldest-first — the ordering
    # is identical to the pre-fairness one. The window function cannot combine
    # with FOR UPDATE, hence the rank-then-join shape.
    #
    # One locking statement on purpose: FOR UPDATE SKIP LOCKED locks rows in
    # output order below the LIMIT, so a concurrent claimer's locked rows are
    # skipped and BACKFILLED from the sorted stream — both claimers fill their
    # batch, disjointly, with zero wasted claims. A two-step select-then-lock
    # variant loses that backfill (the loser picks the same blind candidates,
    # skips them all, and claims nothing for the poll). The cost of locking in
    # scheduling order is that a rare lock-order inversion against the enqueue
    # trigger's batch upserts can deadlock; Postgres's detector breaks it
    # and both sides retry — the enqueue in _insert_queue_records, the claim
    # on its next poll (the polling loop's catch-all backs off and continues).
    # endregion
    # The concurrency each tenant already holds. Sized by the fleet's live
    # workers, not by queue depth, so it stays a small aggregate.
    # region ai
    # Group and join on a COALESCEd key rather than joining with
    # IS NOT DISTINCT FROM. tenant_id is nullable (the tenant-less reconciler
    # lane), and IS NOT DISTINCT FROM is not a hashable join condition, so the
    # planner can only serve it with a Nested Loop over a Materialize -- one pass
    # over the whole inflight set for EVERY eligible row, so the claim's cost grows
    # with (pending units x tenants holding work) rather than with either alone.
    # The COALESCE form is plain equality, so it hash-joins instead; on a synthetic
    # backlog that was a ~6x drop in claim latency for an identical result.
    #
    # '' is a safe sentinel for "no tenant": tenant ids are non-empty by schema
    # (RESOURCE_NAME_PATTERN, min_length=1), so it can never collide with a real
    # one. Both sides must COALESCE or the NULL lane stops matching itself.
    # endregion
    # One expression object, used by both the SELECT and the GROUP BY: building it
    # twice emits two bind parameters, and Postgres then sees two different
    # expressions and rejects the grouping.
    inflight_tenant_key = func.coalesce(
        models.ActiveQueueSession.tenant_id, NO_TENANT_KEY
    )
    inflight = (
        select(
            inflight_tenant_key.label("tenant_key"),
            func.count().label("inflight_units"),
        )
        .where(models.ActiveQueueSession.last_updated >= stale_claim_cutoff())
        .group_by(inflight_tenant_key)
        .subquery()
    )

    # The candidates: the oldest eligible units of each tenant, not every unit.
    # A tenant adds at most `limit` units to a claim, because its rank grows
    # with its depth. Thus the claim ranks the same rows as a ranking over every
    # unit. CLAIM_CANDIDATE_FANOUT gives room for FOR UPDATE SKIP LOCKED: a
    # concurrent claimer skips the rows that another claimer locked, and takes
    # the rows after them. Every claimer uses the same window, sized from
    # WORKERS, so a small claim does not see a smaller window than a large one.
    # If more than CLAIM_CANDIDATE_FANOUT full claims lock one tenant at the
    # same time, a claim can be short. The next poll takes the rest.
    # The window does not limit the rows that the claim reads: to find its
    # eligible units, the claim reads past the paused units and the units
    # below the batch threshold of each tenant.
    per_tenant = max(limit, settings.DERIVER.WORKERS) * CLAIM_CANDIDATE_FANOUT
    batch = aliased(models.QueueItemBatch, name="claim_candidate")

    def oldest_eligible(tenant_match: ColumnElement[bool]) -> Select[Any]:
        stmt = select(
            batch.work_unit_key, batch.tenant_id, batch.oldest_created_at
        ).where(tenant_match, unclaimed_work_unit_clause(batch.work_unit_key))
        threshold_clause = batch_threshold_clause(batch)
        if threshold_clause is not None:
            stmt = stmt.where(threshold_clause)
        pause_clause = not_paused_clause(batch.tenant_id, batch.task_type)
        if pause_clause is not None:
            stmt = stmt.where(pause_clause)
        return stmt.order_by(
            batch.oldest_created_at.asc(), batch.work_unit_key.asc()
        ).limit(per_tenant)

    # The tenants that have batch rows, found by a skip scan of
    # ix_queue_item_batches_tenant_oldest_key: one index probe for each tenant,
    # not one row read for each unit.
    step = aliased(models.QueueItemBatch, name="tenant_step")
    tenants = (
        select(models.QueueItemBatch.tenant_id)
        .where(models.QueueItemBatch.tenant_id.is_not(None))
        .order_by(models.QueueItemBatch.tenant_id)
        .limit(1)
        .cte("claim_tenants", recursive=True)
    )
    tenants = tenants.union_all(
        select(
            select(step.tenant_id)
            .where(step.tenant_id > tenants.c.tenant_id)
            .order_by(step.tenant_id)
            .limit(1)
            .scalar_subquery()
        ).where(tenants.c.tenant_id.is_not(None))
    )
    tenant_candidates = oldest_eligible(batch.tenant_id == tenants.c.tenant_id).lateral(
        "tenant_candidates"
    )
    candidates = union_all(
        select(tenant_candidates).select_from(tenants).join(tenant_candidates, true()),
        # The tenant-less lane: the reconciler, and every row with MULTI_TENANT off.
        oldest_eligible(batch.tenant_id.is_(None)),
    ).subquery("claim_candidates")

    eligible_subq = (
        select(
            candidates.c.work_unit_key,
            candidates.c.oldest_created_at,
            (
                func.coalesce(inflight.c.inflight_units, 0)
                + func.row_number().over(
                    partition_by=candidates.c.tenant_id,
                    order_by=(
                        candidates.c.oldest_created_at.asc(),
                        candidates.c.work_unit_key.asc(),
                    ),
                )
            ).label("tenant_fair_rank"),
        )
        .outerjoin(
            inflight,
            func.coalesce(candidates.c.tenant_id, NO_TENANT_KEY)
            == inflight.c.tenant_key,
        )
        .subquery()
    )

    return (
        select(
            models.QueueItemBatch.work_unit_key,
            models.QueueItemBatch.task_type,
            models.QueueItemBatch.total_tokens,
            models.QueueItemBatch.oldest_created_at,
        )
        .join(
            eligible_subq,
            models.QueueItemBatch.work_unit_key == eligible_subq.c.work_unit_key,
        )
        .order_by(
            eligible_subq.c.tenant_fair_rank.asc(),
            eligible_subq.c.oldest_created_at.asc(),
            models.QueueItemBatch.work_unit_key.asc(),
        )
        .limit(limit)
        .with_for_update(skip_locked=True, of=models.QueueItemBatch)
    )


# Sentinel standing in for a NULL tenant_id in hash-joinable keys. Tenant ids are
# non-empty by schema (RESOURCE_NAME_PATTERN, min_length=1), so this cannot collide
# with a real one.
NO_TENANT_KEY = ""


def stale_claim_cutoff() -> datetime:
    return datetime.now(UTC) - timedelta(
        minutes=settings.DERIVER.STALE_SESSION_TIMEOUT_MINUTES
    )


def claim_heartbeat_interval_seconds() -> float:
    """How often an in-flight claim refreshes itself, well inside the stale cutoff.

    Derived from ``STALE_SESSION_TIMEOUT_MINUTES`` rather than configured
    separately: the two are halves of one invariant -- a heartbeat slower than the
    cutoff reaps live work -- and a second knob is a way for them to drift apart.
    A fifth of the window tolerates four consecutive failed beats before a claim
    is considered stale.
    """
    return max(5.0, settings.DERIVER.STALE_SESSION_TIMEOUT_MINUTES * 60 / 5)


def not_live_claimed_work_unit_clause(
    work_unit_key: SQLColumnExpression[str],
) -> ColumnElement[bool]:
    """No claim refreshed inside the stale timeout exists, so a stale claim leaves its work unit claimable."""
    return (
        ~select(models.ActiveQueueSession.id)
        .where(
            models.ActiveQueueSession.work_unit_key == work_unit_key,
            models.ActiveQueueSession.last_updated >= stale_claim_cutoff(),
        )
        .exists()
    )


async def cleanup_stale_work_units(db: AsyncSession) -> None:
    """Delete claim rows whose last update is older than the stale timeout."""
    stale_ids = (
        (
            await db.execute(
                select(models.ActiveQueueSession.id)
                .where(models.ActiveQueueSession.last_updated < stale_claim_cutoff())
                .order_by(models.ActiveQueueSession.last_updated)
                .with_for_update(skip_locked=True)
            )
        )
        .scalars()
        .all()
    )

    if stale_ids:
        await db.execute(
            delete(models.ActiveQueueSession).where(
                models.ActiveQueueSession.id.in_(stale_ids)
            )
        )
    await db.commit()


async def get_deriver_metrics(
    db: AsyncSession, *, count_embeddings: bool = True
) -> schemas.DeriverMetrics:
    """Count the outstanding deriver work in the whole database, read-only."""
    from src.reconciler.sync_vectors import backoff_eligible  # noqa: PLC0415

    # region ai
    # Reads the trigger-maintained queue_item_batches, not the queue: this poller
    # ran the same two GROUP BYs as the old claim path on every backlog-metrics
    # poll, the identical ~O(depth²) cost. sum(pending_count) equals the old
    # per-item count and min(oldest_created_at) the old per-item min by
    # construction of the triggers (see the queue_item_batches migration).
    # endregion
    eligible = (
        select(func.count())
        .select_from(models.QueueItemBatch)
        .where(not_live_claimed_work_unit_clause(models.QueueItemBatch.work_unit_key))
    )

    threshold_clause = batch_threshold_clause()
    if threshold_clause is not None:
        eligible = eligible.where(threshold_clause)

    # region ai
    # An excluded tenant's rows are filtered out of the claim, so nothing will
    # pick them up and they must not read as work waiting for a worker. Every
    # gauge that answers "is there anything to do" therefore drops them: KEDA
    # scales the deriver fleet off eligible_work_units, and outstanding-work
    # falls back to the pending count and the oldest pending age when eligible
    # and claimed are both zero — so leaving them in pending would hold the
    # fleet up for a backlog no worker can take, one level down from the same
    # bug. They are counted on their own gauge rather than dropped, so
    # suspended depth stays visible.
    #
    # The claim's own clause, so the two cannot drift apart.
    # endregion
    claimable_tenant_clause = not_paused_clause(
        models.QueueItemBatch.tenant_id, models.QueueItemBatch.task_type
    )
    excluded: Select[Any] | None = None
    paused_tenants: Select[Any] | None = None
    if claimable_tenant_clause is not None:
        # ai: grouped by tenant — the total is the sum; per-tenant depth is what an operator watches while a tenant is paused
        excluded = (
            select(models.QueueItemBatch.tenant_id, func.count())
            .select_from(models.QueueItemBatch)
            .where(
                not_live_claimed_work_unit_clause(models.QueueItemBatch.work_unit_key),
                ~claimable_tenant_clause,
            )
            .group_by(models.QueueItemBatch.tenant_id)
        )
        if threshold_clause is not None:
            excluded = excluded.where(threshold_clause)
        eligible = eligible.where(claimable_tenant_clause)
        paused_tenants = (
            select(func.count())
            .select_from(models.Tenant)
            .where(models.Tenant.derivation_paused)
        )

    claimed = (
        select(func.count())
        .select_from(models.ActiveQueueSession)
        .where(models.ActiveQueueSession.last_updated >= stale_claim_cutoff())
    )

    pending = select(
        func.coalesce(func.sum(models.QueueItemBatch.pending_count), 0),
        func.coalesce(
            func.extract(
                "epoch",
                func.now() - func.min(models.QueueItemBatch.oldest_created_at),
            ),
            0,
        ),
    )
    if claimable_tenant_clause is not None:
        pending = pending.where(claimable_tenant_clause)

    embeddings = select(
        func.count(),
        func.coalesce(
            func.sum(
                case(
                    (backoff_eligible(models.MessageEmbedding.last_sync_at), 1),
                    else_=0,
                )
            ),
            0,
        ),
    ).where(models.MessageEmbedding.sync_state == "pending")

    eligible_count = (await db.execute(eligible)).scalar_one()
    excluded_by_tenant: dict[str, int] = (
        {str(tenant_id): int(count) for tenant_id, count in await db.execute(excluded)}
        if excluded is not None
        else {}
    )
    excluded_count = sum(excluded_by_tenant.values())
    paused_count = (
        (await db.execute(paused_tenants)).scalar_one()
        if paused_tenants is not None
        else 0
    )
    claimed_count = (await db.execute(claimed)).scalar_one()
    pending_count, oldest_age = (await db.execute(pending)).one()
    ingest_pending, ingest_due = await _ingest_pending_counts(db)
    embeddings_pending, embeddings_due = (
        (await db.execute(embeddings)).one() if count_embeddings else (0, 0)
    )

    return schemas.DeriverMetrics(
        eligible_work_units=int(eligible_count),
        excluded_work_units=int(excluded_count),
        excluded_work_units_by_tenant=excluded_by_tenant,
        paused_tenants=int(paused_count),
        claimed_work_units=int(claimed_count),
        pending_items=int(pending_count),
        oldest_pending_age_seconds=float(oldest_age),
        embeddings_pending=int(embeddings_pending),
        embeddings_pending_due=int(embeddings_due),
        ingest_pending=ingest_pending,
        ingest_pending_due=ingest_due,
    )


async def _ingest_pending_counts(db: AsyncSession) -> tuple[int, int]:
    """Pending ingest records, and those the sweep should wake a deriver for.

    Due: old enough that the sweep, not their own request, queues them, and
    young enough to be worth waking a deriver for (see SWEEP_WAKE_WINDOW).
    """
    from src.deriver.ingest_enqueue import sweep_due_clause  # noqa: PLC0415

    total, due = (
        await db.execute(
            select(func.count(), func.count().filter(sweep_due_clause())).where(
                models.IngestRecord.derivation == "pending"
            )
        )
    ).one()
    return int(total), int(due)


async def get_queue_status(
    db: AsyncSession,
    workspace_name: str,
    session_name: str | None = None,
    *,
    observer: str | None = None,
    observed: str | None = None,
) -> schemas.QueueStatus:
    """
    Get the processing queue status, optionally filtered by observer, sender, and/or session.

    Only tracks user-facing task types: representation, summary, and dream.
    Internal infrastructure tasks (reconciler, webhook, deletion) are excluded.

    Note: completed_work_units reflects items since the last periodic queue
    cleanup, and failed_work_units items within the error retention window
    (DERIVER_QUEUE_ERROR_RETENTION_SECONDS), not lifetime totals.

    Args:
        db: Database session
        workspace_name: Name of the workspace
        session_name: Optional session name to filter by
        observer: Optional name of the observer to filter by
        observed: Optional name of the observed (message sender) to filter by
    """
    # Normalize empty strings to None for consistent handling
    normalized_observer = observer if observer else None
    normalized_observed = observed if observed else None
    normalized_session_name = session_name if session_name else None

    stmt = _build_queue_status_query(
        workspace_name,
        normalized_session_name,
        observer=normalized_observer,
        observed=normalized_observed,
    )
    result = await db.execute(stmt)
    rows = result.fetchall()

    counts = _process_queue_rows(rows)
    return _build_status_response(
        normalized_session_name,
        counts,
    )


async def get_deriver_status(
    db: AsyncSession,
    workspace_name: str,
    session_name: str | None = None,
    *,
    observer: str | None = None,
    observed: str | None = None,
) -> schemas.QueueStatus:
    """Deprecated: use get_queue_status."""

    return await get_queue_status(
        db=db,
        workspace_name=workspace_name,
        session_name=session_name,
        observer=observer,
        observed=observed,
    )


# Task types surfaced by the queue status endpoint.
_TRACKED_TASK_TYPES = ("representation", "summary", "dream")


def _build_queue_status_query(
    workspace_name: str,
    session_name: str | None,
    *,
    observer: str | None = None,
    observed: str | None = None,
) -> Select[Any]:
    """Build the queue status query: one row of counts per session_id."""
    observer_name_expr = models.QueueItem.payload["observer"].astext
    observed_name_expr = models.QueueItem.payload["observed"].astext

    # Marking an item errored also marks it processed, so the error column is
    # what tells a failed item from a completed one.
    is_completed = models.QueueItem.processed & models.QueueItem.error.is_(None)
    is_failed = models.QueueItem.processed & models.QueueItem.error.isnot(None)
    is_in_progress = (~models.QueueItem.processed) & (
        models.ActiveQueueSession.id.isnot(None)
    )
    is_pending = (~models.QueueItem.processed) & (
        models.ActiveQueueSession.id.is_(None)
    )

    # One row per session (NULL for session-less items such as dreams), so a
    # large backlog returns a few rows instead of one per queue item.
    stmt = (
        select(
            models.QueueItem.session_id,
            func.count().label("total"),
            func.count(case((is_completed, 1))).label("completed"),
            func.count(case((is_failed, 1))).label("failed"),
            func.count(case((is_in_progress, 1))).label("in_progress"),
            func.count(case((is_pending, 1))).label("pending"),
        )
        .select_from(models.QueueItem)
        .group_by(models.QueueItem.session_id)
        .order_by(models.QueueItem.session_id)
    )

    stmt = stmt.outerjoin(
        models.ActiveQueueSession,
        models.QueueItem.work_unit_key == models.ActiveQueueSession.work_unit_key,
    )

    stmt = stmt.where(models.QueueItem.workspace_name == workspace_name)
    # ai: queue has no RLS and workspace_name is unique only per tenant, so without this a "default" workspace's status counts every tenant's "default"
    queue_item_match = queue_item_tenant_match()
    if queue_item_match is not None:
        stmt = stmt.where(queue_item_match)

    # Only include user-facing task types
    stmt = stmt.where(models.QueueItem.task_type.in_(_TRACKED_TASK_TYPES))

    if session_name is not None:
        stmt = stmt.join(
            models.Session, models.QueueItem.session_id == models.Session.id
        )
        stmt = stmt.where(models.Session.name == session_name)

    peer_conditions = []
    if observer is not None:
        peer_conditions.append(observer_name_expr == observer)  # pyright: ignore
    if observed is not None:
        peer_conditions.append(observed_name_expr == observed)  # pyright: ignore
    if peer_conditions:
        stmt = stmt.where(or_(*peer_conditions))  # pyright: ignore

    return stmt


def _process_queue_rows(rows: Sequence[Row[Any]]) -> schemas.QueueCounts:
    """Sum the per-session rows into totals; session-less rows count only toward totals."""
    sessions: dict[str, schemas.SessionCounts] = {
        row.session_id: schemas.SessionCounts(
            completed=row.completed,
            failed=row.failed,
            in_progress=row.in_progress,
            pending=row.pending,
        )
        for row in rows
        if row.session_id
    }
    return schemas.QueueCounts(
        total=sum(row.total for row in rows),
        completed=sum(row.completed for row in rows),
        failed=sum(row.failed for row in rows),
        in_progress=sum(row.in_progress for row in rows),
        pending=sum(row.pending for row in rows),
        sessions=sessions,
    )


def _build_status_response(
    session_name: str | None,
    counts: schemas.QueueCounts,
) -> schemas.QueueStatus:
    """Build the final response object."""

    if session_name:
        return schemas.QueueStatus(
            total_work_units=counts.total,
            completed_work_units=counts.completed,
            failed_work_units=counts.failed,
            in_progress_work_units=counts.in_progress,
            pending_work_units=counts.pending,
        )

    sessions: dict[str, schemas.SessionQueueStatus] = {}
    for session_id, data in counts.sessions.items():
        total = data.completed + data.failed + data.in_progress + data.pending
        sessions[session_id] = schemas.SessionQueueStatus(
            session_id=session_id,
            total_work_units=total,
            completed_work_units=data.completed,
            failed_work_units=data.failed,
            in_progress_work_units=data.in_progress,
            pending_work_units=data.pending,
        )

    return schemas.QueueStatus(
        sessions=sessions if sessions else None,
        total_work_units=counts.total,
        completed_work_units=counts.completed,
        failed_work_units=counts.failed,
        in_progress_work_units=counts.in_progress,
        pending_work_units=counts.pending,
    )
