"""
Dream orchestrator for the specialist-based architecture.

This module coordinates the full dream cycle:
0. [Optional] Surprisal sampling: Pre-filter observations by geometric surprisal
1. Run deduction specialist (self-directed exploration, creates deductive observations)
2. Run induction specialist (self-directed exploration, creates inductive observations)

Specialists are self-directed agents that explore the observation space and create
higher-level observations. When surprisal sampling finds interesting observations,
they're passed as hints, but specialists are free to follow the evidence wherever it leads.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import sentry_sdk
from nanoid import generate as generate_nanoid
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src import crud, models
from src.config import settings
from src.crud.peer_card import AUTOMATIC_REBUILD_REASONS, PeerCardGuard
from src.dependencies import tracked_db
from src.dreamer.dream_scheduler import (
    WORK_LIST_BACKLOG_KEY,
    schedule_backlog_dream,
)
from src.dreamer.specialists import (
    SPECIALISTS,
    CardRefreshSpecialist,
    SpecialistResult,
)
from src.dreamer.surprisal import SurprisalScore  # type: ignore
from src.dreamer.working_memory import (
    DreamState,
    advance_cursor,
    load_dream_state,
    plan_cursor_move,
)
from src.exceptions import SurprisalError
from src.llm.runtime import CapturedAgentSpan, start_captured_span
from src.llm.types import LLMTelemetryContext
from src.schemas import DreamType
from src.telemetry.events import DreamRunEvent, emit
from src.telemetry.logging import (
    accumulate_metric,
    log_performance_metrics,
)
from src.utils.config_helpers import get_configuration
from src.utils.queue_payload import DreamPayload

logger = logging.getLogger(__name__)


@dataclass
class DreamResult:
    """Result of a dream cycle for telemetry reporting."""

    # Run identification
    run_id: str
    specialists_run: list[str]

    # Specialist outcomes
    deduction_success: bool
    induction_success: bool

    # Surprisal sampling
    surprisal_enabled: bool
    surprisal_conclusion_count: int

    # Aggregate metrics
    total_iterations: int
    total_duration_ms: float
    input_tokens: int
    output_tokens: int

    # Working state shown to the specialists; None when it failed to load
    state: DreamState | None = None


def _start_dream_trace(
    run_id: str,
    *,
    workspace_name: str,
    observer: str,
    observed: str,
    session_name: str | None,
    session_id: str | None,
    dream_type: str | None,
) -> CapturedAgentSpan | None:
    """Open the dream's trace root for span-tree exporters."""
    telemetry = LLMTelemetryContext(
        workspace_name=workspace_name,
        parent_category="dream",
        run_id=run_id,
        trace_id=run_id,
        span_id=run_id,
        session_id=session_id,
        observer=observer,
        observed=observed,
        peer_name=observed,
        track_name="Dream",
    )
    return start_captured_span(
        "trace",
        telemetry,
        input={
            "observer": observer,
            "observed": observed,
            "session_name": session_name,
            "dream_type": dream_type,
        },
    )


async def _dream_readable_sessions(
    db: AsyncSession,
    *,
    workspace_name: str,
    observer: str,
    observed: str,
    workspace: models.Workspace | None,
    configured_session: str | None,
) -> list[str]:
    """The sessions an unpinned dream may read messages from.

    Those the collection's explicit conclusions came from. The deriver formed
    those conclusions under each session's opt-outs, including whether the
    observed peer is modeled there, and the observer need not have joined a
    session its conclusions were written into. A dream checks only its
    configuration session's settings, so each other session must also allow
    dreaming and reasoning now.

    Returns:
        Session names, possibly empty, which makes message reads return nothing.
    """
    # ponytail: callers send this list as an IN list (one bind per session,
    # ~65k Postgres protocol cap); move to an EXISTS if a collection gets near that.
    allowed: list[str] = []
    for session in await crud.get_explicit_sessions(
        db, workspace_name, observer=observer, observed=observed
    ):
        if session.name != configured_session:
            resolved = get_configuration(None, session, workspace)
            if not (resolved.dream.enabled and resolved.reasoning.enabled):
                continue
        allowed.append(session.name)
    return allowed


async def run_dream(
    workspace_name: str,
    observer: str,
    observed: str,
    session_name: str | None = None,
    *,
    session_scoped: bool = True,
    dream_type: str | None = None,
    trigger_reason: str | None = None,
    delay_reason: str | None = None,
    documents_since_last_dream_at_schedule: int | None = None,
    document_threshold: int | None = None,
    queue_item_id: int | None = None,
) -> DreamResult | None:
    """
    Run a full dream cycle with optional surprisal-based sampling.

    The dream cycle runs specialists sequentially:
    0. [Optional] Surprisal sampling: Pre-filter observations by geometric surprisal
    1. Deduction specialist: Creates deductive observations from explicit facts
    2. Induction specialist: Creates inductive observations from patterns

    Uses short-lived DB sessions to avoid holding connections during LLM calls.

    Args:
        workspace_name: Workspace identifier
        observer: Observer peer name
        observed: Observed peer name
        session_name: The session whose configuration the dream runs under,
            and the session stamped on the observations it creates
        session_scoped: Whether message search stays in `session_name`. A
            dream scheduled for one session does; a scheduled dream, which
            takes the newest session only for configuration, reads every
            session its explicit conclusions came from that still allows
            dreaming and reasoning. A dream with no session reads that way too
    """
    if not settings.DREAM.ENABLED:
        return None

    run_id = generate_nanoid()
    task_name = f"dream_orchestrator_{run_id}"
    start_time = time.perf_counter()

    logger.info(
        f"[{run_id}] Starting dream cycle for {workspace_name}/{observer}/{observed}"
    )

    # Without a session there is nothing to pin to: read like a scheduled
    # dream, so each session's opt-outs are checked.
    session_scoped = session_scoped and session_name is not None

    # Short-lived DB session for config resolution
    async with tracked_db("dream.config") as db:
        if session_name is not None:
            session = await crud.get_session(
                db, workspace_name=workspace_name, session_name=session_name
            )
        else:
            session = None

        # Before anything the dream reads, so a deletion from here on refuses its card.
        peer_card_guard = await crud.get_peer_card_guard(
            db, workspace_name, observer=observer, observed=observed
        )
        workspace = await crud.get_workspace(db, workspace_name=workspace_name)
        configuration = get_configuration(None, session, workspace)
        resolved_session_id = session.id if session else None
    if not configuration.dream.enabled:
        logger.info(
            f"[{run_id}] Dreams disabled for {workspace_name}/{session_name}, skipping dream"
        )
        return None
    message_sessions: list[str] | None = None
    if not session_scoped:
        async with tracked_db("dream.sessions", read_only=True) as db:
            message_sessions = await _dream_readable_sessions(
                db,
                workspace_name=workspace_name,
                observer=observer,
                observed=observed,
                workspace=await crud.get_workspace(db, workspace_name=workspace_name),
                configured_session=session_name,
            )

    # Track specialist outcomes
    deduction_success = False
    induction_success = False
    surprisal_observation_count = 0
    deduction_result: SpecialistResult | None = None
    induction_result: SpecialistResult | None = None

    dream_trace = _start_dream_trace(
        run_id,
        workspace_name=workspace_name,
        observer=observer,
        observed=observed,
        session_name=session_name,
        session_id=resolved_session_id,
        dream_type=dream_type,
    )

    # Loaded once for both specialists, so deduction's writes don't change the
    # work list induction is shown and the cursor advances once per dream. Before
    # surprisal sampling reads any text, so a deletion from here on refuses the notes.
    state: DreamState | None = None
    try:
        state = await load_dream_state(
            workspace_name,
            observer=observer,
            observed=observed,
            include_work_list=True,
        )
    except Exception as e:
        logger.error(
            f"[{run_id}] Loading dream working state failed: {e}", exc_info=True
        )

    # Surprisal-based sampling (if enabled)
    # Specialists are self-directed by default - hints are optional suggestions
    exploration_hints: list[str] | None = None

    if settings.DREAM.SURPRISAL.ENABLED:
        logger.info(f"[{run_id}] Computing surprisal scores")
        try:
            from src.dreamer.surprisal import sample_observations_with_surprisal

            high_surprisal_obs = await sample_observations_with_surprisal(
                workspace_name=workspace_name,
                observer=observer,
                observed=observed,
            )

            logger.info(
                f"[{run_id}] Surprisal: Found {len(high_surprisal_obs)} high-surprisal observations"
            )
            surprisal_observation_count = len(high_surprisal_obs)
            accumulate_metric(
                task_name, "surprisal_observations", len(high_surprisal_obs), "count"
            )

            if len(high_surprisal_obs) > 0:
                # Use high-surprisal observations as hints for exploration
                exploration_hints = _create_queries_from_surprisal(high_surprisal_obs)
                logger.info(
                    f"[{run_id}] ✨ SURPRISAL HINTS: Suggesting {len(exploration_hints)} "
                    + "high-surprisal topics for specialists to investigate"
                )
                logger.info(
                    f"[{run_id}] Targeting observations with surprisal range: "
                    + f"{high_surprisal_obs[-1].surprisal:.3f} to {high_surprisal_obs[0].surprisal:.3f}"
                )
            else:
                logger.info(
                    f"[{run_id}] No high-surprisal observations - specialists will explore freely"
                )

        except SurprisalError as e:
            logger.error(f"[{run_id}] Surprisal sampling failed: {e}", exc_info=True)
            accumulate_metric(task_name, "surprisal_error", str(e), "blob")
            # Specialists will explore freely without hints

    # Specialist phase wrapped in try/finally so DreamRunEvent ALWAYS emits —
    # both for graceful failures (specialist raises Exception) AND unexpected
    # exceptions including CancelledError. The orphaned-child-event problem
    # before this fix: specialists.py:350 catches BaseException and re-raises,
    # but the orchestrator's old `except SpecialistExecutionError` clauses
    # didn't match anything actually raised in src/, so any real failure
    # propagated past the emit at the bottom of this function. Now: the
    # specialist try blocks catch Exception (CancelledError still propagates
    # correctly), and the outer try/finally guarantees the parent event fires.
    #
    # Pre-init aggregate locals so the function-level return below and the
    # finally's emit both see defined values even on an early exception.
    duration_ms = 0.0
    total_iterations = 0
    total_input_tokens = 0
    total_output_tokens = 0
    history = await crud.open_run(
        run_id=run_id,
        workspace_name=workspace_name,
        observer=observer,
        observed=observed,
        dream_type=dream_type,
        trigger_reason=trigger_reason,
    )
    try:
        # Run deduction specialist (manages its own DB sessions)
        logger.info(f"[{run_id}] Running deduction specialist")
        deduction_specialist = SPECIALISTS["deduction"]
        try:
            deduction_result = await deduction_specialist.run(
                workspace_name=workspace_name,
                observer=observer,
                observed=observed,
                session_name=session_name,
                hints=exploration_hints,
                configuration=configuration,
                parent_run_id=run_id,
                session_id=resolved_session_id,
                queue_item_id=queue_item_id,
                state=state,
                history=history,
                peer_card_guard=peer_card_guard,
                message_session_allowlist=message_sessions,
            )
            logger.info(
                f"[{run_id}] Deduction completed: {deduction_result.content[:200]}..."
            )
            accumulate_metric(
                task_name, "deduction_result", deduction_result.content, "blob"
            )
            deduction_success = deduction_result.success
        except Exception as e:
            # `Exception` (not `BaseException`) — CancelledError must still
            # propagate so the worker can shut down. SpecialistExecutionError
            # is no longer raised by `src/`, but the catch is broad enough to
            # cover provider/DB/tool/validation errors.
            logger.error(f"[{run_id}] Deduction specialist failed: {e}", exc_info=True)
            accumulate_metric(task_name, "deduction_error", str(e), "blob")

        # Run induction specialist (after deduction so it can see new deductive obs)
        logger.info(f"[{run_id}] Running induction specialist")
        induction_specialist = SPECIALISTS["induction"]
        try:
            induction_result = await induction_specialist.run(
                workspace_name=workspace_name,
                observer=observer,
                observed=observed,
                session_name=session_name,
                hints=exploration_hints,
                configuration=configuration,
                parent_run_id=run_id,
                session_id=resolved_session_id,
                queue_item_id=queue_item_id,
                state=state,
                history=history,
                peer_card_guard=peer_card_guard,
                message_session_allowlist=message_sessions,
            )
            logger.info(
                f"[{run_id}] Induction completed: {induction_result.content[:200]}..."
            )
            accumulate_metric(
                task_name, "induction_result", induction_result.content, "blob"
            )
            induction_success = induction_result.success
        except Exception as e:
            logger.error(f"[{run_id}] Induction specialist failed: {e}", exc_info=True)
            accumulate_metric(task_name, "induction_error", str(e), "blob")

        # Log final metrics
        duration_ms = (time.perf_counter() - start_time) * 1000
        accumulate_metric(task_name, "total_duration", duration_ms, "ms")

        logger.info(f"[{run_id}] Dream cycle completed in {duration_ms:.0f}ms")
        log_performance_metrics("dream_orchestrator", run_id)
    finally:
        # Emit DreamRunEvent unconditionally so analytics see a parent for
        # every DreamSpecialistEvent. Aggregation guards None specialist
        # results. Emit-side errors are swallowed by the global telemetry
        # path; a defensive try around event construction protects against
        # schema-validation surprises during partial state.
        if duration_ms == 0.0:
            duration_ms = (time.perf_counter() - start_time) * 1000
        if history is not None:
            await crud.close_run(
                history.run_id, succeeded=deduction_success and induction_success
            )
        if dream_trace is not None:
            dream_trace.end(
                output={
                    "deduction": deduction_result.content if deduction_result else None,
                    "induction": induction_result.content if induction_result else None,
                },
                is_error=not (deduction_success and induction_success),
            )
        try:
            total_iterations = (
                deduction_result.iterations if deduction_result else 0
            ) + (induction_result.iterations if induction_result else 0)
            total_input_tokens = (
                deduction_result.input_tokens if deduction_result else 0
            ) + (induction_result.input_tokens if induction_result else 0)
            total_output_tokens = (
                deduction_result.output_tokens if deduction_result else 0
            ) + (induction_result.output_tokens if induction_result else 0)
            emit(
                DreamRunEvent(
                    run_id=run_id,
                    workspace_name=workspace_name,
                    session_name=session_name,
                    observer=observer,
                    observed=observed,
                    specialists_run=["deduction", "induction"],
                    deduction_success=deduction_success,
                    induction_success=induction_success,
                    surprisal_enabled=settings.DREAM.SURPRISAL.ENABLED,
                    surprisal_conclusion_count=surprisal_observation_count,
                    total_iterations=total_iterations,
                    total_input_tokens=total_input_tokens,
                    total_output_tokens=total_output_tokens,
                    total_duration_ms=duration_ms,
                    # scheduling context threaded through the
                    # queue payload by check_and_schedule_dream.
                    dream_type=dream_type,
                    enabled_types_count=len(settings.DREAM.ENABLED_TYPES),
                    trigger_reason=trigger_reason,
                    delay_reason=delay_reason,
                    documents_since_last_dream_at_schedule=documents_since_last_dream_at_schedule,
                    document_threshold=document_threshold,
                )
            )
        except Exception:  # pragma: no cover - telemetry must not raise
            logger.debug("Failed to emit DreamRunEvent", exc_info=True)

    return DreamResult(
        run_id=run_id,
        specialists_run=["deduction", "induction"],
        deduction_success=deduction_success,
        induction_success=induction_success,
        surprisal_enabled=settings.DREAM.SURPRISAL.ENABLED,
        surprisal_conclusion_count=surprisal_observation_count,
        total_iterations=total_iterations,
        total_duration_ms=duration_ms,
        input_tokens=total_input_tokens,
        output_tokens=total_output_tokens,
        state=state,
    )


async def _start_card_rebuild(
    workspace_name: str, guard: PeerCardGuard, *, observer: str, observed: str
) -> bool:
    """Start a rebuild. Returns whether a cleared card needs a model run.

    With no conclusion left there is nothing to build from, and the card stays cleared.
    """
    pair = {"observer": observer, "observed": observed}
    async with tracked_db("dream.card_rebuild_start") as db:
        waiting = await crud.start_card_rebuild(db, workspace_name, guard, **pair)
        any_left = waiting and await db.scalar(
            select(models.Document.id)
            .where(
                models.Document.workspace_name == workspace_name,
                models.Document.observer == observer,
                models.Document.observed == observed,
                models.Document.deleted_at.is_(None),
            )
            .limit(1)
        )
        if waiting and not any_left:
            await crud.finish_card_rebuild(db, workspace_name, guard, **pair)
        await db.commit()
        return bool(any_left)


async def run_card_refresh_dream(
    workspace_name: str,
    observer: str,
    observed: str,
    session_name: str | None = None,
    *,
    rebuild: bool = False,
    dream_type: str | None = None,
    trigger_reason: str | None = None,
    delay_reason: str | None = None,
    queue_item_id: int | None = None,
) -> DreamResult | None:
    """
    Run a lightweight card-only refresh dream.

    Runs a single CardRefreshSpecialist restricted to peer-card tools
    (get_recent_observations, search_memory, get_session_summaries,
    edit_peer_card, update_peer_card; a rebuild only the last) with a low
    tool-iteration cap, higher for a rebuild. It never creates or deletes
    observations.

    Args:
        workspace_name: Workspace identifier
        observer: Observer peer name
        observed: Observed peer name
        session_name: Session identifier if specified
        rebuild: When True only the entries the user set are shown in the prompt,
            and the specialist rebuilds the rest from the observations present in
            the collection. It reads session summaries only to find candidates and
            keeps entries a current observation supports. Always on for a card a
            deletion cleared, whatever is passed.
    """
    if not settings.DREAM.ENABLED:
        return None

    run_id = generate_nanoid()
    task_name = f"dream_orchestrator_{run_id}"
    start_time = time.perf_counter()

    logger.info(
        f"[{run_id}] Starting card-refresh dream for {workspace_name}/{observer}/{observed} (rebuild={rebuild})"
    )

    # Short-lived DB session for config resolution
    async with tracked_db("dream.config") as db:
        if session_name is not None:
            session = await crud.get_session(
                db, workspace_name=workspace_name, session_name=session_name
            )
        else:
            session = None

        # Before anything the dream reads, so a deletion from here on refuses its card.
        peer_card_guard = await crud.get_peer_card_guard(
            db, workspace_name, observer=observer, observed=observed
        )
        workspace = await crud.get_workspace(db, workspace_name=workspace_name)
        configuration = get_configuration(None, session, workspace)
        resolved_session_id = session.id if session else None
    if not configuration.dream.enabled:
        logger.info(
            f"[{run_id}] Dreams disabled for {workspace_name}/{session_name}, skipping card refresh"
        )
        return None
    if not configuration.peer_card.create:
        logger.info(
            f"[{run_id}] Peer card creation disabled for {workspace_name}, skipping card refresh"
        )
        return None
    needed = await _start_card_rebuild(
        workspace_name, peer_card_guard, observer=observer, observed=observed
    )
    # Several deletions can queue rebuilds that one run serves.
    if trigger_reason in AUTOMATIC_REBUILD_REASONS and not needed:
        logger.info(
            f"[{run_id}] No peer card to rebuild for {workspace_name}/{observer}/{observed}"
        )
        return None
    rebuild = rebuild or needed

    specialist_success = False
    specialist_result: SpecialistResult | None = None
    duration_ms = 0.0
    dream_trace = _start_dream_trace(
        run_id,
        workspace_name=workspace_name,
        observer=observer,
        observed=observed,
        session_name=session_name,
        session_id=resolved_session_id,
        dream_type=dream_type,
    )
    history = await crud.open_run(
        run_id=run_id,
        workspace_name=workspace_name,
        observer=observer,
        observed=observed,
        dream_type=dream_type,
        trigger_reason=trigger_reason,
    )
    try:
        specialist = CardRefreshSpecialist(rebuild=rebuild)
        try:
            specialist_result = await specialist.run(
                workspace_name=workspace_name,
                observer=observer,
                observed=observed,
                session_name=session_name,
                configuration=configuration,
                parent_run_id=run_id,
                session_id=resolved_session_id,
                queue_item_id=queue_item_id,
                history=history,
                peer_card_guard=peer_card_guard,
            )
            logger.info(
                f"[{run_id}] Card refresh completed: {specialist_result.content[:200]}..."
            )
            accumulate_metric(
                task_name, "card_refresh_result", specialist_result.content, "blob"
            )
            specialist_success = specialist_result.success
            if rebuild and specialist_success:
                async with tracked_db("dream.card_rebuilt") as db:
                    await crud.finish_card_rebuild(
                        db,
                        workspace_name,
                        peer_card_guard,
                        observer=observer,
                        observed=observed,
                    )
                    await db.commit()
        except Exception as e:
            # Exception (not BaseException) — CancelledError must propagate so
            # the worker can shut down; the finally still emits the run event.
            logger.error(
                f"[{run_id}] Card refresh specialist failed: {e}", exc_info=True
            )
            accumulate_metric(task_name, "card_refresh_error", str(e), "blob")

        duration_ms = (time.perf_counter() - start_time) * 1000
        accumulate_metric(task_name, "total_duration", duration_ms, "ms")
        logger.info(f"[{run_id}] Card-refresh dream completed in {duration_ms:.0f}ms")
        log_performance_metrics("dream_orchestrator", run_id)
    finally:
        # Emit DreamRunEvent unconditionally so analytics see a parent for the
        # specialist event, mirroring run_dream. Card refresh is a
        # deduction-family run, so its outcome rides on deduction_success.
        if duration_ms == 0.0:
            duration_ms = (time.perf_counter() - start_time) * 1000
        if history is not None:
            await crud.close_run(history.run_id, succeeded=specialist_success)
        if dream_trace is not None:
            dream_trace.end(
                output=specialist_result.content if specialist_result else None,
                is_error=not specialist_success,
            )
        try:
            emit(
                DreamRunEvent(
                    run_id=run_id,
                    workspace_name=workspace_name,
                    session_name=session_name,
                    observer=observer,
                    observed=observed,
                    specialists_run=["card_refresh"],
                    deduction_success=specialist_success,
                    induction_success=False,
                    surprisal_enabled=False,
                    surprisal_conclusion_count=0,
                    total_iterations=(
                        specialist_result.iterations if specialist_result else 0
                    ),
                    total_input_tokens=(
                        specialist_result.input_tokens if specialist_result else 0
                    ),
                    total_output_tokens=(
                        specialist_result.output_tokens if specialist_result else 0
                    ),
                    total_duration_ms=duration_ms,
                    dream_type=dream_type,
                    enabled_types_count=len(settings.DREAM.ENABLED_TYPES),
                    trigger_reason=trigger_reason,
                    delay_reason=delay_reason,
                )
            )
        except Exception:  # pragma: no cover - telemetry must not raise
            logger.debug("Failed to emit DreamRunEvent", exc_info=True)

    return DreamResult(
        run_id=run_id,
        specialists_run=["card_refresh"],
        deduction_success=specialist_success,
        induction_success=False,
        surprisal_enabled=False,
        surprisal_conclusion_count=0,
        total_iterations=specialist_result.iterations if specialist_result else 0,
        total_duration_ms=duration_ms,
        input_tokens=specialist_result.input_tokens if specialist_result else 0,
        output_tokens=specialist_result.output_tokens if specialist_result else 0,
    )


def _create_queries_from_surprisal(
    high_surprisal_obs: list[SurprisalScore],
) -> list[str]:
    """
    Create search queries from high-surprisal observations.

    Strategy: Use observation content as semantic search queries.
    Truncate if too long (>200 chars).

    Args:
        high_surprisal_obs: List of SurprisalScore objects

    Returns:
        List of query strings (max 10)
    """
    queries: list[Any] = []
    for score in high_surprisal_obs:
        content = score.observation.content
        if len(content) > 200:
            content = content[:200] + "..."
        queries.append(content)
    return queries[:10]  # Limit to 10 queries


@sentry_sdk.trace
async def process_dream(
    payload: DreamPayload,
    workspace_name: str,
    *,
    queue_item_id: int | None = None,
) -> None:
    """
    Process a dream task by performing collection maintenance operations.

    Args:
        payload: The dream task payload containing workspace, peer, and dream type information
    """
    logger.info(
        f"""
(っ- ‸ - ς)ᶻ z 𐰁 ᶻ z 𐰁 ᶻ z 𐰁\n
DREAM: {payload.dream_type} documents for {workspace_name}/{payload.observer}/{payload.observed}\n
𐰁 z ᶻ 𐰁 z ᶻ 𐰁 z ᶻ(っ- ‸ - ς)"""
    )

    try:
        match payload.dream_type:
            case DreamType.OMNI:
                result = await run_dream(
                    workspace_name=workspace_name,
                    observer=payload.observer,
                    observed=payload.observed,
                    session_name=payload.session_name,
                    session_scoped=payload.session_scoped,
                    # scheduling context — propagated to DreamRunEvent.
                    dream_type=payload.dream_type.value,
                    trigger_reason=payload.trigger_reason,
                    delay_reason=payload.delay_reason,
                    documents_since_last_dream_at_schedule=payload.documents_since_last_dream_at_schedule,
                    document_threshold=payload.document_threshold,
                    queue_item_id=queue_item_id,
                )

                # Log completion (telemetry event already emitted in run_dream)
                if result is not None:
                    logger.info(
                        f"Dream completed: run_id={result.run_id}, "
                        + f"iterations={result.total_iterations}, "
                        + f"duration={result.total_duration_ms:.0f}ms"
                    )

                    any_succeeded = result.deduction_success or result.induction_success
                    all_succeeded = (
                        result.deduction_success and result.induction_success
                    )
                    # Work-list conclusions this dream left for the next one.
                    # They are kept out of the recorded count, so the scheduler
                    # still sees them as new, and a follow-up dream is
                    # scheduled for them below.
                    backlog = 0
                    if result.state is not None:
                        _, backlog = plan_cursor_move(
                            result.state,
                            any_specialist_succeeded=any_succeeded,
                            all_specialists_succeeded=all_succeeded,
                        )
                    # When nothing ran, the next dream waits for new
                    # conclusions rather than retrying on a timer.
                    follow_up = backlog if any_succeeded else 0

                    # Both guard fields advance together only on successful consolidation.
                    now_iso = datetime.now(UTC).isoformat()
                    async with tracked_db("dream.guard_pair_write") as db:
                        collection = await crud.get_collection(
                            db,
                            workspace_name,
                            observer=payload.observer,
                            observed=payload.observed,
                            with_for_update=True,
                        )
                        current_explicit_count = collection.explicit_count
                        dream_meta = dict(collection.internal_metadata.get("dream", {}))
                        dream_meta["last_dream_at"] = now_iso
                        dream_meta["last_dream_document_count"] = max(
                            0, current_explicit_count - backlog
                        )
                        dream_meta[WORK_LIST_BACKLOG_KEY] = follow_up
                        await crud.update_collection_internal_metadata(
                            db,
                            workspace_name,
                            payload.observer,
                            payload.observed,
                            update_data={"dream": dream_meta},
                        )

                    # Skipped only when nothing ran and nothing was shown.
                    if any_succeeded or result.state is not None:
                        await advance_cursor(
                            workspace_name,
                            observer=payload.observer,
                            observed=payload.observed,
                            state=result.state,
                            run_id=result.run_id,
                            any_specialist_succeeded=any_succeeded,
                            all_specialists_succeeded=all_succeeded,
                        )
                    if follow_up:
                        await schedule_backlog_dream(
                            workspace_name,
                            observer=payload.observer,
                            observed=payload.observed,
                        )

            case DreamType.CARD_REFRESH:
                # Card-only refresh: never touches observations and never
                # advances the omni dream guard pair (last_dream_at /
                # last_dream_document_count) — a card refresh must not delay
                # or satisfy consolidation scheduling.
                result = await run_card_refresh_dream(
                    workspace_name=workspace_name,
                    observer=payload.observer,
                    observed=payload.observed,
                    session_name=payload.session_name,
                    rebuild=payload.rebuild,
                    queue_item_id=queue_item_id,
                    dream_type=payload.dream_type.value,
                    trigger_reason=payload.trigger_reason,
                    delay_reason=payload.delay_reason,
                )
                if result is not None:
                    logger.info(
                        f"Card-refresh dream completed: run_id={result.run_id}, "
                        + f"iterations={result.total_iterations}, "
                        + f"duration={result.total_duration_ms:.0f}ms"
                    )

    except Exception as e:
        logger.error(
            f"Error processing dream task {payload.dream_type} for {payload.observer}/{payload.observed}: {str(e)}",
            exc_info=True,
        )
        if settings.SENTRY.ENABLED:
            sentry_sdk.capture_exception(e)
        # Don't re-raise - we want to mark the dream task as processed even if it fails
