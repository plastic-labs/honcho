"""Workspace-level dialectic agent.

Answers queries across ALL peers in a workspace. Where DialecticAgent is
bound to a single (observer, observed) pair, this agent routes first —
workspace stats, active peers, and peer cards are prefetched for
orientation; message search is workspace-flat and reveals which peers
discussed a topic — and then recalls through the same pair-scoped
observation machinery, supplying the pair as tool arguments.

Observation search deliberately stays pair-scoped: it matches both the
(observer, observed) collection ownership and the per-pair vector-store
namespaces, and avoids retrieval dilution from a workspace-flat top-k. One
call may name several peers, which keeps a cross-peer question to one tool
round without giving up that scoping.

Design carried over from plastic-labs/honcho#373 (Dan), re-grown on the
current DialecticAgent seams instead of a base-class extraction.
"""

import logging
import time
from collections.abc import Callable
from typing import Any

from sqlalchemy import func, select

from src import crud
from src.config import DialecticLevelSettings, ReasoningLevel, settings
from src.dependencies import tracked_db
from src.dialectic import prompts
from src.dialectic.core import DialecticAgent
from src.llm.types import LLMTelemetryContext
from src.schemas import ResolvedDialecticConfiguration
from src.utils.agent_tools import (
    WORKSPACE_DIALECTIC_TOOLS,
    WORKSPACE_RECALL_TOOLS,
    WORKSPACE_TOOLS_MINIMAL,
    create_workspace_tool_executor,
    format_workspace_stats,
)
from src.utils.evidence import EvidenceAccumulator

logger = logging.getLogger(__name__)

# How many active peers (with their self peer cards) to inject at prefetch.
# Routing-obvious queries should resolve without a discovery tool round —
# each avoided tool round is a full model turn (~1.3s measured).
_PREFETCH_ACTIVE_PEERS = 5


class WorkspaceDialecticAgent(DialecticAgent):
    """Dialectic agent scoped to a whole workspace instead of a peer pair."""

    def __init__(
        self,
        workspace_name: str,
        session_name: str | None = None,
        metric_key: str | None = None,
        reasoning_level: ReasoningLevel = "low",
        session_id: str | None = None,
        session_allowlist: list[str] | None = None,
        evidence: EvidenceAccumulator | None = None,
        instructions: ResolvedDialecticConfiguration | None = None,
    ) -> None:
        super().__init__(
            workspace_name=workspace_name,
            session_name=session_name,
            observer="",
            observed="",
            metric_key=metric_key,
            reasoning_level=reasoning_level,
            session_id=session_id,
            session_allowlist=session_allowlist,
            evidence=evidence,
            instructions=instructions,
        )
        # Replace the pair-oriented system prompt with the workspace one.
        self.messages[0] = {
            "role": "system",
            "content": prompts.workspace_agent_system_prompt(
                {
                    name
                    for tool in self._select_tools()
                    if isinstance((name := tool.get("name")), str)
                },
                custom_instructions=self.instructions.custom_instructions,
            ),
        }

    # ------------------------------------------------------------------
    # DialecticAgent seams
    # ------------------------------------------------------------------

    def _layout_enabled(self) -> bool:
        # The pair layout doesn't describe a workspace, and __init__ replaces
        # the system prompt anyway.
        return False

    def _pair_brief_enabled(self) -> bool:
        # Counts and dreamer notes are per pair; there is no pair here.
        return False

    async def _prefetch_relevant_observations(self, query: str) -> str | None:
        """Orientation + routing prefetch: stats, active peers, peer cards.

        No semantic retrieval here — a workspace-flat observation top-k
        would be dominated by the most verbose peers. Instead give the
        agent what it needs to ROUTE: who is here, who is active, and what
        is known about them at a glance.
        """
        _ = query
        # Like the base agent, prefetch failure degrades to no prefetched
        # block rather than failing the whole request (the caller in
        # _prepare_query does not guard this).
        started = time.perf_counter()
        try:
            # region ai
            # A transaction, not the AUTOCOMMIT read engine: SET LOCAL needs one
            # to attach to (on the read engine it is a silent no-op), and it ends
            # with the transaction, so it never reaches the next user of the
            # pooled connection. Same reasoning as search_db in src/utils/search.
            # Under a large session allowlist these aggregates have run for over
            # a minute in prod (DEV-3501) before the agent's first model call.
            # endregion
            async with tracked_db("dialectic.workspace_prefetch") as db:
                timeout_ms = settings.DIALECTIC.WORKSPACE_PREFETCH_STATEMENT_TIMEOUT_MS
                if timeout_ms:
                    await db.execute(
                        select(
                            func.set_config(
                                "statement_timeout", f"{timeout_ms}ms", True
                            )
                        )
                    )
                stats = await crud.get_workspace_stats(
                    db,
                    self.workspace_name,
                    session_names=self.session_allowlist,
                )
                if stats.peer_count == 0:
                    return None
                peers = await crud.get_active_peers(
                    db,
                    self.workspace_name,
                    limit=_PREFETCH_ACTIVE_PEERS,
                    session_names=self.session_allowlist,
                )
                # `peers` is already allowlist-filtered, but a peer card is a
                # single cross-session aggregate: an in-scope peer's card can
                # still carry facts derived from sessions outside the scope.
                # Drop cards entirely under an allowlist — same rule the
                # get_peer_card tool enforces — and route on stats alone.
                cards: dict[str, list[str]] = {}
                if self.session_allowlist is None:
                    for peer in peers:
                        card = await crud.get_peer_card(
                            db,
                            workspace_name=self.workspace_name,
                            observer=peer.name,
                            observed=peer.name,
                        )
                        if card:
                            cards[peer.name] = card
        except Exception:
            logger.warning(
                "Failed to prefetch workspace overview for workspace=%s "
                + "allowlist_sessions=%s after %.0f ms",
                self.workspace_name,
                None if self.session_allowlist is None else len(self.session_allowlist),
                (time.perf_counter() - started) * 1000,
                exc_info=True,
            )
            return None

        return format_workspace_stats(stats, peers, cards)

    def _prefetch_heading(self) -> str:
        return "Workspace overview (prefetched)"

    def _prefetch_intro(self) -> str:
        return (
            "Workspace scale, the most active peers, and any known "
            "biographical facts about them. Use this to decide who is "
            "relevant, then read their representations with search_memory "
            "(pass every relevant peer in one call), or search_messages to "
            "find peers not listed here."
        )

    def _select_tools(self) -> list[dict[str, Any]]:
        tools = (
            WORKSPACE_TOOLS_MINIMAL
            if self.reasoning_level == "minimal"
            else WORKSPACE_DIALECTIC_TOOLS
        )
        # Mirror the base agent's allowlist rule, for both tools that cannot
        # honor an allowlist: reasoning chains traverse provenance across
        # sessions, and a peer card is one cross-session aggregate with no
        # per-session attribution. Both fail closed in their handlers too;
        # dropping them here avoids paying the schema tokens and a wasted
        # turn on a tool that can only refuse.
        if self.session_allowlist is not None:
            unscopable = {"get_reasoning_chain", "get_peer_card"}
            tools = [t for t in tools if t.get("name") not in unscopable]
        return tools

    def _tool_choice(
        self, level_settings: DialecticLevelSettings
    ) -> str | dict[str, Any] | None:
        """Require a tool call on the first turn.

        The pair agent prefetches the observations relevant to its query, so it
        can legitimately answer from context alone. This agent's prefetch is an
        orientation overview — scale, active peers, their cards — not the corpus.
        Left free to skip tools, the model treats that overview as everything it
        has: it answers when the overview happens to carry the fact, and
        otherwise writes out the search it should have run and asks the caller
        which option to take. Workspace chat has no caller to answer, so that
        response is dead on arrival.

        Recall is the job, so make the first search mandatory and let the loop
        relax to "auto" once a recall tool has run (see `_force_tools_until`).
        Any other value a level configures is passed through untouched, so this
        only overrides the two cases that let the model opt out entirely.
        """
        choice = level_settings.TOOL_CHOICE
        if choice is None or choice == "auto":
            return "required"
        return choice

    def _force_tools_until(self) -> frozenset[str] | None:
        """Only a recall tool satisfies the forced turn.

        "required" alone is met by any tool, and an orientation call such as
        `get_peer_card` returns what the prefetch already supplied. Gating on
        recall keeps the model searching until it has read the corpus.
        """
        return WORKSPACE_RECALL_TOOLS

    def _max_tool_iterations(self, level_settings: DialecticLevelSettings) -> int:
        """Add the workspace bonus to the level's limit.

        A pair query reads one representation; a workspace query routes first
        and then recalls, often over several peers. `minimal` is excluded
        because its single round is the level's whole contract.
        """
        if self.reasoning_level == "minimal":
            return level_settings.MAX_TOOL_ITERATIONS
        return (
            level_settings.MAX_TOOL_ITERATIONS
            + settings.DIALECTIC.WORKSPACE_EXTRA_TOOL_ITERATIONS
        )

    async def _create_tool_executor(self) -> Callable[[str, dict[str, Any]], Any]:
        return await create_workspace_tool_executor(
            workspace_name=self.workspace_name,
            session_name=self.session_name,
            session_allowlist=self.session_allowlist,
            run_id=self._run_id,
            agent_type="workspace_dialectic",
            parent_category="dialectic",
            evidence=self.evidence,
        )

    # Workspace chat shares the base "dialectic_chat" reasoning-trace name;
    # scope is distinguished by the agent_type/track_name below.

    def _telemetry_context(self, track_name: str | None = None) -> LLMTelemetryContext:
        return LLMTelemetryContext(
            workspace_name=self.workspace_name,
            call_purpose="dialectic.answer",
            parent_category="dialectic",
            agent_type="workspace_dialectic",
            run_id=self._run_id,
            trace_id=self._run_id,
            span_id=self._run_id,
            session_id=self.session_id,
            peer_name="(workspace)",
            track_name=track_name or "Workspace Dialectic Agent",
            custom_instructions=self.instructions.custom_instructions,
        )
