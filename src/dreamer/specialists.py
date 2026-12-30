"""
Agentic specialists for the dream cycle.

Each specialist is a fully autonomous agent that:
1. Receives probing questions as entry points
2. Uses tools to search for relevant observations
3. Creates new observations (deductive or inductive)
4. Can delete duplicates (deduction only)
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

from nanoid import generate as generate_nanoid

from src import crud
from src.config import ConfiguredModelSettings, settings
from src.crud.dream_history import DreamHistoryTarget
from src.crud.peer_card import PeerCardGuard
from src.dependencies import tracked_db
from src.dreamer.working_memory import (
    UPDATE_NOTES_TOOL,
    DreamState,
    LoadedNotes,
    format_notes,
    format_work_list,
    load_notes_for_pass,
    make_update_notes_handler,
    notes_share_tokens,
    notes_system_section,
)
from src.exceptions import ValidationException
from src.llm import HonchoLLMCallResponse, honcho_llm_call
from src.llm.types import LLMTelemetryContext
from src.schemas import ResolvedConfiguration
from src.telemetry import prometheus_metrics
from src.telemetry.events import DreamSpecialistEvent, emit
from src.telemetry.logging import accumulate_metric, log_performance_metrics
from src.telemetry.prometheus.metrics import TokenTypes
from src.utils.agent_tools import (
    CARD_REFRESH_SPECIALIST_TOOLS,
    DEDUCTION_SPECIALIST_TOOLS,
    INDUCTION_SPECIALIST_TOOLS,
    MAX_PEER_CARD_FACTS,
    ToolContext,
    create_tool_executor,
    get_tool_handler,
)
from src.utils.formatting import custom_instructions_section
from src.utils.memory_brief import format_memory_counts, memory_layout_section
from src.utils.tokens import estimate_tokens
from src.utils.types import ToolResult, get_current_iteration

logger = logging.getLogger(__name__)


def _require_specialist_model_config(
    model_config: ConfiguredModelSettings | None,
    *,
    specialist_name: str,
) -> ConfiguredModelSettings:
    if model_config is None:
        raise ValidationException(
            f"{specialist_name} MODEL_CONFIG must be resolved before use"
        )
    return model_config


@dataclass
class SpecialistResult:
    """Result of a specialist run for telemetry and aggregation."""

    run_id: str
    specialist_type: str
    iterations: int
    tool_calls_count: int
    input_tokens: int
    output_tokens: int
    duration_ms: float
    success: bool
    content: str


# Tool names to exclude when peer card creation is disabled
PEER_CARD_TOOL_NAMES = {"update_peer_card", "edit_peer_card"}

# Opening instruction when the since-last-dream list is in the prompt; it
# replaces "start with get_recent_observations", which would re-fetch it.
WORK_LIST_START = (
    "Start from the conclusions under NEW SINCE THE LAST DREAM, and search "
    + "older memory only where they bear on it."
)

# Tools that only read memory. They are refused during the write window and
# left out of the final call at the limit.
SEARCH_TOOL_NAMES = frozenset(
    {
        "get_recent_observations",
        "get_session_summaries",
        "search_memory",
        "get_source_messages",
        "search_messages",
    }
)


def write_window_size(limit: int) -> int:
    """Iterations reserved for writes at the end of a pass of `limit` rounds."""
    override = settings.DREAM.WRITE_WINDOW_ITERATIONS
    # 15% rounded half up: 2 for both deduction (12) and induction (10).
    size = override if override is not None else int(limit * 0.15 + 0.5)
    # Leave at least one round for searching, unless the limit is one round.
    return min(max(1, limit - 1), max(1, size))


def _reserved_calls_phrase(first: int, limit: int) -> str:
    if first == limit:
        return f"Call {limit} is"
    if first + 1 == limit:
        return f"Calls {first} and {limit} are"
    return f"Calls {first} to {limit} are"


def dream_budget_line(window: int) -> Callable[[int, int], str | None]:
    """Budget line for a dreamer pass whose last `window` rounds are writes only."""

    def line(used: int, limit: int) -> str | None:
        if used >= limit:
            # The loop is about to make its final call, which says so itself.
            return None
        first_write_round = limit - window + 1
        if used + 1 >= first_write_round:
            return (
                f"Tool calls used: {used} of {limit}. Searches are now refused: "
                + "write what you have decided on, or finish with DONE."
            )
        reserved = _reserved_calls_phrase(first_write_round, limit)
        return (
            f"Tool calls used: {used} of {limit}. {reserved} for writing; "
            + "searches will be refused."
        )

    return line


def budget_system_section(limit: int, window: int) -> str:
    """System-prompt section explaining the budget and the write window."""
    reserved = "is" if window == 1 else "are"
    last = "last call" if window == 1 else f"last {window} calls"
    return f"""## BUDGET

You have {limit} tool calls. The {last} {reserved} reserved for writing: searches made then are refused. After each round of results, a line tells you how many calls you have used. If you reach the limit, you get one final call that can only write.

Ending without writing anything is a valid outcome when nothing new is worth writing. Finish with DONE."""


def _handler_resolver(
    first_write_round: int | None,
    extra_handlers: dict[str, Callable[[ToolContext, dict[str, Any]], Any]],
) -> Callable[[str], Callable[[ToolContext, dict[str, Any]], Any] | None]:
    """Handler lookup for a dreamer pass.

    Refuses search tools from `first_write_round` on (None means never), and
    serves `extra_handlers` for tools outside the shared handler table.
    """

    async def refuse(_ctx: ToolContext, _tool_input: dict[str, Any]) -> ToolResult:
        return ToolResult(
            content=(
                "Searches are refused for the rest of this pass. Write what you "
                + "have decided on now, or finish with DONE."
            ),
            metadata={"refused": True},
        )

    def resolve(tool_name: str) -> Callable[[ToolContext, dict[str, Any]], Any] | None:
        if (
            first_write_round is not None
            and tool_name in SEARCH_TOOL_NAMES
            and get_current_iteration() >= first_write_round
        ):
            return refuse
        if tool_name in extra_handlers:
            return extra_handlers[tool_name]
        return get_tool_handler(tool_name)

    return resolve


# Shared PEER CARD system-prompt section (identity-store taxonomy + rules).
# Used by DeductionSpecialist and CardRefreshSpecialist; the closing paragraph
# depends on whether the specialist can edit single entries.
_PEER_CARD_RULES = """

## PEER CARD (REQUIRED)

The peer card is the target observee's identity store: stable identity markers that distinguish this entity from others and persist across interactions. Behavior, tendencies, transient state, and episodic facts belong in observations, not on the peer card.

A peer can be anything with identity that changes over time — a human, an agent, a codebase, a team, an organization. Do not assume the target observee is human. Do not require any field; empty is the correct output when evidence is absent.

### Allowed entry kinds

Each entry must start with one of these four prefixes (exact case, followed by a space):

- `IDENTITY: ...` — canonical name, kind, aliases, IDs
  - `IDENTITY: Name: Alice`
  - `IDENTITY: Kind: Python monorepo`
  - `IDENTITY: Version: 4.2`
  - `IDENTITY: Aliases: alice@example.com`
- `ATTRIBUTE: ...` — stable durable property of the entity (including explicitly stated standing preferences)
  - `ATTRIBUTE: Location: NYC`
  - `ATTRIBUTE: Language: Python`
  - `ATTRIBUTE: Prefers tea`
  - `ATTRIBUTE: Charter: ship Honcho infrastructure`
  - `ATTRIBUTE: Maintains: the billing service`
  - `ATTRIBUTE: Tool: Zed`
- `RELATIONSHIP: ...` — durable link to another entity
  - `RELATIONSHIP: Spouse: Bob`
  - `RELATIONSHIP: Maintainer: vineeth`
  - `RELATIONSHIP: Members: vineeth, rajat`
- `INSTRUCTION: ...` — standing rule of engagement that the target observee has explicitly stated (do/don't for the observer). Only when explicit; never inferred from behavior.
  - `INSTRUCTION: Call me Vee`
  - `INSTRUCTION: Never push to main without review`

### Rules

1. **Durable.** An entry must hold for months, not just for the current task, week, or conversation. Ongoing roles and responsibilities, projects the target observee works on, things it owns or maintains, and the tools and environments it works in all qualify. One-off events, single tasks, and current state do not. When evidence shows an entry has ended (a project finished, a tool replaced), remove or update it.
2. **Subject is the target observee.** Every entry must be a fact about the target observee, not about another participant in the session. Never write facts about co-occurring peers into the card, no matter how frequently they appear in the messages.
3. **Evidence-grounded.** Only write what the target observee has explicitly stated, or what another participant has explicitly stated about the target observee with the target observee's assent. No "general knowledge" inferences (`"co-founder"` does not imply an age; mentioning a colleague does not imply a family relationship).
4. **Type-agnostic.** The target observee may not be human. Do not require name/age/location/family/occupation fields.
5. **No behavioral content.** TRAITs, behavioral tendencies, patterns, and inferred preferences belong in observations, not on the peer card. Do not write `TRAIT:` entries or behavioral `PREFERENCE:` entries — they will be rejected.
6. **No evidence bundles.** Each entry is one concise fact. No `e.g.` clauses, no parenthetical example lists, no semicolon-separated value dumps.
7. **No pronouns.** Write each entry without a pronoun for the target observee (`ATTRIBUTE: Works on an Azure VM`, not "where he works"). Never infer gender or pronouns; record pronouns only as an `IDENTITY:` entry the target observee stated.

### Migrating an existing peer card

The CURRENT PEER CARD shown in the user message may contain entries from an older format that do not start with an allowed prefix (e.g. `Name: Alice`, `Lives in NYC`, `TRAIT: Analytical`, `PREFERENCE: Detailed explanations`). When you call `update_peer_card`, you are responsible for re-emitting the entries you want to keep — entries you omit are dropped, and entries without an allowed prefix are silently rejected.

For each legacy entry:

- If it is still a valid identity marker, re-emit it under the correct prefix and keep the original content where reasonable. Examples:
  - `Name: Alice` → `IDENTITY: Name: Alice`
  - `Lives in NYC` → `ATTRIBUTE: Location: NYC`
  - `Works at Google` → `ATTRIBUTE: Employer: Google`
  - `INSTRUCTION: Call me Vee` → keep as is (already correctly prefixed)
- Drop entries that violate the rules above: behavioral `TRAIT:` lines, inferred behavioral `PREFERENCE:` lines, one-off events, transient state, evidence bundles. Do not re-prefix them — they are not identity markers.

When in doubt about a specific legacy entry, prefer migrating it (so valid info isn't lost) over dropping it. Splitting one dense legacy entry into multiple correctly-prefixed entries is fine and encouraged (e.g. a semicolon-separated `Tech Stack:` dump can become several `ATTRIBUTE:` lines, one per durable tool/platform)."""

_PEER_CARD_REWRITE_ONLY = f"""

Call `update_peer_card` with the complete deduplicated list when there is a durable identity update to record, or when the existing card needs migration. Entries that do not start with one of the four allowed prefixes will be rejected. The card holds at most {MAX_PEER_CARD_FACTS} entries."""

_PEER_CARD_WITH_EDITS = f"""

### Changing the card

Use `edit_peer_card` for changes: put new entries in `add`, and entries that are wrong, ended, or superseded in `remove`, copied exactly from the card. Replace an entry by removing its old text and adding the new text in one call. Use `update_peer_card` only to rewrite the whole card, such as when migrating legacy entries. Entries that do not start with one of the four allowed prefixes will be rejected.

The card holds at most {MAX_PEER_CARD_FACTS} entries. A full card still takes changes: make room by removing the entries that matter least in the same call that adds new ones."""


def peer_card_system_section(*, can_edit: bool) -> str:
    """The PEER CARD system-prompt section.

    Args:
        can_edit: Whether the specialist has `edit_peer_card`. Without it the
            section tells the agent to send the complete list to
            `update_peer_card`.
    """
    return _PEER_CARD_RULES + (
        _PEER_CARD_WITH_EDITS if can_edit else _PEER_CARD_REWRITE_ONLY
    )


def custom_instructions_prompt(
    configuration: ResolvedConfiguration | None, *, peer_card_enabled: bool
) -> str:
    """Render the dream and peer card custom instructions for a specialist.

    Peer card instructions are additive on top of the dream instructions and
    only apply when the specialist can write the card.
    """
    if configuration is None:
        return ""
    sections = [custom_instructions_section(configuration.dream.custom_instructions)]
    if peer_card_enabled:
        sections.append(
            custom_instructions_section(
                configuration.peer_card.custom_instructions,
                heading="PEER CARD CUSTOM INSTRUCTIONS:",
                note="Apply these within the allowed entry kinds and rules of the PEER CARD section.",
            )
        )
    return "".join(f"\n\n{section}" for section in sections if section)


def _custom_instructions_telemetry(
    configuration: ResolvedConfiguration | None, *, peer_card_enabled: bool
) -> dict[str, Any]:
    """DreamSpecialistEvent fields for the instructions actually injected."""
    if configuration is None:
        return {}
    fields: dict[str, Any] = {
        "custom_instructions_tokens": estimate_tokens(
            configuration.dream.custom_instructions
        ),
        "custom_instructions_source": configuration.dream.custom_instructions_source,
    }
    if peer_card_enabled:
        fields["peer_card_custom_instructions_tokens"] = estimate_tokens(
            configuration.peer_card.custom_instructions
        )
        fields["peer_card_custom_instructions_source"] = (
            configuration.peer_card.custom_instructions_source
        )
    return fields


class BaseSpecialist(ABC):
    """Base class for agentic specialists."""

    name: str = "base"
    # Whether this specialist is allowed to write to the peer card. Defaults to True;
    # specialists that should never touch the card (e.g., induction) override to False.
    can_update_peer_card: bool = True
    # Whether the current peer card is fetched and injected into the user prompt.
    # Card-refresh runs in rebuild mode set this to False: they are shown only the
    # entries the user set, and reconstruct the rest from observations.
    inject_peer_card: bool = True
    # Subclasses can override to customize the peer card update instruction
    peer_card_update_instruction: str = (
        "Only update this with durable identity markers via `update_peer_card`.\n"
        + "If you update it, send the full deduplicated list and remove stale entries."
    )
    # Shown in place of the card when the target observee has none yet, so the
    # model still knows the card is its job. Without it an empty card left the
    # section out entirely, and a cleared card stayed empty (DEV-3588).
    empty_peer_card_instruction: str = (
        "If the evidence supports durable identity markers, build it with "
        + "`update_peer_card`. Otherwise leave it empty: an entry that only "
        + "restates the target observee's id adds nothing."
    )
    # Whether the specialist gets working memory: the memory layout, counts and
    # work list; the budget line and write window; and working notes.
    uses_working_memory: bool = True
    # Offer the write tools on the last call even without a budget line, so a
    # run that spends every round reading can still save its result.
    final_write_call: bool = False

    @abstractmethod
    def get_tools(self, *, peer_card_enabled: bool = True) -> list[dict[str, Any]]:
        """Get the tools available to this specialist."""
        ...

    @abstractmethod
    def get_model_config(self) -> ConfiguredModelSettings:
        """Get the configured model to use for this specialist."""
        ...

    def get_max_tokens(self) -> int:
        """Get max output tokens for this specialist."""
        return 16384

    def get_max_iterations(self) -> int:
        """Get max tool iterations."""
        return 15

    @abstractmethod
    def build_system_prompt(
        self, observed: str, *, peer_card_enabled: bool = True
    ) -> str:
        """Build the system prompt for this specialist."""
        ...

    @abstractmethod
    def build_user_prompt(
        self,
        observed: str,
        hints: list[str] | None,
        peer_card: list[str] | None = None,
        *,
        work_list_shown: bool = False,
        peer_card_enabled: bool = False,
    ) -> str:
        """Build the user prompt with optional exploration hints and current peer card.

        `work_list_shown` means the since-last-dream list precedes this prompt,
        so the agent starts from it instead of re-fetching recent conclusions.
        `peer_card_enabled` means the agent has the card tools this run.
        """
        ...

    def _build_target_observee_context(self, observed: str) -> str:
        return f"""Target observee:
{observed}

The target observee is the peer identified above. When created observations need to name this subject, use the exact observee id above, not the phrase "the target observee".

"""

    def _build_peer_card_context(
        self, peer_card: list[str] | None, *, peer_card_enabled: bool = False
    ) -> str:
        """Build the peer card context section for user prompts.

        `peer_card_enabled` means the agent has the card tools and was shown the
        stored card. Then a missing or empty card gets its own section, so the
        agent knows there is a card to build rather than seeing no card at all.
        """
        if not peer_card:
            if not (peer_card_enabled and self.inject_peer_card):
                return ""
            return f"""
## CURRENT PEER CARD (empty, 0 of {MAX_PEER_CARD_FACTS} entries)

The target observee has no peer card yet. {self.empty_peer_card_instruction}

"""
        facts = "\n".join(f"- {fact}" for fact in peer_card)
        return f"""
## CURRENT PEER CARD ({len(peer_card)} of {MAX_PEER_CARD_FACTS} entries)

{facts}

{self.peer_card_update_instruction}

"""

    async def run(
        self,
        workspace_name: str,
        observer: str,
        observed: str,
        session_name: str | None,
        hints: list[str] | None = None,
        configuration: ResolvedConfiguration | None = None,
        parent_run_id: str | None = None,
        *,
        session_id: str | None = None,
        queue_item_id: int | None = None,
        state: DreamState | None = None,
        history: DreamHistoryTarget | None = None,
        message_session_allowlist: list[str] | None = None,
        peer_card_guard: PeerCardGuard | None = None,
    ) -> SpecialistResult:
        """
        Run the specialist agent.

        Uses short-lived DB sessions to avoid holding connections during LLM calls.

        Args:
            workspace_name: Workspace identifier
            observer: The observing peer
            observed: The peer being observed
            session_name: Session identifier
            hints: Optional hints to guide exploration (specialists explore freely if None)
            configuration: Resolved configuration for checking feature flags (optional)
            parent_run_id: Optional run_id from orchestrator for correlation
            state: Working state loaded by the orchestrator (cursor, notes and
                the since-last-dream work list), when any of it is enabled
            history: The orchestrator's open Representation History run. Its
                writes are recorded there under this specialist's name.
            message_session_allowlist: When set, message search reads only
                these sessions; `session_name` still resolves configuration and
                stamps the observations created. Conclusion tools are unaffected

        Returns:
            SpecialistResult with metrics and content
        """
        run_id = parent_run_id or generate_nanoid()
        # Specialists sharing the orchestrator's run_id (one dream trace) each get a
        # distinct span_id so their CloudEvents trace resource ids don't collide;
        # trace_id stays run_id so Langfuse still groups them (keyed by agent_type).
        span_id = generate_nanoid() if parent_run_id is not None else run_id
        task_name = f"dreamer_{self.name}_{run_id}"
        start_time = time.perf_counter()

        # Telemetry state initialized BEFORE the try so the finally block can
        # always read consistent values. Without this, a failure in preflight
        # (peer lookup, peer-card preload, create_tool_executor, get_model_config,
        # prompt construction) would bypass the finally entirely and the run
        # would disappear from failure-path analytics — orphaning the
        # downstream DreamRunEvent.
        specialist_success = False
        specialist_error_class: str | None = None
        response: HonchoLLMCallResponse[str] | None = None

        # Rollups initialized here so they're accessible from the finally
        # block on the failure path (where they stay at defaults).
        created_observation_count = 0
        deleted_observation_count = 0
        peer_card_updated = False
        search_tool_calls_count = 0
        refused_search_count = 0
        notes_added = 0
        notes_replaced = 0
        notes_removed = 0
        pending_resolved = 0
        loaded_notes: LoadedNotes | None = None
        duration_ms = 0.0
        # Per-level rollups — accumulated from each create/delete_observations
        # tool call's metadata.levels list. Counter rather than list[str] so
        # the emitted dict stays compact even when the specialist produces
        # many observations.
        created_counts_by_level: Counter[str] = Counter()
        deleted_counts_by_level: Counter[str] = Counter()

        # Determine if peer card tools should be included. Specialists that
        # cannot write to the peer card (e.g., induction) skip the fetch and
        # the prompt section entirely.
        peer_card_enabled = self.can_update_peer_card and (
            configuration is None or configuration.peer_card.create
        )
        injected_instructions = custom_instructions_prompt(
            configuration, peer_card_enabled=peer_card_enabled
        )
        working_memory = self.uses_working_memory
        max_iterations = self.get_max_iterations()
        window = write_window_size(max_iterations)
        # Notes need the dream number from the loaded state.
        notes_enabled = working_memory and state is not None
        work_list = state.work_list if state is not None else None

        try:
            # Short-lived DB session for preflight operations
            async with tracked_db("dream.specialist.preflight") as db:
                if session_name is not None and session_id is None:
                    session = await crud.get_session(
                        db, workspace_name=workspace_name, session_name=session_name
                    )
                    session_id = session.id
                await crud.get_peer(db, workspace_name, observer)
                if observer != observed:
                    await crud.get_peer(db, workspace_name, observed)

                # Fetch current peer card to inject into prompt (saves a tool call).
                # A card-refresh rebuild sees only the entries the user set, which
                # stay: the rest must be reconstructed from observations.
                current_peer_card: list[str] | None = None
                if peer_card_enabled:
                    # From the row: a cached card can be older than the guard.
                    card_state = await crud.get_peer_card_state(
                        db, workspace_name, observer=observer, observed=observed
                    )
                    current_peer_card = (
                        card_state.card
                        if self.inject_peer_card
                        else card_state.user_entries
                    )

                memory_counts: str | None = None
                if working_memory:
                    memory_counts = format_memory_counts(
                        await crud.summarize_documents_by_level(
                            db, workspace_name, observer=observer, observed=observed
                        )
                    )
            # DB session closed — LLM calls happen without holding a connection

            if notes_enabled and state is not None:
                # Like the dream state, the notes are optional: a failure here
                # runs the pass without them rather than failing it.
                try:
                    loaded_notes = await load_notes_for_pass(
                        workspace_name,
                        observer=observer,
                        observed=observed,
                        dream_number=state.dream_number,
                        epoch=state.notes_epoch,
                    )
                except Exception:
                    logger.warning(
                        "Loading dream notes failed; running without them",
                        exc_info=True,
                    )

            tools = self.get_tools(peer_card_enabled=peer_card_enabled)
            if notes_enabled:
                tools = [*tools, UPDATE_NOTES_TOOL]
            system_prompt = self.build_system_prompt(
                observed, peer_card_enabled=peer_card_enabled
            )
            if working_memory:
                system_prompt += "\n\n" + memory_layout_section(
                    available_tools=(tool["name"] for tool in tools), cite_ids=True
                )
            if working_memory:
                system_prompt += "\n\n" + budget_system_section(max_iterations, window)
            if notes_enabled:
                system_prompt += "\n\n" + notes_system_section(notes_share_tokens())
            work_list_shown = working_memory and work_list is not None
            user_prompt = self.build_user_prompt(
                observed=observed,
                hints=hints,
                peer_card=current_peer_card,
                work_list_shown=work_list_shown,
                peer_card_enabled=peer_card_enabled,
            )
            if work_list_shown and work_list is not None:
                user_prompt = f"{format_work_list(work_list)}\n\n{user_prompt}"
            if loaded_notes is not None:
                user_prompt = f"{format_notes(loaded_notes.entries, specialist=self.name)}\n\n{user_prompt}"
            if memory_counts is not None:
                user_prompt = f"{memory_counts}\n\n{user_prompt}"

            # Build messages
            messages: list[dict[str, str]] = [
                {"role": "system", "content": system_prompt + injected_instructions},
                {"role": "user", "content": user_prompt},
            ]

            # Create tool executor with telemetry context
            tool_executor: Callable[
                [str, dict[str, Any]], Any
            ] = await create_tool_executor(
                workspace_name=workspace_name,
                observer=observer,
                observed=observed,
                session_name=session_name,
                message_session_allowlist=message_session_allowlist,
                peer_card_guard=peer_card_guard,
                rebuilding_peer_card=not self.inject_peer_card,
                include_observation_ids=True,
                configuration=configuration,
                run_id=run_id,
                agent_type=self.name,
                parent_category="dream",
                history=(
                    DreamHistoryTarget(run_id=history.run_id, specialist=self.name)
                    if history is not None
                    else None
                ),
                handler_resolver=(
                    _handler_resolver(
                        max_iterations - window + 1 if working_memory else None,
                        {
                            "update_notes": make_update_notes_handler(
                                specialist=self.name,
                                run_id=run_id,
                                dream_number=state.dream_number,
                                epoch=state.notes_epoch,
                            )
                        }
                        if notes_enabled and state is not None
                        else {},
                    )
                    if working_memory
                    else None
                ),
            )

            model_config = self.get_model_config()

            # Respect operator-configured max_output_tokens on the specialist's
            # ModelConfig (e.g. DREAM_DEDUCTION_MODEL_CONFIG__MAX_OUTPUT_TOKENS).
            # Only fall back to the specialist's hardcoded default when the
            # config leaves max_output_tokens unset or non-positive.
            configured_max = model_config.max_output_tokens
            effective_max_tokens = (
                configured_max
                if configured_max and configured_max > 0
                else self.get_max_tokens()
            )

            # call_purpose maps "deduction"/"induction" specialist names onto the
            # closed CallPurpose enum slugs without importing the enum here.
            call_purpose_slug = f"dream.{self.name}"

            # Run the agent loop
            response = await honcho_llm_call(
                model_config=model_config,
                prompt="",  # Ignored since we pass messages
                max_tokens=effective_max_tokens,
                tools=tools,
                tool_choice=None,
                tool_executor=tool_executor,
                max_tool_iterations=max_iterations,
                budget_line=dream_budget_line(window) if working_memory else None,
                final_call_tools=(
                    [t for t in tools if t["name"] not in SEARCH_TOOL_NAMES]
                    if working_memory or self.final_write_call
                    else None
                ),
                messages=messages,
                telemetry=LLMTelemetryContext(
                    workspace_name=workspace_name,
                    call_purpose=call_purpose_slug,
                    parent_category="dream",
                    agent_type=self.name,
                    run_id=run_id,
                    # Root span per specialist run (distinct span_id, see above).
                    # parent_span_id stays None for now; wiring specialists as
                    # children of a dream-level trace is forking (out of scope).
                    trace_id=run_id,
                    span_id=span_id,
                    observer=observer,
                    observed=observed,
                    track_name=f"Dreamer/{self.name}",
                    observers=[observer],
                    session_id=session_id,
                    queue_item_ids=[queue_item_id] if queue_item_id is not None else [],
                    custom_instructions=injected_instructions.strip() or None,
                ),
            )

            # Log metrics
            duration_ms = (time.perf_counter() - start_time) * 1000
            accumulate_metric(task_name, "total_duration", duration_ms, "ms")
            accumulate_metric(
                task_name, "tool_calls", len(response.tool_calls_made), "count"
            )
            accumulate_metric(task_name, "input_tokens", response.input_tokens, "count")
            accumulate_metric(
                task_name, "output_tokens", response.output_tokens, "count"
            )

            # Prometheus metrics
            if settings.METRICS.ENABLED:
                prometheus_metrics.record_dreamer_tokens(
                    count=response.input_tokens,
                    specialist_name=self.name,
                    token_type=TokenTypes.INPUT.value,
                )
                prometheus_metrics.record_dreamer_tokens(
                    count=response.output_tokens,
                    specialist_name=self.name,
                    token_type=TokenTypes.OUTPUT.value,
                )

            logger.info(
                f"{self.name}: Completed in {duration_ms:.0f}ms, "
                + f"{len(response.tool_calls_made)} tool calls, "
                + f"{response.input_tokens} in / {response.output_tokens} out"
            )

            log_performance_metrics(f"dreamer_{self.name}", run_id)

            # count actual observations created/deleted from the
            # ToolResult.metadata that stashed on `all_tool_calls[i]`.
            # Counting tool-name occurrences would mis-attribute: a single
            # create_observations call can produce N (or zero) observations. The
            # truth lives in the handler's returned metadata.
            _search_tools = {
                "search_memory",
                "search_messages",
                "search_messages_temporal",
            }
            for tc in response.tool_calls_made:
                tool_name_any: Any = tc.get("tool_name") or tc.get("name")
                meta_any: Any = tc.get("tool_result_metadata") or {}
                if isinstance(meta_any, dict) and cast(dict[str, Any], meta_any).get(
                    "refused"
                ):
                    refused_search_count += 1
                    continue
                if tool_name_any in _search_tools:
                    search_tool_calls_count += 1
                if isinstance(meta_any, dict):
                    # `meta_any` is `dict[Unknown, Unknown]` after the isinstance
                    # narrow because tool_calls_made is typed list[dict[str, Any]].
                    # Cast to the expected dict shape to silence the partial-known
                    # warning without losing runtime safety.
                    meta_dict = cast(dict[str, Any], meta_any)
                    created_val: Any = meta_dict.get("created_count") or 0
                    deleted_val: Any = meta_dict.get("deleted_count") or 0
                    created_observation_count += int(created_val)
                    deleted_observation_count += int(deleted_val)
                    if meta_dict.get("peer_card_updated"):
                        peer_card_updated = True
                    notes_added += int(meta_dict.get("notes_added") or 0)
                    notes_replaced += int(meta_dict.get("notes_replaced") or 0)
                    notes_removed += int(meta_dict.get("notes_removed") or 0)
                    pending_resolved += int(meta_dict.get("pending_resolved") or 0)
                    # Accumulate per-level counts from create/delete observations.
                    # Both handlers stash `{"levels": ["explicit", "deductive", ...]}`
                    # in metadata (agent_tools.py:1373 + agent_tools.py:2011).
                    levels_any: Any = meta_dict.get("levels")
                    if isinstance(levels_any, list):
                        levels_list = cast(list[Any], levels_any)
                        level_strs = [
                            str(level) for level in levels_list if level is not None
                        ]
                        # Tool-name dispatch decides which counter to update —
                        # create_observations metadata has `created_count`,
                        # delete_observations has `deleted_count`.
                        if "created_count" in meta_dict:
                            created_counts_by_level.update(level_strs)
                        elif "deleted_count" in meta_dict:
                            deleted_counts_by_level.update(level_strs)

            specialist_success = True

            return SpecialistResult(
                run_id=run_id,
                specialist_type=self.name,
                iterations=response.iterations,
                tool_calls_count=len(response.tool_calls_made),
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                duration_ms=duration_ms,
                success=True,
                # A final call that only writes has no text; OpenAI returns
                # None for it, and callers slice this.
                content=response.content or "",
            )
        except BaseException as e:
            # BaseException (not Exception) — asyncio.CancelledError doesn't
            # inherit from Exception in py3.8+, and we want the failure
            # telemetry populated for cancellations too (worker shutdown,
            # client disconnect). `raise` preserves cancellation semantics.
            specialist_error_class = type(e).__name__
            if duration_ms == 0.0:
                duration_ms = (time.perf_counter() - start_time) * 1000
            raise
        finally:
            # Emit DreamSpecialistEvent unconditionally so the success=False
            # path of the schema is actually populated. Telemetry must not
            # raise from inside finally during exception propagation; the
            # emitter itself swallows errors but we add a defensive try
            # in case event construction fails (e.g. schema validation).
            try:
                tool_calls_count = (
                    len(response.tool_calls_made) if response is not None else 0
                )
                input_tokens = response.input_tokens if response is not None else 0
                output_tokens = response.output_tokens if response is not None else 0
                iterations = response.iterations if response is not None else 0
                hit_iteration_limit = (
                    response.hit_iteration_limit if response is not None else False
                )
                emit(
                    DreamSpecialistEvent(
                        run_id=run_id,
                        specialist_type=self.name,
                        workspace_name=workspace_name,
                        observer=observer,
                        observed=observed,
                        iterations=iterations,
                        tool_calls_count=tool_calls_count,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        duration_ms=duration_ms,
                        success=specialist_success,
                        error_class=specialist_error_class,
                        hit_iteration_limit=hit_iteration_limit,
                        iteration_limit=max_iterations,
                        budget_line_enabled=working_memory,
                        write_window_used=working_memory
                        and iterations >= max_iterations - window + 1,
                        refused_search_count=refused_search_count,
                        notes_added=notes_added,
                        notes_replaced=notes_replaced,
                        notes_removed=notes_removed,
                        notes_entries_loaded=(
                            len(loaded_notes.entries) if loaded_notes else 0
                        ),
                        notes_tokens_loaded=loaded_notes.tokens if loaded_notes else 0,
                        pending_loaded=loaded_notes.pending if loaded_notes else 0,
                        pending_resolved=pending_resolved,
                        pending_expired=(
                            loaded_notes.pending_expired if loaded_notes else 0
                        ),
                        new_conclusions_shown=(
                            len(work_list.items)
                            if working_memory and work_list is not None
                            else 0
                        ),
                        new_conclusions_remaining=(
                            work_list.remaining
                            if working_memory and work_list is not None
                            else 0
                        ),
                        # denormalized rollups (all 0 on the failure path)
                        created_observation_count=created_observation_count,
                        deleted_observation_count=deleted_observation_count,
                        peer_card_updated=peer_card_updated,
                        search_tool_calls_count=search_tool_calls_count,
                        # Per-level breakdowns — `dict(Counter)` keeps the
                        # serialized event compact (zero-count levels are
                        # omitted, not enumerated).
                        created_counts_by_level=dict(created_counts_by_level),
                        deleted_counts_by_level=dict(deleted_counts_by_level),
                        **_custom_instructions_telemetry(
                            configuration, peer_card_enabled=peer_card_enabled
                        ),
                    )
                )
            except Exception:  # pragma: no cover - telemetry must not raise
                logger.debug("Failed to emit DreamSpecialistEvent", exc_info=True)


# Deduction's card duty, ahead of the shared PEER CARD section. Without it the
# card reads as optional, and a long card is left alone.
DEDUCTION_CARD_STEP = """

### Peer Card Upkeep
Before you output DONE, check the conclusions you reviewed against the peer card: a durable fact the card lacks goes on it, and an entry they show is wrong or has ended comes off. Do this every dream, including when the card is empty, long or full."""


class DeductionSpecialist(BaseSpecialist):
    """
    Creates deductive observations from explicit observations.

    This specialist:
    1. Explores recent observations and messages to understand what's there
    2. Identifies logical implications, knowledge updates, and contradictions
    3. Creates new deductive observations with premise linkage
    4. Deletes outdated observations
    5. Updates peer card with biographical facts
    """

    name: str = "deduction"
    peer_card_update_instruction: str = "Change this with `edit_peer_card` when the conclusions you review add a durable fact it lacks, or show that an entry is wrong or has ended. See the PEER CARD section in the system prompt for the allowed entry kinds and rules."
    empty_peer_card_instruction: str = "Use `search_memory` to look for durable facts of each allowed entry kind, since the conclusions you review may not cover them, and start the card with `edit_peer_card` before DONE when the evidence supports entries. When nothing supports an entry, leave the card empty: an entry that only restates the target observee's id adds nothing. See the PEER CARD section in the system prompt for the allowed entry kinds and rules."

    def get_tools(self, *, peer_card_enabled: bool = True) -> list[dict[str, Any]]:
        if peer_card_enabled:
            return DEDUCTION_SPECIALIST_TOOLS
        return [
            t
            for t in DEDUCTION_SPECIALIST_TOOLS
            if t["name"] not in PEER_CARD_TOOL_NAMES
        ]

    def get_model_config(self) -> ConfiguredModelSettings:
        return _require_specialist_model_config(
            settings.DREAM.DEDUCTION_MODEL_CONFIG,
            specialist_name="DREAM DEDUCTION",
        )

    def get_max_tokens(self) -> int:
        return 8192

    def get_max_iterations(self) -> int:
        return settings.DREAM.DEDUCTION_MAX_TOOL_ITERATIONS

    def build_system_prompt(
        self, observed: str, *, peer_card_enabled: bool = True
    ) -> str:
        _ = observed
        peer_card_section = ""
        if peer_card_enabled:
            peer_card_section = DEDUCTION_CARD_STEP + peer_card_system_section(
                can_edit=True
            )

        return f"""You are a deductive reasoning agent analyzing observations about the target observee.

## YOUR JOB

Create deductive observations by finding logical implications in what's already known. Think like a detective connecting evidence.

## PHASE 1: DISCOVERY

Explore what's actually in memory. Use these tools freely:
- `get_recent_observations` - See what's been learned recently
- `search_memory` - Search for specific topics
- `get_source_messages` - Read the messages a conclusion was drawn from (pass its [id:xxx])
- `search_messages` - See actual conversation content

Spend a few tool calls understanding the landscape before creating anything.

## PHASE 2: ACTION

Once you understand what's there, create observations and clean up:

### Knowledge Updates (HIGH PRIORITY)
When the same fact has different values at different times:
- "meeting Tuesday" [old] → "meeting moved to Thursday" [new]
- Create a deductive update observation
- DELETE the outdated observation immediately

### Logical Implications
Extract implicit information:
- "works as SWE at Google" → "has software engineering skills", "employed in tech"
- "has kids ages 5 and 8" → "is a parent", "has school-age children"

### Contradictions
When statements can't both be true (not just updates), flag them:
- "I love coffee" vs "I hate coffee" → contradiction observation
{peer_card_section}

## CREATING OBSERVATIONS

Use `create_observations_deductive`.

```json
{{
  "observations": [{{
    "content": "The logical conclusion",
    "source_ids": ["id1", "id2"],
    "premises": ["premise 1 text", "premise 2 text"]
  }}]
}}
```

## RULES

1. Don't explain your reasoning - just call tools
2. Create observations based on what you ACTUALLY FIND, not what you expect
3. Always include source_ids linking to the observations you're synthesizing
4. Copy source_ids exactly from the [id:xxx] shown in observation results - messages from `get_source_messages` and `search_messages` have no ID and cannot be cited; invented IDs are discarded
5. Empty or missing source_ids will be rejected
6. Delete outdated observations - don't leave duplicates
7. Quality over quantity - fewer good deductions beat many weak ones
8. When you are finished, do not output a summary of what you did - output only the token DONE"""

    def build_user_prompt(
        self,
        observed: str,
        hints: list[str] | None,
        peer_card: list[str] | None = None,
        *,
        work_list_shown: bool = False,
        peer_card_enabled: bool = False,
    ) -> str:
        target_observee_context = self._build_target_observee_context(observed)
        peer_card_context = self._build_peer_card_context(
            peer_card, peer_card_enabled=peer_card_enabled
        )
        card_task = (
            "\n4. Durable facts the peer card lacks, and card entries that are wrong or have ended: change the card with `edit_peer_card` before DONE"
            if peer_card_enabled
            else ""
        )
        hinted_card_task = (
            "\nAlso check the peer card: add durable facts it lacks and remove entries that are wrong or have ended, with `edit_peer_card` before DONE."
            if peer_card_enabled
            else ""
        )

        if hints:
            hints_str = "\n".join(f"- {q}" for q in hints[:5])
            begin = (
                WORK_LIST_START
                if work_list_shown
                else "Begin with `get_recent_observations` to see what's there."
            )
            return f"""{target_observee_context}{peer_card_context}Start by exploring recent observations and messages. These topics may be worth investigating:

{hints_str}

But follow the evidence - if you find something more interesting, pursue that instead.{hinted_card_task}

{begin}"""

        start = (
            WORK_LIST_START
            if work_list_shown
            else "Start with `get_recent_observations` to see what's been learned recently, then investigate whatever seems most promising."
        )
        return f"""{target_observee_context}{peer_card_context}Explore the observation space and create deductive observations.

{start}

Look for:
1. Knowledge updates (same fact, different values over time)
2. Logical implications that haven't been made explicit
3. Contradictions that need flagging{card_task}

Go."""


class InductionSpecialist(BaseSpecialist):
    """
    Creates inductive observations from explicit and deductive observations.

    This specialist:
    1. Explores observations to understand what's there
    2. Identifies patterns and generalizations across multiple observations
    3. Creates new inductive observations with source linkage

    Does not write to the peer card — the peer card stores stable identity markers,
    which is deduction's responsibility. Inductive patterns and tendencies stay as
    observations.
    """

    name: str = "induction"
    # Induction never writes to the peer card; behavioral patterns are observations.
    can_update_peer_card: bool = False

    def get_tools(self, *, peer_card_enabled: bool = True) -> list[dict[str, Any]]:
        _ = peer_card_enabled
        return INDUCTION_SPECIALIST_TOOLS

    def get_model_config(self) -> ConfiguredModelSettings:
        return _require_specialist_model_config(
            settings.DREAM.INDUCTION_MODEL_CONFIG,
            specialist_name="DREAM INDUCTION",
        )

    def get_max_tokens(self) -> int:
        return 8192

    def get_max_iterations(self) -> int:
        return settings.DREAM.INDUCTION_MAX_TOOL_ITERATIONS

    def build_system_prompt(
        self, observed: str, *, peer_card_enabled: bool = True
    ) -> str:
        _ = observed
        _ = peer_card_enabled
        return """You are an inductive reasoning agent identifying patterns about the target observee.

## YOUR JOB

Create inductive observations by finding patterns across multiple observations. Think like a psychologist identifying behavioral tendencies.

## PHASE 1: DISCOVERY

Explore broadly to find patterns. Use these tools:
- `get_recent_observations` - Recent learnings
- `search_memory` - Topic-specific search
- `get_source_messages` - Read the messages a conclusion was drawn from (pass its [id:xxx])
- `search_messages` - Actual conversation content

Look at BOTH explicit observations AND deductive ones. Patterns often emerge from synthesizing across both levels.

## PHASE 2: ACTION

Create inductive observations when you see patterns:

### Behavioral Patterns
- "Tends to reschedule meetings when stressed"
- "Makes decisions after consulting with partner"
- "Projects follow: enthusiasm → doubt → completion"

### Preferences
- "Prefers morning meetings"
- "Likes detailed technical explanations"

### Personality Traits
- "Generally optimistic about outcomes"
- "Detail-oriented in planning"

### Temporal Patterns
- "Career goals have remained consistent"
- "Living situation changes frequently"

## CREATING OBSERVATIONS

Use `create_observations_inductive`.

```json
{{
  "observations": [{{
    "content": "The pattern or generalization",
    "source_ids": ["id1", "id2", "id3"],
    "sources": ["evidence 1", "evidence 2"],
    "pattern_type": "tendency", // preference|behavior|personality|tendency|correlation
    "confidence": "medium" // low (2 sources), medium (3-4), high (5+)
  }}]
}}
```

## RULES

1. Minimum 2 source observations required - patterns need evidence
2. Don't just restate a single fact as a pattern
3. Confidence based on evidence count: 2=low, 3-4=medium, 5+=high
4. Look for HOW things change over time, not just static facts
5. Include source_ids - always link back to evidence
6. Copy source_ids exactly from the [id:xxx] shown in observation results - messages from `get_source_messages` and `search_messages` have no ID and cannot be cited; invented IDs are discarded
7. Empty or missing source_ids will be rejected
8. When you are finished, do not output a summary of what you did - output only the token DONE"""

    def build_user_prompt(
        self,
        observed: str,
        hints: list[str] | None,
        peer_card: list[str] | None = None,
        *,
        work_list_shown: bool = False,
        peer_card_enabled: bool = False,
    ) -> str:
        target_observee_context = self._build_target_observee_context(observed)
        # Induction does not consume peer card context — it produces inductive
        # observations, not identity-marker updates.
        _ = peer_card
        _ = peer_card_enabled

        if hints:
            hints_str = "\n".join(f"- {q}" for q in hints[:5])
            return f"""{target_observee_context}Explore and find patterns. These areas may be worth investigating:

{hints_str}

But follow the evidence - if you find patterns elsewhere, pursue those.

{WORK_LIST_START if work_list_shown else "Start with `get_recent_observations`."}"""

        start = f"{WORK_LIST_START}\n\n" if work_list_shown else ""
        return f"""{target_observee_context}Explore the observation space and identify patterns.

{start}Remember: patterns need 2+ sources. Look for tendencies, preferences, and behavioral regularities.

Go."""


class CardRefreshSpecialist(BaseSpecialist):
    """
    Card-only maintenance specialist for the ``card_refresh`` dream type.

    Restricted to peer-card work: it may read evidence (get_recent_observations,
    search_memory, get_session_summaries) and write the peer card
    (edit_peer_card, update_peer_card; a rebuild only the latter). It has NO
    observation-mutating tools — a card refresh must never create or delete
    observations.

    Two modes:
    - refresh (default): the current card is injected into the prompt and the
      specialist folds in new identity markers.
    - rebuild: only the entries the user set are injected; the specialist reconstructs
      the card from the evidence it can find now. Used after removals, where
      the old card may contain facts whose support was deleted, and on request.
      It starts from nothing, so it gets a higher iteration ceiling and is told
      to survey session summaries before searching, since a vector search for
      the peer can return near-duplicate or nearly empty conclusions. Summaries
      only point at candidates: an entry is written only when a current
      conclusion supports it, because removing a conclusion does not rewrite
      the summaries that were written while it existed.

    Not a singleton — instantiated per run because ``rebuild`` is per-dream
    state.
    """

    name: str = "card_refresh"
    uses_working_memory: bool = False
    final_write_call: bool = True
    peer_card_update_instruction: str = "Change this with `edit_peer_card`. See the PEER CARD section in the system prompt for the allowed entry kinds and rules."
    empty_peer_card_instruction: str = "If the evidence supports durable facts, build it with `edit_peer_card`. Otherwise leave it empty: an entry that only restates the target observee's id adds nothing. See the PEER CARD section in the system prompt for the allowed entry kinds and rules."

    # Low iteration ceiling for this lightweight, single-purpose run.
    MAX_ITERATIONS_CEILING: int = 6
    # A rebuild reads several pages of evidence before writing.
    REBUILD_MAX_ITERATIONS_CEILING: int = 20

    def __init__(self, *, rebuild: bool = False) -> None:
        self.rebuild: bool = rebuild
        # In rebuild mode only the entries the user set are shown.
        self.inject_peer_card: bool = not rebuild

    def get_tools(self, *, peer_card_enabled: bool = True) -> list[dict[str, Any]]:
        if peer_card_enabled:
            if self.rebuild:
                # A rebuild writes a whole new card; editing entries of a card
                # it cannot see makes no sense.
                return [
                    t
                    for t in CARD_REFRESH_SPECIALIST_TOOLS
                    if t["name"] != "edit_peer_card"
                ]
            return CARD_REFRESH_SPECIALIST_TOOLS
        # Defensive: a card refresh without card write access is a no-op, and
        # the orchestrator skips the run entirely when peer cards are disabled.
        return [
            t
            for t in CARD_REFRESH_SPECIALIST_TOOLS
            if t["name"] not in PEER_CARD_TOOL_NAMES
        ]

    def get_model_config(self) -> ConfiguredModelSettings:
        # Card refresh is a deduction-family task; reuse its model config.
        return _require_specialist_model_config(
            settings.DREAM.DEDUCTION_MODEL_CONFIG,
            specialist_name="DREAM CARD_REFRESH",
        )

    def get_max_tokens(self) -> int:
        return 8192

    def get_max_iterations(self) -> int:
        ceiling = (
            self.REBUILD_MAX_ITERATIONS_CEILING
            if self.rebuild
            else self.MAX_ITERATIONS_CEILING
        )
        return min(ceiling, settings.DREAM.MAX_TOOL_ITERATIONS)

    def build_system_prompt(
        self, observed: str, *, peer_card_enabled: bool = True
    ) -> str:
        _ = observed
        _ = peer_card_enabled
        if self.rebuild:
            process_section = f"""## REBUILD MODE

Of the existing peer card, only the entries the user set are shown to you, if there are any. They stay on the card whatever you write, and need no evidence. The rest is deliberately withheld: it may contain entries whose supporting evidence has since been removed. Build those only from evidence you find now. Do not carry over or guess at prior card content — if an identity marker is not supported by current evidence, it does not go on the card.

Only a current conclusion counts as support. Session summaries were written from whole conversations and may still describe facts whose conclusions were removed, so use them to find candidates, then confirm each candidate with `get_recent_observations` or `search_memory`. An entry that no current conclusion supports does not go on the card, however clearly a summary states it.

A rebuild starts from nothing, so it needs a thorough survey over several turns, not a quick look. Search alone is unreliable here: a query that names the target observee can return many near-duplicate or nearly empty conclusions, and the most recent conclusions cover only a short stretch of time.

## PROCESS

1. Read session summaries with `get_session_summaries`, then page back with `offset` to older sessions. Summaries are the broadest view of who the target observee is, so use them to find candidate facts, not as support.
2. Read recent conclusions with `get_recent_observations`, using a large `limit`.
3. Go through each allowed entry kind and use `search_memory` to confirm each candidate against current conclusions and look for others: names, aliases and IDs (IDENTITY); roles and responsibilities, projects, things the target observee owns or maintains, the tools and environments it works in, and stated preferences (ATTRIBUTE); durable links to other entities (RELATIONSHIP); standing rules it has stated (INSTRUCTION). Phrase each query by the kind of fact you are looking for, not by the target observee's name. When results repeat one conclusion or say nothing, rephrase rather than conclude the fact is absent.
4. Call `update_peer_card` once, at the end, with the complete deduplicated list. You have at most {self.get_max_iterations()} tool rounds, so start writing by round {max(self.get_max_iterations() - 3, 1)} even if the survey is unfinished: a card that is never written is worse than a partial one.

Prefer specific entries over generic ones: name the project, the system, the tool. A peer with many sessions of history usually supports many entries, so keep surveying until the sources stop turning up new durable facts. An entry kind with no supporting evidence stays empty, but conclude that only after looking in every source."""
        else:
            process_section = """## PROCESS

1. Survey the evidence: start with `get_recent_observations`, use `search_memory` for targeted follow-ups, and `get_session_summaries` for what the latest sessions covered.
2. Find durable facts the card lacks, and entries the evidence shows are wrong or have ended.
3. Change the card with `edit_peer_card` (or `update_peer_card` when migrating legacy entries).

Keep it short — a handful of tool calls at most."""

        return f"""You are a peer-card maintenance agent for the target observee.

## YOUR JOB

Refresh the peer card and nothing else. You cannot create or delete observations — you have no tools for that. Your only write operations are on the peer card.

{process_section}
{peer_card_system_section(can_edit=not self.rebuild)}"""

    def build_user_prompt(
        self,
        observed: str,
        hints: list[str] | None,
        peer_card: list[str] | None = None,
        *,
        work_list_shown: bool = False,
        peer_card_enabled: bool = False,
    ) -> str:
        _ = hints
        _ = work_list_shown
        target_observee_context = self._build_target_observee_context(observed)
        peer_card_context = self._build_peer_card_context(
            peer_card, peer_card_enabled=peer_card_enabled
        )

        if self.rebuild:
            user_entries = ""
            if peer_card:
                lines = "\n".join(f"- {line}" for line in peer_card)
                user_entries = f"""
## ENTRIES THE USER SET

{lines}

These stay on the card whatever you write. Build around them, and don't repeat them.

"""
            return f"""{target_observee_context}{user_entries}Rebuild the peer card from scratch.

Nothing else that was on the previous card is shown, and it must not be assumed: reconstruct it from the evidence available now. Follow the REBUILD MODE process — session summaries to find candidates, then recent conclusions and searches to confirm them, keeping only entries a current conclusion supports — and call `update_peer_card` once with the complete list.

Go."""

        return f"""{target_observee_context}{peer_card_context}Refresh the peer card.

Review recent observations with `get_recent_observations` (and `search_memory` for targeted checks), then change the card with `edit_peer_card` if there is anything to add, correct, or remove. If the card is already accurate and complete, finish without changing it.

Go."""


# Singleton instances
SPECIALISTS: dict[str, BaseSpecialist] = {
    "deduction": DeductionSpecialist(),
    "induction": InductionSpecialist(),
}
