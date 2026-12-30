import asyncio
import logging
import weakref
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from functools import partial
from typing import Any, cast

from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src import crud, models, schemas
from src.config import settings
from src.crud.dream_history import DreamHistoryTarget
from src.crud.lifecycle import live_message_row
from src.crud.peer_card import PeerCardGuard, PeerCardResetError, peer_card_entry_key
from src.db import tenant_context
from src.dependencies import tracked_db
from src.embedding_client import EmbeddingTokenLimitError, embedding_client
from src.exceptions import ResourceNotFoundException
from src.models import Document
from src.schemas import ResolvedConfiguration
from src.telemetry.events import (
    AgentToolConclusionsCreatedEvent,
    AgentToolConclusionsDeletedEvent,
    AgentToolPeerCardUpdatedEvent,
    EmbeddingCallPurpose,
    emit,
)
from src.utils.evidence import EvidenceAccumulator
from src.utils.formatting import (
    format_datetime_utc,
    format_new_turn_with_timestamp,
    parse_datetime_iso,
    utc_now_iso,
)
from src.utils.representation import (
    ALLOWLIST_SAFE_LEVELS,
    Representation,
    allowlist_safe_levels,
)
from src.utils.sanitization import strip_nul
from src.utils.scopes import is_scope_peer_name
from src.utils.summarizer import get_recent_peer_summaries
from src.utils.types import ToolResult, embedding_call_purpose, get_current_iteration

logger = logging.getLogger(__name__)

# Hard cap to prevent unbounded peer card growth from repeated agent updates.
MAX_PEER_CARD_FACTS = 40

# Identity-marker prefixes allowed on the peer card. Anything else is rejected
# structurally — see `_validate_peer_card_entry`.
PEER_CARD_ALLOWED_PREFIXES: tuple[str, ...] = (
    "IDENTITY:",
    "ATTRIBUTE:",
    "RELATIONSHIP:",
    "INSTRUCTION:",
)

# Per-entry character cap to block evidence-bundle dumps and runaway lines.
MAX_PEER_CARD_ENTRY_LENGTH = 200


def _validate_peer_card_entry(line: str) -> bool:
    """Structural validation for a single peer card entry.

    Returns True when the line starts with one of the allowed prefixes followed
    by a space, has a non-empty body after the prefix, and fits within the per-
    entry length cap. Subject-substance correctness (is this actually about the
    observed peer?) is left to the prompt — this is form-only.
    """
    if not line or len(line) > MAX_PEER_CARD_ENTRY_LENGTH:
        return False
    for prefix in PEER_CARD_ALLOWED_PREFIXES:
        prefix_with_space = f"{prefix} "
        if line.startswith(prefix_with_space):
            body = line[len(prefix_with_space) :].strip()
            return bool(body)
    return False


# Rejected entries echoed back to the model so it can correct them; capped to
# keep the tool response small.
_REJECTED_SAMPLE_CAP = 3
_REJECTED_SAMPLE_LINE_LIMIT = 120


@dataclass
class _NormalizedPeerCardEntries:
    """Peer card entries after NUL stripping, validation and dedupe."""

    entries: list[str]
    rejected_count: int
    rejected_samples: list[str]

    def rejection_feedback(self, scope: str) -> str:
        """Build a self-correction hint for the model.

        Args:
            scope: Grammar glue, either "all N" or e.g. "3 of 12".
        """
        samples_block = ""
        if self.rejected_samples:
            sample_lines = "\n".join(f"  - {s!r}" for s in self.rejected_samples)
            extra = (
                f" (+{self.rejected_count - len(self.rejected_samples)} more)"
                if self.rejected_count > len(self.rejected_samples)
                else ""
            )
            samples_block = f" Examples of rejected entries{extra}:\n{sample_lines}"
        return (
            f"Rejected {scope} entries for failing structural validation. "
            + "Each entry must start with one of `IDENTITY: `, `ATTRIBUTE: `, "
            + "`RELATIONSHIP: `, or `INSTRUCTION: ` and stay under the per-entry "
            + f"length cap.{samples_block}"
        )


def _as_str_list(raw: Any) -> list[str]:
    """Read a tool argument that should be a list of strings."""
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(item) for item in cast(list[Any], raw)]
    return [str(raw)]


def _normalize_peer_card_entries(items: list[str]) -> _NormalizedPeerCardEntries:
    """Strip, validate and deduplicate entries a model sent for the peer card."""
    result = _NormalizedPeerCardEntries(
        entries=[], rejected_count=0, rejected_samples=[]
    )
    seen: set[str] = set()
    for item in items:
        # Strip NUL first: jsonb rejects it, and the checks below (emptiness,
        # body, length cap, dedupe) must judge the text that gets stored.
        line = strip_nul(item).strip()
        if not line:
            continue
        if not _validate_peer_card_entry(line):
            result.rejected_count += 1
            if len(result.rejected_samples) < _REJECTED_SAMPLE_CAP:
                result.rejected_samples.append(line[:_REJECTED_SAMPLE_LINE_LIMIT])
            logger.info(
                "Rejecting peer card entry (no allowed prefix, empty body, or over length cap): %r",
                line[:80],
            )
            continue
        key = peer_card_entry_key(line)
        if key in seen:
            continue
        seen.add(key)
        result.entries.append(line)
    return result


def _normalized_observation_input(
    obs: schemas.ObservationInput,
) -> schemas.ObservationInput:
    """Return an observation input with content normalized for persistence/embedding.

    NUL bytes are removed here rather than closer to the database so that the
    text that gets embedded is the same text that gets stored. `premises` and
    `sources` ride along in internal_metadata, and jsonb rejects NUL in strings
    just as text columns do.
    """
    return obs.model_copy(
        update={
            "content": strip_nul(obs.content).strip(),
            "premises": strip_nul(obs.premises),
            "sources": strip_nul(obs.sources),
        }
    )


def _deductive_observation_item_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "content": {
                "type": "string",
                "description": "The deductive conclusion as a self-contained statement",
            },
            "source_ids": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 1,
                "description": "Required non-empty list of source observation IDs supporting the deduction. Copy the exact ID shown in [id:xxx] format from observation results; message search results carry no ID and cannot be cited",
            },
            "premises": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 1,
                "description": "Required human-readable premise text matching the source observations",
            },
        },
        "required": ["content", "source_ids", "premises"],
        "additionalProperties": False,
    }


def _inductive_observation_item_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "content": {
                "type": "string",
                "description": "The inductive pattern or generalization as a self-contained statement",
            },
            "source_ids": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 2,
                "description": "Required list of at least two source observation IDs supporting the pattern. Copy the exact ID shown in [id:xxx] format from observation results; message search results carry no ID and cannot be cited",
            },
            "sources": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 2,
                "description": "Required human-readable evidence text matching the source observations",
            },
            "pattern_type": {
                "type": "string",
                "enum": [
                    "preference",
                    "behavior",
                    "personality",
                    "tendency",
                    "correlation",
                ],
                "description": "Required pattern category",
            },
            "confidence": {
                "type": "string",
                "enum": ["high", "medium", "low"],
                "description": "Required confidence level based on evidence count",
            },
        },
        "required": ["content", "source_ids", "sources", "pattern_type", "confidence"],
        "additionalProperties": False,
    }


def _safe_int(value: Any, default: int) -> int:
    """Coerce a tool input value to int, returning default on failure.

    LLMs sometimes pass non-numeric strings (e.g. 'Infinity') for integer
    parameters which would crash ``min()`` comparisons.
    """
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _bounded_int(value: Any, default: int, *, lo: int = 1, hi: int) -> int:
    """Coerce a tool int into ``[lo, hi]``, falling back to ``default`` on bad input."""
    return max(lo, min(_safe_int(value, default), hi))


# Module-level lock registry for thread-safe observation creation.
# Keyed by (workspace_name, observer, observed) to ensure all tool executors
# operating on the same data share the same lock.
#
# Uses WeakValueDictionary so entries are automatically removed when no
# ToolContext holds a reference to the lock (i.e., all executors for that
# key have finished and been garbage collected). This prevents unbounded
# growth over the lifetime of a long-running deriver process.
_observation_locks: weakref.WeakValueDictionary[
    tuple[str, str, str, str | None], asyncio.Lock
] = weakref.WeakValueDictionary()
_registry_lock = asyncio.Lock()


async def get_observation_lock(
    workspace_name: str, observer: str, observed: str
) -> asyncio.Lock:
    """
    Get or create a lock for a specific workspace/observer/observed combination.

    This ensures that concurrent tool executors operating on the same observation
    space share a lock, preventing race conditions during document creation.

    The lock is stored as a weak reference — it stays alive as long as at least
    one ToolContext (via create_tool_executor) holds a strong reference. Once all
    executors for a key finish and are garbage collected, the entry is
    automatically removed from the registry.

    Args:
        workspace_name: Workspace identifier
        observer: The observing peer
        observed: The peer being observed

    Returns:
        An asyncio.Lock shared by all executors for this combination
    """
    # The names recur across tenants, so the bound tenant is part of the key:
    # without it one tenant's writes wait on another's in a shared process.
    key = (workspace_name, observer, observed, tenant_context.get())
    async with _registry_lock:
        lock = _observation_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            _observation_locks[key] = lock
        return lock


@dataclass
class ObservationFailure:
    """Records a single observation that failed during creation."""

    content_preview: str
    error: str


@dataclass
class ObservationsCreatedResult:
    """Result of a batch create_observations call."""

    created_count: int
    created_levels: list[str]
    failed: list[ObservationFailure]


def _truncate_tool_output(
    output: str, max_chars: int | None = None
) -> tuple[str, int, bool]:
    """Truncate tool output to prevent token explosion.

    Returns (text, original_chars, was_truncated). Callers thread the
    truncation signal into `ToolResult.metadata` so
    `AgentToolCallCompletedEvent` can report `was_truncated` and
    `result_chars_before_truncation` instead of always emitting them as
    None/False.
    """
    if max_chars is None:
        max_chars = settings.LLM.MAX_TOOL_OUTPUT_CHARS
    original_chars = len(output)
    if original_chars <= max_chars:
        return output, original_chars, False
    truncated = (
        output[:max_chars]
        + f"\n\n[OUTPUT TRUNCATED - showing {max_chars:,} of {original_chars:,} characters]"
    )
    return truncated, original_chars, True


def _describe_tool_error(error: Exception) -> str:
    """Bounded description of `error`, safe to hand back to the model.

    Exception text is unbounded and not written for the model: SQLAlchemy
    appends the full statement and its bound parameters, which for a query with
    tens of thousands of parameters runs to millions of characters. It gets the
    same budget as successful tool output.
    """
    message = str(error).strip()
    max_chars = settings.LLM.MAX_TOOL_OUTPUT_CHARS
    if len(message) > max_chars:
        message = (
            message[:max_chars] + f"… [truncated {len(message) - max_chars:,} chars]"
        )
    return f"{type(error).__name__}: {message}" if message else type(error).__name__


def _truncation_metadata(was_truncated: bool, original_chars: int) -> dict[str, Any]:
    """`ToolResult.metadata` fields that `AgentToolCallCompletedEvent` reads
    to report truncation; empty when the output was not clamped."""
    if not was_truncated:
        return {}
    return {
        "was_truncated": True,
        "result_chars_before_truncation": original_chars,
    }


def _maybe_truncated_result(output: str) -> "str | ToolResult":
    """Run `_truncate_tool_output` and wrap in `ToolResult` only when the
    output was actually clamped, so the truncation signal reaches the
    `AgentToolCallCompletedEvent` emitter (which reads `was_truncated` /
    `result_chars_before_truncation` from `ToolResult.metadata`). Returns a
    bare `str` in the common no-truncation case to keep the handler
    contract unchanged.
    """
    content, original_chars, was_truncated = _truncate_tool_output(output)
    if not was_truncated:
        return content
    return ToolResult(
        content=content,
        metadata=_truncation_metadata(was_truncated, original_chars),
    )


def _truncate_message_content(content: str, max_chars: int | None = None) -> str:
    """Truncate individual message content (simple beginning truncation)."""
    if max_chars is None:
        max_chars = settings.LLM.MAX_MESSAGE_CONTENT_CHARS
    if len(content) <= max_chars:
        return content
    return content[:max_chars] + "..."


def _extract_pattern_snippet(
    content: str, pattern: str, max_chars: int | None = None
) -> str:
    """Extract snippet around a regex pattern match.

    For grep/exact text search, finds the pattern and extracts context around it.
    """
    import re

    if max_chars is None:
        max_chars = settings.LLM.MAX_MESSAGE_CONTENT_CHARS
    if len(content) <= max_chars:
        return content

    match = re.search(re.escape(pattern), content, re.IGNORECASE)
    if not match:
        # No match, return beginning
        return content[:max_chars] + "..."

    match_start = match.start()
    match_end = match.end()

    # Calculate window around match
    match_len = match_end - match_start
    remaining = max_chars - match_len
    before = remaining // 2
    after = remaining - before

    start = max(0, match_start - before)
    end = min(len(content), match_end + after)

    # Adjust if we hit boundaries
    if start == 0:
        end = min(len(content), max_chars)
    elif end == len(content):
        start = max(0, len(content) - max_chars)

    snippet = content[start:end]

    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(content) else ""

    return f"{prefix}{snippet}{suffix}"


TOOLS: dict[str, dict[str, Any]] = {
    "create_observations_deductive": {
        "name": "create_observations_deductive",
        "description": "Create new deductive observations discovered while answering the query. Every observation must include non-empty source_ids and premise text. Use this only for novel deductions grounded in existing observations.",
        "input_schema": {
            "type": "object",
            "properties": {
                "observations": {
                    "type": "array",
                    "description": "List of new deductive observations to create",
                    "items": _deductive_observation_item_schema(),
                },
            },
            "required": ["observations"],
        },
    },
    "create_observations_inductive": {
        "name": "create_observations_inductive",
        "description": "Create new inductive observations discovered while answering the query. Every observation must include source_ids, source text, pattern_type, and confidence. Use this only for patterns supported by multiple observations.",
        "input_schema": {
            "type": "object",
            "properties": {
                "observations": {
                    "type": "array",
                    "description": "List of new inductive observations to create",
                    "items": _inductive_observation_item_schema(),
                },
            },
            "required": ["observations"],
        },
    },
    "update_peer_card": {
        "name": "update_peer_card",
        "description": (
            "Update the peer card with stable identity markers about the observed peer. "
            "An identity marker distinguishes the peer from others of its kind and persists across interactions. "
            "The peer may be any entity with identity that changes over time (human, agent, codebase, team, organization) — do not assume the peer is human. "
            "Each entry must start with one of four prefixes: `IDENTITY:` (canonical name, kind, aliases, IDs), "
            "`ATTRIBUTE:` (stable durable property, including explicitly stated standing preferences), "
            "`RELATIONSHIP:` (durable link to another entity), or "
            "`INSTRUCTION:` (standing rule of engagement the peer has explicitly stated). "
            "Do not write `TRAIT:` or behavioral `PREFERENCE:` entries, one-off observations, transient state, "
            "inferred facts not directly supported by evidence, evidence bundles / `e.g.` clauses, or entries about co-occurring peers. "
            "Entries without an allowed prefix or that exceed the per-entry length cap are rejected."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "content": {
                    "type": "array",
                    "description": (
                        "Complete deduplicated peer card list (max 40 entries). "
                        "Each entry must start with one of the allowed prefixes "
                        "(`IDENTITY: `, `ATTRIBUTE: `, `RELATIONSHIP: `, `INSTRUCTION: `) "
                        "followed by one concise identity marker. Entries without an allowed prefix are rejected."
                    ),
                    "items": {"type": "string"},
                },
            },
            "required": ["content"],
        },
    },
    "edit_peer_card": {
        "name": "edit_peer_card",
        "description": (
            "Add, remove, or replace individual peer card entries without resending the whole card. "
            "Entries follow the same rules as `update_peer_card`: each starts with `IDENTITY: `, "
            "`ATTRIBUTE: `, `RELATIONSHIP: `, or `INSTRUCTION: ` followed by one concise fact. "
            "To replace an entry, put its current text in `remove` and the new text in `add` in the same call. "
            "If any `remove` entry is not on the card, the whole edit is refused, so a replacement never "
            "leaves both the old and the new entry. "
            f"The card holds at most {MAX_PEER_CARD_FACTS} entries. An edit that would go over is refused, "
            "so when the card is full, remove the entries that matter least in the same call that adds new ones."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "add": {
                    "type": "array",
                    "description": "Entries to add to the card.",
                    "items": {"type": "string"},
                },
                "remove": {
                    "type": "array",
                    "description": "Entries to remove, copied exactly from the current card.",
                    "items": {"type": "string"},
                },
            },
        },
    },
    "search_memory": {
        "name": "search_memory",
        "description": "Search for observations in memory using semantic similarity. Use this to find relevant information about the peer when you need to recall specific details.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query text",
                },
                "top_k": {
                    "type": "integer",
                    "description": "(Optional) number of results to return (default: 20, max: 40)",
                    "default": 20,
                },
            },
            "required": ["query"],
        },
    },
    "get_observation_context": {
        "name": "get_observation_context",
        "description": "Retrieve messages for given message IDs along with surrounding context. Takes message IDs (from an observation's message_ids field) and retrieves those messages plus the messages immediately before and after each one to provide conversation context.",
        "input_schema": {
            "type": "object",
            "properties": {
                "message_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of message IDs to retrieve (get these from observation.message_ids in search results)",
                },
            },
            "required": ["message_ids"],
        },
    },
    "get_source_messages": {
        "name": "get_source_messages",
        "description": "Read the messages one or more conclusions were drawn from, with the message just before and after each. Pass conclusion IDs exactly as shown in [id:xxx]. A deductive or inductive conclusion is followed through its sources to the explicit conclusions beneath it. Use this to check what was actually said before building on a conclusion.",
        "input_schema": {
            "type": "object",
            "properties": {
                "observation_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "IDs of the conclusions to read the source messages of",
                },
            },
            "required": ["observation_ids"],
        },
    },
    "search_messages": {
        "name": "search_messages",
        "description": "Search for messages using semantic similarity and retrieve conversation snippets. Returns matching messages with surrounding context (2 messages before and after). Nearby matches within the same session are merged into a single snippet to avoid repetition.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query text to find relevant messages",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of matching messages to return (default: 10, max: 20)",
                    "default": 10,
                },
            },
            "required": ["query"],
        },
    },
    "grep_messages": {
        "name": "grep_messages",
        "description": "Search for messages containing specific text (case-insensitive). Unlike semantic search, this finds EXACT text matches. Use for finding specific names, dates, phrases, or keywords mentioned in conversations. Returns messages with surrounding context.",
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Text to search for (case-insensitive substring match)",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum messages to return (default: 10, max: 30)",
                    "default": 10,
                },
                "context_window": {
                    "type": "integer",
                    "description": "Number of messages before/after each match to include (default: 2)",
                    "default": 2,
                },
            },
            "required": ["text"],
        },
    },
    "get_messages_by_date_range": {
        "name": "get_messages_by_date_range",
        "description": "Get messages from a specific date range. Use this to find what was discussed during a particular time period, or to compare information before vs after a date. Essential for knowledge update questions.",
        "input_schema": {
            "type": "object",
            "properties": {
                "after_date": {
                    "type": "string",
                    "description": "Start date (ISO format, e.g., '2024-01-15'). Returns messages after this date.",
                },
                "before_date": {
                    "type": "string",
                    "description": "End date (ISO format). Returns messages before this date.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum messages to return (default: 20, max: 50)",
                    "default": 20,
                },
                "order": {
                    "type": "string",
                    "enum": ["asc", "desc"],
                    "description": "Sort order: 'asc' for oldest first, 'desc' for newest first (default: desc)",
                    "default": "desc",
                },
            },
        },
    },
    "search_messages_temporal": {
        "name": "search_messages_temporal",
        "description": "Semantic search for messages with optional date filtering. Combines the power of semantic search with time constraints. Use after_date to find recent mentions of a topic, or before_date to find what was said about something before a certain point. Best for knowledge update questions where you need to find the MOST RECENT discussion of a topic.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Semantic search query",
                },
                "after_date": {
                    "type": "string",
                    "description": "Only return messages after this date (ISO format, e.g., '2024-01-15')",
                },
                "before_date": {
                    "type": "string",
                    "description": "Only return messages before this date (ISO format)",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum messages to return (default: 10, max: 20)",
                    "default": 10,
                },
                "context_window": {
                    "type": "integer",
                    "description": "Messages before/after each match (default: 2)",
                    "default": 2,
                },
            },
            "required": ["query"],
        },
    },
    "get_recent_observations": {
        "name": "get_recent_observations",
        "description": "Get the most recent observations about the peer. Useful for understanding what's been learned recently.",
        "input_schema": {
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of observations to return (default: 10)",
                    "default": 10,
                },
                "session_only": {
                    "type": "boolean",
                    "description": "If true, only return observations from the current session (default: false)",
                    "default": False,
                },
            },
        },
    },
    "get_session_summaries": {
        "name": "get_session_summaries",
        "description": (
            "Read the summaries of the sessions the peer took part in most recently, newest first. "
            "A summary is written from the whole conversation rather than retrieved by a query, "
            "so it shows what the peer actually said and did. Use offset to page back to older sessions."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "description": "Number of sessions to read (default: 5, max: 10)",
                    "default": 5,
                },
                "offset": {
                    "type": "integer",
                    "description": "Number of most recent sessions to skip, to page back to older ones (default: 0)",
                    "default": 0,
                },
            },
        },
    },
    "delete_observations": {
        "name": "delete_observations",
        "description": "Delete observations by their IDs. Use the exact ID shown in [id:xxx] format from search results. Example: if observation shows '[id:abc123XYZ]', pass 'abc123XYZ' to delete it.",
        "input_schema": {
            "type": "object",
            "properties": {
                "observation_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of observation IDs to delete (use the exact ID from [id:xxx] in search results)",
                },
            },
            "required": ["observation_ids"],
        },
    },
    "get_reasoning_chain": {
        "name": "get_reasoning_chain",
        "description": "Get the reasoning chain for an observation - traverse the tree to find premises (for deductive) or sources (for inductive), and/or find conclusions derived from this observation. Use this to understand how an observation was derived or what conclusions depend on it.",
        "input_schema": {
            "type": "object",
            "properties": {
                "observation_id": {
                    "type": "string",
                    "description": "The document ID of the observation to get the reasoning chain for",
                },
                "direction": {
                    "type": "string",
                    "enum": ["premises", "conclusions", "both"],
                    "description": "'premises' to get what this observation is based on, 'conclusions' to get what depends on it, 'both' for full context",
                    "default": "both",
                },
            },
            "required": ["observation_id"],
        },
    },
    "search_memory_workspace": {
        "name": "search_memory",
        "description": "Search peer representations in memory using semantic similarity. Name every peer the question covers in ONE call: 'observed' takes a list, and each peer's own global representation is searched (this is where most information lives). Only set 'observer' when you want one peer's specific understanding of another.",
        "input_schema": {
            "type": "object",
            "properties": {
                "observed": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Names of the peers to search, one entry per peer",
                },
                "observer": {
                    "type": "string",
                    "description": "(Optional) name of the observer peer; defaults to each observed peer itself",
                },
                "query": {
                    "type": "string",
                    "description": "Search query text",
                },
                "top_k": {
                    "type": "integer",
                    "description": "(Optional) total results across all peers named (default: 20, max: 40)",
                    "default": 20,
                },
            },
            "required": ["observed", "query"],
        },
    },
    "get_peer_card_by_name": {
        "name": "get_peer_card",
        "description": "Get the peer card for a specific peer relationship. Specify the observer and observed peer names.",
        "input_schema": {
            "type": "object",
            "properties": {
                "observer": {
                    "type": "string",
                    "description": "Name of the observer peer",
                },
                "observed": {
                    "type": "string",
                    "description": "Name of the observed peer",
                },
            },
            "required": ["observer", "observed"],
        },
    },
}

# Tools for the dialectic agent (analysis)
DIALECTIC_TOOLS: list[dict[str, Any]] = [
    TOOLS["search_memory"],
    TOOLS["search_messages"],
    TOOLS["get_observation_context"],
    # TOOLS["create_observations_deductive"],
    TOOLS["grep_messages"],  # For exact text search (names, dates, keywords)
    TOOLS["get_messages_by_date_range"],  # For temporal/date-based queries
    TOOLS["search_messages_temporal"],  # Semantic search + date filtering
    TOOLS["get_reasoning_chain"],  # Traverse reasoning trees
]

# Minimal tools for dialectic agent at "minimal" reasoning level
# Reduces cost by limiting tool definitions in context
DIALECTIC_TOOLS_MINIMAL: list[dict[str, Any]] = [
    TOOLS["search_memory"],
    TOOLS["search_messages"],
]

# Tools for the workspace-level dialectic agent. Observation search stays
# pair-scoped (observer/observed are TOOL ARGUMENTS the agent must supply
# after routing) -- matching both the (observer, observed) collection
# ownership and the per-pair vector-store namespaces. Message tools are
# workspace-flat and double as the routing signal (results carry peer_name).
WORKSPACE_DIALECTIC_TOOLS: list[dict[str, Any]] = [
    TOOLS["search_memory_workspace"],
    TOOLS["search_messages"],
    TOOLS["get_observation_context"],
    TOOLS["grep_messages"],
    TOOLS["get_peer_card_by_name"],
    TOOLS["get_messages_by_date_range"],
    TOOLS["search_messages_temporal"],
    TOOLS["get_reasoning_chain"],
]

# Reduced workspace loadout for reasoning_level="minimal" (token cost of the
# tool definitions themselves), mirroring DIALECTIC_TOOLS_MINIMAL.
WORKSPACE_TOOLS_MINIMAL: list[dict[str, Any]] = [
    TOOLS["search_memory_workspace"],
    TOOLS["search_messages"],
]

# Workspace tools that read the corpus. The workspace agent's forced first
# turn is satisfied only by one of these, not by an orientation tool.
WORKSPACE_RECALL_TOOLS: frozenset[str] = frozenset(
    {
        "search_memory",
        "search_messages",
        "grep_messages",
        "get_observation_context",
        "get_messages_by_date_range",
        "search_messages_temporal",
    }
)

# Names the model calls for tools that only read. When every call in one model
# response names one of these, a dialectic executor's calls run concurrently
# (see ToolExecutor). A tool's advertised name can differ from its TOOLS key.
READ_ONLY_TOOLS: frozenset[str] = frozenset(
    TOOLS[key]["name"]
    for key in (
        "search_memory",
        "search_memory_workspace",
        "search_messages",
        "grep_messages",
        "get_observation_context",
        "get_messages_by_date_range",
        "search_messages_temporal",
        "get_reasoning_chain",
        "get_peer_card_by_name",
    )
)


@dataclass(frozen=True)
class ToolExecutor:
    """An agent's tool executor.

    The tool loop runs one response's calls concurrently when all of them are
    in `read_only_tools`, and one after another otherwise.
    """

    execute: Callable[[str, dict[str, Any]], Awaitable[str]]
    read_only_tools: frozenset[str] = frozenset()

    async def __call__(self, tool_name: str, tool_input: dict[str, Any]) -> str:
        return await self.execute(tool_name, tool_input)


# Tools for the deduction specialist (dreamer phase 1)
# Creates deductive observations from explicit observations, can delete duplicates
# Includes message access for context and self-directed exploration
DEDUCTION_SPECIALIST_TOOLS: list[dict[str, Any]] = [
    # Discovery tools
    TOOLS["get_recent_observations"],
    TOOLS["search_memory"],
    TOOLS["get_source_messages"],
    TOOLS["search_messages"],
    # Action tools
    TOOLS["create_observations_deductive"],
    TOOLS["delete_observations"],
    TOOLS["edit_peer_card"],
    TOOLS["update_peer_card"],
]

# Tools for the induction specialist (dreamer phase 2)
# Creates inductive observations from explicit and deductive observations
# Includes message access for context and self-directed exploration
# Induction does not write to the peer card — that is deduction's responsibility.
INDUCTION_SPECIALIST_TOOLS: list[dict[str, Any]] = [
    # Discovery tools
    TOOLS["get_recent_observations"],
    TOOLS["search_memory"],
    TOOLS["get_source_messages"],
    TOOLS["search_messages"],
    # Action tools
    TOOLS["create_observations_inductive"],
]

# Tools for the card-refresh specialist (card_refresh dream type).
# Card-only maintenance: discovery plus the card writes. Deliberately
# excludes every observation-mutating tool (create_observations*,
# delete_observations) — a card refresh must never touch observations.
CARD_REFRESH_SPECIALIST_TOOLS: list[dict[str, Any]] = [
    # Discovery tools
    TOOLS["get_recent_observations"],
    TOOLS["search_memory"],
    TOOLS["get_session_summaries"],
    # Action tools
    TOOLS["edit_peer_card"],
    TOOLS["update_peer_card"],
]


# Levels whose source_ids must resolve to real documents before persistence.
_SOURCE_GROUNDED_LEVELS: tuple[str, ...] = ("deductive", "inductive", "contradiction")


async def _filter_ungrounded_source_ids(
    observations: list[schemas.ObservationInput],
    *,
    workspace_name: str,
    observer: str,
    observed: str,
) -> tuple[list[schemas.ObservationInput], list[ObservationFailure]]:
    """Drop cited source_ids that resolve to no existing document.

    Derived observations must cite the documents they are built on, but models
    sometimes fabricate ids (or paste message text) to satisfy the tool
    schema, and nothing downstream re-checks them: a dangling id becomes
    permanent false provenance, breaks ``get_child_observations`` traversal,
    and silently skews ``_latest_source_timestamp``. Resolve every cited id
    against real documents before persistence: fabricated ids are stripped,
    and an observation left with fewer real sources than
    ``validate_level_fields`` requires for its level (1, or 2 for
    contradiction) is rejected as an ``ObservationFailure`` rather than
    stored.

    Returns (grounded observations, failures for ungrounded observations).
    """
    cited_ids: set[str] = set()
    for obs in observations:
        if obs.level in _SOURCE_GROUNDED_LEVELS and obs.source_ids:
            cited_ids.update(obs.source_ids)
    if not cited_ids:
        return observations, []

    async with tracked_db("create_observations.ground_sources", read_only=True) as db:
        docs = await crud.fetch_documents_by_ids(
            db,
            workspace_name=workspace_name,
            observer=observer,
            observed=observed,
            document_ids=list(cited_ids),
        )
        # Collect ids inside the session scope — the ORM objects expire when
        # it closes, and a refresh outside it has no session to run on.
        resolved_ids = {doc.id for doc in docs}

    grounded: list[schemas.ObservationInput] = []
    failed: list[ObservationFailure] = []
    for obs in observations:
        if obs.level not in _SOURCE_GROUNDED_LEVELS or not obs.source_ids:
            grounded.append(obs)
            continue
        real_ids = [sid for sid in obs.source_ids if sid in resolved_ids]
        dropped = len(obs.source_ids) - len(real_ids)
        # Mirror the per-level minimums enforced by validate_level_fields.
        min_sources = 2 if obs.level == "contradiction" else 1
        if len(real_ids) < min_sources:
            failed.append(
                ObservationFailure(
                    content_preview=obs.content[:50],
                    error=(
                        f"{dropped} of {len(obs.source_ids)} source_ids do not "
                        f"resolve to existing observations; '{obs.level}' requires "
                        f"at least {min_sources} real source(s) "
                        f"(cite only ids shown as [id:xxx] in observation results)"
                    ),
                )
            )
            continue
        if dropped:
            logger.warning(
                "Dropped %d unresolvable source_ids from %s observation in %s/%s/%s",
                dropped,
                obs.level,
                workspace_name,
                observer,
                observed,
            )
            obs = obs.model_copy(update={"source_ids": real_ids})
        grounded.append(obs)
    return grounded, failed


async def create_observations(
    observations: list[schemas.ObservationInput],
    observer: str,
    observed: str,
    session_name: str | None,
    workspace_name: str,
    message_ids: list[int],
    message_created_at: str,
    run_id: str | None = None,
    parent_category: str | None = None,
    history: DreamHistoryTarget | None = None,
) -> ObservationsCreatedResult:
    """
    Create multiple observations (documents) in the memory system in a single call.

    Uses short-lived DB sessions to avoid holding connections during embedding API calls.

    Args:
        observations: List of validated observation inputs
        observer: The peer making the observation
        observed: The peer being observed
        session_name: Session identifier
        workspace_name: Workspace identifier
        message_ids: List of message IDs these observations are based on
        message_created_at: Timestamp of the message that triggered these observations
        run_id: Agent run id, threaded onto the embedding-call ContextVar so
            EmbeddingCallCompletedEvents emitted here can be joined back to
            the originating agent run.
        history: Dream run to record the created and replaced conclusions to

    Returns:
        ObservationsCreatedResult with created count and any per-observation failures
    """
    if not observations:
        logger.warning("create_observations called with empty list")
        return ObservationsCreatedResult(created_count=0, created_levels=[], failed=[])

    # Normalize before the emptiness check: str.strip() does not remove NUL,
    # so content that normalizes away has to be dropped afterwards.
    normalized_observations = [
        normalized
        for normalized in (_normalized_observation_input(obs) for obs in observations)
        if normalized.content
    ]
    if not normalized_observations:
        logger.info("No non-empty observations to create")
        return ObservationsCreatedResult(created_count=0, created_levels=[], failed=[])

    # Ground cited source_ids against real documents before persistence —
    # fabricated ids are stripped and observations left without the required
    # real sources are rejected (see _filter_ungrounded_source_ids).
    normalized_observations, failed = await _filter_ungrounded_source_ids(
        normalized_observations,
        workspace_name=workspace_name,
        observer=observer,
        observed=observed,
    )
    if not normalized_observations:
        logger.info("No observations with resolvable source_ids to create")
        return ObservationsCreatedResult(
            created_count=0, created_levels=[], failed=failed
        )

    # Ensure collection exists (short DB scope)
    async with tracked_db("create_observations.collection") as db:
        collection_result = await crud.get_or_create_collection(
            db,
            workspace_name,
            observer=observer,
            observed=observed,
        )
        await db.commit()
        await collection_result.post_commit()

    # Compute embeddings (no DB needed)
    contents = [obs.content for obs in normalized_observations]
    embeddings_by_index: dict[int, list[float]] | None = None
    try:
        with embedding_call_purpose(
            EmbeddingCallPurpose.CREATE_OBSERVATIONS.value,
            workspace_name=workspace_name,
            run_id=run_id,
            parent_category=parent_category,
        ):
            embeddings = await embedding_client.simple_batch_embed(
                contents, on_oversize="truncate"
            )
        embeddings_by_index = dict(
            zip(range(len(normalized_observations)), embeddings, strict=True)
        )
    except Exception as e:
        logger.warning(
            "Batch embedding failed for create_observations; falling back to per-observation embedding: %s",
            e,
        )

    # Build document objects with pre-computed embeddings
    documents: list[schemas.DocumentCreate] = []
    for i, obs in enumerate(normalized_observations):
        embedding: list[float]
        if embeddings_by_index is not None:
            embedding = embeddings_by_index[i]
        else:
            try:
                with embedding_call_purpose(
                    EmbeddingCallPurpose.CREATE_OBSERVATIONS.value,
                    workspace_name=workspace_name,
                    run_id=run_id,
                    parent_category=parent_category,
                ):
                    embedding = await embedding_client.embed(obs.content)
            except Exception as e:
                logger.warning(
                    "Error embedding observation content for level '%s': %s",
                    obs.level,
                    e,
                )
                failed.append(
                    ObservationFailure(
                        content_preview=obs.content[:50],
                        error=f"Embedding failed: {e}",
                    )
                )
                continue

        # Build metadata with level-specific fields
        # source_ids intentionally omitted from metadata: linkage lives in
        # the document_sources table (via DocumentCreate.source_ids below).
        metadata = schemas.DocumentMetadata(
            message_ids=message_ids,
            message_created_at=message_created_at,
            premises=obs.premises if obs.level == "deductive" else None,
            sources=obs.sources
            if obs.level in ("inductive", "contradiction")
            else None,
            pattern_type=obs.pattern_type if obs.level == "inductive" else None,
            confidence=(obs.confidence or "medium")
            if obs.level == "inductive"
            else None,
        )

        doc = schemas.DocumentCreate(
            content=obs.content,
            session_name=session_name,
            level=obs.level,
            metadata=metadata,
            embedding=embedding,
            source_ids=obs.source_ids
            if obs.level in ("deductive", "inductive", "contradiction")
            else None,
        )
        documents.append(doc)

    # Bulk create all documents (short DB scope)
    accepted: list[schemas.DocumentCreate] = []
    if documents:
        async with tracked_db("create_observations.save") as db:
            create_result = await crud.create_documents(
                db,
                documents=documents,
                workspace_name=workspace_name,
                observer=observer,
                observed=observed,
                deduplicate=settings.DERIVER.DEDUPLICATE,
                history=history,
            )
            await db.commit()
            await create_result.post_commit()
            accepted = create_result.created_documents
        logger.info(
            "Created %d observations in %s/%s/%s",
            len(accepted),
            workspace_name,
            observer,
            observed,
        )

    return ObservationsCreatedResult(
        created_count=len(accepted),
        created_levels=[doc.level for doc in accepted],
        failed=failed,
    )


async def search_memory(
    workspace_name: str,
    observer: str,
    observed: str,
    query: str,
    limit: int,
    levels: list[str] | None = None,
    embedding: list[float] | None = None,
    session_allowlist: list[str] | None = None,
    documents_out: list[models.Document] | None = None,
) -> Representation:
    """
    Search for observations in memory using semantic similarity.

    Does not require a DB session — ``query_documents`` manages its own
    short-lived sessions so no connection is held during external calls.

    Args:
        workspace_name: Workspace identifier
        observer: The peer who made the observations
        observed: The peer who was observed
        query: Search query text
        limit: Maximum number of results
        levels: Optional list of observation levels to filter by
                (e.g., ["explicit"], ["deductive", "inductive", "contradiction"])
        embedding: Optional pre-computed embedding to avoid redundant API calls
        documents_out: Optional list the matched documents are appended to, for
                callers that need the rows and not just the representation
                built from them

    Returns:
        Representation object containing relevant observations
    """
    # Fail closed on an empty allowlist — downstream stores drop empty IN
    # clauses, which would silently widen scope.
    if session_allowlist is not None and not session_allowlist:
        return Representation()

    if session_allowlist is not None:
        levels = allowlist_safe_levels(levels)
        if not levels:
            return Representation()

    # Build filters for levels / session allowlist if specified
    filters: dict[str, Any] = {}
    if levels:
        filters["level"] = {"in": levels}
    if session_allowlist is not None:
        filters["session_name"] = {"in": session_allowlist}

    documents = await crud.query_documents(
        db=None,
        workspace_name=workspace_name,
        observer=observer,
        observed=observed,
        query=query,
        top_k=limit,
        filters=filters or None,
        embedding=embedding,
    )

    if documents_out is not None:
        documents_out.extend(documents)

    return Representation.from_documents(documents)


async def get_observation_context(
    db: AsyncSession,
    workspace_name: str,
    session_name: str | None,
    message_ids: list[str],
    observer: str | None = None,
    session_allowlist: list[str] | None = None,
) -> list[models.Message]:
    """
    Retrieve messages for given message IDs along with surrounding context.

    Takes message IDs (from an observation's message_ids field) and retrieves those
    messages plus the messages immediately before and after each one to provide
    conversation context.

    Args:
        db: Database session
        workspace_name: Workspace identifier
        session_name: Session identifier (optional)
            Deprecated for *scoping*: prefer session_allowlist, which
            intersects with observer membership. This parameter also pins
            the query to one session and bypasses observer scoping, so it
            is not a drop-in equivalent and is not removed.
        message_ids: List of message IDs to retrieve
        observer: When provided and session_name is None, scope results
            to sessions this peer belongs to
        session_allowlist: Optional session allowlist. None is unrestricted; an
            empty list fails closed (empty result); a populated list is
            intersected with the observer's session scope when observer is set

    Returns:
        List of messages in chronological order, including the requested messages and surrounding context
    """
    if not message_ids:
        return []

    from src.crud.message import resolve_session_scope_clauses

    # Scope as SQL rather than as a fetched name list. The scope is applied to
    # both the CTE and the outer select, so a materialized list would spend two
    # bind parameters per session the observer belongs to — enough sessions and
    # the statement exceeds the driver's 65535-parameter ceiling and cannot be
    # sent at all.
    scope_clauses, deny = resolve_session_scope_clauses(
        workspace_name,
        session_name,
        session_allowlist,
        observer,
        models.Message.session_name,
    )
    if deny:
        return []

    # Use a CTE to get (session_name, seq_in_session) for target messages
    stmt = (
        select(
            models.Message.tenant_id,
            models.Message.session_name,
            models.Message.seq_in_session,
        )
        .where(models.Message.workspace_name == workspace_name)
        .where(models.Message.public_id.in_(message_ids))
        .where(live_message_row())
    )

    if session_name:
        stmt = stmt.where(models.Message.session_name == session_name)
    for clause in scope_clauses:
        stmt = stmt.where(clause)

    target_seqs_cte = stmt.cte("target_seqs")

    # Query messages within ±1 seq of a target in the target's own session.
    # region ai
    # seq_in_session is per-session, so the neighbour test must also match the
    # session: without it, a call with no session_name (peer-scoped) pulls the
    # seq±1 rows of every other session the observer can see. Ordered by
    # session first so a peer-scoped result keeps each session's turns
    # together for the transcript it feeds.
    # endregion
    stmt = (
        select(models.Message)
        .where(models.Message.workspace_name == workspace_name)
        .where(live_message_row())
        .where(
            select(target_seqs_cte.c.seq_in_session)
            .where(target_seqs_cte.c.tenant_id == models.Message.tenant_id)
            .where(target_seqs_cte.c.session_name == models.Message.session_name)
            .where(
                models.Message.seq_in_session.between(
                    target_seqs_cte.c.seq_in_session - 1,
                    target_seqs_cte.c.seq_in_session + 1,
                )
            )
            .exists()
        )
        .order_by(
            models.Message.session_name.asc(), models.Message.seq_in_session.asc()
        )
    )

    if session_name:
        stmt = stmt.where(models.Message.session_name == session_name)
    for clause in scope_clauses:
        stmt = stmt.where(clause)

    result = await db.execute(stmt)
    messages = list(result.scalars().all())

    return messages


@dataclass
class ToolContext:
    """Context object passed to tool handlers."""

    workspace_name: str
    observer: str
    observed: str
    session_name: str | None
    current_messages: list[models.Message] | None
    include_observation_ids: bool
    # Shared lock for serializing writes to the same workspace/observer/observed.
    # This lock is obtained from the module-level registry to ensure all concurrent
    # tool executors for the same data share the same lock.
    db_lock: asyncio.Lock
    # Optional resolved configuration for checking feature flags
    configuration: ResolvedConfiguration | None = None
    # Optional session allowlist (dialectic filters). When set, message and
    # conclusion recall is restricted to these sessions (intersected with
    # observer membership); empty list fails closed.
    session_allowlist: list[str] | None = None
    # Telemetry context fields
    run_id: str | None = None
    agent_type: str | None = None  # "dialectic", "deriver", "dreamer"
    parent_category: str | None = None  # Parent category for CloudEvents
    # Set only when the caller asked for evidence. Read handlers append the rows
    # they loaded; `dataclasses.replace` copies of this context share the same
    # accumulator, so delegating handlers reach it without extra wiring.
    evidence: EvidenceAccumulator | None = None
    # Set only for dream specialists whose run is recorded for Representation
    # History. Write handlers record their changes to it in the same
    # transaction as the change.
    history: DreamHistoryTarget | None = None
    # Sessions message reads are limited to instead of `session_name` and the
    # observer's memberships (a scope peer keeps its membership check), and on
    # top of `session_allowlist`. None adds no limit; an empty list fails
    # closed. Unlike `session_allowlist` it leaves conclusion recall alone. An
    # unpinned dream sets it; `session_name` then only stamps what it writes.
    message_session_allowlist: list[str] | None = None
    # Set for a dream: its card writes are refused once the card is reset.
    peer_card_guard: PeerCardGuard | None = None
    # The dream was shown only the user's entries of the card, so a rewrite keeps them.
    rebuilding_peer_card: bool = False


def _message_session(ctx: ToolContext) -> str | None:
    """The one session message reads are limited to, or None when an allowlist scopes them."""
    return None if ctx.message_session_allowlist is not None else ctx.session_name


def _message_observer(ctx: ToolContext) -> str | None:
    """The peer whose session memberships scope message reads, if any.

    A message allowlist already names the sessions: an unpinned dream's, built
    from the sessions its own conclusions came from, which the observer may not
    have joined. A scope peer keeps its membership check either way.
    """
    if ctx.message_session_allowlist is not None and not is_scope_peer_name(
        ctx.observer
    ):
        return None
    return ctx.observer or None


def _message_allowlist(ctx: ToolContext) -> list[str] | None:
    """The sessions message reads may use: `session_allowlist` and
    `message_session_allowlist` together, None when neither is set."""
    if ctx.message_session_allowlist is None:
        return ctx.session_allowlist
    if ctx.session_allowlist is None:
        return ctx.message_session_allowlist
    allowed = set(ctx.session_allowlist)
    return [s for s in ctx.message_session_allowlist if s in allowed]


def _normalize_observation_id(obs_id: str) -> str:
    """Strip the display-format ``id:`` prefix from a model-supplied observation ID.

    Observations are presented to agents as ``[id:xxx]`` (see
    ``Representation.str_with_ids``), and despite tool-schema instructions to
    pass the bare ID, models sometimes copy the prefix verbatim. Since document
    IDs are nanoids whose alphabet includes ``-`` and ``_``, only the ``id:``
    prefix and surrounding whitespace are stripped — anything more aggressive
    could mangle legitimate IDs.
    """
    obs_id = obs_id.strip()
    if obs_id.lower().startswith("id:"):
        obs_id = obs_id[3:]
    return obs_id.strip()


async def _latest_source_timestamp(
    ctx: ToolContext,
    observations: list[schemas.ObservationInput],
) -> str | None:
    """Latest ``message_created_at`` across all source observations in the batch.

    Dreamer conclusions (deductive/inductive) are derived from existing
    observations referenced by ``source_ids`` rather than from live messages.
    Their logical timestamp is the point when the conclusion became possible
    from its evidence, not when the dreamer happened to run, so we date
    ``internal_metadata["message_created_at"]`` to the most recent source
    observation. The physical ``Document.created_at`` column remains the insert
    time. Returns None if no source_ids resolve to a usable timestamp (caller
    falls back to now).
    """
    source_ids: list[str] = []
    for obs in observations:
        if obs.source_ids:
            source_ids.extend(obs.source_ids)
    if not source_ids:
        return None

    latest: datetime | None = None
    async with tracked_db("create_observations.source_ts", read_only=True) as db:
        docs = await crud.fetch_documents_by_ids(
            db,
            workspace_name=ctx.workspace_name,
            observer=ctx.observer,
            observed=ctx.observed,
            document_ids=list(set(source_ids)),
        )
        for doc in docs:
            raw = doc.internal_metadata.get("message_created_at")
            if not isinstance(raw, str):
                continue
            try:
                # always tz-aware, so the comparison below can't crash on mixed formats
                parsed = parse_datetime_iso(raw)
            except ValueError:
                continue
            if latest is None or parsed > latest:
                latest = parsed

    return format_datetime_utc(latest) if latest is not None else None


async def _handle_create_observations_impl(
    ctx: ToolContext,
    tool_input: dict[str, Any],
    *,
    forced_level: str | None = None,
) -> "str | ToolResult":
    """Handle create_observations tool."""
    raw_observations: Any = tool_input.get("observations", [])
    if not isinstance(raw_observations, list):
        return (
            "ERROR: observations must be a list of objects, "
            f"got {type(raw_observations).__name__}"
        )
    if not raw_observations:
        return "ERROR: observations list is empty"

    observation_dicts: list[dict[str, Any]] = []
    validation_failures: list[ObservationFailure] = []
    for obs in cast(list[Any], raw_observations):
        if isinstance(obs, dict):
            observation_dicts.append(cast(dict[str, Any], obs))
        else:
            validation_failures.append(
                ObservationFailure(
                    content_preview=str(obs)[:50],
                    error=(
                        "Each observation must be an object with a 'content' "
                        f"field, got {type(obs).__name__}"
                    ),
                )
            )

    # Set context-specific default level before Pydantic validation
    default_level = "explicit" if ctx.current_messages else "deductive"
    for obs in observation_dicts:
        if forced_level is not None:
            obs["level"] = forced_level
        else:
            obs.setdefault("level", default_level)
        # Models sometimes copy the display-format "id:" prefix into source_ids;
        # normalize so provenance links reference real document IDs.
        source_ids = obs.get("source_ids")
        if isinstance(source_ids, list):
            normalized_source_ids: list[str] = []
            for source_id in cast(list[Any], source_ids):
                if isinstance(source_id, str):
                    normalized_source_ids.append(_normalize_observation_id(source_id))
            obs["source_ids"] = normalized_source_ids
    # Validate observations individually so valid ones are still processed
    observations: list[schemas.ObservationInput] = []
    for obs in observation_dicts:
        try:
            validated = schemas.ObservationInput.model_validate(obs)
        except ValidationError as e:
            validation_failures.append(
                ObservationFailure(
                    content_preview=str(obs.get("content", ""))[:50],
                    error=f"Validation failed: {e}",
                )
            )
            continue
        # Deriver can only create explicit observations
        if ctx.current_messages and validated.level != "explicit":
            validation_failures.append(
                ObservationFailure(
                    content_preview=validated.content[:50],
                    error=f"Deriver can only create 'explicit' observations, got '{validated.level}'",
                )
            )
            continue
        # Session-purity invariant: explicit observations record what was
        # directly derived from a session's messages. Agents that are not
        # processing messages (dreamer specialists, dialectic) must not mint
        # them — consolidation output belongs at a derived level.
        if not ctx.current_messages and validated.level == "explicit":
            validation_failures.append(
                ObservationFailure(
                    content_preview=validated.content[:50],
                    error=(
                        "Only message ingestion can create 'explicit' observations; "
                        "use a derived level (deductive/inductive/contradiction)"
                    ),
                )
            )
            continue
        observations.append(validated)

    if not observations:
        failure_details = "; ".join(
            f"'{f.content_preview}': {f.error}" for f in validation_failures
        )
        return f"ERROR: All observations failed validation: {failure_details}"

    # Determine message context
    if ctx.current_messages:
        message_ids = [msg.id for msg in ctx.current_messages]
        # same ISO-8601 Z format as the dreamer path below
        message_created_at = format_datetime_utc(ctx.current_messages[-1].created_at)
    else:
        # Dreamer path: no current messages. Backdate the conclusion to the
        # latest source observation, which is when the inference became possible.

        message_ids = []
        message_created_at = (
            await _latest_source_timestamp(ctx, observations)
        ) or utc_now_iso()

    # Use lock to serialize database writes (prevents concurrent commit issues)
    async with ctx.db_lock:
        result = await create_observations(
            observations=observations,
            observer=ctx.observer,
            observed=ctx.observed,
            session_name=ctx.session_name,
            workspace_name=ctx.workspace_name,
            message_ids=message_ids,
            message_created_at=message_created_at,
            run_id=ctx.run_id,
            parent_category=ctx.parent_category,
            history=ctx.history,
        )

    # Merge validation and embedding failures
    all_failures = validation_failures + result.failed

    # Count levels from actually-created observations
    levels = result.created_levels
    explicit_count = levels.count("explicit")
    deductive_count = levels.count("deductive")
    inductive_count = levels.count("inductive")
    contradiction_count = levels.count("contradiction")

    # Emit telemetry event if context is available
    if ctx.run_id and ctx.agent_type and ctx.parent_category:
        emit(
            AgentToolConclusionsCreatedEvent(
                run_id=ctx.run_id,
                iteration=get_current_iteration(),
                parent_category=ctx.parent_category,
                agent_type=ctx.agent_type,
                workspace_name=ctx.workspace_name,
                observer=ctx.observer,
                observed=ctx.observed,
                conclusion_count=result.created_count,
                levels=levels,
            )
        )

    response = (
        f"Created {result.created_count} observations for {ctx.observed} by {ctx.observer} "
        f"({explicit_count} explicit, {deductive_count} deductive, "
        f"{inductive_count} inductive, {contradiction_count} contradiction)"
    )

    if all_failures:
        failure_details = "; ".join(
            f"'{f.content_preview}': {f.error}" for f in all_failures
        )
        response += f"\nFailed {len(all_failures)}: {failure_details}"

    # +5: surface created_count so DreamSpecialistEvent can sum actual
    # observations across the run rather than just counting create_observations
    # calls (which would conflate "1 call that made 5 observations" with
    # "5 calls that each made 1").
    from src.utils.types import ToolResult

    return ToolResult(
        content=response,
        metadata={"created_count": result.created_count, "levels": levels},
    )


async def _handle_create_observations_deductive(
    ctx: ToolContext, tool_input: dict[str, Any]
) -> "str | ToolResult":
    return await _handle_create_observations_impl(
        ctx,
        tool_input,
        forced_level="deductive",
    )


async def _handle_create_observations_inductive(
    ctx: ToolContext, tool_input: dict[str, Any]
) -> "str | ToolResult":
    return await _handle_create_observations_impl(
        ctx,
        tool_input,
        forced_level="inductive",
    )


_PEER_CARD_RESET = (
    "Not applied: the peer card was reset after this run started, because something it "
    "may rest on was deleted or the card was set by hand. Don't write the card again in "
    "this run."
)


async def _peer_card_write_refused(ctx: ToolContext, db: AsyncSession) -> str:
    """Give up a refused card write, and queue a rebuild if a deletion caused it."""
    await db.rollback()
    await crud.rebuild_refused_card(
        db, ctx.workspace_name, observer=ctx.observer, observed=ctx.observed
    )
    await db.commit()
    return _PEER_CARD_RESET


async def _handle_update_peer_card(
    ctx: ToolContext, tool_input: dict[str, Any]
) -> "str | ToolResult":
    """Handle update_peer_card tool."""
    # Check if peer card creation is disabled via configuration
    if ctx.configuration is not None and not ctx.configuration.peer_card.create:
        logger.info(
            "Peer card creation disabled for %s, skipping update",
            ctx.workspace_name,
        )
        return (
            "Peer card creation is disabled for this workspace/session configuration."
        )

    raw_peer_card_content = tool_input.get("content")

    # Guard against None or empty content — keep the existing peer card.
    if raw_peer_card_content is None:
        logger.warning(
            "Peer card update called with None content for %s, keeping existing card",
            ctx.workspace_name,
        )
        return "Peer card content was empty, no update performed."

    # Normalize, validate structure, and deduplicate to keep peer cards bounded
    # and on-spec.
    normalized = _normalize_peer_card_entries(_as_str_list(raw_peer_card_content))
    normalized_peer_card = normalized.entries
    rejected_count = normalized.rejected_count

    if rejected_count:
        logger.info(
            "Peer card update for %s/%s/%s rejected %d structurally invalid entries",
            ctx.workspace_name,
            ctx.observer,
            ctx.observed,
            rejected_count,
        )

    # Don't clear the peer card if all content normalized to empty or every
    # entry was structurally invalid.
    if not normalized_peer_card:
        logger.warning(
            "Peer card update normalized to empty for %s (rejected=%d), keeping existing card",
            ctx.workspace_name,
            rejected_count,
        )
        if rejected_count:
            return normalized.rejection_feedback(f"all {rejected_count}")
        return "Peer card content was empty after normalization, no update performed."

    if len(normalized_peer_card) > MAX_PEER_CARD_FACTS:
        logger.warning(
            "Peer card update exceeded max facts (%s), truncating from %s to %s",
            MAX_PEER_CARD_FACTS,
            len(normalized_peer_card),
            MAX_PEER_CARD_FACTS,
        )
        normalized_peer_card = normalized_peer_card[:MAX_PEER_CARD_FACTS]

    async with ctx.db_lock, tracked_db("tool.update_peer_card") as db:
        if ctx.rebuilding_peer_card:
            stored = await crud.get_peer_card_state(
                db,
                ctx.workspace_name,
                observer=ctx.observer,
                observed=ctx.observed,
                for_update=True,
            )
            user_entries = stored.without_dream_entries()
            user_keys = {peer_card_entry_key(line) for line in user_entries}
            normalized_peer_card = user_entries + [
                line
                for line in normalized_peer_card
                if peer_card_entry_key(line) not in user_keys
            ]
            # The user's own entries can be over the limit; a dream's can't.
            normalized_peer_card = normalized_peer_card[
                : max(MAX_PEER_CARD_FACTS, len(user_entries))
            ]
        try:
            card_write = await crud.set_peer_card(
                db,
                workspace_name=ctx.workspace_name,
                peer_card=normalized_peer_card,
                observer=ctx.observer,
                observed=ctx.observed,
                history=ctx.history,
                guard=ctx.peer_card_guard,
            )
        except PeerCardResetError:
            return await _peer_card_write_refused(ctx, db)
        await db.commit()
        await card_write.post_commit()
    logger.info(
        f"Updated peer card for {ctx.workspace_name}/{ctx.observer}/{ctx.observed}"
    )

    # Emit telemetry event if context is available
    if ctx.run_id and ctx.agent_type and ctx.parent_category:
        # Count facts in peer card (content is a list of strings per tool schema)
        emit(
            AgentToolPeerCardUpdatedEvent(
                run_id=ctx.run_id,
                iteration=get_current_iteration(),
                parent_category=ctx.parent_category,
                agent_type=ctx.agent_type,
                workspace_name=ctx.workspace_name,
                observer=ctx.observer,
                observed=ctx.observed,
                facts_count=len(normalized_peer_card),
            )
        )

    # signal a successful peer_card update so DreamSpecialistEvent
    # can set its `peer_card_updated` flag without name-counting.
    from src.utils.types import ToolResult

    success_content = (
        f"Updated peer card for {ctx.observed} by {ctx.observer} "
        f"with {len(normalized_peer_card)} entries."
    )
    if rejected_count:
        # Partial reject: surface the rejection so the model can re-emit the
        # dropped entries (with correct prefixes) on a retry instead of
        # silently losing them.
        accepted = len(normalized_peer_card)
        total = accepted + rejected_count
        success_content = f"{success_content} {normalized.rejection_feedback(f'{rejected_count} of {total}')}"
    return ToolResult(
        content=success_content,
        metadata={
            "peer_card_updated": True,
            "facts_count": len(normalized_peer_card),
            "rejected_count": rejected_count,
        },
    )


async def _handle_edit_peer_card(
    ctx: ToolContext, tool_input: dict[str, Any]
) -> "str | ToolResult":
    """Handle edit_peer_card: add and remove single entries in one write."""
    if ctx.configuration is not None and not ctx.configuration.peer_card.create:
        logger.info(
            "Peer card creation disabled for %s, skipping edit",
            ctx.workspace_name,
        )
        return (
            "Peer card creation is disabled for this workspace/session configuration."
        )

    additions = _normalize_peer_card_entries(_as_str_list(tool_input.get("add")))
    removals = [
        line
        for line in (
            strip_nul(item).strip() for item in _as_str_list(tool_input.get("remove"))
        )
        if line
    ]
    if not additions.entries and not removals:
        if additions.rejected_count:
            return additions.rejection_feedback(f"all {additions.rejected_count}")
        return "Nothing to edit: pass entries in `add` or `remove`."

    removal_keys = {peer_card_entry_key(line) for line in removals}
    async with ctx.db_lock, tracked_db("tool.edit_peer_card") as db:
        stored = await crud.get_peer_card_state(
            db,
            ctx.workspace_name,
            observer=ctx.observer,
            observed=ctx.observed,
            for_update=True,
        )
        # Before any feedback on the edit: against a card reset since the run started,
        # that feedback would send the run back to retry from its stale prompt.
        if (
            ctx.peer_card_guard is not None
            and ctx.peer_card_guard.epoch != stored.epoch
        ):
            return await _peer_card_write_refused(ctx, db)
        current = stored.card or []
        current_keys = {peer_card_entry_key(line) for line in current}
        unmatched = [
            line for line in removals if peer_card_entry_key(line) not in current_keys
        ]
        kept = [
            line for line in current if peer_card_entry_key(line) not in removal_keys
        ]
        kept_keys = {peer_card_entry_key(line) for line in kept}
        added = [
            line
            for line in additions.entries
            if peer_card_entry_key(line) not in kept_keys
        ]
        new_card = kept + added
        removed_count = len(current) - len(kept)

        notes: list[str] = []
        if additions.rejected_count:
            total = len(additions.entries) + additions.rejected_count
            notes.append(
                additions.rejection_feedback(f"{additions.rejected_count} of {total}")
            )
        suffix = "".join(f" {note}" for note in notes)

        # A removal that misses is usually a paraphrase of an entry meant to be
        # replaced. Applying the rest of the edit would keep the old entry beside
        # its replacement, so refuse the whole edit instead.
        if unmatched:
            listed = "\n".join(
                f"  - {line[:_REJECTED_SAMPLE_LINE_LIMIT]!r}" for line in unmatched
            )
            return (
                "Not applied: these `remove` entries are not on the card. Copy "
                + "the exact text from the card and send the whole edit again:\n"
                + f"{listed}{suffix}"
            )
        # A replacement whose new text was rejected would delete the old entry
        # and add nothing, so refuse the whole edit and show why.
        if removals and additions.rejected_count:
            return (
                "Not applied: an entry in `add` was rejected, so the removals were "
                + "not applied either (the card is unchanged). Fix the rejected "
                + f"entries and send the whole edit again.{suffix}"
            )
        if not added and not removed_count:
            # Every removal matched, so nothing was removed only if there were
            # none, and the valid additions are all on the card already.
            return f"No change: the card already has every entry to add.{suffix}"
        # A card set through the API can already hold more than the limit: an
        # edit may still shrink it or swap entries, but never grow it.
        ceiling = max(MAX_PEER_CARD_FACTS, len(current))
        if len(new_card) > ceiling:
            excess = len(new_card) - ceiling
            return (
                f"Not applied: the card would have {len(new_card)} entries and the "
                + f"limit is {MAX_PEER_CARD_FACTS}. Remove at least {excess} more "
                + f"entries (the ones that matter least) in the same call.{suffix}"
            )
        if not new_card:
            return f"Not applied: this edit would leave the card empty.{suffix}"

        try:
            card_write = await crud.set_peer_card(
                db,
                workspace_name=ctx.workspace_name,
                peer_card=new_card,
                observer=ctx.observer,
                observed=ctx.observed,
                history=ctx.history,
                guard=ctx.peer_card_guard,
            )
        except PeerCardResetError:
            return await _peer_card_write_refused(ctx, db)
        await db.commit()
        await card_write.post_commit()
    logger.info(
        "Edited peer card for %s/%s/%s: +%d -%d",
        ctx.workspace_name,
        ctx.observer,
        ctx.observed,
        len(added),
        removed_count,
    )

    if ctx.run_id and ctx.agent_type and ctx.parent_category:
        emit(
            AgentToolPeerCardUpdatedEvent(
                run_id=ctx.run_id,
                iteration=get_current_iteration(),
                parent_category=ctx.parent_category,
                agent_type=ctx.agent_type,
                workspace_name=ctx.workspace_name,
                observer=ctx.observer,
                observed=ctx.observed,
                facts_count=len(new_card),
            )
        )

    if len(new_card) > MAX_PEER_CARD_FACTS:
        size = (
            f"It now has {len(new_card)} entries, over the limit of "
            + f"{MAX_PEER_CARD_FACTS}: it can shrink but not grow."
        )
    else:
        size = f"It now has {len(new_card)} of {MAX_PEER_CARD_FACTS} entries."
    return ToolResult(
        content=(
            f"Edited peer card for {ctx.observed} by {ctx.observer}: added "
            + f"{len(added)}, removed {removed_count}. {size}{suffix}"
        ),
        metadata={
            "peer_card_updated": True,
            "facts_count": len(new_card),
            "rejected_count": additions.rejected_count,
        },
    )


def _record_conclusion_evidence(
    ctx: ToolContext, documents: Sequence[models.Document]
) -> None:
    """Record conclusions a read returned, when evidence was asked for."""
    if ctx.evidence is not None:
        ctx.evidence.add_documents(documents)


def _record_message_evidence(
    ctx: ToolContext, messages: Sequence[models.Message]
) -> None:
    """Record messages a read returned, when evidence was asked for."""
    if ctx.evidence is not None:
        ctx.evidence.add_messages(messages)


def _record_snippet_evidence(
    ctx: ToolContext,
    snippets: Sequence[tuple[list[models.Message], list[models.Message]]],
) -> None:
    """Record every message a snippet search surfaced.

    Both halves of a snippet count as read: the surrounding context reaches the
    prompt the same way the matches do.
    """
    for matches, context in snippets:
        _record_message_evidence(ctx, matches)
        _record_message_evidence(ctx, context)


async def _handle_search_memory(
    ctx: ToolContext, tool_input: dict[str, Any]
) -> "str | ToolResult":
    """Handle search_memory tool."""
    from src.utils.types import ToolResult

    top_k = _bounded_int(tool_input.get("top_k"), 20, hi=40)
    query = tool_input["query"]
    try:
        with embedding_call_purpose(
            EmbeddingCallPurpose.SEARCH_MEMORY.value,
            workspace_name=ctx.workspace_name,
            run_id=ctx.run_id,
            parent_category=ctx.parent_category,
        ):
            query_embedding = await embedding_client.embed(query)
    except EmbeddingTokenLimitError:
        return (
            "ERROR: Query exceeds maximum token limit of "
            + f"{settings.EMBEDDING.MAX_INPUT_TOKENS}. Please use a shorter query."
        )
    except ValueError as e:
        # Provider/config failure, not an oversized query. Keep returning a
        # string so the tool loop can continue, but don't blame the query.
        return f"ERROR: Embedding the query failed: {e}"

    # Base telemetry metadata; results_count gets filled in below.
    search_meta: dict[str, Any] = {
        "top_k": top_k,
        "used_embedding": True,
        "embedding_query_count": 1,
        "query_tokens": _estimate_tokens_safe(query),
    }

    # Restrict conclusion recall to the session allowlist when one is set.
    # Empty allowlist fails closed (downstream stores drop empty IN clauses),
    # and only levels with a trustworthy session stamp are served.
    documents: Sequence[models.Document]
    if ctx.session_allowlist is not None and not ctx.session_allowlist:
        documents = []
    else:
        documents = await crud.query_documents(
            db=None,
            workspace_name=ctx.workspace_name,
            observer=ctx.observer,
            observed=ctx.observed,
            query=query,
            top_k=top_k,
            embedding=query_embedding,
            filters={
                "session_name": {"in": ctx.session_allowlist},
                "level": {"in": list(ALLOWLIST_SAFE_LEVELS)},
            }
            if ctx.session_allowlist is not None
            else None,
        )
    _record_conclusion_evidence(ctx, documents)
    mem = Representation.from_documents(documents)
    total_count = mem.len()
    if total_count == 0:
        # Empty-memory fallback: if the memory is *empty*, that means we're
        # quite early in a workspace/peer/session -- in order to give good
        # answers in this stage, and be efficient with tool calls, and make
        # sure the model doesn't short-circuit and think there's nothing
        # here, we automatically search the message history for relevant
        # information.
        zero_hit_meta = {**search_meta, "results_count": 0}
        if ctx.agent_type in ("dialectic", "workspace_dialectic"):
            limit = _bounded_int(tool_input.get("top_k"), 20, hi=20)
            message_output = None
            msg_truncated = False
            msg_original = 0
            snippets = await crud.search_messages(
                workspace_name=ctx.workspace_name,
                session_name=_message_session(ctx),
                query=query,
                limit=limit,
                context_window=0,
                embedding=query_embedding,
                observer=_message_observer(ctx),
                session_allowlist=_message_allowlist(ctx),
            )
            _record_snippet_evidence(ctx, snippets)
            if snippets:
                message_output, msg_truncated, msg_original = _format_message_snippets(
                    snippets, f"for query '{query}'"
                )
            if message_output:
                fallback_meta = {
                    **zero_hit_meta,
                    "results_count": len(snippets),
                    **_truncation_metadata(msg_truncated, msg_original),
                }
                return ToolResult(
                    content=f"No observations yet. Message search results:\n\n{message_output}",
                    metadata=fallback_meta,
                )
            return ToolResult(
                content=(
                    f"No observations found for query '{query}', and no messages found in "
                    "history. Try a different phrasing or use grep_messages for exact text."
                ),
                metadata=zero_hit_meta,
            )
        return ToolResult(
            content=f"No observations found for query '{query}'",
            metadata=zero_hit_meta,
        )
    mem_str = mem.str_with_ids() if ctx.include_observation_ids else str(mem)
    search_meta["results_count"] = total_count
    return ToolResult(
        content=f"Found {total_count} observations for query '{query}':\n\n{mem_str}",
        metadata=search_meta,
    )


async def _handle_get_observation_context(
    ctx: ToolContext, tool_input: dict[str, Any]
) -> "str | ToolResult":
    """Handle get_observation_context tool."""
    async with tracked_db("tool.get_observation_context", read_only=True) as db:
        messages = await get_observation_context(
            db,
            workspace_name=ctx.workspace_name,
            session_name=_message_session(ctx),
            message_ids=tool_input["message_ids"],
            observer=_message_observer(ctx),
            session_allowlist=_message_allowlist(ctx),
        )
        _record_message_evidence(ctx, messages)
        if not messages:
            return f"No messages found for IDs {tool_input['message_ids']}"
        messages_text = "\n".join(
            [
                format_new_turn_with_timestamp(
                    _truncate_message_content(m.content),
                    m.created_at,
                    m.peer_name,
                )
                for m in messages
            ]
        )
    output = f"Retrieved {len(messages)} messages with context:\n{messages_text}"
    return _maybe_truncated_result(output)


def _format_source_messages(
    resolved: list[crud.ConclusionSourceMessages],
    unresolved_ids: list[str],
    messages: list[models.Message],
) -> tuple[str, int, bool, int]:
    """Lay out the messages read for `get_source_messages` under their conclusions.

    Conclusions whose readable messages are the same share one group. A group
    shows each of those messages with the one before and after it in its
    session. Conclusions with no readable message are listed near the top with
    their text, so the model still learns what they say and can search for
    them; ids that named no conclusion are listed there too.

    Output over ``MAX_TOOL_OUTPUT_CHARS`` keeps whole groups from the front and
    ends with the ids of the conclusions left out, so the model can ask for
    those again instead of guessing what was cut. A first group that is over
    the limit alone is cut to fit, and the rest are still named.

    Returns:
        ``(text, conclusions_with_a_readable_message, was_truncated,
        original_chars_before_truncation)``.
    """
    by_public_id = {message.public_id: message for message in messages}
    by_position = {
        (message.session_name, message.seq_in_session): message for message in messages
    }
    groups: dict[frozenset[str], list[crud.ConclusionSourceMessages]] = {}
    unreadable: list[str] = []
    for conclusion in resolved:
        readable = frozenset(
            message_id
            for message_id in conclusion.message_ids
            if message_id in by_public_id
        )
        if readable:
            groups.setdefault(readable, []).append(conclusion)
        else:
            unreadable.append(f"[id:{conclusion.conclusion_id}] {conclusion.content}")
    unreadable.extend(
        f"id:{conclusion_id} (no conclusion with this id in this collection)"
        for conclusion_id in unresolved_ids
    )

    unreadable_block = "\n".join(
        [
            "No readable source messages for:",
            *unreadable,
            "Use search_messages for these.",
        ]
    )
    if not groups:
        content, original_chars, was_truncated = _truncate_tool_output(unreadable_block)
        return content, 0, was_truncated, original_chars

    blocks: list[str] = []
    block_ids: list[list[str]] = []
    for readable, conclusions in groups.items():
        turns: dict[tuple[str, int], models.Message] = {}
        for message_id in readable:
            cited = by_public_id[message_id]
            for offset in (-1, 0, 1):
                position = (cited.session_name, cited.seq_in_session + offset)
                if position in by_position:
                    turns[position] = by_position[position]
        blocks.append(
            "\n".join(
                [
                    "--- Messages behind:",
                    *(f"[id:{c.conclusion_id}] {c.content}" for c in conclusions),
                    "---",
                    *(
                        format_new_turn_with_timestamp(
                            _truncate_message_content(message.content),
                            message.created_at,
                            message.peer_name,
                        )
                        for _, message in sorted(turns.items())
                    ),
                ]
            )
        )
        block_ids.append([c.conclusion_id for c in conclusions])

    with_messages = sum(len(conclusions) for conclusions in groups.values())
    header = (
        f"Source messages for {with_messages} of {with_messages + len(unreadable)} "
        + "conclusions. These are raw messages with no observation ID - do not "
        + "cite them in source_ids; cite the conclusions' ids."
    )
    if unreadable:
        header += "\n" + unreadable_block
    header += "\n\n"
    full_output = header + "\n\n".join(blocks)
    original_chars = len(full_output)
    max_chars = settings.LLM.MAX_TOOL_OUTPUT_CHARS
    if original_chars <= max_chars:
        return full_output, with_messages, False, original_chars

    def left_out_notice(shown: int) -> str:
        left_out = [i for ids in block_ids[shown:] for i in ids]
        if not left_out:
            return ""
        return (
            "\n\n[Output limit reached. Not shown, ask again for: "
            + ", ".join(f"id:{conclusion_id}" for conclusion_id in left_out)
            + "]"
        )

    shown = 0
    for count in range(1, len(blocks) + 1):
        candidate = header + "\n\n".join(blocks[:count]) + left_out_notice(count)
        if len(candidate) > max_chars:
            break
        shown = count
    if shown == 0:
        # The first group alone is over the limit: cut it, and still name the
        # groups after it.
        notice = left_out_notice(1)
        cut = "\n[Cut at the output limit]"
        room = max_chars - len(header) - len(cut) - len(notice)
        if room <= 0:
            return (
                _truncate_tool_output(full_output, max_chars)[0],
                with_messages,
                True,
                original_chars,
            )
        return (
            header + blocks[0][:room] + cut + notice,
            with_messages,
            True,
            original_chars,
        )
    return (
        header + "\n\n".join(blocks[:shown]) + left_out_notice(shown),
        with_messages,
        True,
        original_chars,
    )


async def _handle_get_source_messages(
    ctx: ToolContext, tool_input: dict[str, Any]
) -> "str | ToolResult":
    """Handle get_source_messages tool."""
    raw_ids: Any = tool_input.get("observation_ids")
    requested = list(
        dict.fromkeys(
            _normalize_observation_id(raw_id)
            for raw_id in cast(list[Any], raw_ids if isinstance(raw_ids, list) else [])
            if isinstance(raw_id, str) and raw_id.strip()
        )
    )
    if not requested:
        return "ERROR: observation_ids must name at least one conclusion"

    async with tracked_db("tool.get_source_messages", read_only=True) as db:
        resolved = await crud.get_conclusion_source_messages(
            db,
            ctx.workspace_name,
            observer=ctx.observer,
            observed=ctx.observed,
            conclusion_ids=requested,
        )
        # The same sessions any message read may use, cut down to the ones these
        # conclusions came from: the query then names a few sessions however
        # many the allowlist holds.
        allowlist = _message_allowlist(ctx)
        if allowlist is not None:
            sessions = {name for r in resolved for name in r.session_names}
            allowlist = sorted(sessions.intersection(allowlist))
        messages = await get_observation_context(
            db,
            workspace_name=ctx.workspace_name,
            session_name=_message_session(ctx),
            message_ids=list(dict.fromkeys(m for r in resolved for m in r.message_ids)),
            observer=_message_observer(ctx),
            session_allowlist=allowlist,
        )
        _record_message_evidence(ctx, messages)
        found = {r.conclusion_id for r in resolved}
        content, with_messages, was_truncated, original_chars = _format_source_messages(
            resolved, [i for i in requested if i not in found], messages
        )

    return ToolResult(
        content=content,
        metadata={
            "results_count": len(messages),
            "conclusions_requested": len(requested),
            "conclusions_with_messages": with_messages,
            **_truncation_metadata(was_truncated, original_chars),
        },
    )


async def _handle_search_messages(
    ctx: ToolContext, tool_input: dict[str, Any]
) -> "str | ToolResult":
    """Handle search_messages tool."""
    from src.utils.types import ToolResult

    query = tool_input["query"]
    limit = _bounded_int(tool_input.get("limit"), 10, hi=20)
    # Pre-compute embedding outside DB session to avoid holding a connection
    # during the external API call (same pattern as _handle_search_memory).
    with embedding_call_purpose(
        EmbeddingCallPurpose.SEARCH_MESSAGES.value,
        workspace_name=ctx.workspace_name,
        run_id=ctx.run_id,
        parent_category=ctx.parent_category,
    ):
        query_embedding = await embedding_client.embed(query)
    snippets = await crud.search_messages(
        workspace_name=ctx.workspace_name,
        session_name=_message_session(ctx),
        query=query,
        limit=limit,
        context_window=2,
        embedding=query_embedding,
        observer=_message_observer(ctx),
        session_allowlist=_message_allowlist(ctx),
    )
    _record_snippet_evidence(ctx, snippets)
    search_meta: dict[str, Any] = {
        "top_k": limit,
        "used_embedding": True,
        "embedding_query_count": 1,
        "query_tokens": _estimate_tokens_safe(query),
        "results_count": len(snippets),
    }
    if not snippets:
        return ToolResult(
            content=f"No messages found for query '{query}'",
            metadata=search_meta,
        )
    formatted, was_truncated, original_chars = _format_message_snippets(
        snippets, f"for query '{query}'"
    )
    return ToolResult(
        content=formatted,
        metadata={**search_meta, **_truncation_metadata(was_truncated, original_chars)},
    )


async def _handle_grep_messages(
    ctx: ToolContext, tool_input: dict[str, Any]
) -> "str | ToolResult":
    """Handle grep_messages tool."""
    text = tool_input.get("text", "")
    if not text:
        return "ERROR: 'text' parameter is required"
    limit = _bounded_int(tool_input.get("limit"), 10, hi=30)
    context_window = _bounded_int(tool_input.get("context_window"), 2, lo=0, hi=2)

    snippets = await crud.grep_messages(
        workspace_name=ctx.workspace_name,
        session_name=_message_session(ctx),
        text=text,
        limit=limit,
        context_window=context_window,
        observer=_message_observer(ctx),
        session_allowlist=_message_allowlist(ctx),
    )
    _record_snippet_evidence(ctx, snippets)
    if not snippets:
        return f"No messages found containing '{text}'"

    # Format with pattern-based snippet extraction
    snippet_texts: list[str] = []
    total_matches = sum(len(matches) for matches, _ in snippets)
    for i, (matches, context) in enumerate(snippets, 1):
        lines: list[str] = []
        for msg in context:
            truncated = _extract_pattern_snippet(msg.content, text)
            lines.append(
                format_new_turn_with_timestamp(truncated, msg.created_at, msg.peer_name)
            )
        sess = context[0].session_name if context else "unknown"
        snippet_texts.append(
            f"--- Snippet {i} (session: {sess}, {len(matches)} match(es)) ---\n"
            + "\n".join(lines)
        )

    output = (
        f"Found {total_matches} messages containing '{text}' in {len(snippets)} conversation snippets:\n\n"
        + "\n\n".join(snippet_texts)
    )
    return _maybe_truncated_result(output)


def _parse_date(date_str: str | None, param_name: str) -> datetime | None | str:
    """Parse a date string, returning datetime, None, or error string."""
    if not date_str:
        return None
    try:
        return datetime.fromisoformat(date_str.replace("Z", "+00:00"))
    except ValueError:
        return f"ERROR: Invalid {param_name} format '{date_str}'. Use ISO format (e.g., '2024-01-15')"


async def _handle_get_messages_by_date_range(
    ctx: ToolContext, tool_input: dict[str, Any]
) -> "str | ToolResult":
    """Handle get_messages_by_date_range tool."""
    after_date_str = tool_input.get("after_date")
    before_date_str = tool_input.get("before_date")
    limit = _bounded_int(tool_input.get("limit"), 20, hi=20)
    order = tool_input.get("order", "desc")

    after_date = _parse_date(after_date_str, "after_date")
    if isinstance(after_date, str):
        return after_date  # Error message

    before_date = _parse_date(before_date_str, "before_date")
    if isinstance(before_date, str):
        return before_date  # Error message

    async with tracked_db("tool.get_messages_by_date_range", read_only=True) as db:
        messages = await crud.get_messages_by_date_range(
            db,
            workspace_name=ctx.workspace_name,
            session_name=_message_session(ctx),
            after_date=after_date,
            before_date=before_date,
            limit=limit,
            order=order,
            observer=_message_observer(ctx),
            session_allowlist=_message_allowlist(ctx),
        )
        _record_message_evidence(ctx, messages)
        msg_count = len(messages)
        messages_text = (
            "\n".join(
                [
                    format_new_turn_with_timestamp(
                        _truncate_message_content(m.content), m.created_at, m.peer_name
                    )
                    for m in messages
                ]
            )
            if messages
            else ""
        )

    date_range: list[str] = []
    if after_date_str:
        date_range.append(f"after {after_date_str}")
    if before_date_str:
        date_range.append(f"before {before_date_str}")

    if not msg_count:
        range_desc = " and ".join(date_range) if date_range else "specified range"
        return f"No messages found {range_desc}"

    range_desc = " and ".join(date_range) if date_range else "all time"
    order_desc = "oldest first" if order == "asc" else "newest first"

    output = (
        f"Found {msg_count} messages ({range_desc}, {order_desc}):\n\n{messages_text}"
    )
    return _maybe_truncated_result(output)


async def _handle_search_messages_temporal(
    ctx: ToolContext, tool_input: dict[str, Any]
) -> "str | ToolResult":
    """Handle search_messages_temporal tool."""
    query = tool_input.get("query", "")
    if not query:
        return "ERROR: 'query' parameter is required"

    after_date_str = tool_input.get("after_date")
    before_date_str = tool_input.get("before_date")
    limit = _bounded_int(tool_input.get("limit"), 10, hi=10)
    context_window = _bounded_int(tool_input.get("context_window"), 2, lo=0, hi=2)

    after_date = _parse_date(after_date_str, "after_date")
    if isinstance(after_date, str):
        return after_date

    before_date = _parse_date(before_date_str, "before_date")
    if isinstance(before_date, str):
        return before_date

    # Pre-compute embedding outside DB session to avoid holding a connection
    # during the external API call.
    with embedding_call_purpose(
        EmbeddingCallPurpose.SEARCH_MESSAGES.value,
        workspace_name=ctx.workspace_name,
        run_id=ctx.run_id,
        parent_category=ctx.parent_category,
    ):
        query_embedding = await embedding_client.embed(query)
    snippets = await crud.search_messages_temporal(
        workspace_name=ctx.workspace_name,
        session_name=_message_session(ctx),
        query=query,
        after_date=after_date,
        before_date=before_date,
        limit=limit,
        context_window=context_window,
        session_allowlist=_message_allowlist(ctx),
        embedding=query_embedding,
        observer=_message_observer(ctx),
    )
    _record_snippet_evidence(ctx, snippets)
    date_filter: list[str] = []
    if after_date_str:
        date_filter.append(f"after {after_date_str}")
    if before_date_str:
        date_filter.append(f"before {before_date_str}")
    filter_desc = f" ({' and '.join(date_filter)})" if date_filter else ""

    # Matches the search_messages metadata shape so analytics can filter
    # AgentToolCallCompletedEvent uniformly across all embedding-backed
    # search tools (search_memory / search_messages / search_messages_temporal).
    search_meta: dict[str, Any] = {
        "top_k": limit,
        "used_embedding": True,
        "embedding_query_count": 1,
        "query_tokens": _estimate_tokens_safe(query),
        "results_count": len(snippets),
    }

    if not snippets:
        return ToolResult(
            content=f"No messages found for query '{query}'{filter_desc}",
            metadata=search_meta,
        )

    formatted, was_truncated, original_chars = _format_message_snippets(
        snippets, f"for query '{query}'{filter_desc}"
    )
    return ToolResult(
        content=formatted,
        metadata={**search_meta, **_truncation_metadata(was_truncated, original_chars)},
    )


async def _handle_get_recent_observations(
    ctx: ToolContext, tool_input: dict[str, Any]
) -> str:
    """Handle get_recent_observations tool."""
    session_only = tool_input.get("session_only", False)
    async with tracked_db("tool.get_recent_observations", read_only=True) as db:
        documents = await crud.query_documents_recent(
            db=db,
            workspace_name=ctx.workspace_name,
            observer=ctx.observer,
            observed=ctx.observed,
            limit=_bounded_int(tool_input.get("limit"), 10, hi=100),
            session_name=ctx.session_name if session_only else None,
        )
        representation = Representation.from_documents(documents)
    total_count = representation.len()
    if total_count == 0:
        return "No recent observations found"
    scope = "this session" if session_only else "all sessions"
    repr_str = (
        representation.str_with_ids()
        if ctx.include_observation_ids
        else str(representation)
    )
    return f"Found {total_count} recent observations from {scope}:\n\n{repr_str}"


async def _handle_get_session_summaries(
    ctx: ToolContext, tool_input: dict[str, Any]
) -> "str | ToolResult":
    """Handle get_session_summaries tool."""
    # A session summary covers the whole conversation, so it cannot be cut down
    # to a session allowlist's view of a peer. Fail closed, as get_peer_card does.
    if ctx.session_allowlist is not None:
        return (
            "Session summaries are unavailable for session-scoped queries. "
            "Use search_memory instead."
        )
    limit = _bounded_int(tool_input.get("limit"), 5, hi=10)
    offset = _bounded_int(tool_input.get("offset"), 0, lo=0, hi=10_000)
    async with tracked_db("tool.get_session_summaries", read_only=True) as db:
        rows = await get_recent_peer_summaries(
            db,
            ctx.workspace_name,
            [ctx.observer, ctx.observed],
            limit=limit,
            offset=offset,
        )
    if not rows:
        if offset:
            return f"No session summaries found after the {offset} most recent sessions"
        return "No session summaries found"
    parts = [
        f"Summaries of sessions {offset + 1}-{offset + len(rows)}, most recent first:"
    ]
    for session_name, summary in rows:
        parts.append(
            f"\n## Session {session_name} (summarized {summary['created_at']})\n"
            + summary["content"]
        )
    return _maybe_truncated_result("\n".join(parts))


async def _handle_get_peer_card(ctx: ToolContext, tool_input: dict[str, Any]) -> str:
    """Handle get_peer_card tool."""
    _ = tool_input
    # A peer card lives in Peer.internal_metadata as a single cross-session
    # aggregate, so it carries no session attribution and cannot be filtered
    # to an allowlist. Fail closed rather than leak facts derived from
    # out-of-scope sessions, the same rule get_reasoning_chain follows.
    # No-op for agents that never set an allowlist (dreamer, pair dialectic).
    if ctx.session_allowlist is not None:
        return (
            "Peer cards are unavailable for session-scoped queries. "
            "Use search_memory instead."
        )
    async with tracked_db("tool.get_peer_card", read_only=True) as db:
        peer_card = await crud.get_peer_card(
            db,
            workspace_name=ctx.workspace_name,
            observer=ctx.observer,
            observed=ctx.observed,
        )
    if not peer_card:
        return f"No peer card available for {ctx.observed}"
    return f"Peer card for {ctx.observed}:\n" + "\n".join(
        f"- {fact}" for fact in peer_card
    )


async def _handle_delete_observations(
    ctx: ToolContext, tool_input: dict[str, Any]
) -> "str | ToolResult":
    """Handle delete_observations tool."""
    raw_observation_ids: Any = tool_input.get("observation_ids", [])
    if not isinstance(raw_observation_ids, list) or not all(
        isinstance(obs_id, str) for obs_id in cast(list[Any], raw_observation_ids)
    ):
        return "ERROR: observation_ids must be a list of observation ID strings"
    observation_ids = cast(list[str], raw_observation_ids)
    if not observation_ids:
        return "ERROR: observation_ids list is empty"

    async with ctx.db_lock, tracked_db("tool.delete_observations") as db:
        deleted = await crud.delete_documents(
            db,
            workspace_name=ctx.workspace_name,
            document_ids=observation_ids,
            observer=ctx.observer,
            observed=ctx.observed,
            history=ctx.history,
        )

    deleted_ids = {doc_id for doc_id, _ in deleted}
    for obs_id in observation_ids:
        if obs_id not in deleted_ids:
            logger.warning(
                "Failed to delete observation %s (not found, already deleted, or wrong scope)",
                obs_id,
            )

    deleted_count = len(deleted)
    if deleted_count > 0 and ctx.run_id and ctx.agent_type and ctx.parent_category:
        emit(
            AgentToolConclusionsDeletedEvent(
                run_id=ctx.run_id,
                iteration=get_current_iteration(),
                parent_category=ctx.parent_category,
                agent_type=ctx.agent_type,
                workspace_name=ctx.workspace_name,
                observer=ctx.observer,
                observed=ctx.observed,
                conclusion_count=deleted_count,
                levels=[level for _, level in deleted],
            )
        )

    # +5: surface deleted_count + levels for DreamSpecialistEvent rollups.
    from src.utils.types import ToolResult

    return ToolResult(
        content=f"Deleted {deleted_count} observations",
        metadata={
            "deleted_count": deleted_count,
            "levels": [level for _, level in deleted],
        },
    )


def _omission_notice(shown: int, total: int) -> str:
    """Notice appended when whole-snippet truncation drops some snippets."""
    omitted = total - shown
    if omitted <= 0:
        return ""
    return (
        f"\n\n[{shown} of {total} snippets shown"
        f" - {omitted} omitted to fit output budget]"
    )


def _format_message_snippets(
    snippets: list[tuple[list[models.Message], list[models.Message]]], desc: str
) -> tuple[str, bool, int]:
    """Format message snippets for output.

    Truncates at whole-snippet boundaries rather than mid-snippet: when the
    assembled output exceeds ``MAX_TOOL_OUTPUT_CHARS``, trailing snippets are
    dropped and a ``[N of M snippets shown]`` notice is appended, so the model
    sees that content was omitted and can narrow its query instead of
    re-issuing a broad one that returns a byte-identical truncated payload.

    Returns ``(text, was_truncated, original_chars_before_truncation)`` so
    callers can thread the truncation signal into their ``ToolResult.metadata``
    for ``AgentToolCallCompletedEvent``.
    """
    snippet_texts: list[str] = []
    total_matches = sum(len(matches) for matches, _ in snippets)
    for i, (matches, context) in enumerate(snippets, 1):
        lines: list[str] = []
        for msg in context:
            truncated = _truncate_message_content(msg.content)
            lines.append(
                format_new_turn_with_timestamp(truncated, msg.created_at, msg.peer_name)
            )
        sess = context[0].session_name if context else "unknown"
        snippet_texts.append(
            f"--- Snippet {i} (session: {sess}, {len(matches)} match(es)) ---\n"
            + "\n".join(lines)
        )

    header = (
        f"Found {total_matches} matching messages in {len(snippets)} conversation snippets {desc}.\n"
        + "These are raw messages with no observation ID - do not cite them in "
        + "source_ids; use their text in premises/sources instead:\n\n"
    )
    full_output = header + "\n\n".join(snippet_texts)
    original_chars = len(full_output)
    max_chars = settings.LLM.MAX_TOOL_OUTPUT_CHARS
    if original_chars <= max_chars:
        return full_output, False, original_chars

    # Whole-snippet truncation. For each retained prefix, compute the actual
    # omission notice length (not a fixed reserve) so a snippet is never
    # rejected for a notice that is actually shorter than the reservation.
    shown_texts: list[str] = []
    for text in snippet_texts:
        candidate = header + "\n\n".join([*shown_texts, text])
        remaining = len(snippet_texts) - len(shown_texts) - 1
        notice = _omission_notice(len(shown_texts) + 1, len(snippet_texts))
        if len(candidate) + (len(notice) if remaining else 0) <= max_chars:
            shown_texts.append(text)
        else:
            break

    if not shown_texts:
        # Even the first snippet exceeds the budget on its own (the ~10k-char
        # single-snippet case). Fall back to head-truncation of the whole
        # output so the model still gets a leading portion plus a notice.
        return _truncate_tool_output(full_output, max_chars)[0], True, original_chars

    content = header + "\n\n".join(shown_texts)
    omitted = len(snippet_texts) - len(shown_texts)
    if omitted:
        content += _omission_notice(len(shown_texts), len(snippet_texts))
    return content, True, original_chars


async def _handle_get_reasoning_chain(
    ctx: ToolContext, tool_input: dict[str, Any]
) -> str:
    """Handle get_reasoning_chain tool."""
    # Reasoning chains traverse provenance across sessions by design, so a
    # session allowlist cannot be enforced on the traversal without exposing
    # out-of-scope premises/conclusions. Fail closed rather than leak.
    if ctx.session_allowlist is not None:
        return (
            "Reasoning-chain traversal is unavailable for session-scoped "
            "queries. Use search_memory and message tools instead."
        )
    observation_id = tool_input.get("observation_id")
    if not observation_id:
        return "ERROR: 'observation_id' is required"
    observation_id = _normalize_observation_id(observation_id)

    direction = tool_input.get("direction", "both")
    if direction not in ("premises", "conclusions", "both"):
        return f"ERROR: Invalid direction '{direction}'. Must be 'premises', 'conclusions', or 'both'"

    # Get the observation itself
    # IDs can come from the caller's query, not just scoped search results.
    # Confine every hop of a named scope's chain to its collection.
    fetch_chain_documents = (
        partial(
            crud.fetch_documents_by_ids, observer=ctx.observer, observed=ctx.observed
        )
        if is_scope_peer_name(ctx.observer)
        else crud.get_documents_by_ids
    )
    async with tracked_db("tool.get_reasoning_chain", read_only=True) as db:
        docs = await fetch_chain_documents(
            db, ctx.workspace_name, document_ids=[observation_id]
        )
        if not docs or not docs[0]:
            return f"ERROR: Observation '{observation_id}' not found"

        doc: Document = docs[0]
        _record_conclusion_evidence(ctx, [doc])

        output_parts: list[str] = []

        # Format the main observation
        level = doc.level or "explicit"
        output_parts.append(f"**Observation [id:{doc.id}] ({level}):**\n{doc.content}")

        # Get premises/sources if requested
        if direction in ("premises", "both"):
            if level == "deductive" and doc.source_ids:
                premises = await fetch_chain_documents(
                    db, ctx.workspace_name, document_ids=doc.source_ids
                )
                _record_conclusion_evidence(ctx, premises)
                if premises:
                    premise_lines: list[Any] = []
                    for p in premises:
                        p_level = p.level or "explicit"
                        premise_lines.append(f" - [id:{p.id}] ({p_level}): {p.content}")
                    output_parts.append(
                        f"\n**Premises ({len(premises)}):**\n"
                        + "\n".join(premise_lines)
                    )
                else:
                    output_parts.append(
                        f"\n**Premises:** Referenced {len(doc.source_ids)} premise IDs but none found in database"
                    )
            elif level == "inductive" and doc.source_ids:
                sources = await fetch_chain_documents(
                    db, ctx.workspace_name, document_ids=doc.source_ids
                )
                _record_conclusion_evidence(ctx, sources)
                if sources:
                    source_lines: list[Any] = []
                    for s in sources:
                        s_level = s.level or "explicit"
                        source_lines.append(f" - [id:{s.id}] ({s_level}): {s.content}")
                    output_parts.append(
                        f"\n**Sources ({len(sources)}):**\n" + "\n".join(source_lines)
                    )
                else:
                    output_parts.append(
                        f"\n**Sources:** Referenced {len(doc.source_ids)} source IDs but none found in database"
                    )
            elif level == "explicit":
                output_parts.append(
                    "\n**Premises/Sources:** N/A (explicit observations have no premises)"
                )
            else:
                output_parts.append("\n**Premises/Sources:** None recorded")

        # Get conclusions if requested
        if direction in ("conclusions", "both"):
            stmt = crud.get_child_observations(
                ctx.workspace_name,
                observation_id,
                observer=ctx.observer,
                observed=ctx.observed,
            )
            result = await db.execute(stmt)
            children = result.scalars().all()
            _record_conclusion_evidence(ctx, children)
            if children:
                child_lines: list[Any] = []
                for c in children:
                    c_level = c.level or "explicit"
                    child_lines.append(f" - [id:{c.id}] ({c_level}): {c.content}")
                output_parts.append(
                    f"\n**Derived Conclusions ({len(children)}):**\n"
                    + "\n".join(child_lines)
                )
            else:
                output_parts.append("\n**Derived Conclusions:** None found")

    return "\n".join(output_parts)


# Tool handler dispatch table
_TOOL_HANDLERS: dict[str, Callable[[ToolContext, dict[str, Any]], Any]] = {
    "create_observations_deductive": _handle_create_observations_deductive,
    "create_observations_inductive": _handle_create_observations_inductive,
    "update_peer_card": _handle_update_peer_card,
    "edit_peer_card": _handle_edit_peer_card,
    "search_memory": _handle_search_memory,
    "get_observation_context": _handle_get_observation_context,
    "get_source_messages": _handle_get_source_messages,
    "search_messages": _handle_search_messages,
    "grep_messages": _handle_grep_messages,
    "get_messages_by_date_range": _handle_get_messages_by_date_range,
    "search_messages_temporal": _handle_search_messages_temporal,
    "get_recent_observations": _handle_get_recent_observations,
    "get_session_summaries": _handle_get_session_summaries,
    "delete_observations": _handle_delete_observations,
    "get_reasoning_chain": _handle_get_reasoning_chain,
}


def get_tool_handler(
    tool_name: str,
) -> Callable[[ToolContext, dict[str, Any]], Any] | None:
    """Default handler lookup, for `handler_resolver`s that wrap it."""
    return _TOOL_HANDLERS.get(tool_name)


async def create_tool_executor(
    workspace_name: str,
    observer: str,
    observed: str,
    session_name: str | None = None,
    current_messages: list[models.Message] | None = None,
    include_observation_ids: bool = False,
    configuration: ResolvedConfiguration | None = None,
    run_id: str | None = None,
    agent_type: str | None = None,
    parent_category: str | None = None,
    session_allowlist: list[str] | None = None,
    handler_resolver: Callable[[str], Any] | None = None,
    evidence: EvidenceAccumulator | None = None,
    history: DreamHistoryTarget | None = None,
    message_session_allowlist: list[str] | None = None,
    peer_card_guard: PeerCardGuard | None = None,
    rebuilding_peer_card: bool = False,
) -> ToolExecutor:
    """
    Create a unified tool executor function for all agent operations.

    This factory function captures the agent's context and returns an async callable
    that can execute any tool from AGENT_TOOLS or DIALECTIC_AGENT_TOOLS.

    Each tool handler manages its own short-lived DB sessions via tracked_db(),
    so no long-lived database session is needed.

    Args:
        workspace_name: Workspace identifier
        observer: The peer making observations/queries
        observed: The peer being observed/queried about
        session_name: Session identifier (optional for global queries)
        current_messages: List of current messages being processed (optional, for deriver)
        include_observation_ids: If True, include observation IDs in output (for dreamer agent)
        configuration: Resolved configuration for checking feature flags (optional)
        run_id: Optional run ID for telemetry correlation
        agent_type: Optional agent type for telemetry (dialectic, deriver, dreamer)
        parent_category: Optional parent category for CloudEvents
        session_allowlist: Optional list of session names message tools are
            restricted to (None means no restriction)
        handler_resolver: Optional callback that replaces the default
            handler-table lookup for resolving tool names to handlers.
            Returning None takes the "Unknown tool" path.
        evidence: Optional accumulator that read handlers record the
            conclusions and messages they load into. None means evidence was
            not requested and nothing is collected.
        history: Dream run that write handlers record their changes to, for
            Representation History. None records nothing.
        message_session_allowlist: When set, message tools read only these
            sessions, without the observer-membership check (a scope peer
            keeps it); conclusion tools are unaffected, and `session_name`
            still stamps the conclusions the agent creates
        peer_card_guard: What the dream saw of the peer card when it started.
            Card writes are refused once it no longer holds
        rebuilding_peer_card: A rewrite of the card keeps the entries the user set,
            the only ones the agent was shown

    Returns:
        An async callable that executes tools with the captured context
    """
    # Get shared lock from registry to prevent race conditions when multiple
    # tool executors operate on the same workspace/observer/observed concurrently
    shared_lock = await get_observation_lock(workspace_name, observer, observed)

    ctx = ToolContext(
        workspace_name=workspace_name,
        observer=observer,
        observed=observed,
        session_name=session_name,
        current_messages=current_messages,
        include_observation_ids=include_observation_ids,
        db_lock=shared_lock,
        configuration=configuration,
        session_allowlist=session_allowlist,
        run_id=run_id,
        agent_type=agent_type,
        parent_category=parent_category,
        evidence=evidence,
        history=history,
        message_session_allowlist=message_session_allowlist,
        peer_card_guard=peer_card_guard,
        rebuilding_peer_card=rebuilding_peer_card,
    )

    async def execute_tool(tool_name: str, tool_input: dict[str, Any]) -> str:
        """
        Execute a tool and return result for LLM.

        Args:
            tool_name: Name of the tool to execute
            tool_input: Tool input arguments

        Returns:
            String result describing what was done
        """
        import time

        from src.utils.types import (
            ToolResult,
            get_current_iteration,
            get_current_provider_tool_call_id,
            get_current_tool_call_seq,
            set_last_tool_error,
            set_last_tool_metadata,
        )

        # Log nondisclosive call shape only. Raw `tool_input` can carry user
        # content (search queries, peer-card text, etc.); the param keys are
        # enough to reconstruct the call shape from telemetry without leaking
        # content to log sinks.
        logger.info("[tool call] %s keys=%s", tool_name, sorted(tool_input.keys()))

        start = time.perf_counter()
        # Defaults populated even on early returns / error paths so the
        # AgentToolCallCompletedEvent emission below can fire consistently.
        result_str: str = ""
        metadata: dict[str, Any] = {}
        is_error: bool = False

        try:
            handler = (handler_resolver or _TOOL_HANDLERS.get)(tool_name)
            if handler:
                handler_result = await handler(ctx, tool_input)
                # Handlers return either a plain str (existing contract) or a
                # ToolResult(content, metadata) carrying structured fields for
                # telemetry and specialist rollups.
                if isinstance(handler_result, ToolResult):
                    result_str = handler_result.content
                    metadata = handler_result.metadata
                else:
                    result_str = handler_result
                # Handlers report recoverable failures to the model as
                # "ERROR: ..." strings rather than raising.
                is_error = result_str.startswith("ERROR:")
                # Log shape, not contents — `result_str` can carry retrieved
                # observations, message snippets, peer-card text, etc. The
                # AgentToolCallCompletedEvent telemetry captures the
                # structured metadata for analytics.
                logger.info(
                    "[tool result] %s len=%d metadata_keys=%s",
                    tool_name,
                    len(result_str),
                    sorted(metadata.keys()),
                )
            else:
                result_str = f"Unknown tool: {tool_name}"
                is_error = True
                logger.warning(result_str)

        except asyncio.CancelledError:
            # Cancellation (client disconnect, server shutdown) — populate
            # telemetry fields so the finally-block emit records an accurate
            # event, then re-raise so cancellation propagates to the caller.
            # CancelledError extends BaseException, so the broader except
            # clauses below do not catch it.
            result_str = f"Tool {tool_name} cancelled"
            is_error = True
            raise
        except ValueError as e:
            # Recoverable errors (bad input, validation failures) - return to LLM
            result_str = (
                f"Tool {tool_name} failed with invalid input: {_describe_tool_error(e)}"
            )
            is_error = True
            logger.warning(result_str)
        except KeyError as e:
            # Missing required parameters - return to LLM
            result_str = f"Tool {tool_name} missing required parameter: {e}"
            is_error = True
            logger.warning(result_str)
        except Exception as e:
            # Unexpected errors - log with full traceback but still return to LLM
            # We don't re-raise because the LLM should be able to continue with other tools
            result_str = (
                f"Tool {tool_name} failed unexpectedly: {_describe_tool_error(e)}"
            )
            is_error = True
            logger.error(result_str, exc_info=True)
            # No explicit rollback needed — each handler uses tracked_db() which
            # handles rollback in its finally block
        finally:
            # Emit in finally so CancelledError (and any other BaseException)
            # still produces an AgentToolCallCompletedEvent before propagating.
            duration_ms = (time.perf_counter() - start) * 1000

            # Publish ToolResult.metadata for tool_loop to stash on all_tool_calls.
            # Reset to {} (rather than leaving stale metadata) so a non-ToolResult
            # handler doesn't appear to have leaked metadata from a prior call.
            set_last_tool_metadata(metadata)
            set_last_tool_error(is_error)

            _emit_agent_tool_call_completed(
                ctx=ctx,
                tool_name=tool_name,
                duration_ms=duration_ms,
                result_str=result_str,
                metadata=metadata,
                is_error=is_error,
                iteration=get_current_iteration(),
                tool_call_seq=get_current_tool_call_seq(),
                provider_tool_call_id=get_current_provider_tool_call_id(),
            )
            _dispatch_captured_tool_call(
                ctx=ctx,
                tool_name=tool_name,
                tool_input=tool_input,
                duration_ms=duration_ms,
                result_str=result_str,
                is_error=is_error,
                iteration=get_current_iteration(),
                tool_call_seq=get_current_tool_call_seq(),
                provider_tool_call_id=get_current_provider_tool_call_id(),
            )

        return result_str

    # Dialectic tools only read, so a dialectic response's calls can overlap.
    # The dreamer's executor records each call in its dream history, so its
    # calls stay in order.
    return ToolExecutor(
        execute_tool,
        read_only_tools=READ_ONLY_TOOLS
        if parent_category == "dialectic"
        else frozenset(),
    )


def _dispatch_captured_tool_call(
    *,
    ctx: "ToolContext",
    tool_name: str,
    tool_input: dict[str, Any],
    duration_ms: float,
    result_str: str,
    is_error: bool,
    iteration: int,
    tool_call_seq: int,
    provider_tool_call_id: str | None,
) -> None:
    """Report an executed tool call to span-tree exporters. Best-effort."""
    if not (ctx.run_id and ctx.agent_type):
        return
    try:
        from src.llm.capture import (
            CapturedToolCall,
            dispatch_captured_tool_call,
            has_span_tree_exporters,
        )

        if not has_span_tree_exporters():
            return
        dispatch_captured_tool_call(
            CapturedToolCall(
                run_id=ctx.run_id,
                agent_type=ctx.agent_type,
                workspace_name=ctx.workspace_name,
                iteration=iteration,
                tool_call_seq=tool_call_seq,
                tool_call_id=provider_tool_call_id,
                name=tool_name,
                input=tool_input,
                output=result_str,
                is_error=is_error,
                duration_ms=duration_ms,
            )
        )
    except Exception:  # pragma: no cover - telemetry must not raise
        logger.debug("Failed to dispatch captured tool call", exc_info=True)


def _emit_agent_tool_call_completed(
    *,
    ctx: "ToolContext",
    tool_name: str,
    duration_ms: float,
    result_str: str,
    metadata: dict[str, Any],
    is_error: bool,
    iteration: int,
    tool_call_seq: int,
    provider_tool_call_id: str | None,
) -> None:
    """Build and emit AgentToolCallCompletedEvent. Best-effort; swallows errors.

    Skipped when the executor was constructed without agent identifiers
    (run_id / agent_type / parent_category) — telemetry attribution requires
    all three.
    """
    if not (ctx.run_id and ctx.agent_type and ctx.parent_category):
        return
    try:
        from src.telemetry.events import AgentToolCallCompletedEvent, emit

        emit(
            AgentToolCallCompletedEvent(
                run_id=ctx.run_id,
                iteration=iteration,
                tool_call_seq=tool_call_seq,
                provider_tool_call_id=provider_tool_call_id,
                parent_category=ctx.parent_category,
                agent_type=ctx.agent_type,
                workspace_name=ctx.workspace_name,
                tool_name=tool_name,
                duration_ms=duration_ms,
                is_error=is_error,
                result_chars=len(result_str),
                result_chars_before_truncation=metadata.get(
                    "result_chars_before_truncation"
                ),
                result_tokens_estimate=_estimate_tokens(result_str),
                was_truncated=bool(metadata.get("was_truncated", False)),
                query_tokens=metadata.get("query_tokens"),
                top_k=metadata.get("top_k"),
                results_count=metadata.get("results_count"),
                used_embedding=metadata.get("used_embedding"),
                embedding_query_count=int(metadata.get("embedding_query_count") or 0),
            )
        )
    except Exception:  # pragma: no cover - telemetry must not raise
        logger.debug("Failed to emit AgentToolCallCompletedEvent", exc_info=True)


def _estimate_tokens(text: str) -> int:
    """Tiktoken-based size proxy for tool result strings. Best-effort."""
    if not text:
        return 0
    try:
        import tiktoken

        # Use cl100k_base as a stable default — matches the embedding-client
        # fallback. Exact accuracy isn't required; this is a size proxy.
        encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text, disallowed_special=()))
    except Exception:
        # Fall back to a rough char→token ratio so the field is always populated.
        return max(1, len(text) // 4)


def _estimate_tokens_safe(text: str | None) -> int | None:
    """Wrapper around `_estimate_tokens` that returns None on falsy input.

    Used by search-handler metadata where we want `query_tokens=None`
    when the query is empty rather than 0 (which could be confused with a
    real measurement).
    """
    if not text:
        return None
    return _estimate_tokens(text)


# ---------------------------------------------------------------------------
# Workspace-level tool handlers (workspace chat)
#
# The workspace agent is not bound to an (observer, observed) pair. Handlers
# that need a pair take it from tool_input (the agent routes first, then
# supplies the pair); the rest are workspace-scoped reads. Message-search
# fallthrough handlers run with observer="" and normalize it to None at the
# crud boundary (`ctx.observer or None`) -- None means "no perspective
# scoping", which is correct for a workspace-level read. The empty string
# must never reach resolve_session_scope: it would be looked up as a real
# peer with no session memberships and deny all results.
# ---------------------------------------------------------------------------


# Peers one workspace search_memory call may fan out over. Each peer is a
# separate collection and vector-store namespace, so width costs a query per
# peer; beyond this the agent should narrow its routing instead.
_WORKSPACE_SEARCH_FANOUT_LIMIT = 5

# Floor for the per-peer slice of a fanned-out top_k, so a wide search still
# returns something usable per peer.
_WORKSPACE_SEARCH_MIN_TOP_K = 5


def _workspace_search_pairs(
    tool_input: dict[str, Any],
) -> "list[tuple[str, str]] | str":
    """Resolve the (observer, observed) pairs one search call covers.

    `observed` names one or more peers; a bare string is accepted alongside the
    documented list. `observer` is optional and defaults per pair to the
    observed peer itself, which is the global representation the workspace
    agent wants nearly every time. Returns an error string for the model when
    the arguments don't name anything searchable.
    """
    raw_observed = tool_input.get("observed")
    if isinstance(raw_observed, str):
        raw_observed = [raw_observed]
    if not isinstance(raw_observed, list):
        return (
            "ERROR: 'observed' is required and takes a list of peer names, "
            "one entry per peer you want searched."
        )

    observed_peers: list[str] = []
    for entry in cast("list[Any]", raw_observed):
        if isinstance(entry, str) and entry and entry not in observed_peers:
            observed_peers.append(entry)
    if not observed_peers:
        return "ERROR: 'observed' must name at least one peer"
    if len(observed_peers) > _WORKSPACE_SEARCH_FANOUT_LIMIT:
        return (
            f"ERROR: at most {_WORKSPACE_SEARCH_FANOUT_LIMIT} peers per search. "
            "Search the most relevant ones first, then search again."
        )

    observer = tool_input.get("observer")
    if not isinstance(observer, str) or not observer:
        return [(peer, peer) for peer in observed_peers]
    return [(observer, peer) for peer in observed_peers]


async def _handle_search_memory_workspace(
    ctx: ToolContext, tool_input: dict[str, Any]
) -> "str | ToolResult":
    """Pair-scoped observation search over one or more peers named in the call.

    Searches run concurrently, one per pair, and `top_k` is the budget across
    all of them so a wide search costs the reader no more context than a narrow
    one.
    """
    pairs = _workspace_search_pairs(tool_input)
    if isinstance(pairs, str):
        return pairs

    top_k = _bounded_int(tool_input.get("top_k"), 20, hi=40)
    per_pair_input = {
        **tool_input,
        "top_k": max(_WORKSPACE_SEARCH_MIN_TOP_K, top_k // len(pairs)),
    }
    results = await asyncio.gather(
        *(
            _handle_search_memory(
                replace(ctx, observer=observer, observed=observed), per_pair_input
            )
            for observer, observed in pairs
        )
    )

    # Attribute the pair in the output — the workspace agent may query
    # several pairs in one turn and must not conflate their results.
    sections: list[str] = []
    metadata: dict[str, Any] = {}
    failures: list[str] = []
    for (observer, observed), result in zip(pairs, results, strict=True):
        content = result.content if isinstance(result, ToolResult) else result
        sections.append(f"[{observer}->{observed}]\n{content}")
        if content.startswith("ERROR:"):
            failures.append(content)
        if isinstance(result, ToolResult):
            metadata = _merge_search_metadata(metadata, result.metadata)

    # A per-pair failure is invisible once it is nested under a pair heading,
    # and the caller only reads the leading "ERROR:". Surface the whole call as
    # failed when no pair succeeded, so a search that read nothing cannot pass
    # for recall; a partial failure still returns what the other pairs found.
    if len(failures) == len(pairs):
        return failures[0]
    return ToolResult(content="\n\n".join(sections), metadata=metadata)


def _merge_search_metadata(
    into: dict[str, Any], addition: dict[str, Any]
) -> dict[str, Any]:
    """Roll several per-pair search metadata dicts into one call's worth.

    Counts sum across the pairs searched; anything else keeps the first pair's
    value, which is the same for every pair of a single call.
    """
    merged = {**addition, **into}
    for key in ("results_count", "embedding_query_count"):
        left, right = into.get(key), addition.get(key)
        if isinstance(left, int) and isinstance(right, int):
            merged[key] = left + right
    return merged


async def _handle_get_peer_card_by_name(
    ctx: ToolContext, tool_input: dict[str, Any]
) -> str:
    """get_peer_card with the pair taken from tool arguments."""
    observer = tool_input.get("observer", "")
    observed = tool_input.get("observed", "")
    if not observer or not observed:
        return "ERROR: 'observer' and 'observed' are required parameters"
    pair_ctx = replace(ctx, observer=observer, observed=observed)
    try:
        return await _handle_get_peer_card(pair_ctx, tool_input)
    except ResourceNotFoundException:
        # The workspace agent names peers from its own routing, so guessing a
        # peer that doesn't exist is an expected turn, not a fault. Answer the
        # model instead of letting the executor log it as an unexpected error.
        return f"No peer named '{observer}' exists in this workspace"


# Peer-card facts listed per peer when cards are supplied.
_STATS_CARD_FACTS = 8


def _last_active(at: datetime | None) -> str:
    return f" (last active {at:%Y-%m-%d})" if at else ""


def format_workspace_overview(
    peers: "Sequence[crud.ActivePeer | crud.RecentActivity]",
    cards: dict[str, list[str]] | None = None,
    sessions: "Sequence[crud.RecentActivity] | None" = None,
    session_count: int | None = None,
) -> str:
    """Render the most recently active peers (and, under a scope, sessions).

    Used by WorkspaceDialecticAgent's routing prefetch; ``cards`` nests each
    peer's known biographical facts under it. Counts are left out on purpose:
    the agent routes on peer names, and counting messages under a large
    session allowlist is what made the prefetch slow.
    """
    lines: list[str] = []
    if peers:
        lines.append(f"Most recently active peers (top {len(peers)}):")
        for peer in peers:
            lines.append(f"- {peer.name}{_last_active(peer.last_message_at)}")
            for fact in (cards or {}).get(peer.name, [])[:_STATS_CARD_FACTS]:
                lines.append(f"    - {fact}")
    if sessions:
        if lines:
            lines.append("")
        shown = (
            f"{len(sessions)} most recently active of {session_count}"
            if session_count is not None and session_count > len(sessions)
            else f"{len(sessions)}"
        )
        lines.append(f"Sessions in scope ({shown}):")
        for session in sessions:
            lines.append(f"- {session.name}{_last_active(session.last_message_at)}")
    return "\n".join(lines)


# Dispatch table consulted before _TOOL_HANDLERS by the workspace executor.
_WORKSPACE_TOOL_HANDLERS: dict[str, Callable[[ToolContext, dict[str, Any]], Any]] = {
    "search_memory": _handle_search_memory_workspace,
    "get_peer_card": _handle_get_peer_card_by_name,
    "get_reasoning_chain": _handle_get_reasoning_chain,  # already workspace-scoped
}

# Standard handlers that are safe with an empty observer/observed sentinel
# (they only read messages, treating observer="" as unscoped visibility).
_WORKSPACE_SAFE_FALLTHROUGH_TOOLS: frozenset[str] = frozenset(
    {
        "get_observation_context",
        "search_messages",
        "grep_messages",
        "get_messages_by_date_range",
        "search_messages_temporal",
    }
)


def _workspace_handler_resolver(tool_name: str) -> Any:
    handler = _WORKSPACE_TOOL_HANDLERS.get(tool_name)
    if handler is not None:
        return handler
    if tool_name in _WORKSPACE_SAFE_FALLTHROUGH_TOOLS:
        return _TOOL_HANDLERS.get(tool_name)
    return None


async def create_workspace_tool_executor(
    workspace_name: str,
    session_name: str | None = None,
    session_allowlist: list[str] | None = None,
    run_id: str | None = None,
    agent_type: str | None = None,
    parent_category: str | None = None,
    evidence: EvidenceAccumulator | None = None,
) -> ToolExecutor:
    """Tool executor for workspace-level operations (no bound peer pair).

    Reuses create_tool_executor's telemetry/error plumbing via the
    handler_resolver seam. observer/observed are empty-string sentinels only
    ever seen by handlers in _WORKSPACE_SAFE_FALLTHROUGH_TOOLS, which
    normalize them to None before hitting crud (None means "no perspective
    scoping"; an empty string would read as a real peer with no sessions and
    deny everything).
    """
    return await create_tool_executor(
        workspace_name=workspace_name,
        observer="",
        observed="",
        session_name=session_name,
        session_allowlist=session_allowlist,
        include_observation_ids=True,
        run_id=run_id,
        agent_type=agent_type,
        parent_category=parent_category,
        handler_resolver=_workspace_handler_resolver,
        evidence=evidence,
    )
