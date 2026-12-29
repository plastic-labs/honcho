"""
Honcho Python SDK

A Python client library for the Honcho conversational memory platform.
Provides tools for managing peers, sessions, and conversation context
across multi-party interactions.

Usage:
    from honcho import Honcho

    # Initialize client
    client = Honcho(api_key="your-api-key")

    # Create peers
    alice = client.peer("alice")
    bob = client.peer("bob")

    # Create a session
    session = client.session("conversation-1")

    # Add peers to session
    session.add_peers([alice, bob])

    # Add messages
    session.add_messages([
        alice.message("Hello, Bob!"),
        bob.message("Hi Alice, how are you?")
    ])

    # Query conversation context
    response = alice.chat("What did Bob say to me?", session=session)

    # Async operations via .aio accessor
    peer = await client.aio.peer("user-123")
    await peer.aio.chat("query", session=session)
    async for p in client.aio.peers():
        print(p.id)
"""

from .aio import (
    ConclusionsViewAio,
    HonchoAio,
    PeerAio,
    ScopeAio,
    SessionAio,
    WorkspaceConclusionsAio,
)
from .api_types import (
    DeletionPreview,
    DreamConclusionRef,
    DreamCreatedConclusion,
    DreamPeerCardChange,
    DreamRemovedConclusion,
    DreamRunDetailResponse,
    DreamRunResponse,
    Evidence,
    EvidenceMessageRef,
    EvidenceObservation,
    EvidenceToolCall,
    IngestAccount,
    IngestContainer,
    IngestDecision,
    IngestDeriveResponse,
    IngestHoldResult,
    IngestLinkResponse,
    IngestParticipant,
    IngestPeer,
    IngestRecord,
    IngestRecordCounts,
    IngestRecordDelete,
    IngestRecordResult,
    IngestResetResponse,
    IngestResponse,
    IngestSession,
    IngestStatusResponse,
    IngestSuggestion,
    IngestSuggestionAccepted,
    IngestSuggestionSession,
    IngestSuggestionUndone,
    IngestSourceDryRun,
    IngestSyncSource,
    IngestSyncState,
    IngestUnlinkResponse,
    MessageCreateParams,
    OutlinePeer,
    OutlineScope,
    OutlineSession,
    OutlineTotals,
    ScopeBackfillJob,
    ScopeResponse,
    ScopeStatusResponse,
    WorkspaceOutline,
    WriteReceipt,
    WriteReceiptEntry,
)
from .base import PeerBase, ScopeBase, SessionBase
from .bot_records import BotRecords, filter_bot_records
from .client import Honcho
from .conclusions import Conclusion, ConclusionsView, WorkspaceConclusions
from .http.client import __version__ as __version__
from .http.exceptions import (
    APIError,
    AuthenticationError,
    BadRequestError,
    ConflictError,
    ConnectionError,
    DeletionPerformedError,
    HonchoError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
    ServerError,
    TimeoutError,
    UnprocessableEntityError,
)
from .message import Message
from .pagination import AsyncPage, SyncPage
from .peer import Peer
from .scope import Scope
from .session import Session
from .session_context import SessionContext, SessionSummaries, Summary
from .types import (
    AsyncDialecticStreamResponse,
    ChatResponse,
    DialecticStreamResponse,
)

# Deprecated aliases. "Scope" now means a named set of sessions (see `Scope`),
# which these are not — they are views over one observer/observed pair. Kept for
# one more minor version.
ConclusionScope = ConclusionsView
ConclusionScopeAio = ConclusionsViewAio


__author__ = "Plastic Labs"
__email__ = "support@honcho.dev"

__all__ = [
    # Client
    "Honcho",
    # Domain classes
    "Conclusion",
    "ConclusionsView",
    "WorkspaceConclusions",
    "IngestContainer",
    "IngestParticipant",
    "IngestRecord",
    "IngestRecordDelete",
    "BotRecords",
    "filter_bot_records",
    "Message",
    "MessageCreateParams",
    "Peer",
    "Scope",
    "Session",
    # Aio views (for type hints)
    "ConclusionsViewAio",
    "WorkspaceConclusionsAio",
    "HonchoAio",
    "PeerAio",
    "ScopeAio",
    "SessionAio",
    # Base classes
    "PeerBase",
    "ScopeBase",
    "SessionBase",
    # Response types
    "DreamConclusionRef",
    "WriteReceipt",
    "WriteReceiptEntry",
    "DreamCreatedConclusion",
    "DreamPeerCardChange",
    "DreamRemovedConclusion",
    "DreamRunDetailResponse",
    "DreamRunResponse",
    "IngestAccount",
    "IngestDecision",
    "IngestDeriveResponse",
    "IngestHoldResult",
    "IngestLinkResponse",
    "IngestSuggestion",
    "IngestSuggestionAccepted",
    "IngestSuggestionUndone",
    "IngestSuggestionSession",
    "IngestPeer",
    "IngestRecordCounts",
    "IngestSourceDryRun",
    "IngestSyncSource",
    "IngestSyncState",
    "IngestRecordResult",
    "IngestResetResponse",
    "IngestResponse",
    "IngestSession",
    "IngestStatusResponse",
    "IngestUnlinkResponse",
    "OutlinePeer",
    "OutlineScope",
    "OutlineSession",
    "OutlineTotals",
    "ScopeBackfillJob",
    "ScopeResponse",
    "ScopeStatusResponse",
    "SessionContext",
    "SessionSummaries",
    "Summary",
    "DeletionPreview",
    "WorkspaceOutline",
    # Deprecated aliases
    "ConclusionScope",
    "ConclusionScopeAio",
    # Pagination
    "AsyncPage",
    "SyncPage",
    # Streaming
    "AsyncDialecticStreamResponse",
    "ChatResponse",
    "DialecticStreamResponse",
    "Evidence",
    "EvidenceMessageRef",
    "EvidenceObservation",
    "EvidenceToolCall",
    # Exceptions
    "APIError",
    "AuthenticationError",
    "BadRequestError",
    "ConflictError",
    "ConnectionError",
    "DeletionPerformedError",
    "HonchoError",
    "NotFoundError",
    "PermissionDeniedError",
    "RateLimitError",
    "ServerError",
    "TimeoutError",
    "UnprocessableEntityError",
]
