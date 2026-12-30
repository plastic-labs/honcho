# pyright: reportPrivateUsage=false
"""Async view classes for Honcho SDK.

This module provides async accessor classes that wrap the main SDK classes
and provide async versions of all operations. Access via the `.aio` property
on Honcho, Peer, Session, and ConclusionsView instances.

Example:
    ```python
    from honcho import Honcho

    honcho = Honcho(workspace_id="my-workspace")

    # Async operations
    peer = await honcho.aio.peer("user-123")
    await peer.aio.chat("query")
    async for p in honcho.aio.peers():
        print(p.id)
    ```
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import warnings
from collections.abc import AsyncGenerator, Iterable, Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any, ClassVar, Literal, overload

from pydantic import BaseModel, ConfigDict, Field, validate_call

from .api_types import (
    DeletionPreview,
    ConclusionResponse,
    DreamRunDetailResponse,
    DreamRunResponse,
    ExperimentalFeature,
    IngestDecision,
    IngestDeriveResponse,
    IngestEstimateResponse,
    IngestHoldResult,
    IngestLinkResponse,
    IngestPeer,
    IngestRecord,
    IngestRecordDelete,
    IngestRecordResult,
    IngestResetResponse,
    IngestResponse,
    IngestSession,
    IngestStatusResponse,
    IngestSuggestion,
    IngestSuggestionAccepted,
    IngestSuggestionUndone,
    IngestSyncSource,
    IngestSyncState,
    IngestUnlinkResponse,
    MessageCreateParams,
    MessageResponse,
    PeerCardResponse,
    PeerConfig,
    PeerContextResponse,
    PeerResponse,
    QueueStatusResponse,
    RepresentationResponse,
    ScopeBackfillJob,
    ScopeResponse,
    ScopeStatusResponse,
    SessionConfiguration,
    SessionPeerConfig,
    SessionResponse,
    WorkspaceConfiguration,
    WorkspaceOutline,
    WorkspaceResponse,
    WriteReceipt,
)
from .base import PeerBase, ScopeBase, SessionBase
from .conclusions import (
    _LIST_PAGE_CAP,
    _VIEW_RESERVED,
    Conclusion,
    _reject_reserved_filter_keys,
    _require_view,
)
from .deletion import preview_deletion_async
from .http import routes
from .http.exceptions import NotFoundError
from .ingest import derive_body, estimate_query, ingest_batches, offset_results
from .message import Message
from .mixins import AsyncMetadataConfigMixin
from .pagination import AsyncPage, cursor_query
from .session_context import SessionContext, SessionSummaries, Summary
from .types import AsyncDialecticStreamResponse, ChatResponse
from .utils import (
    SSEStreamParser,
    datetime_to_iso,
    normalize_peers_to_dict,
    parse_sse_astream,
    prepare_file_for_upload,
    resolve_id,
    resolve_scope_membership,
    resolve_scope_session,
    scope_context_fields,
    scope_recall_fields,
    validate_scope_id,
)

if TYPE_CHECKING:
    from .client import Honcho
    from .conclusions import ConclusionsView, WorkspaceConclusions

from .conclusions import ConclusionCreateParams
from .peer import (
    Peer,
    TResponseFormat,
    parse_chat_response,
    serialize_response_format,
)
from .scope import Scope
from .session import (
    RECEIPT_POLL_INITIAL_SECONDS,
    RECEIPT_POLL_MAX_SECONDS,
    Session,
)

logger = logging.getLogger(__name__)

__all__ = [
    "HonchoAio",
    "PeerAio",
    "ScopeAio",
    "SessionAio",
    "ConclusionsViewAio",
    "WorkspaceConclusionsAio",
]


class HonchoAio(AsyncMetadataConfigMixin):
    """
    Async view of the Honcho client.

    Access via `honcho.aio`. Provides async versions of all Honcho methods.
    Shares state with the parent Honcho instance.
    """

    __slots__: ClassVar[tuple[str, ...]] = ("_honcho",)
    _honcho: "Honcho"

    def __init__(self, honcho: "Honcho") -> None:
        """Create an async view backed by a sync Honcho client."""
        self._honcho = honcho

    # AsyncMetadataConfigMixin implementation
    def _get_async_http_client(self):
        """Return the async HTTP client used by metadata helpers."""
        return self._honcho._async_http_client

    def _get_fetch_route(self) -> str:
        """Return the workspace fetch route for metadata helpers."""
        return routes.workspaces()

    def _get_update_route(self) -> str:
        """Return the workspace update route for metadata helpers."""
        return routes.workspace(self._honcho.workspace_id)

    def _get_fetch_body(self) -> dict[str, Any]:
        """Return the request body used to fetch this workspace."""
        return self._honcho._workspace_body()

    def _parse_response(
        self, data: dict[str, Any]
    ) -> tuple[dict[str, object], dict[str, object]]:
        """Parse workspace metadata and configuration from an API response."""
        workspace = WorkspaceResponse.model_validate(data)
        self._honcho._uid = workspace.uid
        # Return configuration as dict for mixin compatibility
        return workspace.metadata or {}, workspace.configuration.model_dump(
            exclude_none=True
        )

    def _set_metadata(self, metadata: dict[str, object]) -> None:
        """Update cached workspace metadata on the parent client."""
        self._honcho._metadata = metadata

    def _set_configuration(self, configuration: dict[str, object]) -> None:
        """Update cached workspace configuration on the parent client."""
        # Convert dict to typed configuration
        self._honcho._configuration = WorkspaceConfiguration.model_validate(
            configuration
        )

    def _get_metadata(self) -> dict[str, object]:
        """Return cached workspace metadata from the parent client."""
        return self._honcho._metadata or {}

    def _get_configuration(self) -> dict[str, object]:
        """Return cached workspace configuration from the parent client."""
        if self._honcho._configuration is None:
            return {}
        return self._honcho._configuration.model_dump(exclude_none=True)

    async def get_configuration(self) -> WorkspaceConfiguration:  # pyright: ignore[reportIncompatibleMethodOverride]
        """Get configuration from the server asynchronously."""
        data = await self._get_async_http_client().post(
            self._get_fetch_route(), body=self._get_fetch_body()
        )
        workspace = WorkspaceResponse.model_validate(data)
        self._honcho._uid = workspace.uid
        self._honcho._metadata = workspace.metadata or {}
        self._honcho._configuration = workspace.configuration
        return self._honcho._configuration

    async def set_configuration(self, configuration: WorkspaceConfiguration) -> None:  # pyright: ignore[reportIncompatibleMethodOverride]
        """Replace workspace configuration and update the cache asynchronously.

        Pass WorkspaceConfiguration() to clear explicit settings and use system
        defaults. Settings omitted from the object are removed.
        """
        await self._get_async_http_client().put(
            self._get_update_route(),
            body={"configuration": configuration.model_dump(exclude_none=True)},
        )
        self._honcho._configuration = configuration

    async def peer(
        self,
        id: str,
        *,
        metadata: dict[str, object] | None = None,
        configuration: PeerConfig | None = None,
    ) -> Peer:
        """
        Get or create a peer with the given ID asynchronously.

        Args:
            id: Unique identifier for the peer within the workspace.
            metadata: Optional metadata dictionary to associate with this peer.
            configuration: Optional configuration to set for this peer.

        Returns:
            A Peer object with cached values from the API response.
        """
        await self._honcho._ensure_workspace_async()
        body: dict[str, Any] = {"id": id}
        if metadata is not None:
            body["metadata"] = metadata
        if configuration is not None:
            body["configuration"] = configuration.model_dump(exclude_none=True)

        data = await self._honcho._async_http_client.post(
            routes.peers(self._honcho.workspace_id), body=body
        )
        peer_data = PeerResponse.model_validate(data)
        return Peer(
            id,
            self._honcho,
            metadata=peer_data.metadata,
            configuration=peer_data.configuration,
            created_at=peer_data.created_at,
            uid=peer_data.uid,
            merged_into=peer_data.merged_into,
        )

    async def peers(
        self,
        filters: dict[str, object] | None = None,
        *,
        page: int = 1,
        size: int = 50,
        reverse: bool = False,
        exclude_merged: bool = False,
    ) -> AsyncPage[PeerResponse, Peer]:
        """
        Get all peers in the current workspace asynchronously.

        Args:
            filters: Optional filter criteria.
            page: Page number (1-indexed). Default: 1.
            size: Number of items per page. Default: 50.
            reverse: If True, reverses the default ordering. Default: False.
            exclude_merged: Experimental. Leave out peers linked into another peer
                (those whose ``merged_into`` is set). Default: False.
        """
        await self._honcho._ensure_workspace_async()
        body: dict[str, Any] = {}
        if filters:
            body["filters"] = filters
        if exclude_merged:
            body["exclude_merged"] = True
        query: dict[str, Any] = {"page": page, "size": size}
        if reverse:
            query["reverse"] = "true"
        data = await self._honcho._async_http_client.post(
            routes.peers_list(self._honcho.workspace_id),
            body=body or None,
            query=query,
        )

        def transform(peer: PeerResponse) -> Peer:
            """Convert a peer API response into a Peer SDK object."""
            return Peer(
                peer.id,
                self._honcho,
                metadata=peer.metadata,
                configuration=peer.configuration,
                created_at=peer.created_at,
                uid=peer.uid,
                merged_into=peer.merged_into,
            )

        async def fetch_next(next_page: int) -> AsyncPage[PeerResponse, Peer]:
            """Fetch the next page while preserving filters and ordering."""
            next_query: dict[str, Any] = {"page": next_page, "size": size}
            if reverse:
                next_query["reverse"] = "true"
            next_data = await self._honcho._async_http_client.post(
                routes.peers_list(self._honcho.workspace_id),
                body=body or None,
                query=next_query,
            )
            return AsyncPage(
                next_data, PeerResponse, transform, fetch_next, fetch_cursor
            )

        async def fetch_cursor(cursor: str) -> dict[str, Any]:
            return await self._honcho._async_http_client.post(
                routes.peers_list(self._honcho.workspace_id),
                body=body or None,
                query=cursor_query(query, cursor),
            )

        return AsyncPage(data, PeerResponse, transform, fetch_next, fetch_cursor)

    async def session(
        self,
        id: str,
        *,
        metadata: dict[str, object] | None = None,
        configuration: SessionConfiguration | None = None,
        peers: str
        | PeerBase
        | tuple[str, SessionPeerConfig]
        | tuple[PeerBase, SessionPeerConfig]
        | list[PeerBase | str]
        | list[tuple[PeerBase | str, SessionPeerConfig]]
        | list[PeerBase | str | tuple[PeerBase | str, SessionPeerConfig]]
        | None = None,
        scopes: Sequence[str | ScopeBase] | None = None,
    ) -> Session:
        """
        Get or create a session with the given ID asynchronously.

        Args:
            id: Unique identifier for the session within the workspace.
            metadata: Optional metadata dictionary to associate with this session.
            configuration: Optional configuration to set for this session.
            peers: Optional peers to attach to the session at creation. Accepts the
                same shape as Session.add_peers (peer ID string, Peer object, list
                of either, or tuples with SessionPeerConfig).
            scopes: Optional scopes this session should join, as IDs or Scope
                objects. Each scope is created if it does not exist yet. Attaching
                at creation avoids the asynchronous backfill a later
                ``scope.add_sessions()`` triggers, since there is no history to
                copy.

        Returns:
            A Session object with cached values from the API response.
        """
        await self._honcho._ensure_workspace_async()
        body: dict[str, Any] = {"id": id}
        if metadata is not None:
            body["metadata"] = metadata
        if configuration is not None:
            body["configuration"] = configuration.model_dump(exclude_none=True)
        if peers is not None:
            body["peers"] = normalize_peers_to_dict(peers)
        if scopes is not None:
            body["scopes"] = [validate_scope_id(resolve_id(scope)) for scope in scopes]

        data = await self._honcho._async_http_client.post(
            routes.sessions(self._honcho.workspace_id), body=body
        )
        session_data = SessionResponse.model_validate(data)
        return Session(
            id,
            self._honcho,
            metadata=session_data.metadata,
            configuration=SessionConfiguration.model_validate(
                session_data.configuration.model_dump()
            ),
            created_at=session_data.created_at,
            uid=session_data.uid,
            is_active=session_data.is_active,
        )

    async def sessions(
        self,
        filters: dict[str, object] | None = None,
        *,
        page: int = 1,
        size: int = 50,
        reverse: bool = False,
        scope: str | None = None,
        in_no_scope: bool = False,
        include_scopes: bool = False,
    ) -> AsyncPage[SessionResponse, Session]:
        """
        Get all sessions in the current workspace asynchronously.

        Args:
            filters: Optional filter criteria.
            page: Page number (1-indexed). Default: 1.
            size: Number of items per page. Default: 50.
            reverse: If True, reverses the default ordering. Default: False.
            scope: Only list sessions in this scope. The server returns 404 if the
                scope does not exist.
            in_no_scope: Only list sessions that are in no scope. Mutually
                exclusive with ``scope``.
            include_scopes: Set each returned session's ``scopes`` to the names of
                the scopes it is in. Default: False.
        """
        await self._honcho._ensure_workspace_async()
        body: dict[str, Any] = {}
        if filters:
            body["filters"] = filters
        if scope is not None:
            body["scope"] = scope
        if in_no_scope:
            body["in_no_scope"] = True
        query: dict[str, Any] = {"page": page, "size": size}
        if reverse:
            query["reverse"] = "true"
        if include_scopes:
            query["include_scopes"] = "true"
        data = await self._honcho._async_http_client.post(
            routes.sessions_list(self._honcho.workspace_id),
            body=body or None,
            query=query,
        )

        def transform(session: SessionResponse) -> Session:
            """Convert a session API response into a Session SDK object."""
            return Session(
                session.id,
                self._honcho,
                metadata=session.metadata,
                configuration=session.configuration,
                created_at=session.created_at,
                uid=session.uid,
                is_active=session.is_active,
                scopes=session.scopes,
            )

        async def fetch_next(next_page: int) -> AsyncPage[SessionResponse, Session]:
            """Fetch the next page while preserving filters and ordering."""
            next_query = {**query, "page": next_page}
            next_data = await self._honcho._async_http_client.post(
                routes.sessions_list(self._honcho.workspace_id),
                body=body or None,
                query=next_query,
            )
            return AsyncPage(
                next_data, SessionResponse, transform, fetch_next, fetch_cursor
            )

        async def fetch_cursor(cursor: str) -> dict[str, Any]:
            return await self._honcho._async_http_client.post(
                routes.sessions_list(self._honcho.workspace_id),
                body=body or None,
                query=cursor_query(query, cursor),
            )

        return AsyncPage(data, SessionResponse, transform, fetch_next, fetch_cursor)

    async def scope(
        self,
        id: str,  # noqa: A002
        *,
        metadata: dict[str, object] | None = None,
    ) -> Scope:
        """
        Get or create a scope with the given ID asynchronously.

        A scope is a named set of sessions that acts as a visibility boundary:
        recall performed through the scope sees only what happened in its sessions,
        while the underlying peer keeps its single unified representation of
        everything.

        Args:
            id: Unprefixed scope name, unique within the workspace.
            metadata: Optional metadata dictionary to associate with this scope.

        Returns:
            A Scope object for managing membership.

        Raises:
            ValueError: If the scope ID is invalid.
        """
        validate_scope_id(id)
        await self._honcho._ensure_workspace_async()
        body: dict[str, Any] = {"id": id}
        if metadata is not None:
            body["metadata"] = metadata

        data = await self._honcho._async_http_client.post(
            routes.scopes(self._honcho.workspace_id), body=body
        )
        scope_data = ScopeResponse.model_validate(data)
        return Scope(
            id,
            self._honcho,
            metadata=scope_data.metadata,
            created_at=scope_data.created_at,
        )

    async def get_scope(
        self,
        id: str,  # noqa: A002
    ) -> Scope:
        """
        Get an existing scope by ID asynchronously, without creating it.

        Unlike :meth:`scope`, this never creates the scope, so it is safe for
        lookups where a typo must not provision a new recall boundary.

        Args:
            id: Unprefixed scope name, unique within the workspace.

        Returns:
            A Scope object for managing membership.

        Raises:
            ValueError: If the scope ID is invalid.
            NotFoundError: If no scope with this ID exists in the workspace.
        """
        validate_scope_id(id)
        await self._honcho._ensure_workspace_async()
        data = await self._honcho._async_http_client.get(
            routes.scope(self._honcho.workspace_id, id)
        )
        scope_data = ScopeResponse.model_validate(data)
        return Scope(
            id,
            self._honcho,
            metadata=scope_data.metadata,
            created_at=scope_data.created_at,
        )

    async def scopes(
        self,
        filters: dict[str, object] | None = None,
        *,
        page: int = 1,
        size: int = 50,
        reverse: bool = False,
        include_session_count: bool = False,
    ) -> AsyncPage[ScopeResponse, Scope]:
        """
        Get all scopes in the current workspace asynchronously.

        Args:
            filters: Optional filter criteria. ``id`` matches the scope name, e.g.
                ``{"id": {"icontains": "sup"}}``.
            page: Page number (1-indexed). Default: 1.
            size: Number of items per page. Default: 50.
            reverse: If True, reverses the default ordering. Default: False.
            include_session_count: Set each returned scope's ``session_count``.
                Default: False.
        """
        await self._honcho._ensure_workspace_async()

        def query_for(next_page: int) -> dict[str, Any]:
            query: dict[str, Any] = {"page": next_page, "size": size}
            if reverse:
                query["reverse"] = "true"
            if include_session_count:
                query["include_session_count"] = "true"
            return query

        async def fetch(next_page: int) -> dict[str, Any]:
            """Fetch one page of scopes with the caller's filters and options."""
            return await self._honcho._async_http_client.post(
                routes.scopes_list(self._honcho.workspace_id),
                body={"filters": filters} if filters else None,
                query=query_for(next_page),
            )

        async def fetch_cursor(cursor: str) -> dict[str, Any]:
            return await self._honcho._async_http_client.post(
                routes.scopes_list(self._honcho.workspace_id),
                body={"filters": filters} if filters else None,
                query=cursor_query(query_for(page), cursor),
            )

        def transform(scope: ScopeResponse) -> Scope:
            """Convert a scope API response into a Scope SDK object."""
            return Scope(
                scope.id,
                self._honcho,
                metadata=scope.metadata,
                created_at=scope.created_at,
                session_count=scope.session_count,
            )

        async def fetch_next(next_page: int) -> AsyncPage[ScopeResponse, Scope]:
            return AsyncPage(
                await fetch(next_page),
                ScopeResponse,
                transform,
                fetch_next,
                fetch_cursor,
            )

        return AsyncPage(
            await fetch(page), ScopeResponse, transform, fetch_next, fetch_cursor
        )

    async def workspaces(
        self,
        filters: dict[str, object] | None = None,
        *,
        page: int = 1,
        size: int = 50,
        reverse: bool = False,
    ) -> AsyncPage[WorkspaceResponse, str]:
        """Get all workspace IDs asynchronously."""
        query: dict[str, Any] = {"page": page, "size": size}
        if reverse:
            query["reverse"] = "true"

        data = await self._honcho._async_http_client.post(
            routes.workspaces_list(),
            body={"filters": filters} if filters else None,
            query=query,
        )

        def transform(workspace: WorkspaceResponse) -> str:
            """Convert a workspace API response into its workspace ID."""
            return workspace.id

        async def fetch_next(next_page: int) -> AsyncPage[WorkspaceResponse, str]:
            """Fetch the next page while preserving filters and ordering."""
            next_query: dict[str, Any] = {"page": next_page, "size": size}
            if reverse:
                next_query["reverse"] = "true"
            next_data = await self._honcho._async_http_client.post(
                routes.workspaces_list(),
                body={"filters": filters} if filters else None,
                query=next_query,
            )
            return AsyncPage(
                next_data, WorkspaceResponse, transform, fetch_next, fetch_cursor
            )

        async def fetch_cursor(cursor: str) -> dict[str, Any]:
            return await self._honcho._async_http_client.post(
                routes.workspaces_list(),
                body={"filters": filters} if filters else None,
                query=cursor_query(query, cursor),
            )

        return AsyncPage(data, WorkspaceResponse, transform, fetch_next, fetch_cursor)

    @overload
    async def delete_workspace(
        self, workspace_id: str, *, dry_run: Literal[False] = False
    ) -> None: ...

    @overload
    async def delete_workspace(
        self, workspace_id: str, *, dry_run: Literal[True]
    ) -> DeletionPreview: ...

    async def delete_workspace(
        self, workspace_id: str, *, dry_run: bool = False
    ) -> DeletionPreview | None:
        """Delete a workspace asynchronously. See `Honcho.delete_workspace()`."""
        if dry_run:
            return await preview_deletion_async(
                self._honcho._async_http_client, routes.workspace(workspace_id)
            )
        await self._honcho._async_http_client.delete(routes.workspace(workspace_id))

    @validate_call(config=ConfigDict(arbitrary_types_allowed=True))
    async def chat(
        self,
        query: str = Field(..., min_length=1, description="The natural language query"),
        *,
        session: str | SessionBase | None = None,
        reasoning_level: Literal["minimal", "low", "medium", "high", "max"]
        | None = None,
        response_format: type[BaseModel] | dict[str, Any] | None = None,
        scope: str | list[str] | None = None,
        include_evidence: bool = False,
        as_of: datetime | None = None,
    ) -> ChatResponse[Any] | BaseModel | str | None:
        """Query the entire workspace asynchronously (see Honcho.chat)."""
        await self._honcho._ensure_workspace_async()
        resolved_session_id = resolve_id(session)
        body: dict[str, Any] = {"query": query, "stream": False}
        if resolved_session_id:
            body["session_id"] = resolved_session_id
        if reasoning_level:
            body["reasoning_level"] = reasoning_level
        if scope is not None:
            body["scope"] = scope
        response_format_schema = serialize_response_format(response_format)
        if response_format_schema is not None:
            body["response_format"] = response_format_schema
        if include_evidence:
            body["include_evidence"] = True
        if as_of is not None:
            body["as_of"] = as_of.isoformat()

        data = await self._honcho._async_http_client.post(
            routes.workspace_chat(self._honcho.workspace_id),
            body=body,
        )
        return parse_chat_response(data, response_format, include_evidence)

    @validate_call(config=ConfigDict(arbitrary_types_allowed=True))
    async def chat_stream(
        self,
        query: str = Field(..., min_length=1, description="The natural language query"),
        *,
        session: str | SessionBase | None = None,
        reasoning_level: Literal["minimal", "low", "medium", "high", "max"]
        | None = None,
        response_format: type[BaseModel] | dict[str, Any] | None = None,
        scope: str | list[str] | None = None,
        include_evidence: bool = False,
        as_of: datetime | None = None,
    ) -> AsyncDialecticStreamResponse:
        """Streaming variant of :meth:`chat` (async).

        With include_evidence, the returned stream's `evidence` is populated
        once it has been fully consumed.
        """
        await self._honcho._ensure_workspace_async()
        resolved_session_id = resolve_id(session)
        body: dict[str, Any] = {"query": query, "stream": True}
        if resolved_session_id:
            body["session_id"] = resolved_session_id
        if reasoning_level:
            body["reasoning_level"] = reasoning_level
        if scope is not None:
            body["scope"] = scope
        response_format_schema = serialize_response_format(response_format)
        if response_format_schema is not None:
            body["response_format"] = response_format_schema
        if include_evidence:
            body["include_evidence"] = True
        if as_of is not None:
            body["as_of"] = as_of.isoformat()

        # The parser holds the evidence that arrives on the final event, so it
        # has to outlive the generator that drains the stream.
        parser = SSEStreamParser()

        async def stream_response() -> AsyncGenerator[str, None]:
            async for chunk in parse_sse_astream(
                self._honcho._async_http_client.stream(
                    "POST",
                    routes.workspace_chat(self._honcho.workspace_id),
                    body=body,
                ),
                parser=parser,
            ):
                yield chunk

        return AsyncDialecticStreamResponse(stream_response(), lambda: parser.evidence)

    @validate_call
    async def search(
        self,
        query: str = Field(..., min_length=1, description="The search query to use"),
        filters: dict[str, object] | None = Field(
            None, description="Filters to scope the search"
        ),
        limit: int = Field(
            default=10, ge=1, le=100, description="Number of results to return"
        ),
        *,
        scope: str | ScopeBase | None = None,
    ) -> list[Message]:
        """Search for messages in the current workspace asynchronously.

        Args:
            query: The search query to use
            filters: Filters to scope the search.
            limit: Number of results to return (1-100, default: 10)
            scope: Optional scope (ID or Scope object) restricting the search to
                that scope's member sessions. Mutually exclusive with a
                ``session_id`` filter. A scope with no member sessions matches
                nothing rather than everything.
        """
        await self._honcho._ensure_workspace_async()
        body: dict[str, Any] = {"query": query, "filters": filters, "limit": limit}
        if scope is not None:
            body["scope"] = validate_scope_id(resolve_id(scope))
        data = await self._honcho._async_http_client.post(
            routes.workspace_search(self._honcho.workspace_id),
            body=body,
        )
        return [
            Message.from_api_response(MessageResponse.model_validate(item))
            for item in data
        ]

    async def experimental_features(self) -> list[ExperimentalFeature]:
        """List the server's experimental features and which are on, asynchronously."""
        data = await self._honcho._async_http_client.get(routes.experimental())
        return [ExperimentalFeature.model_validate(f) for f in data]

    async def outline(self, *, full: bool = False) -> WorkspaceOutline:
        """Get an outline of this workspace asynchronously. See `Honcho.outline`."""
        await self._honcho._ensure_workspace_async()
        data = await self._honcho._async_http_client.get(
            routes.workspace_outline(self._honcho.workspace_id),
            query={"full": True} if full else None,
        )
        return WorkspaceOutline.model_validate(data)

    async def queue_status(
        self,
        observer: str | PeerBase | None = None,
        sender: str | PeerBase | None = None,
        session: str | SessionBase | None = None,
    ) -> QueueStatusResponse:
        """Get queue processing status asynchronously."""
        await self._honcho._ensure_workspace_async()
        resolved_observer_id = resolve_id(observer)
        resolved_sender_id = resolve_id(sender)
        resolved_session_id = resolve_id(session)

        query: dict[str, Any] = {}
        if resolved_observer_id:
            query["observer_id"] = resolved_observer_id
        if resolved_sender_id:
            query["sender_id"] = resolved_sender_id
        if resolved_session_id:
            query["session_id"] = resolved_session_id

        data = await self._honcho._async_http_client.get(
            routes.workspace_queue_status(self._honcho.workspace_id),
            query=query if query else None,
        )
        return QueueStatusResponse.model_validate(data)

    async def ingest(
        self,
        records: Iterable[IngestRecord | IngestRecordDelete | Mapping[str, Any]],
        *,
        derive: Literal["now", "later", "auto"] = "now",
    ) -> IngestResponse:
        """Ingest source records into this auto workspace asynchronously.

        Experimental: ingest may change or stop working without notice.

        See `Honcho.ingest`.
        """
        if self._honcho._auto:
            await self._honcho._ensure_workspace_async()
        results: list[IngestRecordResult] = []
        for offset, batch in ingest_batches(records):
            data = await self._honcho._async_http_client.post(
                routes.workspace_ingest(self._honcho.workspace_id),
                body={"derive": derive, "records": batch},
            )
            results.extend(offset_results(data, offset))
        return IngestResponse(records=results)

    async def ingest_derive(
        self,
        *,
        source: str | None = None,
        source_instance: str | None = None,
        created_before: datetime | None = None,
    ) -> IngestDeriveResponse:
        """Derive the records ingested with ``derive="later"`` asynchronously.

        Experimental: ingest may change or stop working without notice.

        See `Honcho.ingest_derive`.
        """
        body = derive_body(source, source_instance, created_before)
        released = 0
        while True:
            step = IngestDeriveResponse.model_validate(
                await self._honcho._async_http_client.post(
                    routes.workspace_ingest_derive(self._honcho.workspace_id),
                    body=body,
                )
            )
            released += step.pending
            if step.remaining == 0 or step.pending == 0:
                return IngestDeriveResponse(pending=released, remaining=step.remaining)

    async def ingest_link(self, peers: Sequence[str | PeerBase]) -> IngestLinkResponse:
        """Link imported peers into one, asynchronously. See `Honcho.ingest_link`.

        Experimental: ingest may change or stop working without notice.
        """
        return IngestLinkResponse.model_validate(
            await self._honcho._async_http_client.post(
                routes.workspace_ingest_link(self._honcho.workspace_id),
                body={"peers": [resolve_id(p) for p in peers]},
            )
        )

    async def ingest_release(self, peers: Sequence[str | PeerBase]) -> IngestHoldResult:
        """Release peers whose accounts were held for review, asynchronously.
        See `Honcho.ingest_release`.

        Experimental: ingest may change or stop working without notice.
        """
        return IngestHoldResult.model_validate(
            await self._honcho._async_http_client.post(
                routes.workspace_ingest_release(self._honcho.workspace_id),
                body={"peers": [resolve_id(p) for p in peers]},
            )
        )

    async def ingest_discard(self, peers: Sequence[str | PeerBase]) -> IngestHoldResult:
        """Discard peers whose accounts were held for review, asynchronously.
        See `Honcho.ingest_discard`.

        Experimental: ingest may change or stop working without notice.
        """
        return IngestHoldResult.model_validate(
            await self._honcho._async_http_client.post(
                routes.workspace_ingest_discard(self._honcho.workspace_id),
                body={"peers": [resolve_id(p) for p in peers]},
            )
        )

    async def ingest_unlink(
        self,
        peer: str | PeerBase,
        *,
        source: str,
        source_instance: str,
        account_id: str,
    ) -> IngestUnlinkResponse:
        """Take a linked account back out, asynchronously. See `Honcho.ingest_unlink`.

        Experimental: ingest may change or stop working without notice.
        """
        return IngestUnlinkResponse.model_validate(
            await self._honcho._async_http_client.post(
                routes.workspace_ingest_unlink(self._honcho.workspace_id),
                body={
                    "peer": resolve_id(peer),
                    "account": {
                        "source": source,
                        "source_instance": source_instance,
                        "id": account_id,
                    },
                },
            )
        )

    async def ingest_reset(self) -> IngestResetResponse:
        """Delete the imported sessions, asynchronously. See `Honcho.ingest_reset`.

        Experimental: ingest may change or stop working without notice.
        """
        return IngestResetResponse.model_validate(
            await self._honcho._async_http_client.post(
                routes.workspace_ingest_reset(self._honcho.workspace_id)
            )
        )

    async def ingest_estimate(
        self,
        *,
        days: Sequence[int] | None = None,
        source: str | None = None,
        source_instance: str | None = None,
    ) -> IngestEstimateResponse:
        """The tokens this workspace's imports will derive, asynchronously.

        Experimental: ingest may change or stop working without notice.

        See `Honcho.ingest_estimate`.
        """
        return IngestEstimateResponse.model_validate(
            await self._honcho._async_http_client.get(
                routes.workspace_ingest_estimate(self._honcho.workspace_id),
                query=estimate_query(days, source, source_instance),
            )
        )

    async def ingest_status(self) -> IngestStatusResponse:
        """What this workspace's imports produced, asynchronously.

        Experimental: ingest may change or stop working without notice.

        See `Honcho.ingest_status`.
        """
        return IngestStatusResponse.model_validate(
            await self._honcho._async_http_client.get(
                routes.workspace_ingest_status(self._honcho.workspace_id)
            )
        )

    async def ingest_sync_states(self) -> list[IngestSyncSource]:
        """
        The sources connectors follow, asynchronously. See `Honcho.ingest_sync_states`.

        Experimental: ingest may change or stop working without notice.
        """
        data = await self._honcho._async_http_client.get(
            routes.workspace_ingest_sync(self._honcho.workspace_id)
        )
        return [IngestSyncSource.model_validate(item) for item in data]

    async def ingest_sync_state(
        self, source: str, source_instance: str
    ) -> IngestSyncState | None:
        """
        Where the connector following a source has got to; None to start afresh.

        Experimental: ingest may change or stop working without notice.
        """
        try:
            data = await self._honcho._async_http_client.get(
                routes.workspace_ingest_sync(
                    self._honcho.workspace_id, source, source_instance
                )
            )
        except NotFoundError:
            return None
        return IngestSyncState.model_validate(data)

    async def ingest_save_sync_state(
        self,
        source: str,
        source_instance: str,
        position: dict[str, Any],
        *,
        revision: str | None = None,
        last_record_at: datetime | None = None,
        error: str | None = None,
    ) -> IngestSyncState:
        """
        Save where the connector following a source has got to.

        Experimental: ingest may change or stop working without notice.

        With ``revision`` (the one read), the save is refused with
        ``ConflictError`` if another runner saved since or a reset forgot the
        state. The result has the new revision.
        """
        body: dict[str, Any] = {"position": position, "error": error}
        if revision is not None:
            body["revision"] = revision
        if last_record_at is not None:
            body["last_record_at"] = last_record_at.isoformat()
        return IngestSyncState.model_validate(
            await self._honcho._async_http_client.put(
                routes.workspace_ingest_sync(
                    self._honcho.workspace_id, source, source_instance
                ),
                body=body,
            )
        )

    async def ingest_forget_sync_state(self, source: str, source_instance: str) -> bool:
        """
        Forget a source's sync state, so its connector reads it from the start.

        Experimental: ingest may change or stop working without notice.

        Returns whether there was one.
        """
        data = await self._honcho._async_http_client.delete(
            routes.workspace_ingest_sync(
                self._honcho.workspace_id, source, source_instance
            )
        )
        return bool(data.get("forgotten"))

    async def ingest_peers(
        self,
        *,
        page: int = 1,
        size: int = 50,
        since: datetime | None = None,
        until: datetime | None = None,
        held: bool = False,
    ) -> AsyncPage[IngestPeer, IngestPeer]:
        """The peers created for imported accounts, asynchronously.

        Experimental: ingest may change or stop working without notice.

        See `Honcho.ingest_peers`.
        """

        window = {
            key: value.isoformat()
            for key, value in (("since", since), ("until", until))
            if value is not None
        }
        if held:
            window["held"] = "true"

        async def fetch(next_page: int) -> dict[str, Any]:
            return await self._honcho._async_http_client.get(
                routes.workspace_ingest_peers(self._honcho.workspace_id),
                query={"page": next_page, "size": size, **window},
            )

        async def fetch_cursor(cursor: str) -> dict[str, Any]:
            return await self._honcho._async_http_client.get(
                routes.workspace_ingest_peers(self._honcho.workspace_id),
                query={"cursor": cursor, "size": size, **window},
            )

        async def fetch_next(next_page: int) -> AsyncPage[IngestPeer, IngestPeer]:
            return AsyncPage(
                await fetch(next_page), IngestPeer, None, fetch_next, fetch_cursor
            )

        return AsyncPage(await fetch(page), IngestPeer, None, fetch_next, fetch_cursor)

    async def ingest_refresh_suggestions(self) -> bool:
        """Queue a refresh of the suggested links, asynchronously.

        Experimental: ingest may change or stop working without notice.

        See `Honcho.ingest_refresh_suggestions`.
        """
        response = await self._honcho._async_http_client.post(
            routes.workspace_ingest_suggestions_refresh(self._honcho.workspace_id)
        )
        return bool(response.get("queued"))

    async def ingest_suggestions(
        self,
        *,
        status: Literal["open", "applied", "accepted", "dismissed"] | None = "open",
        confidence: Literal["high", "low"] | None = None,
        stage: Literal["rules", "model"] | None = None,
        kind: Literal["same_peer", "bot", "noisy_session"] | None = None,
        include_linked: bool = False,
        page: int = 1,
        size: int = 50,
    ) -> AsyncPage[IngestSuggestion, IngestSuggestion]:
        """What the organizer noticed about the imports, asynchronously.

        Experimental: ingest may change or stop working without notice.

        See `Honcho.ingest_suggestions`.
        """
        query: dict[str, Any] = {"page": page, "size": size, "status": status or "all"}
        if confidence is not None:
            query["confidence"] = confidence
        if stage is not None:
            query["stage"] = stage
        if kind is not None:
            query["kind"] = kind
        if include_linked:
            query["include_linked"] = "true"

        async def fetch(next_page: int) -> dict[str, Any]:
            return await self._honcho._async_http_client.get(
                routes.workspace_ingest_suggestions(self._honcho.workspace_id),
                query={**query, "page": next_page},
            )

        async def fetch_next(
            next_page: int,
        ) -> AsyncPage[IngestSuggestion, IngestSuggestion]:
            return AsyncPage(await fetch(next_page), IngestSuggestion, None, fetch_next)

        return AsyncPage(await fetch(page), IngestSuggestion, None, fetch_next)

    async def ingest_accept_suggestion(
        self, suggestion_id: str, *, keep: str | PeerBase | None = None
    ) -> IngestSuggestionAccepted:
        """Accept a suggestion, asynchronously.

        Experimental: ingest may change or stop working without notice.

        See `Honcho.ingest_accept_suggestion`.
        """
        body: dict[str, Any] = {}
        if keep is not None:
            body["keep"] = resolve_id(keep)
        return IngestSuggestionAccepted.model_validate(
            await self._honcho._async_http_client.post(
                routes.workspace_ingest_suggestion(
                    self._honcho.workspace_id, suggestion_id, "accept"
                ),
                body=body,
            )
        )

    async def ingest_dismiss_suggestion(self, suggestion_id: str) -> IngestSuggestion:
        """Dismiss a suggestion, asynchronously.

        Experimental: ingest may change or stop working without notice.

        See `Honcho.ingest_dismiss_suggestion`.
        """
        return IngestSuggestion.model_validate(
            await self._honcho._async_http_client.post(
                routes.workspace_ingest_suggestion(
                    self._honcho.workspace_id, suggestion_id, "dismiss"
                )
            )
        )

    async def ingest_undo_suggestion(
        self, suggestion_id: str
    ) -> IngestSuggestionUndone:
        """Take back the link a suggestion made, asynchronously.

        Experimental: ingest may change or stop working without notice.

        See `Honcho.ingest_undo_suggestion`.
        """
        return IngestSuggestionUndone.model_validate(
            await self._honcho._async_http_client.post(
                routes.workspace_ingest_suggestion(
                    self._honcho.workspace_id, suggestion_id, "undo"
                )
            )
        )

    async def ingest_decisions(
        self,
        *,
        peer: str | PeerBase | None = None,
        record_id: str | None = None,
        page: int = 1,
        size: int = 50,
    ) -> AsyncPage[IngestDecision, IngestDecision]:
        """The workspace's decision log, newest first, asynchronously.

        Experimental: ingest may change or stop working without notice.

        See `Honcho.ingest_decisions`.
        """
        query: dict[str, Any] = {"page": page, "size": size}
        if peer is not None:
            query["peer_id"] = resolve_id(peer)
        if record_id is not None:
            query["record_id"] = record_id

        async def fetch(next_page: int) -> dict[str, Any]:
            return await self._honcho._async_http_client.get(
                routes.workspace_ingest_decisions(self._honcho.workspace_id),
                query={**query, "page": next_page},
            )

        async def fetch_next(
            next_page: int,
        ) -> AsyncPage[IngestDecision, IngestDecision]:
            return AsyncPage(await fetch(next_page), IngestDecision, None, fetch_next)

        return AsyncPage(await fetch(page), IngestDecision, None, fetch_next)

    async def ingest_sessions(
        self, *, page: int = 1, size: int = 50
    ) -> AsyncPage[IngestSession, IngestSession]:
        """The sessions created for imported containers, asynchronously.

        Experimental: ingest may change or stop working without notice.

        See `Honcho.ingest_sessions`.
        """

        async def fetch(next_page: int) -> dict[str, Any]:
            return await self._honcho._async_http_client.get(
                routes.workspace_ingest_sessions(self._honcho.workspace_id),
                query={"page": next_page, "size": size},
            )

        async def fetch_cursor(cursor: str) -> dict[str, Any]:
            return await self._honcho._async_http_client.get(
                routes.workspace_ingest_sessions(self._honcho.workspace_id),
                query={"cursor": cursor, "size": size},
            )

        async def fetch_next(
            next_page: int,
        ) -> AsyncPage[IngestSession, IngestSession]:
            return AsyncPage(
                await fetch(next_page), IngestSession, None, fetch_next, fetch_cursor
            )

        return AsyncPage(
            await fetch(page), IngestSession, None, fetch_next, fetch_cursor
        )

    @validate_call(config=ConfigDict(arbitrary_types_allowed=True))
    async def dreams(
        self,
        observed: str | PeerBase | None = None,
        observer: str | PeerBase | None = None,
        *,
        filters: dict[str, object] | None = None,
        page: int = 1,
        size: int = 50,
    ) -> AsyncPage[DreamRunResponse, DreamRunResponse]:
        """List dream runs in the workspace, newest first, asynchronously."""
        await self._honcho._ensure_workspace_async()
        body: dict[str, Any] = {}
        if observed is not None:
            body["observed_id"] = resolve_id(observed)
        if observer is not None:
            body["observer_id"] = resolve_id(observer)
        if filters:
            body["filters"] = filters

        async def fetch(next_page: int) -> dict[str, Any]:
            return await self._honcho._async_http_client.post(
                routes.dreams_list(self._honcho.workspace_id),
                body=body or None,
                query={"page": next_page, "size": size},
            )

        async def fetch_cursor(cursor: str) -> dict[str, Any]:
            return await self._honcho._async_http_client.post(
                routes.dreams_list(self._honcho.workspace_id),
                body=body or None,
                query={"cursor": cursor, "size": size},
            )

        async def fetch_next(
            next_page: int,
        ) -> AsyncPage[DreamRunResponse, DreamRunResponse]:
            return AsyncPage(
                await fetch(next_page), DreamRunResponse, None, fetch_next, fetch_cursor
            )

        return AsyncPage(
            await fetch(page), DreamRunResponse, None, fetch_next, fetch_cursor
        )

    async def get_dream(self, run_id: str) -> DreamRunDetailResponse:
        """Get one dream run with every change it committed, asynchronously."""
        await self._honcho._ensure_workspace_async()
        data = await self._honcho._async_http_client.get(
            routes.dream(self._honcho.workspace_id, run_id)
        )
        return DreamRunDetailResponse.model_validate(data)

    @property
    def conclusions(self) -> "WorkspaceConclusionsAio":
        """Workspace-wide conclusions (no observer/observed pair implied)."""
        return self._honcho.conclusions.aio

    @validate_call(config=ConfigDict(arbitrary_types_allowed=True))
    async def schedule_dream(
        self,
        observer: str | PeerBase,
        session: str | SessionBase | None = None,
        observed: str | PeerBase | None = None,
    ) -> None:
        """
        Schedule a dream task for memory consolidation asynchronously.

        Dreams are background processes that consolidate observations into higher-level
        insights and update peer cards. This method schedules a dream task for immediate
        processing.

        Args:
            observer: The observer peer (ID string or Peer object) whose perspective
                to use for the dream.
            session: Optional session (ID string or Session object) to scope the dream to.
            observed: Optional observed peer (ID string or Peer object). If not provided,
                defaults to the observer (self-reflection).
        """
        await self._honcho._ensure_workspace_async()
        resolved_observer_id = resolve_id(observer)
        resolved_session_id = resolve_id(session)
        resolved_observed_id = (
            resolve_id(observed) if observed else resolved_observer_id
        )

        await self._honcho._async_http_client.post(
            routes.workspace_schedule_dream(self._honcho.workspace_id),
            body={
                "observer": resolved_observer_id,
                "observed": resolved_observed_id,
                "session_id": resolved_session_id,
                "dream_type": "omni",
            },
        )


class PeerAio(AsyncMetadataConfigMixin):
    """
    Async view of a Peer.

    Access via `peer.aio`. Provides async versions of all Peer methods.
    Shares state with the parent Peer instance.
    """

    __slots__: ClassVar[tuple[str, ...]] = ("_peer",)
    _peer: "Peer"

    def __init__(self, peer: "Peer") -> None:
        self._peer = peer

    # AsyncMetadataConfigMixin implementation
    def _get_async_http_client(self):
        return self._peer._honcho._async_http_client

    def _get_fetch_route(self) -> str:
        return routes.peers(self._peer.workspace_id)

    def _get_update_route(self) -> str:
        return routes.peer(self._peer.workspace_id, self._peer.id)

    def _get_fetch_body(self) -> dict[str, Any]:
        return {"id": self._peer.id}

    def _parse_response(
        self, data: dict[str, Any]
    ) -> tuple[dict[str, object], dict[str, object]]:
        peer = PeerResponse.model_validate(data)
        # Return configuration as dict for mixin compatibility
        return peer.metadata or {}, peer.configuration.model_dump(exclude_none=True)

    def _set_metadata(self, metadata: dict[str, object]) -> None:
        self._peer._metadata = metadata

    def _set_configuration(self, configuration: dict[str, object]) -> None:
        # Convert dict to typed configuration
        self._peer._configuration = PeerConfig.model_validate(configuration)

    def _get_metadata(self) -> dict[str, object]:
        return self._peer._metadata or {}

    def _get_configuration(self) -> dict[str, object]:
        if self._peer._configuration is None:
            return {}
        return self._peer._configuration.model_dump(exclude_none=True)

    def _apply_peer_response(self, peer: PeerResponse) -> None:
        self._peer._metadata = peer.metadata or {}
        self._peer._configuration = peer.configuration
        self._peer._created_at = peer.created_at
        self._peer._uid = peer.uid
        self._peer._merged_into = peer.merged_into

    async def get_metadata(self) -> dict[str, object]:
        """Get metadata from the server asynchronously."""
        await self._peer._honcho._ensure_workspace_async()
        data = await self._get_async_http_client().post(
            self._get_fetch_route(), body=self._get_fetch_body()
        )
        peer = PeerResponse.model_validate(data)
        self._apply_peer_response(peer)
        return self._peer._metadata or {}

    async def get_configuration(self) -> PeerConfig:  # pyright: ignore[reportIncompatibleMethodOverride]
        """Get configuration from the server asynchronously."""
        await self._peer._honcho._ensure_workspace_async()
        data = await self._get_async_http_client().post(
            self._get_fetch_route(), body=self._get_fetch_body()
        )
        peer = PeerResponse.model_validate(data)
        self._apply_peer_response(peer)
        return self._peer._configuration or PeerConfig()

    async def refresh(self) -> None:
        """Refresh cached metadata, configuration, and created_at asynchronously."""
        await self._peer._honcho._ensure_workspace_async()
        data = await self._get_async_http_client().post(
            self._get_fetch_route(), body=self._get_fetch_body()
        )
        peer = PeerResponse.model_validate(data)
        self._apply_peer_response(peer)

    async def set_configuration(self, configuration: PeerConfig) -> None:  # pyright: ignore[reportIncompatibleMethodOverride]
        """Set configuration on the server asynchronously."""
        await self._get_async_http_client().put(
            self._get_update_route(),
            body={"configuration": configuration.model_dump(exclude_none=True)},
        )
        self._peer._configuration = configuration

    @overload
    async def chat(
        self,
        query: str,
        *,
        target: str | PeerBase | None = None,
        session: str | SessionBase | None = None,
        scope: str | ScopeBase | Sequence[str | ScopeBase] | None = None,
        sessions: Sequence[str | SessionBase] | None = None,
        reasoning_level: Literal["minimal", "low", "medium", "high", "max"]
        | None = None,
        response_format: type[TResponseFormat],
        include_evidence: Literal[False] = False,
        as_of: datetime | None = None,
        timeout: float | None = None,
    ) -> TResponseFormat | None: ...

    @overload
    async def chat(
        self,
        query: str,
        *,
        target: str | PeerBase | None = None,
        session: str | SessionBase | None = None,
        scope: str | ScopeBase | Sequence[str | ScopeBase] | None = None,
        sessions: Sequence[str | SessionBase] | None = None,
        reasoning_level: Literal["minimal", "low", "medium", "high", "max"]
        | None = None,
        response_format: type[TResponseFormat],
        include_evidence: Literal[True],
        as_of: datetime | None = None,
        timeout: float | None = None,
    ) -> ChatResponse[TResponseFormat]: ...

    @overload
    async def chat(
        self,
        query: str,
        *,
        target: str | PeerBase | None = None,
        session: str | SessionBase | None = None,
        scope: str | ScopeBase | Sequence[str | ScopeBase] | None = None,
        sessions: Sequence[str | SessionBase] | None = None,
        reasoning_level: Literal["minimal", "low", "medium", "high", "max"]
        | None = None,
        response_format: dict[str, Any] | None = None,
        include_evidence: Literal[True],
        as_of: datetime | None = None,
        timeout: float | None = None,
    ) -> ChatResponse[str]: ...

    @overload
    async def chat(
        self,
        query: str,
        *,
        target: str | PeerBase | None = None,
        session: str | SessionBase | None = None,
        scope: str | ScopeBase | Sequence[str | ScopeBase] | None = None,
        sessions: Sequence[str | SessionBase] | None = None,
        reasoning_level: Literal["minimal", "low", "medium", "high", "max"]
        | None = None,
        response_format: dict[str, Any] | None = None,
        include_evidence: Literal[False] = False,
        as_of: datetime | None = None,
        timeout: float | None = None,
    ) -> str | None: ...

    @validate_call(config=ConfigDict(arbitrary_types_allowed=True))
    async def chat(
        self,
        query: str = Field(..., min_length=1, description="The natural language query"),
        *,
        target: str | PeerBase | None = None,
        session: str | SessionBase | None = None,
        scope: str | ScopeBase | Sequence[str | ScopeBase] | None = None,
        sessions: Sequence[str | SessionBase] | None = None,
        reasoning_level: Literal["minimal", "low", "medium", "high", "max"]
        | None = None,
        response_format: type[BaseModel] | dict[str, Any] | None = None,
        include_evidence: bool = False,
        as_of: datetime | None = None,
        timeout: float | None = Field(
            None, gt=0, description="Timeout in seconds for this chat request"
        ),
    ) -> ChatResponse[Any] | BaseModel | str | None:
        """Query the peer's representation asynchronously.

        See Peer.chat for parameter details. When response_format is a Pydantic
        model class, the answer is parsed into an instance of it; when it is a
        JSON Schema dict, the answer is a JSON string. With include_evidence,
        the answer comes back in a ChatResponse alongside what the dialectic
        read to produce it. When timeout is omitted, the Honcho client's
        configured timeout is used; retries can extend total elapsed time.
        """
        await self._peer._honcho._ensure_workspace_async()
        target_id = resolve_id(target)
        resolved_session_id = resolve_id(session)

        body: dict[str, Any] = {"query": query, "stream": False}
        body.update(
            scope_recall_fields(
                scope=scope, sessions=sessions, session_id=resolved_session_id
            )
        )
        if target_id:
            body["target"] = target_id
        if resolved_session_id:
            body["session_id"] = resolved_session_id
        if reasoning_level:
            body["reasoning_level"] = reasoning_level
        response_format_schema = serialize_response_format(response_format)
        if response_format_schema is not None:
            body["response_format"] = response_format_schema
        if include_evidence:
            body["include_evidence"] = True
        if as_of is not None:
            body["as_of"] = as_of.isoformat()

        data = await self._peer._honcho._async_http_client.post(
            routes.peer_chat(self._peer.workspace_id, self._peer.id),
            body=body,
            timeout=timeout,
        )
        return parse_chat_response(data, response_format, include_evidence)

    @validate_call(config=ConfigDict(arbitrary_types_allowed=True))
    async def chat_stream(
        self,
        query: str = Field(..., min_length=1, description="The natural language query"),
        *,
        target: str | PeerBase | None = None,
        session: str | SessionBase | None = None,
        scope: str | ScopeBase | Sequence[str | ScopeBase] | None = None,
        sessions: Sequence[str | SessionBase] | None = None,
        reasoning_level: Literal["minimal", "low", "medium", "high", "max"]
        | None = None,
        response_format: type[BaseModel] | dict[str, Any] | None = None,
        include_evidence: bool = False,
        as_of: datetime | None = None,
    ) -> AsyncDialecticStreamResponse:
        """Query the peer's representation with streaming asynchronously.

        See Peer.chat_stream for parameter details. With response_format set,
        chunks stay raw text that accumulates to a JSON string; parse it after
        the stream completes. With include_evidence, the returned stream's
        `evidence` is populated once it has been fully consumed.
        """
        await self._peer._honcho._ensure_workspace_async()
        target_id = resolve_id(target)
        resolved_session_id = resolve_id(session)

        body: dict[str, Any] = {"query": query, "stream": True}
        body.update(
            scope_recall_fields(
                scope=scope, sessions=sessions, session_id=resolved_session_id
            )
        )
        if target_id:
            body["target"] = target_id
        if resolved_session_id:
            body["session_id"] = resolved_session_id
        if reasoning_level:
            body["reasoning_level"] = reasoning_level
        response_format_schema = serialize_response_format(response_format)
        if response_format_schema is not None:
            body["response_format"] = response_format_schema
        if include_evidence:
            body["include_evidence"] = True
        if as_of is not None:
            body["as_of"] = as_of.isoformat()

        # The parser holds the evidence that arrives on the final event, so it
        # has to outlive the generator that drains the stream.
        parser = SSEStreamParser()

        async def stream_response() -> AsyncGenerator[str, None]:
            async for content in parse_sse_astream(
                self._peer._honcho._async_http_client.stream(
                    "POST",
                    routes.peer_chat(self._peer.workspace_id, self._peer.id),
                    body=body,
                ),
                parser=parser,
            ):
                yield content

        return AsyncDialecticStreamResponse(stream_response(), lambda: parser.evidence)

    async def sessions(
        self,
        filters: dict[str, object] | None = None,
        *,
        page: int = 1,
        size: int = 50,
        reverse: bool = False,
    ) -> AsyncPage[SessionResponse, Session]:
        """Get all sessions this peer is a member of asynchronously."""
        await self._peer._honcho._ensure_workspace_async()
        query: dict[str, Any] = {"page": page, "size": size}
        if reverse:
            query["reverse"] = "true"
        data = await self._peer._honcho._async_http_client.post(
            routes.peer_sessions_list(self._peer.workspace_id, self._peer.id),
            body={"filters": filters} if filters else None,
            query=query,
        )

        def transform(session: SessionResponse) -> Session:
            return Session(
                session.id,
                self._peer._honcho,
                metadata=session.metadata,
                configuration=SessionConfiguration.model_validate(
                    session.configuration.model_dump()
                ),
                created_at=session.created_at,
                uid=session.uid,
                is_active=session.is_active,
            )

        async def fetch_next(next_page: int) -> AsyncPage[SessionResponse, Session]:
            next_query: dict[str, Any] = {"page": next_page, "size": size}
            if reverse:
                next_query["reverse"] = "true"
            next_data = await self._peer._honcho._async_http_client.post(
                routes.peer_sessions_list(self._peer.workspace_id, self._peer.id),
                body={"filters": filters} if filters else None,
                query=next_query,
            )
            return AsyncPage(
                next_data, SessionResponse, transform, fetch_next, fetch_cursor
            )

        async def fetch_cursor(cursor: str) -> dict[str, Any]:
            return await self._peer._honcho._async_http_client.post(
                routes.peer_sessions_list(self._peer.workspace_id, self._peer.id),
                body={"filters": filters} if filters else None,
                query=cursor_query(query, cursor),
            )

        return AsyncPage(data, SessionResponse, transform, fetch_next, fetch_cursor)

    @validate_call
    async def search(
        self,
        query: str = Field(..., min_length=1, description="The search query to use"),
        filters: dict[str, object] | None = Field(
            None, description="Filters to scope the search"
        ),
        limit: int = Field(
            default=10, ge=1, le=100, description="Number of results to return"
        ),
    ) -> list[Message]:
        """Search across all messages with this peer as author asynchronously."""
        await self._peer._honcho._ensure_workspace_async()
        data = await self._peer._honcho._async_http_client.post(
            routes.peer_search(self._peer.workspace_id, self._peer.id),
            body={"query": query, "filters": filters, "limit": limit},
        )
        return [
            Message.from_api_response(MessageResponse.model_validate(item))
            for item in data
        ]

    @validate_call(config=ConfigDict(arbitrary_types_allowed=True))
    async def get_card(
        self,
        target: str | PeerBase | None = None,
    ) -> list[str] | None:
        """Get the peer card asynchronously."""
        await self._peer._honcho._ensure_workspace_async()
        target_id = resolve_id(target)

        query = {"target": target_id} if target_id else None
        data = await self._peer._honcho._async_http_client.get(
            routes.peer_card(self._peer.workspace_id, self._peer.id),
            query=query,
        )
        response = PeerCardResponse.model_validate(data)
        return response.peer_card

    async def card(
        self,
        target: str | PeerBase | None = None,
    ) -> list[str] | None:
        """Deprecated: use get_card() instead."""

        warnings.warn(
            "card() is deprecated, use get_card() instead",
            DeprecationWarning,
            stacklevel=2,
        )
        return await self.get_card(target=target)

    @validate_call(config=ConfigDict(arbitrary_types_allowed=True))
    async def set_card(
        self,
        peer_card: list[str],
        target: str | PeerBase | None = None,
    ) -> list[str] | None:
        """
        Set the peer card for this peer.

        Makes an API call to set the peer card. If a target is provided, sets this
        peer's local card of the target peer.

        Args:
            peer_card: A list of strings to set as the peer card.
            target: Optional target peer for local card. If provided, sets this
                    peer's card of the target peer. Can be a Peer object or peer ID string.

        Returns:
            A list of strings representing the updated peer card, or None if none is available
        """
        await self._peer._honcho._ensure_workspace_async()
        target_id = resolve_id(target)

        query = {"target": target_id} if target_id else None
        data = await self._peer._honcho._async_http_client.put(
            routes.peer_card(self._peer.workspace_id, self._peer.id),
            body={"peer_card": peer_card},
            query=query,
        )
        response = PeerCardResponse.model_validate(data)
        return response.peer_card

    @validate_call(config=ConfigDict(arbitrary_types_allowed=True))
    async def representation(
        self,
        session: str | SessionBase | None = None,
        target: str | PeerBase | None = None,
        search_query: str | None = None,
        search_top_k: int | None = Field(None, ge=1, le=100),
        search_max_distance: float | None = Field(None, ge=0.0, le=1.0),
        include_most_frequent: bool | None = None,
        max_conclusions: int | None = Field(None, ge=1, le=100),
        *,
        scope: str | ScopeBase | Sequence[str | ScopeBase] | None = None,
        sessions: Sequence[str | SessionBase] | None = None,
    ) -> str:
        """Get a subset of the representation of the peer asynchronously.

        See Peer.representation for parameter details, including the depth caveat
        on ``sessions``.
        """
        await self._peer._honcho._ensure_workspace_async()
        session_id = resolve_id(session)
        target_id = resolve_id(target)

        body: dict[str, Any] = scope_recall_fields(
            scope=scope, sessions=sessions, session_id=session_id
        )
        if session_id:
            body["session_id"] = session_id
        if target_id:
            body["target"] = target_id
        if search_query is not None:
            body["search_query"] = search_query
        if search_top_k is not None:
            body["search_top_k"] = search_top_k
        if search_max_distance is not None:
            body["search_max_distance"] = search_max_distance
        if include_most_frequent is not None:
            body["include_most_frequent"] = include_most_frequent
        if max_conclusions is not None:
            body["max_conclusions"] = max_conclusions

        data = await self._peer._honcho._async_http_client.post(
            routes.peer_representation(self._peer.workspace_id, self._peer.id),
            body=body,
        )
        response = RepresentationResponse.model_validate(data)
        return response.representation

    @validate_call(config=ConfigDict(arbitrary_types_allowed=True))
    async def context(
        self,
        target: str | PeerBase | None = None,
        search_query: str | None = None,
        search_top_k: int | None = Field(None, ge=1, le=100),
        search_max_distance: float | None = Field(None, ge=0.0, le=1.0),
        include_most_frequent: bool | None = None,
        max_conclusions: int | None = Field(None, ge=1, le=100),
    ) -> PeerContextResponse:
        """Get context for this peer asynchronously."""
        await self._peer._honcho._ensure_workspace_async()
        target_id = resolve_id(target)

        query: dict[str, Any] = {}
        if target_id:
            query["target"] = target_id
        if search_query is not None:
            query["search_query"] = search_query
        if search_top_k is not None:
            query["search_top_k"] = search_top_k
        if search_max_distance is not None:
            query["search_max_distance"] = search_max_distance
        if include_most_frequent is not None:
            query["include_most_frequent"] = include_most_frequent
        if max_conclusions is not None:
            query["max_conclusions"] = max_conclusions

        data = await self._peer._honcho._async_http_client.get(
            routes.peer_context(self._peer.workspace_id, self._peer.id),
            query=query if query else None,
        )
        return PeerContextResponse.model_validate(data)


class SessionAio(AsyncMetadataConfigMixin):
    """
    Async view of a Session.

    Access via `session.aio`. Provides async versions of all Session methods.
    Shares state with the parent Session instance.
    """

    __slots__: ClassVar[tuple[str, ...]] = ("_session",)
    _session: "Session"

    def __init__(self, session: "Session") -> None:
        self._session = session

    # AsyncMetadataConfigMixin implementation
    def _get_async_http_client(self):
        return self._session._honcho._async_http_client

    def _get_fetch_route(self) -> str:
        return routes.sessions(self._session.workspace_id)

    def _get_update_route(self) -> str:
        return routes.session(self._session.workspace_id, self._session.id)

    def _get_fetch_body(self) -> dict[str, Any]:
        return {"id": self._session.id}

    def _parse_response(
        self, data: dict[str, Any]
    ) -> tuple[dict[str, object], dict[str, object]]:
        session = SessionResponse.model_validate(data)
        # Return configuration as dict for mixin compatibility
        return session.metadata or {}, session.configuration.model_dump(
            exclude_none=True
        )

    def _set_metadata(self, metadata: dict[str, object]) -> None:
        self._session._metadata = metadata

    def _set_configuration(self, configuration: dict[str, object]) -> None:
        # Convert dict to typed configuration
        self._session._configuration = SessionConfiguration.model_validate(
            configuration
        )

    def _get_metadata(self) -> dict[str, object]:
        return self._session._metadata or {}

    def _get_configuration(self) -> dict[str, object]:
        if self._session._configuration is None:
            return {}
        return self._session._configuration.model_dump(exclude_none=True)

    def _apply_session_response(self, session: SessionResponse) -> None:
        self._session._metadata = session.metadata or {}
        self._session._configuration = SessionConfiguration.model_validate(
            session.configuration.model_dump()
        )
        self._session._created_at = session.created_at
        self._session._uid = session.uid
        self._session._is_active = session.is_active

    async def get_metadata(self) -> dict[str, object]:
        """Get metadata from the server asynchronously."""
        await self._session._honcho._ensure_workspace_async()
        data = await self._get_async_http_client().post(
            self._get_fetch_route(), body=self._get_fetch_body()
        )
        session = SessionResponse.model_validate(data)
        self._apply_session_response(session)
        return self._get_metadata()

    async def get_configuration(self) -> SessionConfiguration:  # pyright: ignore[reportIncompatibleMethodOverride]
        """Get configuration from the server asynchronously."""
        await self._session._honcho._ensure_workspace_async()
        data = await self._get_async_http_client().post(
            self._get_fetch_route(), body=self._get_fetch_body()
        )
        session = SessionResponse.model_validate(data)
        self._apply_session_response(session)
        return self._session._configuration or SessionConfiguration()

    async def refresh(self) -> None:
        """Refresh cached metadata, configuration, and session status asynchronously."""
        await self._session._honcho._ensure_workspace_async()
        data = await self._get_async_http_client().post(
            self._get_fetch_route(), body=self._get_fetch_body()
        )
        session = SessionResponse.model_validate(data)
        self._apply_session_response(session)

    async def set_configuration(self, configuration: SessionConfiguration) -> None:  # pyright: ignore[reportIncompatibleMethodOverride]
        """Set configuration on the server asynchronously."""
        await self._get_async_http_client().put(
            self._get_update_route(),
            body={"configuration": configuration.model_dump(exclude_none=True)},
        )
        self._session._configuration = configuration

    async def add_peers(
        self,
        peers: str
        | PeerBase
        | tuple[str, SessionPeerConfig]
        | tuple[PeerBase, SessionPeerConfig]
        | list[PeerBase | str]
        | list[tuple[PeerBase | str, SessionPeerConfig]]
        | list[PeerBase | str | tuple[PeerBase | str, SessionPeerConfig]],
    ) -> None:
        """Add peers to this session asynchronously."""
        await self._session._honcho._ensure_workspace_async()
        await self._session._honcho._async_http_client.post(
            routes.session_peers(self._session.workspace_id, self._session.id),
            body=normalize_peers_to_dict(peers),
        )

    async def set_peers(
        self,
        peers: str
        | PeerBase
        | tuple[str, SessionPeerConfig]
        | tuple[PeerBase, SessionPeerConfig]
        | list[PeerBase | str]
        | list[tuple[PeerBase | str, SessionPeerConfig]]
        | list[PeerBase | str | tuple[PeerBase | str, SessionPeerConfig]],
    ) -> None:
        """Set the complete peer list for this session asynchronously."""
        await self._session._honcho._ensure_workspace_async()
        await self._session._honcho._async_http_client.put(
            routes.session_peers(self._session.workspace_id, self._session.id),
            body=normalize_peers_to_dict(peers),
        )

    async def remove_peers(
        self,
        peers: str | PeerBase | list[PeerBase | str],
    ) -> None:
        """Remove peers from this session asynchronously."""
        await self._session._honcho._ensure_workspace_async()
        if not isinstance(peers, list):
            peers = [peers]

        peer_ids = [peer if isinstance(peer, str) else peer.id for peer in peers]

        await self._session._honcho._async_http_client.delete(
            routes.session_peers(self._session.workspace_id, self._session.id),
            body=peer_ids,
        )

    async def peers(self) -> list[Peer]:
        """Get all peers in this session asynchronously."""
        await self._session._honcho._ensure_workspace_async()
        data: dict[str, Any] = await self._session._honcho._async_http_client.get(
            routes.session_peers(self._session.workspace_id, self._session.id)
        )

        peers_data: list[Any] = data.get("items", [])
        return [
            Peer(p.id, self._session._honcho, uid=p.uid, merged_into=p.merged_into)
            for p in (PeerResponse.model_validate(peer) for peer in peers_data)
        ]

    async def get_peer_configuration(self, peer: str | PeerBase) -> SessionPeerConfig:
        """Get the configuration for a peer in this session asynchronously."""
        await self._session._honcho._ensure_workspace_async()
        peer_id = peer if isinstance(peer, str) else peer.id
        data = await self._session._honcho._async_http_client.get(
            routes.session_peer_config(
                self._session.workspace_id, self._session.id, peer_id
            )
        )
        return SessionPeerConfig(
            observe_others=data.get("observe_others"),
            observe_me=data.get("observe_me"),
        )

    async def set_peer_configuration(
        self, peer: str | PeerBase, configuration: SessionPeerConfig
    ) -> None:
        """Set the configuration for a peer in this session asynchronously."""
        await self._session._honcho._ensure_workspace_async()
        peer_id = peer if isinstance(peer, str) else peer.id
        body: dict[str, Any] = {}
        if configuration.observe_others is not None:
            body["observe_others"] = configuration.observe_others
        if configuration.observe_me is not None:
            body["observe_me"] = configuration.observe_me
        if configuration.joined_at is not None:
            body["joined_at"] = configuration.joined_at.isoformat()

        await self._session._honcho._async_http_client.put(
            routes.session_peer_config(
                self._session.workspace_id, self._session.id, peer_id
            ),
            body=body,
        )

    @validate_call
    async def add_messages(
        self,
        messages: MessageCreateParams | list[MessageCreateParams] = Field(
            ..., description="Messages to add to the session"
        ),
    ) -> list[Message]:
        """Add one or more messages to this session asynchronously."""
        await self._session._honcho._ensure_workspace_async()
        if not isinstance(messages, list):
            messages = [messages]

        messages_data = [
            msg.model_dump(mode="json", exclude_none=True) for msg in messages
        ]

        data = await self._session._honcho._async_http_client.post(
            routes.messages(self._session.workspace_id, self._session.id),
            body={"messages": messages_data},
        )
        return [
            Message.from_api_response(MessageResponse.model_validate(msg))
            for msg in data
        ]

    async def messages(
        self,
        *,
        filters: dict[str, object] | None = None,
        page: int = 1,
        size: int = 50,
        reverse: bool = False,
    ) -> AsyncPage[MessageResponse, Message]:
        """Get messages from this session asynchronously."""
        await self._session._honcho._ensure_workspace_async()
        query: dict[str, Any] = {"page": page, "size": size}
        if reverse:
            query["reverse"] = "true"
        data = await self._session._honcho._async_http_client.post(
            routes.messages_list(self._session.workspace_id, self._session.id),
            body={"filters": filters} if filters else None,
            query=query,
        )

        def transform(response: MessageResponse) -> Message:
            return Message.from_api_response(response)

        async def fetch_next(next_page: int) -> AsyncPage[MessageResponse, Message]:
            next_query: dict[str, Any] = {"page": next_page, "size": size}
            if reverse:
                next_query["reverse"] = "true"
            next_data = await self._session._honcho._async_http_client.post(
                routes.messages_list(self._session.workspace_id, self._session.id),
                body={"filters": filters} if filters else None,
                query=next_query,
            )
            return AsyncPage(
                next_data, MessageResponse, transform, fetch_next, fetch_cursor
            )

        async def fetch_cursor(cursor: str) -> dict[str, Any]:
            return await self._session._honcho._async_http_client.post(
                routes.messages_list(self._session.workspace_id, self._session.id),
                body={"filters": filters} if filters else None,
                query=cursor_query(query, cursor),
            )

        return AsyncPage(data, MessageResponse, transform, fetch_next, fetch_cursor)

    @overload
    async def delete(self, *, dry_run: Literal[False] = False) -> None: ...

    @overload
    async def delete(self, *, dry_run: Literal[True]) -> DeletionPreview: ...

    async def delete(self, *, dry_run: bool = False) -> DeletionPreview | None:
        """Delete this session asynchronously. See `Session.delete()`."""
        if dry_run:
            return await preview_deletion_async(
                self._session._honcho._async_http_client,
                routes.session(self._session.workspace_id, self._session.id),
            )
        await self._session._honcho._ensure_workspace_async()
        await self._session._honcho._async_http_client.delete(
            routes.session(self._session.workspace_id, self._session.id)
        )

    async def clone(self, *, message_id: str | None = None) -> Session:
        """Clone this session asynchronously."""
        await self._session._honcho._ensure_workspace_async()
        query: dict[str, Any] = {}
        if message_id is not None:
            query["message_id"] = message_id

        data = await self._session._honcho._async_http_client.post(
            routes.session_clone(self._session.workspace_id, self._session.id),
            query=query if query else None,
        )
        cloned = SessionResponse.model_validate(data)
        return Session(
            cloned.id,
            self._session._honcho,
            metadata=cloned.metadata,
            configuration=cloned.configuration,
            created_at=cloned.created_at,
            uid=cloned.uid,
            is_active=cloned.is_active,
        )

    @validate_call(config=ConfigDict(arbitrary_types_allowed=True))
    async def context(
        self,
        *,
        summary: bool = True,
        tokens: int | None = Field(
            None, gt=0, description="Maximum number of tokens to include in the context"
        ),
        peer_target: str | None = Field(
            None,
            description="A peer ID to get context for.",
        ),
        search_query: str | Message | None = Field(
            None,
            description="A query string (or Message object) used to fetch semantically relevant conclusions.",
        ),
        peer_perspective: str | None = Field(
            None,
            description="A peer ID to get context from the perspective of.",
        ),
        scope: str | ScopeBase | None = Field(
            None,
            description="A scope to use as the perspective source instead of a peer.",
        ),
        sessions: Sequence[str | SessionBase] | None = Field(
            None,
            description="An allowlist of sessions confining `peer_target`'s representation to that set. This session must be one of them.",
        ),
        limit_to_session: bool = Field(
            False,
            description="Whether to limit the representation to this session only.",
        ),
        search_top_k: int | None = Field(
            None,
            ge=1,
            le=100,
            description="Number of semantically relevant facts to return.",
        ),
        search_max_distance: float | None = Field(
            None,
            ge=0.0,
            le=1.0,
            description="Maximum semantic distance for search results (0.0-1.0).",
        ),
        include_most_frequent: bool | None = Field(
            None,
            description="Whether to include the most frequent conclusions in the representation.",
        ),
        max_conclusions: int | None = Field(
            None,
            ge=1,
            le=100,
            description="Maximum number of conclusions to include in the representation.",
        ),
    ) -> SessionContext:
        """Get optimized context for this session asynchronously.

        See Session.context for parameter details, including the depth caveat on
        ``sessions``.
        """
        await self._session._honcho._ensure_workspace_async()
        if peer_target is None and peer_perspective is not None:
            raise ValueError(
                "You must provide a `peer_target` when `peer_perspective` is provided"
            )

        if peer_target is None and search_query is not None:
            raise ValueError(
                "You must provide a `peer_target` when `search_query` is provided"
            )

        search_query_text = (
            search_query.content if isinstance(search_query, Message) else search_query
        )

        query: dict[str, Any] = {
            "summary": summary,
            "limit_to_session": limit_to_session,
            **scope_context_fields(
                scope=scope,
                sessions=sessions,
                peer_target=peer_target,
                peer_perspective=peer_perspective,
                limit_to_session=limit_to_session,
            ),
        }
        if tokens is not None:
            query["tokens"] = tokens
        if search_query_text is not None:
            query["search_query"] = search_query_text
        if peer_target is not None:
            query["peer_target"] = peer_target
        if peer_perspective is not None:
            query["peer_perspective"] = peer_perspective
        if search_top_k is not None:
            query["search_top_k"] = search_top_k
        if search_max_distance is not None:
            query["search_max_distance"] = search_max_distance
        if include_most_frequent is not None:
            query["include_most_frequent"] = include_most_frequent
        if max_conclusions is not None:
            query["max_conclusions"] = max_conclusions

        data = await self._session._honcho._async_http_client.get(
            routes.session_context(self._session.workspace_id, self._session.id),
            query=query,
        )

        session_summary = None
        if data.get("summary"):
            s = data["summary"]
            session_summary = Summary(
                content=s["content"],
                message_id=s["message_id"],
                summary_type=s["summary_type"],
                created_at=s["created_at"],
                token_count=s["token_count"],
            )

        messages = [
            Message.from_api_response(MessageResponse.model_validate(msg))
            for msg in data.get("messages", [])
        ]

        return SessionContext(
            session_id=self._session.id,
            messages=messages,
            summary=session_summary,
            peer_representation=str(data.get("peer_representation"))
            if data.get("peer_representation")
            else None,
            peer_card=data.get("peer_card"),
        )

    async def summaries(self) -> SessionSummaries:
        """Get available summaries for this session asynchronously."""
        await self._session._honcho._ensure_workspace_async()
        data = await self._session._honcho._async_http_client.get(
            routes.session_summaries(self._session.workspace_id, self._session.id)
        )

        short_summary = None
        if data.get("short_summary"):
            s = data["short_summary"]
            short_summary = Summary(
                content=s["content"],
                message_id=s["message_id"],
                summary_type=s["summary_type"],
                created_at=s["created_at"],
                token_count=s["token_count"],
            )

        long_summary = None
        if data.get("long_summary"):
            s = data["long_summary"]
            long_summary = Summary(
                content=s["content"],
                message_id=s["message_id"],
                summary_type=s["summary_type"],
                created_at=s["created_at"],
                token_count=s["token_count"],
            )

        return SessionSummaries(
            id=data.get("id") or self._session.id,
            short_summary=short_summary,
            long_summary=long_summary,
        )

    @validate_call
    async def search(
        self,
        query: str = Field(..., min_length=1, description="The search query to use"),
        filters: dict[str, object] | None = Field(
            None, description="Filters to scope the search"
        ),
        limit: int = Field(
            default=10, ge=1, le=100, description="Number of results to return"
        ),
    ) -> list[Message]:
        """Search for messages in this session asynchronously."""
        await self._session._honcho._ensure_workspace_async()
        data = await self._session._honcho._async_http_client.post(
            routes.session_search(self._session.workspace_id, self._session.id),
            body={"query": query, "filters": filters, "limit": limit},
        )
        return [
            Message.from_api_response(MessageResponse.model_validate(msg))
            for msg in data
        ]

    @validate_call(config=ConfigDict(arbitrary_types_allowed=True))
    async def upload_file(
        self,
        file: tuple[str, bytes, str] | tuple[str, Any, str] | Any = Field(
            ...,
            description="File to upload. Can be a file object, (filename, bytes, content_type) tuple, or (filename, fileobj, content_type) tuple.",
        ),
        peer: str | PeerBase = Field(
            ..., description="The peer creating the messages (ID string or Peer object)"
        ),
        metadata: dict[str, object] | None = Field(
            None,
            description="Optional metadata dictionary to associate with the messages",
        ),
        configuration: dict[str, Any] | None = Field(
            None,
            description="Optional configuration dictionary to associate with the messages",
        ),
        created_at: str | datetime | None = Field(
            None,
            description="Optional created-at timestamp for the messages.",
        ),
    ) -> list[Message]:
        """Upload file to create message(s) in this session asynchronously."""
        await self._session._honcho._ensure_workspace_async()
        filename, content_bytes, content_type = prepare_file_for_upload(file)
        resolved_peer_id = peer if isinstance(peer, str) else peer.id

        data_dict: dict[str, str] = {"peer_id": resolved_peer_id}
        if metadata is not None:
            data_dict["metadata"] = json.dumps(metadata)
        if configuration is not None:
            data_dict["configuration"] = json.dumps(configuration)
        created_at_iso = datetime_to_iso(created_at)
        if created_at_iso is not None:
            data_dict["created_at"] = created_at_iso

        response = await self._session._honcho._async_http_client.upload(
            routes.messages_upload(self._session.workspace_id, self._session.id),
            files={"file": (filename, content_bytes, content_type)},
            data=data_dict,
        )

        return [
            Message.from_api_response(MessageResponse.model_validate(msg))
            for msg in response
        ]

    @validate_call(config=ConfigDict(arbitrary_types_allowed=True))
    async def representation(
        self,
        peer: str | PeerBase,
        *,
        target: str | PeerBase | None = None,
        search_query: str | None = None,
        search_top_k: int | None = Field(None, ge=1, le=100),
        search_max_distance: float | None = Field(None, ge=0.0, le=1.0),
        include_most_frequent: bool | None = None,
        max_conclusions: int | None = Field(None, ge=1, le=100),
    ) -> str:
        """Get a subset of the representation of the peer in this session asynchronously."""
        await self._session._honcho._ensure_workspace_async()
        peer_id = resolve_id(peer)
        target_id = resolve_id(target)

        query: dict[str, Any] = {"session_id": self._session.id}
        if target_id:
            query["target"] = target_id
        if search_query is not None:
            query["search_query"] = search_query
        if search_top_k is not None:
            query["search_top_k"] = search_top_k
        if search_max_distance is not None:
            query["search_max_distance"] = search_max_distance
        if include_most_frequent is not None:
            query["include_most_frequent"] = include_most_frequent
        if max_conclusions is not None:
            query["max_conclusions"] = max_conclusions

        data = await self._session._honcho._async_http_client.post(
            routes.peer_representation(self._session.workspace_id, peer_id),
            body=query,
        )
        response = RepresentationResponse.model_validate(data)
        return response.representation

    async def queue_status(
        self,
        observer: str | PeerBase | None = None,
        sender: str | PeerBase | None = None,
    ) -> QueueStatusResponse:
        """Get the queue processing status for this session asynchronously."""
        await self._session._honcho._ensure_workspace_async()
        resolved_observer_id = resolve_id(observer)
        resolved_sender_id = resolve_id(sender)

        query: dict[str, Any] = {"session_id": self._session.id}
        if resolved_observer_id:
            query["observer_id"] = resolved_observer_id
        if resolved_sender_id:
            query["sender_id"] = resolved_sender_id

        data = await self._session._honcho._async_http_client.get(
            routes.workspace_queue_status(self._session.workspace_id),
            query=query,
        )
        return QueueStatusResponse.model_validate(data)

    async def get_receipt(self, receipt_id: str) -> WriteReceipt:
        """Get the write receipt of a message write in this session asynchronously.

        Args:
            receipt_id: The receipt's ID, from a message the write returned

        Raises:
            NotFoundError: No such receipt in this session, or it has expired
        """
        await self._session._honcho._ensure_workspace_async()
        data = await self._session._honcho._async_http_client.get(
            routes.session_receipt(
                self._session.workspace_id, self._session.id, receipt_id
            )
        )
        return WriteReceipt.model_validate(data)

    async def wait_for_receipt(
        self, receipt_id: str, timeout: float = 60.0
    ) -> WriteReceipt:
        """Wait until a write's background work has ended, asynchronously.

        Same as Session.wait_for_receipt: polls until the status is no longer
        ``pending`` and returns the last receipt read, still ``pending`` if the
        timeout passed first.
        """
        deadline = time.monotonic() + timeout
        delay = RECEIPT_POLL_INITIAL_SECONDS
        while True:
            receipt = await self.get_receipt(receipt_id)
            remaining = deadline - time.monotonic()
            if receipt.status != "pending" or remaining <= 0:
                return receipt
            await asyncio.sleep(min(delay, remaining))
            delay = min(delay * 2, RECEIPT_POLL_MAX_SECONDS)

    async def get_message(self, message_id: str) -> Message:
        """Get a single message by ID from this session asynchronously.

        Args:
            message_id: The ID of the message to retrieve

        Returns:
            The Message object
        """
        await self._session._honcho._ensure_workspace_async()
        data = await self._session._honcho._async_http_client.get(
            routes.message(self._session.workspace_id, self._session.id, message_id)
        )
        return Message.from_api_response(MessageResponse.model_validate(data))

    @validate_call(config=ConfigDict(arbitrary_types_allowed=True))
    async def update_message(
        self,
        message: Message | str = Field(
            ..., description="The Message object or message ID to update"
        ),
        metadata: dict[str, object] = Field(
            ..., description="The metadata to update for the message"
        ),
    ) -> Message:
        """Update message metadata in this session asynchronously."""
        await self._session._honcho._ensure_workspace_async()
        message_id = message.id if isinstance(message, Message) else message

        data = await self._session._honcho._async_http_client.put(
            routes.message(self._session.workspace_id, self._session.id, message_id),
            body={"metadata": metadata},
        )
        return Message.from_api_response(MessageResponse.model_validate(data))


async def _aget_conclusion(honcho: "Honcho", conclusion_id: str) -> Conclusion:
    await honcho._ensure_workspace_async()
    data = await honcho._async_http_client.get(
        routes.conclusion(honcho.workspace_id, conclusion_id)
    )
    return Conclusion.from_api_response(ConclusionResponse.model_validate(data))


async def _aget_many_conclusions(
    honcho: "Honcho",
    conclusion_ids: list[str],
    extra_filters: dict[str, Any] | None = None,
) -> list[Conclusion]:
    if not conclusion_ids:
        return []
    await honcho._ensure_workspace_async()
    conclusions: list[Conclusion] = []
    for start in range(0, len(conclusion_ids), _LIST_PAGE_CAP):
        chunk = conclusion_ids[start : start + _LIST_PAGE_CAP]
        filters: dict[str, Any] = {"id": {"in": chunk}, **(extra_filters or {})}
        data = await honcho._async_http_client.post(
            routes.conclusions_list(honcho.workspace_id),
            body={"filters": filters},
            query={"page": 1, "size": len(chunk)},
        )
        conclusions.extend(
            Conclusion.from_api_response(ConclusionResponse.model_validate(item))
            for item in data.get("items", [])
        )
    return conclusions


async def _alist_conclusions(
    honcho: "Honcho",
    filters: dict[str, Any] | None,
    *,
    page: int,
    size: int,
    reverse: bool,
) -> AsyncPage[ConclusionResponse, Conclusion]:
    await honcho._ensure_workspace_async()
    body: dict[str, Any] | None = {"filters": filters} if filters else None
    query: dict[str, Any] = {"page": page, "size": size}
    if reverse:
        query["reverse"] = "true"
    data = await honcho._async_http_client.post(
        routes.conclusions_list(honcho.workspace_id),
        body=body,
        query=query,
    )

    def transform(response: ConclusionResponse) -> Conclusion:
        return Conclusion.from_api_response(response)

    async def fetch_next(
        next_page: int,
    ) -> AsyncPage[ConclusionResponse, Conclusion]:
        next_query: dict[str, Any] = {"page": next_page, "size": size}
        if reverse:
            next_query["reverse"] = "true"
        next_data = await honcho._async_http_client.post(
            routes.conclusions_list(honcho.workspace_id),
            body=body,
            query=next_query,
        )
        return AsyncPage(
            next_data, ConclusionResponse, transform, fetch_next, fetch_cursor
        )

    async def fetch_cursor(cursor: str) -> dict[str, Any]:
        return await honcho._async_http_client.post(
            routes.conclusions_list(honcho.workspace_id),
            body=body,
            query=cursor_query(query, cursor),
        )

    return AsyncPage(data, ConclusionResponse, transform, fetch_next, fetch_cursor)


class WorkspaceConclusionsAio:
    """Async view of workspace-wide conclusions. Access via ``honcho.aio.conclusions``."""

    __slots__: ClassVar[tuple[str, ...]] = ("_workspace",)
    _workspace: "WorkspaceConclusions"

    def __init__(self, workspace: "WorkspaceConclusions") -> None:
        self._workspace = workspace

    async def list(
        self,
        page: int = 1,
        size: int = 50,
        *,
        filters: dict[str, Any] | None = None,
        reverse: bool = False,
    ) -> AsyncPage[ConclusionResponse, Conclusion]:
        """List conclusions in this workspace asynchronously."""
        return await _alist_conclusions(
            self._workspace._honcho, filters, page=page, size=size, reverse=reverse
        )

    async def get(self, conclusion_id: str) -> Conclusion:
        """Get a single conclusion by ID, anywhere in the workspace."""
        return await _aget_conclusion(self._workspace._honcho, conclusion_id)

    async def get_many(self, conclusion_ids: list[str]) -> list[Conclusion]:
        """Get multiple conclusions by ID. Missing IDs are omitted."""
        return await _aget_many_conclusions(self._workspace._honcho, conclusion_ids)


class ConclusionsViewAio:
    """
    Async view of a ConclusionsView.

    Access via `view.aio`. Provides async versions of all ConclusionsView methods.
    Shares state with the parent ConclusionsView instance.
    """

    __slots__: ClassVar[tuple[str, ...]] = ("_view",)
    _view: "ConclusionsView"

    def __init__(self, view: "ConclusionsView") -> None:
        self._view = view

    async def list(
        self,
        page: int = 1,
        size: int = 50,
        session: str | SessionBase | None = None,
        *,
        filters: dict[str, Any] | None = None,
        reverse: bool = False,
    ) -> AsyncPage[ConclusionResponse, Conclusion]:
        """List conclusions in this scope asynchronously.

        Pass ``filters`` to add criteria merged with this scope's
        observer/observed (and session, if given) — e.g.
        ``{"level": "explicit"}`` to get only conclusions extracted directly
        from messages (i.e. not derived during dreaming). See
        https://honcho.dev/docs/v3/documentation/features/advanced/using-filters
        """
        _reject_reserved_filter_keys(
            filters, _VIEW_RESERVED + ("session", "session_id")
        )
        resolved_session_id = resolve_id(session)
        filters = {
            "observer_id": self._view.observer,
            "observed_id": self._view.observed,
            **({"session_id": resolved_session_id} if resolved_session_id else {}),
            **(filters or {}),
        }
        return await _alist_conclusions(
            self._view._honcho, filters, page=page, size=size, reverse=reverse
        )

    async def query(
        self,
        query: str,
        top_k: int = 10,
        distance: float | None = None,
        *,
        filters: dict[str, Any] | None = None,
    ) -> list[Conclusion]:
        """Semantic search for conclusions asynchronously.

        Args:
            query: The search query string
            top_k: Maximum number of results to return
            distance: Maximum cosine distance threshold (0.0-1.0)
            filters: Optional dictionary of additional filter criteria, merged
                with this scope's observer/observed (e.g. ``{"level": "deductive"}``).
        """
        _reject_reserved_filter_keys(filters, _VIEW_RESERVED)
        await self._view._honcho._ensure_workspace_async()
        filters = {
            "observer_id": self._view.observer,
            "observed_id": self._view.observed,
            **(filters or {}),
        }

        body: dict[str, Any] = {
            "query": query,
            "top_k": top_k,
            "filters": filters,
        }
        if distance is not None:
            body["distance"] = distance

        data = await self._view._honcho._async_http_client.post(
            routes.conclusions_query(self._view.workspace_id),
            body=body,
        )
        return [
            Conclusion.from_api_response(ConclusionResponse.model_validate(item))
            for item in data
        ]

    async def get(self, conclusion_id: str) -> Conclusion:
        """Get a single conclusion by ID asynchronously.

        Returns:
            The Conclusion object, including its attribution fields
            (`source_ids`, `source_message_ids`, `times_derived`)

        Raises:
            NotFoundError: If no conclusion with the given ID exists in this
                observer/observed pair. Use ``honcho.aio.conclusions.get`` for a
                workspace-wide lookup.
        """
        return _require_view(
            await _aget_conclusion(self._view._honcho, conclusion_id),
            self._view.observer,
            self._view.observed,
        )

    async def get_many(self, conclusion_ids: list[str]) -> list[Conclusion]:
        """Get multiple conclusions by ID in a single call asynchronously.

        Useful for resolving a derived conclusion's premises: pass its
        ``source_ids`` to fetch all of them at once instead of one
        ``get()`` per ID.

        Returns:
            The matching Conclusion objects. IDs that don't exist are
            omitted, so the result may be shorter than the input (order
            is not guaranteed to match the input either).
        """
        return await _aget_many_conclusions(
            self._view._honcho,
            conclusion_ids,
            extra_filters={
                "observer_id": self._view.observer,
                "observed_id": self._view.observed,
            },
        )

    async def derived(
        self,
        conclusion_id: str,
        page: int = 1,
        size: int = 50,
        *,
        reverse: bool = False,
    ) -> AsyncPage[ConclusionResponse, Conclusion]:
        """Get the conclusions derived from the given conclusion asynchronously.

        Returns the conclusions that list ``conclusion_id`` in their
        ``source_ids``, traversing the reasoning tree upward
        (source -> derived).

        Args:
            conclusion_id: The ID of the source conclusion
            page: Page number to fetch. Default: 1.
            size: Number of results per page. Default: 50.
            reverse: If True, reverses the default newest-first ordering.

        Equivalent to ``list`` with
        ``{"source_ids": {"contains": conclusion_id}}``, restricted to this
        observer/observed pair. An unknown ``conclusion_id`` yields an empty
        page rather than an error.

        Returns:
            Paginated response containing Conclusion objects
        """
        return await _alist_conclusions(
            self._view._honcho,
            {
                "source_ids": {"contains": conclusion_id},
                "observer_id": self._view.observer,
                "observed_id": self._view.observed,
            },
            page=page,
            size=size,
            reverse=reverse,
        )

    @overload
    async def delete(
        self, conclusion_id: str, *, dry_run: Literal[False] = False
    ) -> None: ...

    @overload
    async def delete(
        self, conclusion_id: str, *, dry_run: Literal[True]
    ) -> DeletionPreview: ...

    async def delete(
        self, conclusion_id: str, *, dry_run: bool = False
    ) -> DeletionPreview | None:
        """Delete a conclusion asynchronously. See `ConclusionsView.delete()`."""
        if dry_run:
            return await preview_deletion_async(
                self._view._honcho._async_http_client,
                routes.conclusion(self._view.workspace_id, conclusion_id),
            )
        await self._view._honcho._ensure_workspace_async()
        await self._view._honcho._async_http_client.delete(
            routes.conclusion(self._view.workspace_id, conclusion_id)
        )

    async def create(
        self,
        conclusions: list[ConclusionCreateParams | dict[str, Any]],
    ) -> list[Conclusion]:
        """Create conclusions in this scope asynchronously."""
        await self._view._honcho._ensure_workspace_async()

        def build_conclusion_payload(
            item: ConclusionCreateParams | dict[str, Any],
        ) -> dict[str, Any]:
            """Build a single conclusion create payload."""
            payload: dict[str, Any] = {
                "observer_id": self._view.observer,
                "observed_id": self._view.observed,
            }
            if isinstance(item, ConclusionCreateParams):
                payload["content"] = item.content
                if item.session_id is not None:
                    payload["session_id"] = item.session_id
                return payload

            payload["content"] = item["content"]
            session_id = item.get("session_id")
            if session_id is not None:
                payload["session_id"] = session_id
            return payload

        conclusion_params = [build_conclusion_payload(c) for c in conclusions]

        data = await self._view._honcho._async_http_client.post(
            routes.conclusions(self._view.workspace_id),
            body={"conclusions": conclusion_params},
        )
        return [
            Conclusion.from_api_response(ConclusionResponse.model_validate(item))
            for item in data
        ]

    async def representation(
        self,
        search_query: str | None = None,
        search_top_k: int | None = None,
        search_max_distance: float | None = None,
        include_most_frequent: bool | None = None,
        max_conclusions: int | None = None,
    ) -> str:
        """Get the computed representation for this scope asynchronously."""
        await self._view._honcho._ensure_workspace_async()
        body: dict[str, Any] = {"target": self._view.observed}
        if search_query is not None:
            body["search_query"] = search_query
        if search_top_k is not None:
            body["search_top_k"] = search_top_k
        if search_max_distance is not None:
            body["search_max_distance"] = search_max_distance
        if include_most_frequent is not None:
            body["include_most_frequent"] = include_most_frequent
        if max_conclusions is not None:
            body["max_conclusions"] = max_conclusions

        data = await self._view._honcho._async_http_client.post(
            routes.peer_representation(self._view.workspace_id, self._view.observer),
            body=body,
        )
        response = RepresentationResponse.model_validate(data)
        return response.representation


class ScopeAio:
    """
    Async view of a Scope.

    Access via `scope.aio`. Provides async versions of all Scope methods.
    Shares state with the parent Scope instance.
    """

    __slots__: ClassVar[tuple[str, ...]] = ("_scope",)
    _scope: "Scope"

    def __init__(self, scope: "Scope") -> None:
        """Create an async view backed by a sync Scope."""
        self._scope = scope

    @validate_call(config=ConfigDict(arbitrary_types_allowed=True))
    async def add_sessions(self, sessions: Sequence[str | SessionBase]) -> None:
        """Add sessions to this scope asynchronously.

        See Scope.add_sessions for details, including the asynchronous backfill
        that sessions with existing messages trigger.
        """
        session_ids = resolve_scope_membership(sessions)
        await self._scope._honcho._ensure_workspace_async()
        await self._scope._honcho._async_http_client.post(
            routes.scope_sessions(self._scope.workspace_id, self._scope.id),
            body={"session_ids": session_ids},
        )

    @validate_call(config=ConfigDict(arbitrary_types_allowed=True))
    async def remove_sessions(self, sessions: Sequence[str | SessionBase]) -> None:
        """Remove sessions from this scope in one request, asynchronously.

        See Scope.remove_sessions for the all-or-nothing batch semantics.
        """
        session_ids = resolve_scope_membership(sessions)
        await self._scope._honcho._ensure_workspace_async()
        await self._scope._honcho._async_http_client.post(
            routes.scope_sessions_remove(self._scope.workspace_id, self._scope.id),
            body={"session_ids": session_ids},
        )

    @validate_call(config=ConfigDict(arbitrary_types_allowed=True))
    async def remove_session(self, session: str | SessionBase) -> None:
        """Remove a session from this scope asynchronously.

        See Scope.remove_session for details on the asynchronous reconciliation.
        """
        await self._scope._honcho._ensure_workspace_async()
        await self._scope._honcho._async_http_client.delete(
            routes.scope_session(
                self._scope.workspace_id, self._scope.id, resolve_scope_session(session)
            )
        )

    async def sessions(
        self,
        page: int = 1,
        size: int = 50,
        *,
        reverse: bool = False,
    ) -> AsyncPage[SessionResponse, Session]:
        """Get the sessions that are members of this scope asynchronously."""
        await self._scope._honcho._ensure_workspace_async()

        def query_for(next_page: int) -> dict[str, Any]:
            query: dict[str, Any] = {"page": next_page, "size": size}
            if reverse:
                query["reverse"] = "true"
            return query

        async def fetch(next_page: int) -> dict[str, Any]:
            return await self._scope._honcho._async_http_client.post(
                routes.scope_sessions_list(self._scope.workspace_id, self._scope.id),
                query=query_for(next_page),
            )

        async def fetch_cursor(cursor: str) -> dict[str, Any]:
            return await self._scope._honcho._async_http_client.post(
                routes.scope_sessions_list(self._scope.workspace_id, self._scope.id),
                query=cursor_query(query_for(page), cursor),
            )

        def transform(response: SessionResponse) -> Session:
            return Session(
                response.id,
                self._scope._honcho,
                metadata=response.metadata,
                configuration=response.configuration,
                created_at=response.created_at,
                uid=response.uid,
                is_active=response.is_active,
            )

        async def fetch_next(next_page: int) -> AsyncPage[SessionResponse, Session]:
            return AsyncPage(
                await fetch(next_page),
                SessionResponse,
                transform,
                fetch_next,
                fetch_cursor,
            )

        return AsyncPage(
            await fetch(page), SessionResponse, transform, fetch_next, fetch_cursor
        )

    async def status(self) -> dict[str, ScopeBackfillJob]:
        """Get the backfill/reconciliation progress for this scope asynchronously.

        See Scope.status for details.
        """
        await self._scope._honcho._ensure_workspace_async()
        data = await self._scope._honcho._async_http_client.get(
            routes.scope_status(self._scope.workspace_id, self._scope.id)
        )
        return ScopeStatusResponse.model_validate(data).backfill_status
