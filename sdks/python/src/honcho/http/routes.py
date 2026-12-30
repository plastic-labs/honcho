"""API route constants for Honcho SDK."""

API_VERSION = "v3"


# Workspace routes
def workspaces() -> str:
    return f"/{API_VERSION}/workspaces"


def workspaces_list() -> str:
    return f"/{API_VERSION}/workspaces/list"


def workspace(workspace_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}"


def workspace_chat(workspace_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/chat"


def workspace_search(workspace_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/search"


def workspace_outline(workspace_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/outline"


def workspace_queue_status(workspace_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/queue/status"


def workspace_ingest(workspace_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/ingest"


def workspace_ingest_derive(workspace_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/ingest/derive"


def workspace_ingest_link(workspace_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/ingest/link"


def workspace_ingest_unlink(workspace_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/ingest/unlink"


def workspace_ingest_release(workspace_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/ingest/release"


def workspace_ingest_discard(workspace_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/ingest/discard"


def workspace_ingest_reset(workspace_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/ingest/reset"


def workspace_ingest_estimate(workspace_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/ingest/estimate"


def workspace_ingest_status(workspace_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/ingest/status"


def workspace_ingest_peers(workspace_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/ingest/peers"


def workspace_ingest_sessions(workspace_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/ingest/sessions"


def workspace_ingest_sync(
    workspace_id: str, source: str | None = None, source_instance: str | None = None
) -> str:
    base = f"/{API_VERSION}/workspaces/{workspace_id}/ingest/sync"
    if source is None or source_instance is None:
        return base
    return f"{base}/{source}/{source_instance}"


def workspace_ingest_suggestions(workspace_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/ingest/suggestions"


def workspace_ingest_suggestions_refresh(workspace_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/ingest/suggestions/refresh"


def workspace_ingest_suggestion(
    workspace_id: str, suggestion_id: str, action: str
) -> str:
    return (
        f"/{API_VERSION}/workspaces/{workspace_id}/ingest/suggestions/"
        + f"{suggestion_id}/{action}"
    )


def workspace_ingest_decisions(workspace_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/ingest/decisions"


def workspace_schedule_dream(workspace_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/schedule_dream"


def dreams_list(workspace_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/dreams/list"


def dream(workspace_id: str, run_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/dreams/{run_id}"


# Peer routes
def peers(workspace_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/peers"


def peers_list(workspace_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/peers/list"


def peer(workspace_id: str, peer_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/peers/{peer_id}"


def peer_chat(workspace_id: str, peer_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/peers/{peer_id}/chat"


def peer_representation(workspace_id: str, peer_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/peers/{peer_id}/representation"


def peer_card(workspace_id: str, peer_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/peers/{peer_id}/card"


def peer_context(workspace_id: str, peer_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/peers/{peer_id}/context"


def peer_search(workspace_id: str, peer_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/peers/{peer_id}/search"


def peer_sessions_list(workspace_id: str, peer_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/peers/{peer_id}/sessions"


# Session routes
def sessions(workspace_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/sessions"


def sessions_list(workspace_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/sessions/list"


def session(workspace_id: str, session_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/sessions/{session_id}"


def session_clone(workspace_id: str, session_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/sessions/{session_id}/clone"


def session_context(workspace_id: str, session_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/sessions/{session_id}/context"


def session_summaries(workspace_id: str, session_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/sessions/{session_id}/summaries"


def session_receipt(workspace_id: str, session_id: str, receipt_id: str) -> str:
    return (
        f"/{API_VERSION}/workspaces/{workspace_id}/sessions/{session_id}"
        f"/receipts/{receipt_id}"
    )


def session_search(workspace_id: str, session_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/sessions/{session_id}/search"


def session_peers(workspace_id: str, session_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/sessions/{session_id}/peers"


def session_peer_config(workspace_id: str, session_id: str, peer_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/sessions/{session_id}/peers/{peer_id}/config"


# Scope routes
def scopes(workspace_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/scopes"


def scopes_list(workspace_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/scopes/list"


def scope(workspace_id: str, scope_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/scopes/{scope_id}"


def scope_sessions(workspace_id: str, scope_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/scopes/{scope_id}/sessions"


def scope_sessions_remove(workspace_id: str, scope_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/scopes/{scope_id}/sessions/remove"


def scope_sessions_list(workspace_id: str, scope_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/scopes/{scope_id}/sessions/list"


def scope_session(workspace_id: str, scope_id: str, session_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/scopes/{scope_id}/sessions/{session_id}"


def scope_status(workspace_id: str, scope_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/scopes/{scope_id}/status"


# Message routes
def messages(workspace_id: str, session_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/sessions/{session_id}/messages"


def messages_list(workspace_id: str, session_id: str) -> str:
    return (
        f"/{API_VERSION}/workspaces/{workspace_id}/sessions/{session_id}/messages/list"
    )


def message(workspace_id: str, session_id: str, message_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/sessions/{session_id}/messages/{message_id}"


def messages_upload(workspace_id: str, session_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/sessions/{session_id}/messages/upload"


# Conclusion routes
def conclusions(workspace_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/conclusions"


def conclusions_list(workspace_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/conclusions/list"


def conclusions_query(workspace_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/conclusions/query"


def conclusion(workspace_id: str, conclusion_id: str) -> str:
    return f"/{API_VERSION}/workspaces/{workspace_id}/conclusions/{conclusion_id}"


# Server routes
def experimental() -> str:
    return f"/{API_VERSION}/experimental"
