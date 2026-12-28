"""Find an existing workspace, session or peer without creating it.

``client.session(id)`` and ``client.peer(id)`` are get-or-create calls, and so
are ``get_metadata()`` and ``get_configuration()`` on a session or peer. A
command that only reads, or deletes, must not create the resource it was
asked about. The SDK also runs a get-or-create on the workspace before its
first workspace-scoped call, whatever that call is. These helpers look the resource up in its list instead, which
creates nothing, and return a handle built without a request.
"""

from __future__ import annotations

from typing import Any

from honcho import (
    AuthenticationError,
    Honcho,
    NotFoundError,
    Peer,
    PermissionDeniedError,
    Session,
)
from honcho.api_types import WorkspaceResponse

# The server's reserved prefix for scope peers (src/utils/scopes.py).
SCOPE_PEER_PREFIX = "scope."


def _find(page: Any, resource_id: str) -> Any | None:
    """The item with ``resource_id`` in ``page`` or the pages after it."""
    while page is not None:
        for item in page.items:
            if item.id == resource_id:
                return item
        page = page.get_next_page()
    return None


def existing_workspace(client: Honcho) -> WorkspaceResponse | None:
    """The client's workspace, or None when its existence could not be checked.

    The workspace is looked up in the workspace list, which needs an admin
    key. With any other key it is not checked, and the server answers the
    command's own request.

    Raises:
        NotFoundError: the workspace does not exist.
    """
    workspace_id = client.workspace_id
    try:
        page = client.workspaces(filters={"id": workspace_id})
        while page is not None:
            for workspace in page._raw_items:
                if workspace.id == workspace_id:
                    return workspace
            page = page.get_next_page()
    except (AuthenticationError, PermissionDeniedError):
        return None
    raise NotFoundError(f"Workspace '{workspace_id}' not found")


def never_create_workspace(client: Honcho) -> None:
    """Stop ``client`` from creating its workspace before its first request.

    Marks the workspace as already ensured, for the life of the client.
    ``_workspace_ensured`` is private to the SDK. If a later SDK drops it, this
    does nothing and a key that can't list workspaces may create one again;
    ``tests/sdk/test_workspace_ensured.py`` checks the flag in CI.
    """
    if hasattr(client, "_workspace_ensured"):
        client._workspace_ensured = True


def existing_session(client: Honcho, session_id: str) -> tuple[Session, bool]:
    """A handle on an existing session, and whether its existence was checked.

    With a key that can list the workspace's sessions, the session is looked
    up there: the handle carries its metadata and configuration, and a
    missing session raises ``NotFoundError``. A key scoped to a peer or a
    session cannot list them, so the session is not checked: the handle is
    bare, and the server answers the command's own request.

    Raises:
        NotFoundError: the session does not exist.
    """
    try:
        found = _find(client.sessions(filters={"id": session_id}), session_id)
    except (AuthenticationError, PermissionDeniedError):
        return Session(session_id, client), False
    if found is None:
        raise NotFoundError(f"Session '{session_id}' not found")
    return found, True


def existing_peer(client: Honcho, peer_id: str) -> tuple[Peer, bool]:
    """A handle on an existing peer, and whether its existence was checked.

    Like ``existing_session``, for peers. A scope peer (its ID starts with
    ``scope.``) is left out of the peer list, so it is not checked either.
    Nothing can create one by mistake: peer IDs sent to the API may not
    contain ``.``, so a get-or-create of a missing one fails.

    Raises:
        NotFoundError: the peer does not exist.
    """
    if peer_id.startswith(SCOPE_PEER_PREFIX):
        return Peer(peer_id, client), False
    try:
        found = _find(client.peers(filters={"id": peer_id}), peer_id)
    except (AuthenticationError, PermissionDeniedError):
        return Peer(peer_id, client), False
    if found is None:
        raise NotFoundError(f"Peer '{peer_id}' not found")
    return found, True
