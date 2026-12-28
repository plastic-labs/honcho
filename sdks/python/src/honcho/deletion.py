"""Delete previews: `dry_run` on a delete request, which counts what it would remove."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlsplit

from .api_types import DeletionPreview
from .http import AsyncHonchoHTTPClient, HonchoHTTPClient
from .http.exceptions import DeletionPerformedError, HonchoError, NotFoundError


_OPENAPI_PATH = "/openapi.json"


def _checks_for_us(base_url: str) -> bool:
    """Whether this is hosted Honcho, which refuses a dry run it can't honor."""
    host = urlsplit(base_url).hostname or ""
    return host == "honcho.dev" or host.endswith(".honcho.dev")


def _require_support(spec: Any) -> None:
    """Raise unless a server's OpenAPI spec lists `dry_run` on its deletes.

    An older server ignores the parameter and deletes.
    """
    try:
        delete = spec["paths"]["/v3/workspaces/{workspace_id}"]["delete"]
        supported = any(p["name"] == "dry_run" for p in delete["parameters"])
    except (KeyError, TypeError):
        supported = False
    if not supported:
        raise HonchoError(
            "This server doesn't support `dry_run`, and would have performed the"
            + " delete, so it wasn't sent. Nothing was deleted. Upgrade the server to preview deletes."
        )


def _parse(data: Any) -> DeletionPreview:
    if not isinstance(data, dict) or "would_delete" not in data:
        raise DeletionPerformedError(
            "The server ignored the dry run and performed the delete. It is older"
            + " than `dry_run`."
        )
    return DeletionPreview.model_validate(data)


def preview_deletion(http: HonchoHTTPClient, path: str) -> DeletionPreview:
    """Send a delete with `dry_run`, if the server supports it."""
    if not _checks_for_us(http.base_url):
        try:
            spec = http.get(_OPENAPI_PATH)
        except NotFoundError:  # Not the target of the delete, so not the caller's 404
            spec = None
        _require_support(spec)
    return _parse(http.delete(path, query={"dry_run": True}))


async def preview_deletion_async(
    http: AsyncHonchoHTTPClient, path: str
) -> DeletionPreview:
    """Send a delete with `dry_run`, if the server supports it, asynchronously."""
    if not _checks_for_us(http.base_url):
        try:
            spec = await http.get(_OPENAPI_PATH)
        except NotFoundError:
            spec = None
        _require_support(spec)
    return _parse(await http.delete(path, query={"dry_run": True}))
