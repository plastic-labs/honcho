"""Delete previews: `dry_run` on a delete request, which counts what it would remove."""

from __future__ import annotations

from typing import Any

from .api_types import DeletionPreview
from .http import AsyncHonchoHTTPClient, HonchoHTTPClient
from .http.exceptions import HonchoError


def _parse(data: Any) -> DeletionPreview:
    if not isinstance(data, dict) or "would_delete" not in data:
        raise HonchoError(
            "The server ignored the dry run and performed the delete. It is older"
            + " than `dry_run`."
        )
    return DeletionPreview.model_validate(data)


def preview_deletion(http: HonchoHTTPClient, path: str) -> DeletionPreview:
    """Send a delete with `dry_run`."""
    return _parse(http.delete(path, query={"dry_run": True}))


async def preview_deletion_async(
    http: AsyncHonchoHTTPClient, path: str
) -> DeletionPreview:
    """Send a delete with `dry_run`, asynchronously."""
    return _parse(await http.delete(path, query={"dry_run": True}))
