"""The API side of the tenant purge fence: refuses requests for a tenant whose
purge was requested, from a short-lived per-process copy of that set."""

import time

from src.config import settings
from src.crud.tenant import list_fenced_tenant_ids
from src.dependencies import service_db

# region ai
# Per process (each API worker holds its own copy), refreshed whenever it is
# older than TENANT_API.PURGE_FENCE_TTL_SECONDS. One query on a partial index
# per refresh, instead of a lookup per request: auth runs before any session
# exists, and the set is nearly always empty. The lag a refresh allows is
# bounded by the TTL, which the purge's settle window covers. Fail closed: a
# failed refresh with an expired copy raises, so the request fails rather than
# trusting a stale set.
# endregion
_fenced: frozenset[str] = frozenset()
_loaded_at: float | None = None


async def is_tenant_fenced(tenant_id: str) -> bool:
    """Whether requests for ``tenant_id`` must be refused (its purge is requested)."""
    global _fenced, _loaded_at
    if not settings.MULTI_TENANT:
        return False
    now = time.monotonic()
    if (
        _loaded_at is None
        or now - _loaded_at >= settings.TENANT_API.PURGE_FENCE_TTL_SECONDS
    ):
        async with service_db("tenant_fence.refresh", read_only=True) as db:
            _fenced = frozenset(await list_fenced_tenant_ids(db))
        _loaded_at = now
    return tenant_id in _fenced


def reset_tenant_fence() -> None:
    """Forget the cached set, so the next check reads it. For tests."""
    global _fenced, _loaded_at
    _fenced = frozenset()
    _loaded_at = None
