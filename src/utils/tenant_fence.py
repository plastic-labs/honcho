"""The API's tenant fence: refuses requests whose token names a tenant that is
being deleted, or one that is not registered (including one already deleted)."""

import asyncio
import time
from collections import OrderedDict

from sqlalchemy import select

from src import models
from src.config import settings
from src.crud.tenant import list_fenced_tenant_ids
from src.dependencies import service_db

# region ai
# Two per-process caches, shaped by how often each answer changes:
#
# - The set of tenants being deleted: tiny, and it must change quickly, so it is
#   re-read whole every TENANT_API.PURGE_FENCE_TTL_SECONDS (one partial-index
#   query). The purge's settle window covers that lag. Fail closed: a failed
#   refresh with an expired copy raises, so the request fails.
# - Registered tenants: a tenant stops being registered only by being deleted,
#   and while its deletion is pending the set above already refuses it. So a
#   positive answer is memoized for REGISTERED_MEMO_TTL_SECONDS and a miss is
#   one primary-key lookup. The memo is LRU-bounded, so it scales with the
#   tenants a process actually serves, not with the registry. Misses are not
#   cached: a token must be signed with our secret, so nobody can flood unknown
#   ids, and a tenant created a moment ago resolves on its first request.
#
# Each API worker holds its own copies. Once a deleted tenant's row is gone, a
# process that memoized it keeps answering "registered" for up to the memo TTL;
# its token then reaches only foreign-key refusals and empty reads until that
# memo entry expires.
# endregion
REGISTERED_MEMO_TTL_SECONDS = 600
REGISTERED_MEMO_MAX = 50_000

_fenced: frozenset[str] = frozenset()
_fenced_loaded_at: float | None = None
_registered: "OrderedDict[str, float]" = OrderedDict()
_lock: asyncio.Lock | None = None
_lock_loop: asyncio.AbstractEventLoop | None = None


def _fence_expired(now: float) -> bool:
    return (
        _fenced_loaded_at is None
        or now - _fenced_loaded_at >= settings.TENANT_API.PURGE_FENCE_TTL_SECONDS
    )


def _refresh_lock() -> asyncio.Lock:
    # ai: one lock per event loop (a lock is bound to the loop it first waits on, and tests run several).
    global _lock, _lock_loop
    loop = asyncio.get_running_loop()
    if _lock is None or _lock_loop is not loop:
        _lock, _lock_loop = asyncio.Lock(), loop
    return _lock


async def _is_deleting(tenant_id: str, now: float) -> bool:
    global _fenced, _fenced_loaded_at
    if _fence_expired(now):
        # ai: single flight: the requests that find the copy expired wait for one refresh rather than each running it.
        async with _refresh_lock():
            if _fence_expired(time.monotonic()):
                refreshed_at = time.monotonic()
                async with service_db("tenant_fence.refresh", read_only=True) as db:
                    _fenced = frozenset(await list_fenced_tenant_ids(db))
                _fenced_loaded_at = refreshed_at
    return tenant_id in _fenced


async def _is_registered(tenant_id: str, now: float) -> bool:
    seen_at = _registered.get(tenant_id)
    if seen_at is not None and now - seen_at < REGISTERED_MEMO_TTL_SECONDS:
        _registered.move_to_end(tenant_id)
        return True
    async with service_db("tenant_fence.lookup", read_only=True) as db:
        found = (
            await db.execute(
                select(models.Tenant.tenant_id).where(
                    models.Tenant.tenant_id == tenant_id
                )
            )
        ).first() is not None
    if not found:
        _registered.pop(tenant_id, None)
        return False
    _registered[tenant_id] = now
    _registered.move_to_end(tenant_id)
    while len(_registered) > REGISTERED_MEMO_MAX:
        _registered.popitem(last=False)
    return True


async def is_tenant_refused(tenant_id: str) -> bool:
    """Whether requests for ``tenant_id`` must be refused: it is being deleted,
    or it is not registered."""
    if not settings.MULTI_TENANT:
        return False
    now = time.monotonic()
    if await _is_deleting(tenant_id, now):
        return True
    return not await _is_registered(tenant_id, now)


def reset_tenant_fence() -> None:
    """Forget both caches, so the next check reads them. For tests."""
    global _fenced, _fenced_loaded_at
    _fenced = frozenset()
    _fenced_loaded_at = None
    _registered.clear()
