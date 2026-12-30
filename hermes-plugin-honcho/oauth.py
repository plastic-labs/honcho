"""OAuth credential storage and refresh for the Honcho memory provider.

The access token is stored as the host's ``apiKey``; the refresh token is exchanged before expiry.
Refresh tokens rotate with single-use reuse detection, so every refresh persists atomically and is
serialized (in-process lock + cross-process file lock). A failed exchange never raises into the agent:
transient failures retry once immediately; a permanent error (invalid_grant) marks the grant dead so
callers surface a re-login prompt. A server-side 401 on a locally-valid token uses ``force_refresh_token``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import secrets
import threading
import time
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent.redact import redact_sensitive_text, register_redaction_patterns

logger = logging.getLogger(__name__)

ACCESS_TOKEN_PREFIX = "hch-at-"
REFRESH_TOKEN_PREFIX = "hch-rt-"

_REFRESH_SKEW_SECONDS = (
    120  # refresh this early so an in-flight request never races expiry
)
_REFRESH_TIMEOUT_SECONDS = 15.0  # short: sits on the path to a memory call
_REFRESH_RETRY_DELAY_SECONDS = (
    2.0  # replayed refresh tokens are honored only briefly after rotation
)
# One exchange cycle (attempt + pause + retry) runs under the global refresh locks: cap it below 2 timeouts.
_REFRESH_TOTAL_BUDGET_SECONDS = 20.0
# After a transient failure, fail open without re-exchanging for this long so N waiting threads
# don't serialize N exchange cycles against a failing endpoint.
_REFRESH_FAILURE_COOLDOWN_SECONDS = 30.0
# A forced refresh adopts the token on disk instead of exchanging when it was issued this recently: a 401 on a
# token that new means the request did not carry it, and another exchange only logs every sibling out. Matches
# the server's refresh-token grace (ROTATION_GRACE). Caps any stale-bearer bug at one rotation a minute per grant.
_ROTATION_ADOPT_SECONDS = 60.0
# OAuth error codes a retry can never fix — the grant itself is dead.
_PERMANENT_OAUTH_ERRORS = frozenset(
    {"invalid_grant", "invalid_client", "unauthorized_client"}
)
# Registered with the shared redactor so EVERY log/tool-output surface masks Honcho tokens, not only
# this module's own error strings. Built from the constants so a prefix rename can't split them.
register_redaction_patterns(
    [
        f"{p}[A-Za-z0-9._~+/=-]{{8,}}"
        for p in (ACCESS_TOKEN_PREFIX, REFRESH_TOKEN_PREFIX)
    ],
    source="plugin:honcho",
)


class OAuthRefreshError(Exception):
    """Token endpoint rejected the refresh. ``permanent`` means re-login is required."""

    def __init__(self, message: str, *, error: str = "", permanent: bool = False):
        super().__init__(message)
        self.error, self.permanent = error, permanent


# Serializes refresh across threads; state is re-checked under it so racers don't replay a rotated token.
_refresh_lock = threading.Lock()

_LOCK_STALE_SECONDS = (
    30.0  # a holder this old is presumed dead (killed mid-refresh, say)
)
_LOCK_WAIT_SECONDS = (
    60.0  # past the stale age, so a waiter always gets a dead holder's lock first
)


def _lock_holder_alive(token: str) -> bool:
    """Whether the process that wrote a lock token (``<pid>:<random>``) still runs; unknown counts as running."""
    try:
        pid = int(token.split(":")[0])
    except ValueError:
        return True
    if (
        pid <= 0 or os.name == "nt"
    ):  # Windows' os.kill(pid, 0) sends CTRL_C_EVENT; age alone breaks those
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


@contextmanager
def _config_refresh_lock(path: Path):
    """Cross-process lock around a read-modify-write of honcho.json (a sibling must not replay the single-use
    refresh token): ``<config>.lock``, created exclusively and holding ``<pid>:<random>``, as
    @honcho-ai/harness-plugin-core takes it. Broken when its holder's process is gone or it is older than
    30s; removed only by its holder. Best-effort when the file cannot be created at all."""
    lock = Path(f"{path}.lock")
    deadline = time.monotonic() + _LOCK_WAIT_SECONDS
    fd = None
    while fd is None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            with suppress(OSError):
                if (
                    not _lock_holder_alive(lock.read_text())
                    or time.time() - lock.stat().st_mtime > _LOCK_STALE_SECONDS
                ):
                    lock.unlink()
            if time.monotonic() > deadline:
                raise TimeoutError(f"timed out waiting for {lock}") from None
            time.sleep(0.05 + secrets.randbelow(50) / 1000)
        except OSError:
            logger.debug(
                "Honcho config lock unavailable; in-process only", exc_info=True
            )
            break
    token = f"{os.getpid()}:{secrets.token_hex(6)}"
    try:
        if fd is not None:
            os.write(fd, token.encode())
        yield
    finally:
        if fd is not None:
            os.close(fd)
            with suppress(
                OSError
            ):  # a waiter may have broken ours as stale; the lock there now is theirs
                if lock.read_text() == token:
                    lock.unlink()


# Per-grant state keyed by (config path, host); single-key dict ops are atomic under the GIL.
# (expires_at, access): lets the hot path skip the honcho.json read while the token is well clear of
# expiry. A stale entry can't break auth; it only defers noticing out-of-band rotation.
_expiry_cache: dict[tuple[str, str], tuple[float, str]] = {}
# sha256 of the permanently rejected refresh token; a re-login rotates the token, so it self-clears.
_dead_grants: dict[tuple[str, str], str] = {}
# monotonic time of the last transient exchange failure (drives the fail-open cooldown).
_refresh_failure_at: dict[tuple[str, str], float] = {}
# st_mtime_ns of the config when its _expiry_cache entry was read or written: a different one means a sibling
# process (or a re-login) rewrote the file, so the hot path reads it again instead of serving a superseded token.
_expiry_cache_mtime: dict[tuple[str, str], int] = {}
# (config mtime_ns, verdict): reauth_required only changes when the file is rewritten.
_reauth_check_cache: dict[tuple[str, str], tuple[int, bool]] = {}


def _in_failure_cooldown(key: tuple[str, str]) -> bool:
    failed_at = _refresh_failure_at.get(key)
    return (
        failed_at is not None
        and (time.monotonic() - failed_at) < _REFRESH_FAILURE_COOLDOWN_SECONDS
    )


def _grant_is_dead(key: tuple[str, str], cred: OAuthCredential) -> bool:
    return (
        _dead_grants.get(key)
        == hashlib.sha256(cred.refresh_token.encode("utf-8")).hexdigest()
    )


def _mark_grant_dead(key: tuple[str, str], cred: OAuthCredential) -> None:
    _dead_grants[key] = hashlib.sha256(cred.refresh_token.encode("utf-8")).hexdigest()
    _reauth_check_cache.pop(key, None)  # verdict changed without a config rewrite


def _mtime_ns(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return -1


def _cache_token(key: tuple[str, str], path: Path, cred: OAuthCredential) -> None:
    """Remember ``cred`` for the hot path, with the config's mtime it was read from or written to."""
    _expiry_cache[key] = (cred.expires_at, cred.access_token)
    _expiry_cache_mtime[key] = _mtime_ns(path)


def _read_config_strict(path: Path) -> dict[str, Any]:
    """Reader for the write paths: a missing file is ``{}``, an unreadable one raises. A write seeded
    from ``{}`` would replace every other host's credentials."""
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        logger.warning(
            "Honcho config at %s exists but could not be read (%s); refusing to overwrite it.",
            path,
            exc,
        )
        raise


def _load_cred(
    path: Path, host: str, raw: dict[str, Any] | None = None
) -> OAuthCredential | None:
    """Credential from ``host``'s block in ``raw`` (or the file at ``path``), as the plugin reads it."""
    from .host_config import effective_block

    try:
        return OAuthCredential.from_host_block(effective_block(path, host, raw))
    except (OSError, ValueError):
        return None


def reauth_required(path: Path, host: str) -> bool:
    """True when ``host``'s OAuth grant is dead and only a new login fixes it."""
    key = (str(path), host)
    if key not in _dead_grants:
        return False
    try:
        mtime = path.stat().st_mtime_ns
    except OSError:
        mtime = -1
    cached = _reauth_check_cache.get(key)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    cred = _load_cred(path, host)
    result = cred is not None and _grant_is_dead(key, cred)
    _reauth_check_cache[key] = (mtime, result)
    return result


def any_dead_grants() -> bool:
    """Cheap predicate letting hot-path callers skip config resolution when healthy."""
    return bool(_dead_grants)


def _num(value, cast):
    """``cast(value)``, or ``cast(0)`` when the stored value is malformed."""
    try:
        return cast(value)
    except (TypeError, ValueError):
        return cast(0)


def is_oauth_access_token(value: str | None) -> bool:
    """True when ``value`` is an OAuth access token (vs a static API key)."""
    return bool(value) and value.startswith(ACCESS_TOKEN_PREFIX)


@dataclass
class OAuthCredential:
    """An OAuth grant as stored in a honcho.json host block: ``access_token`` is the host's
    ``apiKey``, the rest lives in its ``oauth`` sub-block. ``expires_at`` is absolute epoch seconds."""

    access_token: str
    refresh_token: str
    expires_at: float
    client_id: str
    token_endpoint: str
    scope: str = "write"
    token_type: str = "Bearer"
    consent_peer_name: str | None = (
        None  # transient: set only on a fresh grant, never persisted
    )
    # Minted at login and kept across refreshes: the grant's identity for the client cache, since the refresh
    # token changes on every rotation and clientId + tokenEndpoint is the same for every login. "" for a
    # grant stored before it existed.
    grant_id: str = ""
    # Epoch seconds this access token was issued; 0 when unknown (a grant stored before it existed).
    issued_at: float = 0.0

    @classmethod
    def from_host_block(cls, block: dict[str, Any]) -> OAuthCredential | None:
        """Build a credential from a honcho.json host block, or None if incomplete."""
        oauth, access = block.get("oauth"), block.get("apiKey")
        if not isinstance(oauth, dict) or not is_oauth_access_token(access):
            return None
        refresh, endpoint, client_id = (
            oauth.get("refreshToken"),
            oauth.get("tokenEndpoint"),
            oauth.get("clientId"),
        )
        if not (refresh and endpoint and client_id):
            return None
        return cls(
            access,
            str(refresh),
            _num(oauth.get("expiresAt", 0), float),
            str(client_id),
            str(endpoint),
            scope=str(oauth.get("scope", "write")),
            token_type=str(oauth.get("tokenType", "Bearer")),
            grant_id=str(oauth.get("grantId") or ""),
            issued_at=_num(oauth.get("issuedAt", 0), float),
        )

    @classmethod
    def from_token_response(
        cls,
        body: dict[str, Any],
        *,
        now: float,
        client_id: str,
        token_endpoint: str,
        scope: str = "write",
        token_type: str = "Bearer",
        what: str = "grant",
        grant_id: str = "",
    ) -> OAuthCredential:
        """Build a credential from an OAuth token response; ``expires_in`` is relative to ``now``."""
        access, refresh = body.get("access_token"), body.get("refresh_token")
        if not is_oauth_access_token(access) or not refresh:
            raise ValueError(f"{what} missing access_token/refresh_token")
        return cls(
            access,
            str(refresh),
            now + _num(body.get("expires_in", 0), int),
            client_id,
            token_endpoint,
            scope=str(body.get("scope", scope)),
            token_type=str(body.get("token_type", token_type)),
            grant_id=grant_id,
            issued_at=now,
        )

    def oauth_block(self) -> dict[str, Any]:
        """The ``oauth`` sub-block to persist (the access token lives in apiKey)."""
        block: dict[str, Any] = {
            "refreshToken": self.refresh_token,
            "expiresAt": int(self.expires_at),
            "clientId": self.client_id,
            "tokenEndpoint": self.token_endpoint,
            "scope": self.scope,
            "tokenType": self.token_type,
        }
        if self.grant_id:
            block["grantId"] = self.grant_id
        if self.issued_at:
            block["issuedAt"] = int(self.issued_at)
        return block

    def is_expired(self, *, now: float, skew: float = _REFRESH_SKEW_SECONDS) -> bool:
        """True when the access token is within ``skew`` seconds of expiry."""
        return now >= (self.expires_at - skew)


# HTTP indirection: tests monkeypatch these module attributes; callers look them up at call time.
def _http_json(
    method: str, url: str, *, data=None, timeout: float, strict: bool = True
) -> tuple[int, Any]:
    """Return ``(status, parsed JSON body)``. ``strict`` raises on non-2xx / non-JSON; otherwise a 4xx
    passes through (RFC 8628 polling reads the OAuth error off a 400) and a non-object body parses to ``{}``."""
    import httpx

    resp = httpx.request(method, url, data=data, timeout=timeout)
    if strict:
        resp.raise_for_status()
        return resp.status_code, resp.json()
    body = {}
    with suppress(ValueError):
        body = resp.json()
    return resp.status_code, body if isinstance(body, dict) else {}


def _http_post_form_status(
    url: str, data: dict[str, str], timeout: float
) -> tuple[int, dict[str, Any]]:
    """POST form-encoded ``data``; return ``(status, body)`` without raising on 4xx."""
    return _http_json("POST", url, data=data, timeout=timeout, strict=False)


def _exchange_refresh_token(
    cred: OAuthCredential, *, now: float, timeout: float = _REFRESH_TIMEOUT_SECONDS
) -> OAuthCredential:
    """Run the refresh_token grant and return the rotated credential. Raises ``OAuthRefreshError`` (with
    the endpoint's error body) on an error response, transport errors as-is; callers fail open."""
    form = {
        "grant_type": "refresh_token",
        "client_id": cred.client_id,
        "refresh_token": cred.refresh_token,
    }
    status, body = _http_post_form_status(cred.token_endpoint, form, timeout)
    if status >= 400:
        error, description = (
            str(body.get("error") or ""),
            str(body.get("error_description") or ""),
        )
        detail = " — ".join(p for p in (error, description) if p) or "no error body"
        message = redact_sensitive_text(
            f"token endpoint returned HTTP {status}: {detail}", force=True
        )
        raise OAuthRefreshError(
            message, error=error, permanent=error in _PERMANENT_OAUTH_ERRORS
        )
    return OAuthCredential.from_token_response(
        body,
        now=now,
        client_id=cred.client_id,
        token_endpoint=cred.token_endpoint,
        scope=cred.scope,
        token_type=cred.token_type,
        what="refresh response",
        grant_id=cred.grant_id,
    )


def _exchange_with_retry(cred: OAuthCredential, *, now: float) -> OAuthCredential:
    """Exchange the refresh token, retrying once on transient failure. The retry cannot wait (replay grace
    window is short) and the cycle is capped by ``_REFRESH_TOTAL_BUDGET_SECONDS`` (runs under the locks)."""
    deadline = time.monotonic() + _REFRESH_TOTAL_BUDGET_SECONDS
    try:
        return _exchange_refresh_token(cred, now=now)
    except Exception as exc:
        if isinstance(exc, OAuthRefreshError) and exc.permanent:
            raise
        first = exc
    remaining = deadline - time.monotonic() - _REFRESH_RETRY_DELAY_SECONDS
    if remaining <= 0:
        raise first
    logger.warning(
        "Honcho OAuth token exchange failed, retrying once: %s",
        redact_sensitive_text(str(first), force=True),
    )
    time.sleep(_REFRESH_RETRY_DELAY_SECONDS)
    return _exchange_refresh_token(
        cred, now=now, timeout=min(remaining, _REFRESH_TIMEOUT_SECONDS)
    )


def _rotate_and_persist(
    path: Path,
    host: str,
    key: tuple[str, str],
    cred: OAuthCredential,
    *,
    now: float,
    op_label: str = "refresh",
) -> OAuthCredential | None:
    """Exchange ``cred`` and persist the rotation; ``None`` on failure (logged). A permanent OAuth error
    marks the grant dead so later calls skip the endpoint until a new login rotates the refresh token."""
    try:
        # Read before spending the single-use refresh token: an exchange that cannot be persisted loses the grant.
        raw = _read_config_strict(path)
    except (OSError, ValueError):
        _refresh_failure_at[key] = time.monotonic()
        return None
    try:
        rotated = _exchange_with_retry(cred, now=now)
    except Exception as exc:
        if isinstance(exc, OAuthRefreshError) and exc.permanent:
            # The file lock is best-effort: a sibling may have rotated first, so adopt what it wrote instead.
            disk = _load_cred(path, host)
            if disk is not None and disk.refresh_token != cred.refresh_token:
                _dead_grants.pop(key, None)
                _cache_token(key, path, disk)
                logger.info(
                    "Honcho OAuth %s for host %s lost a rotation race; "
                    "adopted the newer on-disk grant",
                    op_label,
                    host,
                )
                return disk
            _mark_grant_dead(key, cred)
            logger.error(
                "Honcho OAuth grant for host %s is no longer valid (%s); "
                "run 'hermes honcho setup' to re-authenticate",
                host,
                exc,
            )
            return None
        _refresh_failure_at[key] = time.monotonic()
        logger.warning(
            "Honcho OAuth %s failed for host %s: %s",
            op_label,
            host,
            redact_sensitive_text(str(exc), force=True),
        )
        return None
    _persist_credential(path, host, rotated, raw=raw)
    return rotated


def _persist_credential(
    path: Path, host: str, cred: OAuthCredential, raw: dict[str, Any] | None = None
) -> None:
    """Write ``cred`` into ``host``'s block of ``raw`` (default: a strict read of the file), migrating the
    block first, and mark the grant live."""
    from utils import atomic_json_write

    from .host_config import SCHEMA_VERSION, migrated_block

    raw = _read_config_strict(path) if raw is None else raw
    block = migrated_block(raw, host, path)
    block["apiKey"], block["oauth"], block["schemaVersion"] = (
        cred.access_token,
        cred.oauth_block(),
        SCHEMA_VERSION,
    )
    atomic_json_write(path, raw, mode=0o600)
    key = (str(path), host)
    _cache_token(key, path, cred)
    _dead_grants.pop(key, None)
    _refresh_failure_at.pop(key, None)


def ensure_fresh_token(
    path: Path,
    host: str,
    raw: dict[str, Any] | None = None,
    *,
    now: float | None = None,
) -> tuple[str | None, bool]:
    """Return ``(access_token, refreshed)`` for ``host``, refreshing if near expiry; ``(None, False)`` when
    the host has no OAuth credential. Refresh failures are swallowed: the current (possibly stale) token comes
    back with ``refreshed=False``; a permanently rejected grant is marked dead and 401 recovery escalates it."""
    now = time.time() if now is None else now
    key = (str(path), host)
    # Hot path: trust the cached token while well clear of the skew window and the file is unchanged (one
    # stat, no read). A changed mtime means a sibling process rotated: read its token now, rather than 401
    # until our own refresh is due. Bypassed when an explicit ``raw`` is supplied.
    if raw is None:
        cached = _expiry_cache.get(key)
        if (
            cached is not None
            and now < cached[0] - _REFRESH_SKEW_SECONDS
            and _expiry_cache_mtime.get(key) == _mtime_ns(path)
        ):
            return cached[1], False
    mtime = _mtime_ns(path)
    cred = _load_cred(path, host, raw)
    if cred is None:
        _expiry_cache.pop(key, None)
        _expiry_cache_mtime.pop(key, None)
        return None, False
    _expiry_cache[key] = (cred.expires_at, cred.access_token)
    _expiry_cache_mtime[key] = mtime
    if not cred.is_expired(now=now) or _in_failure_cooldown(key):
        return cred.access_token, False

    with _refresh_lock, _config_refresh_lock(path):
        # Re-read under both locks: another thread/process may have just rotated — adopt theirs.
        current = _load_cred(path, host) or cred
        if not current.is_expired(now=now):
            return current.access_token, current.access_token != cred.access_token
        # The lock holder we waited on may have just failed; fail open too.
        if _grant_is_dead(key, current) or _in_failure_cooldown(key):
            return current.access_token, False
        rotated = _rotate_and_persist(path, host, key, current, now=now)
        if rotated is not None:
            logger.info("Honcho OAuth token refreshed for host %s", host)
        return (
            (rotated.access_token, True)
            if rotated is not None
            else (current.access_token, False)
        )


def force_refresh_token(
    path: Path, host: str, *, failed_access_token: str | None = None
) -> str | None:
    """Rotate ``host``'s token now, ignoring local expiry (recovers a 401 on a token the local clock
    still thinks is valid). When disk no longer holds ``failed_access_token`` a sibling rotated first:
    adopt its grant, since replaying the single-use refresh token can revoke the whole grant."""
    now = time.time()
    key = (str(path), host)
    with _refresh_lock, _config_refresh_lock(path):
        cred = _load_cred(path, host)
        if cred is None:
            _expiry_cache.pop(key, None)
            return None
        # Adopting a sibling's rotation is a disk read, so it comes before the exchange gates: disk, not
        # the expiry cache, is the signal (the cache is empty in sibling processes).
        cached = _expiry_cache.get(key)
        moved_off_failed = (
            failed_access_token and cred.access_token != failed_access_token
        )
        moved_off_cached = cached is not None and cred.access_token != cached[1]
        if (moved_off_failed or moved_off_cached) and not cred.is_expired(now=now):
            _cache_token(key, path, cred)
            return cred.access_token
        # A token issued this recently is adopted, not exchanged again: the 401 came from a request that did not
        # carry it, and every exchange logs out each sibling sharing the grant. Not when the failed token IS the
        # one on disk: that request did carry it, so the token is dead and adopting it only fails again.
        if (
            cred.issued_at
            and cred.access_token != failed_access_token
            # issuedAt is local wall clock: a clock stepped backwards makes the age negative, which must not read
            # as "just issued" until the token expires.
            and 0 <= now - cred.issued_at < _ROTATION_ADOPT_SECONDS
            and not cred.is_expired(now=now)
        ):
            _cache_token(key, path, cred)
            logger.info(
                "Honcho OAuth token for host %s was issued %.0fs ago; adopted it instead of refreshing again",
                host,
                now - cred.issued_at,
            )
            return cred.access_token
        # Dead grant, or an exchange just failed transiently: callers fail open.
        if _grant_is_dead(key, cred) or _in_failure_cooldown(key):
            return None
        rotated = _rotate_and_persist(
            path, host, key, cred, now=now, op_label="forced refresh"
        )
        if rotated is not None:
            logger.info(
                "Honcho OAuth token force-refreshed for host %s after an auth failure",
                host,
            )
        return rotated.access_token if rotated is not None else None


def install_grant(
    path: Path,
    host: str,
    grant: dict[str, Any],
    *,
    client_id: str,
    token_endpoint: str,
    apply_config: bool = True,
    now: float | None = None,
) -> OAuthCredential:
    """Apply a fresh OAuth grant (an OAuthTokenResponse dict) to ``path`` for ``host``: the grant's
    ``config`` goes into the host's block (see ``host_config.apply_granted_config``; nothing else in the
    file changes), then the block's ``apiKey`` and ``oauth``. Signing in makes the grant the block's
    credential and Honcho cloud its server, so any ``baseUrl`` goes. ``apply_config=False`` stores tokens
    only. Holds the refresh locks so a login cannot interleave with a sibling's read-modify-write."""
    from .host_config import apply_granted_config, migrated_block

    now = time.time() if now is None else now
    cred = OAuthCredential.from_token_response(
        grant,
        now=now,
        client_id=client_id,
        token_endpoint=token_endpoint,
        grant_id=secrets.token_hex(8),
    )
    with _refresh_lock, _config_refresh_lock(path):
        raw = _read_config_strict(path)
        block = migrated_block(raw, host, path)
        granted_config = grant.get("config")
        if isinstance(granted_config, dict):
            cred.consent_peer_name = granted_config.get("peerName")
            if apply_config:
                apply_granted_config(block, granted_config, host)
        block.pop("baseUrl", None)
        _persist_credential(path, host, cred, raw)
    return cred


def apply_token_to_client(client: Any, token: str) -> bool:
    """Rotate the live Honcho client's Bearer in place. The SDK builds its auth header per request from
    ``_http.api_key``, so mutating it rotates every holder of the singleton. False on an SDK shape change."""
    http = getattr(client, "_http", None)
    if http is None or not hasattr(http, "api_key"):
        return False
    http.api_key = token
    return True


# ---- BEGIN PLUGIN-COMPAT (revert-scheduled; see COMPAT_MANIFEST.md) ----
# Names external plugins imported from this module before the Sep 2026 decomposition.
# Internal code MUST NOT use these (scripts/check_compat_pointers.py fails CI if it does).
# The whole block is removed by reverting the commit that added it.
from collections.abc import Callable  # noqa: F401,E402
# ---- END PLUGIN-COMPAT ----
