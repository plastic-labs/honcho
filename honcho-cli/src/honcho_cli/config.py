"""Configuration management for Honcho CLI.

Config stored at ``~/.honcho/config.json`` with env var overrides. The config
directory defaults to ``~/.honcho`` and can be relocated with `HONCHO_CONFIG_DIR`

The CLI owns these top-level keys in that file:

    environmentUrl  -- Honcho API URL (full URL, e.g. https://api.honcho.dev)
    oauth           -- OAuth device-grant tokens (accessToken, refreshToken,
                       accessExpiresAt, clientId, scope, host), written by
                       device login

``apiKey`` (manual admin JWT) is shared with sibling tools: the CLI writes it
on paste-key login and reads it as a fallback, but never deletes it. A live
OAuth token takes precedence over ``apiKey`` for the CLI's own calls, and
``HONCHO_API_KEY`` takes precedence over both.

All other top-level keys (``hosts``, ``sessions``, ``saveMessages``,
``sessionStrategy``, …) are written by sibling Honcho tools and are
preserved untouched on save.

Workspace / peer / session scoping is intentionally *not* persisted here —
pass ``-w`` / ``-p`` / ``-s`` flags or set ``HONCHO_WORKSPACE_ID`` /
``HONCHO_PEER_ID`` / ``HONCHO_SESSION_ID`` per command instead.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import time
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from honcho_cli import __version__

if TYPE_CHECKING:
    from honcho_cli.oauth import TokenResponse


def _config_dir() -> Path:
    """Config directory: ``$HONCHO_CONFIG_DIR`` if set, else ``~/.honcho``."""
    override = os.environ.get("HONCHO_CONFIG_DIR")
    return Path(override).expanduser() if override else Path.home() / ".honcho"


CONFIG_DIR = _config_dir()
CONFIG_FILE = CONFIG_DIR / "config.json"

DEFAULT_BASE_URL = "https://api.honcho.dev"


class ConfigFileError(Exception):
    """config.json exists but can't be read as a JSON object, so it isn't written.

    The file also holds every Honcho plugin's settings and credentials
    (``hosts.*``). Writing over it would erase them, so the user repairs it.
    """


def _read_for_update() -> dict[str, Any]:
    """The config file's contents to merge into: ``{}`` when it doesn't exist.

    Raises ``ConfigFileError`` when it exists but isn't a readable JSON object.
    """
    try:
        raw = CONFIG_FILE.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeDecodeError) as e:
        raise ConfigFileError(
            f"Couldn't read {CONFIG_FILE} ({e}), so nothing was saved."
        ) from e
    try:
        loaded = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ConfigFileError(
            f"{CONFIG_FILE} isn't valid JSON (line {e.lineno}, column {e.colno}: "
            f"{e.msg}). Nothing was saved, so the settings other Honcho tools keep "
            "there are intact. Fix the file or move it aside, then run this again."
        ) from e
    if not isinstance(loaded, dict):
        raise ConfigFileError(
            f"{CONFIG_FILE} holds a JSON {type(loaded).__name__}, not an object. "
            "Nothing was saved. Fix the file or move it aside, then run this again."
        )
    return cast(dict[str, Any], loaded)


def check_config_file() -> None:
    """Raise ``ConfigFileError`` if a save would be refused, without writing.

    Lets a command find out before it does something it can't redo, such as a
    browser login or a token refresh that rotates the refresh token.
    """
    _read_for_update()


def _write_in_place(target: Path, text: str) -> None:
    """Rewrite ``target`` keeping its inode, for files a rename can't replace."""
    with open(target, "w", encoding="utf-8") as f:
        f.write(text)


def write_config_atomic(data: dict[str, Any]) -> None:
    """Write config.json through a temp file and a rename, mode 0600.

    A crash mid-write then leaves the old file, never a truncated one. The
    file holds API keys in plaintext, so only the owner can read it.

    The file keeps its identity: a symlink is written through to its target,
    the replacement keeps the old owner, and where a rename can't work (a
    single-file bind mount, an unwritable directory) the file is rewritten in
    place, as it was before the atomic write.
    """
    text = json.dumps(data, indent=2) + "\n"
    target = CONFIG_FILE.resolve()
    try:
        old = target.stat()
    except OSError:
        old = None
    tmp = target.parent / f".{target.name}.{os.getpid()}.{time.time_ns()}.tmp"
    try:
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(text)
                f.flush()
                os.fsync(f.fileno())
            if old is not None:
                # Under sudo the new file is root's; hand it back to the owner.
                with contextlib.suppress(OSError):
                    os.chown(tmp, old.st_uid, old.st_gid)
            os.replace(tmp, target)
        except OSError:
            if old is None:
                raise
            _write_in_place(target, text)
    finally:
        tmp.unlink(missing_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(target, 0o600)


def _redact_token(token: str) -> str:
    """Show ``***<last4>`` — enough to compare tokens without leaking the body."""
    if not token:
        return ""
    return "***" + token[-4:] if len(token) > 4 else "***"


def _coerce_epoch(value: object) -> float:
    """Parse a persisted epoch-seconds value, treating garbage as expired (0)."""
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return 0.0
    return 0.0


# Env var mapping for runtime overrides.
#
# Resolution order: flag > env var > config file > default.
ENV_MAP: dict[str, str] = {
    "api_key": "HONCHO_API_KEY",
    "base_url": "HONCHO_BASE_URL",
    "workspace_id": "HONCHO_WORKSPACE_ID",
    "peer_id": "HONCHO_PEER_ID",
    "session_id": "HONCHO_SESSION_ID",
}


@dataclass
class OAuthTokens:
    """Device-grant tokens persisted under the config ``oauth`` key."""

    access_token: str = ""
    refresh_token: str = ""
    access_expires_at: float = 0.0  # epoch seconds
    client_id: str = ""
    scope: str = ""
    host: str = ""  # base_url the grant was minted against

    def matches_host(self, base_url: str) -> bool:
        """True when the grant belongs to ``base_url``.

        Tokens are host-scoped — a staging grant must not be sent to prod.
        Legacy blocks with no recorded host are trusted.
        """
        return not self.host or self.host.rstrip("/") == base_url.rstrip("/")

    def access_valid(self, skew: int = 60) -> bool:
        """True while the access token is present and not within ``skew`` of expiry.

        Checks the expiry timestamp recorded at mint time, not the token
        itself — the server is the real authority, so a wrong answer here
        costs at most an extra refresh or a 401.
        """
        return bool(self.access_token) and time.time() < self.access_expires_at - skew

    @classmethod
    def from_response(
        cls,
        resp: TokenResponse,
        *,
        client_id: str,
        scope_fallback: str = "",
        refresh_fallback: str = "",
        host: str = "",
    ) -> OAuthTokens:
        """Build persisted tokens from a token response.

        ``refresh_fallback`` keeps the prior refresh token when the server
        doesn't rotate one (optional on the refresh grant, RFC 6749 §5.1).
        """
        return cls(
            access_token=resp.access_token,
            refresh_token=resp.refresh_token or refresh_fallback,
            access_expires_at=time.time() + resp.expires_in,
            client_id=client_id,
            scope=resp.scope or scope_fallback,
            host=host,
        )


@dataclass
class CLIConfig:
    """CLI configuration with layered resolution: flag > env > file > default.

    ``workspace_id`` / ``peer_id`` / ``session_id`` exist on this dataclass so
    flag/env overrides flow through ``get_client_kwargs()``, but they are
    never read from or written to the config file — they're per-command.
    """

    base_url: str = DEFAULT_BASE_URL
    api_key: str = ""
    workspace_id: str = ""
    peer_id: str = ""
    session_id: str = ""
    oauth: OAuthTokens | None = None
    api_key_from_env: bool = False  # api_key came from HONCHO_API_KEY, not the file

    def usable_oauth(self) -> OAuthTokens | None:
        """The OAuth grant, if present and bound to the current host."""
        if (
            self.oauth
            and self.oauth.access_token
            and self.oauth.matches_host(self.base_url)
        ):
            return self.oauth
        return None

    def resolved_api_key(self) -> str:
        """The key handed to the SDK: HONCHO_API_KEY, else a live OAuth token, else apiKey.

        An env key is an explicit per-run choice, so it beats the stored grant
        (flag > env > file). An expired grant loses to a saved apiKey (a dead
        grant degrades to the shared key) but still wins over nothing, since
        the server is the final judge.
        """
        if self.api_key_from_env:
            return self.api_key
        tokens = self.usable_oauth()
        if tokens and tokens.access_valid():
            return tokens.access_token
        if self.api_key:
            return self.api_key
        if tokens:
            return tokens.access_token
        return ""

    @classmethod
    def load(cls) -> CLIConfig:
        """Load config from file, then overlay env vars."""
        config = cls()

        if CONFIG_FILE.exists():
            try:
                with open(CONFIG_FILE, encoding="utf-8") as f:
                    data = json.load(f)
            except (json.JSONDecodeError, OSError):
                data = {}

            if isinstance(data, dict):
                url = data.get("environmentUrl")
                if isinstance(url, str) and url:
                    config.base_url = url
                key = data.get("apiKey")
                if isinstance(key, str):
                    config.api_key = key
                oauth = data.get("oauth")
                if isinstance(oauth, dict) and oauth.get("accessToken"):
                    config.oauth = OAuthTokens(
                        access_token=str(oauth.get("accessToken", "")),
                        refresh_token=str(oauth.get("refreshToken", "")),
                        access_expires_at=_coerce_epoch(oauth.get("accessExpiresAt")),
                        client_id=str(oauth.get("clientId", "")),
                        scope=str(oauth.get("scope", "")),
                        host=str(oauth.get("host", "")),
                    )

        for fld_name, env_var in ENV_MAP.items():
            val = os.environ.get(env_var)
            if val:
                setattr(config, fld_name, val)
            elif val == "":
                # SDK reads these env vars directly and crashes on empty
                # strings with a Pydantic ValidationError. Drop them so the
                # SDK falls back to kwargs / defaults.
                os.environ.pop(env_var, None)
        config.api_key_from_env = bool(os.environ.get(ENV_MAP["api_key"]))

        return config

    def save(self, *, oauth_only: bool = False) -> None:
        """Write ``environmentUrl`` + credentials to config.json.

        Preserves unrelated top-level keys (``hosts``, ``sessions``,
        ``saveMessages``, ``sessionStrategy``, …) that other tools write.
        ``apiKey`` is written when set but never removed — sibling tools read
        it. The ``oauth`` block is CLI-owned and dropped when empty.

        ``oauth_only`` writes just the ``oauth`` block. A config from
        ``load()`` carries env overrides (``HONCHO_API_KEY``,
        ``HONCHO_BASE_URL``), and a token refresh must not copy them into the
        shared file, where sibling tools would pick them up.

        Raises ``ConfigFileError``, and writes nothing, when the file exists
        but isn't a JSON object: overwriting it would erase other tools' blocks.
        """
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)

        data = _read_for_update()

        if not oauth_only:
            data["environmentUrl"] = self.base_url
            if self.api_key:
                data["apiKey"] = self.api_key

        if self.oauth and self.oauth.access_token:
            data["oauth"] = {
                "accessToken": self.oauth.access_token,
                "refreshToken": self.oauth.refresh_token,
                "accessExpiresAt": self.oauth.access_expires_at,
                "clientId": self.oauth.client_id,
                "scope": self.oauth.scope,
                "host": self.oauth.host,
            }
        else:
            data.pop("oauth", None)

        write_config_atomic(data)

    def redacted(self) -> dict[str, str]:
        """Return config dict with api_key redacted.

        Only includes fields that have a value set — per-command fields
        (workspace_id, peer_id, session_id) are omitted when empty.
        """
        result: dict[str, str] = {}
        for fld in fields(self):
            val = getattr(self, fld.name)
            if not val or fld.name == "api_key_from_env":
                continue
            if fld.name == "api_key":
                # Show ``***<last4>`` only — enough to compare keys without
                # leaking the header or body of the JWT.
                result[fld.name] = _redact_token(val)
            elif fld.name == "oauth":
                result[fld.name] = _redact_token(val.access_token)
            else:
                result[fld.name] = val
        return result


def identity_headers() -> dict[str, str]:
    """Headers identifying the CLI to Honcho's telemetry.

    Overrides the Python SDK's own ``X-Honcho-Host`` default so CLI traffic is not
    counted as direct SDK use. Follows the identity convention harness plugins use:
    ``name/version (platform)``.
    """
    return {"X-Honcho-Host": f"honcho-cli/{__version__} ({sys.platform})"}


def get_client_kwargs(config: CLIConfig) -> dict[str, Any]:
    """Build kwargs for Honcho client from config."""
    kwargs: dict[str, Any] = {"default_headers": identity_headers()}
    if config.base_url:
        kwargs["base_url"] = config.base_url
    api_key = config.resolved_api_key()
    if api_key:
        kwargs["api_key"] = api_key
    if config.workspace_id:
        kwargs["workspace_id"] = config.workspace_id
    return kwargs
