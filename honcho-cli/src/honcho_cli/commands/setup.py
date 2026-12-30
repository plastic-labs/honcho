"""Top-level onboarding and health-check commands.

`honcho init`    — confirm or set apiKey + Honcho URL in ~/.honcho/config.json
`honcho doctor`  — verify connectivity, config validity, queue health
"""

from __future__ import annotations

import base64
import contextlib
import json
import time
import webbrowser
from typing import Any

import typer
from honcho import (
    APIError,
    AuthenticationError,
    Honcho,
    NotFoundError,
    PermissionDeniedError,
)
from honcho import (
    ConnectionError as HonchoConnectionError,
)
from honcho import (
    TimeoutError as HonchoTimeoutError,
)
from rich.console import Console
from rich.panel import Panel

from honcho_cli import __version__, oauth
from honcho_cli.branding import BANNER, BRAND, ICON_FAIL, ICON_OK, ICON_RUN
from honcho_cli.common import get_resolved_config, maybe_refresh_token, save_config
from honcho_cli.config import (
    CONFIG_FILE,
    DEFAULT_BASE_URL,
    CLIConfig,
    ConfigFileError,
    OAuthTokens,
    check_config_file,
    identity_headers,
)
from honcho_cli.lookup import (
    existing_peer,
    existing_workspace,
    never_create_workspace,
)
from honcho_cli.output import print_error, print_result, set_json_mode, use_json

_console = Console(stderr=True)


# --------------------------------------------------------------------------- #
# shared helpers


def _redact(api_key: str) -> str:
    """Show ``***<last4>`` — enough to compare keys without leaking the body."""
    if not api_key:
        return ""
    if len(api_key) <= 4:
        return "***"
    return "***" + api_key[-4:]


def _read_file_values() -> tuple[str, str]:
    """Return (apiKey, environmentUrl) persisted on disk (or empty strings)."""
    if not CONFIG_FILE.exists():
        return "", ""
    try:
        with open(CONFIG_FILE, encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return "", ""
    if not isinstance(data, dict):
        return "", ""
    key = data.get("apiKey")
    url = data.get("environmentUrl")
    return (
        key if isinstance(key, str) else "",
        url if isinstance(url, str) else "",
    )


def _test_connection(base_url: str, api_key: str) -> tuple[bool, str]:
    """Probe the Honcho API by listing workspaces. Returns (ok, detail).

    Dispatches on the SDK's typed exception hierarchy instead of matching
    substrings of error messages — robust to SDK message changes and locale.
    """
    try:
        client = Honcho(
            base_url=base_url, api_key=api_key, default_headers=identity_headers()
        )
        list(client.workspaces())
        return True, "OK"
    except AuthenticationError:
        return False, "Unauthorized — check your API key"
    except HonchoConnectionError:
        return False, "Connection refused — is the server running?"
    except HonchoTimeoutError:
        return False, "Request timed out"
    except APIError as e:
        return False, f"API error ({e.status}): {e}"
    except Exception as e:
        return False, str(e)


def _key_workspace(api_key: str) -> str | None:
    """The workspace a Honcho key names in its ``w`` claim.

    Read without verifying the key: the server does that. None for a key that
    names no workspace, or that isn't a JWT.
    """
    try:
        payload = api_key.split(".")[1]
        claims = json.loads(
            base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4))
        )
    except (IndexError, ValueError):
        return None
    workspace = claims.get("w") if isinstance(claims, dict) else None
    return workspace if isinstance(workspace, str) else None


def _has_sessions(client: Honcho, api_key: str) -> bool:
    """Whether the workspace is seen to hold a session, so that it must exist.

    For a key that can't list workspaces. False means unknown: the session list
    of a missing workspace is empty too, and a peer or session key can't read it.

    Raises:
        AuthenticationError: the server doesn't accept the key at all, or the
            key is for another workspace.
    """
    try:
        return bool(client.sessions().items)
    except (AuthenticationError, PermissionDeniedError):
        if _key_workspace(api_key) not in (None, client.workspace_id):
            raise
        # Any valid key but a named-scope one, which doctor never accepted, can
        # read this listing, whatever its workspace. An auth error here means
        # the key is bad, not narrow. A server that predates it answers 404.
        with contextlib.suppress(NotFoundError):
            client.experimental_features()
        return False


def _experimental_features(base_url: str, api_key: str) -> str:
    """The server's experimental features that are on, for `doctor` to show.

    Informational: a server without the listing (before it existed) or an
    error reading it never fails `doctor`.
    """
    try:
        client = Honcho(
            base_url=base_url, api_key=api_key, default_headers=identity_headers()
        )
        if not hasattr(client, "experimental_features"):
            return (
                "not readable with this honcho-ai SDK version; upgrade it to see them"
            )
        on = [f.name for f in client.experimental_features() if f.enabled]
    except NotFoundError:
        return "not reported by this server"
    except Exception as e:
        return f"couldn't read them (non-critical): {e}"
    return f"{', '.join(on)} on" if on else "none on"


def _pick(flag_val: str | None, file_val: str) -> str:
    """Return best available value. Flag/env wins over file."""
    return flag_val or file_val or ""


# --------------------------------------------------------------------------- #
# honcho init


def init(
    api_key: str | None = typer.Option(
        None, "--api-key", envvar="HONCHO_API_KEY", help="API key (admin JWT)"
    ),
    base_url: str | None = typer.Option(
        None,
        "--base-url",
        envvar="HONCHO_BASE_URL",
        help="Honcho API URL (e.g. https://api.honcho.dev, http://localhost:8000)",
    ),
    json_output: bool = typer.Option(False, "--json", help="Force JSON output"),
) -> None:
    """Set API key and server URL in ~/.honcho/config.json.

    Press Enter to keep the current value or type a replacement.
    Workspace / peer / session scoping is per-command via -w / -p / -s
    or HONCHO_* env vars — never persisted.
    """

    if json_output:
        set_json_mode(True)

    file_key, file_url = _read_file_values()
    key_val = _pick(api_key, file_key)
    url_val = _pick(base_url, file_url).strip()

    if not use_json():
        _console.print()
        _console.print(
            Panel(
                f"[bold {BRAND}]{BANNER}[/bold {BRAND}]\n\n     Memory that reasons",
                expand=False,
                subtitle=f"Honcho CLI · v{__version__}",
            )
        )
        _console.print()
        _console.print()

    # Non-interactive (JSON/piped) or an explicit --api-key: manual-key path.
    # Device login needs a human at a browser, so it's TTY-only.
    if use_json() or api_key:
        _init_manual_key(key_val, url_val, file_key, file_url)
    else:
        _init_interactive(key_val, url_val, file_url)


def _init_manual_key(key_val: str, url_val: str, file_key: str, file_url: str) -> None:
    """Non-interactive path: confirm/save apiKey + URL, no device login."""
    final_key = _prompt_api_key(key_val)
    final_url = _prompt_url(url_val)
    if final_key != file_key or final_url != file_url:
        save_config(CLIConfig(base_url=final_url, api_key=final_key))
        if not use_json():
            _console.print(f"  {ICON_OK} [dim]Saved to {CONFIG_FILE}[/dim]")
    _check_connection(final_url, final_key)
    if use_json():
        print_result({"apiKey": _redact(final_key), "baseUrl": final_url})


def _init_interactive(key_val: str, url_val: str, file_url: str) -> None:
    """Interactive path: URL first (device flow needs the host), then auth method."""
    final_url = _prompt_url(url_val)
    existing = CLIConfig.load()
    has_creds = bool(key_val) or bool(existing.oauth and existing.oauth.access_token)
    # only offer browser login if the host advertises the device grant (managed)
    device_available = oauth.supports_device_login(final_url)
    method = _prompt_auth_method(has_creds, device_available)

    if method == "keep":
        if final_url != file_url:
            existing.base_url = final_url
            save_config(existing)
            _console.print(f"  {ICON_OK} [dim]Saved to {CONFIG_FILE}[/dim]")
        # refresh an expired token so "keep" behaves like every live command;
        # a failed refresh surfaces as the connectivity check below, not an abort
        with contextlib.suppress(typer.Exit):
            maybe_refresh_token(existing)
        _check_connection(final_url, existing.resolved_api_key())
        return

    if method == "device":
        # Find out now, not after the browser step, that the result can't be saved.
        try:
            check_config_file()
        except ConfigFileError as e:
            print_error("config_unreadable", str(e))
            raise typer.Exit(1) from e
        tokens = _device_login(final_url)
        save_config(CLIConfig(base_url=final_url, oauth=tokens))
        _console.print(f"  {ICON_OK} [dim]Saved to {CONFIG_FILE}[/dim]")
        _check_connection(final_url, tokens.access_token)
        return

    # paste a key
    final_key = _prompt_api_key("")
    save_config(CLIConfig(base_url=final_url, api_key=final_key))
    _console.print(f"  {ICON_OK} [dim]Saved to {CONFIG_FILE}[/dim]")
    _check_connection(final_url, final_key)


def _prompt_auth_method(has_creds: bool, device_available: bool) -> str:
    """Ask how to authenticate. Returns ``device`` / ``key`` / ``keep``.

    ``device`` is only offered when the host advertises the device grant; when
    it doesn't, pasting a key is the only login path.
    """
    _console.print("  [dim]How do you want to authenticate?[/dim]")
    options: list[str] = []
    if device_available:
        options.append("device")
        _console.print(
            f"  [dim]({len(options)})[/dim] Log in with your browser (device code)"
        )
    options.append("key")
    _console.print(f"  [dim]({len(options)})[/dim] Paste an API key")
    if has_creds:
        options.append("keep")
        _console.print(f"  [dim]({len(options)})[/dim] Keep current credentials")
    # default to keeping existing creds so a returning user pressing Enter doesn't
    # get dropped into an unwanted browser login that overwrites them
    default = str(options.index("keep") + 1) if "keep" in options else "1"
    choice = typer.prompt(
        "  Choice", default=default, show_default=True, prompt_suffix=": "
    ).strip()
    try:
        idx = int(choice)
    except ValueError:
        return options[0]
    # explicit 1..len bounds — bare `options[idx - 1]` would let "0"/negatives
    # wrap to the tail of the list via Python's negative indexing
    if 1 <= idx <= len(options):
        return options[idx - 1]
    return options[0]


def _device_login(base_url: str) -> OAuthTokens:
    """Run the device-authorization flow and return the minted tokens.

    Prints the user code + verification URL, opens the browser best-effort, and
    blocks on the poll loop until the user approves. Exits non-zero on denial,
    expiry, or interrupt.
    """
    endpoints = oauth.resolve_endpoints(base_url)
    try:
        device = oauth.request_device_code(endpoints)
    except oauth.OAuthFlowError as e:
        _console.print(f"  {ICON_FAIL} [red]Could not start device login[/red]: {e}")
        raise typer.Exit(1) from None

    _console.print()
    _console.print(
        f"  Enter this code to authorize: [bold {BRAND}]{device.user_code}[/bold {BRAND}]"
    )
    _console.print(f"  [dim]at[/dim] {device.verification_uri}")
    _console.print()
    # Headless is expected: the URL is printed above.
    with contextlib.suppress(Exception):
        webbrowser.open(device.verification_uri_complete)

    try:
        with _console.status("Waiting for approval…", spinner="dots"):
            tokens = oauth.poll_for_token(endpoints, device)
    except oauth.AccessDenied:
        _console.print(f"  {ICON_FAIL} [red]Authorization denied[/red]")
        raise typer.Exit(1) from None
    except (oauth.DeviceCodeExpired, oauth.AuthorizationTimeout):
        _console.print(
            f"  {ICON_FAIL} [red]Code expired[/red] — run `honcho init` to try again"
        )
        raise typer.Exit(1) from None
    except oauth.OAuthFlowError as e:
        _console.print(f"  {ICON_FAIL} [red]Login failed[/red]: {e}")
        raise typer.Exit(1) from None
    except KeyboardInterrupt:
        _console.print(f"  {ICON_FAIL} [red]Cancelled[/red]")
        raise typer.Exit(1) from None

    return OAuthTokens.from_response(
        tokens,
        client_id=endpoints.client_id,
        scope_fallback=endpoints.scope,
        host=base_url,
    )


def _prompt_api_key(value: str) -> str:
    """Prompt for API key.

    When a key already exists (from env var or config file), the user picks
    between keeping it or entering a replacement.  When no key exists, the
    user can paste one or press Enter to skip (local dev with auth disabled
    doesn't need a key).
    """
    if use_json():
        return value

    if value:
        redacted = _redact(value)
        _console.print(f"  [dim]Current API key: {redacted}[/dim]")
        _console.print("  [dim](1)[/dim] Keep current key")
        _console.print("  [dim](2)[/dim] Enter a new key")
        choice = typer.prompt(
            "  Choice", default="1", show_default=True, prompt_suffix=": "
        ).strip()
        if choice == "2":
            raw = typer.prompt(
                "  API key", default="", show_default=False, prompt_suffix=": "
            ).strip()
            return raw
        return value
    else:
        _console.print("  [dim]Not needed for local dev — press Enter to skip[/dim]")
        raw = typer.prompt(
            "  API key", default="", show_default=False, prompt_suffix=": "
        ).strip()
        return raw


def _normalize_url(url: str) -> str:
    """Strip whitespace from the URL."""
    return url.strip()


def _prompt_url(value: str) -> str:
    """Prompt for Honcho URL. Shows current value as the default; Enter keeps it.

    First run defaults to DEFAULT_BASE_URL. After that, whatever is saved
    in config becomes the default so the user isn't fighting back to their
    custom URL every time.
    """
    if use_json():
        if value:
            return _normalize_url(value)
        print_error("MISSING_VALUE", "Honcho URL is required", {})
        raise typer.Exit(1)

    default = _normalize_url(value) if value else DEFAULT_BASE_URL
    _console.print(
        "  [dim]Use https://api.honcho.dev for the hosted Honcho instance[/dim]"
    )
    while True:
        raw = typer.prompt(
            "  Honcho URL", default=default, show_default=True, prompt_suffix=": "
        ).strip()
        url = _normalize_url(raw)
        if url.startswith(("http://", "https://")):
            return url
        _console.print("  [red]URL must start with http:// or https://[/red]")


def _check_connection(base_url: str, api_key: str) -> None:

    if not use_json():
        _console.print(
            f"\n  {ICON_RUN} [dim]Testing connection to {base_url}...[/dim]", end=" "
        )
    ok, detail = _test_connection(base_url, api_key)
    if not ok:
        if use_json():
            print_error("CONNECTION_FAILED", detail, {"base_url": base_url})
        else:
            _console.print(f"{ICON_FAIL} [red]Failed[/red]: {detail}")
        raise typer.Exit(1)
    if not use_json():
        _console.print(f"{ICON_OK} [green]Connected[/green]")


# --------------------------------------------------------------------------- #
# honcho doctor


def _auth_mode_detail(config: CLIConfig) -> str:
    """Human summary of which credential the CLI will use."""
    if config.api_key_from_env:
        return "API key (HONCHO_API_KEY)"
    tokens = config.usable_oauth()
    if tokens is not None:
        if tokens.access_valid():
            secs = max(int(tokens.access_expires_at - time.time()), 0)
            return f"OAuth device token (expires in {secs // 60}m)"
        if config.api_key:
            return "API key (OAuth token expired)"
        return "OAuth device token (expired — will refresh)"
    if config.api_key:
        return "API key"
    return "missing — run `honcho init`"


def doctor(
    json_output: bool = typer.Option(False, "--json", help="Force JSON output"),
) -> None:
    """Verify config and connectivity. Scope with -w / -p to check workspace, peer, and queue health."""

    if json_output:
        set_json_mode(True)

    checks: list[dict[str, Any]] = []

    def _add(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"check": name, "ok": ok, "detail": detail})
        if not use_json():
            icon = ICON_OK if ok else ICON_FAIL
            line = f"  {icon}  {name:<22}"
            if detail:
                line += f"  [dim]{detail}[/dim]"
            _console.print(line)

    if not use_json():
        _console.print(f"\n[bold {BRAND}]Honcho Doctor[/bold {BRAND}]\n")

    config = get_resolved_config()
    # Refresh an expired OAuth token if we can; a failure surfaces as a failed
    # connectivity check below rather than aborting the diagnostic.
    with contextlib.suppress(typer.Exit):
        maybe_refresh_token(config)
    key = config.resolved_api_key()

    _add(
        "Config file",
        CONFIG_FILE.exists(),
        str(CONFIG_FILE) if CONFIG_FILE.exists() else f"{CONFIG_FILE} not found",
    )
    _add("Credentials configured", bool(key), _auth_mode_detail(config))

    if config.base_url and key:
        connected, detail = _test_connection(config.base_url, key)
        _add("API connectivity", connected, detail)
        if connected:
            _add(
                "Experimental features",
                True,
                _experimental_features(config.base_url, key),
            )
    else:
        _add("API connectivity", False, "skipped — no base_url or credentials")

    # Workspace / peer / queue run only when scoped via -w / -p.
    ws_ok, client = False, None
    if config.workspace_id and key:
        try:
            client = Honcho(
                base_url=config.base_url,
                api_key=key,
                workspace_id=config.workspace_id,
                default_headers=identity_headers(),
            )
            # Without creating it.
            found = existing_workspace(client)
            never_create_workspace(client)
            confirmed = found is not None or _has_sessions(client, key)
            ws_ok = True
            _add(
                "Workspace reachable",
                True,
                config.workspace_id
                if confirmed
                else f"{config.workspace_id} (this key can't confirm that it exists)",
            )
        except Exception as e:
            _add("Workspace reachable", False, f"{config.workspace_id}: {e}")
        if ws_ok and client is not None:
            try:
                q = client.queue_status()
                _add(
                    "Queue health",
                    True,
                    f"{q.completed_work_units}/{q.total_work_units} completed, {getattr(q, 'failed_work_units', 0)} failed, {q.pending_work_units} pending",
                )
            except Exception:
                _add("Queue health", True, "endpoint not available (non-critical)")

    if config.peer_id:
        if ws_ok and client is not None:
            try:
                existing_peer(client, config.peer_id)[0].get_card()
                _add("Peer exists", True, config.peer_id)
            except Exception as e:
                _add("Peer exists", False, f"{config.peer_id}: {e}")
        else:
            _add("Peer exists", False, "skipped — workspace not reachable")

    passed = sum(1 for c in checks if c["ok"])
    total = len(checks)

    if use_json():
        print_result({"checks": checks, "passed": passed, "total": total})
    else:
        color = (
            BRAND if passed == total else ("yellow" if passed > total // 2 else "red")
        )
        hint = (
            ""
            if config.workspace_id
            else "  [dim](pass -w / -p to include workspace, peer, queue checks)[/dim]"
        )
        _console.print(f"\n  [{color}]{passed}/{total}[/{color}] checks passed{hint}\n")

    # Config file + API connectivity are hard requirements.
    critical = {"Config file", "Credentials configured", "API connectivity"}
    if config.workspace_id:
        critical.add("Workspace reachable")
    if any(not c["ok"] for c in checks if c["check"] in critical):
        raise typer.Exit(1)
