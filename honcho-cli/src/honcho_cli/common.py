"""Shared runtime state, client factory, and command-level flag helpers.

Flags --json, -w, -p, -s are documented at **command-level** (the canonical
form demonstrated in the welcome panel, README, and skill files):

    honcho workspace list -w granola --json

They also parse at group-level and top-level for flexibility. All three
positions resolve identically and are idempotent — command-level is a
no-op if the same flag was already set at an outer level.
"""

from __future__ import annotations

import os
from dataclasses import replace
from typing import Any

import typer
from honcho import Honcho

from honcho_cli import oauth
from honcho_cli.config import (
    ENV_MAP,
    CLIConfig,
    ConfigFileError,
    OAuthTokens,
    get_client_kwargs,
    identity_headers,
)
from honcho_cli.lookup import existing_workspace, never_create_workspace
from honcho_cli.output import print_error, set_json_mode
from honcho_cli.validation import validate_resource_id

# Global overrides from flags (commands read these)
_global_overrides: dict[str, str | None] = {
    "workspace": None,
    "peer": None,
    "session": None,
}


def get_resolved_config():
    """Get config with global flag overrides applied.

    Overrides flow through ``validate_resource_id`` so that a malformed
    ``-w``/``-p``/``-s`` value fails fast with a structured error rather than
    reaching the API and surfacing as an opaque ``UNKNOWN_ERROR``.
    """
    config = CLIConfig.load()

    if _global_overrides["workspace"]:
        config.workspace_id = validate_resource_id(
            _global_overrides["workspace"], "workspace"
        )
    if _global_overrides["peer"]:
        config.peer_id = validate_resource_id(_global_overrides["peer"], "peer")
    if _global_overrides["session"]:
        config.session_id = validate_resource_id(
            _global_overrides["session"], "session"
        )

    return config


def save_config(config: CLIConfig) -> None:
    """Save ``config``, or exit 1 with an error when config.json can't be parsed."""
    try:
        config.save()
    except ConfigFileError as e:
        print_error("config_unreadable", str(e))
        raise typer.Exit(1) from e


def get_flag_overrides() -> dict[str, str | None]:
    """Workspace/peer/session as supplied by ``-w``/``-p``/``-s`` at any level.

    Unlike :func:`get_resolved_config`, this excludes values coming from the
    environment or config file.
    """
    return dict(_global_overrides)


def maybe_refresh_token(config: CLIConfig) -> None:
    """Refresh an expired OAuth access token in place and persist it.

    No-op when HONCHO_API_KEY is set (the env key wins, so the grant goes
    unused), when there is no grant for the current host, or when the token is
    still valid. A dead grant degrades to the saved apiKey with a warning;
    exits only when nothing is left to authenticate with.
    """
    if config.api_key_from_env:
        return
    tokens = config.usable_oauth()
    if tokens is None or tokens.access_valid():
        return

    if tokens.refresh_token:
        endpoints = oauth.resolve_endpoints(config.base_url)
        if tokens.client_id:
            endpoints = replace(endpoints, client_id=tokens.client_id)
        try:
            refreshed = oauth.refresh_access_token(endpoints, tokens.refresh_token)
        except oauth.OAuthFlowError:
            refreshed = None
        if refreshed is not None:
            # rotation-safe: persist the (possibly new) refresh token before
            # it's reused; keep the old one if the server didn't rotate
            # (refresh_token is optional). Only the grant is written: config
            # carries env overrides that must not land in the shared file.
            # Bind it to the host it was refreshed against, so a legacy
            # hostless grant refreshed under HONCHO_BASE_URL isn't later sent
            # to the saved environmentUrl.
            config.oauth = OAuthTokens.from_response(
                refreshed,
                client_id=tokens.client_id,
                scope_fallback=tokens.scope,
                refresh_fallback=tokens.refresh_token,
                host=config.base_url,
            )
            try:
                config.save(oauth_only=True)
            except ConfigFileError as e:
                # The refreshed token still works for this command; it just
                # isn't persisted until the file is repaired. The server may
                # have rotated the refresh token, so the saved one can be dead.
                typer.echo(
                    f"Warning: {e} The session was refreshed for this command "
                    "only; you may need to run `honcho init` to log in again.",
                    err=True,
                )
            return

    if config.api_key:
        typer.echo(
            "OAuth session expired; using the saved API key. "
            "Run `honcho init` to log in again.",
            err=True,
        )
        return
    print_error(
        "SESSION_EXPIRED", "OAuth session expired. Run `honcho init` to log in again."
    )
    raise typer.Exit(1)


def get_client(*, require_workspace: bool = True, must_exist: bool = False):
    """Create a Honcho client from resolved config.

    By default, refuses to build a client when no workspace is scoped — the
    SDK's get-or-create semantics would otherwise silently operate on an empty
    workspace. Commands that legitimately run without a workspace (e.g.
    ``workspace list``) pass ``require_workspace=False``.

    Commands that only read or delete pass ``must_exist=True``: a missing
    workspace is then a ``WORKSPACE_NOT_FOUND`` error, and the client never
    creates one.
    """
    config = get_resolved_config()
    if require_workspace and not config.workspace_id:
        print_error(
            "NO_WORKSPACE",
            "No workspace scoped. Pass --workspace/-w or set HONCHO_WORKSPACE_ID.",
        )
        raise typer.Exit(1)
    maybe_refresh_token(config)
    client = Honcho(**get_client_kwargs(config))
    if must_exist:
        # Imported here because the commands import this module.
        from honcho_cli.commands.workspace import _handle_error

        try:
            existing_workspace(client)
        except Exception as e:
            _handle_error(e, "workspace", config.workspace_id)
        never_create_workspace(client)
    return client, config


def same_instance(url_a: str, url_b: str) -> bool:
    """True when two base URLs name the same Honcho instance."""
    return url_a.rstrip("/") == url_b.rstrip("/")


def get_endpoint_client(
    *,
    workspace_id: str,
    base_url: str | None = None,
    api_key: str | None = None,
) -> Honcho:
    """Create a client for one side of a command that spans two instances.

    With no overrides this is the configured instance and its credentials. An
    explicit ``api_key`` always wins. A ``base_url`` that names a different
    instance never receives the configured credentials: they belong to another
    host, so that side authenticates with its own ``api_key`` or, for an
    instance with auth disabled, with nothing.
    """
    config = CLIConfig.load()
    url = base_url or config.base_url
    key = api_key
    if not key and same_instance(url, config.base_url):
        maybe_refresh_token(config)
        key = config.resolved_api_key()

    kwargs: dict[str, Any] = {
        "base_url": url,
        "workspace_id": workspace_id,
        "default_headers": identity_headers(),
    }
    if key:
        return Honcho(api_key=key, **kwargs)

    # Given no key, the SDK reads HONCHO_API_KEY itself. Hide it while the
    # client is built, or a key meant for the configured instance would be sent
    # to this one.
    env_key = ENV_MAP["api_key"]
    hidden = os.environ.pop(env_key, None)
    try:
        return Honcho(**kwargs)
    finally:
        if hidden is not None:
            os.environ[env_key] = hidden


def handle_cmd_flags(
    json_output: bool = False,
    workspace: str | None = None,
    peer: str | None = None,
    session: str | None = None,
    **_kwargs,
) -> None:
    """Apply command-level flags. Idempotent if already set by group callback."""
    if json_output:
        set_json_mode(True)

    if workspace:
        _global_overrides["workspace"] = workspace
    if peer:
        _global_overrides["peer"] = peer
    if session:
        _global_overrides["session"] = session


def add_common_options(app: typer.Typer) -> None:
    """Add a callback to a sub-app that accepts --json, -w, -p, -s."""

    @app.callback(invoke_without_command=True)
    def _callback(
        ctx: typer.Context,
        json_output: bool = typer.Option(False, "--json", help="Force JSON output"),
        workspace: str | None = typer.Option(
            None, "--workspace", "-w", help="Override workspace ID"
        ),
        peer: str | None = typer.Option(None, "--peer", "-p", help="Override peer ID"),
        session: str | None = typer.Option(
            None, "--session", "-s", help="Override session ID"
        ),
    ) -> None:
        if json_output:
            set_json_mode(True)

        if workspace:
            _global_overrides["workspace"] = workspace
        if peer:
            _global_overrides["peer"] = peer
        if session:
            _global_overrides["session"] = session

        if ctx.invoked_subcommand is None:
            typer.echo(ctx.get_help())


def format_evidence(evidence) -> dict[str, Any]:
    """Shape a dialectic `Evidence` for output.

    Evidence is collated from what the agent accessed rather than reported by
    the model, so it over-reports: a conclusion is listed because the agent
    read it, which is not proof the answer leaned on it. Messages carry
    identity only -- no content -- so they are summarised per session rather
    than listed one by one.
    """
    if evidence is None:
        return {
            "conclusions": [],
            "messages": {"total": 0, "sessions": []},
            "tool_calls": [],
        }

    sessions: dict[str, int] = {}
    for m in evidence.messages:
        sessions[m.session_id] = sessions.get(m.session_id, 0) + 1

    return {
        "conclusions": [
            {
                "id": c.id,
                "level": c.level,
                "content": c.content,
                "source_ids": list(c.source_ids or []),
                "session_id": c.session_id,
                "created_at": str(c.created_at),
            }
            for c in evidence.conclusions
        ],
        "messages": {
            "total": len(evidence.messages),
            "sessions": [
                {"session_id": sid, "count": n}
                for sid, n in sorted(sessions.items(), key=lambda kv: -kv[1])
            ],
        },
        "tool_calls": [
            {"tool_name": t.tool_name, "tool_input": t.tool_input}
            for t in evidence.tool_calls
        ],
    }
