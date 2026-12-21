"""Honcho's declared config surface — rendered by the generic desktop panel."""

import plugins.memory.config_schema as _core_schema
from plugins.memory.config_schema import (
    KIND_BOOL,
    KIND_JSON,
    KIND_SECRET,
    KIND_TEXT,
    ProviderConfigSchema,
    ProviderField,
)

# Older Hermes has no STORAGE_PROVIDER; newer Hermes has no STORAGE_HONCHO_HOST_BLOCK.
_STORAGE = (
    getattr(_core_schema, "STORAGE_PROVIDER", None)
    or _core_schema.STORAGE_HONCHO_HOST_BLOCK
)

# A dropdown where this Hermes has one, else a text field: a missing name here would stop the whole plugin loading.
_KIND_SELECT = getattr(_core_schema, "KIND_SELECT", None)
_Option = getattr(_core_schema, "ProviderFieldOption", None)


def _choice(*options: tuple[str, str, str]) -> tuple[str, dict]:
    """The kind and extra arguments of a field with fixed values, each (value, label, description)."""
    if _KIND_SELECT is None or _Option is None:
        return KIND_TEXT, {}
    return _KIND_SELECT, {"options": tuple(_Option(*o) for o in options)}


_MACHINE_TURNS_KIND, _MACHINE_TURNS_OPTIONS = _choice(
    ("full", "Whole turn", "Prompt and reply. Cron runs are skipped."),
    (
        "agent-only",
        "Agent's reply only",
        "The prompt is never saved as yours. Cron runs save their reply too.",
    ),
)

_SESSION_STRATEGY_KIND, _SESSION_STRATEGY_OPTIONS = _choice(
    ("per-chat", "One per chat", "Every Hermes chat gets its own Honcho session."),
    (
        "per-repo",
        "One per git repository",
        "Chats in the same repository share one session. Messaging chats stay one per chat.",
    ),
    (
        "per-directory",
        "One per directory",
        "Chats in the same working directory share one session. Messaging chats stay one per chat.",
    ),
)


def _field(key, label, kind, description, *, group, **kw) -> ProviderField:
    return ProviderField(
        key=key, label=label, kind=kind, description=description, group=group, **kw
    )


# Inline fields form the curated compact panel; the rest surface only in the full-config modal.
CONFIG_SCHEMA = ProviderConfigSchema(
    name="honcho",
    label="Honcho",
    storage=_STORAGE,
    # Literal, not attribution.attribution_url(): Hermes loads this file on its own (no package, so no
    # relative imports). tests/test_attribution.py keeps it equal to the helper's output.
    docs_url="https://docs.honcho.dev/v3/guides/integrations/hermes?utm_source=hermes&utm_medium=plugin&utm_content=config-panel",
    fields=(
        # — Connection (inline) —
        _field(
            "apiKey",
            "API key",
            KIND_SECRET,
            "Authenticate with Honcho Cloud. Not needed for a self-hosted base URL.",
            env_key="HONCHO_API_KEY",
            placeholder="Enter Honcho API key",
            inline=True,
            group="Connection",
        ),
        _field(
            "baseUrl",
            "Base URL",
            KIND_TEXT,
            "Self-hosted Honcho URL. Blank uses Honcho Cloud.",
            env_fallbacks=("HONCHO_BASE_URL",),
            placeholder="https://… (self-hosted)",
            inline=True,
            group="Connection",
        ),
        _field(
            "workspace",
            "Workspace",
            KIND_TEXT,
            "Honcho workspace ID. Defaults to the profile host.",
            inline=True,
            group="Connection",
        ),
        # — Identity (inline) —
        _field(
            "peerName",
            "Peer name",
            KIND_TEXT,
            "Your stable user peer. Unifies memory across platforms for single-user setups.",
            placeholder="e.g. eri",
            inline=True,
            group="Identity",
        ),
        _field(
            "aiPeer",
            "AI peer",
            KIND_TEXT,
            "The AI-side peer name. Defaults to the profile host.",
            inline=True,
            group="Identity",
        ),
        # — Identity —
        _field(
            "pinUserPeer",
            "Pin user peer",
            KIND_BOOL,
            "Pin the user peer to the peer name, ignoring gateway runtime identity. Unifies memory for single-user setups.",
            default="false",
            aliases=("pinPeerName",),
            group="Identity",
        ),
        _field(
            "runtimePeerPrefix",
            "Runtime peer prefix",
            KIND_TEXT,
            "Prefix applied to unknown gateway runtime user IDs.",
            placeholder="e.g. telegram_",
            group="Identity",
        ),
        _field(
            "userPeerAliases",
            "User peer aliases",
            KIND_JSON,
            "Map gateway runtime user IDs to stable Honcho peers.",
            placeholder='{"telegram_123": "eri"}',
            group="Identity",
        ),
        _field(
            "a2aSessions",
            "Bot DM sessions",
            KIND_BOOL,
            "Write DMs from other bots into their own Honcho session per sender. Off skips bot-authored turns.",
            default="true",
            group="Identity",
        ),
        _field(
            "sessionStrategy",
            "Sessions",
            _SESSION_STRATEGY_KIND,
            "Which chats share a Honcho session: each chat its own (per-chat), or every chat in the same git "
            "repository (per-repo) or working directory (per-directory).",
            default="per-chat",
            group="Identity",
            **_SESSION_STRATEGY_OPTIONS,
        ),
        _field(
            "machineTurns",
            "Automated runs",
            _MACHINE_TURNS_KIND,
            "What to save from runs no person is typing in: one-shot chat -q runs, Kanban workers, cron jobs and "
            "webhooks: full or agent-only.",
            default="full",
            group="Identity",
            **_MACHINE_TURNS_OPTIONS,
        ),
        _field(
            "observeAi",
            "Model the agent",
            KIND_BOOL,
            "Let Honcho reason about the agent's own messages and build a model of it. Off, only the user is "
            "modelled.",
            default="true",
            group="Identity",
        ),
        # — Recall —
        _field(
            "autoRecall",
            "Automatic recall",
            KIND_BOOL,
            "Add what Honcho knows about the user to each turn. Off, the agent reaches Honcho only through its "
            "tools.",
            default="true",
            group="Recall",
        ),
        _field(
            "logging",
            "Injection audit log",
            KIND_BOOL,
            "Append what each turn injected, and why, to ~/.honcho/injection.log. The record holds what Honcho "
            "said about the user verbatim.",
            default="false",
            group="Recall",
        ),
    ),
)
