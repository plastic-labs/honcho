"""Configuration schemas for hierarchical settings resolution.

Covers workspace, session, and message-level configuration as well as
the fully-resolved variants used at runtime.
"""

import datetime
from enum import Enum
from typing import Annotated, Any, Self, cast

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from src.config import settings
from src.utils.sanitization import strip_nul
from src.utils.tokens import estimate_tokens


class DreamType(str, Enum):
    """Types of dreams that can be triggered."""

    OMNI = "omni"
    # Lightweight card-only refresh: runs a single specialist restricted to
    # peer-card tools. Used for event-driven refreshes (scope membership
    # changes, cold starts) — never creates or deletes observations.
    CARD_REFRESH = "card_refresh"


def _validate_custom_instructions_budget(
    custom_instructions: str | None,
) -> str | None:
    if custom_instructions is None:
        return None
    if not custom_instructions.strip():
        return custom_instructions

    max_tokens = settings.DERIVER.MAX_CUSTOM_INSTRUCTIONS_TOKENS
    if max_tokens <= 0:
        raise ValueError("custom_instructions are not enabled for this deployment")

    if estimate_tokens(custom_instructions) > max_tokens:
        raise ValueError(
            f"custom_instructions exceeds DERIVER.MAX_CUSTOM_INSTRUCTIONS_TOKENS ({max_tokens} tokens)"
        )

    return custom_instructions


CustomInstructions = Annotated[
    str | None, AfterValidator(_validate_custom_instructions_budget)
]


class ReasoningConfiguration(BaseModel):
    enabled: bool | None = Field(
        default=None,
        description="Whether to enable reasoning functionality.",
    )
    custom_instructions: CustomInstructions = Field(
        default=None,
        description="Custom instructions for the deriver. Overrides the top-level custom_instructions at the same level. Set to an empty string to explicitly use none.",
    )


class PeerCardConfiguration(BaseModel):
    use: bool | None = Field(
        default=None,
        description="Whether to use peer card related to this peer during reasoning process.",
    )
    create: bool | None = Field(
        default=None,
        description="Whether to generate peer card based on content.",
    )
    custom_instructions: CustomInstructions = Field(
        default=None,
        description="Custom instructions for peer card updates. Added on top of the dream instructions and applied within the peer card's allowed entry kinds. Does not fall back to the top-level custom_instructions.",
    )


class SummaryConfiguration(BaseModel):
    enabled: bool | None = Field(
        default=None,
        description="Whether to enable summary functionality.",
    )
    messages_per_short_summary: int | None = Field(
        default=None,
        ge=10,
        description="Number of messages per short summary. Must be positive, greater than or equal to 10, and less than messages_per_long_summary.",
    )
    messages_per_long_summary: int | None = Field(
        default=None,
        ge=20,
        description="Number of messages per long summary. Must be positive, greater than or equal to 20, and greater than messages_per_short_summary.",
    )
    custom_instructions: CustomInstructions = Field(
        default=None,
        description="Custom instructions for session summaries. Overrides the top-level custom_instructions at the same level. Set to an empty string to explicitly use none.",
    )

    @model_validator(mode="after")
    def validate_summary_thresholds(self) -> Self:
        """Validate that short summary threshold <= long summary threshold."""
        short = self.messages_per_short_summary
        long = self.messages_per_long_summary

        if short is not None and long is not None and short >= long:
            raise ValueError(
                "messages_per_short_summary must be less than messages_per_long_summary"
            )

        return self


class DreamConfiguration(BaseModel):
    enabled: bool | None = Field(
        default=None,
        description="Whether to enable dream functionality. If reasoning is disabled, dreams will also be disabled and this setting will be ignored.",
    )
    custom_instructions: CustomInstructions = Field(
        default=None,
        description="Custom instructions for dreams. Overrides the top-level custom_instructions at the same level. Set to an empty string to explicitly use none.",
    )


class DialecticConfiguration(BaseModel):
    custom_instructions: CustomInstructions = Field(
        default=None,
        description="Custom instructions for the dialectic chat endpoints. Overrides the top-level custom_instructions at the same level. Set to an empty string to explicitly use none.",
    )


class OrganizerConfiguration(BaseModel):
    model_enabled: bool | None = Field(
        default=None,
        description="Whether the organizer works out who is who in an auto workspace past the identity rules (experimental): one model call reads the workspace's accounts and groups the ones that are one person. `false` leaves it to the rules. Unset follows the server's setting, on by default.",
    )
    apply: bool | None = Field(
        default=None,
        description="Whether the organizer links two accounts it is confident are one person (a `high` `same_person` suggestion) on its own during the dry run, instead of waiting for a person. Each one can be undone, and a dismissed suggestion is never applied. `false` leaves every suggestion for a person. Unset means `true`.",
    )
    hold_new_accounts: bool | None = Field(
        default=None,
        description="Whether records from an account first seen after the dry run wait for review (experimental): they stay out of memory until the account is linked into a person, released, or discarded. The organizer links an account it is confident about and releases one that matches no one after `hold_minutes`. `false` writes them right away. Unset follows the server's setting, on by default.",
    )
    hold_minutes: int | None = Field(
        default=None,
        ge=0,
        description="How long a held account that matches no one waits before the organizer releases it as a new person (experimental). Unset follows the server's setting, 60 by default.",
    )


class _SharedConfiguration(BaseModel):
    """The options a workspace and a session configuration share."""

    model_config = ConfigDict(extra="allow")  # pyright: ignore

    # Extra keys are allowed and stored as JSONB, which rejects NUL anywhere
    @model_validator(mode="before")
    @classmethod
    def _strip_nul(cls, data: Any) -> Any:
        return strip_nul(data)

    custom_instructions: CustomInstructions = Field(
        default=None,
        description="Custom instructions shared by the deriver, summarizer, dialectic, and dreamer. A module's own custom_instructions at the same level takes precedence, and session-level values beat workspace-level ones. Messages can only override reasoning.custom_instructions.",
    )
    reasoning: ReasoningConfiguration | None = Field(
        default=None,
        description="Configuration for reasoning functionality.",
    )
    peer_card: PeerCardConfiguration | None = Field(
        default=None,
        description="Configuration for peer card functionality. If reasoning is disabled, peer cards will also be disabled and these settings will be ignored.",
    )
    summary: SummaryConfiguration | None = Field(
        default=None,
        description="Configuration for summary functionality.",
    )
    dream: DreamConfiguration | None = Field(
        default=None,
        description="Configuration for dream functionality. If reasoning is disabled, dreams will also be disabled and these settings will be ignored.",
    )
    dialectic: DialecticConfiguration | None = Field(
        default=None,
        description="Configuration for the dialectic chat endpoints.",
    )


class WorkspaceConfiguration(_SharedConfiguration):
    """
    The set of options that can be in a workspace DB-level configuration dictionary.

    All fields are optional. Session-level configuration overrides workspace-level configuration, which overrides global configuration.
    """

    organizer: OrganizerConfiguration | None = Field(
        default=None,
        description="Configuration for the auto-workspace organizer (experimental). Workspace-level only.",
    )


class SessionConfiguration(_SharedConfiguration):
    """
    The set of options that can be in a session DB-level configuration dictionary.

    All fields are optional. Session-level configuration overrides workspace-level configuration, which overrides global configuration.
    """

    pass


class MessageConfiguration(BaseModel):
    """
    The set of options that can be in a message DB-level configuration dictionary.

    All fields are optional. Message-level configuration overrides all other configurations.
    """

    @model_validator(mode="before")
    @classmethod
    def _strip_nul(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        # Both models ignore extras. Do not recursively sanitize values that
        # will be discarded: a deeply nested unknown field must stay harmless.
        fields = {
            strip_nul(k): v
            for k, v in cast(dict[str, Any], data).items()
            if strip_nul(k) in cls.model_fields
        }
        reasoning = fields.get("reasoning")
        if isinstance(reasoning, dict):
            fields["reasoning"] = {
                strip_nul(k): strip_nul(v) if isinstance(v, str) else v
                for k, v in cast(dict[str, Any], reasoning).items()
                if strip_nul(k) in ReasoningConfiguration.model_fields
            }
        return fields

    reasoning: ReasoningConfiguration | None = Field(
        default=None,
        description="Configuration for reasoning functionality.",
    )


class ResolvedReasoningConfiguration(BaseModel):
    enabled: bool
    custom_instructions: CustomInstructions = None
    custom_instructions_source: str | None = None


class ResolvedPeerCardConfiguration(BaseModel):
    use: bool
    create: bool
    custom_instructions: CustomInstructions = None
    custom_instructions_source: str | None = None


class ResolvedSummaryConfiguration(BaseModel):
    enabled: bool
    messages_per_short_summary: int
    messages_per_long_summary: int
    custom_instructions: CustomInstructions = None
    custom_instructions_source: str | None = None


class ResolvedDreamConfiguration(BaseModel):
    enabled: bool
    custom_instructions: CustomInstructions = None
    custom_instructions_source: str | None = None


class ResolvedDialecticConfiguration(BaseModel):
    custom_instructions: CustomInstructions = None
    custom_instructions_source: str | None = None


class ResolvedConfiguration(BaseModel):
    """
    The final resolved configuration for a given message.
    Hierarchy: message > session > workspace > global configuration
    """

    reasoning: ResolvedReasoningConfiguration
    peer_card: ResolvedPeerCardConfiguration
    summary: ResolvedSummaryConfiguration
    dream: ResolvedDreamConfiguration
    dialectic: ResolvedDialecticConfiguration = Field(
        default_factory=ResolvedDialecticConfiguration
    )

    @model_validator(mode="before")
    @classmethod
    def migrate_deriver_to_reasoning(cls, data: Any) -> Any:
        """Handle v3.0.0 migration: 'deriver' was renamed to 'reasoning'."""
        if not isinstance(data, dict):
            return data

        config = cast(dict[str, Any], data)

        if "deriver" in config and "reasoning" not in config:
            config["reasoning"] = config.pop("deriver")

        return config


_JOINED_AT_SKEW = datetime.timedelta(minutes=5)


class PeerConfig(BaseModel):
    # TODO: Update description - should say "Whether honcho forms a representation of the peer itself"
    observe_me: bool | None = Field(
        default=None,
        description="Whether Honcho will use reasoning to form a representation of this peer",
    )


class SessionPeerConfig(PeerConfig):
    # TODO: Update description - should say "Whether this peer forms representations of other peers in the session"
    observe_others: bool | None = Field(
        default=None,
        description="Whether this peer should form a session-level theory-of-mind representation of other peers in the session",
    )


class SessionPeerConfigInput(SessionPeerConfig):
    """A session-peer configuration as a request sends it.

    Adds ``joined_at``, which is write-only: it is a property of the membership
    row, not of the configuration, so ``SessionPeerConfig`` (what is stored and
    returned) does not have it.
    """

    # exclude=True keeps it out of the model_dump() that writes the stored
    # configuration JSONB.
    joined_at: datetime.datetime | None = Field(
        default=None,
        exclude=True,
        description=(
            "When this peer joined the session; defaults to now for a new "
            "membership. Write-only. Set it when importing "
            "historical messages: peer_perspective search only returns messages "
            "created at or after the peer's join time. If the peer is already in "
            "the session, its join time is changed to this value. A timestamp "
            "without a timezone is read as UTC. A time more than five minutes in "
            "the future is rejected."
        ),
    )

    @field_validator("joined_at", mode="after")
    @classmethod
    def _joined_at_utc(cls, v: datetime.datetime | None) -> datetime.datetime | None:
        if v is None:
            return v
        # The column is timestamptz; asyncpg rejects a naive datetime.
        if v.tzinfo is None:
            v = v.replace(tzinfo=datetime.UTC)
        # A future join time would hide every message until then. The leeway
        # absorbs clock skew for a client that sends its own "now".
        if v > datetime.datetime.now(datetime.UTC) + _JOINED_AT_SKEW:
            raise ValueError("joined_at must not be in the future")
        return v
