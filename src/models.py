import datetime
import re
from logging import getLogger
from typing import Any, cast, final, override

from dotenv import load_dotenv
from nanoid import generate as generate_nanoid
from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Identity,
    Index,
    Integer,
    PrimaryKeyConstraint,
    Table,
    UniqueConstraint,
    event,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TEXT
from sqlalchemy.orm import (
    Mapped,
    MappedColumn,
    ORMExecuteState,
    mapped_column,
    relationship,
    with_loader_criteria,
)
from sqlalchemy.orm import Session as OrmSession
from sqlalchemy.schema import conv
from sqlalchemy.sql import ColumnElement, func

from src.config import settings
from src.utils.types import DocumentLevel, TaskType, VectorSyncState

from .db import CROSS_TENANT, Base, tenant_context

load_dotenv(override=True)

_VECTOR_DIM: int = settings.EMBEDDING.VECTOR_DIMENSIONS

logger = getLogger(__name__)


# The tenant a single-tenant / self-host deployment operates as when TENANT_ID
# is unset, and the bootstrap tenants row the migration seeds in that case.
# region ai
# New tenant-scoped rows default to the current tenant (tenant_context, when one
# is bound) or instance_tenant_id() when no tenant is in scope (flag off).
# endregion
DEFAULT_TENANT_ID = "default"


def instance_tenant_id() -> str:
    """The tenant a flag-off instance operates as: TENANT_ID, else 'default'."""
    # region ai
    # The migrations read it too, and two write it into a function body as a SQL
    # literal (no bind there); TENANT_ID's pattern (alphanumerics, '_' and '-')
    # keeps it a safe one.
    # endregion
    return settings.TENANT_ID or DEFAULT_TENANT_ID


def _default_tenant_id() -> str:
    """Model-side default for tenant_id columns: the bound tenant; flag-off with
    none bound, the instance's tenant; flag-on with none bound, raises."""
    # region ai
    # Populates every ORM create without threading tenant_id through call sites.
    # Intentionally NOT a DB-level default: that would need a migration and could
    # silently stamp a tenant on a flag-on row that forgot to set one (tracked_db
    # fail-closes that case instead). Flag-on with no tenant bound raises for
    # the same reason: the instance tenant is a single-tenant id, and stamping it
    # on a multi-tenant row would file the row under the wrong tenant silently.
    # (tracked_db already refuses an unbound session; this also covers inserts
    # on service_db, which binds no tenant.)
    # endregion
    tenant = tenant_context.get()
    if tenant:
        return tenant
    if settings.MULTI_TENANT:
        raise ValueError(
            "tenant_id default requires a bound tenant when MULTI_TENANT is "
            + "enabled; set tenant_context or pass tenant_id explicitly"
        )
    return instance_tenant_id()


def scoped_tenant_id() -> str:
    """The tenant_id a tenant-scoped read filters on explicitly."""
    # region ai
    # The bound tenant, or instance_tenant_id() flag-off: the same value
    # _default_tenant_id stamps on writes. Under MULTI_TENANT with no tenant bound
    # it raises rather than read the instance tenant (tracked_db fail-closes the
    # same case). Binding tenant_id explicitly, not only through RLS, lets the
    # (tenant_id, ...) indexes give order flag-off too, where no policy supplies it.
    # endregion
    tenant = tenant_context.get()
    if tenant:
        return tenant
    if settings.MULTI_TENANT:
        raise ValueError(
            "no tenant bound under MULTI_TENANT; a tenant-scoped read needs one"
        )
    return instance_tenant_id()


def with_cached_tenant(data: dict[str, Any]) -> dict[str, Any]:
    """A cached row's fields plus its tenant_id, ready to rebuild the ORM object."""
    # region ai
    # Cached rows (the workspace/peer/session/collection entries) leave tenant_id
    # out so the entry stays in the previous release's format: during a rolling
    # deploy both releases share the cache, and each must read the other's entries
    # and clear them on write. The tenant is still known here: flag-on the cache
    # key is prefixed with the bound tenant, so the entry is that tenant's row, and
    # flag-off every row carries the instance tenant. tenant_id leads the composite
    # PK, so the rebuilt object needs it for merge/update to locate its row.
    # endregion
    return {**data, "tenant_id": scoped_tenant_id()}


class TenantPartitioned:
    """Mixin for the models whose table has RLS and is HASH partitioned by tenant_id.

    See _add_tenant_predicate.
    """

    # with_loader_criteria reads this attribute when it analyzes the criteria.
    # Each model declares its own tenant_id, which replaces this one.
    tenant_id: Mapped[str] = mapped_column(TEXT)


# Association table for many-to-many relationship between sessions and peers
session_peers_table = Table(
    "session_peers",
    Base.metadata,
    # ai: tenant_id leads the all-natural-key PK and is the HASH partition key.
    Column(
        "tenant_id",
        TEXT,
        ForeignKey("tenants.tenant_id"),
        primary_key=True,
        nullable=False,
        default=_default_tenant_id,
    ),
    Column(
        "workspace_name",
        TEXT,
        primary_key=True,
        nullable=False,
    ),
    Column(
        "session_name",
        TEXT,
        primary_key=True,
        nullable=False,
    ),
    Column("peer_name", TEXT, primary_key=True, nullable=False),
    Column(
        "configuration",
        JSONB,
        default=dict,
        nullable=False,
        server_default=text("'{}'::jsonb"),
    ),
    Column(
        "internal_metadata",
        JSONB,
        default=dict,
        nullable=False,
        server_default=text("'{}'::jsonb"),
    ),
    Column(
        "joined_at",
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    ),
    Column(
        "left_at",
        DateTime(timezone=True),
        nullable=True,
    ),
    # Composite foreign key constraint for workspaces
    ForeignKeyConstraint(
        ["workspace_name", "tenant_id"],
        ["workspaces.name", "workspaces.tenant_id"],
        name="fk_session_peers_ws_tenant_workspaces",
    ),
    # Composite foreign key constraint for sessions
    ForeignKeyConstraint(
        ["session_name", "workspace_name", "tenant_id"],
        ["sessions.name", "sessions.workspace_name", "sessions.tenant_id"],
        name="fk_session_peers_session_ws_tenant_sessions",
    ),
    # Composite foreign key constraint for peers
    ForeignKeyConstraint(
        ["peer_name", "workspace_name", "tenant_id"],
        ["peers.name", "peers.workspace_name", "peers.tenant_id"],
        name="fk_session_peers_peer_ws_tenant_peers",
    ),
    # This index serves the sessions of one peer. tenant_id is first, so the scan
    # stays in one tenant (revision b3c890d417d1).
    Index(
        "ix_session_peers_tenant_workspace_peer",
        "tenant_id",
        "workspace_name",
        "peer_name",
        "session_name",
    ),
    postgresql_partition_by="HASH (tenant_id)",
)


@final
class Tenant(Base):
    """One row per tenant; the FK target for every tenant-scoped table's ``tenant_id``."""

    # region ai
    # Home for per-tenant facts with nowhere else to live:
    #   - vector_correlation_id: the tenant's external vector-store namespace key,
    #     preserved so the namespace stays stable if the tenant's app name changes
    #     (existing vectors resolve without a full, paid re-embed).
    # endregion
    __tablename__: str = "tenants"
    tenant_id: Mapped[str] = mapped_column(TEXT, primary_key=True)
    vector_correlation_id: Mapped[str | None] = mapped_column(TEXT, nullable=True)
    # region ai
    # The effect, not the reason: "do not claim this tenant's work". The control
    # plane decides WHY (billing, a noisy-neighbour kill switch, a maintenance
    # freeze)
    # and mirrors the result here through the registry's PATCH; the deriver
    # reads it in SQL wherever it takes work (crud.deriver.not_paused_clause).
    # Never consulted to decide whether to pause — only whether to claim.
    # endregion
    derivation_paused: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false")
    )
    # region ai
    # The deletion fence, set by DELETE /v3/tenants/{id} and never cleared:
    # derivation stays paused (crud.tenant.update_tenant refuses to resume it),
    # and the purge reconciler deletes the tenant's data and finally this row.
    # endregion
    purge_requested_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    __table_args__ = (
        # ai: the claim's NOT EXISTS probe and the paused-tenant list read only the
        # paused subset; the partial index keeps both small however large tenants grows.
        Index(
            "ix_tenants_derivation_paused",
            "tenant_id",
            postgresql_where=text("derivation_paused"),
        ),
        # ai: the purge reconciler scans only the purging subset.
        Index(
            "ix_tenants_purge_requested",
            "tenant_id",
            postgresql_where=text("purge_requested_at IS NOT NULL"),
        ),
        # ai: the key names the tenant's vector-store namespaces, so two tenants
        # holding one would share them; NULL (not yet set) is exempt.
        Index(
            "uq_tenants_vector_correlation_id",
            "vector_correlation_id",
            unique=True,
            postgresql_where=text("vector_correlation_id IS NOT NULL"),
        ),
    )


@final
class TenantPurgeNamespace(Base):
    """A vector namespace a purging tenant owns, recorded before the rows that
    name it are deleted, and marked ``deleted_at`` once the namespace is gone."""

    # region ai
    # A service table above tenant scope, like tenants itself: no RLS, not
    # partitioned, read and written only on service sessions by the purge
    # reconciler. The FK cascades because these rows
    # are the purge's own bookkeeping: the reconciler deletes the tenant row
    # only once every namespace here is marked deleted, so the cascade only
    # ever removes finished records.
    # endregion
    __tablename__: str = "tenant_purge_namespaces"
    tenant_id: Mapped[str] = mapped_column(
        TEXT,
        ForeignKey("tenants.tenant_id", ondelete="CASCADE"),
        primary_key=True,
    )
    namespace: Mapped[str] = mapped_column(TEXT, primary_key=True)
    deleted_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


@final
class Workspace(Base, TenantPartitioned):
    __tablename__: str = "workspaces"
    # region ai
    # tenant_id is the HASH partition key and leads the composite PK, so it is
    # declared first. It FKs to the local tenants mirror (see Tenant).
    # endregion
    tenant_id: Mapped[str] = mapped_column(
        TEXT,
        ForeignKey("tenants.tenant_id"),
        nullable=False,
        default=_default_tenant_id,
    )
    id: Mapped[str] = mapped_column(TEXT, default=generate_nanoid)
    name: Mapped[str] = mapped_column(TEXT)
    deleted_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )
    h_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, default=dict, server_default=text("'{}'::jsonb")
    )
    internal_metadata: Mapped[dict[str, Any]] = mapped_column(
        "internal_metadata", JSONB, default=dict, server_default=text("'{}'::jsonb")
    )
    configuration: Mapped[dict[str, Any]] = mapped_column(
        JSONB, default=dict, server_default=text("'{}'::jsonb")
    )
    # Generation counter for the deletion lifecycle barrier
    deletion_generation: Mapped[int] = mapped_column(
        Integer, default=0, server_default=text("0")
    )
    # When the workspace was created as an auto workspace. Set at creation and
    # never changed: a workspace is auto from the start or not at all. It is a
    # column, not a configuration key, because PUT /workspaces replaces the whole
    # configuration and would drop a key it was not sent.
    auto_enabled_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # When an auto workspace started deriving all at once, which ends the dry
    # run of every source (`crud.ingest_dry_run`); a derive of one source ends
    # only that source's (`IngestDerivedSource`). Set once, under the exclusive
    # ingest fence, and never cleared: a reset doesn't undo memory already built.
    ingest_derived_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # An auto workspace whose records ingest changed since its suggestions were
    # last queued for a refresh: when the first such change came, and the
    # latest. Both are cleared when a refresh is queued (`crud.ingest_refresh`).
    organize_pending_since: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    organize_changed_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # When the next held account's hold window ends (`crud.ingest_hold`), so a
    # refresh comes due then; set by each refresh, cleared when one is queued.
    organize_hold_due_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    sessions = relationship(
        "Session", back_populates="workspace", cascade="all, delete, delete-orphan"
    )
    peers = relationship(
        "Peer", back_populates="workspace", cascade="all, delete, delete-orphan"
    )
    webhook_endpoints = relationship("WebhookEndpoint", back_populates="workspace")

    __table_args__ = (
        # region ai
        # Partitioned by HASH(tenant_id): Postgres requires the partition key in
        # the PK and in every UNIQUE. `name` is unique WITHIN a tenant, not
        # globally — many tenants share the SDK-default "default" workspace.
        # endregion
        PrimaryKeyConstraint("tenant_id", "id"),
        UniqueConstraint("tenant_id", "name"),
        CheckConstraint("length(id) = 21", name="id_length"),
        CheckConstraint("length(name) <= 512", name=conv("ck_apps_name_length")),
        CheckConstraint("id ~ '^[A-Za-z0-9_-]+$'", name="id_format"),
        # The workspaces waiting for a refresh, for the cross-tenant sweep.
        Index(
            "ix_workspaces_organize_pending",
            "organize_pending_since",
            postgresql_where=text("organize_pending_since IS NOT NULL"),
        ),
        Index(
            "ix_workspaces_organize_hold_due",
            "organize_hold_due_at",
            postgresql_where=text("organize_hold_due_at IS NOT NULL"),
        ),
        {"postgresql_partition_by": "HASH (tenant_id)"},
    )


@final
class Peer(Base, TenantPartitioned):
    __tablename__: str = "peers"
    tenant_id: Mapped[str] = mapped_column(
        TEXT,
        ForeignKey("tenants.tenant_id"),
        nullable=False,
        default=_default_tenant_id,
    )
    id: Mapped[str] = mapped_column(TEXT, default=generate_nanoid)
    deleted_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    name: Mapped[str] = mapped_column(TEXT, nullable=False)
    h_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, default=dict, server_default=text("'{}'::jsonb")
    )
    internal_metadata: Mapped[dict[str, Any]] = mapped_column(
        "internal_metadata", JSONB, default=dict, server_default=text("'{}'::jsonb")
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    # region ai
    # workspace_name's FK to workspaces is now the composite (below), since
    # workspaces.name is only unique within a tenant.
    # endregion
    workspace_name: Mapped[str] = mapped_column(TEXT, nullable=False)
    configuration: Mapped[dict[str, Any]] = mapped_column(
        JSONB, default=dict, server_default=text("'{}'::jsonb")
    )

    workspace = relationship("Workspace", back_populates="peers")
    sessions = relationship(
        "Session", secondary=session_peers_table, back_populates="peers"
    )

    __table_args__ = (
        PrimaryKeyConstraint("tenant_id", "id"),
        UniqueConstraint("tenant_id", "name", "workspace_name"),
        ForeignKeyConstraint(
            ["workspace_name", "tenant_id"],
            ["workspaces.name", "workspaces.tenant_id"],
            name="fk_peers_ws_tenant_workspaces",
        ),
        # This index serves the peer list of one workspace, in the order of the list.
        Index(
            "ix_peers_tenant_workspace_created",
            "tenant_id",
            "workspace_name",
            "created_at",
            "id",
        ),
        Index(
            "ix_peers_tenant_workspace_deleted",
            "tenant_id",
            "workspace_name",
            "name",
            postgresql_where=text("deleted_at IS NOT NULL"),
        ),
        CheckConstraint("length(id) = 21", name="id_length"),
        CheckConstraint("length(name) <= 512", name=conv("ck_users_name_length")),
        CheckConstraint("id ~ '^[A-Za-z0-9_-]+$'", name="id_format"),
        {"postgresql_partition_by": "HASH (tenant_id)"},
    )

    def __repr__(self) -> str:
        return f"Peer(tenant_id={self.tenant_id}, id={self.id}, name={self.name}, workspace_name={self.workspace_name}, created_at={self.created_at}, h_metadata={self.h_metadata}, configuration={self.configuration})"


@final
class Session(Base, TenantPartitioned):
    __tablename__: str = "sessions"
    tenant_id: Mapped[str] = mapped_column(
        TEXT,
        ForeignKey("tenants.tenant_id"),
        nullable=False,
        default=_default_tenant_id,
    )
    id: Mapped[str] = mapped_column(TEXT, default=generate_nanoid)
    deleted_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    name: Mapped[str] = mapped_column(TEXT)
    is_active: Mapped[bool] = mapped_column(default=True, server_default=text("true"))
    h_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, default=dict, server_default=text("'{}'::jsonb")
    )
    internal_metadata: Mapped[dict[str, Any]] = mapped_column(
        "internal_metadata", JSONB, default=dict, server_default=text("'{}'::jsonb")
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    workspace_name: Mapped[str] = mapped_column(TEXT, nullable=False)
    configuration: Mapped[dict[str, Any]] = mapped_column(
        JSONB, default=dict, server_default=text("'{}'::jsonb")
    )
    # Generation counter for the deletion lifecycle barrier
    deletion_generation: Mapped[int] = mapped_column(
        Integer, default=0, server_default=text("0")
    )

    workspace = relationship("Workspace", back_populates="sessions")
    peers = relationship(
        "Peer", secondary=session_peers_table, back_populates="sessions"
    )
    messages = relationship("Message", back_populates="session")

    __table_args__ = (
        PrimaryKeyConstraint("tenant_id", "id"),
        UniqueConstraint("tenant_id", "name", "workspace_name"),
        ForeignKeyConstraint(
            ["workspace_name", "tenant_id"],
            ["workspaces.name", "workspaces.tenant_id"],
            name="fk_sessions_ws_tenant_workspaces",
        ),
        # This index serves the session list of one workspace, in the order of the list.
        Index(
            "ix_sessions_tenant_workspace_created",
            "tenant_id",
            "workspace_name",
            "created_at",
            "id",
        ),
        Index(
            "ix_sessions_tenant_workspace_deleted",
            "tenant_id",
            "workspace_name",
            "name",
            postgresql_where=text("deleted_at IS NOT NULL"),
        ),
        CheckConstraint("length(name) <= 512", name="name_length"),
        CheckConstraint("length(id) = 21", name="id_length"),
        CheckConstraint("id ~ '^[A-Za-z0-9_-]+$'", name="id_format"),
        {"postgresql_partition_by": "HASH (tenant_id)"},
    )

    def __repr__(self) -> str:
        return f"Session(tenant_id={self.tenant_id}, id={self.id}, name={self.name}, workspace_name={self.workspace_name}, is_active={self.is_active}, created_at={self.created_at}, h_metadata={self.h_metadata})"


@final
class Message(Base, TenantPartitioned):
    __tablename__: str = "messages"
    deleted_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    tenant_id: Mapped[str] = mapped_column(
        TEXT,
        ForeignKey("tenants.tenant_id"),
        nullable=False,
        default=_default_tenant_id,
    )
    id: Mapped[int] = mapped_column(BigInteger, Identity(), autoincrement=True)
    public_id: Mapped[str] = mapped_column(TEXT, default=generate_nanoid)
    # NOTE: Messages in Honcho 2.0 could historically be stored outside of a session.
    # We have since assigned all of these messages to a default session.
    session_name: Mapped[str] = mapped_column(TEXT, nullable=False)
    content: Mapped[str] = mapped_column(TEXT)
    h_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, default=dict, server_default=text("'{}'::jsonb")
    )
    internal_metadata: Mapped[dict[str, Any]] = mapped_column(
        "internal_metadata", JSONB, default=dict, server_default=text("'{}'::jsonb")
    )
    token_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    seq_in_session: Mapped[int] = mapped_column(BigInteger, nullable=False)

    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )
    # Note: Foreign key relationships established via composite ForeignKeyConstraint below
    peer_name: Mapped[str] = mapped_column(TEXT)
    workspace_name: Mapped[str] = mapped_column(TEXT)

    session = relationship("Session", back_populates="messages")

    __table_args__ = (
        PrimaryKeyConstraint("tenant_id", "id"),
        # ai: (tenant_id, public_id) is the unique that message_embeddings' FK targets.
        UniqueConstraint("tenant_id", "public_id"),
        CheckConstraint("length(public_id) = 21", name="public_id_length"),
        CheckConstraint("public_id ~ '^[A-Za-z0-9_-]+$'", name="public_id_format"),
        CheckConstraint("length(content) <= 65535", name="content_length"),
        # Composite foreign key constraint for sessions
        ForeignKeyConstraint(
            ["session_name", "workspace_name", "tenant_id"],
            ["sessions.name", "sessions.workspace_name", "sessions.tenant_id"],
            name="fk_messages_session_ws_tenant_sessions",
        ),
        # Composite foreign key constraint for peers
        ForeignKeyConstraint(
            ["peer_name", "workspace_name", "tenant_id"],
            ["peers.name", "peers.workspace_name", "peers.tenant_id"],
            name="fk_messages_peer_ws_tenant_peers",
        ),
        # This index holds the messages of one session in id order, with created_at
        # and token_count. Session context and the deriver batch get the token_count
        # sum from the index only. It replaces ix_messages_session_lookup (revision
        # a3f9c2e81d47).
        Index(
            "ix_messages_session_tokens",
            "tenant_id",
            "workspace_name",
            "session_name",
            "id",
            postgresql_include=["created_at", "token_count"],
        ),
        Index(
            "ix_messages_peer_lookup",
            "tenant_id",
            "workspace_name",
            "peer_name",
            "created_at",
        ),
        # The messages of one workspace by time. The outline finds what was recently
        # active, and counts messages, from the index only.
        Index(
            "ix_messages_tenant_workspace_recent",
            "tenant_id",
            "workspace_name",
            "created_at",
            postgresql_include=["session_name", "peer_name"],
            postgresql_where=text("deleted_at IS NULL"),
        ),
        UniqueConstraint(
            "tenant_id",
            "workspace_name",
            "session_name",
            "seq_in_session",
            name="uq_messages_tenant_id_ws_session_seq",
        ),
        Index(
            "ix_messages_tenant_content_fts",
            "tenant_id",
            "workspace_name",
            text("to_tsvector('english', content)"),
            postgresql_using="gin",
        ),
        # Trigram index so content ILIKE '%q%' in message search can use an index.
        Index(
            "ix_messages_tenant_content_trgm",
            "tenant_id",
            "workspace_name",
            "content",
            postgresql_using="gin",
            postgresql_ops={"content": "gin_trgm_ops"},
        ),
        {"postgresql_partition_by": "HASH (tenant_id)"},
    )

    @override
    def __repr__(self) -> str:
        return f"Message(tenant_id={self.tenant_id}, id={self.id}, session_name={self.session_name}, peer_name={self.peer_name}, content={self.content})"


MESSAGE_TEXT_MATCHES = "message_text_search_page"
MESSAGE_TEXT_MATCHES_ARGS = (
    "(text, text, text, text, boolean, text[], text[],"
    + " timestamp with time zone, timestamp with time zone,"
    + " text[], timestamp with time zone[], timestamp with time zone[],"
    + " double precision, timestamp with time zone, bigint, integer)"
)


def message_text_matches_ddl(schema: str) -> tuple[str, ...]:
    """Creates ``message_text_search_page``, one ordered page of the live messages
    of a workspace whose content matches a search query, as SECURITY DEFINER.

    Row-level security keeps ILIKE and @@ from being evaluated ahead of the
    policy, because they are not LEAKPROOF and their errors could reveal another
    tenant's content. So under RLS they cannot be index conditions, and a text
    search scans the workspace. This function runs as its owner, which bypasses
    RLS, checks the tenant itself, and can use the content indexes.

    Besides the query it takes the conditions a search's filters impose on
    session, author and creation time, and the membership windows of a peer
    whose perspective the search takes: a message is kept only if it was written
    in one of those sessions while the peer was a member (``p_window_sessions``,
    ``p_window_from`` and ``p_window_to``, one entry per membership, ``to`` NULL
    for one still open). NULL imposes nothing. Postgres plans them together with
    the text match and can start from whichever index is most selective. The
    caller still applies its full filter to the rows returned.
    """
    name = f'"{schema}".{MESSAGE_TEXT_MATCHES}'
    create = f"""
CREATE OR REPLACE FUNCTION {name}(
    p_tenant text, p_workspace text, p_query text, p_pattern text, p_use_fts boolean,
    p_sessions text[], p_peers text[],
    p_created_from timestamp with time zone, p_created_to timestamp with time zone,
    p_window_sessions text[], p_window_from timestamp with time zone[],
    p_window_to timestamp with time zone[],
    p_after_rank double precision, p_after_created_at timestamp with time zone,
    p_after_id bigint,
    p_limit integer
) RETURNS TABLE (id bigint, created_at timestamp with time zone, rank double precision)
LANGUAGE plpgsql STABLE SECURITY DEFINER
SET search_path = pg_catalog, pg_temp
AS $$
DECLARE
    match text := 'm.content ILIKE $2 ESCAPE ' || quote_literal('\\');
    rank_expr text := '0::double precision';
    scope text := '';
    after text := '';
BEGIN
    IF p_tenant IS NULL OR p_tenant IS DISTINCT FROM current_setting('app.tenant', true)
    THEN
        RETURN;
    END IF;
    IF p_use_fts THEN
        match := 'to_tsvector(''english'', m.content)'
            || ' @@ plainto_tsquery(''english'', $3) OR ' || match;
        rank_expr := 'coalesce(ts_rank(to_tsvector(''english'', m.content),'
            || ' plainto_tsquery(''english'', $3)), 0)::double precision';
    END IF;
    IF p_sessions IS NOT NULL THEN
        scope := scope || ' AND m.session_name = ANY($8)';
    END IF;
    IF p_peers IS NOT NULL THEN
        scope := scope || ' AND m.peer_name = ANY($9)';
    END IF;
    IF p_created_from IS NOT NULL THEN
        scope := scope || ' AND m.created_at >= $10';
    END IF;
    IF p_created_to IS NOT NULL THEN
        scope := scope || ' AND m.created_at <= $11';
    END IF;
    IF p_window_sessions IS NOT NULL THEN
        scope := scope || ' AND EXISTS (SELECT 1 FROM unnest($12, $13, $14)'
            || ' AS w(session_name, joined_at, left_at)'
            || ' WHERE w.session_name = m.session_name'
            || ' AND m.created_at >= w.joined_at'
            || ' AND (w.left_at IS NULL OR m.created_at <= w.left_at))';
    END IF;
    IF p_after_id IS NOT NULL THEN
        after := ' AND (' || rank_expr || ', m.created_at, m.id) < ($4, $5, $6)';
    END IF;
    RETURN QUERY EXECUTE 'SELECT m.id, m.created_at, ' || rank_expr
        || ' FROM "{schema}".messages AS m'
        || ' WHERE m.tenant_id = ' || quote_literal(p_tenant)
        || ' AND m.workspace_name = $1 AND m.deleted_at IS NULL'
        || scope || ' AND (' || match || ')' || after
        || ' ORDER BY 3 DESC, m.created_at DESC, m.id DESC LIMIT $7'
        USING p_workspace, p_pattern, p_query, p_after_rank, p_after_created_at,
            p_after_id, p_limit, p_sessions, p_peers, p_created_from, p_created_to,
            p_window_sessions, p_window_from, p_window_to;
END
$$
"""  # nosec B608
    revoke = f"REVOKE ALL ON FUNCTION {name}{MESSAGE_TEXT_MATCHES_ARGS} FROM PUBLIC"
    return (create, revoke)


@final
class MessageEmbedding(Base, TenantPartitioned):
    __tablename__: str = "message_embeddings"

    tenant_id: Mapped[str] = mapped_column(
        TEXT,
        ForeignKey("tenants.tenant_id"),
        nullable=False,
        default=_default_tenant_id,
    )
    id: Mapped[int] = mapped_column(BigInteger, Identity(), autoincrement=True)
    content: Mapped[str] = mapped_column(TEXT)
    embedding: MappedColumn[Any] = mapped_column(Vector(_VECTOR_DIM), nullable=True)
    message_id: Mapped[str] = mapped_column(TEXT, nullable=False)
    workspace_name: Mapped[str] = mapped_column(TEXT, nullable=False)
    session_name: Mapped[str] = mapped_column(TEXT, nullable=False)
    peer_name: Mapped[str] = mapped_column(TEXT, nullable=False)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    # Vector sync state tracking
    sync_state: Mapped[VectorSyncState] = mapped_column(
        TEXT, nullable=False, server_default="pending"
    )
    last_sync_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    sync_attempts: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )

    __table_args__ = (
        PrimaryKeyConstraint("tenant_id", "id"),
        # region ai
        # message_id → messages.public_id is now composite: messages' unique is
        # (tenant_id, public_id) under partitioning.
        # endregion
        ForeignKeyConstraint(
            ["tenant_id", "message_id"],
            ["messages.tenant_id", "messages.public_id"],
            ondelete="CASCADE",
            name="fk_msg_emb_tenant_message_messages",
        ),
        # region ai
        # Composite FK to workspaces, for parity with the other tenant-scoped
        # tables (workspace_name is only unique within a tenant).
        # endregion
        ForeignKeyConstraint(
            ["workspace_name", "tenant_id"],
            ["workspaces.name", "workspaces.tenant_id"],
            name="fk_msg_emb_ws_tenant_workspaces",
        ),
        ForeignKeyConstraint(
            ["session_name", "workspace_name", "tenant_id"],
            ["sessions.name", "sessions.workspace_name", "sessions.tenant_id"],
            name="fk_msg_emb_session_ws_tenant_sessions",
        ),
        ForeignKeyConstraint(
            ["peer_name", "workspace_name", "tenant_id"],
            ["peers.name", "peers.workspace_name", "peers.tenant_id"],
            name="fk_msg_emb_peer_ws_tenant_peers",
        ),
        # region ai
        # message_id-leading: the reconciler's lookups on message_id are
        # cross-tenant (it sweeps every tenant and filters by message_id with no
        # tenant_id in scope), so a tenant_id prefix would force a scan of all
        # partitions. embed_now is NOT one of those callers — it is per-request
        # and tenant-bound — but the reconciler alone settles the column order.
        # endregion
        Index("ix_message_embeddings_message_tenant", "message_id", "tenant_id"),
        # region ai
        # HNSW is a single-column vector index (can't lead with tenant_id); it
        # becomes per-partition automatically under HASH(tenant_id).
        # endregion
        Index(
            "ix_message_embeddings_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        # This index holds only the pending rows, for the cross-tenant reads of the
        # reconciler. Thus it has no tenant_id prefix. Every sync_state predicate is
        # 'pending', so a full index only adds an entry for each sync (see revision
        # a3f9c2e81d47).
        Index(
            "ix_message_embeddings_pending_claim",
            text("last_sync_at NULLS FIRST"),
            postgresql_where=text("sync_state = 'pending'"),
        ),
        {"postgresql_partition_by": "HASH (tenant_id)"},
    )


DREAM_DOCUMENTS_SINCE_SQL = (
    "explicit_count - COALESCE("
    + "((internal_metadata -> 'dream') ->> 'last_dream_document_count')::integer, 0)"
)
DREAM_BACKLOG_SQL = (
    "COALESCE(((internal_metadata -> 'dream') ->> 'work_list_backlog')::integer, 0)"
)


@final
class Collection(Base, TenantPartitioned):
    __tablename__: str = "collections"

    tenant_id: Mapped[str] = mapped_column(
        TEXT,
        ForeignKey("tenants.tenant_id"),
        nullable=False,
        default=_default_tenant_id,
    )
    id: Mapped[str] = mapped_column(TEXT, default=generate_nanoid)
    observer: Mapped[str] = mapped_column(TEXT)
    observed: Mapped[str] = mapped_column(TEXT)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )
    h_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, default=dict, server_default=text("'{}'::jsonb")
    )
    internal_metadata: Mapped[dict[str, Any]] = mapped_column(
        "internal_metadata", JSONB, default=dict, server_default=text("'{}'::jsonb")
    )
    documents = relationship(
        "Document", back_populates="collection", cascade="all, delete, delete-orphan"
    )
    workspace_name: Mapped[str] = mapped_column(TEXT, nullable=False)
    explicit_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )
    newest_explicit_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # Generation counter for the deletion lifecycle barrier
    deletion_generation: Mapped[int] = mapped_column(
        Integer, default=0, server_default=text("0")
    )

    __table_args__ = (
        PrimaryKeyConstraint("tenant_id", "id"),
        UniqueConstraint(
            "tenant_id",
            "observer",
            "observed",
            "workspace_name",
            name="uq_collections_tenant_id_observer_observed_ws",
        ),
        Index(
            "ix_collections_dream_due",
            text(f"({DREAM_DOCUMENTS_SINCE_SQL})"),
            "newest_explicit_at",
        ),
        Index(
            "ix_collections_dream_backlog",
            "newest_explicit_at",
            postgresql_where=text(f"{DREAM_BACKLOG_SQL} > 0"),
        ),
        CheckConstraint("length(id) = 21", name="id_length"),
        CheckConstraint("id ~ '^[A-Za-z0-9_-]+$'", name="id_format"),
        ForeignKeyConstraint(
            ["workspace_name", "tenant_id"],
            ["workspaces.name", "workspaces.tenant_id"],
            name="fk_collections_ws_tenant_workspaces",
        ),
        # Composite foreign key constraint for observer peer
        ForeignKeyConstraint(
            ["observer", "workspace_name", "tenant_id"],
            ["peers.name", "peers.workspace_name", "peers.tenant_id"],
            name="fk_collections_observer_ws_tenant_peers",
        ),
        # Composite foreign key constraint for observed peer
        ForeignKeyConstraint(
            ["observed", "workspace_name", "tenant_id"],
            ["peers.name", "peers.workspace_name", "peers.tenant_id"],
            name="fk_collections_observed_ws_tenant_peers",
        ),
        {"postgresql_partition_by": "HASH (tenant_id)"},
    )


# Shape of a document id; legacy linkage arrays occasionally hold other refs.
SOURCE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{21}$")


@final
class Document(Base, TenantPartitioned):
    __tablename__: str = "documents"
    tenant_id: Mapped[str] = mapped_column(
        TEXT,
        ForeignKey("tenants.tenant_id"),
        nullable=False,
        default=_default_tenant_id,
    )
    id: Mapped[str] = mapped_column(TEXT, default=generate_nanoid)
    internal_metadata: Mapped[dict[str, Any]] = mapped_column(
        "internal_metadata", JSONB, default=dict, server_default=text("'{}'::jsonb")
    )
    content: Mapped[str] = mapped_column(TEXT)
    level: Mapped[DocumentLevel] = mapped_column(
        TEXT, nullable=False, server_default="explicit"
    )
    times_derived: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("1")
    )
    embedding: MappedColumn[Any] = mapped_column(Vector(_VECTOR_DIM), nullable=True)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    observer: Mapped[str] = mapped_column(TEXT)
    observed: Mapped[str] = mapped_column(TEXT)
    workspace_name: Mapped[str] = mapped_column(TEXT, nullable=False)
    session_name: Mapped[str | None] = mapped_column(TEXT, nullable=True)
    # ix_documents_deleted_at in __table_args__ indexes this column. It is partial.
    deleted_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True, default=None
    )

    # Vector sync state tracking
    sync_state: Mapped[VectorSyncState] = mapped_column(
        TEXT, nullable=False, server_default="pending"
    )
    last_sync_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    sync_attempts: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default=text("0")
    )

    collection = relationship("Collection", back_populates="documents")

    # selectin (not lazy) is required: async lazy-loads raise MissingGreenlet.
    source_links: Mapped[list["DocumentSource"]] = relationship(
        "DocumentSource",
        order_by="DocumentSource.position",
        cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="selectin",
    )

    # Pre-document_sources linkage. Read-only: the reconciler drains it into
    # document_sources and NULLs it; a follow-up migration drops the column.
    legacy_source_ids: Mapped[list[str] | None] = mapped_column(
        "source_ids", JSONB(none_as_null=True), nullable=True
    )

    @property
    def source_ids(self) -> list[str] | None:
        """Parent conclusion IDs in original order; None when unlinked.

        Falls back to the legacy JSONB locations for rows the reconciler has
        not drained yet, in the same precedence order as the drain.
        """
        if self.source_links:
            return [link.source_id for link in self.source_links]
        for candidate in (
            self.legacy_source_ids,
            self.internal_metadata.get("source_ids"),
            self.internal_metadata.get("premise_ids"),
        ):
            if isinstance(candidate, list):
                ids = [
                    sid
                    for sid in dict.fromkeys(cast(list[Any], candidate))
                    if isinstance(sid, str) and SOURCE_ID_RE.match(sid)
                ]
                return ids or None
        return None

    @source_ids.setter
    def source_ids(self, value: list[str] | None) -> None:
        # Constructor convenience: kwargs apply in order, so workspace_name
        # must be passed before source_ids. Dedupes (PK is (derived_id,
        # source_id)); crud.build_source_links additionally drops malformed
        # IDs from LLM output before they reach this point.
        self.source_links = [
            DocumentSource(
                source_id=sid, position=i, workspace_name=self.workspace_name
            )
            for i, sid in enumerate(dict.fromkeys(value or []))
        ]

    # Messages the deriver cited as evidence for an explicit conclusion.
    source_message_links: Mapped[list["ConclusionSourceMessage"]] = relationship(
        "ConclusionSourceMessage",
        order_by="ConclusionSourceMessage.position",
        cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="selectin",
    )

    @property
    def source_message_ids(self) -> list[str] | None:
        """Public ids of the cited messages in citation order; None when uncited."""
        if self.source_message_links:
            return [link.message_id for link in self.source_message_links]
        return None

    @source_message_ids.setter
    def source_message_ids(self, value: list[str] | None) -> None:
        # Same constructor ordering caveat as source_ids: workspace_name first.
        self.source_message_links = [
            ConclusionSourceMessage(
                message_id=mid, position=i, workspace_name=self.workspace_name
            )
            for i, mid in enumerate(dict.fromkeys(value or []))
        ]

    __table_args__ = (
        PrimaryKeyConstraint("tenant_id", "id"),
        CheckConstraint("length(id) = 21", name="id_length"),
        CheckConstraint("length(content) <= 65535", name="content_length"),
        CheckConstraint("id ~ '^[A-Za-z0-9_-]+$'", name="id_format"),
        # Composite foreign key constraint for workspaces
        ForeignKeyConstraint(
            ["workspace_name", "tenant_id"],
            ["workspaces.name", "workspaces.tenant_id"],
            name="fk_documents_ws_tenant_workspaces",
        ),
        # Composite foreign key constraint for collections
        ForeignKeyConstraint(
            ["observer", "observed", "workspace_name", "tenant_id"],
            [
                "collections.observer",
                "collections.observed",
                "collections.workspace_name",
                "collections.tenant_id",
            ],
            name="fk_documents_collection_tenant_collections",
        ),
        # Composite foreign key constraint for observer peer
        ForeignKeyConstraint(
            ["observer", "workspace_name", "tenant_id"],
            ["peers.name", "peers.workspace_name", "peers.tenant_id"],
            name="fk_documents_observer_ws_tenant_peers",
        ),
        # Composite foreign key constraint for observed peer
        ForeignKeyConstraint(
            ["observed", "workspace_name", "tenant_id"],
            ["peers.name", "peers.workspace_name", "peers.tenant_id"],
            name="fk_documents_observed_ws_tenant_peers",
        ),
        # Composite foreign key constraint for sessions
        ForeignKeyConstraint(
            ["session_name", "workspace_name", "tenant_id"],
            ["sessions.name", "sessions.workspace_name", "sessions.tenant_id"],
            name="fk_documents_session_ws_tenant_sessions",
        ),
        # This index serves the reads of one collection in created_at order: the
        # collection list, the recent documents and the dreams. It replaces
        # ix_documents_tenant_collection. It keeps that column order for the
        # lookups that use it.
        Index(
            "ix_documents_tenant_collection_created",
            "tenant_id",
            "observer",
            "observed",
            "workspace_name",
            "created_at",
        ),
        # This index serves the reads of the documents of one session: session
        # delete and scope backfill.
        Index(
            "ix_documents_tenant_session",
            "tenant_id",
            "workspace_name",
            "session_name",
        ),
        # This index holds only the soft-deleted documents, for the cleanup. Most
        # rows are not deleted. Thus a full index holds mostly NULL values.
        Index(
            "ix_documents_deleted_at",
            "deleted_at",
            postgresql_where=text("deleted_at IS NOT NULL"),
        ),
        # conclusions/list: a workspace's live documents by recency, and their count.
        # ai: rationale in migration 647b773f05ac
        Index(
            "ix_documents_workspace_recent",
            "tenant_id",
            "workspace_name",
            "created_at",
            "id",
            postgresql_where=text("deleted_at IS NULL"),
        ),
        # A collection's most-derived live documents: peer context and representation.
        # ai: rationale in migration 647b773f05ac
        Index(
            "ix_documents_collection_derived",
            "tenant_id",
            "workspace_name",
            "observer",
            "observed",
            text("times_derived DESC"),
            text("created_at DESC"),
            "id",
            postgresql_where=text("deleted_at IS NULL"),
        ),
        # ai: HNSW is a single-column vector index (per-partition under HASH(tenant_id))
        Index(
            "ix_documents_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",  # HNSW index type
            postgresql_with={"m": 16, "ef_construction": 64},  # HNSW parameters
            postgresql_ops={
                "embedding": "vector_cosine_ops"
            },  # Cosine distance operator
        ),
        # This index holds only the pending rows, in the order of the reconciler
        # claim (last_sync_at NULLS FIRST). Thus the LIMIT of the claim stops early.
        # The claim is cross-tenant, so the index has no tenant_id prefix (see
        # revision a3f9c2e81d47).
        Index(
            "ix_documents_pending_claim",
            text("last_sync_at NULLS FIRST"),
            postgresql_where=text("sync_state = 'pending'"),
        ),
        # Serves reverse traversal on undrained legacy rows; dropped with the
        # column in the follow-up migration.
        Index(
            "ix_documents_source_ids_gin",
            "source_ids",
            postgresql_using="gin",
        ),
        # This index holds the rows that the reconciler must still drain, in the
        # (tenant_id, id) order of the backfill. It is empty when the drain is
        # complete. The follow-up migration drops it with the column.
        Index(
            "ix_documents_legacy_sources_tenant",
            "tenant_id",
            "id",
            postgresql_where=text(
                "source_ids IS NOT NULL OR internal_metadata ?| ARRAY['source_ids', 'premise_ids']"  # noqa: E501
            ),
        ),
        {"postgresql_partition_by": "HASH (tenant_id)"},
    )


@final
class DocumentSource(Base, TenantPartitioned):
    """One reasoning-tree edge: derived_id was concluded from source_id."""

    __tablename__: str = "document_sources"

    tenant_id: Mapped[str] = mapped_column(
        TEXT,
        ForeignKey("tenants.tenant_id"),
        nullable=False,
        default=_default_tenant_id,
    )
    derived_id: Mapped[str] = mapped_column(TEXT, nullable=False)
    # Deliberately not an FK: the dreamer can emit IDs that never resolve,
    # and sources may be deleted independently of their children.
    source_id: Mapped[str] = mapped_column(TEXT, nullable=False)
    position: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("0")
    )
    # Note: Foreign key relationships established via composite ForeignKeyConstraint below
    workspace_name: Mapped[str] = mapped_column(TEXT, nullable=False)

    __table_args__ = (
        # ai: tenant_id leads the all-natural-key PK and is the HASH partition key.
        PrimaryKeyConstraint("tenant_id", "derived_id", "source_id"),
        # Composite foreign key constraint for the derived document. A partitioned
        # parent cannot be referenced by `id` alone: every unique key on it must
        # include the partition key.
        ForeignKeyConstraint(
            ["derived_id", "tenant_id"],
            ["documents.id", "documents.tenant_id"],
            ondelete="CASCADE",
            name="fk_document_sources_derived_tenant_documents",
        ),
        # Composite foreign key constraint for workspaces
        ForeignKeyConstraint(
            ["workspace_name", "tenant_id"],
            ["workspaces.name", "workspaces.tenant_id"],
            name="fk_document_sources_ws_tenant_workspaces",
        ),
        # Reverse traversal ("who derived from me?") — replaces the old GIN index
        Index("ix_document_sources_source_id", "source_id", "workspace_name"),
        CheckConstraint("length(source_id) = 21", name="source_id_length"),
        CheckConstraint("source_id ~ '^[A-Za-z0-9_-]+$'", name="source_id_format"),
        {"postgresql_partition_by": "HASH (tenant_id)"},
    )


@final
class ConclusionSourceMessage(Base, TenantPartitioned):
    """One evidence edge: conclusion_id cites message_id as evidence."""

    __tablename__: str = "conclusion_source_messages"

    tenant_id: Mapped[str] = mapped_column(
        TEXT,
        ForeignKey("tenants.tenant_id"),
        nullable=False,
        default=_default_tenant_id,
    )
    conclusion_id: Mapped[str] = mapped_column(TEXT, nullable=False)
    message_id: Mapped[str] = mapped_column(TEXT, nullable=False)
    position: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("0")
    )
    # Note: Foreign key relationships established via composite ForeignKeyConstraint below
    workspace_name: Mapped[str] = mapped_column(TEXT, nullable=False)

    __table_args__ = (
        # ai: tenant_id leads the all-natural-key PK and is the HASH partition key.
        PrimaryKeyConstraint("tenant_id", "conclusion_id", "message_id"),
        # Composite foreign key constraint for the citing document. A partitioned
        # parent cannot be referenced by `id` alone: every unique key on it must
        # include the partition key.
        ForeignKeyConstraint(
            ["conclusion_id", "tenant_id"],
            ["documents.id", "documents.tenant_id"],
            ondelete="CASCADE",
            name="fk_conclusion_source_messages_conclusion_tenant_documents",
        ),
        # Composite foreign key constraint for the cited message
        ForeignKeyConstraint(
            ["message_id", "tenant_id"],
            ["messages.public_id", "messages.tenant_id"],
            ondelete="CASCADE",
            name="fk_conclusion_source_messages_message_tenant_messages",
        ),
        # Composite foreign key constraint for workspaces
        ForeignKeyConstraint(
            ["workspace_name", "tenant_id"],
            ["workspaces.name", "workspaces.tenant_id"],
            name="fk_conclusion_source_messages_ws_tenant_workspaces",
        ),
        Index(
            "ix_conclusion_source_messages_message_id", "message_id", "workspace_name"
        ),
        CheckConstraint("length(message_id) = 21", name="message_id_length"),
        CheckConstraint("message_id ~ '^[A-Za-z0-9_-]+$'", name="message_id_format"),
        {"postgresql_partition_by": "HASH (tenant_id)"},
    )


@final
class QueueItem(Base):
    __tablename__: str = "queue"
    id: Mapped[int] = mapped_column(
        BigInteger, Identity(), primary_key=True, autoincrement=True
    )
    # region ai
    # Service table (unpartitioned), so it keeps a sole-id PK. tenant_id is a plain
    # attribution / fair-scheduling column — no FK, no RLS — and the queue carries no
    # FKs to sessions / messages / workspaces: the app manages queue lifecycle and
    # already tolerates missing referents.
    # endregion
    # ix_queue_tenant_workspace in __table_args__ indexes this column.
    tenant_id: Mapped[str | None] = mapped_column(TEXT, nullable=True)
    session_id: Mapped[str | None] = mapped_column(TEXT, nullable=True, index=True)
    work_unit_key: Mapped[str] = mapped_column(TEXT, nullable=False)

    task_type: Mapped[TaskType] = mapped_column(TEXT, nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    processed: Mapped[bool] = mapped_column(
        Boolean, default=False, server_default=text("false"), index=True
    )
    error: Mapped[str | None] = mapped_column(TEXT, nullable=True)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )
    workspace_name: Mapped[str | None] = mapped_column(TEXT, nullable=True, index=True)
    message_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    # The write receipt this row's work reports to (WriteReceipt.id, same tenant);
    # NULL for work no receipt waits on.
    receipt_id: Mapped[str | None] = mapped_column(TEXT, nullable=True)

    __table_args__ = (
        # Mirrors the queue_workspace_reconciler_check migration: NULL
        # workspace_name means the tenant-less reconciler lane and nothing else.
        # Named bare because the `ck` naming convention prepends `ck_%(table_name)s_`;
        # spelling the prefix here too renders ck_queue_ck_queue_... and silently
        # diverges the model's metadata from the constraint the migration creates.
        CheckConstraint(
            "(workspace_name IS NULL) = (task_type = 'reconciler')",
            name="workspace_null_iff_reconciler",
        ),
        Index(
            "ix_queue_message_id_not_null",
            "message_id",
            postgresql_where=text("message_id IS NOT NULL"),
        ),
        # This index serves the queue rows of one tenant, or of one workspace of a
        # tenant: queue status and workspace delete. It replaces the single-column
        # tenant_id index. ix_queue_workspace_name stays, because those reads have
        # no tenant_id predicate when MULTI_TENANT is off.
        Index("ix_queue_tenant_workspace", "tenant_id", "workspace_name"),
        Index(
            "ix_queue_work_unit_key_processed_id",
            "work_unit_key",
            "processed",
            "id",
        ),
        # Partial unique index for reconciler task deduplication
        Index(
            "uq_queue_reconciler_pending_work_unit_key",
            "work_unit_key",
            unique=True,
            postgresql_where=text("task_type = 'reconciler' AND processed = false"),
        ),
        # Partial unique index for dream task deduplication
        Index(
            "uq_queue_dream_pending_work_unit_key",
            "work_unit_key",
            unique=True,
            postgresql_where=text("task_type = 'dream' AND processed = false"),
        ),
        # Pending-work lookups by the peer or session a payload references.
        # The observers index needs btree_gin for its workspace_name column.
        Index(
            "ix_queue_pending_observers",
            "workspace_name",
            text("(payload -> 'observers')"),
            postgresql_using="gin",
            postgresql_where=text(
                "processed = false AND (payload -> 'observers') IS NOT NULL"
            ),
        ),
        *(
            Index(
                f"ix_queue_pending_{key}",
                "workspace_name",
                text(f"(payload ->> '{key}')"),
                postgresql_where=text(
                    f"processed = false AND (payload ->> '{key}') IS NOT NULL"
                ),
            )
            for key in ("observed", "observer", "scope_peer", "session_name")
        ),
    )

    def __repr__(self) -> str:
        return f"QueueItem(id={self.id}, tenant_id={self.tenant_id}, session_id={self.session_id}, work_unit_key={self.work_unit_key}, task_type={self.task_type}, payload={self.payload}, processed={self.processed}, workspace_name={self.workspace_name}, message_id={self.message_id})"


@final
class ActiveQueueSession(Base):
    __tablename__: str = "active_queue_sessions"

    id: Mapped[str] = mapped_column(TEXT, default=generate_nanoid, primary_key=True)

    # ai: Service table (unpartitioned): tenant_id is plain attribution, no FK / RLS.
    tenant_id: Mapped[str | None] = mapped_column(TEXT, nullable=True)

    work_unit_key: Mapped[str] = mapped_column(TEXT, unique=True)

    last_updated: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


@final
class QueueItemBatch(Base):
    """One pending work unit's queue items, aggregated for the deriver claim.

    This table is updated via **database triggers,** not python. Alembic
    revision ``b7d2f4a81c39`` installs the triggers and their helper functions:

    - ``trg_queue_item_batches_insert``
    - ``trg_queue_item_batches_update``
    - ``trg_queue_item_batches_delete``
    - ``_queue_item_batches_recompute(key)``
    - ``_queue_item_batches_drain(key, drained_tokens)``
    - ``_queue_item_token_count(tenant_id, message_id, task_type)``

    The ``validate_queue_item_batches`` boot validator will crash the app
    at launch if the table or any of the three triggers is missing or disabled.
    """

    __tablename__: str = "queue_item_batches"

    # region ai
    # The claim path reads THIS table instead of re-aggregating the queue: the
    # queue's two GROUP BYs plus messages join are ~O(depth²) per poll on a
    # shared queue, while this stays one indexed row per pending work unit. Rows
    # are written ONLY by the triggers installed in the queue_item_batches
    # migration (insert = fast increment; completion = subtract the completed
    # rows' tokens and recount what is left; delete = exact recompute over the
    # unit's remaining unprocessed rows; a unit with nothing pending
    # has NO row — existence, not pending_count, is what the delete guard keys
    # on, so a live unit never loses its row to a racing recompute). Application
    # code must never write it. pending_count is bookkeeping, not a claim
    # input; the claim gate reads task_type/total_tokens/oldest_created_at and
    # claims by row existence.
    # endregion
    # region ai
    # work_unit_key alone is the primary key, not (tenant_id, work_unit_key):
    # under MULTI_TENANT, construct_work_unit_key (src/utils/work_unit.py)
    # prefixes every tenant-scoped key with its tenant_id, so the key is
    # already tenant-scoped by construction and a composite key would be
    # redundant. tenant_id below is a derived attribution column, not part of
    # identity — it stays nullable because it is NULL both for the
    # tenant-less reconciler lane (task_type "reconciler", which scans across
    # tenants and never gets a tenant prefix) and for every row when
    # MULTI_TENANT is off (src/deriver/enqueue.py's _stamp_tenant_id, which
    # derives this column from the key prefix at every insert site).
    # endregion
    work_unit_key: Mapped[str] = mapped_column(TEXT, primary_key=True)
    # ai: Service table: tenant_id is plain attribution, no FK / RLS.
    tenant_id: Mapped[str | None] = mapped_column(TEXT, nullable=True)
    task_type: Mapped[TaskType] = mapped_column(TEXT, nullable=False)
    pending_count: Mapped[int] = mapped_column(Integer, nullable=False)
    total_tokens: Mapped[int] = mapped_column(
        BigInteger, nullable=False, server_default=text("0")
    )
    oldest_created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )

    __table_args__ = (
        # Feeds the fair claim's PARTITION BY tenant_id ORDER BY
        # (oldest_created_at, work_unit_key) window with pre-sorted input.
        Index(
            "ix_queue_item_batches_tenant_oldest_key",
            "tenant_id",
            "oldest_created_at",
            "work_unit_key",
        ),
        # Serves the plain oldest-first candidate scan and the metrics min().
        Index(
            "ix_queue_item_batches_oldest_created_at_key",
            "oldest_created_at",
            "work_unit_key",
        ),
    )

    def __repr__(self) -> str:
        return f"QueueItemBatch(work_unit_key={self.work_unit_key}, tenant_id={self.tenant_id}, task_type={self.task_type}, pending_count={self.pending_count}, total_tokens={self.total_tokens}, oldest_created_at={self.oldest_created_at})"


@final
class WebhookEndpoint(Base, TenantPartitioned):
    __tablename__: str = "webhook_endpoints"
    tenant_id: Mapped[str] = mapped_column(
        TEXT,
        ForeignKey("tenants.tenant_id"),
        nullable=False,
        default=_default_tenant_id,
    )
    id: Mapped[str] = mapped_column(TEXT, default=generate_nanoid)
    workspace_name: Mapped[str] = mapped_column(TEXT, nullable=False)
    url: Mapped[str] = mapped_column(TEXT, nullable=False)
    # The event types this endpoint receives; NULL receives every type.
    event_types: Mapped[list[str] | None] = mapped_column(ARRAY(TEXT), nullable=True)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    workspace = relationship("Workspace", back_populates="webhook_endpoints")

    __table_args__ = (
        PrimaryKeyConstraint("tenant_id", "id"),
        ForeignKeyConstraint(
            ["workspace_name", "tenant_id"],
            ["workspaces.name", "workspaces.tenant_id"],
            name="fk_webhook_ws_tenant_workspaces",
        ),
        Index("ix_webhook_endpoints_tenant_workspace", "tenant_id", "workspace_name"),
        CheckConstraint(
            "length(url) <= 2048",
            name=conv("ck_webhook_endpoints_webhook_endpoint_url_length"),
        ),
        {"postgresql_partition_by": "HASH (tenant_id)"},
    )

    def __repr__(self) -> str:
        return f"WebhookEndpoint(tenant_id={self.tenant_id}, id={self.id}, workspace_name={self.workspace_name}, url={self.url})"


@final
class SessionPeer(Base, TenantPartitioned):
    __table__: Table = session_peers_table

    # Type annotations for the columns
    tenant_id: Mapped[str]
    workspace_name: Mapped[str]
    session_name: Mapped[str]
    peer_name: Mapped[str]
    configuration: Mapped[dict[str, Any]]
    internal_metadata: Mapped[dict[str, Any]]
    joined_at: Mapped[datetime.datetime]
    left_at: Mapped[datetime.datetime | None]


@final
class DreamRun(Base, TenantPartitioned):
    """One dream over an (observer, observed) pair, recorded for Representation History.

    The id is the dream's run id, the same value its telemetry events carry.
    The change counts are kept current by the writes that add change rows.
    """

    __tablename__: str = "dream_runs"

    tenant_id: Mapped[str] = mapped_column(
        TEXT,
        ForeignKey("tenants.tenant_id"),
        nullable=False,
        default=_default_tenant_id,
    )
    id: Mapped[str] = mapped_column(TEXT, nullable=False)
    workspace_name: Mapped[str] = mapped_column(TEXT, nullable=False)
    observer: Mapped[str] = mapped_column(TEXT, nullable=False)
    observed: Mapped[str] = mapped_column(TEXT, nullable=False)
    dream_type: Mapped[str | None] = mapped_column(TEXT, nullable=True)
    trigger_reason: Mapped[str | None] = mapped_column(TEXT, nullable=True)
    status: Mapped[str] = mapped_column(
        TEXT, nullable=False, server_default=text("'running'")
    )
    created_count: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("0")
    )
    removed_count: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("0")
    )
    peer_card_updated: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false")
    )
    started_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    finished_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # Set when retention first deletes some of this run's changes. Past the
    # window a run keeps only the created changes whose conclusion still exists.
    pruned_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    __table_args__ = (
        PrimaryKeyConstraint("tenant_id", "id"),
        ForeignKeyConstraint(
            ["workspace_name", "tenant_id"],
            ["workspaces.name", "workspaces.tenant_id"],
            name="fk_dream_runs_ws_tenant_workspaces",
        ),
        # Listing a peer's history, newest first.
        Index(
            "ix_dream_runs_tenant_workspace_observed_started",
            "tenant_id",
            "workspace_name",
            "observed",
            "started_at",
            "id",
        ),
        # Retention and the stale-run sweep, which run across tenants.
        Index("ix_dream_runs_started_at", "started_at"),
        CheckConstraint(
            "status IN ('running', 'completed', 'failed', 'interrupted')",
            name="status_valid",
        ),
        {"postgresql_partition_by": "HASH (tenant_id)"},
    )


@final
class DreamRunChange(Base, TenantPartitioned):
    """One committed change a dream made, written in the change's own transaction.

    Content is copied only for removed conclusions, whose rows are hard-deleted
    shortly after. Created conclusions and their sources are stored as ids and
    resolved at read time, so deleting a conclusion also removes it from history.
    `session_name` is the removed conclusion's session, so deleting that session
    deletes the copy along with everything else the session produced.
    """

    __tablename__: str = "dream_run_changes"

    tenant_id: Mapped[str] = mapped_column(
        TEXT,
        ForeignKey("tenants.tenant_id"),
        nullable=False,
        default=_default_tenant_id,
    )
    id: Mapped[int] = mapped_column(BigInteger, Identity(), autoincrement=True)
    run_id: Mapped[str] = mapped_column(TEXT, nullable=False)
    workspace_name: Mapped[str] = mapped_column(TEXT, nullable=False)
    kind: Mapped[str] = mapped_column(TEXT, nullable=False)
    specialist: Mapped[str | None] = mapped_column(TEXT, nullable=True)
    conclusion_id: Mapped[str | None] = mapped_column(TEXT, nullable=True)
    level: Mapped[DocumentLevel | None] = mapped_column(TEXT, nullable=True)
    content: Mapped[str | None] = mapped_column(TEXT, nullable=True)
    session_name: Mapped[str | None] = mapped_column(TEXT, nullable=True)
    source_ids: Mapped[list[str] | None] = mapped_column(JSONB, nullable=True)
    replaced_by: Mapped[str | None] = mapped_column(TEXT, nullable=True)
    peer_card_before: Mapped[list[str] | None] = mapped_column(JSONB, nullable=True)
    peer_card_after: Mapped[list[str] | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    __table_args__ = (
        PrimaryKeyConstraint("tenant_id", "id"),
        # A partitioned parent cannot be referenced by `id` alone: every unique
        # key on it must include the partition key.
        ForeignKeyConstraint(
            ["run_id", "tenant_id"],
            ["dream_runs.id", "dream_runs.tenant_id"],
            ondelete="CASCADE",
            name="fk_dream_run_changes_run_tenant_dream_runs",
        ),
        ForeignKeyConstraint(
            ["workspace_name", "tenant_id"],
            ["workspaces.name", "workspaces.tenant_id"],
            name="fk_dream_run_changes_ws_tenant_workspaces",
        ),
        Index("ix_dream_run_changes_tenant_run_id", "tenant_id", "run_id", "id"),
        # Resolving a source that a later dream removed.
        Index(
            "ix_dream_run_changes_removed_conclusion",
            "tenant_id",
            "workspace_name",
            "conclusion_id",
            postgresql_where=text("kind = 'removed'"),
        ),
        # Session deletion removes the copies that session produced.
        Index(
            "ix_dream_run_changes_session",
            "tenant_id",
            "workspace_name",
            "session_name",
            postgresql_where=text("session_name IS NOT NULL"),
        ),
        CheckConstraint(
            "kind IN ('created', 'removed', 'peer_card')", name="kind_valid"
        ),
        {"postgresql_partition_by": "HASH (tenant_id)"},
    )


# region ai
# The ingest tables carry no foreign key to sessions, peers or workspaces, like
# `queue`. A foreign key would take a key-share lock on the parent row inside the
# ingest transaction, and deletion locks those rows in the opposite order. Session
# and workspace deletion remove these rows explicitly instead, under the ingest
# fence (src/crud/ingest_fence.py). The tenants FK stays: every tenant table has
# it, and it is what refuses deleting a tenant that still has data.
# endregion


@final
class IngestRecord(Base, TenantPartitioned):
    """One source record received through the ingest API, keyed by its source identity.

    The unique identity is what makes ingest safe to retry. `derivation` is the
    durable outbox state: `pending` rows are turned into queue work by the
    ingest enqueuer, `deferred` rows wait for an explicit derive call, and
    `deleted` rows are tombstones: the source deleted the record, so it never
    comes back. A tombstone for a record never seen has no session or content
    hash.
    """

    __tablename__: str = "ingest_records"

    tenant_id: Mapped[str] = mapped_column(
        TEXT,
        ForeignKey("tenants.tenant_id"),
        nullable=False,
        default=_default_tenant_id,
    )
    id: Mapped[str] = mapped_column(TEXT, default=generate_nanoid)
    workspace_name: Mapped[str] = mapped_column(TEXT, nullable=False)
    source: Mapped[str] = mapped_column(TEXT, nullable=False)
    source_instance: Mapped[str] = mapped_column(TEXT, nullable=False)
    identity_kind: Mapped[str] = mapped_column(TEXT, nullable=False)
    identity: Mapped[str] = mapped_column(TEXT, nullable=False)
    # Set in the same transaction as the claim, once the message row exists.
    message_public_id: Mapped[str | None] = mapped_column(TEXT, nullable=True)
    # Null only on a tombstone for a record never seen (or detached by a reset).
    session_name: Mapped[str | None] = mapped_column(TEXT, nullable=True)
    content_sha256: Mapped[str | None] = mapped_column(TEXT, nullable=True)
    revised_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    configuration: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    reasoning_disabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false")
    )
    derivation: Mapped[str] = mapped_column(TEXT, nullable=False)
    # The write receipt (WriteReceipt.id, same tenant) of the batch that last
    # queued this record's message. No foreign key: receipts are deleted after
    # DERIVER_RECEIPT_RETENTION_SECONDS and records are kept, so it can name a
    # receipt that is gone. NULL until the record is queued.
    receipt_id: Mapped[str | None] = mapped_column(TEXT, nullable=True)
    # The peer bindings of the record's author and participants, as received.
    # They say which external account wrote a message after people are linked,
    # so a link can be split again. Null author: an explicit `peer_id`.
    author_binding_id: Mapped[str | None] = mapped_column(TEXT, nullable=True)
    participant_binding_ids: Mapped[list[str] | None] = mapped_column(
        JSONB, nullable=True
    )
    # The record's `container`, `author` and `participants` exactly as received
    # (after request validation), written for every record ingest claims, even
    # one with an explicit session or author. Bindings keep only the newest
    # names, so this is the only place that says what a record was posted under
    # at the time.
    source_context: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    # A held record's message (`content`, `metadata`, `created_at`, `token_count`),
    # kept here instead of in `messages` until the record is released
    # (`crud.ingest_hold`). Null for every other state.
    held_message: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    # When `derivation` last changed. A deferred record becomes pending long
    # after it was created, so how long a record has waited to be enqueued is
    # measured from here, not from created_at.
    derivation_changed_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    __table_args__ = (
        PrimaryKeyConstraint("tenant_id", "id"),
        UniqueConstraint(
            "tenant_id",
            "workspace_name",
            "source",
            "source_instance",
            "identity_kind",
            "identity",
            name="uq_ingest_records_identity",
        ),
        # Finding the records an external account wrote, to split a link.
        Index(
            "ix_ingest_records_author_binding",
            "tenant_id",
            "workspace_name",
            "author_binding_id",
            postgresql_where=text("author_binding_id IS NOT NULL"),
        ),
        # Session deletion and the enqueuer read a session's records.
        Index(
            "ix_ingest_records_session",
            "tenant_id",
            "workspace_name",
            "session_name",
        ),
        # The reconciler's sweep for records still waiting to be enqueued.
        Index(
            "ix_ingest_records_pending",
            "tenant_id",
            "workspace_name",
            "session_name",
            postgresql_where=text("derivation = 'pending'"),
        ),
        # The derive call walks the sessions that have deferred records.
        Index(
            "ix_ingest_records_deferred",
            "tenant_id",
            "workspace_name",
            "session_name",
            postgresql_where=text("derivation = 'deferred'"),
        ),
        CheckConstraint(
            "identity_kind IN ('source_id', 'content_hash')",
            name="identity_kind_valid",
        ),
        CheckConstraint(
            "derivation IN ('pending', 'queued', 'deferred', 'deleted', 'held',"
            + " 'discarded')",
            name="derivation_valid",
        ),
        CheckConstraint(
            "derivation = 'deleted'"
            + " OR (session_name IS NOT NULL AND content_sha256 IS NOT NULL)",
            name="tombstone_or_complete",
        ),
        {"postgresql_partition_by": "HASH (tenant_id)"},
    )


@final
class IngestSessionBinding(Base, TenantPartitioned):
    """Maps an external container (a channel, a thread, a standalone record) to a session.

    The session is chosen the first time the container is seen and kept, so a
    renamed channel keeps its session. `display_name` follows the source: it is
    the newest name seen, by the time of the record that carried it. A binding a
    person confirmed (`confirmed_at`) may point at any session.
    """

    __tablename__: str = "ingest_session_bindings"

    tenant_id: Mapped[str] = mapped_column(
        TEXT,
        ForeignKey("tenants.tenant_id"),
        nullable=False,
        default=_default_tenant_id,
    )
    id: Mapped[str] = mapped_column(TEXT, default=generate_nanoid)
    workspace_name: Mapped[str] = mapped_column(TEXT, nullable=False)
    source: Mapped[str] = mapped_column(TEXT, nullable=False)
    source_instance: Mapped[str] = mapped_column(TEXT, nullable=False)
    key_kind: Mapped[str] = mapped_column(TEXT, nullable=False)
    key_value: Mapped[str] = mapped_column(TEXT, nullable=False)
    session_name: Mapped[str] = mapped_column(TEXT, nullable=False)
    display_name: Mapped[str | None] = mapped_column(TEXT, nullable=True)
    display_name_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # The container's parent in the source (a thread's channel), as the
    # `parent_id` a record sent. Filled the first time a record carries one and
    # never overwritten. Null: no record has named a parent yet.
    parent_key_value: Mapped[str | None] = mapped_column(TEXT, nullable=True)
    # Set when a person pointed this binding at its target (a confirmed link or
    # move). Ingest then follows it as is, instead of treating a target it didn't
    # create as stale.
    confirmed_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    __table_args__ = (
        PrimaryKeyConstraint("tenant_id", "id"),
        UniqueConstraint(
            "tenant_id",
            "workspace_name",
            "source",
            "source_instance",
            "key_kind",
            "key_value",
            name="uq_ingest_session_bindings_key",
        ),
        # Session deletion removes the bindings that point at the session.
        Index(
            "ix_ingest_session_bindings_session",
            "tenant_id",
            "workspace_name",
            "session_name",
        ),
        CheckConstraint(
            "key_kind IN ('container', 'standalone')", name="key_kind_valid"
        ),
        {"postgresql_partition_by": "HASH (tenant_id)"},
    )


@final
class IngestPeerBinding(Base, TenantPartitioned):
    """Maps an external person (by source ID, or a provisional name) to a peer.

    The peer is chosen the first time the person is seen and kept, so a renamed
    user keeps their peer. `display_name` follows the source: it is the newest
    name seen, by the time of the record that carried it. A binding a person
    confirmed (`confirmed_at`, a confirmed link) may point at any peer.
    """

    __tablename__: str = "ingest_peer_bindings"

    tenant_id: Mapped[str] = mapped_column(
        TEXT,
        ForeignKey("tenants.tenant_id"),
        nullable=False,
        default=_default_tenant_id,
    )
    id: Mapped[str] = mapped_column(TEXT, default=generate_nanoid)
    workspace_name: Mapped[str] = mapped_column(TEXT, nullable=False)
    source: Mapped[str] = mapped_column(TEXT, nullable=False)
    source_instance: Mapped[str] = mapped_column(TEXT, nullable=False)
    key_kind: Mapped[str] = mapped_column(TEXT, nullable=False)
    key_value: Mapped[str] = mapped_column(TEXT, nullable=False)
    peer_name: Mapped[str] = mapped_column(TEXT, nullable=False)
    display_name: Mapped[str | None] = mapped_column(TEXT, nullable=True)
    display_name_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # Set when a person pointed this binding at its target (a confirmed link or
    # move). Ingest then follows it as is, instead of treating a target it didn't
    # create as stale.
    confirmed_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # An account first seen after the dry run, whose records wait for review
    # until it's released (`crud.ingest_hold`); and one a person discarded,
    # whose records are never written.
    held_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    discarded_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    __table_args__ = (
        PrimaryKeyConstraint("tenant_id", "id"),
        UniqueConstraint(
            "tenant_id",
            "workspace_name",
            "source",
            "source_instance",
            "key_kind",
            "key_value",
            name="uq_ingest_peer_bindings_key",
        ),
        # Finding the bindings that point at a peer.
        Index(
            "ix_ingest_peer_bindings_peer",
            "tenant_id",
            "workspace_name",
            "peer_name",
        ),
        CheckConstraint(
            "key_kind IN ('external_id', 'provisional_name', 'source_peer')",
            name="key_kind_valid",
        ),
        {"postgresql_partition_by": "HASH (tenant_id)"},
    )


@final
class IngestSuggestion(Base, TenantPartitioned):
    """A suggestion about an import for a person to confirm.

    `kind` says what it suggests: `same_peer`, two accounts that look like
    one person; `bot`, an account that looks like a bot its source didn't
    flag; or `noisy_session`, a session whose records come mostly from bots.
    `subject_key` names what it is about, so a refresh updates a suggestion
    rather than adding it twice: the two accounts (peer-binding IDs, or
    `peer:<name>` for an explicit peer) in sorted order, the one account, or
    the session's name. `accounts` keeps how each subject looked when the
    suggestion was last made, including how many records it had: a reset
    deletes the records, not the suggestion. For a noisy session it holds the
    session. `status` is `open`, `applied` (the organizer acted on it and no
    person has confirmed it), `accepted` (a person did) or `dismissed`. A
    refresh changes only `open` suggestions; the others stay as they were
    decided. Every decision is also logged in `ingest_decisions`.
    """

    __tablename__: str = "ingest_suggestions"

    tenant_id: Mapped[str] = mapped_column(
        TEXT,
        ForeignKey("tenants.tenant_id"),
        nullable=False,
        default=_default_tenant_id,
    )
    id: Mapped[str] = mapped_column(TEXT, default=generate_nanoid)
    workspace_name: Mapped[str] = mapped_column(TEXT, nullable=False)
    kind: Mapped[str] = mapped_column(TEXT, nullable=False)
    subject_key: Mapped[str] = mapped_column(TEXT, nullable=False)
    accounts: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False)
    confidence: Mapped[str] = mapped_column(TEXT, nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    evidence: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False)
    # Which stage made it (`rules`, later a judge), with its rules version and
    # the model tokens it cost (0 for rules).
    stage: Mapped[str] = mapped_column(TEXT, nullable=False)
    rules_version: Mapped[int] = mapped_column(Integer, nullable=False)
    organizer_tokens: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("0")
    )
    status: Mapped[str] = mapped_column(TEXT, nullable=False)
    refreshed_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    decided_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    __table_args__ = (
        PrimaryKeyConstraint("tenant_id", "id"),
        UniqueConstraint(
            "tenant_id",
            "workspace_name",
            "kind",
            "subject_key",
            name="uq_ingest_suggestions_subject",
        ),
        CheckConstraint(
            # Images before 5ab7c3e19d42 write `same_person`; a trigger that
            # migration adds rewrites it to `same_peer` before this check runs.
            "kind IN ('same_peer', 'bot', 'noisy_session')",
            name="kind_valid",
        ),
        CheckConstraint("confidence IN ('high', 'low')", name="confidence_valid"),
        CheckConstraint(
            "status IN ('open', 'applied', 'accepted', 'dismissed')",
            name="status_valid",
        ),
        {"postgresql_partition_by": "HASH (tenant_id)"},
    )


@final
class IngestDerivedSource(Base, TenantPartitioned):
    """A source instance of an auto workspace whose dry run has ended.

    A source's dry run ends the first time a derive takes its records on their
    own (`POST /ingest/derive` with `source`, or an ingest batch sent with
    `derive: "now"`); `workspaces.ingest_derived_at` ends every source's at
    once. Written under the exclusive ingest fence and never deleted but with
    its workspace: a reset doesn't undo memory already built.
    """

    __tablename__: str = "ingest_derived_sources"

    tenant_id: Mapped[str] = mapped_column(
        TEXT,
        ForeignKey("tenants.tenant_id"),
        nullable=False,
        default=_default_tenant_id,
    )
    id: Mapped[str] = mapped_column(TEXT, default=generate_nanoid)
    workspace_name: Mapped[str] = mapped_column(TEXT, nullable=False)
    source: Mapped[str] = mapped_column(TEXT, nullable=False)
    source_instance: Mapped[str] = mapped_column(TEXT, nullable=False)
    derived_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    __table_args__: tuple[Any, ...] = (
        PrimaryKeyConstraint("tenant_id", "id"),
        UniqueConstraint(
            "tenant_id",
            "workspace_name",
            "source",
            "source_instance",
            name="uq_ingest_derived_sources_source",
        ),
        {"postgresql_partition_by": "HASH (tenant_id)"},
    )


@final
class IngestDecision(Base, TenantPartitioned):
    """One decision about who is who in an auto workspace, kept as a log.

    A row is written whenever a suggestion is applied by the organizer, accepted,
    dismissed or undone, whenever a refresh promotes an open suggestion to
    `high` or drops it (to `low`, withdrawn, or an applied link the organizer
    took back), and whenever a person links or unlinks accounts directly
    (`suggestion_id` is then null). `actor` says who decided:
    `organizer` or `person`. For a link, `peer_name` is the person kept and
    `merged` the people merged into it; for an unlink, `peer_name` is the person
    the account went back to. `accounts`, `confidence`, `score`, `stage`,
    `evidence` and `organizer_tokens` copy the suggestion as it was decided, so
    the log still answers "why are these one person?" after a refresh changes
    the suggestion. `moved_records` counts the stored records whose author the
    decision changed. For a link, `moved_bindings` lists every account binding
    it moved, each with the person it mapped to before and whether it was
    linked then, which is what undoing the link restores. Rows are never
    updated.
    """

    __tablename__: str = "ingest_decisions"

    tenant_id: Mapped[str] = mapped_column(
        TEXT,
        ForeignKey("tenants.tenant_id"),
        nullable=False,
        default=_default_tenant_id,
    )
    id: Mapped[str] = mapped_column(TEXT, default=generate_nanoid)
    workspace_name: Mapped[str] = mapped_column(TEXT, nullable=False)
    suggestion_id: Mapped[str | None] = mapped_column(TEXT, nullable=True)
    kind: Mapped[str] = mapped_column(TEXT, nullable=False)
    action: Mapped[str] = mapped_column(TEXT, nullable=False)
    actor: Mapped[str] = mapped_column(TEXT, nullable=False)
    peer_name: Mapped[str | None] = mapped_column(TEXT, nullable=True)
    merged: Mapped[list[str]] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb")
    )
    accounts: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False)
    confidence: Mapped[str | None] = mapped_column(TEXT, nullable=True)
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    stage: Mapped[str | None] = mapped_column(TEXT, nullable=True)
    evidence: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb")
    )
    organizer_tokens: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("0")
    )
    moved_records: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("0")
    )
    moved_bindings: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb")
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    __table_args__ = (
        PrimaryKeyConstraint("tenant_id", "id"),
        Index(
            "ix_ingest_decisions_workspace_created",
            "tenant_id",
            "workspace_name",
            "created_at",
            "id",
        ),
        CheckConstraint(
            # Images before 5ab7c3e19d42 write `same_person`; a trigger that
            # migration adds rewrites it to `same_peer` before this check runs.
            "kind IN ('same_peer', 'bot', 'noisy_session')",
            name="kind_valid",
        ),
        CheckConstraint(
            "action IN ('applied', 'accepted', 'dismissed', 'undone', 'linked',"
            + " 'unlinked', 'promoted', 'dropped', 'released', 'discarded')",
            name="action_valid",
        ),
        CheckConstraint("actor IN ('organizer', 'person')", name="actor_valid"),
        {"postgresql_partition_by": "HASH (tenant_id)"},
    )


# region ai
# Receipts carry no foreign key to sessions or workspaces, like `queue` and the
# ingest tables: the message write inserts them, and a foreign key would take a
# key-share lock on the session row that session deletion takes in the other
# order. The tenants FK stays, as on every tenant table.
# endregion


@final
class WriteReceipt(Base, TenantPartitioned):
    """One message write that queued background work.

    Its entries say what the work covers and how each part ended. A receipt
    with no entries queued nothing to wait for. Retention deletes it with its
    entries (DERIVER.RECEIPT_RETENTION_SECONDS).
    """

    __tablename__: str = "write_receipts"

    tenant_id: Mapped[str] = mapped_column(
        TEXT,
        ForeignKey("tenants.tenant_id"),
        nullable=False,
        default=_default_tenant_id,
    )
    id: Mapped[str] = mapped_column(TEXT, default=generate_nanoid)
    workspace_name: Mapped[str] = mapped_column(TEXT, nullable=False)
    # The session's stable id, so a recreated session of the same name never
    # inherits the receipts of the one before it.
    session_id: Mapped[str] = mapped_column(TEXT, nullable=False)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    __table_args__ = (
        PrimaryKeyConstraint("tenant_id", "id"),
        # Retention, which runs across tenants.
        Index("ix_write_receipts_created_at", "created_at"),
        # Erasure, which finds the receipts of a deleted session or workspace.
        Index(
            "ix_write_receipts_tenant_workspace_session",
            "tenant_id",
            "workspace_name",
            "session_id",
        ),
        {"postgresql_partition_by": "HASH (tenant_id)"},
    )


@final
class WriteReceiptEntry(Base, TenantPartitioned):
    """One thing a write's queued work covers, and how it ended.

    `representation` entries are one per (observer, observed) pair; `summary_short`
    and `summary_long` one per tier, since the two summaries save separately.
    `message_id` is the last message of the write the entry waits on: for a
    representation, the last one `observed` sent; for a summary tier, the last
    one at that tier's boundary.

    `status` starts `pending` and is set once, to `applied` or `failed` (see
    crud.write_receipt for when). A transient failure that will be retried
    leaves it `pending`. Deleting the receipt's session sets `erased_at` and
    clears `error`, whatever the status; an entry with `erased_at` set is never
    completed.
    """

    __tablename__: str = "write_receipt_entries"

    tenant_id: Mapped[str] = mapped_column(
        TEXT,
        ForeignKey("tenants.tenant_id"),
        nullable=False,
        default=_default_tenant_id,
    )
    id: Mapped[int] = mapped_column(BigInteger, Identity(), autoincrement=True)
    receipt_id: Mapped[str] = mapped_column(TEXT, nullable=False)
    kind: Mapped[str] = mapped_column(TEXT, nullable=False)
    observer: Mapped[str | None] = mapped_column(TEXT, nullable=True)
    observed: Mapped[str | None] = mapped_column(TEXT, nullable=True)
    message_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    status: Mapped[str] = mapped_column(
        TEXT, nullable=False, server_default=text("'pending'")
    )
    error: Mapped[str | None] = mapped_column(TEXT, nullable=True)
    completed_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    erased_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    __table_args__ = (
        PrimaryKeyConstraint("tenant_id", "id"),
        # A partitioned parent cannot be referenced by `id` alone: every unique
        # key on it must include the partition key.
        ForeignKeyConstraint(
            ["receipt_id", "tenant_id"],
            ["write_receipts.id", "write_receipts.tenant_id"],
            ondelete="CASCADE",
            name="fk_write_receipt_entries_receipt_tenant_write_receipts",
        ),
        Index(
            "ix_write_receipt_entries_tenant_receipt",
            "tenant_id",
            "receipt_id",
            "kind",
        ),
        CheckConstraint(
            "kind IN ('representation', 'summary_short', 'summary_long')",
            name="kind_valid",
        ),
        CheckConstraint(
            "(kind = 'representation') = "
            + "(observer IS NOT NULL AND observed IS NOT NULL)",
            name="representation_has_peers",
        ),
        CheckConstraint(
            "status IN ('pending', 'applied', 'failed', 'cancelled')",
            name="status_valid",
        ),
        {"postgresql_partition_by": "HASH (tenant_id)"},
    )


@event.listens_for(OrmSession, "do_orm_execute")
def _add_tenant_predicate(state: ORMExecuteState) -> None:  # pyright: ignore[reportUnusedFunction]
    """Add tenant_id = <bound tenant> for each TenantPartitioned model of a statement.

    The RLS predicate compares tenant_id to current_setting(), which is not a
    constant. Postgres prunes partitions with it only at executor startup, thus
    the planner opens and locks each partition and each partition index. With a
    bound value, the planner prunes at plan time. The value is the tenant that
    the checkout hook in src/db.py sets in app.tenant, thus the rows that a
    statement sees do not change.

    The option applies to a model in the column list, in select_from or in a
    join. It does not apply to a model that is only in a WHERE clause, as in
    select(literal(1)).where(...) or exists().where(...). Core statements on
    Table objects and text() statements also do not get it.
    """
    if not settings.MULTI_TENANT or state.session.info.get(CROSS_TENANT):
        return
    # A relationship load selects by a foreign key, and a column load (a
    # refresh) by the primary key. Each of these keys includes tenant_id.
    if state.is_column_load or state.is_relationship_load:
        return
    if not (state.is_select or state.is_update or state.is_delete):
        return
    tenant = tenant_context.get()
    if not tenant:
        return

    def criteria(cls: Any) -> ColumnElement[bool]:
        return cls.tenant_id == tenant

    # propagate_to_loaders=False: the loaded objects do not keep the option.
    # Pickle does not serialize the local criteria function, and a later lazy
    # load would use the tenant of the first load.
    state.statement = state.statement.options(
        with_loader_criteria(
            TenantPartitioned,
            criteria,
            include_aliases=True,
            propagate_to_loaders=False,
        )
    )


class IngestSyncState(Base, TenantPartitioned):
    """Where a connector following one source instance has got to, and its health.

    `position` is the connector's own cursor, stored as sent: Honcho never reads
    it. `revision` is a fresh opaque token on every write; a save that names the
    revision it read is refused if another write came between, so two runners on
    one source notice each other. A reset of the import forgets every state.
    """

    __tablename__: str = "ingest_sync_states"

    tenant_id: Mapped[str] = mapped_column(
        TEXT,
        ForeignKey("tenants.tenant_id"),
        nullable=False,
        default=_default_tenant_id,
    )
    id: Mapped[str] = mapped_column(TEXT, default=generate_nanoid)
    workspace_name: Mapped[str] = mapped_column(TEXT, nullable=False)
    source: Mapped[str] = mapped_column(TEXT, nullable=False)
    source_instance: Mapped[str] = mapped_column(TEXT, nullable=False)
    position: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    revision: Mapped[str] = mapped_column(TEXT, nullable=False)
    last_synced_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    # The source time of the newest record the connector has sent.
    last_record_at: Mapped[datetime.datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    error: Mapped[str | None] = mapped_column(TEXT, nullable=True)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    __table_args__: tuple[Any, ...] = (
        PrimaryKeyConstraint("tenant_id", "id"),
        UniqueConstraint(
            "tenant_id",
            "workspace_name",
            "source",
            "source_instance",
            name="uq_ingest_sync_states_source",
        ),
        {"postgresql_partition_by": "HASH (tenant_id)"},
    )
