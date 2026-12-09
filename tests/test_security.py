"""Auth scope tests — regression coverage.

Prior to this fix `auth()` walked the route's declared scope first and fell
through to a workspace check, so a `{w, p}` token authorized any peer in `w`.
The contract now is: authorize by the token's narrowest claim, never widen.
"""

import datetime
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock

import jwt as pyjwt
import pytest
from fastapi import Request
from fastapi.security import HTTPAuthorizationCredentials
from nanoid import generate as generate_nanoid
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from src import models
from src.config import settings
from src.db import tenant_context
from src.exceptions import AuthenticationException, ValidationException
from src.security import (
    NAMED_SCOPE_AUDIENCE,
    JWTParams,
    auth,
    create_jwt,
    require_auth,
    verify_jwt,
)
from src.utils import tenant_fence


@pytest.fixture(autouse=True)
def _enable_auth(monkeypatch: pytest.MonkeyPatch):  # pyright: ignore[reportUnusedFunction]
    monkeypatch.setattr(settings.AUTH, "USE_AUTH", True)
    monkeypatch.setattr(settings.AUTH, "JWT_SECRET", "test-secret")


def _bearer(token: str) -> HTTPAuthorizationCredentials:
    return HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)


class TestVerifyJWTShape:
    @pytest.mark.parametrize(
        "claims",
        [
            {"sc": "private"},
            {"w": "ws", "sc": ""},
            {"w": "ws", "sc": None},
            {"w": "ws", "sc": ["private"]},
            {"w": "ws", "sc": "scope.private"},
            {"w": "ws", "sc": "x" * 507},
            {"w": "ws", "sc": True},
            {"w": "ws", "sc": "private", "ad": True},
            {"w": "ws", "sc": "private", "p": "alice"},
            {"w": "ws", "sc": "private", "s": "session"},
        ],
    )
    def test_invalid_named_scope_claims_rejected(self, claims: dict[str, Any]):
        token = pyjwt.encode(
            {"aud": NAMED_SCOPE_AUDIENCE, **claims}, b"test-secret", algorithm="HS256"
        )
        with pytest.raises(AuthenticationException):
            verify_jwt(token)

    def test_named_scope_key_roundtrip(self):
        token = create_jwt(JWTParams(w="ws", sc="private"))
        params = verify_jwt(token)
        assert (params.w, params.sc) == ("ws", "private")

    def test_old_verifier_rejects_new_scope_keys(self):
        token = create_jwt(JWTParams(w="ws", sc="private"))
        # This is the decode call used by Honcho before named-scope support.
        with pytest.raises(pyjwt.InvalidAudienceError):
            pyjwt.decode(token, b"test-secret", algorithms=["HS256"])

    @pytest.mark.parametrize(
        "claims",
        [
            {"w": "ws", "sc": "private"},
            {"w": "ws", "aud": NAMED_SCOPE_AUDIENCE},
            {"w": "ws", "sc": "private", "aud": "another-service"},
            {"w": "ws", "sc": "private", "aud": [NAMED_SCOPE_AUDIENCE]},
            {"ad": True, "aud": "another-service"},
        ],
    )
    def test_scope_audience_cannot_be_omitted_or_repurposed(
        self, claims: dict[str, Any]
    ):
        token = pyjwt.encode(claims, b"test-secret", algorithm="HS256")
        with pytest.raises(AuthenticationException):
            verify_jwt(token)

    @pytest.mark.parametrize(
        "claims",
        [
            {"ad": True},
            {"w": "ws"},
            {"w": "ws", "p": "alice"},
            {"w": "ws", "s": "session"},
            {"w": "ws", "p": "alice", "s": "session"},
        ],
    )
    def test_preexisting_tokens_remain_valid(self, claims: dict[str, Any]):
        # A payload issued before named scopes existed, independent of the new minting code.
        token = pyjwt.encode(
            {"t": "2025-01-01T00:00:00Z", **claims}, b"test-secret", algorithm="HS256"
        )
        decoded = verify_jwt(token)
        assert decoded.sc is None
        for name, value in claims.items():
            assert getattr(decoded, name) == value

    def test_peer_token_without_workspace_rejected(self):
        token = pyjwt.encode({"p": "alice"}, b"test-secret", algorithm="HS256")
        with pytest.raises(AuthenticationException):
            verify_jwt(token)

    def test_session_token_without_workspace_rejected(self):
        token = pyjwt.encode({"s": "sess-1"}, b"test-secret", algorithm="HS256")
        with pytest.raises(AuthenticationException):
            verify_jwt(token)

    def test_workspace_only_token_ok(self):
        token = create_jwt(JWTParams(w="ws-a"))
        params = verify_jwt(token)
        assert params.w == "ws-a"

    def test_workspace_peer_token_ok(self):
        token = create_jwt(JWTParams(w="ws-a", p="alice"))
        params = verify_jwt(token)
        assert params.w == "ws-a"
        assert params.p == "alice"


class TestAuthPeerScope:
    """`{w: ws-a, p: alice}` may only act on alice in ws-a."""

    @pytest.mark.asyncio
    async def test_matches_own_peer(self):
        creds = _bearer(create_jwt(JWTParams(w="ws-a", p="alice")))
        params = await auth(credentials=creds, workspace_name="ws-a", peer_name="alice")
        assert params.p == "alice"

    @pytest.mark.asyncio
    async def test_denies_sibling_peer_same_workspace(self):
        """The original bug: peer-scoped token fell through to workspace auth."""
        creds = _bearer(create_jwt(JWTParams(w="ws-a", p="alice")))
        with pytest.raises(AuthenticationException):
            await auth(credentials=creds, workspace_name="ws-a", peer_name="bob")

    @pytest.mark.asyncio
    async def test_denies_workspace_route_with_no_peer(self):
        """Peer-scoped token cannot use workspace-listing routes."""
        creds = _bearer(create_jwt(JWTParams(w="ws-a", p="alice")))
        with pytest.raises(AuthenticationException):
            await auth(credentials=creds, workspace_name="ws-a")

    @pytest.mark.asyncio
    async def test_self_authorizing_route_receives_claims(self):
        """Body-scoped routes use require_auth() and compare claims in-handler."""
        creds = _bearer(create_jwt(JWTParams(w="ws-a", p="alice")))
        params = await auth(credentials=creds)
        assert params.w == "ws-a"
        assert params.p == "alice"

    @pytest.mark.asyncio
    async def test_denies_cross_workspace(self):
        creds = _bearer(create_jwt(JWTParams(w="ws-a", p="alice")))
        with pytest.raises(AuthenticationException):
            await auth(credentials=creds, workspace_name="ws-b", peer_name="alice")


class TestAuthSessionScope:
    @pytest.mark.asyncio
    async def test_matches_own_session(self):
        creds = _bearer(create_jwt(JWTParams(w="ws-a", s="sess-1")))
        params = await auth(
            credentials=creds, workspace_name="ws-a", session_name="sess-1"
        )
        assert params.s == "sess-1"

    @pytest.mark.asyncio
    async def test_denies_sibling_session_same_workspace(self):
        creds = _bearer(create_jwt(JWTParams(w="ws-a", s="sess-1")))
        with pytest.raises(AuthenticationException):
            await auth(credentials=creds, workspace_name="ws-a", session_name="sess-2")

    @pytest.mark.asyncio
    async def test_denies_workspace_route_with_no_session(self):
        creds = _bearer(create_jwt(JWTParams(w="ws-a", s="sess-1")))
        with pytest.raises(AuthenticationException):
            await auth(credentials=creds, workspace_name="ws-a")

    @pytest.mark.asyncio
    async def test_self_authorizing_route_receives_claims(self):
        creds = _bearer(create_jwt(JWTParams(w="ws-a", s="sess-1")))
        params = await auth(credentials=creds)
        assert params.w == "ws-a"
        assert params.s == "sess-1"


class TestAuthWorkspaceScope:
    @pytest.mark.asyncio
    async def test_matches_workspace(self):
        creds = _bearer(create_jwt(JWTParams(w="ws-a")))
        params = await auth(credentials=creds, workspace_name="ws-a")
        assert params.w == "ws-a"

    @pytest.mark.asyncio
    async def test_workspace_token_reaches_peer_route(self):
        """Workspace tokens still authorize narrower routes inside the workspace."""
        creds = _bearer(create_jwt(JWTParams(w="ws-a")))
        params = await auth(credentials=creds, workspace_name="ws-a", peer_name="alice")
        assert params.w == "ws-a"

    @pytest.mark.asyncio
    async def test_denies_cross_workspace(self):
        creds = _bearer(create_jwt(JWTParams(w="ws-a")))
        with pytest.raises(AuthenticationException):
            await auth(credentials=creds, workspace_name="ws-b")

    @pytest.mark.asyncio
    async def test_passes_self_authorizing_route(self):
        """Routes with no declared scope (e.g. POST /v3/workspaces) self-authorize
        on the token's `w`. The auth dependency must let workspace tokens through."""
        creds = _bearer(create_jwt(JWTParams(w="ws-a")))
        params = await auth(credentials=creds)
        assert params.w == "ws-a"


@asynccontextmanager
async def _fake_tracked_db(*_args: object, **_kwargs: object):
    """Stand-in for tracked_db; the membership query itself is monkeypatched."""
    yield None


def _patch_membership(monkeypatch: pytest.MonkeyPatch, *, is_member: bool):
    async def _is_peer_in_session(*_args: object, **_kwargs: object) -> bool:
        return is_member

    # Names are resolved via lazy imports inside auth(), so patch the source
    # modules rather than the security namespace.
    monkeypatch.setattr("src.dependencies.tracked_db", _fake_tracked_db)
    monkeypatch.setattr("src.crud.session.is_peer_in_session", _is_peer_in_session)


class TestAuthMemberRead:
    """Peer-scoped key gets read-only access to sessions it is a member of."""

    @pytest.mark.asyncio
    async def test_member_peer_allowed_on_read_route(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        _patch_membership(monkeypatch, is_member=True)
        creds = _bearer(create_jwt(JWTParams(w="ws-a", p="alice")))
        params = await auth(
            credentials=creds,
            workspace_name="ws-a",
            session_name="sess-1",
            allow_member_read=True,
        )
        assert params.p == "alice"

    @pytest.mark.asyncio
    async def test_non_member_peer_denied_on_read_route(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        _patch_membership(monkeypatch, is_member=False)
        creds = _bearer(create_jwt(JWTParams(w="ws-a", p="alice")))
        with pytest.raises(AuthenticationException):
            await auth(
                credentials=creds,
                workspace_name="ws-a",
                session_name="sess-1",
                allow_member_read=True,
            )

    @pytest.mark.asyncio
    async def test_member_peer_denied_on_write_route(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """Write routes never set allow_member_read, so membership is irrelevant."""
        _patch_membership(monkeypatch, is_member=True)
        creds = _bearer(create_jwt(JWTParams(w="ws-a", p="alice")))
        with pytest.raises(AuthenticationException):
            await auth(
                credentials=creds,
                workspace_name="ws-a",
                session_name="sess-1",
                allow_member_read=False,
            )

    @pytest.mark.asyncio
    async def test_member_peer_denied_cross_workspace(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        _patch_membership(monkeypatch, is_member=True)
        creds = _bearer(create_jwt(JWTParams(w="ws-a", p="alice")))
        with pytest.raises(AuthenticationException):
            await auth(
                credentials=creds,
                workspace_name="ws-b",
                session_name="sess-1",
                allow_member_read=True,
            )

    @pytest.mark.asyncio
    async def test_session_token_has_no_cross_scope_to_peer_routes(self):
        """A session key never reaches peer routes, even with allow_member_read."""
        creds = _bearer(create_jwt(JWTParams(w="ws-a", s="sess-1")))
        with pytest.raises(AuthenticationException):
            await auth(
                credentials=creds,
                workspace_name="ws-a",
                peer_name="alice",
                allow_member_read=True,
            )


class TestCreateKeyValidation:
    @pytest.mark.asyncio
    async def test_peer_key_without_workspace_rejected(self):
        from src.routers.keys import create_key

        with pytest.raises(ValidationException):
            await create_key(workspace_id=None, peer_id="alice", session_id=None)

    @pytest.mark.asyncio
    async def test_session_key_without_workspace_rejected(self):
        from src.routers.keys import create_key

        with pytest.raises(ValidationException):
            await create_key(workspace_id=None, peer_id=None, session_id="sess-1")

    @pytest.mark.asyncio
    async def test_peer_key_with_workspace_ok(self):
        from src.routers.keys import create_key

        result = await create_key(workspace_id="ws-a", peer_id="alice", session_id=None)
        assert "key" in result


class TestAuthAdminAndUnscoped:
    @pytest.mark.asyncio
    async def test_admin_passes_any_route(self):
        creds = _bearer(create_jwt(JWTParams(ad=True)))
        params = await auth(credentials=creds, workspace_name="ws-a", peer_name="alice")
        assert params.ad is True

    @pytest.mark.asyncio
    async def test_non_admin_token_denied_on_admin_route(self):
        creds = _bearer(create_jwt(JWTParams(w="ws-a")))
        with pytest.raises(AuthenticationException):
            await auth(credentials=creds, admin=True)

    @pytest.mark.asyncio
    async def test_unscoped_token_on_self_authorizing_route(self):
        """A token with no scope claims and a route with no declared scope is the
        escape hatch for routes that introspect jwt_params themselves."""
        creds = _bearer(create_jwt(JWTParams()))
        params = await auth(credentials=creds)
        assert params.w is None
        assert params.p is None
        assert params.s is None

    @pytest.mark.asyncio
    async def test_unscoped_token_denied_on_scoped_route(self):
        creds = _bearer(create_jwt(JWTParams()))
        with pytest.raises(AuthenticationException):
            await auth(credentials=creds, workspace_name="ws-a")


class TestAuthTenantClaim:
    """The `tn` tenant claim and the MULTI_TENANT tenant gate.

    Under MULTI_TENANT every token must carry a tenant; the gate is enforced before
    the admin short-circuit, so `ad` is admin-within-tenant, never cross-tenant. Flag
    off (single-tenant OSS) the gate is inert.
    """

    def test_verify_jwt_decodes_tn(self):
        params = verify_jwt(create_jwt(JWTParams(tn="tenant-a", w="ws-a")))
        assert params.tn == "tenant-a"

    def test_verify_jwt_normalizes_empty_tn_to_none(self):
        # A blank tn must not masquerade as a present claim (mirrors w/p/s).
        params = verify_jwt(create_jwt(JWTParams(tn="", w="ws-a")))
        assert params.tn is None

    @pytest.mark.asyncio
    async def test_multi_tenant_requires_tn(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(settings, "MULTI_TENANT", True)
        creds = _bearer(create_jwt(JWTParams(w="ws-a")))  # no tn
        with pytest.raises(AuthenticationException, match="tenant claim"):
            await auth(credentials=creds, workspace_name="ws-a")

    @pytest.mark.asyncio
    async def test_multi_tenant_admin_still_requires_tn(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        # A tenant-less admin token is NOT god-mode under MULTI_TENANT — the
        # gate runs before the admin short-circuit.
        monkeypatch.setattr(settings, "MULTI_TENANT", True)
        creds = _bearer(create_jwt(JWTParams(ad=True)))  # admin, no tn
        with pytest.raises(AuthenticationException, match="tenant claim"):
            await auth(credentials=creds, workspace_name="ws-a", peer_name="alice")

    @pytest.mark.asyncio
    async def test_multi_tenant_token_with_tn_passes(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(settings, "MULTI_TENANT", True)
        creds = _bearer(create_jwt(JWTParams(tn="tenant-a", w="ws-a")))
        params = await auth(credentials=creds, workspace_name="ws-a")
        assert params.tn == "tenant-a"

    @pytest.mark.asyncio
    async def test_multi_tenant_admin_with_tn_passes(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        # Admin-within-tenant: with a tenant present, `ad` still reaches any route
        # (RLS confines it to the bound tenant downstream).
        monkeypatch.setattr(settings, "MULTI_TENANT", True)
        creds = _bearer(create_jwt(JWTParams(tn="tenant-a", ad=True)))
        params = await auth(credentials=creds, workspace_name="ws-a", peer_name="alice")
        assert params.ad is True
        assert params.tn == "tenant-a"

    @pytest.mark.asyncio
    async def test_flag_off_tenantless_token_unchanged(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        # Single-tenant OSS default: no tn, no gate — byte-for-byte prior behavior.
        monkeypatch.setattr(settings, "MULTI_TENANT", False)
        creds = _bearer(create_jwt(JWTParams(w="ws-a")))
        params = await auth(credentials=creds, workspace_name="ws-a")
        assert params.w == "ws-a"
        assert params.tn is None


class TestRequireAuthTenantBinding:
    """require_auth binds the resolved tenant into tenant_context
    for the duration of the request (a yield-dependency), so the checkout hook binds
    `app.tenant`; reset on teardown so nothing leaks to the next request.
    """

    @staticmethod
    def _drive(creds: HTTPAuthorizationCredentials):
        # A real (empty) Request; require_auth() with no scope never reads it anyway.
        request = Request(
            {"type": "http", "query_string": b"", "path_params": {}, "headers": []}
        )
        return require_auth()(request=request, credentials=creds)

    @pytest.mark.asyncio
    async def test_binds_during_request_and_resets_after(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(settings, "MULTI_TENANT", True)
        # ai: this pins the binding, not the fence (tests/deriver/test_purge_fence.py), and runs without a database.
        monkeypatch.setattr(
            tenant_fence, "is_tenant_refused", AsyncMock(return_value=False)
        )
        creds = _bearer(create_jwt(JWTParams(tn="tenant-a", w="ws-a")))
        assert tenant_context.get() is None
        agen = self._drive(creds)
        jwt_params = await agen.__anext__()
        assert jwt_params.tn == "tenant-a"
        assert tenant_context.get() == "tenant-a"  # bound for the request body
        await agen.aclose()  # teardown
        assert tenant_context.get() is None  # reset — no leak

    @pytest.mark.asyncio
    async def test_no_binding_when_token_has_no_tenant(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        # Flag off (or a tenant-less token): nothing is bound.
        monkeypatch.setattr(settings, "MULTI_TENANT", False)
        creds = _bearer(create_jwt(JWTParams(w="ws-a")))
        agen = self._drive(creds)
        await agen.__anext__()
        assert tenant_context.get() is None
        await agen.aclose()
        assert tenant_context.get() is None

    @pytest.mark.asyncio
    async def test_no_binding_when_flag_off_even_if_token_carries_tenant(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        # Regression: the bind is gated on MULTI_TENANT, not on `tn` presence. A
        # still-valid token that DOES carry a tenant must NOT bind tenant_context
        # when the flag is off — otherwise _default_tenant_id() would stamp new
        # rows with that tenant instead of "default". (Previously the bind keyed
        # off `tn` alone, so a flag-off request with a tenant-bearing token leaked
        # the tenant into the row-write path.)
        monkeypatch.setattr(settings, "MULTI_TENANT", False)
        creds = _bearer(create_jwt(JWTParams(tn="acme", w="ws-a")))
        assert tenant_context.get() is None
        agen = self._drive(creds)
        jwt_params = await agen.__anext__()
        assert jwt_params.tn == "acme"  # the claim survives on the params...
        assert tenant_context.get() is None  # ...but is not bound (flag off)
        await agen.aclose()  # teardown
        assert tenant_context.get() is None  # still clean


def _bind_tracked_db_to_test_engine(
    monkeypatch: pytest.MonkeyPatch, db_engine: AsyncEngine
) -> None:
    """Point the real tracked_db's session factories at the per-test engine.

    tracked_db is deliberately NOT mocked for this module (see the runtime-mock
    blocklist in conftest), so auth()'s member-read branch exercises the real
    tenant-threading. tracked_db builds its session from
    src.dependencies.SessionLocal / ReadSessionLocal, which bind to the app's
    global engine — a different database than the migrated per-test one. Rebinding
    those factories (the idiom in tests/test_dependencies.py) lets the real
    is_peer_in_session round-trip run against the test schema WITHOUT
    monkeypatching tracked_db or is_peer_in_session themselves: the tenant
    threaded through them is exactly what is under test here.
    """
    import src.dependencies as dependencies_module

    factory = async_sessionmaker(bind=db_engine, expire_on_commit=False)
    monkeypatch.setattr(dependencies_module, "SessionLocal", factory)
    monkeypatch.setattr(dependencies_module, "ReadSessionLocal", factory)


class TestAuthMemberReadTenantThreading:
    """auth()'s member-read branch threads the token's tenant into tracked_db.

    Under MULTI_TENANT, auth() runs BEFORE require_auth binds tenant_context, so
    the ambient tenant is unset when the membership check opens its read session.
    The fix passes tenant_id=jwt_params.tn explicitly; without it tracked_db's
    fail-closed guard raised ValueError (surfaced as HTTP 500) on every member
    read. These tests drive the REAL tracked_db + is_peer_in_session against the
    per-test database so the tenant threading is what actually executes.
    """

    @pytest.mark.asyncio
    async def test_non_member_denied_with_auth_exception_not_valueerror(
        self,
        db_engine: AsyncEngine,
        monkeypatch: pytest.MonkeyPatch,
    ):
        # No membership seeded: the real is_peer_in_session round-trip returns
        # False, so the legitimate outcome is AuthenticationException (a clean
        # deny). Pre-fix, the unthreaded tracked_db hit its fail-closed guard and
        # raised ValueError before any query ran — a 500, not a deny.
        _bind_tracked_db_to_test_engine(monkeypatch, db_engine)
        monkeypatch.setattr(settings, "MULTI_TENANT", True)
        creds = _bearer(create_jwt(JWTParams(tn="tenant-a", w="ws-a", p="alice")))
        assert tenant_context.get() is None  # auth() must resolve its own tenant
        with pytest.raises(AuthenticationException):
            await auth(
                credentials=creds,
                workspace_name="ws-a",
                session_name="sess-1",
                allow_member_read=True,
            )

    @pytest.mark.asyncio
    async def test_member_allowed_through_real_membership_round_trip(
        self,
        db_engine: AsyncEngine,
        db_session: AsyncSession,
        monkeypatch: pytest.MonkeyPatch,
    ):
        # Positive case: seed a real membership under tenant-a and confirm the
        # threaded tenant lets the DB round-trip find it and authorize the read.
        from sqlalchemy.dialects.postgresql import insert as pg_insert

        tenant_id = "tenant-a"
        workspace_name = f"ws-{generate_nanoid()}"
        peer_name = f"alice-{generate_nanoid()}"
        session_name = f"sess-{generate_nanoid()}"

        # tenants is preserved across tests (see conftest _clear_all_tables), so a
        # sibling test on this worker may have inserted this tenant already.
        await db_session.execute(
            pg_insert(models.Tenant)
            .values(tenant_id=tenant_id)
            .on_conflict_do_nothing()
        )
        db_session.add(models.Workspace(name=workspace_name, tenant_id=tenant_id))
        db_session.add(
            models.Peer(
                name=peer_name, workspace_name=workspace_name, tenant_id=tenant_id
            )
        )
        db_session.add(
            models.Session(
                name=session_name,
                workspace_name=workspace_name,
                tenant_id=tenant_id,
                configuration={},
            )
        )
        await db_session.flush()
        await db_session.execute(
            models.SessionPeer.__table__.insert().values(
                tenant_id=tenant_id,
                workspace_name=workspace_name,
                session_name=session_name,
                peer_name=peer_name,
            )
        )
        await db_session.commit()

        _bind_tracked_db_to_test_engine(monkeypatch, db_engine)
        monkeypatch.setattr(settings, "MULTI_TENANT", True)
        creds = _bearer(
            create_jwt(JWTParams(tn=tenant_id, w=workspace_name, p=peer_name))
        )
        params = await auth(
            credentials=creds,
            workspace_name=workspace_name,
            session_name=session_name,
            allow_member_read=True,
        )
        assert params.p == peer_name
        assert params.tn == tenant_id
        # auth() only reads membership; binding the request tenant is require_auth's
        # job, so auth() must leave tenant_context clean.
        assert tenant_context.get() is None


class TestAuthNamedScopeTenantThreading:
    """auth()'s named-scope branch threads the token's tenant into tracked_db.

    Same trap as the member-read branch: the scope lookup opens its read session
    before require_auth binds tenant_context, so without tenant_id=jwt_params.tn
    tracked_db's fail-closed guard turns every named-scope request into a 500.
    """

    @pytest.mark.asyncio
    async def test_scope_resolves_under_multi_tenant(
        self,
        db_engine: AsyncEngine,
        db_session: AsyncSession,
        monkeypatch: pytest.MonkeyPatch,
    ):
        from sqlalchemy.dialects.postgresql import insert as pg_insert

        from src.utils.scopes import SCOPE_KIND, scope_peer_name

        tenant_id = f"tenant-{generate_nanoid()}"
        workspace_name = f"ws-{generate_nanoid()}"
        scope_name = f"scope-{generate_nanoid()}"

        await db_session.execute(
            pg_insert(models.Tenant)
            .values(tenant_id=tenant_id)
            .on_conflict_do_nothing()
        )
        db_session.add(models.Workspace(name=workspace_name, tenant_id=tenant_id))
        await db_session.flush()
        db_session.add(
            models.Peer(
                name=scope_peer_name(scope_name),
                workspace_name=workspace_name,
                tenant_id=tenant_id,
                internal_metadata={"kind": SCOPE_KIND},
            )
        )
        await db_session.commit()

        _bind_tracked_db_to_test_engine(monkeypatch, db_engine)
        monkeypatch.setattr(settings, "MULTI_TENANT", True)
        creds = _bearer(
            create_jwt(JWTParams(tn=tenant_id, w=workspace_name, sc=scope_name))
        )
        assert tenant_context.get() is None
        params = await auth(
            credentials=creds,
            workspace_name=workspace_name,
            allow_scope=True,
        )
        assert params.sc == scope_name
        assert params.tn == tenant_id
        assert tenant_context.get() is None


class TestAuthFlagOffIgnoresTokenTenant:
    """Flag-off, auth()'s membership reads ignore the token's `tn`.

    A control plane that mints tenant claims for every tenant may also talk to a
    flag-off instance, whose rows all carry the instance tenant. The member-read
    and named-scope lookups must read under that tenant, not the token's, or a
    real member is denied (require_auth already ignores `tn` flag-off; see
    TestRequireAuthTenantBinding).
    """

    @pytest.mark.asyncio
    async def test_member_allowed_when_token_carries_another_tenant(
        self,
        db_engine: AsyncEngine,
        db_session: AsyncSession,
        monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.setattr(settings, "MULTI_TENANT", False)
        tenant_id = models.instance_tenant_id()
        workspace_name = f"ws-{generate_nanoid()}"
        peer_name = f"alice-{generate_nanoid()}"
        session_name = f"sess-{generate_nanoid()}"

        db_session.add(models.Workspace(name=workspace_name, tenant_id=tenant_id))
        db_session.add(
            models.Peer(
                name=peer_name, workspace_name=workspace_name, tenant_id=tenant_id
            )
        )
        db_session.add(
            models.Session(
                name=session_name,
                workspace_name=workspace_name,
                tenant_id=tenant_id,
                configuration={},
            )
        )
        await db_session.flush()
        await db_session.execute(
            models.SessionPeer.__table__.insert().values(
                tenant_id=tenant_id,
                workspace_name=workspace_name,
                session_name=session_name,
                peer_name=peer_name,
            )
        )
        await db_session.commit()

        _bind_tracked_db_to_test_engine(monkeypatch, db_engine)
        creds = _bearer(create_jwt(JWTParams(tn="acme", w=workspace_name, p=peer_name)))
        params = await auth(
            credentials=creds,
            workspace_name=workspace_name,
            session_name=session_name,
            allow_member_read=True,
        )
        assert params.p == peer_name
        assert tenant_context.get() is None

    @pytest.mark.asyncio
    async def test_scope_session_member_allowed_when_token_carries_another_tenant(
        self,
        db_engine: AsyncEngine,
        db_session: AsyncSession,
        monkeypatch: pytest.MonkeyPatch,
    ):
        from src.utils.scopes import SCOPE_KIND, scope_peer_name

        monkeypatch.setattr(settings, "MULTI_TENANT", False)
        tenant_id = models.instance_tenant_id()
        workspace_name = f"ws-{generate_nanoid()}"
        scope_name = f"scope-{generate_nanoid()}"
        session_name = f"sess-{generate_nanoid()}"

        db_session.add(models.Workspace(name=workspace_name, tenant_id=tenant_id))
        await db_session.flush()
        db_session.add(
            models.Peer(
                name=scope_peer_name(scope_name),
                workspace_name=workspace_name,
                tenant_id=tenant_id,
                internal_metadata={"kind": SCOPE_KIND},
            )
        )
        db_session.add(
            models.Session(
                name=session_name,
                workspace_name=workspace_name,
                tenant_id=tenant_id,
                configuration={},
            )
        )
        await db_session.flush()
        await db_session.execute(
            models.SessionPeer.__table__.insert().values(
                tenant_id=tenant_id,
                workspace_name=workspace_name,
                session_name=session_name,
                peer_name=scope_peer_name(scope_name),
            )
        )
        await db_session.commit()

        _bind_tracked_db_to_test_engine(monkeypatch, db_engine)
        creds = _bearer(
            create_jwt(JWTParams(tn="acme", w=workspace_name, sc=scope_name))
        )
        params = await auth(
            credentials=creds,
            workspace_name=workspace_name,
            session_name=session_name,
            allow_scope=True,
        )
        assert params.sc == scope_name
        assert tenant_context.get() is None


SCOPES = [
    {"ad": True},
    {"w": "ws-a"},
    {"w": "ws-a", "p": "alice"},
    {"w": "ws-a", "s": "sess-1"},
]


class TestJWTExpiry:
    """#1016: exp was an ISO string in the reserved NumericDate claim."""

    def _exp(self, **delta: float) -> datetime.datetime:
        return datetime.datetime.now(datetime.UTC) + datetime.timedelta(**delta)

    @pytest.mark.parametrize("scope", SCOPES)
    def test_future_expiry_verifies(self, scope: dict[str, Any]):
        token = create_jwt(JWTParams(exp=self._exp(days=30), **scope))
        params = verify_jwt(token)
        assert (params.ad, params.w, params.p, params.s) == (
            scope.get("ad"),
            scope.get("w"),
            scope.get("p"),
            scope.get("s"),
        )

    @pytest.mark.parametrize("scope", [{"ad": True}, {"w": "ws-a"}])
    def test_past_expiry_reports_expired(self, scope: dict[str, Any]):
        token = create_jwt(JWTParams(exp=self._exp(days=-1), **scope))
        with pytest.raises(AuthenticationException, match="JWT expired"):
            verify_jwt(token)

    def test_iso_string_exp_still_accepted_by_the_model(self):
        token = create_jwt(JWTParams(ad=True, exp="2099-01-01T00:00:00Z"))  # pyright: ignore[reportArgumentType]
        assert verify_jwt(token).ad is True

    def test_tampered_token_still_reports_invalid(self):
        token = create_jwt(JWTParams(ad=True, exp=self._exp(days=30)))
        with pytest.raises(AuthenticationException, match="Invalid JWT"):
            verify_jwt(token + "x")
