"""Multi-profile client isolation tests.

Pin the cross-tenant bleed class (#69123 multiplexed gateway, #74065
dashboard): a process-wide first-config-wins client singleton baked the
first profile's workspace_id and bearer into one shared client, so every
later profile's memory landed in the first profile's workspace.

The tests drive the REAL resolution chain — HonchoClientConfig.from_global_config
against real honcho.json files under temp HERMES_HOMEs, with the same
ContextVar override the gateway multiplexer / dashboard use — and assert
client identity, not internals.

The two-profile repro mirrors issue #69123's minimal in-process repro;
per-config-identity caching was first proposed in #69142 (NaMinhyeok) and
extended in #81401 (angel12).
"""

import json
import threading
import types

import hermes_plugin_honcho.client as client_mod
import hermes_plugin_honcho.client_cache as client_cache_mod
import pytest
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from hermes_plugin_honcho import oauth
from hermes_plugin_honcho.client import (
    HonchoClientConfig,
    get_honcho_client,
    reset_honcho_client,
)
from hermes_plugin_honcho.session import HonchoSessionManager

pytestmark = pytest.mark.skipif(
    not pytest.importorskip("honcho", reason="honcho SDK not installed"),
    reason="honcho SDK not installed",
)


@pytest.fixture(autouse=True)
def _clean_client_cache():
    reset_honcho_client()
    yield
    reset_honcho_client()
    # Module-level OAuth state outlives a test; a leaked expiry entry would serve a stale token.
    oauth._expiry_cache.clear()
    oauth._dead_grants.clear()
    oauth._refresh_failure_at.clear()
    oauth._reauth_check_cache.clear()


def _make_profile(
    tmp_path,
    name: str,
    workspace: str,
    api_key: str,
    host: str | None = None,
    oauth: dict | None = None,
):
    home = tmp_path / name
    home.mkdir(parents=True, exist_ok=True)
    host = host or "hermes"
    block: dict = {"apiKey": api_key, "workspace": workspace}
    if oauth:
        block["oauth"] = oauth
    (home / "honcho.json").write_text(json.dumps({"hosts": {host: block}}))
    return home


_TOKEN_ENDPOINT = "https://auth.example/oauth/token"


def _grant(
    n: int, *, client_id: str = "hermes-agent", endpoint: str = _TOKEN_ENDPOINT
) -> oauth.OAuthCredential:
    """The grant after ``n - 1`` rotations; placeholder tokens, far-future expiry."""
    return oauth.OAuthCredential(
        f"hch-at-PLACEHOLDER-{n}",
        f"hch-rt-PLACEHOLDER-{n}",
        9_999_999_999,
        client_id,
        endpoint,
    )


def _session_config(home):
    """The config a session loads when it starts, inside its profile's scope."""
    token = set_hermes_home_override(home)
    try:
        return HonchoClientConfig.from_global_config()
    finally:
        reset_hermes_home_override(token)


class _FakeHoncho:
    """Stands in for honcho.Honcho; records constructor kwargs. ``_http.api_key`` is where the SDK keeps
    the bearer, which the plugin rotates in place."""

    instances: list = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self._http = types.SimpleNamespace(api_key=kwargs.get("api_key"))
        _FakeHoncho.instances.append(self)


@pytest.fixture
def fake_honcho(monkeypatch):
    _FakeHoncho.instances = []
    import honcho

    monkeypatch.setattr(honcho, "Honcho", _FakeHoncho)
    return _FakeHoncho


class TestTwoProfileIsolation:
    def test_profiles_get_distinct_clients_and_workspaces(self, tmp_path, fake_honcho):
        """#69123's minimal repro: override -> client -> reset -> override -> client."""
        home_a = _make_profile(tmp_path, "profiles/a", "tenant-a", "key-a")
        home_b = _make_profile(tmp_path, "profiles/b", "tenant-b", "key-b")

        token = set_hermes_home_override(home_a)
        try:
            cfg_a = HonchoClientConfig.from_global_config()
            client_a = get_honcho_client(cfg_a)
        finally:
            reset_hermes_home_override(token)

        token = set_hermes_home_override(home_b)
        try:
            cfg_b = HonchoClientConfig.from_global_config()
            client_b = get_honcho_client(cfg_b)
        finally:
            reset_hermes_home_override(token)

        assert client_a is not client_b
        assert client_a.kwargs["workspace_id"] == "tenant-a"
        assert client_b.kwargs["workspace_id"] == "tenant-b"
        assert client_a.kwargs["api_key"] == "key-a"
        assert client_b.kwargs["api_key"] == "key-b"

    def test_same_profile_reuses_client(self, tmp_path, fake_honcho):
        home_a = _make_profile(tmp_path, "profiles/a", "tenant-a", "key-a")

        token = set_hermes_home_override(home_a)
        try:
            cfg1 = HonchoClientConfig.from_global_config()
            c1 = get_honcho_client(cfg1)
            cfg2 = HonchoClientConfig.from_global_config()
            c2 = get_honcho_client(cfg2)
        finally:
            reset_hermes_home_override(token)

        assert c1 is c2
        assert len(fake_honcho.instances) == 1


class TestBackgroundThreadIsolation:
    def test_bound_config_wins_on_bare_thread(self, tmp_path, fake_honcho):
        """A manager's bound config must acquire ITS profile's client even
        from a thread that cannot see the profile ContextVar — the pattern
        of every plugin daemon thread (async writer, prefetch, sync)."""
        home_a = _make_profile(tmp_path, "profiles/a", "tenant-a", "key-a")
        home_b = _make_profile(tmp_path, "profiles/b", "tenant-b", "key-b")

        # Default-profile client exists first (the "pinning" client).
        token = set_hermes_home_override(home_a)
        try:
            cfg_a = HonchoClientConfig.from_global_config()
            get_honcho_client(cfg_a)
        finally:
            reset_hermes_home_override(token)

        # Profile B's config resolved inside its scope (as initialize() does).
        token = set_hermes_home_override(home_b)
        try:
            cfg_b = HonchoClientConfig.from_global_config()
        finally:
            reset_hermes_home_override(token)

        # A bare thread (empty context — no profile override visible)
        # acquires via the bound config, as manager.honcho now does.
        box: dict = {}

        def _worker():
            box["client"] = get_honcho_client(cfg_b)

        t = threading.Thread(target=_worker)
        t.start()
        t.join(timeout=10)

        assert box["client"].kwargs["workspace_id"] == "tenant-b"
        assert box["client"].kwargs["api_key"] == "key-b"

    def test_spawn_context_thread_sees_profile_override(self, tmp_path):
        """spawn_context_thread must carry the caller's HERMES_HOME override."""
        from agent.memory_provider import spawn_context_thread
        from hermes_constants import get_hermes_home

        home_b = tmp_path / "profiles" / "b"
        home_b.mkdir(parents=True)
        seen: dict = {}

        def _probe():
            seen["home"] = get_hermes_home()

        token = set_hermes_home_override(home_b)
        try:
            t = spawn_context_thread(_probe, name="probe")
            t.start()
            t.join(timeout=10)
        finally:
            reset_hermes_home_override(token)

        assert seen["home"] == home_b

    def test_plain_thread_does_not_see_override(self, tmp_path):
        """Control: documents WHY propagation is needed — a plain thread
        resolves the process home, not the caller's profile override."""
        from hermes_constants import get_hermes_home

        home_b = tmp_path / "profiles" / "b"
        home_b.mkdir(parents=True)
        seen: dict = {}

        def _probe():
            seen["home"] = get_hermes_home()

        token = set_hermes_home_override(home_b)
        try:
            t = threading.Thread(target=_probe)
            t.start()
            t.join(timeout=10)
        finally:
            reset_hermes_home_override(token)

        assert seen["home"] != home_b


class TestCredentialIdentity:
    def test_account_swap_creates_new_client_and_evicts_old(
        self, tmp_path, fake_honcho
    ):
        """Switching accounts via setup (same path/host, new apiKey) must not
        keep serving the old account's client — the collision a
        provenance-only cache key cannot close."""
        home = _make_profile(tmp_path, "profiles/a", "tenant-a", "key-account-1")

        token = set_hermes_home_override(home)
        try:
            cfg1 = HonchoClientConfig.from_global_config()
            c1 = get_honcho_client(cfg1)

            # Operator re-runs setup: same file, new account credentials.
            (home / "honcho.json").write_text(
                json.dumps(
                    {
                        "hosts": {
                            "hermes": {
                                "apiKey": "key-account-2",
                                "workspace": "tenant-a",
                            }
                        },
                    }
                )
            )
            cfg2 = HonchoClientConfig.from_global_config()
            c2 = get_honcho_client(cfg2)
        finally:
            reset_hermes_home_override(token)

        assert c1 is not c2
        assert c2.kwargs["api_key"] == "key-account-2"
        # Old slot evicted: the stale client is no longer reachable via the map.
        with client_mod._client_slots_lock:
            cached_clients = [s.peek() for s in client_mod._client_slots.values()]
        assert c1 not in cached_clients

    def test_oauth_grant_identity_is_fingerprint_basis(self, tmp_path):
        """Fingerprint must survive a full token rotation (new access AND refresh token: every refresh
        issues both), but change when the grant's OAuth client (clientId / tokenEndpoint) changes."""
        home = _make_profile(
            tmp_path, "p", "w", "hch-at-PLACEHOLDER-1", oauth=_grant(1).oauth_block()
        )
        path = home / "honcho.json"

        fp1 = client_cache_mod._credential_fingerprint(_session_config(home))
        oauth._persist_credential(path, "hermes", _grant(2))
        fp_rotated = client_cache_mod._credential_fingerprint(_session_config(home))
        oauth._persist_credential(path, "hermes", _grant(3, client_id="other-client"))
        fp_other_client = client_cache_mod._credential_fingerprint(
            _session_config(home)
        )
        oauth._persist_credential(
            path, "hermes", _grant(4, endpoint="https://other.example/oauth/token")
        )
        fp_other_endpoint = client_cache_mod._credential_fingerprint(
            _session_config(home)
        )

        assert fp1 == fp_rotated, "a token rotation must not change identity"
        assert len({fp1, fp_other_client, fp_other_endpoint}) == 3, (
            "a different OAuth client must change identity"
        )

    def test_timeout_change_rebuilds_via_key(self, tmp_path, fake_honcho, monkeypatch):
        """The old singleton had an explicit timeout-staleness check; with
        timeout in the key, a change produces a new identity + eviction."""
        home = _make_profile(tmp_path, "profiles/a", "w", "k")
        token = set_hermes_home_override(home)
        try:
            cfg1 = HonchoClientConfig.from_global_config()
            c1 = get_honcho_client(cfg1)

            monkeypatch.setenv("HONCHO_TIMEOUT", "77")
            cfg2 = HonchoClientConfig.from_global_config()
            c2 = get_honcho_client(cfg2)
        finally:
            reset_hermes_home_override(token)

        assert c1 is not c2
        assert c2.kwargs["timeout"] == 77.0


class _FakeServer:
    """Honcho's API at the SDK transport (``HonchoHTTPClient.request``), so real SDK peers send real
    Authorization headers. It honors only the newest access token on disk, as a server that revoked
    the previous one at rotation does."""

    def __init__(self, path):
        self.path = path
        self.sent: list[str] = []
        self.rejected: list[str] = []

    def request(self, http, method, route, *, body=None, **_):
        from honcho.http.exceptions import AuthenticationError

        bearer = http._build_headers().get("Authorization", "").removeprefix("Bearer ")
        self.sent.append(bearer)
        if bearer != json.loads(self.path.read_text())["hosts"]["hermes"]["apiKey"]:
            self.rejected.append(bearer)
            raise AuthenticationError("Invalid or expired access token")
        if route.endswith("/card"):
            return {"peer_card": ["fact"]}
        return {
            "id": (body or {}).get("id", "x"),
            "workspace_id": "w",
            "created_at": "2026-01-01T00:00:00Z",
        }


class TestOAuthRotation:
    """DEV-3087: a long-running process whose sessions started on either side of a token rotation.
    The rotation must reach every session, and a 401 must recover with one forced refresh."""

    @pytest.fixture
    def oauth_home(self, tmp_path):
        return _make_profile(
            tmp_path,
            "profiles/oauth",
            "w",
            "hch-at-PLACEHOLDER-1",
            oauth=_grant(1).oauth_block(),
        )

    @pytest.fixture
    def server(self, oauth_home, monkeypatch):
        from honcho.http.client import HonchoHTTPClient

        server = _FakeServer(oauth_home / "honcho.json")
        monkeypatch.setattr(
            HonchoHTTPClient,
            "request",
            lambda http, method, route, **kw: server.request(http, method, route, **kw),
        )
        return server

    @pytest.fixture
    def exchanges(self, monkeypatch):
        """Token-endpoint calls. A spent rotation is the bug's signature: the 401 came from a bearer
        disk had already moved off, so the fix is to adopt disk, not to rotate again."""
        calls: list[dict] = []

        def exchange(url, data, timeout):
            calls.append(data)
            n = 90 + len(calls)
            return 200, {
                "access_token": f"hch-at-PLACEHOLDER-{n}",
                "refresh_token": f"hch-rt-PLACEHOLDER-{n}",
                "expires_in": 3600,
            }

        monkeypatch.setattr(oauth, "_http_post_form_status", exchange)
        return calls

    def test_sessions_opened_across_a_rotation_share_one_client(
        self, oauth_home, fake_honcho
    ):
        """Every refresh issues a new refresh token too, so a key built on it split sessions
        loaded before and after a rotation, and each call evicted the other's client."""
        cfg_a = _session_config(oauth_home)
        client_a = get_honcho_client(cfg_a)
        oauth._persist_credential(oauth_home / "honcho.json", "hermes", _grant(2))
        cfg_b = _session_config(oauth_home)

        assert client_cache_mod._client_cache_key(
            cfg_a
        ) == client_cache_mod._client_cache_key(cfg_b)
        assert get_honcho_client(cfg_b) is client_a
        assert get_honcho_client(cfg_a) is client_a
        assert len(fake_honcho.instances) == 1

    def test_401_after_a_rotation_recovers_with_one_forced_refresh(
        self, oauth_home, server, exchanges
    ):
        """The reporter's probe: session A caches a peer, a sibling rotates the grant, session B
        starts. Both must recover from the stale bearer by adopting the rotation on disk."""
        mgr_a = HonchoSessionManager(config=_session_config(oauth_home))
        assert mgr_a._fetch_peer_card("user") == ["fact"]
        assert server.sent[-1] == "hch-at-PLACEHOLDER-1"

        oauth._persist_credential(oauth_home / "honcho.json", "hermes", _grant(2))
        mgr_b = HonchoSessionManager(config=_session_config(oauth_home))
        assert mgr_b._fetch_peer_card("user") == ["fact"]
        assert mgr_a._fetch_peer_card("user") == ["fact"]
        assert mgr_b._fetch_peer_card("user") == ["fact"]

        assert exchanges == [], "the rotation on disk must be adopted, not spent again"
        # The file changed, so the shared client takes the sibling's token before B's first request
        # (DEV-3611): no request carries the superseded bearer, and nobody gets a 401.
        assert server.rejected == []
        assert server.sent[-1] == "hch-at-PLACEHOLDER-2"
        assert mgr_a._auth_failure is None and mgr_b._auth_failure is None
        assert mgr_a._peers_cache["user"]._honcho is mgr_a.honcho

    def test_replaced_client_rebinds_cached_peers(self, oauth_home, server, exchanges):
        """A re-login installs a new grant and drops the cached clients. Peers cached on the old
        client still send its bearer; the manager must resolve them again on the new client."""
        mgr = HonchoSessionManager(config=_session_config(oauth_home))
        assert mgr._fetch_peer_card("user") == ["fact"]
        old_client = mgr.honcho

        oauth._persist_credential(oauth_home / "honcho.json", "hermes", _grant(2))
        reset_honcho_client()  # what oauth_flow._install does after a login
        assert mgr._fetch_peer_card("user") == ["fact"]

        assert mgr.honcho is not old_client
        assert mgr._peers_cache["user"]._honcho is mgr.honcho
        assert server.rejected == []
        assert exchanges == []
        assert mgr._auth_failure is None


class TestProvenance:
    def test_from_global_config_captures_provenance(self, tmp_path):
        home = _make_profile(tmp_path, "profiles/a", "w", "k")
        token = set_hermes_home_override(home)
        try:
            cfg = HonchoClientConfig.from_global_config()
        finally:
            reset_hermes_home_override(token)

        assert cfg.config_path == home / "honcho.json"
        assert cfg.hermes_home == home
        assert cfg.bound_config_path() == home / "honcho.json"

    def test_bound_path_stable_outside_scope(self, tmp_path):
        """The captured path must not drift when read outside the profile
        scope (the daemon-thread situation)."""
        home = _make_profile(tmp_path, "profiles/a", "w", "k")
        token = set_hermes_home_override(home)
        try:
            cfg = HonchoClientConfig.from_global_config()
        finally:
            reset_hermes_home_override(token)

        # Now OUTSIDE the scope — bound path still points at profile a.
        assert cfg.bound_config_path() == home / "honcho.json"
