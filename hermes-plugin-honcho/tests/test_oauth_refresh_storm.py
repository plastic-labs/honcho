"""DEV-3611: processes sharing one OAuth grant must not set off refresh storms. Each exchange logs out every
sibling on the grant, so: the client cache keys on a grant id that survives rotation, a sibling's rotation is
picked up from the file before the next request, and a forced refresh adopts a token issued in the last minute
instead of exchanging again."""

import json
import os
import time
from types import SimpleNamespace

import pytest
from hermes_plugin_honcho import client_cache, oauth

HOST = "hermes"
_ENDPOINT = "https://api.honcho.dev/oauth/token"


@pytest.fixture(autouse=True)
def _clean_oauth_state():
    for cache in (
        oauth._expiry_cache,
        getattr(oauth, "_expiry_cache_mtime", {}),
        oauth._dead_grants,
        oauth._refresh_failure_at,
    ):
        cache.clear()
    yield


@pytest.fixture
def exchanges(monkeypatch):
    """Calls to the token endpoint; each issues the next token pair."""
    calls: list[dict] = []

    def exchange(url, data, timeout):
        calls.append(data)
        n = 100 + len(calls)
        return 200, {
            "access_token": f"hch-at-rotated-{n}",
            "refresh_token": f"hch-rt-rotated-{n}",
            "expires_in": 3600,
        }

    monkeypatch.setattr(oauth, "_http_post_form_status", exchange)
    return calls


def _login(path, n=1):
    return oauth.install_grant(
        path,
        HOST,
        {
            "access_token": f"hch-at-login-{n}",
            "refresh_token": f"hch-rt-login-{n}",
            "expires_in": 3600,
        },
        client_id="hermes-agent",
        token_endpoint=_ENDPOINT,
        apply_config=False,
    )


def _block(path):
    return json.loads(path.read_text())["hosts"][HOST]


def _fingerprint(path):
    block = _block(path)
    return client_cache._fingerprint_basis(block, lambda: block.get("apiKey"))


def _sibling_writes(path, token):
    """Another process rotates the grant: the file changes under this one, mtime included."""
    raw = json.loads(path.read_text())
    raw["hosts"][HOST]["apiKey"] = token
    path.write_text(json.dumps(raw))
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))


def test_the_client_identity_survives_rotation_and_changes_on_a_new_login(
    tmp_path, exchanges
):
    path = tmp_path / "honcho.json"
    first = _login(path)
    assert first.grant_id and _block(path)["oauth"]["grantId"] == first.grant_id
    before = _fingerprint(path)

    oauth._rotate_and_persist(
        path, HOST, (str(path), HOST), oauth._load_cred(path, HOST), now=time.time()
    )
    assert _block(path)["apiKey"].startswith("hch-at-rotated-")
    assert _block(path)["oauth"]["grantId"] == first.grant_id
    assert _fingerprint(path) == before

    _login(path, n=2)  # same clientId and endpoint, a new grant
    assert _fingerprint(path) != before


def test_a_grant_stored_before_grant_ids_keys_on_its_client(tmp_path):
    block = {
        "apiKey": "hch-at-x",
        "oauth": {
            "refreshToken": "hch-rt-1",
            "clientId": "hermes-agent",
            "tokenEndpoint": _ENDPOINT,
        },
    }
    basis = client_cache._fingerprint_basis(block, lambda: "hch-at-x")
    block["oauth"]["refreshToken"] = "hch-rt-2"
    assert client_cache._fingerprint_basis(block, lambda: "hch-at-y") == basis


@pytest.mark.parametrize(
    "age, carried, want_exchanges",
    [
        (10, False, 0),
        (10, True, 1),
        (120, False, 1),
        (None, False, 1),
        (-3600, False, 1),
    ],
    ids=["10s", "10s-and-carried", "120s", "unknown", "clock-stepped-back"],
)
def test_a_forced_refresh_adopts_a_token_issued_in_the_last_minute(
    tmp_path, exchanges, age, carried, want_exchanges
):
    """The 401 came from a request that did not carry a token that new; another exchange would only log
    every sibling out. Older tokens, and grants stored before issuedAt, still exchange, and so does a token
    the failed request did carry: that one is known dead. So does one whose issuedAt is in the future, as
    when the local clock stepped backwards after it was issued."""
    path = tmp_path / "honcho.json"
    cred = _login(path)
    cred.issued_at = 0 if age is None else time.time() - age
    oauth._persist_credential(path, HOST, cred)

    token = oauth.force_refresh_token(
        path, HOST, failed_access_token=cred.access_token if carried else None
    )

    assert len(exchanges) == want_exchanges
    assert token == (cred.access_token if want_exchanges == 0 else "hch-at-rotated-101")


def test_a_siblings_rotation_is_picked_up_before_the_next_request(tmp_path, exchanges):
    """The hot path trusted its cached token until 120 s before expiry, so a process sharing the grant sent
    the superseded bearer and took a 401 after every rotation. Now a changed file is read again."""
    path = tmp_path / "honcho.json"
    _login(path)
    assert oauth.ensure_fresh_token(path, HOST) == ("hch-at-login-1", False)
    client = SimpleNamespace(_http=SimpleNamespace(api_key="hch-at-login-1"))

    _sibling_writes(path, "hch-at-from-sibling")
    config = SimpleNamespace(host=HOST, bound_config_path=lambda: path)
    client_cache._refresh_oauth(config, client, slot=None)

    assert client._http.api_key == "hch-at-from-sibling"
    assert exchanges == []


def test_an_unchanged_file_is_not_read_again(tmp_path, monkeypatch):
    path = tmp_path / "honcho.json"
    _login(path)
    oauth.ensure_fresh_token(path, HOST)
    monkeypatch.setattr(
        oauth, "_load_cred", lambda *a, **k: pytest.fail("hot path re-read the file")
    )

    assert oauth.ensure_fresh_token(path, HOST) == ("hch-at-login-1", False)
