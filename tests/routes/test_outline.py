"""GET /workspaces/{id}/outline: what it lists, what it leaves out, who may call it."""

import datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.config import settings
from src.crud import outline as outline_crud
from src.security import JWTParams, create_jwt
from src.utils.outline import DEFAULT_OUTLINE_TOKENS
from src.utils.scopes import scope_peer_name
from src.utils.tokens import estimate_tokens

NOW = datetime.datetime.now(datetime.UTC).replace(microsecond=0)


def _hours_ago(hours: float) -> datetime.datetime:
    return NOW - datetime.timedelta(hours=hours)


class _Seed:
    """Adds rows to one workspace. Rows are flushed parents first, on `flush`."""

    def __init__(self, workspace_name: str, tenant_id: str | None = None):
        self.keys: dict[str, Any] = {"workspace_name": workspace_name}
        if tenant_id is not None:
            self.keys["tenant_id"] = tenant_id
        self.parents: list[Any] = []
        self.children: list[Any] = []

    def peer(self, name: str, **fields: Any) -> None:
        self.parents.append(models.Peer(name=name, **self.keys, **fields))

    def scope(self, name: str) -> None:
        self.peer(scope_peer_name(name), internal_metadata={"kind": "scope"})

    def session(
        self,
        name: str,
        members: tuple[str, ...] = (),
        messages: tuple[tuple[str, datetime.datetime], ...] = (),
        **fields: Any,
    ) -> None:
        self.parents.append(models.Session(name=name, **self.keys, **fields))
        for position, member in enumerate(members):
            self.member(name, member, joined_at=_hours_ago(1000 - position))
        self.children.extend(
            models.Message(
                session_name=name,
                peer_name=peer,
                content="SECRET message text",
                seq_in_session=seq,
                created_at=at,
                **self.keys,
            )
            for seq, (peer, at) in enumerate(messages, start=1)
        )

    def member(self, session: str, peer: str, **fields: Any) -> None:
        self.children.append(
            models.SessionPeer(
                session_name=session, peer_name=peer, **self.keys, **fields
            )
        )

    async def flush(self, db: AsyncSession) -> None:
        db.add_all(self.parents)
        await db.flush()
        db.add_all(self.children)
        await db.commit()


@pytest.fixture
async def workspace(db_session: AsyncSession) -> str:
    """A workspace with one of everything an outline lists or leaves out."""
    name = "outline-workspace"
    db_session.add_all([models.Workspace(name=name), models.Workspace(name="other-ws")])
    await db_session.flush()

    seed = _Seed(name)
    for peer in ("ana", "ben", "cleo", "dev", "eve", "quiet"):
        seed.peer(peer)
    seed.peer("merged-peer", internal_metadata={"ingest": {"merged_into": "ana"}})
    seed.peer("deleted-peer", deleted_at=NOW)
    seed.scope("team")
    seed.scope("unused")
    seed.session(
        "launch",
        ("ana", "ben", scope_peer_name("team")),
        (("ana", _hours_ago(9)), ("ben", _hours_ago(3)), ("ana", _hours_ago(2))),
    )
    seed.session(
        "retro",
        ("cleo", "ana", "dev", "ben", "merged-peer", "deleted-peer"),
        (("cleo", _hours_ago(50)), ("ana", _hours_ago(49))),
    )
    # eve left, and left the message behind
    seed.member("retro", "eve", left_at=NOW)
    # a client whose clock is a little ahead
    seed.session("planned", ("dev",), (("dev", _hours_ago(-1 / 60)),))
    seed.session("empty")
    # being deleted, and more recent than everything else
    seed.session(
        "deleted-session",
        ("quiet", "ana", scope_peer_name("unused")),
        (("quiet", _hours_ago(0.1)), ("ana", _hours_ago(0.1))),
        is_active=False,
    )
    seed.session("tombstoned-session", ("quiet",), deleted_at=NOW)
    await seed.flush(db_session)

    other = _Seed("other-ws")
    other.peer("other-ws-peer")
    other.peer("ana")
    other.scope("other-ws-scope")
    other.session(
        "other-ws-session",
        ("other-ws-peer", "ana", scope_peer_name("other-ws-scope")),
        (("ana", _hours_ago(0.5)),),
    )
    await other.flush(db_session)

    # another tenant, with the same workspace, peer and session names
    # (merged, because the suite keeps the tenants table between tests)
    await db_session.merge(models.Tenant(tenant_id="other-tenant"))
    await db_session.flush()
    db_session.add(models.Workspace(name=name, tenant_id="other-tenant"))
    await db_session.flush()
    foreign = _Seed(name, "other-tenant")
    foreign.peer("ana")
    foreign.peer("other-tenant-peer")
    foreign.scope("team")
    foreign.scope("other-tenant-scope")
    foreign.session(
        "launch",
        ("other-tenant-peer",),
        (("ana", _hours_ago(0.5)), ("ana", _hours_ago(0.4))),
    )
    foreign.session(
        "other-tenant-session",
        ("ana", scope_peer_name("team")),
        (("ana", _hours_ago(0.3)),),
    )
    await foreign.flush(db_session)
    return name


def _get(client: TestClient, workspace_name: str, **params: Any) -> dict[str, Any]:
    response = client.get(f"/v3/workspaces/{workspace_name}/outline", params=params)
    assert response.status_code == 200, response.text
    return response.json()


def _row(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    return next(row for row in rows if row["id"] == name)


def _time(value: str) -> datetime.datetime:
    return datetime.datetime.fromisoformat(value)


@pytest.mark.parametrize("full", [False, True])
def test_lists_the_workspace_most_recent_first(
    client: TestClient, workspace: str, full: bool
):
    outline = _get(client, workspace, full=full)

    assert outline["totals"] == {"peers": 6, "sessions": 4, "scopes": 2}
    assert [(p["id"], p["session_count"]) for p in outline["peers"]] == [
        ("dev", 2),
        ("ana", 2),
        ("ben", 2),
        ("cleo", 1),
        ("eve", 0),
        ("quiet", 0),
    ]
    assert [(s["id"], s["session_count"]) for s in outline["scopes"]] == [
        ("team", 1),
        ("unused", 0),
    ]
    assert [
        (s["id"], s["peer_count"], s["message_count"]) for s in outline["sessions"]
    ] == [("planned", 1, 1), ("launch", 2, 3), ("retro", 4, 2), ("empty", 0, 0)]

    # newest message of the peer, of the session, and across the scope's sessions
    assert _time(_row(outline["peers"], "ben")["last_message_at"]) == _hours_ago(3)
    launch = _row(outline["sessions"], "launch")
    assert launch["peer_ids"] == ["ana", "ben"]
    assert _time(launch["last_message_at"]) == _hours_ago(2)
    assert _time(outline["scopes"][0]["last_message_at"]) == _hours_ago(2)
    # its only message is in a session being deleted
    assert _row(outline["peers"], "quiet")["last_message_at"] is None
    # a clock that is a little ahead counts as now
    planned = _time(_row(outline["sessions"], "planned")["last_message_at"])
    assert planned <= datetime.datetime.now(datetime.UTC)


@pytest.mark.asyncio
@pytest.mark.parametrize("full", [False, True])
async def test_a_message_dated_in_the_future_is_not_activity(
    client: TestClient, db_session: AsyncSession, full: bool
):
    """An import can date a message years ahead; that must not keep it on top."""
    db_session.add(models.Workspace(name="future"))
    await db_session.flush()
    years_ahead = _hours_ago(-24 * 365 * 4)
    seed = _Seed("future")
    for peer in ("ana", "ben", "zoe"):
        seed.peer(peer)
    for scope in ("a-old", "b-recent"):
        seed.scope(scope)
    seed.session(
        "a-old",
        ("ana", scope_peer_name("a-old")),
        (("ana", _hours_ago(30)), ("ana", years_ahead)),
    )
    seed.session(
        "b-recent", ("ben", scope_peer_name("b-recent")), (("ben", _hours_ago(1)),)
    )
    seed.session("c-only-future", ("zoe",), (("zoe", years_ahead),))
    await seed.flush(db_session)

    outline = _get(client, "future", full=full)
    times = {
        kind: [
            (row["id"], row["last_message_at"] and _time(row["last_message_at"]))
            for row in outline[kind]
        ]
        for kind in ("peers", "scopes", "sessions")
    }
    assert times == {
        "peers": [("ben", _hours_ago(1)), ("ana", _hours_ago(30)), ("zoe", None)],
        "scopes": [("b-recent", _hours_ago(1)), ("a-old", _hours_ago(30))],
        "sessions": [
            ("b-recent", _hours_ago(1)),
            ("a-old", _hours_ago(30)),
            ("c-only-future", None),
        ],
    }
    # it is still a message
    assert _row(outline["sessions"], "a-old")["message_count"] == 2


@pytest.mark.parametrize("full", [False, True])
def test_never_shows_what_is_left_out(client: TestClient, workspace: str, full: bool):
    response = client.get(
        f"/v3/workspaces/{workspace}/outline", params={"full": full}
    ).text
    for hidden in (
        "scope.",
        "merged-peer",
        "deleted-peer",
        "deleted-session",
        "tombstoned-session",
        "other-ws",
        "other-tenant",
        "SECRET",
    ):
        assert hidden not in response


def test_default_names_a_few_participants_and_full_names_all(
    client: TestClient, workspace: str
):
    default = _get(client, workspace)
    retro = _row(default["sessions"], "retro")
    assert (retro["peer_ids"], retro["peer_count"]) == (["cleo", "ana", "dev"], 4)
    assert "- retro | peers: cleo, ana, dev, +1 | 2 msgs | 2d ago" in default["content"]

    full = _get(client, workspace, full=True)
    retro = _row(full["sessions"], "retro")
    assert (retro["peer_ids"], retro["peer_count"]) == (
        ["cleo", "ana", "dev", "ben"],
        4,
    )
    at = _hours_ago(49).strftime("%Y-%m-%d %H:%M:%S UTC")
    assert f"- retro | peers: cleo, ana, dev, ben | 2 msgs | {at}" in full[
        "content"
    ].split("\n")


async def test_large_workspace_fits_the_default_and_is_whole_in_full(
    client: TestClient, db_session: AsyncSession
):
    db_session.add(models.Workspace(name="large"))
    await db_session.flush()
    seed = _Seed("large")
    count = outline_crud.DEFAULT_OUTLINE_ROWS + 20
    for i in range(count):
        seed.peer(f"peer-{i:03}")
        seed.scope(f"scope-{i:03}")
        seed.session(
            f"session-{i:03}",
            (f"peer-{i:03}", scope_peer_name(f"scope-{i:03}")),
            ((f"peer-{i:03}", _hours_ago(i)),),
        )
    await seed.flush(db_session)
    everything = {"peers": count, "sessions": count, "scopes": count}

    default = _get(client, "large")
    assert default["totals"] == everything
    assert estimate_tokens(default["content"]) <= DEFAULT_OUTLINE_TOKENS
    for kind in ("peer", "scope", "session"):
        listed = [row["id"] for row in default[f"{kind}s"]]
        assert 0 < len(listed) < count
        assert listed == [f"{kind}-{i:03}" for i in range(len(listed))]
        assert f"(+{count - len(listed)} more {kind}s)" in default["content"]

    full = _get(client, "large", full=True)
    assert full["totals"] == everything
    for kind in ("peer", "scope", "session"):
        names = [f"{kind}-{i:03}" for i in range(count)]
        assert [row["id"] for row in full[f"{kind}s"]] == names
        assert all(f"\n- {name} | " in full["content"] for name in names)
    assert "more" not in full["content"]


@pytest.mark.parametrize(
    ("recent", "more", "few_rows"),
    [
        # looks up every row the newest message doesn't show
        (1, 1, 1000),
        # reads more messages first, and looks up what they don't show
        (1, 3, 0),
        # the larger read has them all
        (1, 1000, 0),
    ],
)
def test_default_is_the_same_however_few_messages_it_reads(
    client: TestClient,
    workspace: str,
    monkeypatch: pytest.MonkeyPatch,
    recent: int,
    more: int,
    few_rows: int,
):
    def rows() -> dict[str, Any]:
        outline = _get(client, workspace)
        for row in [*outline["peers"], *outline["scopes"], *outline["sessions"]]:
            at = row["last_message_at"]
            # a time a little ahead is given as the time of the request
            if at is not None and _time(at) > NOW:
                row["last_message_at"] = "now"
        return {part: outline[part] for part in outline if part != "content"}

    expected = rows()
    monkeypatch.setattr(outline_crud, "RECENT_MESSAGES", recent)
    monkeypatch.setattr(outline_crud, "MORE_RECENT_MESSAGES", more)
    monkeypatch.setattr(outline_crud, "FEW_ROWS", few_rows)
    assert rows() == expected


@pytest.mark.parametrize(("quiet_sessions", "reads"), [(0, 1), (2, 1), (3, 2)])
async def test_reads_more_only_if_the_rest_is_a_lot_to_look_up(
    client: TestClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    quiet_sessions: int,
    reads: int,
):
    """A scope that isn't recently active mustn't slow every outline down."""
    monkeypatch.setattr(outline_crud, "DEFAULT_OUTLINE_ROWS", 2)
    monkeypatch.setattr(outline_crud, "RECENT_MESSAGES", 2)
    monkeypatch.setattr(outline_crud, "FEW_ROWS", 2)
    db_session.add(models.Workspace(name="quiet-scope"))
    await db_session.flush()
    seed = _Seed("quiet-scope")
    for peer in ("ana", "ben"):
        seed.peer(peer)
    for scope in ("busy", "quiet"):
        seed.scope(scope)
    seed.session("s1", ("ana", scope_peer_name("busy")), (("ana", _hours_ago(1)),))
    seed.session("s2", ("ben",), (("ben", _hours_ago(2)),))
    for i in range(quiet_sessions):
        seed.session(
            f"quiet-{i}", (scope_peer_name("quiet"),), (("ana", _hours_ago(50 + i)),)
        )
    await seed.flush(db_session)

    newest_read: list[int | None] = []
    get_activity = outline_crud._get_activity  # pyright: ignore[reportPrivateUsage]

    async def spy(*args: Any) -> Any:
        newest_read.append(args[-1])
        return await get_activity(*args)

    monkeypatch.setattr(outline_crud, "_get_activity", spy)
    outline = _get(client, "quiet-scope")
    assert len(newest_read) == reads
    assert [
        (scope["id"], scope["session_count"], scope["last_message_at"] is not None)
        for scope in outline["scopes"]
    ] == [("busy", 1, True), ("quiet", quiet_sessions, quiet_sessions > 0)]


@pytest.mark.parametrize("full", [False, True])
async def test_a_session_is_as_recent_as_its_newest_message(
    client: TestClient, db_session: AsyncSession, full: bool
):
    """Older messages can be added after newer ones, such as by an import."""
    db_session.add(models.Workspace(name="backfilled"))
    await db_session.flush()
    seed = _Seed("backfilled")
    seed.peer("ana")
    seed.scope("team")
    seed.session(
        "backfilled",
        ("ana", scope_peer_name("team")),
        (("ana", _hours_ago(1)), ("ana", _hours_ago(90))),
    )
    await seed.flush(db_session)

    outline = _get(client, "backfilled", full=full)
    for kind in ("peers", "scopes", "sessions"):
        assert _time(outline[kind][0]["last_message_at"]) == _hours_ago(1)


def test_full_is_refused_above_the_limit(
    client: TestClient, workspace: str, monkeypatch: pytest.MonkeyPatch
):
    # 6 peers, 4 sessions and 2 scopes
    monkeypatch.setattr(outline_crud, "MAX_FULL_OUTLINE_ENTRIES", 12)
    assert _get(client, workspace, full=True)["totals"]["peers"] == 6

    monkeypatch.setattr(outline_crud, "MAX_FULL_OUTLINE_ENTRIES", 11)
    refused = client.get(f"/v3/workspaces/{workspace}/outline", params={"full": True})
    assert refused.status_code == 422
    assert "12 peers, sessions and scopes" in refused.json()["detail"]
    assert "at most 11" in refused.json()["detail"]
    # the default outline has no limit
    assert _get(client, workspace)["totals"]["peers"] == 6


def test_missing_workspace_is_a_404(client: TestClient):
    assert client.get("/v3/workspaces/missing/outline").status_code == 404


async def test_new_workspace(client: TestClient, db_session: AsyncSession):
    db_session.add(models.Workspace(name="new"))
    await db_session.commit()
    outline = _get(client, "new")
    assert outline["content"].startswith(
        "Workspace: new (0 peers, 0 sessions, 0 scopes)\nAs of "
    )
    assert (outline["peers"], outline["scopes"], outline["sessions"]) == ([], [], [])


@pytest.mark.parametrize(
    ("key", "status"),
    [
        (JWTParams(ad=True), 200),
        (JWTParams(w="outline-workspace"), 200),
        (JWTParams(w="other-ws"), 401),
        (JWTParams(w="outline-workspace", p="ana"), 401),
        (JWTParams(w="outline-workspace", s="launch"), 401),
        (JWTParams(w="outline-workspace", sc="team"), 401),
    ],
    ids=["admin", "workspace", "other-workspace", "peer", "session", "scope"],
)
@pytest.mark.parametrize("full", [False, True])
def test_only_workspace_and_admin_keys_can_read_it(
    client: TestClient,
    workspace: str,
    monkeypatch: pytest.MonkeyPatch,
    key: JWTParams,
    status: int,
    full: bool,
):
    # An outline names everyone in the workspace
    monkeypatch.setattr(settings.AUTH, "USE_AUTH", True)
    monkeypatch.setattr(settings.AUTH, "JWT_SECRET", "test-secret")
    client.headers["Authorization"] = f"Bearer {create_jwt(key)}"
    response = client.get(f"/v3/workspaces/{workspace}/outline", params={"full": full})
    assert response.status_code == status
