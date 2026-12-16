"""The conclusion graph routes answer for the caller's workspace."""

import asyncio
import datetime
import json
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
from arro3.core import Table
from arro3.io import read_ipc_stream
from fastapi.testclient import TestClient
from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.config import settings
from src.models import Peer, Workspace
from src.routers import graph as graph_router
from src.security import JWTParams, create_jwt
from src.telemetry import prometheus_metrics
from src.utils.graph_arrow import MEDIA_TYPE
from src.utils.scopes import scope_peer_name

T0 = datetime.datetime(2024, 1, 1, tzinfo=datetime.UTC)
TEAM = scope_peer_name("team")
MISSING_ID = "z" * 21


async def _seed(db: AsyncSession, workspace: Workspace, alice: Peer) -> dict[str, str]:
    """Seed one graph and return each conclusion's ID by name."""
    ws, me = workspace.name, alice.name
    db.add_all(
        [
            models.Peer(name="bob", workspace_name=ws),
            models.Peer(
                name=TEAM, workspace_name=ws, internal_metadata={"kind": "scope"}
            ),
            models.Session(name="s1", workspace_name=ws),
        ]
    )
    await db.flush()
    db.add_all(
        [
            models.Collection(workspace_name=ws, observer=me, observed="bob"),
            models.Collection(workspace_name=ws, observer=me, observed=me),
            models.Collection(workspace_name=ws, observer=TEAM, observed="bob"),
        ]
    )
    await db.flush()

    def doc(minutes: int, **fields: Any) -> models.Document:
        # workspace_name comes first: the source_ids setter reads it
        values: dict[str, Any] = {
            "workspace_name": ws,
            "observer": me,
            "observed": "bob",
            "content": f"conclusion at minute {minutes}",
            "created_at": T0 + datetime.timedelta(minutes=minutes),
        }
        return models.Document(**(values | fields))

    root = doc(0, session_name="s1")
    other = doc(1, observed=me)
    deleted = doc(2, deleted_at=T0)
    db.add_all([root, other, deleted])
    await db.flush()
    derived = doc(3, level="deductive", times_derived=2, source_ids=[root.id, other.id])
    partial = doc(4, level="inductive", source_ids=[deleted.id, MISSING_ID])
    lonely = doc(5, level="deductive")
    copy = doc(6, observer=TEAM, internal_metadata={"copied_from": root.id})
    db.add_all([derived, partial, lonely, copy])
    await db.commit()
    named = {
        "root": root,
        "other": other,
        "deleted": deleted,
        "derived": derived,
        "partial": partial,
        "lonely": lonely,
        "copy": copy,
    }
    return {name: d.id for name, d in named.items()}


def _values(column: Any) -> list[Any]:
    # arro3's stub says to_pylist returns an ndarray; it returns a list
    values: object = column.to_pylist()
    assert isinstance(values, list)
    return cast("list[Any]", values)


def _decode(body: bytes) -> dict[str, list[Any]]:
    table = Table.from_batches(list(read_ipc_stream(body)))
    return {name: _values(table.column(name)) for name in table.column_names}


def _names(graph: dict[str, Any], ids: dict[str, str]) -> list[str]:
    by_id = {doc_id: name for name, doc_id in ids.items()}
    return [by_id[doc_id] for doc_id in graph["id"]]


def _use_key(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, params: JWTParams
) -> None:
    monkeypatch.setattr(settings.AUTH, "USE_AUTH", True)
    monkeypatch.setattr(settings.AUTH, "JWT_SECRET", "test-secret")
    client.headers["Authorization"] = f"Bearer {create_jwt(params)}"


async def test_whole_workspace_graph(
    client: TestClient, db_session: AsyncSession, sample_data: tuple[Workspace, Peer]
):
    workspace, alice = sample_data
    ids = await _seed(db_session, workspace, alice)

    response = client.get(f"/v3/workspaces/{workspace.name}/graph")
    assert response.status_code == 200
    assert response.headers["content-type"] == MEDIA_TYPE
    graph = _decode(response.content)

    # a graph that names no observer leaves the scope's copy out
    order = _names(graph, ids)
    assert order == ["root", "other", "derived", "partial", "lonely"]
    at = {name: k for k, name in enumerate(order)}
    assert graph["created_at"][at["root"]] == T0
    assert graph["session"][at["root"]] == "s1"
    assert graph["session"][at["other"]] is None
    assert graph["observed"][at["other"]] == alice.name
    assert graph["observer_kind"][at["root"]] == "peer"
    assert not any(graph["is_copy"])
    assert graph["times_derived"][at["derived"]] == 2

    assert graph["sources"][at["derived"]] == [at["root"], at["other"]]
    assert graph["lineage"][at["derived"]] == "complete"

    p = at["partial"]
    unresolved = (
        graph["unresolved_outside"][p],
        graph["unresolved_deleted"][p],
        graph["unresolved_unknown"][p],
    )
    assert unresolved == (0, 1, 1)
    assert graph["lineage"][p] == "partial"
    assert graph["lineage"][at["lonely"]] == "unknown"
    assert graph["lineage"][at["root"]] == "not_applicable"

    assert MISSING_ID.encode() not in response.content
    assert ids["deleted"].encode() not in response.content
    assert ids["copy"].encode() not in response.content


async def test_a_copy_comes_back_when_its_scope_is_named(
    client: TestClient, db_session: AsyncSession, sample_data: tuple[Workspace, Peer]
):
    workspace, alice = sample_data
    ids = await _seed(db_session, workspace, alice)

    response = client.get(
        f"/v3/workspaces/{workspace.name}/graph",
        params={
            "perspective": [
                json.dumps([alice.name, "bob"]),
                json.dumps([TEAM, "bob"]),
            ]
        },
    )
    assert response.status_code == 200
    graph = _decode(response.content)

    order = _names(graph, ids)
    assert order == ["root", "derived", "partial", "lonely", "copy"]
    at = {name: k for k, name in enumerate(order)}
    assert graph["observer"][at["copy"]] == TEAM
    assert graph["observer_kind"][at["copy"]] == "scope"
    assert graph["is_copy"][at["copy"]] is True
    assert graph["copied_from"][at["copy"]] == at["root"]


async def test_sources_outside_the_filter_count_as_outside(
    client: TestClient, db_session: AsyncSession, sample_data: tuple[Workspace, Peer]
):
    workspace, alice = sample_data
    ids = await _seed(db_session, workspace, alice)

    response = client.get(
        f"/v3/workspaces/{workspace.name}/graph", params={"observed": "bob"}
    )
    graph = _decode(response.content)

    order = _names(graph, ids)
    assert "other" not in order
    d = order.index("derived")
    unresolved = (
        graph["unresolved_outside"][d],
        graph["unresolved_deleted"][d],
        graph["unresolved_unknown"][d],
    )
    assert unresolved == (1, 0, 0)
    assert graph["lineage"][d] == "partial"
    assert ids["other"].encode() not in response.content


async def test_a_copy_without_its_original_has_no_copied_from(
    client: TestClient, db_session: AsyncSession, sample_data: tuple[Workspace, Peer]
):
    workspace, alice = sample_data
    ids = await _seed(db_session, workspace, alice)

    response = client.get(
        f"/v3/workspaces/{workspace.name}/graph", params={"observer": TEAM}
    )
    graph = _decode(response.content)

    assert _names(graph, ids) == ["copy"]
    assert graph["is_copy"] == [True]
    assert graph["copied_from"] == [None]
    assert graph["observer_kind"] == ["scope"]


async def test_matching_etags_return_304(
    client: TestClient, db_session: AsyncSession, sample_data: tuple[Workspace, Peer]
):
    workspace, alice = sample_data
    await _seed(db_session, workspace, alice)
    url = f"/v3/workspaces/{workspace.name}/graph"
    etag = client.get(url).headers["etag"]

    for header in (etag, f"W/{etag}", f'"other", {etag}'):
        response = client.get(url, headers={"If-None-Match": header})
        assert response.status_code == 304, header
        assert response.content == b""
    assert client.get(url, headers={"If-None-Match": '"other"'}).status_code == 200


def _mine(model: Any) -> Any:
    return model.tenant_id == models.scoped_tenant_id()


async def _add_a_conclusion(db: AsyncSession, ws: str, me: str, _: dict[str, str]):
    db.add(
        models.Document(
            workspace_name=ws,
            observer=me,
            observed="bob",
            content="one more",
            created_at=T0 + datetime.timedelta(minutes=9),
        )
    )


async def _soft_delete_a_conclusion(
    db: AsyncSession, _ws: str, _me: str, ids: dict[str, str]
):
    await db.execute(
        update(models.Document)
        .where(_mine(models.Document), models.Document.id == ids["lonely"])
        .values(deleted_at=T0)
    )


async def _soft_delete_a_source(
    db: AsyncSession, _ws: str, _me: str, ids: dict[str, str]
):
    # root stays a source of derived, and its class goes from resolved to deleted
    await db.execute(
        update(models.Document)
        .where(_mine(models.Document), models.Document.id == ids["root"])
        .values(deleted_at=T0)
    )


async def _hard_delete_a_deleted_source(
    db: AsyncSession, _ws: str, _me: str, ids: dict[str, str]
):
    # partial's source goes from deleted to unknown
    await db.execute(
        delete(models.Document).where(
            _mine(models.Document), models.Document.id == ids["deleted"]
        )
    )


async def _add_a_source_link(db: AsyncSession, ws: str, _me: str, ids: dict[str, str]):
    db.add(
        models.DocumentSource(
            derived_id=ids["lonely"],
            source_id=ids["root"],
            position=0,
            workspace_name=ws,
        )
    )


async def _change_times_derived(
    db: AsyncSession, _ws: str, _me: str, ids: dict[str, str]
):
    await db.execute(
        update(models.Document)
        .where(_mine(models.Document), models.Document.id == ids["derived"])
        .values(times_derived=3)
    )


async def _delete_a_peer(db: AsyncSession, ws: str, _me: str, _: dict[str, str]):
    await db.execute(
        update(models.Peer)
        .where(
            _mine(models.Peer),
            models.Peer.workspace_name == ws,
            models.Peer.name == "bob",
        )
        .values(deleted_at=T0)
    )


async def _delete_a_session(db: AsyncSession, ws: str, _me: str, _: dict[str, str]):
    await db.execute(
        update(models.Session)
        .where(
            _mine(models.Session),
            models.Session.workspace_name == ws,
            models.Session.name == "s1",
        )
        .values(deleted_at=T0)
    )


ETAG_CHANGES = [
    _add_a_conclusion,
    _soft_delete_a_conclusion,
    _soft_delete_a_source,
    _hard_delete_a_deleted_source,
    _add_a_source_link,
    _change_times_derived,
    _delete_a_peer,
    _delete_a_session,
]


@pytest.mark.parametrize("change", ETAG_CHANGES, ids=lambda change: change.__name__)
async def test_the_etag_changes_when_the_graph_would(
    client: TestClient,
    db_session: AsyncSession,
    sample_data: tuple[Workspace, Peer],
    change: Any,
):
    workspace, alice = sample_data
    ids = await _seed(db_session, workspace, alice)
    url = f"/v3/workspaces/{workspace.name}/graph"
    before = client.get(url)
    assert client.get(url).headers["etag"] == before.headers["etag"]

    await change(db_session, workspace.name, alice.name, ids)
    await db_session.commit()

    after = client.get(url, headers={"If-None-Match": before.headers["etag"]})
    assert after.status_code == 200
    assert after.headers["etag"] != before.headers["etag"]


async def test_a_graph_over_the_limit_is_refused(
    client: TestClient,
    db_session: AsyncSession,
    sample_data: tuple[Workspace, Peer],
    monkeypatch: pytest.MonkeyPatch,
):
    workspace, alice = sample_data
    await _seed(db_session, workspace, alice)
    url = f"/v3/workspaces/{workspace.name}/graph"
    built, refused = MagicMock(), MagicMock()
    monkeypatch.setattr(prometheus_metrics, "record_graph_built", built)
    monkeypatch.setattr(prometheus_metrics, "record_graph_refused", refused)

    # the seed has six live conclusions, one of them a scope's copy, which a
    # graph that names no observer neither holds nor counts
    monkeypatch.setattr(settings.GRAPH, "MAX_CONCLUSIONS", 5)
    assert client.get(url).status_code == 200
    assert built.call_args.kwargs["conclusions"] == 5
    assert set(built.call_args.kwargs["stages"]) == {
        "probe",
        "wait",
        "db",
        "build",
        "encode",
    }
    refused.assert_not_called()

    monkeypatch.setattr(settings.GRAPH, "MAX_CONCLUSIONS", 4)
    response = client.get(url)
    assert response.status_code == 422
    assert "more than 4 conclusions" in response.json()["detail"]
    refused.assert_called_once_with()
    assert client.get(url, params={"observer": TEAM}).status_code == 200


async def test_scope_copies_do_not_count_toward_the_limit(
    client: TestClient,
    db_session: AsyncSession,
    sample_data: tuple[Workspace, Peer],
    monkeypatch: pytest.MonkeyPatch,
):
    """A workspace at the limit, with a scope that copied all of it, still draws whole."""
    workspace, alice = sample_data
    ws, me = workspace.name, alice.name
    db_session.add_all(
        [
            models.Peer(name="bob", workspace_name=ws),
            models.Peer(
                name=TEAM, workspace_name=ws, internal_metadata={"kind": "scope"}
            ),
        ]
    )
    await db_session.flush()
    db_session.add_all(
        [
            models.Collection(workspace_name=ws, observer=me, observed="bob"),
            models.Collection(workspace_name=ws, observer=TEAM, observed="bob"),
        ]
    )
    await db_session.flush()
    originals = [
        models.Document(
            workspace_name=ws,
            observer=me,
            observed="bob",
            content=f"original {k}",
            created_at=T0 + datetime.timedelta(minutes=k),
        )
        for k in range(3)
    ]
    db_session.add_all(originals)
    await db_session.flush()
    # each copy is newer than every original, so a cut by newest meets them first
    db_session.add_all(
        [
            models.Document(
                workspace_name=ws,
                observer=TEAM,
                observed="bob",
                content=f"original {k}",
                created_at=T0 + datetime.timedelta(minutes=10 + k),
                internal_metadata={"copied_from": original.id},
            )
            for k, original in enumerate(originals)
        ]
    )
    await db_session.commit()
    url = f"/v3/workspaces/{ws}/graph"
    original_ids = sorted(d.id for d in originals)

    monkeypatch.setattr(settings.GRAPH, "MAX_CONCLUSIONS", 3)
    overview = client.get(f"{url}/overview").json()
    assert overview["conclusions"] == 3
    assert overview["max_conclusions"] == 3

    whole = client.get(url)
    assert whole.status_code == 200, whole.text
    graph = _decode(whole.content)
    assert sorted(graph["id"]) == original_ids
    assert not any(graph["is_copy"])

    newest = _decode(client.get(url, params={"newest": 2}).content)
    assert not any(newest["is_copy"])
    assert newest["id"] == [originals[1].id, originals[2].id]

    # one more original takes the graph over the limit; copies never did
    db_session.add(
        models.Document(
            workspace_name=ws,
            observer=me,
            observed="bob",
            content="one more",
            created_at=T0 + datetime.timedelta(minutes=5),
        )
    )
    await db_session.commit()
    assert client.get(url).status_code == 422
    assert client.get(f"{url}/overview").json()["conclusions"] == 4

    # a request that names the scope asked for its copies, and they count
    monkeypatch.setattr(settings.GRAPH, "MAX_CONCLUSIONS", 2)
    assert client.get(url, params={"observer": TEAM}).status_code == 422
    monkeypatch.setattr(settings.GRAPH, "MAX_CONCLUSIONS", 3)
    scope = _decode(client.get(url, params={"observer": TEAM}).content)
    assert scope["is_copy"] == [True, True, True]


async def test_what_a_scope_derived_from_its_copies_leaves_with_them(
    client: TestClient, db_session: AsyncSession, sample_data: tuple[Workspace, Peer]
):
    """A graph that names no observer leaves out the whole scope perspective, so
    nothing in it cites a copy it left out."""
    workspace, alice = sample_data
    ids = await _seed(db_session, workspace, alice)
    dreamed = models.Document(
        workspace_name=workspace.name,
        observer=TEAM,
        observed="bob",
        content="what the scope's dream derived from its copy",
        level="deductive",
        created_at=T0 + datetime.timedelta(minutes=7),
    )
    dreamed.source_ids = [ids["copy"]]
    db_session.add(dreamed)
    await db_session.commit()
    ids["dreamed"] = dreamed.id
    url = f"/v3/workspaces/{workspace.name}/graph"

    whole = _decode(client.get(url).content)
    assert _names(whole, ids) == ["root", "other", "derived", "partial", "lonely"]
    assert not any(whole["unresolved_outside"])
    assert client.get(f"{url}/overview").json()["conclusions"] == 5

    scope = _decode(client.get(url, params={"observer": TEAM}).content)
    order = _names(scope, ids)
    assert order == ["copy", "dreamed"]
    assert scope["sources"][order.index("dreamed")] == [order.index("copy")]
    assert scope["lineage"][order.index("dreamed")] == "complete"

    listed = client.get(f"{url}/overview", params={"include_scopes": "true"}).json()
    team = [p for p in listed["perspectives"] if p["observer"] == TEAM]
    assert [(p["conclusions"], p["derived"]) for p in team] == [(2, 1)]
    assert listed["conclusions"] == 5


async def test_overview_counts_live_conclusions_per_perspective(
    client: TestClient, db_session: AsyncSession, sample_data: tuple[Workspace, Peer]
):
    workspace, alice = sample_data
    await _seed(db_session, workspace, alice)

    url = f"/v3/workspaces/{workspace.name}/graph/overview"
    response = client.get(url)
    assert response.status_code == 200
    body = response.json()
    # what a graph that names no observer holds: the scope's copy is left out
    assert body["conclusions"] == 5

    def counts(body: dict[str, Any]) -> dict[tuple[str, str], tuple[int, int]]:
        return {
            (p["observer"], p["observed"]): (p["conclusions"], p["derived"])
            for p in body["perspectives"]
        }

    # the scope's perspective is left out, as the peer list leaves scopes out
    assert counts(body) == {
        (alice.name, "bob"): (4, 3),
        (alice.name, alice.name): (1, 0),
    }
    assert body["perspectives"][0]["observed"] == "bob"
    assert "version" not in body

    with_scopes = client.get(url, params={"include_scopes": "true"}).json()
    assert counts(with_scopes) == counts(body) | {(TEAM, "bob"): (1, 0)}
    # the total does not change with what is listed
    assert with_scopes["conclusions"] == 5


async def test_text_returns_live_conclusions_only(
    client: TestClient, db_session: AsyncSession, sample_data: tuple[Workspace, Peer]
):
    workspace, alice = sample_data
    ids = await _seed(db_session, workspace, alice)

    response = client.post(
        f"/v3/workspaces/{workspace.name}/graph/text",
        json={"ids": [ids["root"], ids["deleted"], MISSING_ID]},
    )
    assert response.status_code == 200
    assert response.json()["items"] == [
        {
            "id": ids["root"],
            "content": "conclusion at minute 0",
            "session_id": "s1",
            "source_message_ids": None,
        }
    ]


async def test_text_returns_cited_messages_in_citation_order(
    client: TestClient, db_session: AsyncSession, sample_data: tuple[Workspace, Peer]
):
    workspace, alice = sample_data
    ids = await _seed(db_session, workspace, alice)
    messages = [
        models.Message(
            workspace_name=workspace.name,
            session_name="s1",
            peer_name=alice.name,
            content=content,
            seq_in_session=seq,
        )
        for seq, content in enumerate(["first", "second"], 1)
    ]
    db_session.add_all(messages)
    await db_session.flush()
    cited = [messages[1].public_id, messages[0].public_id]
    root = await db_session.scalar(
        select(models.Document).where(
            _mine(models.Document), models.Document.id == ids["root"]
        )
    )
    assert root is not None
    root.source_message_ids = cited
    await db_session.commit()

    response = client.post(
        f"/v3/workspaces/{workspace.name}/graph/text", json={"ids": [ids["root"]]}
    )
    assert response.json()["items"][0]["source_message_ids"] == cited


async def test_newest_returns_the_newest_conclusions_of_a_graph_over_the_limit(
    client: TestClient,
    db_session: AsyncSession,
    sample_data: tuple[Workspace, Peer],
    monkeypatch: pytest.MonkeyPatch,
):
    workspace, alice = sample_data
    ids = await _seed(db_session, workspace, alice)
    url = f"/v3/workspaces/{workspace.name}/graph"
    refused = MagicMock()
    monkeypatch.setattr(prometheus_metrics, "record_graph_refused", refused)
    # the seed has five live conclusions besides the scope's copy
    monkeypatch.setattr(settings.GRAPH, "MAX_CONCLUSIONS", 4)
    assert client.get(url).status_code == 422
    refused.reset_mock()

    # the newest of a graph that names no observer skip the copy, the newest row
    response = client.get(url, params={"newest": 3})
    assert response.status_code == 200
    graph = _decode(response.content)

    order = _names(graph, ids)
    assert order == ["derived", "partial", "lonely"]
    # root and other are live but older than the cut
    d = order.index("derived")
    assert graph["unresolved_outside"][d] == 2
    assert graph["sources"][d] == []
    assert graph["lineage"][d] == "partial"
    assert ids["root"].encode() not in response.content
    refused.assert_not_called()

    # the whole graph when it has fewer conclusions than asked for
    monkeypatch.setattr(settings.GRAPH, "MAX_CONCLUSIONS", 100)
    whole = _decode(client.get(url, params={"newest": 100}).content)
    assert len(whole["id"]) == 5


async def test_newest_combines_with_a_perspective(
    client: TestClient, db_session: AsyncSession, sample_data: tuple[Workspace, Peer]
):
    workspace, alice = sample_data
    ids = await _seed(db_session, workspace, alice)

    response = client.get(
        f"/v3/workspaces/{workspace.name}/graph",
        params={"observer": alice.name, "observed": "bob", "newest": 2},
    )

    assert _names(_decode(response.content), ids) == ["partial", "lonely"]


def test_newest_past_the_limit_or_below_one_is_422(
    client: TestClient,
    sample_data: tuple[Workspace, Peer],
    monkeypatch: pytest.MonkeyPatch,
):
    workspace, _ = sample_data
    url = f"/v3/workspaces/{workspace.name}/graph"
    monkeypatch.setattr(settings.GRAPH, "MAX_CONCLUSIONS", 5)

    response = client.get(url, params={"newest": 6})
    assert response.status_code == 422
    assert "at most 5" in response.json()["detail"]
    assert client.get(url, params={"newest": 0}).status_code == 422


async def test_sessions_narrow_the_graph_and_its_size_check(
    client: TestClient,
    db_session: AsyncSession,
    sample_data: tuple[Workspace, Peer],
    monkeypatch: pytest.MonkeyPatch,
):
    workspace, alice = sample_data
    ids = await _seed(db_session, workspace, alice)
    db_session.add(models.Session(name="s2", workspace_name=workspace.name))
    await db_session.flush()
    db_session.add(
        models.Document(
            workspace_name=workspace.name,
            observer=alice.name,
            observed="bob",
            content="said in s2",
            session_name="s2",
            level="deductive",
            created_at=T0 + datetime.timedelta(minutes=7),
            source_ids=[ids["root"]],
        )
    )
    await db_session.commit()
    url = f"/v3/workspaces/{workspace.name}/graph"

    one = _decode(client.get(url, params={"session": "s1"}).content)
    assert _names(one, ids) == ["root"]

    both = _decode(client.get(url, params={"session": ["s1", "s2"]}).content)
    assert len(both["id"]) == 2
    assert both["sources"][1] == [0]

    # its source sits in s1, which the filter leaves out
    alone = _decode(client.get(url, params={"session": "s2"}).content)
    assert alone["unresolved_outside"] == [1]

    # seven live conclusions in the workspace, one of them in s1
    monkeypatch.setattr(settings.GRAPH, "MAX_CONCLUSIONS", 1)
    assert client.get(url).status_code == 422
    assert client.get(url, params={"session": "s1"}).status_code == 200
    assert client.get(url, params={"session": ["s1", "s2"]}).status_code == 422
    newest = client.get(url, params={"session": ["s1", "s2"], "newest": 1})
    assert _decode(newest.content)["session"] == ["s2"]


async def test_time_bounds_include_the_start_and_leave_out_the_end(
    client: TestClient,
    db_session: AsyncSession,
    sample_data: tuple[Workspace, Peer],
    monkeypatch: pytest.MonkeyPatch,
):
    workspace, alice = sample_data
    ids = await _seed(db_session, workspace, alice)
    url = f"/v3/workspaces/{workspace.name}/graph"

    def at(minutes: int) -> str:
        return (T0 + datetime.timedelta(minutes=minutes)).isoformat()

    def names(**params: Any) -> list[str]:
        response = client.get(url, params=params)
        assert response.status_code == 200, response.text
        return _names(_decode(response.content), ids)

    assert names(created_after=at(3), created_before=at(5)) == ["derived", "partial"]
    # a time with no offset is UTC
    assert names(created_after="2024-01-01T00:03:00", created_before=at(5)) == [
        "derived",
        "partial",
    ]
    # two windows that meet share no conclusion and miss none
    assert names(created_before=at(3)) == ["root", "other"]
    assert names(created_after=at(3)) == ["derived", "partial", "lonely"]
    # the newest conclusions before a time
    assert names(created_before=at(5), newest=1) == ["partial"]

    window = _decode(
        client.get(
            url, params={"created_after": at(3), "created_before": at(5)}
        ).content
    )
    # derived's sources are live but older than the window
    assert window["unresolved_outside"][0] == 2

    # the size check counts the window: five conclusions, two of them in it
    monkeypatch.setattr(settings.GRAPH, "MAX_CONCLUSIONS", 2)
    assert client.get(url).status_code == 422
    assert names(created_after=at(3), created_before=at(5)) == ["derived", "partial"]


def test_time_bounds_that_hold_nothing_or_do_not_parse_are_422(
    client: TestClient, sample_data: tuple[Workspace, Peer]
):
    workspace, _ = sample_data
    url = f"/v3/workspaces/{workspace.name}/graph"
    t = T0.isoformat()

    backwards = client.get(url, params={"created_after": t, "created_before": t})
    assert backwards.status_code == 422
    assert "earlier than created_before" in backwards.json()["detail"]
    assert client.get(url, params={"created_before": "yesterday"}).status_code == 422


async def test_several_perspectives_come_back_as_one_graph(
    client: TestClient,
    db_session: AsyncSession,
    sample_data: tuple[Workspace, Peer],
    monkeypatch: pytest.MonkeyPatch,
):
    workspace, alice = sample_data
    ids = await _seed(db_session, workspace, alice)
    url = f"/v3/workspaces/{workspace.name}/graph"
    me = alice.name
    both = [json.dumps([me, "bob"]), json.dumps([me, me])]

    graph = _decode(client.get(url, params={"perspective": both}).content)
    order = _names(graph, ids)
    assert order == ["root", "other", "derived", "partial", "lonely"]
    # a source in the other perspective is in the same graph, so it resolves
    d = order.index("derived")
    assert graph["sources"][d] == [order.index("root"), order.index("other")]
    assert graph["lineage"][d] == "complete"

    one = client.get(url, params={"perspective": json.dumps([me, me])})
    assert _names(_decode(one.content), ids) == ["other"]

    # the limit is on the total: five conclusions across the two
    monkeypatch.setattr(settings.GRAPH, "MAX_CONCLUSIONS", 4)
    assert client.get(url, params={"perspective": both}).status_code == 422
    newest = client.get(url, params={"perspective": both, "newest": 2})
    assert _names(_decode(newest.content), ids) == ["partial", "lonely"]


def test_a_perspective_is_checked_before_any_graph_is_built(
    client: TestClient, sample_data: tuple[Workspace, Peer]
):
    workspace, alice = sample_data
    url = f"/v3/workspaces/{workspace.name}/graph"
    me = alice.name
    pair = json.dumps([me, me])

    for malformed in (f"{me}:{me}", json.dumps([me]), json.dumps([me, ""]), "{}"):
        response = client.get(url, params={"perspective": malformed})
        assert response.status_code == 422, malformed
        assert "JSON array of two peer names" in response.json()["detail"]

    for position in ("observer", "observed"):
        response = client.get(url, params={"perspective": pair, position: me})
        assert response.status_code == 422, position
        assert "not both" in response.json()["detail"]

    missing = client.get(url, params={"perspective": json.dumps([me, "no-such-peer"])})
    assert missing.status_code == 404
    assert "no-such-peer" in missing.json()["detail"]


async def test_levels_narrow_the_graph_and_its_size_check(
    client: TestClient,
    db_session: AsyncSession,
    sample_data: tuple[Workspace, Peer],
    monkeypatch: pytest.MonkeyPatch,
):
    workspace, alice = sample_data
    ids = await _seed(db_session, workspace, alice)
    url = f"/v3/workspaces/{workspace.name}/graph"

    one = _decode(client.get(url, params={"level": "deductive"}).content)
    assert _names(one, ids) == ["derived", "lonely"]
    # derived's sources are explicit, which the filter leaves out
    assert one["unresolved_outside"][0] == 2

    two = client.get(url, params={"level": ["deductive", "inductive"]})
    assert _names(_decode(two.content), ids) == ["derived", "partial", "lonely"]
    assert client.get(url, params={"level": "implicit"}).status_code == 422

    # six conclusions, two of them deductive
    monkeypatch.setattr(settings.GRAPH, "MAX_CONCLUSIONS", 2)
    assert client.get(url).status_code == 422
    assert client.get(url, params={"level": "deductive"}).status_code == 200
    newest = client.get(url, params={"level": ["deductive", "inductive"], "newest": 1})
    assert _names(_decode(newest.content), ids) == ["lonely"]


async def test_overview_lists_the_limit_and_days_when_asked(
    client: TestClient, db_session: AsyncSession, sample_data: tuple[Workspace, Peer]
):
    workspace, alice = sample_data
    await _seed(db_session, workspace, alice)
    db_session.add(
        models.Document(
            workspace_name=workspace.name,
            observer=alice.name,
            observed="bob",
            content="two days on",
            created_at=T0 + datetime.timedelta(days=2, hours=23),
        )
    )
    await db_session.commit()
    url = f"/v3/workspaces/{workspace.name}/graph/overview"

    plain = client.get(url).json()
    assert plain["max_conclusions"] == settings.GRAPH.MAX_CONCLUSIONS
    assert all("days" not in p for p in plain["perspectives"])

    body = client.get(url, params={"days": "true"}).json()
    assert body["conclusions"] == 6
    assert [(p["observer"], p["observed"]) for p in body["perspectives"]] == [
        (p["observer"], p["observed"]) for p in plain["perspectives"]
    ]
    days = {(p["observer"], p["observed"]): p["days"] for p in body["perspectives"]}
    assert days == {
        (alice.name, "bob"): [["2024-01-01", 1, 3], ["2024-01-03", 1, 0]],
        (alice.name, alice.name): [["2024-01-01", 1, 0]],
    }
    with_scopes = client.get(url, params={"days": "true", "include_scopes": "true"})
    assert with_scopes.json()["conclusions"] == 6
    assert [p["days"] for p in with_scopes.json()["perspectives"]][-1] == [
        ["2024-01-01", 1, 0]
    ]
    top = body["perspectives"][0]
    assert (top["conclusions"], top["derived"]) == (5, 3)
    assert top["newest_at"] == plain["perspectives"][0]["newest_at"]


async def test_headers_say_what_the_graph_holds(
    client: TestClient, db_session: AsyncSession, sample_data: tuple[Workspace, Peer]
):
    workspace, alice = sample_data
    await _seed(db_session, workspace, alice)
    url = f"/v3/workspaces/{workspace.name}/graph"

    def at(minutes: int) -> str:
        return (T0 + datetime.timedelta(minutes=minutes)).isoformat()

    # the scope's copy, at minute 6, is left out
    whole = client.get(url)
    assert whole.headers["graph-conclusions"] == "5"
    assert whole.headers["graph-created-first"] == at(0)
    assert whole.headers["graph-created-last"] == at(5)

    cut = client.get(url, params={"newest": 2})
    assert cut.headers["graph-conclusions"] == "2"
    assert cut.headers["graph-created-first"] == at(4)

    unchanged = client.get(url, headers={"If-None-Match": whole.headers["etag"]})
    assert unchanged.status_code == 304
    assert unchanged.headers["graph-conclusions"] == "5"

    empty = client.get(url, params={"created_after": at(60)})
    assert empty.status_code == 200
    assert empty.headers["graph-conclusions"] == "0"
    assert "graph-created-first" not in empty.headers


async def test_a_request_past_the_waiting_bound_is_429(
    client: TestClient,
    db_session: AsyncSession,
    sample_data: tuple[Workspace, Peer],
    monkeypatch: pytest.MonkeyPatch,
):
    workspace, alice = sample_data
    await _seed(db_session, workspace, alice)
    url = f"/v3/workspaces/{workspace.name}/graph"
    busy, built = MagicMock(), MagicMock()
    monkeypatch.setattr(prometheus_metrics, "record_graph_busy", busy)
    monkeypatch.setattr(prometheus_metrics, "record_graph_built", built)

    # a slot another request holds, with two more waiting for it
    slot = graph_router.BuildSlot()
    slot._slot = asyncio.Semaphore(0)  # pyright: ignore[reportPrivateUsage]
    slot.waiting = 2
    monkeypatch.setattr(graph_router, "_build_slot", slot)
    monkeypatch.setattr(settings.GRAPH, "MAX_WAITING", 2)

    response = client.get(url)
    assert response.status_code == 429
    # the build under way and the two waiting, at two seconds each
    assert response.headers["retry-after"] == "6"
    assert "Try again in 6 seconds" in response.json()["detail"]
    busy.assert_called_once_with()
    built.assert_not_called()

    # the cheap refusals still come first, and are not counted as busy
    assert client.get(url, params={"observer": "no-such-peer"}).status_code == 404
    monkeypatch.setattr(settings.GRAPH, "MAX_CONCLUSIONS", 4)
    assert client.get(url).status_code == 422
    busy.assert_called_once_with()


async def test_a_free_slot_serves_the_graph_whatever_the_waiting_bound(
    client: TestClient,
    db_session: AsyncSession,
    sample_data: tuple[Workspace, Peer],
    monkeypatch: pytest.MonkeyPatch,
):
    workspace, alice = sample_data
    await _seed(db_session, workspace, alice)
    monkeypatch.setattr(graph_router, "_build_slot", graph_router.BuildSlot())
    monkeypatch.setattr(settings.GRAPH, "MAX_WAITING", 0)

    url = f"/v3/workspaces/{workspace.name}/graph"
    assert client.get(url).status_code == 200
    assert client.get(url).status_code == 200


def test_a_missing_session_is_404(
    client: TestClient, sample_data: tuple[Workspace, Peer]
):
    workspace, _ = sample_data
    response = client.get(
        f"/v3/workspaces/{workspace.name}/graph", params={"session": "no-such-session"}
    )
    assert response.status_code == 404
    assert "no-such-session" in response.json()["detail"]


def _call(client: TestClient, route: str, workspace: str, **params: str):
    base = f"/v3/workspaces/{workspace}/graph"
    if route == "graph":
        return client.get(base, params=params)
    if route == "overview":
        return client.get(f"{base}/overview")
    return client.post(f"{base}/text", json={"ids": [MISSING_ID]})


ROUTES = ["graph", "overview", "text"]


@pytest.mark.parametrize("route", ROUTES)
def test_a_missing_workspace_is_404(client: TestClient, route: str):
    assert _call(client, route, "no-such-workspace").status_code == 404


@pytest.mark.parametrize("position", ["observer", "observed"])
def test_a_missing_peer_is_404(
    client: TestClient, sample_data: tuple[Workspace, Peer], position: str
):
    workspace, _ = sample_data
    response = _call(client, "graph", workspace.name, **{position: "no-such-peer"})
    assert response.status_code == 404
    assert "no-such-peer" in response.json()["detail"]


@pytest.mark.parametrize("route", ROUTES)
async def test_a_workspace_key_reads_every_route(
    client: TestClient,
    db_session: AsyncSession,
    sample_data: tuple[Workspace, Peer],
    monkeypatch: pytest.MonkeyPatch,
    route: str,
):
    workspace, alice = sample_data
    await _seed(db_session, workspace, alice)
    _use_key(client, monkeypatch, JWTParams(w=workspace.name))

    assert _call(client, route, workspace.name).status_code == 200


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("scope", ["peer", "other workspace"])
def test_keys_below_the_workspace_are_refused(
    client: TestClient,
    sample_data: tuple[Workspace, Peer],
    monkeypatch: pytest.MonkeyPatch,
    scope: str,
    route: str,
):
    workspace, alice = sample_data
    params = (
        JWTParams(w=workspace.name, p=alice.name)
        if scope == "peer"
        else JWTParams(w="another-workspace")
    )
    _use_key(client, monkeypatch, params)

    assert _call(client, route, workspace.name).status_code == 401
