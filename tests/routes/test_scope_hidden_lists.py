"""Scope peers are hidden from the conclusions and dreams lists by default.

A scope is a facade over a peer with the reserved `scope.` prefix and the
`{"kind": "scope"}` flag. The peer list already leaves those peers out; these
lists leave out rows whose *observer* is one, which covers both the copies a
scope backfill keeps and what dreams write under a scope. `include_scopes` opts
back in, as on the session list and the graph overview.
"""

import pytest
from fastapi.testclient import TestClient
from nanoid import generate as generate_nanoid
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src import crud, models
from src.models import Peer, Workspace
from src.utils.scopes import SCOPE_KIND, scope_peer_name


async def _peer(
    db_session: AsyncSession, workspace_name: str, name: str, *, scope: bool = False
) -> str:
    db_session.add(
        models.Peer(
            name=name,
            workspace_name=workspace_name,
            internal_metadata={"kind": SCOPE_KIND} if scope else {},
        )
    )
    await db_session.flush()
    return name


async def _conclusion(
    db_session: AsyncSession,
    workspace_name: str,
    *,
    observer: str,
    observed: str,
    content: str,
    copied_from: str | None = None,
) -> str:
    existing = await db_session.scalar(
        select(models.Collection.id).where(
            models.Collection.workspace_name == workspace_name,
            models.Collection.observer == observer,
            models.Collection.observed == observed,
        )
    )
    if existing is None:
        db_session.add(
            models.Collection(
                workspace_name=workspace_name, observer=observer, observed=observed
            )
        )
    doc = models.Document(
        workspace_name=workspace_name,
        observer=observer,
        observed=observed,
        content=content,
        internal_metadata={"copied_from": copied_from} if copied_from else {},
    )
    db_session.add(doc)
    await db_session.flush()
    return doc.id


@pytest.fixture
async def scoped_workspace(
    db_session: AsyncSession, sample_data: tuple[Workspace, Peer]
) -> tuple[str, str, dict[str, str]]:
    """A workspace with a plain conclusion, two scope ones and a squatter's.

    Returns the workspace name, the scope peer's name and the conclusion ids by
    role.
    """
    workspace, peer = sample_data
    ws = workspace.name
    scope = await _peer(
        db_session, ws, scope_peer_name(str(generate_nanoid())), scope=True
    )
    # Occupies the reserved namespace without the flag (names were only
    # length-checked before d429de0e5338), so it is a regular peer.
    squatter = await _peer(db_session, ws, scope_peer_name(str(generate_nanoid())))
    plain = await _conclusion(
        db_session, ws, observer=peer.name, observed=peer.name, content="plain"
    )
    ids = {
        "plain": plain,
        # The copy a scope backfill keeps of a member session's conclusion.
        "scope_copy": await _conclusion(
            db_session,
            ws,
            observer=scope,
            observed=peer.name,
            content="copy",
            copied_from=plain,
        ),
        # Written under the scope directly, e.g. by a dream: no copy mark.
        "scope_own": await _conclusion(
            db_session, ws, observer=scope, observed=peer.name, content="own"
        ),
        "squatter": await _conclusion(
            db_session, ws, observer=squatter, observed=peer.name, content="squat"
        ),
    }
    await db_session.commit()
    return ws, scope, ids


def _listed(
    client: TestClient,
    ws: str,
    body: dict[str, object] | None,
    *,
    include_scopes: bool | None = None,
) -> set[str]:
    params = {} if include_scopes is None else {"include_scopes": include_scopes}
    response = client.post(
        f"/v3/workspaces/{ws}/conclusions/list", json=body, params=params
    )
    assert response.status_code == 200, response.text
    return {item["id"] for item in response.json()["items"]}


async def test_conclusions_list_leaves_out_scope_observers_by_default(
    client: TestClient, scoped_workspace: tuple[str, str, dict[str, str]]
):
    ws, _, ids = scoped_workspace
    expected = {ids["plain"], ids["squatter"]}
    assert _listed(client, ws, None) == expected
    assert _listed(client, ws, {}) == expected
    assert _listed(client, ws, {"filters": {}}) == expected
    assert _listed(client, ws, {}, include_scopes=False) == expected


async def test_conclusions_list_opts_in_to_scope_observers(
    client: TestClient, scoped_workspace: tuple[str, str, dict[str, str]]
):
    ws, _, ids = scoped_workspace
    assert _listed(client, ws, {}, include_scopes=True) == set(ids.values())
    assert _listed(client, ws, None, include_scopes=True) == set(ids.values())


async def test_conclusions_list_hides_a_scope_named_in_filters(
    client: TestClient,
    scoped_workspace: tuple[str, str, dict[str, str]],
):
    ws, scope, ids = scoped_workspace
    assert _listed(client, ws, {"filters": {"observer": scope}}) == set()
    assert _listed(
        client, ws, {"filters": {"observer": scope}}, include_scopes=True
    ) == {ids["scope_copy"], ids["scope_own"]}


async def test_conclusions_list_cursor_pages_leave_out_scope_observers(
    client: TestClient, scoped_workspace: tuple[str, str, dict[str, str]]
):
    ws, _, ids = scoped_workspace
    response = client.post(
        f"/v3/workspaces/{ws}/conclusions/list?cursor=&size=1", json={}
    )
    assert response.status_code == 200, response.text
    seen: set[str] = {item["id"] for item in response.json()["items"]}
    cursor = response.json().get("next_page")
    while cursor:
        response = client.post(
            f"/v3/workspaces/{ws}/conclusions/list?cursor={cursor}&size=1", json={}
        )
        assert response.status_code == 200, response.text
        seen |= {item["id"] for item in response.json()["items"]}
        cursor = response.json().get("next_page")
    assert seen == {ids["plain"], ids["squatter"]}


async def test_conclusions_list_rejects_a_non_boolean_include_scopes(
    client: TestClient, sample_data: tuple[Workspace, Peer]
):
    workspace, _ = sample_data
    response = client.post(
        f"/v3/workspaces/{workspace.name}/conclusions/list",
        params={"include_scopes": "sometimes"},
        json={},
    )
    assert response.status_code == 422


async def _run(workspace_name: str, *, observer: str, observed: str) -> str:
    target = await crud.open_run(
        run_id=generate_nanoid(),
        workspace_name=workspace_name,
        observer=observer,
        observed=observed,
        dream_type="omni",
        trigger_reason="manual",
    )
    assert target is not None
    return target.run_id


def _runs(
    client: TestClient,
    ws: str,
    body: dict[str, object] | None,
    *,
    include_scopes: bool | None = None,
) -> set[str]:
    params = {} if include_scopes is None else {"include_scopes": include_scopes}
    response = client.post(f"/v3/workspaces/{ws}/dreams/list", json=body, params=params)
    assert response.status_code == 200, response.text
    return {item["id"] for item in response.json()["items"]}


async def test_dreams_list_leaves_out_scope_observers_unless_asked(
    client: TestClient,
    db_session: AsyncSession,
    sample_data: tuple[Workspace, Peer],
):
    workspace, peer = sample_data
    ws = workspace.name
    scope = await _peer(
        db_session, ws, scope_peer_name(str(generate_nanoid())), scope=True
    )
    squatter = await _peer(db_session, ws, scope_peer_name(str(generate_nanoid())))
    await db_session.commit()
    plain = await _run(ws, observer=peer.name, observed=peer.name)
    scoped = await _run(ws, observer=scope, observed=peer.name)
    squatted = await _run(ws, observer=squatter, observed=peer.name)

    assert _runs(client, ws, None) == {plain, squatted}
    assert _runs(client, ws, {"observed_id": peer.name}) == {plain, squatted}
    # Naming the scope doesn't opt in; include_scopes does.
    assert _runs(client, ws, {"observer_id": scope}) == set()
    assert _runs(client, ws, {"observer_id": scope}, include_scopes=True) == {scoped}
    assert _runs(client, ws, None, include_scopes=True) == {plain, scoped, squatted}
