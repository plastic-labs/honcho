import pytest
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.utils.work_unit import construct_work_unit_key


@pytest.mark.asyncio
class TestDeriverStatusEndpoint:
    """Test suite for the /queue/status endpoint"""

    async def test_get_deriver_status_peer_only(
        self,
        client: TestClient,
        sample_data: tuple[models.Workspace, models.Peer],
    ):
        """Test getting deriver status filtered by peer only"""
        workspace, peer = sample_data
        response = client.get(
            f"/v3/workspaces/{workspace.name}/queue/status",
            params={"observer_id": peer.name},
        )
        assert response.status_code == 200
        assert response.json()["total_work_units"] == 0

    async def test_get_deriver_status_session_only(
        self,
        client: TestClient,
        db_session: AsyncSession,
        sample_data: tuple[models.Workspace, models.Peer],
    ):
        """Test getting deriver status filtered by session only"""
        workspace, _peer = sample_data
        session = models.Session(workspace_name=workspace.name, name="test_session")
        db_session.add(session)
        await db_session.commit()
        response = client.get(
            f"/v3/workspaces/{workspace.name}/queue/status",
            params={"session_id": session.name},
        )
        assert response.status_code == 200
        assert response.json()["total_work_units"] == 0

    async def test_get_deriver_status_peer_and_session(
        self,
        client: TestClient,
        db_session: AsyncSession,
        sample_data: tuple[models.Workspace, models.Peer],
    ):
        """Test getting deriver status filtered by both peer and session"""
        workspace, peer = sample_data
        session = models.Session(workspace_name=workspace.name, name="test_session")
        db_session.add(session)
        await db_session.commit()
        response = client.get(
            f"/v3/workspaces/{workspace.name}/queue/status",
            params={"observer_id": peer.name, "session_id": session.name},
        )
        assert response.status_code == 200
        assert response.json()["total_work_units"] == 0

    async def test_get_deriver_status_with_include_sender_true(
        self,
        client: TestClient,
        sample_data: tuple[models.Workspace, models.Peer],
    ):
        """Test getting deriver status with include_sender=True"""
        workspace, peer = sample_data
        response = client.get(
            f"/v3/workspaces/{workspace.name}/queue/status",
            params={"observer_id": peer.name, "sender_id": peer.name},
        )
        assert response.status_code == 200
        assert response.json()["total_work_units"] == 0

    async def test_get_deriver_status_no_parameters(
        self, client: TestClient, sample_data: tuple[models.Workspace, models.Peer]
    ):
        """Test getting deriver status without required parameters returns 200"""
        workspace, _ = sample_data
        response = client.get(f"/v3/workspaces/{workspace.name}/queue/status")
        assert response.status_code == 200

    async def test_get_deriver_status_nonexistent_peer(
        self, client: TestClient, sample_data: tuple[models.Workspace, models.Peer]
    ):
        """Test getting deriver status for nonexistent peer returns empty result"""
        workspace, _ = sample_data
        response = client.get(
            f"/v3/workspaces/{workspace.name}/queue/status",
            params={"observer_id": "nonexistent"},
        )
        assert response.status_code == 200
        assert response.json()["total_work_units"] == 0
        assert response.json()["completed_work_units"] == 0
        assert response.json()["in_progress_work_units"] == 0
        assert response.json()["pending_work_units"] == 0

    async def test_get_deriver_status_nonexistent_session(
        self, client: TestClient, sample_data: tuple[models.Workspace, models.Peer]
    ):
        """Test getting deriver status for nonexistent session returns empty result"""
        workspace, _ = sample_data
        response = client.get(
            f"/v3/workspaces/{workspace.name}/queue/status",
            params={"session_id": "nonexistent"},
        )
        assert response.status_code == 200
        assert response.json()["total_work_units"] == 0
        assert response.json()["completed_work_units"] == 0
        assert response.json()["in_progress_work_units"] == 0
        assert response.json()["pending_work_units"] == 0

    async def test_get_deriver_status_nonexistent_workspace(self, client: TestClient):
        """Test getting deriver status for nonexistent workspace returns empty result"""
        response = client.get("/v3/workspaces/nonexistent/queue/status")
        assert response.status_code == 200
        assert response.json()["total_work_units"] == 0

    async def test_get_deriver_status_with_queue_items(
        self,
        client: TestClient,
        db_session: AsyncSession,
        sample_data: tuple[models.Workspace, models.Peer],
    ):
        """Test getting deriver status when there are actual queue items"""
        workspace, peer = sample_data
        session = models.Session(workspace_name=workspace.name, name="test_session")
        db_session.add(session)
        await db_session.commit()
        await db_session.refresh(session)
        # Add queue items
        queue_items: list[models.QueueItem] = []
        for _ in range(5):
            payload = {
                "observed": peer.name,
                "observer": peer.name,
                "task_type": "representation",
                "workspace_name": workspace.name,
                "session_name": session.name,
            }
            queue_item = models.QueueItem(
                session_id=session.id,
                task_type="representation",
                work_unit_key=construct_work_unit_key(workspace.name, payload),
                payload=payload,
                processed=False,
                workspace_name=workspace.name,
            )
            queue_items.append(queue_item)
        db_session.add_all(queue_items)
        await db_session.commit()
        # Test without parameters
        response = client.get(f"/v3/workspaces/{workspace.name}/queue/status")
        assert response.status_code == 200
        assert response.json()["total_work_units"] == 5
        assert response.json()["pending_work_units"] == 5
        # Test with observer_id
        response = client.get(
            f"/v3/workspaces/{workspace.name}/queue/status",
            params={"observer_id": peer.name},
        )
        assert response.status_code == 200
        assert response.json()["total_work_units"] == 5
        assert response.json()["pending_work_units"] == 5
        # Test with sender_id (new capability)
        response = client.get(
            f"/v3/workspaces/{workspace.name}/queue/status",
            params={"sender_id": peer.name},
        )
        assert response.status_code == 200
        assert response.json()["total_work_units"] == 5
        assert response.json()["pending_work_units"] == 5
        # Test with both (OR filter)
        response = client.get(
            f"/v3/workspaces/{workspace.name}/queue/status",
            params={"observer_id": peer.name, "sender_id": peer.name},
        )
        assert response.status_code == 200
        assert response.json()["total_work_units"] == 5
        assert response.json()["pending_work_units"] == 5
        # Test with different observer and sender (should be ok)
        response = client.get(
            f"/v3/workspaces/{workspace.name}/queue/status",
            params={"observer_id": peer.name, "sender_id": "different"},
        )
        assert response.status_code == 200

    async def test_errored_items_count_as_failed_not_completed(
        self,
        client: TestClient,
        db_session: AsyncSession,
        sample_data: tuple[models.Workspace, models.Peer],
    ):
        """An item marked errored is processed too; status counts it as failed."""
        workspace, peer = sample_data
        session = models.Session(workspace_name=workspace.name, name="failing")
        db_session.add(session)
        await db_session.commit()
        await db_session.refresh(session)
        payload = {
            "observed": peer.name,
            "observer": peer.name,
            "task_type": "representation",
            "workspace_name": workspace.name,
            "session_name": session.name,
        }
        states = [(True, None), (True, "boom"), (True, "boom"), (False, None)]
        db_session.add_all(
            models.QueueItem(
                session_id=session.id,
                task_type="representation",
                work_unit_key=construct_work_unit_key(workspace.name, payload),
                payload=payload,
                processed=processed,
                error=error,
                workspace_name=workspace.name,
            )
            for processed, error in states
        )
        await db_session.commit()

        expected = {
            "total_work_units": 4,
            "completed_work_units": 1,
            "failed_work_units": 2,
            "in_progress_work_units": 0,
            "pending_work_units": 1,
        }
        body = client.get(f"/v3/workspaces/{workspace.name}/queue/status").json()
        assert {key: body[key] for key in expected} == expected
        by_session = body["sessions"][session.id]
        assert {key: by_session[key] for key in expected} == expected

        body = client.get(
            f"/v3/workspaces/{workspace.name}/queue/status",
            params={"session_id": session.name},
        ).json()
        assert {key: body[key] for key in expected} == expected

    async def test_get_deriver_status_with_sessions_breakdown(
        self,
        client: TestClient,
        db_session: AsyncSession,
        sample_data: tuple[models.Workspace, models.Peer],
    ):
        """Test getting deriver status shows sessions breakdown when appropriate"""
        workspace, peer = sample_data
        # Create multiple sessions
        sessions = [
            models.Session(workspace_name=workspace.name, name=f"session_{i}")
            for i in range(3)
        ]
        db_session.add_all(sessions)
        await db_session.commit()
        for s in sessions:
            await db_session.refresh(s)
        # Add queue items to different sessions
        for i, session in enumerate(sessions):
            queue_items: list[models.QueueItem] = []
            for _ in range(i + 1):  # 1,2,3 items respectively
                payload = {
                    "observed": peer.name,
                    "observer": peer.name,
                    "task_type": "representation",
                    "workspace_name": workspace.name,
                    "session_name": session.name,
                }
                queue_item = models.QueueItem(
                    session_id=session.id,
                    task_type="representation",
                    work_unit_key=construct_work_unit_key(workspace.name, payload),
                    payload=payload,
                    processed=False,
                    workspace_name=workspace.name,
                )
                queue_items.append(queue_item)
            db_session.add_all(queue_items)
        await db_session.commit()
        response = client.get(
            f"/v3/workspaces/{workspace.name}/queue/status",
            params={"observer_id": peer.name},
        )
        assert response.status_code == 200
        json_response = response.json()
        assert json_response["total_work_units"] == 6
        assert json_response["pending_work_units"] == 6
        assert "sessions" in json_response
        assert len(json_response["sessions"]) == 3
        # Check per-session counts (session names are not returned, but we can check totals)
        session_totals = sorted(
            [s["total_work_units"] for s in json_response["sessions"].values()]
        )
        assert session_totals == [1, 2, 3]

    async def test_get_queue_status_excludes_internal_task_types(
        self,
        client: TestClient,
        db_session: AsyncSession,
        sample_data: tuple[models.Workspace, models.Peer],
    ):
        """Test that internal task types (reconciler, webhook, deletion) are excluded from counts"""
        workspace, peer = sample_data
        session = models.Session(workspace_name=workspace.name, name="test_session")
        db_session.add(session)
        await db_session.commit()
        await db_session.refresh(session)

        # Add one representation item (should be counted)
        rep_payload = {
            "observed": peer.name,
            "observer": peer.name,
            "task_type": "representation",
            "workspace_name": workspace.name,
            "session_name": session.name,
        }
        db_session.add(
            models.QueueItem(
                session_id=session.id,
                task_type="representation",
                work_unit_key=construct_work_unit_key(workspace.name, rep_payload),
                payload=rep_payload,
                processed=False,
                workspace_name=workspace.name,
            )
        )

        # Add internal task types (should NOT be counted). The reconciler is
        # the tenant-less lane and carries no workspace (the queue CHECK
        # enforces it); the other internal types belong to a workspace.
        for task_type in ("reconciler", "webhook", "deletion"):
            internal_payload = {
                "task_type": task_type,
                "workspace_name": workspace.name,
            }
            db_session.add(
                models.QueueItem(
                    session_id=None,
                    task_type=task_type,
                    work_unit_key=f"{task_type}:{workspace.name}:internal",
                    payload=internal_payload,
                    processed=False,
                    workspace_name=(
                        None if task_type == "reconciler" else workspace.name
                    ),
                )
            )

        await db_session.commit()

        response = client.get(f"/v3/workspaces/{workspace.name}/queue/status")
        assert response.status_code == 200
        json_response = response.json()
        # Only the representation item should appear
        assert json_response["total_work_units"] == 1
        assert json_response["pending_work_units"] == 1

    async def test_get_deriver_status_empty_parameters(
        self, client: TestClient, sample_data: tuple[models.Workspace, models.Peer]
    ):
        """Test various edge cases with empty or invalid parameters"""
        workspace, _ = sample_data
        response = client.get(
            f"/v3/workspaces/{workspace.name}/queue/status",
            params={
                "observer_id": "",
                "session_id": "",
            },
        )
        assert response.status_code == 200
        assert response.json()["total_work_units"] == 0

    async def test_get_deriver_status_response_consistency(
        self,
        client: TestClient,
        db_session: AsyncSession,
        sample_data: tuple[models.Workspace, models.Peer],
    ):
        """Test that response structure is consistent across different parameter combinations"""
        workspace, peer = sample_data
        # Add some queue items
        session = models.Session(workspace_name=workspace.name, name="test")
        db_session.add(session)
        await db_session.commit()
        await db_session.refresh(session)
        payload = {
            "observed": peer.name,
            "observer": peer.name,
            "task_type": "representation",
            "workspace_name": workspace.name,
            "session_name": session.name,
        }
        queue_item = models.QueueItem(
            session_id=session.id,
            task_type="representation",
            work_unit_key=construct_work_unit_key(workspace.name, payload),
            payload=payload,
            processed=False,
            workspace_name=workspace.name,
        )
        db_session.add(queue_item)
        await db_session.commit()
        # Get status multiple times
        responses = []
        for _ in range(3):
            response = client.get(
                f"/v3/workspaces/{workspace.name}/queue/status",
                params={"observer_id": peer.name},
            )
            assert response.status_code == 200
            responses.append(response.json())  # pyright: ignore
        # Check consistency
        assert all(r == responses[0] for r in responses)  # pyright: ignore

    async def test_get_queue_status_mixed_backlog_counts(
        self,
        client: TestClient,
        db_session: AsyncSession,
        sample_data: tuple[models.Workspace, models.Peer],
    ):
        """Completed, in-progress and pending items across sessions, plus a session-less dream."""
        workspace, _peer = sample_data
        s1 = models.Session(workspace_name=workspace.name, name="mixed_1")
        s2 = models.Session(workspace_name=workspace.name, name="mixed_2")
        db_session.add_all([s1, s2])
        await db_session.commit()

        def item(
            key: str, session_id: str | None, task_type: str, processed: bool
        ) -> models.QueueItem:
            return models.QueueItem(
                session_id=session_id,
                task_type=task_type,
                work_unit_key=f"{task_type}:{workspace.name}:{key}",
                payload={},
                processed=processed,
                workspace_name=workspace.name,
            )

        db_session.add_all(
            [
                item("s1-done-a", s1.id, "representation", True),
                item("s1-done-b", s1.id, "summary", True),
                item("s1-running", s1.id, "representation", False),
                item("s1-wait-a", s1.id, "representation", False),
                item("s1-wait-b", s1.id, "representation", False),
                item("s1-wait-c", s1.id, "summary", False),
                item("s2-done", s2.id, "representation", True),
                item("s2-wait-a", s2.id, "representation", False),
                item("s2-wait-b", s2.id, "summary", False),
                item("dream", None, "dream", False),
                item("internal", None, "deletion", False),
            ]
        )
        db_session.add(
            models.ActiveQueueSession(
                work_unit_key=f"representation:{workspace.name}:s1-running"
            )
        )
        await db_session.commit()

        response = client.get(f"/v3/workspaces/{workspace.name}/queue/status")
        assert response.status_code == 200
        assert response.json() == {
            "total_work_units": 10,
            "completed_work_units": 3,
            "failed_work_units": 0,
            "in_progress_work_units": 1,
            "pending_work_units": 6,
            "sessions": {
                s1.id: {
                    "session_id": s1.id,
                    "total_work_units": 6,
                    "completed_work_units": 2,
                    "failed_work_units": 0,
                    "in_progress_work_units": 1,
                    "pending_work_units": 3,
                },
                s2.id: {
                    "session_id": s2.id,
                    "total_work_units": 3,
                    "completed_work_units": 1,
                    "failed_work_units": 0,
                    "in_progress_work_units": 0,
                    "pending_work_units": 2,
                },
            },
        }

        response = client.get(
            f"/v3/workspaces/{workspace.name}/queue/status",
            params={"session_id": s1.name},
        )
        assert response.status_code == 200
        assert response.json() == {
            "total_work_units": 6,
            "completed_work_units": 2,
            "failed_work_units": 0,
            "in_progress_work_units": 1,
            "pending_work_units": 3,
            "sessions": None,
        }


@pytest.mark.asyncio
async def test_queue_status_counts_only_the_bound_tenant(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """queue has no RLS and workspace_name is unique only per tenant, so the status
    of one tenant's "default" workspace must not count another tenant's."""
    from nanoid import generate as generate_nanoid
    from sqlalchemy.dialects.postgresql import insert as pg_insert

    from src import crud
    from src.config import settings
    from src.db import tenant_context

    workspace_name = str(generate_nanoid())
    for tenant_id in ("tenant-a", "tenant-b"):
        await db_session.execute(
            pg_insert(models.Tenant)
            .values(tenant_id=tenant_id)
            .on_conflict_do_nothing()
        )
        db_session.add(
            models.QueueItem(
                tenant_id=tenant_id,
                workspace_name=workspace_name,
                session_id=f"{tenant_id}-session",
                work_unit_key=f"{tenant_id}:representation:{workspace_name}:a:a",
                task_type="representation",
                payload={},
            )
        )
    await db_session.commit()

    monkeypatch.setattr(settings, "MULTI_TENANT", True)
    token = tenant_context.set("tenant-a")
    try:
        status = await crud.get_queue_status(db_session, workspace_name)
    finally:
        tenant_context.reset(token)

    assert status.total_work_units == 1
    assert set(status.sessions or {}) == {"tenant-a-session"}
