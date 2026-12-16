"""Which sessions a dream's message search reads.

A scheduled dream takes its observed peer's newest session only for
configuration, and searches messages across the sessions its explicit
conclusions came from that still allow dreaming and reasoning. So does a dream
requested with no session. A dream requested for one session stays in it.
"""

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from nanoid import generate as generate_nanoid
from sqlalchemy.ext.asyncio import AsyncSession

from src import crud, models
from src.config import settings
from src.dreamer import orchestrator
from src.dreamer.specialists import SPECIALISTS, SpecialistResult
from src.models import Peer, Workspace
from src.schemas import DreamType
from src.utils.agent_tools import (
    ToolContext,
    _message_allowlist,  # pyright: ignore[reportPrivateUsage]
    _message_observer,  # pyright: ignore[reportPrivateUsage]
)
from src.utils.queue_payload import DreamPayload, create_dream_payload
from src.utils.scopes import scope_peer_name


@pytest.fixture(autouse=True)
def _no_metrics(  # pyright: ignore[reportUnusedFunction]
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(settings.METRICS, "ENABLED", False)


def test_a_payload_queued_before_the_flag_stays_in_its_session():
    payload = DreamPayload.model_validate(
        {
            "task_type": "dream",
            "dream_type": "omni",
            "observer": "alice",
            "observed": "alice",
            "session_name": "chat-1",
        }
    )

    assert payload.session_scoped is True


def test_a_scoped_payload_has_no_new_key_for_an_older_worker():
    """`extra="forbid"` makes a worker without the field reject the key."""
    scoped = create_dream_payload(
        DreamType.OMNI, observer="alice", observed="alice", session_name="chat-1"
    )
    unscoped = create_dream_payload(
        DreamType.OMNI,
        observer="alice",
        observed="alice",
        session_name="chat-1",
        session_scoped=False,
    )

    assert "session_scoped" not in scoped
    assert unscoped["session_scoped"] is False


@pytest.mark.parametrize("session_scoped", [True, False])
def test_the_payload_carries_the_session_scope(session_scoped: bool):
    payload = DreamPayload.model_validate(
        create_dream_payload(
            DreamType.OMNI,
            observer="alice",
            observed="alice",
            session_name="chat-1",
            session_scoped=session_scoped,
        )
    )

    assert (payload.session_name, payload.session_scoped) == ("chat-1", session_scoped)


@pytest.mark.parametrize("session_scoped", [True, False])
async def test_process_dream_hands_the_session_scope_to_run_dream(
    session_scoped: bool,
):
    run_dream = AsyncMock(return_value=None)
    payload = DreamPayload(
        dream_type=DreamType.OMNI,
        observer="alice",
        observed="alice",
        session_name="chat-1",
        session_scoped=session_scoped,
    )

    with patch("src.dreamer.orchestrator.run_dream", new=run_dream):
        await orchestrator.process_dream(payload, "w")

    assert run_dream.await_args is not None
    assert run_dream.await_args.kwargs["session_name"] == "chat-1"
    assert run_dream.await_args.kwargs["session_scoped"] is session_scoped


@pytest.mark.parametrize("session_scoped", [True, False])
async def test_run_dream_pins_both_specialists_only_when_session_scoped(
    sample_data: tuple[Workspace, Peer],
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    session_scoped: bool,
):
    workspace, peer = sample_data
    monkeypatch.setattr(settings.DREAM.SURPRISAL, "ENABLED", False)
    monkeypatch.setattr(settings.DREAM, "HISTORY_ENABLED", False)
    allowlists: list[list[str] | None] = []
    session = models.Session(name=str(generate_nanoid()), workspace_name=workspace.name)
    db_session.add(session)
    await db_session.commit()

    stub = _stub_specialists(allowlists)
    with patch.dict(SPECIALISTS, {"deduction": stub, "induction": stub}):
        await orchestrator.run_dream(
            workspace.name,
            peer.name,
            peer.name,
            session.name,
            session_scoped=session_scoped,
        )

    # No sessions to read from here, so an unpinned dream gets an empty list
    # (nothing readable) and a pinned one gets no list.
    assert allowlists == [None if session_scoped else []] * 2


async def test_an_unpinned_dream_reads_only_sessions_that_allow_dreaming_and_reasoning():
    # The sessions the collection's explicit conclusions came from.
    sessions = [
        models.Session(name=name, configuration=configuration)
        for name, configuration in (
            ("config", {"dream": {"enabled": True}}),
            ("plain", {}),
            ("no-dream", {"dream": {"enabled": False}}),
            ("no-reasoning", {"reasoning": {"enabled": False}}),
            # The configuration session was checked by the dream itself.
            ("config-no-reasoning", {"reasoning": {"enabled": False}}),
        )
    ]
    with patch(
        "src.dreamer.orchestrator.crud.get_explicit_sessions",
        new=AsyncMock(return_value=sessions),
    ) as recent:
        allowed = await orchestrator._dream_readable_sessions(  # pyright: ignore[reportPrivateUsage]
            AsyncMock(),
            workspace_name="w",
            observer="alice",
            observed="bob",
            workspace=None,
            configured_session="config-no-reasoning",
        )

    assert allowed == ["config", "plain", "config-no-reasoning"]
    assert recent.await_args is not None
    assert recent.await_args.kwargs == {"observer": "alice", "observed": "bob"}


def test_the_message_allowlist_narrows_the_session_allowlist():
    ctx = ToolContext(
        workspace_name="w",
        observer="alice",
        observed="alice",
        session_name="chat-1",
        current_messages=None,
        include_observation_ids=False,
        db_lock=asyncio.Lock(),
    )
    assert _message_allowlist(ctx) is None
    ctx.message_session_allowlist = ["a", "b"]
    assert _message_allowlist(ctx) == ["a", "b"]
    ctx.session_allowlist = ["b", "c"]
    assert _message_allowlist(ctx) == ["b"]
    ctx.message_session_allowlist = None
    assert _message_allowlist(ctx) == ["b", "c"]


def test_a_message_allowlist_replaces_the_observers_memberships():
    """The allowlist names sessions the observer may not have joined."""
    ctx = ToolContext(
        workspace_name="w",
        observer="alice",
        observed="alice",
        session_name="chat-1",
        current_messages=None,
        include_observation_ids=False,
        db_lock=asyncio.Lock(),
    )
    assert _message_observer(ctx) == "alice"
    ctx.message_session_allowlist = ["chat-1"]
    assert _message_observer(ctx) is None


def test_a_scope_peer_keeps_its_membership_check():
    ctx = ToolContext(
        workspace_name="w",
        observer=scope_peer_name("team"),
        observed="alice",
        session_name=None,
        current_messages=None,
        include_observation_ids=False,
        db_lock=asyncio.Lock(),
        message_session_allowlist=["chat-1"],
    )
    assert _message_observer(ctx) == ctx.observer


async def test_the_readable_sessions_are_those_its_explicit_conclusions_came_from(
    db_session: AsyncSession,
    sample_data: tuple[Workspace, Peer],
):
    workspace, alice = sample_data
    bob = models.Peer(name=str(generate_nanoid()), workspace_name=workspace.name)
    db_session.add(bob)
    await db_session.flush()
    names = ["older", "newer", "derived-only", "other-pair"]
    for name in names:
        db_session.add(models.Session(name=name, workspace_name=workspace.name))
    db_session.add_all(
        [
            models.Collection(workspace_name=workspace.name, observer=a, observed=b)
            for a, b in ((alice.name, alice.name), (alice.name, bob.name))
        ]
    )
    await db_session.flush()

    def doc(session: str, level: str, observed: str, at: datetime) -> models.Document:
        return models.Document(
            content=f"{level} in {session}",
            level=level,
            workspace_name=workspace.name,
            observer=alice.name,
            observed=observed,
            session_name=session,
            created_at=at,
        )

    t0 = datetime.now(UTC)
    db_session.add_all(
        [
            doc("older", "explicit", alice.name, t0),
            doc("newer", "explicit", alice.name, t0 + timedelta(minutes=2)),
            doc("older", "explicit", alice.name, t0 + timedelta(minutes=1)),
            # A dream's own conclusions don't make a session readable.
            doc("derived-only", "deductive", alice.name, t0 + timedelta(minutes=3)),
            # Another pair's conclusions don't either.
            doc("other-pair", "explicit", bob.name, t0 + timedelta(minutes=4)),
        ]
    )
    await db_session.commit()

    sessions = await crud.get_explicit_sessions(
        db_session, workspace.name, observer=alice.name, observed=alice.name
    )

    assert [session.name for session in sessions] == ["newer", "older"]


def _stub_specialists(allowlists: list[list[str] | None]) -> Any:
    async def run(**kwargs: Any) -> SpecialistResult:
        allowlists.append(kwargs["message_session_allowlist"])
        return SpecialistResult(
            run_id="r",
            specialist_type="x",
            iterations=1,
            tool_calls_count=0,
            input_tokens=1,
            output_tokens=1,
            duration_ms=1.0,
            success=True,
            content="done",
        )

    return type("Stub", (), {"run": staticmethod(run)})()


async def test_a_dream_with_no_session_checks_each_sessions_opt_outs(
    sample_data: tuple[Workspace, Peer],
    monkeypatch: pytest.MonkeyPatch,
):
    """Requested without a session (the API, scope maintenance), a dream has no
    session to stay in: it reads like a scheduled dream, each session's opt-outs
    checked, never every session the observer is in."""
    workspace, peer = sample_data
    monkeypatch.setattr(settings.DREAM.SURPRISAL, "ENABLED", False)
    monkeypatch.setattr(settings.DREAM, "HISTORY_ENABLED", False)
    allowlists: list[list[str] | None] = []

    stub = _stub_specialists(allowlists)
    with patch.dict(SPECIALISTS, {"deduction": stub, "induction": stub}):
        await orchestrator.run_dream(
            workspace.name, peer.name, peer.name, None, session_scoped=True
        )

    # No sessions to read from here: an allowlist, empty, rather than none.
    assert allowlists == [[], []]


async def test_a_dream_turned_off_reads_no_sessions(
    sample_data: tuple[Workspace, Peer],
    db_session: AsyncSession,
):
    workspace, peer = sample_data
    workspace.configuration = {"dream": {"enabled": False}}
    await db_session.commit()
    readable = AsyncMock(return_value=[])

    with patch("src.dreamer.orchestrator._dream_readable_sessions", new=readable):
        result = await orchestrator.run_dream(
            workspace.name, peer.name, peer.name, session_scoped=False
        )

    assert result is None
    readable.assert_not_awaited()
