"""Which sessions a dream's message search reads.

A scheduled dream takes its observed peer's newest session only for
configuration, and searches messages across every session the observer is in.
A dream requested for one session stays in it.
"""

from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from src.config import settings
from src.dreamer import orchestrator
from src.dreamer.specialists import SPECIALISTS, DeductionSpecialist, SpecialistResult
from src.llm import HonchoLLMCallResponse
from src.models import Peer, Workspace
from src.schemas import DreamType
from src.utils.queue_payload import DreamPayload, create_dream_payload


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
    monkeypatch: pytest.MonkeyPatch,
    session_scoped: bool,
):
    workspace, peer = sample_data
    monkeypatch.setattr(settings.DREAM.SURPRISAL, "ENABLED", False)
    monkeypatch.setattr(settings.DREAM, "HISTORY_ENABLED", False)
    seen: list[bool] = []

    async def run(**kwargs: Any) -> SpecialistResult:
        seen.append(kwargs["pin_message_search"])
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

    stub = type("Stub", (), {"run": staticmethod(run)})()
    with patch.dict(SPECIALISTS, {"deduction": stub, "induction": stub}):
        await orchestrator.run_dream(
            workspace.name, peer.name, peer.name, session_scoped=session_scoped
        )

    assert seen == [session_scoped, session_scoped]


async def test_the_specialist_hands_the_pin_to_its_tools():
    llm_call = AsyncMock(
        return_value=HonchoLLMCallResponse(
            content="DONE", input_tokens=1, output_tokens=1, finish_reasons=["stop"]
        )
    )
    make_executor = AsyncMock(return_value=AsyncMock())
    with (
        patch("src.dreamer.specialists.tracked_db") as tracked_db,
        patch("src.dreamer.specialists.crud.get_peer", new=AsyncMock()),
        patch("src.dreamer.specialists.crud.get_peer_card", new=AsyncMock()),
        patch("src.dreamer.specialists.crud.get_session", new=AsyncMock()),
        patch("src.dreamer.specialists.create_tool_executor", new=make_executor),
        patch("src.dreamer.specialists.honcho_llm_call", new=llm_call),
    ):
        tracked_db.return_value.__aenter__.return_value = AsyncMock()
        await DeductionSpecialist().run(
            workspace_name="w",
            observer="alice",
            observed="alice",
            session_name="chat-1",
            pin_message_search=False,
        )
        await DeductionSpecialist().run(
            workspace_name="w",
            observer="alice",
            observed="alice",
            session_name="chat-1",
        )

    unpinned, default = make_executor.call_args_list
    # The session still reaches the tools, which stamp it on what they create.
    assert unpinned.kwargs["session_name"] == default.kwargs["session_name"] == "chat-1"
    assert unpinned.kwargs["pin_message_search"] is False
    assert default.kwargs["pin_message_search"] is True
