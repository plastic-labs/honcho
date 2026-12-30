from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from src.config import settings
from src.crud.document import DocumentLevelSummary
from src.crud.peer_card import PeerCardState
from src.dreamer.specialists import (
    SEARCH_TOOL_NAMES,
    CardRefreshSpecialist,
    DeductionSpecialist,
    InductionSpecialist,
    _handler_resolver,  # pyright: ignore[reportPrivateUsage]
    dream_budget_line,
    write_window_size,
)
from src.llm import HonchoLLMCallResponse
from src.utils.agent_tools import get_tool_handler
from src.utils.types import ToolResult, iteration_scope, set_current_iteration


@pytest.mark.parametrize(
    ("limit", "window"), [(12, 2), (10, 2), (5, 1), (1, 1), (20, 3)]
)
def test_default_window_is_15_percent_rounded_min_one(limit: int, window: int):
    assert write_window_size(limit) == window


def test_window_override_leaves_a_search_round(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings.DREAM, "WRITE_WINDOW_ITERATIONS", 4)
    assert write_window_size(12) == 4
    assert write_window_size(3) == 2
    assert write_window_size(1) == 1


def test_budget_line_wording():
    line = dream_budget_line(2)
    assert line(7, 12) == (
        "Tool calls used: 7 of 12. Calls 11 and 12 are for writing; "
        + "searches will be refused."
    )
    assert "Searches are now refused" in (line(10, 12) or "")
    assert line(12, 12) is None
    assert dream_budget_line(1)(3, 10) == (
        "Tool calls used: 3 of 10. Call 10 is for writing; searches will be refused."
    )
    assert "Calls 8 to 10 are" in (dream_budget_line(3)(2, 10) or "")


@pytest.mark.parametrize("specialist", [DeductionSpecialist(), InductionSpecialist()])
def test_deduction_and_induction_offer_get_source_messages(specialist: Any):
    assert "get_source_messages" in [t["name"] for t in specialist.get_tools()]
    assert "`get_source_messages`" in specialist.build_system_prompt("alice")


def test_get_source_messages_is_refused_in_the_write_window():
    assert "get_source_messages" in SEARCH_TOOL_NAMES
    refuse = _handler_resolver(11, {})
    # A sync test shares its worker's context: undo the set for the tests after it.
    with iteration_scope():
        set_current_iteration(11)
        refused = refuse("get_source_messages")
    assert refused is not get_tool_handler("get_source_messages")


@pytest.mark.asyncio
async def test_resolver_refuses_searches_only_inside_the_window():
    resolve = _handler_resolver(11, {})

    set_current_iteration(10)
    assert resolve("search_memory") is get_tool_handler("search_memory")

    set_current_iteration(11)
    refuse = resolve("search_memory")
    assert refuse is not None and refuse is not get_tool_handler("search_memory")
    result = await refuse(AsyncMock(), {})
    assert isinstance(result, ToolResult) and result.metadata == {"refused": True}
    # Writes are never refused.
    assert resolve("create_observations_deductive") is get_tool_handler(
        "create_observations_deductive"
    )


async def _run(
    specialist: Any, content: str | None = "DONE"
) -> tuple[Any, dict[str, Any]]:
    llm_call = AsyncMock(
        return_value=HonchoLLMCallResponse(
            content=content, input_tokens=1, output_tokens=1, finish_reasons=["stop"]
        )
    )
    make_executor = AsyncMock(return_value=AsyncMock())
    with (
        patch("src.dreamer.specialists.tracked_db") as tracked_db,
        patch("src.dreamer.specialists.crud.get_peer", new=AsyncMock()),
        patch(
            "src.dreamer.specialists.crud.get_peer_card_state",
            new=AsyncMock(return_value=PeerCardState()),
        ),
        patch(
            "src.dreamer.specialists.crud.summarize_documents_by_level",
            new=AsyncMock(
                return_value=DocumentLevelSummary(
                    counts_by_level={}, earliest=None, latest=None
                )
            ),
        ),
        patch("src.dreamer.specialists.create_tool_executor", new=make_executor),
        patch("src.dreamer.specialists.honcho_llm_call", new=llm_call),
    ):
        tracked_db.return_value.__aenter__.return_value = AsyncMock()
        result = await specialist.run(
            workspace_name="w", observer="alice", observed="alice", session_name=None
        )
    return result, {
        **llm_call.call_args.kwargs,
        "handler_resolver": make_executor.call_args.kwargs["handler_resolver"],
    }


@pytest.fixture(autouse=True)
def _no_metrics(  # pyright: ignore[reportUnusedFunction]
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(settings.METRICS, "ENABLED", False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("specialist", "write_tools"),
    [
        (
            DeductionSpecialist(),
            [
                "create_observations_deductive",
                "delete_observations",
                "edit_peer_card",
                "update_peer_card",
            ],
        ),
        (InductionSpecialist(), ["create_observations_inductive"]),
    ],
)
async def test_budget_wires_the_window(specialist: Any, write_tools: list[str]):
    _, kwargs = await _run(specialist)
    assert kwargs["budget_line"] is not None
    assert [t["name"] for t in kwargs["final_call_tools"]] == write_tools
    assert kwargs["handler_resolver"] is not None
    assert "## BUDGET" in kwargs["messages"][0]["content"]


@pytest.mark.asyncio
async def test_card_refresh_gets_no_budget():
    _, kwargs = await _run(CardRefreshSpecialist())
    assert kwargs["budget_line"] is None
    # Card refresh opts into a write-only final call without the working-memory
    # budget (``final_write_call``), so its final call carries no search tools.
    assert kwargs["final_call_tools"] is not None
    assert not {t["name"] for t in kwargs["final_call_tools"]} & set(SEARCH_TOOL_NAMES)
    assert kwargs["handler_resolver"] is None
    assert "## BUDGET" not in kwargs["messages"][0]["content"]


@pytest.mark.asyncio
async def test_write_only_final_call_reports_empty_content():
    # OpenAI returns content=None when the final call only makes tool calls;
    # run_dream slices the result's content, so it must stay a string.
    result, _ = await _run(DeductionSpecialist(), content=None)
    assert result.success is True
    assert result.content == ""
