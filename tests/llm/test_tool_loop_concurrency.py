"""One response's tool calls run concurrently when every one of them is read-only."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from src.llm.tool_loop import (
    MAX_CONCURRENT_READ_TOOL_CALLS,
    _execute_tool_calls,  # pyright: ignore[reportPrivateUsage]
)
from src.utils.types import (
    get_current_tool_call_seq,
    set_last_tool_error,
    set_last_tool_metadata,
)


class _Executor:
    """A tool executor that records how many calls overlap and what each saw."""

    def __init__(self, read_only_tools: frozenset[str] | None) -> None:
        if read_only_tools is not None:
            self.read_only_tools: frozenset[str] = read_only_tools
        self.in_flight: int = 0
        self.max_in_flight: int = 0
        self.seen_seq: dict[str, int] = {}

    async def __call__(self, name: str, tool_input: dict[str, Any]) -> str:
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            # Read the per-call context after yielding, so another call that
            # shared the context would have overwritten it by now.
            await asyncio.sleep(0.01)
            self.seen_seq[tool_input["key"]] = get_current_tool_call_seq()
            if name == "fails":
                set_last_tool_error(True)
            set_last_tool_metadata({"key": tool_input["key"]})
            return f"{name}:{tool_input['key']}"
        finally:
            self.in_flight -= 1


def _calls(*names: str) -> list[dict[str, Any]]:
    return [
        {"id": f"call-{i}", "name": name, "input": {"key": f"k{i}"}}
        for i, name in enumerate(names)
    ]


@pytest.mark.asyncio
async def test_read_only_calls_overlap_and_keep_their_order_and_context():
    executor = _Executor(frozenset({"search", "grep"}))
    all_tool_calls: list[dict[str, Any]] = []

    results, succeeded = await _execute_tool_calls(
        _calls("search", "grep", "search"), executor, all_tool_calls
    )

    assert executor.max_in_flight == 3
    assert [r.content for r in results] == ["search:k0", "grep:k1", "search:k2"]
    assert [r.tool_call_id for r in results] == ["call-0", "call-1", "call-2"]
    assert executor.seen_seq == {"k0": 0, "k1": 1, "k2": 2}
    assert [c["tool_result_metadata"] for c in all_tool_calls] == [
        {"key": "k0"},
        {"key": "k1"},
        {"key": "k2"},
    ]
    assert succeeded == {"search", "grep"}


@pytest.mark.asyncio
async def test_a_turn_with_a_write_tool_runs_in_order():
    executor = _Executor(frozenset({"search"}))

    results, _ = await _execute_tool_calls(
        _calls("search", "create_observations", "search"), executor, []
    )

    assert executor.max_in_flight == 1
    assert [r.content for r in results] == [
        "search:k0",
        "create_observations:k1",
        "search:k2",
    ]


@pytest.mark.asyncio
async def test_an_executor_without_read_only_tools_runs_in_order():
    executor = _Executor(None)

    await _execute_tool_calls(_calls("search", "search"), executor, [])

    assert executor.max_in_flight == 1


@pytest.mark.asyncio
async def test_a_failed_read_only_call_is_reported_without_stopping_the_others():
    executor = _Executor(frozenset({"search", "fails"}))
    all_tool_calls: list[dict[str, Any]] = []

    results, succeeded = await _execute_tool_calls(
        _calls("fails", "search"), executor, all_tool_calls
    )

    assert [r.content for r in results] == ["fails:k0", "search:k1"]
    assert succeeded == {"search"}
    assert len(all_tool_calls) == 2


@pytest.mark.asyncio
async def test_only_dialectic_executors_allow_concurrent_reads():
    from src.utils.agent_tools import (
        READ_ONLY_TOOLS,
        create_tool_executor,
        create_workspace_tool_executor,
    )

    dialectic = await create_tool_executor(
        workspace_name="w",
        observer="p",
        observed="p",
        agent_type="dialectic",
        parent_category="dialectic",
    )
    workspace = await create_workspace_tool_executor(
        workspace_name="w",
        agent_type="workspace_dialectic",
        parent_category="dialectic",
    )
    dream = await create_tool_executor(
        workspace_name="w",
        observer="p",
        observed="p",
        agent_type="deduction",
        parent_category="dream",
    )

    assert dialectic.read_only_tools == READ_ONLY_TOOLS
    assert workspace.read_only_tools == READ_ONLY_TOOLS
    assert dream.read_only_tools == frozenset()


def test_read_only_tools_names_every_tool_the_dialectic_advertises():
    # The model calls a tool by its advertised name, which can differ from
    # its key in TOOLS.
    from src.utils.agent_tools import (
        DIALECTIC_TOOLS,
        READ_ONLY_TOOLS,
        WORKSPACE_DIALECTIC_TOOLS,
    )

    advertised = {tool["name"] for tool in DIALECTIC_TOOLS + WORKSPACE_DIALECTIC_TOOLS}
    assert advertised <= READ_ONLY_TOOLS


@pytest.mark.asyncio
async def test_read_only_fan_out_is_capped_and_keeps_its_order():
    executor = _Executor(frozenset({"search"}))
    count = MAX_CONCURRENT_READ_TOOL_CALLS * 2 + 1

    results, _ = await _execute_tool_calls(_calls(*["search"] * count), executor, [])

    assert executor.max_in_flight == MAX_CONCURRENT_READ_TOOL_CALLS
    assert [r.content for r in results] == [f"search:k{i}" for i in range(count)]
