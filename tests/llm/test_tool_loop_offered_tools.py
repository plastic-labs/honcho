# pyright: reportPrivateUsage=false
"""The tool loop runs only the tools it offered the model."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest

from src.llm import tool_loop
from src.llm.errors import llm_retry_condition
from src.llm.messages import ToolMessage
from src.llm.tool_loop import execute_tool_loop
from tests.llm.test_tool_loop_gating import _make_plan, _response

_TOOLS = [
    {"name": name, "description": name, "input_schema": {"type": "object"}}
    for name in ("search_memory", "search_messages")
]


class _Model:
    """One scripted tool-call list per turn; records each turn's messages."""

    turns: list[list[str]]
    messages: list[list[Any]]

    def __init__(self, turns: list[list[str]]) -> None:
        self.turns = list(turns)
        self.messages = []

    async def __call__(self, *_args: Any, **kwargs: Any) -> Any:
        self.messages.append(list(kwargs.get("messages") or []))
        return _response(self.turns.pop(0) if self.turns else [])


async def _run(model: _Model, executor: Any) -> None:
    with patch.object(tool_loop, "honcho_llm_call_inner", new=model):
        await execute_tool_loop(
            prompt="hi",
            max_tokens=64,
            messages=[{"role": "user", "content": "q"}],
            tools=_TOOLS,
            tool_choice="auto",
            tool_executor=executor,
            max_tool_iterations=10,
            response_model=None,
            json_mode=False,
            temperature=None,
            stop_seqs=None,
            verbosity=None,
            enable_retry=False,
            retry_attempts=1,
            max_input_tokens=None,
            get_attempt_plan=_make_plan,
            before_retry_callback=lambda _r: None,
            retry_condition=llm_retry_condition(
                can_fall_back=False, retry_attempts=1, model="test/model"
            ),
            stream_final=False,
            telemetry=None,
        )


@pytest.mark.asyncio
async def test_a_tool_the_loop_did_not_offer_is_not_run() -> None:
    ran: list[str] = []

    async def executor(name: str, _input: dict[str, Any]) -> str:
        ran.append(name)
        return f"{name} result"

    model = _Model([["search_memory", "delete_observations", "search_messages"], []])
    await _run(model, executor)

    assert ran == ["search_memory", "search_messages"]
    results = [m for m in model.messages[1] if isinstance(m, ToolMessage)]
    assert [(r.name, r.is_error) for r in results] == [
        ("search_memory", False),
        ("delete_observations", True),
        ("search_messages", False),
    ]
    assert "not available" in results[1].content
