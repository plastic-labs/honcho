"""A failed attempt is recorded as a failure, with the output the model gave.

Both telemetry streams read one record per attempt from
`honcho_llm_call_inner`, so these cover the two ways an attempt fails after the
provider answered: the backend cannot parse the structured output, or the
caller's `validate_response` hook rejects the parsed response.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, cast
from unittest.mock import AsyncMock, patch

import pytest

from src.llm import capture, executor, registry
from src.llm.backend import CompletionResult
from src.llm.capture import CapturedLLMCall
from src.llm.runtime import AttemptPlan
from src.llm.structured_output import StructuredOutputError, note_attempt_usage
from src.telemetry.events import BaseEvent, LLMCallCompletedEvent


class Rejected(Exception):
    pass


def _plan() -> AttemptPlan:
    return AttemptPlan(
        provider="anthropic",
        model="claude-sonnet-4-5",
        client=cast(Any, object()),
        thinking_budget_tokens=None,
        reasoning_effort=None,
        selected_config=cast(Any, object()),
        attempt=1,
        retry_attempts=3,
        is_fallback=False,
    )


def _reject(_response: Any) -> None:
    raise Rejected


@pytest.fixture
def recorded() -> Iterator[tuple[list[BaseEvent], list[CapturedLLMCall]]]:
    events: list[BaseEvent] = []
    calls: list[CapturedLLMCall] = []

    class _Spy:
        def export(self, call: CapturedLLMCall) -> None:
            calls.append(call)

    capture.clear_exporters()
    capture.register_exporter(_Spy())
    with (
        patch.object(registry, "CLIENTS", {"anthropic": object()}),
        patch.object(executor, "backend_for_provider", return_value=object()),
        patch("src.telemetry.events.emit", side_effect=events.append),
    ):
        yield events, calls
    capture.clear_exporters()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("backend", "validate_response", "error", "output", "output_tokens"),
    [
        pytest.param(
            AsyncMock(
                side_effect=StructuredOutputError(
                    "structured output failed", raw_content='{"explicit": [unq'
                )
            ),
            None,
            StructuredOutputError,
            '{"explicit": [unq',
            0,
            id="unparseable",
        ),
        pytest.param(
            AsyncMock(
                return_value=CompletionResult(
                    content="", output_tokens=7, finish_reason="length"
                )
            ),
            _reject,
            Rejected,
            "",
            7,
            id="rejected-by-validator",
        ),
    ],
)
async def test_failed_attempt_is_recorded_with_its_output(
    recorded: tuple[list[BaseEvent], list[CapturedLLMCall]],
    backend: AsyncMock,
    validate_response: Any,
    error: type[Exception],
    output: str,
    output_tokens: int,
) -> None:
    events, calls = recorded

    with (
        patch.object(executor, "execute_completion", new=backend),
        pytest.raises(error),
    ):
        await executor.honcho_llm_call_inner(
            "anthropic",
            "claude-sonnet-4-5",
            "hello",
            max_tokens=128,
            plan=_plan(),
            telemetry=None,
            validate_response=validate_response,
        )

    [event] = events
    assert isinstance(event, LLMCallCompletedEvent)
    assert event.outcome == "error"
    assert event.error_class == error.__name__
    assert event.provider_output_tokens == output_tokens

    [call] = calls
    assert call.outcome == "error"
    assert call.error_class == error.__name__
    assert call.output_content == output


@pytest.mark.asyncio
async def test_accepted_response_is_recorded_as_success(
    recorded: tuple[list[BaseEvent], list[CapturedLLMCall]],
) -> None:
    events, calls = recorded
    seen: list[Any] = []
    result = CompletionResult(content="ok", output_tokens=2, finish_reason="stop")

    with patch.object(
        executor, "execute_completion", new=AsyncMock(return_value=result)
    ):
        response = await executor.honcho_llm_call_inner(
            "anthropic",
            "claude-sonnet-4-5",
            "hello",
            max_tokens=128,
            plan=_plan(),
            telemetry=None,
            validate_response=seen.append,
        )

    assert seen == [response]
    [event] = events
    assert isinstance(event, LLMCallCompletedEvent)
    assert event.outcome == "success"
    [call] = calls
    assert call.outcome == "success"
    assert call.output_content == "ok"


def _billed_then_unparseable(
    input_tokens: int, output_tokens: int, cache_read: int = 0, cache_creation: int = 0
) -> AsyncMock:
    """A backend that received a billed response, then couldn't parse it."""

    async def run(*_args: Any, **_kwargs: Any) -> CompletionResult:
        note_attempt_usage(
            input_tokens,
            output_tokens,
            cache_read=cache_read,
            cache_creation=cache_creation,
        )
        raise StructuredOutputError("structured output failed")

    return AsyncMock(side_effect=run)


@pytest.mark.asyncio
async def test_an_unparseable_attempt_still_reports_its_billed_tokens(
    recorded: tuple[list[BaseEvent], list[CapturedLLMCall]],
) -> None:
    events, _ = recorded

    with (
        patch.object(
            executor,
            "execute_completion",
            new=_billed_then_unparseable(1210, 40, 1000, 200),
        ),
        pytest.raises(StructuredOutputError),
    ):
        await executor.honcho_llm_call_inner(
            "anthropic",
            "claude-sonnet-4-5",
            "hello",
            max_tokens=128,
            plan=_plan(),
            telemetry=None,
        )

    [event] = events
    assert isinstance(event, LLMCallCompletedEvent)
    assert (event.provider_input_tokens, event.provider_output_tokens) == (1210, 40)
    assert (event.cache_read_tokens, event.cache_creation_tokens) == (1000, 200)


@pytest.mark.asyncio
async def test_usage_noted_by_an_earlier_attempt_is_not_counted_again(
    recorded: tuple[list[BaseEvent], list[CapturedLLMCall]],
) -> None:
    events, _ = recorded
    note_attempt_usage(999, 999)  # left over from somewhere else

    with (
        patch.object(
            executor,
            "execute_completion",
            new=AsyncMock(side_effect=StructuredOutputError("no response")),
        ),
        pytest.raises(StructuredOutputError),
    ):
        await executor.honcho_llm_call_inner(
            "anthropic",
            "claude-sonnet-4-5",
            "hello",
            max_tokens=128,
            plan=_plan(),
            telemetry=None,
        )

    [event] = events
    assert isinstance(event, LLMCallCompletedEvent)
    assert (event.provider_input_tokens, event.provider_output_tokens) == (0, 0)


@pytest.mark.asyncio
@pytest.mark.usefixtures("recorded")
async def test_every_organizer_attempt_counts_toward_its_tenant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from prometheus_client import REGISTRY

    from src.llm.types import LLMTelemetryContext
    from src.telemetry.events import CallPurpose

    namespace = "organizer-attempts-test"
    monkeypatch.setattr("src.config.settings.METRICS.ENABLED", True)
    monkeypatch.setattr("src.config.settings.METRICS.NAMESPACE", namespace)

    def spent(token_type: str) -> float:
        labels = {
            "namespace": namespace,
            "tenant_id": "",
            "decision": "identity",
            "token_type": token_type,
        }
        return (
            REGISTRY.get_sample_value("organizer_tokens_processed_total", labels) or 0.0
        )

    telemetry = LLMTelemetryContext(
        workspace_name="ws", call_purpose=CallPurpose.ORGANIZER_IDENTITY.value
    )
    attempts = [
        _billed_then_unparseable(300, 40),
        AsyncMock(
            return_value=CompletionResult(
                content="ok", input_tokens=300, output_tokens=40, finish_reason="stop"
            )
        ),
    ]
    with (
        patch.object(executor, "execute_completion", new=attempts[0]),
        pytest.raises(StructuredOutputError),
    ):
        await executor.honcho_llm_call_inner(
            "anthropic", "claude-haiku-5-5", "hello", max_tokens=128,
            plan=_plan(), telemetry=telemetry,
        )  # fmt: skip
    with patch.object(executor, "execute_completion", new=attempts[1]):
        await executor.honcho_llm_call_inner(
            "anthropic", "claude-haiku-5-5", "hello", max_tokens=128,
            plan=_plan(), telemetry=telemetry,
        )  # fmt: skip

    # The unparseable attempt counts as much as the one that worked.
    assert (spent("input"), spent("output")) == (600, 80)
