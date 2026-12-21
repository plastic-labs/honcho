"""A process's first turn starts its dialectic without waiting for it, whether it opens a session or resumes one.

In one long-lived process, turn N's injection comes from the dialectic queued at the end of
turn N-1. A process that picks a session up at turn N never ran that dialectic, so its first turn
fires it and the following turn injects the answer.

Driven through Hermes' real MemoryManager.
"""

import sys
import threading
import time
from unittest.mock import MagicMock, patch

import pytest
from agent.memory_manager import MemoryManager
from hermes_plugin_honcho import HonchoMemoryProvider
from hermes_plugin_honcho.client import HonchoClientConfig

PREVIOUS = "Add the ShapeIndex encoder."
CURRENT = "Now decode it back."
DIALECTIC_ANSWER = "The user wants every encoder round-trip tested."
LATENCY = 0.3


def _provider(
    *,
    prewarm_latency: float = LATENCY,
    prewarm_answer: str = "Generic prewarm summary.",
    init_kwargs: dict | None = None,
) -> HonchoMemoryProvider:
    """A provider over a Honcho that answers slowly."""
    manager = MagicMock()
    manager.get_peer_card.return_value = []
    manager.dialectic_threads = []

    def _dialectic(*_args, **_kwargs):
        manager.dialectic_threads.append(threading.current_thread().name)
        if threading.current_thread().name == "honcho-prewarm-dialectic":
            time.sleep(prewarm_latency)
            return prewarm_answer
        time.sleep(LATENCY)
        return DIALECTIC_ANSWER

    manager.dialectic_query.side_effect = _dialectic

    cfg = HonchoClientConfig(api_key="test-key", enabled=True)
    provider = HonchoMemoryProvider()
    with (
        patch(
            "hermes_plugin_honcho.client.HonchoClientConfig.from_global_config",
            return_value=cfg,
        ),
        patch(
            "hermes_plugin_honcho.client.get_honcho_client", return_value=MagicMock()
        ),
        patch(
            "hermes_plugin_honcho.session.HonchoSessionManager", return_value=manager
        ),
        patch("hermes_constants.get_hermes_home", return_value=MagicMock()),
    ):
        provider.initialize(session_id="resumed-session", **(init_kwargs or {}))
    if provider._init_thread is not None:
        provider._init_thread.join(timeout=5.0)
    return provider


def _memory(provider: HonchoMemoryProvider) -> MemoryManager:
    # Shorter than every Honcho call above, so any wait left inside prefetch() is abandoned.
    memory = MemoryManager(external_prefetch_timeout=0.2)
    memory.add_provider(provider)
    return memory


def _land(provider: HonchoMemoryProvider) -> None:
    provider._prefetch_thread.join(timeout=10)
    assert not provider._prefetch_thread.is_alive()


@pytest.mark.parametrize(
    "turn, turn_start_kwargs, answer",
    [
        (1, {}, "Generic prewarm summary."),
        (2, {"previous_message": PREVIOUS}, DIALECTIC_ANSWER),
    ],
    ids=["new-session", "resumed"],
)
def test_first_turn_does_not_wait_for_its_dialectic_and_the_next_turn_injects_it(
    monkeypatch, turn, turn_start_kwargs, answer
):
    """The answer takes several seconds, so waiting 2 s for it delayed the turn and injected nothing (#1781)."""
    monkeypatch.setattr(sys.modules[__name__], "LATENCY", 3.0)
    provider = _provider(prewarm_latency=3.0)
    memory = _memory(provider)

    started = time.monotonic()
    memory.on_turn_start(turn, CURRENT, **turn_start_kwargs)
    injected = memory.prefetch_all(CURRENT)
    assert time.monotonic() - started < 1.0
    assert answer not in injected

    _land(provider)
    memory.on_turn_start(turn + 1, "Cover the edge cases.", previous_message=CURRENT)
    assert answer in memory.prefetch_all("Cover the edge cases.")


def test_prefetch_without_on_turn_start_does_not_wait_either():
    provider = _provider(prewarm_latency=0.0, prewarm_answer="")
    _land(provider)  # a prewarm still running would be reused
    provider._turn_count = 1

    started = time.monotonic()
    assert DIALECTIC_ANSWER not in provider.prefetch(CURRENT)
    assert time.monotonic() - started < LATENCY

    _land(provider)
    provider._turn_count = 2
    assert DIALECTIC_ANSWER in provider.prefetch("Cover the edge cases.")


def test_resumed_process_catches_up_once():
    provider = _provider()
    memory = _memory(provider)

    memory.on_turn_start(2, CURRENT, previous_message=PREVIOUS)
    memory.prefetch_all(CURRENT)
    _land(provider)
    memory.on_turn_start(3, "Cover the edge cases.", previous_message=CURRENT)

    assert provider._manager.dialectic_threads.count("honcho-resume-dialectic") == 1


def test_late_prewarm_does_not_replace_the_resumed_dialectic():
    provider = _provider(prewarm_latency=4 * LATENCY)
    memory = _memory(provider)

    memory.on_turn_start(2, CURRENT, previous_message=PREVIOUS)
    time.sleep(5 * LATENCY)  # the prewarm finishes after the resumed dialectic

    injected = memory.prefetch_all(CURRENT)
    assert DIALECTIC_ANSWER in injected
    assert "Generic prewarm summary." not in injected


def test_trivial_first_turn_leaves_the_dialectic_to_the_next_turn():
    # The prewarm comes back empty, so no dialectic has landed when the first real question arrives.
    provider = _provider(prewarm_latency=0.0, prewarm_answer="")
    _land(provider)  # a prewarm still running would be reused
    memory = _memory(provider)

    memory.on_turn_start(1, "hi")
    memory.prefetch_all("hi")
    memory.on_turn_start(2, CURRENT)
    memory.prefetch_all(CURRENT)
    _land(provider)
    memory.on_turn_start(3, "Cover the edge cases.")

    assert DIALECTIC_ANSWER in memory.prefetch_all("Cover the edge cases.")


def test_a_session_hermes_says_it_is_continuing_skips_the_paid_prewarm_and_first_turn_join():
    """The API server builds a fresh agent per request, so its turn counter restarts at 1 mid-conversation."""
    provider = _provider(init_kwargs={"resumed": True, "message_count": 4})
    memory = _memory(provider)

    memory.on_turn_start(1, CURRENT)
    memory.prefetch_all(CURRENT)

    assert "honcho-prewarm-dialectic" not in provider._manager.dialectic_threads
    assert "honcho-prefetch-first" not in provider._manager.dialectic_threads


def test_agent_model_header_follows_the_model_hermes_reports():
    from hermes_plugin_honcho.client import AGENT_MODEL_HEADER

    provider = _provider()
    client = MagicMock(_async_http=None, _http_config={"default_headers": {}})
    client._http.default_headers = {}
    provider._manager.honcho = client

    provider.on_turn_start(1, CURRENT, model="openai/gpt-6-astra")
    assert client._http.default_headers[AGENT_MODEL_HEADER] == "openai/gpt-6-astra"

    # A turn Hermes reports no model for removes the header instead of keeping the last one.
    provider.on_turn_start(2, CURRENT, model="")
    assert AGENT_MODEL_HEADER not in client._http.default_headers
    assert AGENT_MODEL_HEADER not in client._http_config["default_headers"]
