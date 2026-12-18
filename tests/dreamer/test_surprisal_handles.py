"""Surprisal hands the specialists conclusion ids to follow, not their text."""

from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from src.config import settings
from src.dreamer import orchestrator
from src.dreamer.orchestrator import (
    SURPRISAL_HANDLE_COUNT,
    _surprisal_handles,  # pyright: ignore[reportPrivateUsage]
)
from src.dreamer.specialists import SPECIALISTS, SpecialistResult
from src.dreamer.surprisal import ObservationData, SurprisalScore
from src.models import Peer, Workspace

CONCLUSION_TEXT = "alice keeps bees on the roof"


def _scores(count: int) -> list[SurprisalScore]:
    """Scores as the sampler returns them: most surprising first."""
    embedding = np.zeros(3)
    return [
        SurprisalScore(
            observation=ObservationData(
                id=f"{n:021d}",
                content=CONCLUSION_TEXT,
                level="explicit",
                embedding=embedding,
            ),
            surprisal=1.0 - n / 10,
            embedding=embedding,
        )
        for n in range(count)
    ]


def test_handles_are_ids_most_surprising_first_capped_at_five():
    scores = _scores(8)

    assert SURPRISAL_HANDLE_COUNT == 5
    assert _surprisal_handles(scores) == [s.observation.id for s in scores[:5]]


@pytest.mark.parametrize("name", ["deduction", "induction"])
@pytest.mark.parametrize("work_list_shown", [False, True])
def test_the_prompt_lists_handle_ids_and_no_conclusion_text(
    name: str, work_list_shown: bool
):
    handles = _surprisal_handles(_scores(2))

    prompt = SPECIALISTS[name].build_user_prompt(
        "alice", handles, work_list_shown=work_list_shown
    )

    assert f"- [id:{handles[0]}]\n- [id:{handles[1]}]\n" in prompt
    assert "Read the messages behind them with `get_source_messages`" in prompt
    assert CONCLUSION_TEXT not in prompt


@pytest.mark.parametrize("name", ["deduction", "induction"])
def test_the_prompt_shows_every_handle_it_is_given(name: str):
    handles = [f"{n:021d}" for n in range(SURPRISAL_HANDLE_COUNT)]

    prompt = SPECIALISTS[name].build_user_prompt("alice", handles)

    assert prompt.count("- [id:") == SURPRISAL_HANDLE_COUNT


@pytest.mark.parametrize("name", ["deduction", "induction"])
def test_without_handles_the_prompt_names_none(name: str):
    prompt = SPECIALISTS[name].build_user_prompt("alice", None)

    assert "[id:" not in prompt
    assert "get_source_messages" not in prompt


def _stub_specialists(seen: list[list[str] | None]) -> Any:
    async def run(**kwargs: Any) -> SpecialistResult:
        seen.append(kwargs["handles"])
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


async def _dream(
    sample_data: tuple[Workspace, Peer],
    monkeypatch: pytest.MonkeyPatch,
    *,
    enabled: bool,
    scores: list[SurprisalScore],
) -> list[list[str] | None]:
    workspace, peer = sample_data
    monkeypatch.setattr(settings.DREAM.SURPRISAL, "ENABLED", enabled)
    monkeypatch.setattr(settings.DREAM, "HISTORY_ENABLED", False)

    async def sample(**_kwargs: Any) -> list[SurprisalScore]:
        return scores

    monkeypatch.setattr(
        "src.dreamer.surprisal.sample_observations_with_surprisal", sample
    )
    seen: list[list[str] | None] = []
    stub = _stub_specialists(seen)
    with patch.dict(SPECIALISTS, {"deduction": stub, "induction": stub}):
        await orchestrator.run_dream(workspace.name, peer.name, peer.name, None)
    return seen


async def test_run_dream_passes_the_same_handles_to_both_specialists(
    sample_data: tuple[Workspace, Peer], monkeypatch: pytest.MonkeyPatch
):
    scores = _scores(2)

    seen = await _dream(sample_data, monkeypatch, enabled=True, scores=scores)

    ids = [s.observation.id for s in scores]
    assert seen == [ids, ids]


async def test_surprisal_off_passes_no_handles(
    sample_data: tuple[Workspace, Peer], monkeypatch: pytest.MonkeyPatch
):
    seen = await _dream(sample_data, monkeypatch, enabled=False, scores=_scores(2))

    assert seen == [None, None]


async def test_an_empty_sample_leaves_the_dream_without_handles(
    sample_data: tuple[Workspace, Peer], monkeypatch: pytest.MonkeyPatch
):
    # The sampler returns nothing when it fails or the collection is too small.
    seen = await _dream(sample_data, monkeypatch, enabled=True, scores=[])

    assert seen == [None, None]
