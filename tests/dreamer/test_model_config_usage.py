from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from src.config import settings
from src.crud.peer_card import PeerCardState
from src.dreamer.specialists import DeductionSpecialist, InductionSpecialist
from src.llm import HonchoLLMCallResponse


def test_deduction_prompt_uses_identity_markers_framing() -> None:
    """Deduction prompt must frame the peer card as an identity store with the
    entity-agnostic prefix taxonomy, not as a human bio sheet."""
    prompt = DeductionSpecialist().build_system_prompt("alice", peer_card_enabled=True)

    assert "identity store" in prompt
    assert "stable identity markers" in prompt
    for prefix in ("IDENTITY:", "ATTRIBUTE:", "RELATIONSHIP:", "INSTRUCTION:"):
        assert prefix in prompt
    # Cross-entity examples confirm the prompt is not biased toward humans.
    assert "codebase" in prompt
    assert "team" in prompt
    # Behavioral content must be explicitly excluded.
    assert "TRAIT:" in prompt
    # The old human-shaped REQUIRED enumeration must be gone.
    assert "Family members and relationships" not in prompt
    assert "Core preferences and traits" not in prompt


def test_deduction_prompt_omits_peer_card_when_disabled() -> None:
    prompt = DeductionSpecialist().build_system_prompt("alice", peer_card_enabled=False)
    assert "PEER CARD" not in prompt
    assert "IDENTITY:" not in prompt


def test_dreamer_system_prompts_delay_observed_observee_for_cache_prefix() -> None:
    for specialist in (DeductionSpecialist(), InductionSpecialist()):
        prompt = specialist.build_system_prompt("alice", peer_card_enabled=True)
        other_prompt = specialist.build_system_prompt("bob", peer_card_enabled=True)

        assert prompt == other_prompt
        assert "the target observee" in prompt


def test_dreamer_user_prompts_include_target_observee() -> None:
    for specialist in (DeductionSpecialist(), InductionSpecialist()):
        prompt = specialist.build_user_prompt(
            observed="alice",
            hints=None,
            peer_card=None,
        )

        assert "Target observee:\nalice" in prompt


def test_induction_prompt_has_no_peer_card_section() -> None:
    """Induction no longer writes to the peer card; its prompt must not reference it."""
    prompt = InductionSpecialist().build_system_prompt("alice", peer_card_enabled=True)
    assert "PEER CARD" not in prompt
    assert "update_peer_card" not in prompt


def test_induction_specialist_cannot_update_peer_card() -> None:
    """Induction must have can_update_peer_card=False and no update_peer_card tool."""
    specialist = InductionSpecialist()
    assert specialist.can_update_peer_card is False

    tool_names = {t["name"] for t in specialist.get_tools()}
    assert "update_peer_card" not in tool_names
    assert "edit_peer_card" not in tool_names
    # Sanity: induction still has the discovery and create tools it actually needs.
    assert "create_observations_inductive" in tool_names
    assert "search_memory" in tool_names


def test_deduction_specialist_can_update_peer_card() -> None:
    specialist = DeductionSpecialist()
    assert specialist.can_update_peer_card is True

    tool_names = {t["name"] for t in specialist.get_tools(peer_card_enabled=True)}
    assert {"update_peer_card", "edit_peer_card"} <= tool_names

    disabled_names = {t["name"] for t in specialist.get_tools(peer_card_enabled=False)}
    assert not disabled_names & {"update_peer_card", "edit_peer_card"}


def test_deduction_prompt_asks_for_card_upkeep_with_edits() -> None:
    """Deduction is told to keep the card current, and to do it entry by entry."""
    specialist = DeductionSpecialist()
    prompt = specialist.build_system_prompt("alice", peer_card_enabled=True)
    assert "Peer Card Upkeep" in prompt
    assert "including when the card is empty, long or full" in prompt
    assert "edit_peer_card" in prompt

    user = specialist.build_user_prompt(
        "alice", None, peer_card=["IDENTITY: Name: Alice"], peer_card_enabled=True
    )
    assert "## CURRENT PEER CARD (1 of 40 entries)" in user
    assert "4. Durable facts the peer card lacks" in user
    assert "send the full deduplicated list" not in user
    # With the card tools off, the checklist does not ask for card changes.
    disabled = specialist.build_user_prompt("alice", None)
    assert "edit_peer_card" not in disabled


@pytest.mark.parametrize("empty_card", [None, []])
def test_deduction_prompt_shows_an_empty_card(empty_card: list[str] | None) -> None:
    """An empty or missing card still gets a section that asks deduction to build it.

    Leaving the section out told the model nothing about the card, and a card
    cleared to `[]` stayed empty across omni dreams (DEV-3588).
    """
    specialist = DeductionSpecialist()
    user = specialist.build_user_prompt(
        "alice", None, peer_card=empty_card, peer_card_enabled=True
    )
    assert "## CURRENT PEER CARD (empty, 0 of 40 entries)" in user
    assert "no peer card yet" in user
    assert "edit_peer_card" in user
    assert (
        "Use `search_memory` to look for durable facts of each allowed entry kind"
        in user
    )
    # Building is conditional on evidence, so a peer with none keeps an empty
    # card rather than one that restates its id.
    assert "When nothing supports an entry, leave the card empty" in user
    assert "only restates the target observee's id" in user

    # With the card tools off there is no card to build, so no section.
    disabled = specialist.build_user_prompt("alice", None, peer_card=empty_card)
    assert "CURRENT PEER CARD" not in disabled


@pytest.mark.asyncio
@pytest.mark.parametrize("session_id", [None, "canonical-session"])
async def test_deduction_specialist_uses_nested_model_config(
    monkeypatch: pytest.MonkeyPatch,
    session_id: str | None,
) -> None:
    monkeypatch.setattr(settings.METRICS, "ENABLED", False)
    specialist = DeductionSpecialist()
    mock_response = HonchoLLMCallResponse(
        content="done",
        input_tokens=10,
        output_tokens=5,
        finish_reasons=["stop"],
    )

    with (
        patch(
            "src.dreamer.specialists.crud.get_session",
            new=AsyncMock(return_value=SimpleNamespace(id="canonical-session")),
        ) as get_session,
        patch(
            "src.dreamer.specialists.crud.get_peer",
            new=AsyncMock(),
        ),
        patch(
            "src.dreamer.specialists.crud.get_peer_card_state",
            new=AsyncMock(return_value=PeerCardState()),
        ),
        patch(
            "src.dreamer.specialists.create_tool_executor",
            new=AsyncMock(return_value=AsyncMock()),
        ),
        patch(
            "src.dreamer.specialists.honcho_llm_call",
            new=AsyncMock(return_value=mock_response),
        ) as mock_llm_call,
    ):
        result = await specialist.run(
            workspace_name="workspace",
            observer="alice",
            observed="alice",
            session_name="session",
            session_id=session_id,
            queue_item_id=42,
        )

    await_args = mock_llm_call.await_args
    if await_args is None:
        raise AssertionError("Expected dreamer LLM call")
    kwargs = await_args.kwargs
    telemetry = kwargs["telemetry"]
    assert telemetry.session_id == "canonical-session"
    assert telemetry.queue_item_ids == [42]
    assert telemetry.observer == telemetry.observed == "alice"
    assert telemetry.observers == ["alice"]
    if session_id is None:
        get_session.assert_awaited_once()
        assert get_session.await_args is not None
        assert get_session.await_args.kwargs == {
            "workspace_name": "workspace",
            "session_name": "session",
        }
    else:
        get_session.assert_not_awaited()
    expected_config = settings.DREAM.DEDUCTION_MODEL_CONFIG

    assert result.content == "done"
    assert kwargs["model_config"] == expected_config
    assert "llm_settings" not in kwargs
