import asyncio
from typing import Any

import pytest
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from src import models
from src.crud.peer_card import (
    PeerCardResetError,
    PeerCardState,
    construct_peer_card_label,
    get_peer_card,
    get_peer_card_guard,
    get_peer_card_state,
    set_peer_card,
)
from src.exceptions import ResourceNotFoundException


@pytest.mark.asyncio
async def test_peer_card_get_set_roundtrip(
    db_session: AsyncSession, sample_data: tuple[models.Workspace, models.Peer]
):
    """Roundtrip set/get for peer card on a valid peer."""
    workspace, peer = sample_data

    # Initially absent
    assert (
        await get_peer_card(
            db_session, workspace.name, observer=peer.name, observed=peer.name
        )
        is None
    )

    # Set and read back
    value_1 = ["Initial peer card text"]
    write = await set_peer_card(
        db_session,
        workspace.name,
        value_1,
        observer=peer.name,
        observed=peer.name,
    )
    await db_session.commit()
    await write.post_commit()
    assert (
        await get_peer_card(
            db_session, workspace.name, observer=peer.name, observed=peer.name
        )
        == value_1
    )

    # Update and read back
    value_2 = ["Updated peer card text", "Another line"]
    write = await set_peer_card(
        db_session, workspace.name, value_2, observer=peer.name, observed=peer.name
    )
    await db_session.commit()
    await write.post_commit()
    assert (
        await get_peer_card(
            db_session, workspace.name, observer=peer.name, observed=peer.name
        )
        == value_2
    )


@pytest.mark.asyncio
async def test_get_peer_card_missing_peer_raises(
    db_session: AsyncSession, sample_data: tuple[models.Workspace, models.Peer]
):
    """Getting a peer card for a non-existent peer should raise ResourceNotFoundException."""
    workspace, _existing_peer = sample_data
    with pytest.raises(ResourceNotFoundException):
        await get_peer_card(
            db_session,
            workspace.name,
            observer="missing-peer",
            observed="missing-peer",
        )


@pytest.mark.asyncio
async def test_get_peer_card_missing_workspace_raises(
    db_session: AsyncSession, sample_data: tuple[models.Workspace, models.Peer]
):
    """Getting a peer card for a non-existent workspace should raise ResourceNotFoundException."""
    _workspace, peer = sample_data
    with pytest.raises(ResourceNotFoundException):
        await get_peer_card(
            db_session,
            "missing-workspace",
            observer=peer.name,
            observed=peer.name,
        )


@pytest.mark.asyncio
async def test_peer_card_empty_list(
    db_session: AsyncSession, sample_data: tuple[models.Workspace, models.Peer]
):
    """Setting and getting an empty peer card should work."""
    workspace, peer = sample_data

    empty_card: list[str] = []
    write = await set_peer_card(
        db_session,
        workspace.name,
        empty_card,
        observer=peer.name,
        observed=peer.name,
    )
    await db_session.commit()
    await write.post_commit()
    assert (
        await get_peer_card(
            db_session, workspace.name, observer=peer.name, observed=peer.name
        )
        == empty_card
    )


@pytest.mark.asyncio
async def test_peer_card_strips_nul(
    db_session: AsyncSession, sample_data: tuple[models.Workspace, models.Peer]
):
    """NUL is stripped before the jsonb write; free-form lines are kept as-is."""
    workspace, peer = sample_data

    write = await set_peer_card(
        db_session,
        workspace.name,
        ["Free-form\x00 line", "\x00", "Literal \\u0000 text"],
        observer=peer.name,
        observed=peer.name,
    )
    await db_session.commit()
    await write.post_commit()
    assert await get_peer_card(
        db_session, workspace.name, observer=peer.name, observed=peer.name
    ) == ["Free-form line", "", "Literal \\u0000 text"]


@pytest.mark.asyncio
async def test_peer_card_multiple_lines(
    db_session: AsyncSession, sample_data: tuple[models.Workspace, models.Peer]
):
    """Peer card should support multiple lines."""
    workspace, peer = sample_data

    multi_line_card = [
        "First observation about the peer",
        "Second observation about the peer",
        "Third observation about the peer",
        "Fourth observation about the peer",
    ]
    write = await set_peer_card(
        db_session,
        workspace.name,
        multi_line_card,
        observer=peer.name,
        observed=peer.name,
    )
    await db_session.commit()
    await write.post_commit()
    result = await get_peer_card(
        db_session, workspace.name, observer=peer.name, observed=peer.name
    )
    assert result is not None
    assert result == multi_line_card
    assert len(result) == 4


@pytest.mark.asyncio
async def test_peer_card_different_observer_observed(
    db_session: AsyncSession, sample_data: tuple[models.Workspace, models.Peer]
):
    """Test peer card with different observer and observed peers."""
    workspace, peer1 = sample_data

    # Create second peer
    peer2 = models.Peer(name="test-peer-2", workspace_name=workspace.name)
    db_session.add(peer2)
    await db_session.flush()

    # Peer1 observes peer2
    card_1_to_2 = ["Peer 1's observation of peer 2"]
    write = await set_peer_card(
        db_session,
        workspace.name,
        card_1_to_2,
        observer=peer1.name,
        observed=peer2.name,
    )
    await db_session.commit()
    await write.post_commit()

    # Peer2 observes peer1
    card_2_to_1 = ["Peer 2's observation of peer 1"]
    write = await set_peer_card(
        db_session,
        workspace.name,
        card_2_to_1,
        observer=peer2.name,
        observed=peer1.name,
    )
    await db_session.commit()
    await write.post_commit()

    # Verify each card is independent
    assert (
        await get_peer_card(
            db_session, workspace.name, observer=peer1.name, observed=peer2.name
        )
        == card_1_to_2
    )
    assert (
        await get_peer_card(
            db_session, workspace.name, observer=peer2.name, observed=peer1.name
        )
        == card_2_to_1
    )


@pytest.mark.asyncio
async def test_peer_card_self_and_other_observations(
    db_session: AsyncSession, sample_data: tuple[models.Workspace, models.Peer]
):
    """Test that a peer can have both a self-observation and observations of others."""
    workspace, peer1 = sample_data

    # Create second peer
    peer2 = models.Peer(name="test-peer-2", workspace_name=workspace.name)
    db_session.add(peer2)
    await db_session.flush()

    # Peer1's self-observation
    self_card = ["Self observation"]
    write = await set_peer_card(
        db_session,
        workspace.name,
        self_card,
        observer=peer1.name,
        observed=peer1.name,
    )
    await db_session.commit()
    await write.post_commit()

    # Peer1's observation of peer2
    other_card = ["Observation of other peer"]
    write = await set_peer_card(
        db_session,
        workspace.name,
        other_card,
        observer=peer1.name,
        observed=peer2.name,
    )
    await db_session.commit()
    await write.post_commit()

    # Both should be retrievable independently
    assert (
        await get_peer_card(
            db_session, workspace.name, observer=peer1.name, observed=peer1.name
        )
        == self_card
    )
    assert (
        await get_peer_card(
            db_session, workspace.name, observer=peer1.name, observed=peer2.name
        )
        == other_card
    )


@pytest.mark.asyncio
async def test_peer_card_multiple_observers_same_observed(
    db_session: AsyncSession, sample_data: tuple[models.Workspace, models.Peer]
):
    """Test that multiple peers can observe the same peer with different cards."""
    workspace, peer1 = sample_data

    # Create two more peers
    peer2 = models.Peer(name="test-peer-2", workspace_name=workspace.name)
    peer3 = models.Peer(name="test-peer-3", workspace_name=workspace.name)
    db_session.add_all([peer2, peer3])
    await db_session.flush()

    # Both peer2 and peer3 observe peer1
    card_2_to_1 = ["Peer 2's view of peer 1"]
    card_3_to_1 = ["Peer 3's view of peer 1"]

    write = await set_peer_card(
        db_session,
        workspace.name,
        card_2_to_1,
        observer=peer2.name,
        observed=peer1.name,
    )
    await db_session.commit()
    await write.post_commit()
    write = await set_peer_card(
        db_session,
        workspace.name,
        card_3_to_1,
        observer=peer3.name,
        observed=peer1.name,
    )
    await db_session.commit()
    await write.post_commit()

    # Each observer should have their own independent card
    assert (
        await get_peer_card(
            db_session, workspace.name, observer=peer2.name, observed=peer1.name
        )
        == card_2_to_1
    )
    assert (
        await get_peer_card(
            db_session, workspace.name, observer=peer3.name, observed=peer1.name
        )
        == card_3_to_1
    )


@pytest.mark.asyncio
async def test_peer_card_update_does_not_affect_others(
    db_session: AsyncSession, sample_data: tuple[models.Workspace, models.Peer]
):
    """Test that updating one peer card doesn't affect other peer cards."""
    workspace, peer1 = sample_data

    # Create second peer
    peer2 = models.Peer(name="test-peer-2", workspace_name=workspace.name)
    db_session.add(peer2)
    await db_session.flush()

    # Set initial cards
    card_1 = ["Peer 1 self observation"]
    card_2 = ["Peer 1's observation of peer 2"]

    write = await set_peer_card(
        db_session,
        workspace.name,
        card_1,
        observer=peer1.name,
        observed=peer1.name,
    )
    await db_session.commit()
    await write.post_commit()
    write = await set_peer_card(
        db_session,
        workspace.name,
        card_2,
        observer=peer1.name,
        observed=peer2.name,
    )
    await db_session.commit()
    await write.post_commit()

    # Update one card
    new_card_1 = ["Updated self observation"]
    write = await set_peer_card(
        db_session,
        workspace.name,
        new_card_1,
        observer=peer1.name,
        observed=peer1.name,
    )
    await db_session.commit()
    await write.post_commit()

    # Verify only the updated card changed
    assert (
        await get_peer_card(
            db_session, workspace.name, observer=peer1.name, observed=peer1.name
        )
        == new_card_1
    )
    assert (
        await get_peer_card(
            db_session, workspace.name, observer=peer1.name, observed=peer2.name
        )
        == card_2
    )


@pytest.mark.asyncio
async def test_peer_card_special_characters(
    db_session: AsyncSession, sample_data: tuple[models.Workspace, models.Peer]
):
    """Test that peer cards handle special characters correctly."""
    workspace, peer = sample_data

    special_card = [
        "Line with special chars: @#$%^&*()",
        "Line with unicode: 你好世界 🌍",
        "Line with quotes: \"double\" and 'single'",
        "Line with newlines embedded\\n",
    ]
    write = await set_peer_card(
        db_session,
        workspace.name,
        special_card,
        observer=peer.name,
        observed=peer.name,
    )
    await db_session.commit()
    await write.post_commit()
    result = await get_peer_card(
        db_session, workspace.name, observer=peer.name, observed=peer.name
    )
    assert result == special_card


@pytest.mark.asyncio
async def test_peer_card_large_content(
    db_session: AsyncSession, sample_data: tuple[models.Workspace, models.Peer]
):
    """Test that peer cards can handle large amounts of content."""
    workspace, peer = sample_data

    # Create a large peer card with many observations
    large_card = [f"Observation number {i}" for i in range(100)]
    write = await set_peer_card(
        db_session,
        workspace.name,
        large_card,
        observer=peer.name,
        observed=peer.name,
    )
    await db_session.commit()
    await write.post_commit()
    result = await get_peer_card(
        db_session, workspace.name, observer=peer.name, observed=peer.name
    )
    assert result == large_card
    assert result is not None
    assert len(result) == 100


def test_construct_helpers_labels():
    """Helper label constructors return expected values."""
    assert construct_peer_card_label(observer="a", observed="a") == "peer_card"
    assert construct_peer_card_label(observer="a", observed="b") == "b_peer_card"


def test_construct_peer_card_label_with_special_chars():
    """Test label construction with special characters in peer names."""
    # Test with dashes and underscores
    assert (
        construct_peer_card_label(observer="peer-1", observed="peer-2")
        == "peer-2_peer_card"
    )
    assert (
        construct_peer_card_label(observer="peer_1", observed="peer_2")
        == "peer_2_peer_card"
    )

    # Test with same observer and observed with special chars
    assert (
        construct_peer_card_label(observer="peer-1", observed="peer-1") == "peer_card"
    )


def test_construct_peer_card_label_edge_cases():
    """Test label construction edge cases."""
    # Test with empty strings (though this shouldn't happen in practice)
    assert construct_peer_card_label(observer="", observed="") == "peer_card"
    assert construct_peer_card_label(observer="a", observed="") == "_peer_card"

    # Test with very long peer names
    long_name = "a" * 100
    assert (
        construct_peer_card_label(observer=long_name, observed=long_name) == "peer_card"
    )
    assert (
        construct_peer_card_label(observer="a", observed=long_name)
        == f"{long_name}_peer_card"
    )


async def _write(
    db: AsyncSession,
    workspace: models.Workspace,
    peer: models.Peer,
    card: list[str],
    **kwargs: Any,
) -> PeerCardState:
    write = await set_peer_card(
        db, workspace.name, card, observer=peer.name, observed=peer.name, **kwargs
    )
    await db.commit()
    await write.post_commit()
    return await get_peer_card_state(
        db, workspace.name, observer=peer.name, observed=peer.name
    )


async def test_only_new_entries_of_an_api_card_are_the_users(
    db_session: AsyncSession, sample_data: tuple[models.Workspace, models.Peer]
):
    """Reading a card, dropping a line and sending it back doesn't claim the rest."""
    workspace, peer = sample_data
    state = await _write(
        db_session, workspace, peer, ["IDENTITY: Name: Ann", "ATTRIBUTE: Role: Chef"]
    )
    assert state.user_entries == []

    state = await _write(
        db_session,
        workspace,
        peer,
        ["identity:  name: Ann", "INSTRUCTION: Be brief"],
        user_written=True,
    )
    assert state.user_entries == ["INSTRUCTION: Be brief"]

    # Sent again unchanged, the user's entry stays the user's.
    state = await _write(
        db_session, workspace, peer, state.card or [], user_written=True
    )
    assert state.user_entries == ["INSTRUCTION: Be brief"]


async def test_an_entry_a_dream_drops_is_no_longer_the_users(
    db_session: AsyncSession, sample_data: tuple[models.Workspace, models.Peer]
):
    workspace, peer = sample_data
    await _write(
        db_session, workspace, peer, ["IDENTITY: Name: Ann"], user_written=True
    )
    state = await _write(db_session, workspace, peer, ["ATTRIBUTE: Role: Chef"])
    assert state.user_entries == []


async def test_a_card_set_through_the_api_refuses_running_dreams(
    db_session: AsyncSession, sample_data: tuple[models.Workspace, models.Peer]
):
    workspace, peer = sample_data
    guard = await get_peer_card_guard(
        db_session, workspace.name, observer=peer.name, observed=peer.name
    )
    # A dream's own write doesn't reset the card: its next one goes through.
    for card in (["IDENTITY: Name: Ann"], ["IDENTITY: Name: Anne"]):
        await _write(db_session, workspace, peer, card, guard=guard)

    await _write(db_session, workspace, peer, ["IDENTITY: Name: Bo"], user_written=True)
    with pytest.raises(PeerCardResetError):
        await _write(db_session, workspace, peer, ["IDENTITY: Name: Ann"], guard=guard)
    await db_session.rollback()
    await db_session.refresh(workspace)
    await db_session.refresh(peer)

    later = await get_peer_card_guard(
        db_session, workspace.name, observer=peer.name, observed=peer.name
    )
    state = await _write(
        db_session, workspace, peer, ["IDENTITY: Name: Bo B"], guard=later
    )
    assert state.card == ["IDENTITY: Name: Bo B"]


async def test_a_dream_waits_for_a_card_being_set_then_is_refused(
    db_engine: AsyncEngine, sample_data: tuple[models.Workspace, models.Peer]
):
    """The epoch check reads under the row lock, so an API write can't slip past it."""
    workspace, peer = sample_data[0].name, sample_data[1].name
    pair: dict[str, Any] = {"observer": peer, "observed": peer}
    factory = async_sessionmaker(bind=db_engine, expire_on_commit=False)
    async with factory() as api, factory() as dream:
        guard = await get_peer_card_guard(dream, workspace, **pair)
        await dream.commit()
        await set_peer_card(
            api, workspace, ["IDENTITY: Name: Bo"], user_written=True, **pair
        )
        dream_write = asyncio.create_task(
            set_peer_card(
                dream, workspace, ["IDENTITY: Name: Ann"], guard=guard, **pair
            )
        )
        done, _ = await asyncio.wait({dream_write}, timeout=0.3)
        assert not done

        await api.commit()
        with pytest.raises(PeerCardResetError):
            await asyncio.wait_for(dream_write, timeout=10)
        await dream.rollback()
        state = await get_peer_card_state(dream, workspace, **pair)
    assert state.card == ["IDENTITY: Name: Bo"]


async def test_card_states_are_kept_per_observed_peer(
    db_session: AsyncSession, sample_data: tuple[models.Workspace, models.Peer]
):
    workspace, peer = sample_data
    await _write(
        db_session, workspace, peer, ["IDENTITY: Name: Ann"], user_written=True
    )
    write = await set_peer_card(
        db_session,
        workspace.name,
        ["IDENTITY: Name: Bo"],
        observer=peer.name,
        observed="bo",
        user_written=True,
    )
    await db_session.commit()
    await write.post_commit()

    own = await get_peer_card_state(
        db_session, workspace.name, observer=peer.name, observed=peer.name
    )
    about_bo = await get_peer_card_state(
        db_session, workspace.name, observer=peer.name, observed="bo"
    )
    assert own.user_entries == ["IDENTITY: Name: Ann"]
    assert about_bo.user_entries == ["IDENTITY: Name: Bo"]
    assert own.epoch != about_bo.epoch
