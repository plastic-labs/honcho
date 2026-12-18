"""Surprisal sampling: which conclusions are offered for scoring."""

import datetime
from typing import Any

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from src import models
from src.config import SurprisalSettings
from src.dreamer.surprisal import (
    _fetch_all_observations,  # pyright: ignore[reportPrivateUsage]
    _fetch_random_observations,  # pyright: ignore[reportPrivateUsage]
)


async def _conclusions(
    db_session: AsyncSession,
    workspace_name: str,
    peer_name: str,
    live: int,
    *,
    deleted: int = 0,
) -> tuple[list[str], list[str]]:
    """Add explicit conclusions, oldest first. Returns (live ids, deleted ids)."""
    db_session.add(
        models.Collection(
            workspace_name=workspace_name, observer=peer_name, observed=peer_name
        )
    )
    start = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)
    documents = [
        models.Document(
            workspace_name=workspace_name,
            observer=peer_name,
            observed=peer_name,
            content=f"conclusion {n}",
            level="explicit",
            created_at=start + datetime.timedelta(minutes=n),
            deleted_at=start if n >= live else None,
        )
        for n in range(live + deleted)
    ]
    db_session.add_all(documents)
    await db_session.flush()
    ids = [d.id for d in documents]
    await db_session.commit()
    return ids[:live], ids[live:]


@pytest.mark.parametrize("fetch", [_fetch_random_observations, _fetch_all_observations])
async def test_sampling_skips_deleted_conclusions(
    db_session: AsyncSession,
    sample_data: tuple[models.Workspace, models.Peer],
    fetch: Any,
):
    workspace, peer = sample_data
    workspace_name, peer_name = workspace.name, peer.name
    live, _deleted = await _conclusions(
        db_session, workspace_name, peer_name, 3, deleted=2
    )

    got = await fetch(
        db=db_session,
        workspace_name=workspace_name,
        observer=peer_name,
        observed=peer_name,
        limit=10,
        levels=["explicit", "deductive"],
    )

    assert sorted(d.id for d in got) == sorted(live)


def test_the_default_strategy_samples_across_the_collection():
    assert SurprisalSettings().SAMPLING_STRATEGY == "random"


async def test_random_sampling_reaches_past_the_newest_conclusions(
    db_session: AsyncSession, sample_data: tuple[models.Workspace, models.Peer]
):
    workspace, peer = sample_data
    workspace_name, peer_name = workspace.name, peer.name
    live, _ = await _conclusions(db_session, workspace_name, peer_name, 30)

    got = await _fetch_random_observations(
        db=db_session,
        workspace_name=workspace_name,
        observer=peer_name,
        observed=peer_name,
        limit=5,
        levels=["explicit"],
    )

    assert len(got) == 5
    # Five of thirty at random are the newest five once in 142,506 draws.
    assert {d.id for d in got} - set(live[-5:])
