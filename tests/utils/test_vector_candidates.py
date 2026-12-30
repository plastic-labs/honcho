"""How `vector_message_ids_until_filled` widens a vector query and when it stops."""

import time

import pytest

from src.utils.search import (
    VECTOR_CANDIDATE_BATCH,
    VECTOR_CANDIDATE_GROWTH,
    VECTOR_CANDIDATE_WIDENINGS,
    SearchBudget,
    vector_message_ids_until_filled,
)
from src.vector_store import VectorQueryResult


def _store(size: int, *, fail_above: int | None = None):
    """A store of `size` one-chunk messages `m0`, `m1`, ..., nearest first."""
    asked: list[int] = []

    async def query(top_k: int) -> list[VectorQueryResult]:
        asked.append(top_k)
        if fail_above is not None and top_k > fail_above:
            raise RuntimeError("top_k above the store's limit")
        return [
            VectorQueryResult(id=f"v{i}", score=0.0, metadata={"message_id": f"m{i}"})
            for i in range(min(top_k, size))
        ]

    return query, asked


def _keep_every(n: int):
    async def keep(ids: list[str]) -> list[str]:
        return [i for i in ids if int(i[1:]) % n == 0]

    return keep


async def test_widens_until_enough_messages_pass():
    query, asked = _store(1000)
    kept = await vector_message_ids_until_filled(
        query, _keep_every(20), want=3, top_k=6
    )
    # Everything the last query's vectors kept, nearest first (96 vectors here).
    assert kept == ["m0", "m20", "m40", "m60", "m80"]
    assert asked == [6, 6 * VECTOR_CANDIDATE_GROWTH, 6 * VECTOR_CANDIDATE_GROWTH**2]


async def test_stops_when_the_store_has_no_more():
    query, asked = _store(10)
    kept = await vector_message_ids_until_filled(
        query, _keep_every(100), want=3, top_k=6
    )
    assert kept == ["m0"]
    assert asked == [6, 24]


async def test_stops_after_its_widenings():
    query, asked = _store(10**9)
    await vector_message_ids_until_filled(query, _keep_every(10**9), want=3, top_k=1)
    assert len(asked) == VECTOR_CANDIDATE_WIDENINGS + 1


async def test_a_failed_widened_query_keeps_the_query_before_it():
    query, asked = _store(1000, fail_above=24)
    kept = await vector_message_ids_until_filled(
        query, _keep_every(20), want=3, top_k=6
    )
    assert kept == ["m0", "m20"]
    assert asked == [6, 24, 96]


async def test_a_failed_first_query_raises():
    query, _ = _store(1000, fail_above=0)
    with pytest.raises(RuntimeError):
        await vector_message_ids_until_filled(query, _keep_every(1), want=3, top_k=6)


async def test_stops_widening_once_the_deadline_passes():
    query, asked = _store(1000)
    await vector_message_ids_until_filled(
        query,
        _keep_every(10**9),
        want=3,
        top_k=6,
        budget=SearchBudget(time.monotonic() - 1),
    )
    assert asked == [6]


async def test_a_widened_query_that_comes_back_empty_keeps_the_query_before_it():
    # The turbopuffer adapter returns [] for a server error rather than raising.
    query, asked = _store(1000)

    async def flaky(top_k: int) -> list[VectorQueryResult]:
        return [] if top_k > 24 else await query(top_k)

    kept = await vector_message_ids_until_filled(
        flaky, _keep_every(20), want=3, top_k=6
    )
    assert kept == ["m0", "m20"]
    assert asked == [6, 24]


async def test_keep_is_handed_candidates_in_batches_in_order():
    query, _ = _store(10**6)
    batches: list[int] = []

    async def keep(ids: list[str]) -> list[str]:
        batches.append(len(ids))
        return [i for i in ids if int(i[1:]) % 50_000 == 0]

    kept = await vector_message_ids_until_filled(query, keep, want=3, top_k=40_000)
    assert kept[:3] == ["m0", "m50000", "m100000"]
    assert max(batches) <= VECTOR_CANDIDATE_BATCH


async def test_returns_at_most_as_many_ids_as_the_first_query_asked_for():
    # The caller fetches them in one statement, so a widened round can't swell it.
    query, asked = _store(1000)
    kept = await vector_message_ids_until_filled(
        query, _keep_every(2), want=10, top_k=6
    )
    assert asked == [6, 24]
    assert kept == ["m0", "m2", "m4", "m6", "m8", "m10"]
