"""How `vector_message_ids_until_filled` widens a vector query and when it stops."""

import asyncio
import time

import pytest

from src.exceptions import SearchTimeoutError
from src.utils.search import (
    VECTOR_CANDIDATE_BATCH,
    VECTOR_CANDIDATE_GROWTH,
    VECTOR_CANDIDATE_MAX_TOP_K,
    VECTOR_CANDIDATE_MIN_REMAINING_SECONDS,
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
        return [i for i in ids if int(i[1:]) % 15_000 == 0]

    # A first query above the cap, so one round hands `keep` several batches.
    kept = await vector_message_ids_until_filled(query, keep, want=3, top_k=40_000)
    assert kept == ["m0", "m15000", "m30000"]
    assert batches == [VECTOR_CANDIDATE_BATCH] * 4
    assert max(batches) <= VECTOR_CANDIDATE_BATCH


async def test_returns_at_most_as_many_ids_as_the_first_query_asked_for():
    # The caller fetches them in one statement, so a widened round can't swell it.
    query, asked = _store(1000)
    kept = await vector_message_ids_until_filled(
        query, _keep_every(2), want=10, top_k=6
    )
    assert asked == [6, 24]
    assert kept == ["m0", "m2", "m4", "m6", "m8", "m10"]


async def test_never_asks_for_more_vectors_than_the_cap():
    query, asked = _store(10**9)
    await vector_message_ids_until_filled(query, _keep_every(10**9), want=3, top_k=1200)
    assert max(asked) == VECTOR_CANDIDATE_MAX_TOP_K
    assert asked == sorted(set(asked))
    assert len(asked) <= VECTOR_CANDIDATE_WIDENINGS + 1


async def test_a_first_query_above_the_cap_is_not_widened():
    query, asked = _store(10**9)
    await vector_message_ids_until_filled(
        query, _keep_every(10**9), want=3, top_k=VECTOR_CANDIDATE_MAX_TOP_K + 1
    )
    assert asked == [VECTOR_CANDIDATE_MAX_TOP_K + 1]


async def test_does_not_widen_with_too_little_time_left():
    query, asked = _store(1000)
    await vector_message_ids_until_filled(
        query,
        _keep_every(10**9),
        want=3,
        top_k=6,
        budget=SearchBudget(
            time.monotonic() + VECTOR_CANDIDATE_MIN_REMAINING_SECONDS / 2
        ),
    )
    assert asked == [6]


async def test_a_widened_round_that_runs_out_of_time_keeps_the_round_before_it():
    query, asked = _store(1000)
    calls = 0

    async def keep(ids: list[str]) -> list[str]:
        nonlocal calls
        calls += 1
        if calls > 1:
            raise SearchTimeoutError()
        return [i for i in ids if int(i[1:]) % 4 == 0]

    kept = await vector_message_ids_until_filled(query, keep, want=10, top_k=6)
    assert kept == ["m0", "m4"]
    assert asked == [6, 6 * VECTOR_CANDIDATE_GROWTH]


async def test_a_first_round_that_runs_out_of_time_raises():
    query, _ = _store(1000)

    async def keep(_ids: list[str]) -> list[str]:
        raise SearchTimeoutError()

    with pytest.raises(SearchTimeoutError):
        await vector_message_ids_until_filled(query, keep, want=3, top_k=6)


async def test_a_widened_round_leaves_the_final_fetch_its_time():
    query, asked = _store(1000)
    budget = SearchBudget(time.monotonic() + 100)
    full = budget.deadline
    assert full is not None
    seen: list[float | None] = []

    async def keep(ids: list[str]) -> list[str]:
        seen.append(budget.deadline)
        return [i for i in ids if int(i[1:]) % 10**9 == 0]

    await vector_message_ids_until_filled(query, keep, want=3, top_k=6, budget=budget)
    assert len(asked) > 1
    assert seen[0] == full
    assert seen[1:] == [full - VECTOR_CANDIDATE_MIN_REMAINING_SECONDS] * len(seen[1:])
    # Restored for the caller's fetch.
    assert budget.deadline == full


async def test_a_widened_query_that_outlasts_its_time_keeps_the_round_before_it():
    asked: list[int] = []

    async def query(top_k: int) -> list[VectorQueryResult]:
        asked.append(top_k)
        if len(asked) > 1:
            await asyncio.sleep(60)
        return [
            VectorQueryResult(id=f"v{i}", score=0.0, metadata={"message_id": f"m{i}"})
            for i in range(top_k)
        ]

    # 1s past the point where a widening may start, so the widened query has
    # one second before its cut-off.
    full = time.monotonic() + 2 * VECTOR_CANDIDATE_MIN_REMAINING_SECONDS + 1
    budget = SearchBudget(full)
    kept = await vector_message_ids_until_filled(
        query, _keep_every(2), want=100, top_k=6, budget=budget
    )
    assert kept == ["m0", "m2", "m4"]
    assert asked == [6, 24]
    assert budget.deadline == full
