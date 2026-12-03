"""The roster stage: what the model reads, how a long roster is cut, what its groups become."""

import datetime
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from src.config import settings
from src.llm.types import HonchoLLMCallResponse
from src.organizer.identity import (
    Account,
    Judgment,
    Post,
    compare,
    suggest_from,
)
from src.organizer.roster import (
    Group,
    Groups,
    Proposal,
    batches,
    judgments,
    propose,
    roster,
)

AT = datetime.datetime(2026, 11, 4, 10, tzinfo=datetime.UTC)
ALEX = Account(
    "d:1",
    "discord",
    "g1",
    names=("Alex Kim",),
    handle="alexk",
    email_digest="e1",
    peer="d:1",
)
ALEX_GH = Account(
    "g:1",
    "github",
    "gh",
    names=("alexkim",),
    handle="alexkim",
    email_digest="e1",
    peer="g:1",
)
ROBIN = Account("d:2", "discord", "g1", names=("Robin",), handle="robin_q", peer="d:2")
RQ = Account("g:2", "github", "gh", names=("rq77",), handle="rq77", peer="g:2")
BOT = Account(
    "d:3", "discord", "g1", names=("Deploy",), handle="deploy", bot=True, peer="d:3"
)


def _post(author: str, text: str, minutes: int = 0) -> Post:
    return Post(author=author, at=AT + datetime.timedelta(minutes=minutes), text=text)


def test_the_roster_shows_every_person_with_an_email_marker_and_linking_messages() -> (
    None
):
    posts = [
        _post("d:1", "see https://github.com/acme/web/pull/7 for the fix", 1),
        _post("d:1", "short", 2),
        _post("d:1", "I'm alexkim on github, ping me there", 3),
        _post("d:1", "and https://notes.example.com/acme/1 too", 4),
        _post("g:1", "PR: fix the onboarding link", 5),
    ]
    lines = dict(roster([ALEX, ALEX_GH, ROBIN, BOT], posts))

    assert set(lines) == {"d:1", "g:1", "d:2"}  # no bots
    alex = lines["d:1"]
    assert "| discord | Alex Kim, alexk | email E1 | 4 records" in alex
    # The two latest messages long enough to read; the first one is dropped.
    assert "ping me there" in alex
    assert "https://notes.example.com/acme/1 too" in alex
    assert "pull/7" not in alex
    assert "| email E1 |" in lines["g:1"]  # one address, one marker
    assert "email" not in lines["d:2"]


def test_a_short_roster_is_one_batch_and_a_long_one_overlaps() -> None:
    lines = [(f"k{n:03}", "0 | discord | " + "word " * 40) for n in range(100)]
    assert len(batches(lines[:3], 10_000)) == 1

    cut = batches(lines, 1_000)
    assert len(cut) > 1
    assert all(sum(len(line) for _, line in batch) < 10_000 for batch in cut)
    # Every line is read, and each batch repeats the end of the one before it.
    assert {k for batch in cut for k, _ in batch} == {k for k, _ in lines}
    for before, after in zip(cut, cut[1:], strict=False):
        assert before[-1] in after


def test_judgments_agree_across_passes() -> None:
    one = Proposal({("d:1", "g:1"): "same email", ("d:2", "g:2"): "robin"}, 300)
    other = Proposal({("d:1", "g:1"): "same email"}, 100)

    single = judgments([one])
    assert {p: j.verdict for p, j in single.items()} == {
        ("d:1", "g:1"): "same",
        ("d:2", "g:2"): "same",
    }
    both = judgments([one, other])
    assert both[("d:1", "g:1")] == Judgment("same", "same email", 200)
    assert both[("d:2", "g:2")].verdict == "unsure"
    assert judgments([]) == {}


def _groups(*ids: list[int]) -> Any:
    return HonchoLLMCallResponse(
        content=Groups(groups=[Group(ids=i, reason="one person") for i in ids]),
        input_tokens=800,
        output_tokens=60,
        finish_reasons=["stop"],
    )


@pytest.mark.asyncio
async def test_propose_reads_groups_by_number() -> None:
    accounts = [ALEX, ALEX_GH, ROBIN, RQ]
    lines = [key for key, _ in roster(accounts, [])]
    # Group the first two lines of the roster, whatever they are.
    call = AsyncMock(return_value=_groups([1, 2], [9, 3]))
    with patch("src.organizer.roster.honcho_llm_call", call):
        found = await propose("ws", accounts, [], settings.ORGANIZER.MODEL_CONFIG)

    assert found is not None
    first, second = sorted(lines[:2])
    assert set(found.pairs) == {(first, second)}  # 9 isn't a line: dropped
    assert found.tokens == 860
    assert call.await_args is not None
    assert call.await_args.kwargs["prompt"].count("\n1 | ") == 1


@pytest.mark.asyncio
async def test_a_failed_roster_call_keeps_the_rules_view() -> None:
    call = AsyncMock(side_effect=RuntimeError("provider down"))
    with patch("src.organizer.roster.honcho_llm_call", call):
        found = await propose(
            "ws", [ALEX, ALEX_GH], [], settings.ORGANIZER.MODEL_CONFIG
        )
    assert found is None


def test_a_roster_pair_the_rules_never_compared_becomes_a_model_suggestion() -> None:
    comparison = compare([ROBIN, RQ], [_post("d:2", "hi"), _post("g:2", "PR")])
    assert comparison.candidates == []
    found, _ = suggest_from(
        comparison, judgments={("d:2", "g:2"): Judgment("same", "one person", 50)}
    )
    [s] = found
    assert (s.stage, s.confidence, s.tokens) == ("model", "high", 50)
    assert [e.signal for e in s.evidence] == ["model"]


def test_a_model_alone_leaves_two_accounts_of_one_source_low() -> None:
    other_robin = Account(
        "d:4", "discord", "g1", names=("Robin",), handle="Robin_Q", peer="d:4"
    )
    comparison = compare([ROBIN, other_robin], [])
    found, _ = suggest_from(
        comparison, judgments={("d:2", "d:4"): Judgment("same", "case only", 50)}
    )
    [s] = found
    assert (s.stage, s.confidence) == ("model", "low")
    assert s.evidence[-1].signal == "conflict"


def test_a_dismissed_pair_is_never_suggested_by_a_model() -> None:
    comparison = compare([ROBIN, RQ], [], dismissed=[("d:2", "g:2")])
    found, _ = suggest_from(
        comparison, judgments={("d:2", "g:2"): Judgment("same", "one person")}
    )
    assert found == []


@pytest.mark.asyncio
async def test_a_roster_answer_cut_off_at_the_output_budget_is_a_failed_pass() -> None:
    cut = HonchoLLMCallResponse(
        content=Groups(groups=[Group(ids=[1, 2], reason="one person")]),
        input_tokens=800,
        output_tokens=16_000,
        finish_reasons=["max_tokens"],
    )
    with patch("src.organizer.roster.honcho_llm_call", AsyncMock(return_value=cut)):
        found = await propose(
            "ws", [ALEX, ALEX_GH], [], settings.ORGANIZER.MODEL_CONFIG
        )
    assert found is None


@pytest.mark.asyncio
async def test_model_work_counts_a_pass_that_grouped_nothing() -> None:
    from src.organizer.run import model_judgments

    async def no_samples(_keys: set[str]) -> dict[str, list[Post]]:
        return {}

    posts = [_post("d:2", "hi"), _post("g:2", "PR")]
    with patch(
        "src.organizer.roster.honcho_llm_call", AsyncMock(return_value=_groups())
    ):
        work = await model_judgments(
            "ws",
            "medium",
            compare([ROBIN, RQ], posts),
            [ROBIN, RQ],
            posts,
            set(),
            no_samples,
        )
    assert work is not None
    assert (work.judgments, work.tokens) == ({}, 860)


@pytest.mark.asyncio
async def test_high_passes_share_one_concurrency_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from src.organizer.run import model_judgments

    monkeypatch.setattr(settings.ORGANIZER, "CONCURRENCY", 1)
    in_flight = peak = 0

    async def slow(**_kwargs: Any) -> Any:
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return _groups()

    async def no_samples(_keys: set[str]) -> dict[str, list[Post]]:
        return {}

    posts = [_post("d:2", "hi"), _post("g:2", "PR")]
    with patch("src.organizer.roster.honcho_llm_call", AsyncMock(side_effect=slow)):
        await model_judgments(
            "ws",
            "high",
            compare([ROBIN, RQ], posts),
            [ROBIN, RQ],
            posts,
            set(),
            no_samples,
        )
    assert peak == 1


@pytest.mark.asyncio
async def test_a_failed_batch_cancels_the_others(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    monkeypatch.setattr(settings.ORGANIZER, "ROSTER_MAX_TOKENS", 30)
    people = [
        Account(f"d:{n}", "discord", "g1", names=(f"Person {n:02}",), peer=f"d:{n}")
        for n in range(12)
    ]
    finished = 0
    calls = 0

    async def answer(**_kwargs: Any) -> Any:
        nonlocal finished, calls
        calls += 1
        if calls == 1:
            raise RuntimeError("provider down")
        await asyncio.sleep(0.05)
        finished += 1
        return _groups()

    with patch("src.organizer.roster.honcho_llm_call", AsyncMock(side_effect=answer)):
        found = await propose("ws", people, [], settings.ORGANIZER.MODEL_CONFIG)
    assert found is None
    assert calls > 1
    # Long enough for an abandoned batch to finish, had it not been cancelled.
    await asyncio.sleep(0.2)
    assert finished == 0


@pytest.mark.asyncio
async def test_a_pair_split_across_batches_was_not_reconsidered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.organizer.run import ModelWork

    monkeypatch.setattr(settings.ORGANIZER, "ROSTER_MAX_TOKENS", 30)
    people = [
        Account(
            f"d:{n:02}", "discord", "g1", names=(f"Person {n:02}",), peer=f"d:{n:02}"
        )
        for n in range(12)
    ]
    with patch(
        "src.organizer.roster.honcho_llm_call", AsyncMock(return_value=_groups())
    ):
        found = await propose("ws", people, [], settings.ORGANIZER.MODEL_CONFIG)
    assert found is not None
    assert len(found.batches) > 1
    first, last = sorted(found.batches[0])[0], sorted(found.batches[-1])[-1]
    assert found.read_together(tuple(sorted(found.batches[0]))[:2])  # pyright: ignore[reportArgumentType]
    assert not found.read_together((first, last))
    work = ModelWork({}, found.tokens, (found,))
    assert not work.reconsidered((first, last))
    assert not ModelWork({}, 0).reconsidered((first, last))


@pytest.mark.asyncio
@pytest.mark.parametrize("finish", ["content_filter", "safety"])
async def test_a_filtered_roster_answer_is_a_failed_pass(finish: str) -> None:
    filtered = HonchoLLMCallResponse(
        content=Groups(groups=[]),
        input_tokens=800,
        output_tokens=3,
        finish_reasons=[finish],
    )
    with patch(
        "src.organizer.roster.honcho_llm_call", AsyncMock(return_value=filtered)
    ):
        found = await propose(
            "ws", [ALEX, ALEX_GH], [], settings.ORGANIZER.MODEL_CONFIG
        )
    assert found is None


@pytest.mark.asyncio
async def test_a_roster_answer_that_isnt_groups_is_a_failed_pass() -> None:
    refusal = HonchoLLMCallResponse(
        content="I can't help with that.",
        input_tokens=800,
        output_tokens=8,
        finish_reasons=["stop"],
    )
    with patch("src.organizer.roster.honcho_llm_call", AsyncMock(return_value=refusal)):
        found = await propose(
            "ws", [ALEX, ALEX_GH], [], settings.ORGANIZER.MODEL_CONFIG
        )
    assert found is None


@pytest.mark.asyncio
async def test_at_high_a_dismissed_pair_is_never_judged() -> None:
    from src.organizer.run import model_judgments

    posts = [_post("d:2", "hi"), _post("g:2", "PR")]
    passes = iter([_groups([1, 2]), _groups()])
    judge = AsyncMock()

    async def load(_keys: set[str]) -> dict[str, list[Post]]:
        return {}

    def next_pass(**_kwargs: Any) -> Any:
        return next(passes)

    with (
        patch(
            "src.organizer.roster.honcho_llm_call",
            AsyncMock(side_effect=next_pass),
        ),
        patch("src.organizer.judge.honcho_llm_call", judge),
    ):
        work = await model_judgments(
            "ws",
            "high",
            compare([ROBIN, RQ], posts, dismissed=[("d:2", "g:2")]),
            [ROBIN, RQ],
            posts,
            {("d:2", "g:2")},
            load,
        )
    assert work is not None
    judge.assert_not_awaited()


def test_a_shared_inbox_gets_no_email_marker() -> None:
    inbox = [
        Account(
            f"i:{n}",
            "discord",
            "g1",
            names=(f"Person {n}",),
            email_digest="team",
            peer=f"i:{n}",
        )
        for n in range(5)
    ]
    lines = dict(roster([*inbox, ALEX, ALEX_GH], []))
    assert all("email" not in lines[a.key] for a in inbox)
    # Alex's two accounts still share theirs.
    assert "| email E1 |" in lines[ALEX.key]
    assert "| email E1 |" in lines[ALEX_GH.key]
