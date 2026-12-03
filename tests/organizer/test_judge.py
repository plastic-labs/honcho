"""The per-pair judge (the `high` level): what the model reads about a pair, and what its answers become."""

import datetime
from unittest.mock import AsyncMock, patch

import pytest

from src.llm.types import HonchoLLMCallResponse
from src.organizer.identity import Account, Post, compare, to_judge
from src.organizer.judge import Answer, holders, judge, prompt

T0 = datetime.datetime(2026, 11, 3, 9, 0, tzinfo=datetime.UTC)

ALEX = Account("d:1", "discord", "g1", names=("Alex",), handle="alex_d", peer="d:1")
ALEX_GH = Account(
    "g:1", "github", "gh", names=("Alex Doe",), handle="alex_d", peer="g:1"
)
OTHER_ALEX = Account(
    "d:2", "discord", "g1", names=("Alex",), handle="alexr", peer="d:2"
)
# The rules leave these at `low`: a handle shared across platforms, nothing else.
HANDLE = Account(
    "d:3", "discord", "g1", names=("Alex",), handle="anguyen4821", peer="d:3"
)
HANDLE_GH = Account(
    "g:3", "github", "gh", names=("anguyen4821",), handle="anguyen4821", peer="g:3"
)


def _response(verdict: str, reason: str = "because") -> HonchoLLMCallResponse[Answer]:
    return HonchoLLMCallResponse(
        content=Answer(verdict=verdict, reason=reason),  # pyright: ignore[reportArgumentType]
        input_tokens=300,
        output_tokens=40,
        finish_reasons=["stop"],
    )


def test_the_prompt_says_who_else_holds_each_name() -> None:
    accounts = [ALEX, ALEX_GH, OTHER_ALEX]
    [pair] = [
        c for c in compare(accounts, []).candidates if c.accounts == ("d:1", "g:1")
    ]
    text = prompt(pair, ALEX, ALEX_GH, {}, holders(accounts))

    assert "Alex (1 other person here holds it)" in text
    assert "alex_d (only these two accounts hold it)" in text
    assert "Alex Doe (no one else here holds it)" in text
    assert text.endswith("Are A and B the same person?")


def test_one_person_s_other_accounts_count_once() -> None:
    # The same person's Linear and Granola accounts share an email and their
    # full name: the name is still held by no one else.
    linear = Account(
        "l:1", "linear", "pl", names=("Alex Doe",), email_digest="e1", peer="l:1"
    )
    granola = Account(
        "n:1", "granola", "pl", names=("Alex Doe",), email_digest="e1", peer="n:1"
    )
    accounts = [ALEX, ALEX_GH, linear, granola]
    [pair] = [
        c for c in compare(accounts, []).candidates if c.accounts == ("d:1", "g:1")
    ]
    text = prompt(pair, ALEX, ALEX_GH, {}, holders(accounts))

    assert "Alex Doe (1 other person here holds it)" in text


def test_the_prompt_shows_the_writer_s_own_words_only() -> None:
    posts = {
        "d:1": [
            Post("d:1", T0, "> quoted: I'm someone else on GitHub"),
            Post(
                "d:1",
                T0,
                "shipping the parser change today\n[forwarded message]\nnot mine at all",
            ),
        ]
    }
    [pair] = [c for c in compare([ALEX, ALEX_GH], []).candidates]
    text = prompt(pair, ALEX, ALEX_GH, posts, holders([ALEX, ALEX_GH]))

    assert "shipping the parser change today" in text
    assert "not mine at all" not in text and "quoted" not in text


@pytest.mark.asyncio
async def test_answers_become_judgments_with_their_cost() -> None:
    pairs = to_judge(compare([HANDLE, HANDLE_GH], []))
    assert [c.accounts for c in pairs] == [("d:3", "g:3")]
    call = AsyncMock(return_value=_response("same", "  the same   handle and name "))
    with patch("src.organizer.judge.honcho_llm_call", call):
        judged = await judge("ws", pairs, [HANDLE, HANDLE_GH], [])

    j = judged[("d:3", "g:3")]
    assert (j.verdict, j.reason, j.tokens) == ("same", "the same handle and name", 340)
    assert call.await_args is not None
    assert call.await_args.kwargs["response_model"] is Answer


@pytest.mark.asyncio
async def test_a_failed_call_leaves_the_pair_to_the_rules() -> None:
    pairs = to_judge(compare([HANDLE, HANDLE_GH], []))
    assert pairs
    with patch(
        "src.organizer.judge.honcho_llm_call",
        AsyncMock(side_effect=RuntimeError("down")),
    ):
        assert await judge("ws", pairs, [HANDLE, HANDLE_GH], []) == {}
    assert await judge("ws", [], [HANDLE, HANDLE_GH], []) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["refusal", "cut_off"])
async def test_a_refusal_or_cut_off_answer_leaves_the_pair_to_the_rules(
    bad: str,
) -> None:
    pairs = to_judge(compare([HANDLE, HANDLE_GH], []))
    assert pairs
    if bad == "refusal":
        response = HonchoLLMCallResponse(
            content="I can't help with that.",
            input_tokens=300,
            output_tokens=10,
            finish_reasons=["stop"],
        )
    else:
        response = _response("same")
        response.finish_reasons = ["length"]
    with patch("src.organizer.judge.honcho_llm_call", AsyncMock(return_value=response)):
        # Nothing is raised: the pair has no judgment and keeps the rules' view.
        assert await judge("ws", pairs, [HANDLE, HANDLE_GH], []) == {}


def test_a_sample_adds_messages_to_pick_from_once_each() -> None:
    rule_post = Post("d:1", T0, "see https://github.com/acme/web/pull/1")
    blank = Post("d:1", T0 + datetime.timedelta(minutes=1), "")
    sample = [
        Post("d:1", T0, "see https://github.com/acme/web/pull/1"),
        Post(
            "d:1", T0 + datetime.timedelta(minutes=2), "working on the billing export"
        ),
    ]
    [pair] = list(compare([ALEX, ALEX_GH], []).candidates)
    text = prompt(
        pair,
        ALEX,
        ALEX_GH,
        {"d:1": [rule_post, blank]},
        holders([ALEX, ALEX_GH]),
        {"d:1": sample},
    )

    assert "records: 2" in text  # how much it wrote comes from all its records
    assert text.count("github.com/acme/web/pull/1") == 1
    assert "working on the billing export" in text


def test_dismissed_accounts_stay_two_people_in_the_prompt() -> None:
    from src.organizer.identity import normalize

    first = Account(
        "d:5", "discord", "g1", names=("Alex Nguyen",), email_digest="e", peer="d:5"
    )
    second = Account(
        "d:6", "discord", "g1", names=("Alex Nguyen",), email_digest="e", peer="d:6"
    )
    other = Account(
        "g:5", "github", "gh", names=("Alex Nguyen",), handle="anguyen", peer="g:5"
    )

    together = holders([first, second, other])
    apart = holders([first, second, other], dismissed=[("d:5", "d:6")])

    assert len(together.people[normalize("Alex Nguyen")]) == 2
    assert len(apart.people[normalize("Alex Nguyen")]) == 3
