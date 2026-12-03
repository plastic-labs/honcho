"""The per-pair judge: at the `high` level, a model judges single pairs of accounts.

It reads the pairs the two roster passes (`roster.py`) disagree on, and the
ones the rules leave at `low` that neither pass grouped: both accounts (their
names and handles, how many other accounts share them, when they wrote and a
few of their messages) and what the rules found. It answers `same`,
`different` or `unsure`, with a reason. Pure apart from the model call: the
caller holds no database session while it runs. Experimental.
"""

import asyncio
import datetime
import logging
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast

from pydantic import BaseModel, Field

from src.config import ConfiguredModelSettings, settings
from src.llm import honcho_llm_call
from src.llm.types import LLMTelemetryContext, degraded_response_parse_class
from src.organizer.identity import (
    Account,
    Candidate,
    Judgment,
    Post,
    known_people,
    normalize,
    own_words,
)
from src.telemetry.events.llm import CallPurpose

logger = logging.getLogger(__name__)

INSTRUCTIONS = """You decide whether two accounts in one team's workspace belong to the same person. The workspace imports several tools (chat, code review, meeting notes, coding-agent sessions), each with its own accounts, so one person can have an account in each tool. Each account comes with its names and handles, how much it wrote and when, and a few of its messages. A name or handle that other people here also hold says how many do (one person's several accounts count once); one that only these two accounts hold says so.

Evidence for one person:
- a message where one account says which account it uses elsewhere;
- the same email;
- a full name, a distinctive handle, or a distinctive handle with a different number, that only these two accounts hold, together with something else that agrees: the same projects, customers or repositories, or one account linking work the other created soon after it was created.

Not enough on its own:
- the same handle on two tools: a username is free on each tool separately;
- one account linking the other's work, even quickly: teammates post each other's pull requests;
- working on the same projects: teammates share projects;
- a name or handle that other people here also hold;
- a first name, or a first name that fits a handle's initial.

Evidence for two people: different full names; each working on their own projects with no overlap; messages that show two people; the two accounts replying to each other. Two peer IDs an application sent that differ only in letter case are two peers it keeps apart. A difference in the kind of writing (chat against code review, tone, length) is expected between tools and is not evidence either way.

Answer "same" when the evidence for one person is clear, "different" when it points to two, and "unsure" otherwise. A wrong "same" merges two people's memory. Give a one-sentence reason that names the evidence."""

_MESSAGES = 6
_CROSS_TOOL = 3
_MESSAGE_CHARS = 280
_TOOL_WORDS = ("github", "slack", "discord", "granola", "linear", "claude")


class Answer(BaseModel):
    verdict: Literal["same", "different", "unsure"]
    reason: str = Field(max_length=1000)


def _values(account: Account) -> list[str]:
    seen = (*account.names, *((account.handle,) if account.handle else ()))
    return [v for v in dict.fromkeys(seen) if v]


@dataclass(frozen=True)
class Holders:
    """Who holds each normalized name or handle, counted by person."""

    people: Mapping[str, set[str]]
    """Each value, and the people holding it (as `identity.known_people` names them)."""
    person: Mapping[str, str]
    """Each account's person."""


def holders(
    accounts: Iterable[Account], dismissed: Iterable[tuple[str, str]] = ()
) -> Holders:
    """Each normalized name or handle, and the people who hold it.

    One person's accounts (already one peer, or sharing an email) count once,
    as `identity.known_people` groups them, the `dismissed` pairs kept apart.
    """
    accounts = [a for a in accounts if not a.bot and a.kind != "source"]
    person = known_people(accounts, dismissed)
    held: defaultdict[str, set[str]] = defaultdict(set)
    for account in accounts:
        for value in _values(account):
            held[normalize(value)].add(person[account.key])
    return Holders(people=dict(held), person=person)


def _value_line(value: str, a: Account, b: Account, held: Holders) -> str:
    pair = {held.person.get(a.key, a.key), held.person.get(b.key, b.key)}
    others = len(held.people.get(normalize(value), set()) - pair)
    if others == 1:
        return f"{value} (1 other person here holds it)"
    if others:
        return f"{value} ({others} other people here hold it)"
    if all(any(normalize(v) == normalize(value) for v in _values(x)) for x in (a, b)):
        return f"{value} (only these two accounts hold it)"
    return f"{value} (no one else here holds it)"


def _messages(posts: Sequence[Post]) -> list[tuple[Post, str]]:
    """A few messages: the latest that point at another tool, then the latest others."""
    texts = [(p, " ".join(own_words(p.text).split())) for p in posts]
    texts = [(p, t) for p, t in texts if len(t) >= 15]
    cross = [
        x
        for x in texts
        if "http" in x[1]
        or "@" in x[1]
        or any(w in x[1].casefold() for w in _TOOL_WORDS)
    ]
    picked = cross[-_CROSS_TOOL:]
    picked += [x for x in reversed(texts) if x not in picked][: _MESSAGES - len(picked)]
    return sorted(picked, key=lambda x: x[0].at)


def _account(
    label: str,
    account: Account,
    other: Account,
    posts: Sequence[Post],
    texts: Sequence[Post],
    held: Holders,
) -> str:
    """One account: its names, how much it wrote and when (`posts`, all of its
    records), and a few of its messages (picked from `texts`)."""
    values = [_value_line(v, account, other, held) for v in _values(account)]
    lines = [
        f"Account {label}",
        f"  {account.source}: {', '.join(values) or account.key}",
        f"  records: {len(posts)}"
        + (f", {posts[0].at:%Y-%m-%d} to {posts[-1].at:%Y-%m-%d}" if posts else ""),
    ]
    if picked := _messages(texts):
        lines.append("  some of its messages:")
        for post, text in picked:
            clipped = text[:_MESSAGE_CHARS] + (
                "…" if len(text) > _MESSAGE_CHARS else ""
            )
            lines.append(f"    [{account.source} {post.at:%Y-%m-%d %H:%M}] {clipped}")
    return "\n".join(lines)


def _texts(posts: Sequence[Post], sample: Sequence[Post]) -> list[Post]:
    """The messages to pick from: those with text, the sample's included, once each."""
    seen: dict[tuple[datetime.datetime, str], Post] = {}
    for post in (*posts, *sample):
        if post.text:
            seen.setdefault((post.at, post.text), post)
    return sorted(seen.values(), key=lambda p: p.at)


def prompt(
    candidate: Candidate,
    a: Account,
    b: Account,
    posts_by: Mapping[str, Sequence[Post]],
    held: Holders,
    samples: Mapping[str, Sequence[Post]] | None = None,
) -> str:
    """What the model reads about one pair, after its instructions.

    `samples` adds messages beyond `posts_by`'s, such as each account's latest
    in full, to pick from.
    """
    sample = samples or {}
    parts = [INSTRUCTIONS]
    for label, account, other in (("A", a, b), ("B", b, a)):
        posts = sorted(posts_by.get(account.key, ()), key=lambda p: p.at)
        texts = _texts(posts, sample.get(account.key, ()))
        parts.append(_account(label, account, other, posts, texts, held))
    noticed = [f"- {e.detail}" for e in candidate.evidence]
    if candidate.talk:
        noticed.append("- They reply to or mention each other.")
    return "\n\n".join(
        [
            *parts,
            "What the rules noticed:\n" + ("\n".join(noticed) or "- nothing"),
            "Are A and B the same person?",
        ]
    )


async def judge(
    workspace_name: str,
    pairs: Sequence[Candidate],
    accounts: Iterable[Account],
    posts: Iterable[Post],
    samples: Mapping[str, Sequence[Post]] | None = None,
    model_config: ConfiguredModelSettings | None = None,
    dismissed: Iterable[tuple[str, str]] = (),
) -> dict[tuple[str, str], Judgment]:
    """A judgment for each pair the model answered. A pair whose call fails has none,
    so it keeps what the rules made of it. `samples` are messages to show
    beyond `posts` (see `prompt`). `model_config` defaults to the organizer's."""
    if not pairs:
        return {}
    accounts = list(accounts)
    by_key = {a.key: a for a in accounts}
    posts_by: defaultdict[str, list[Post]] = defaultdict(list)
    for post in posts:
        posts_by[post.author].append(post)
    held = holders(accounts, dismissed)
    limit = asyncio.Semaphore(settings.ORGANIZER.CONCURRENCY)

    async def one(candidate: Candidate) -> tuple[tuple[str, str], Judgment] | None:
        a, b = by_key[candidate.accounts[0]], by_key[candidate.accounts[1]]
        async with limit:
            try:
                response = await honcho_llm_call(
                    model_config=model_config or settings.ORGANIZER.MODEL_CONFIG,
                    prompt=prompt(candidate, a, b, posts_by, held, samples),
                    max_tokens=settings.ORGANIZER.MAX_OUTPUT_TOKENS,
                    response_model=Answer,
                    json_mode=True,
                    trace_name="organizer_identity",
                    telemetry=LLMTelemetryContext(
                        workspace_name=workspace_name,
                        call_purpose=CallPurpose.ORGANIZER_IDENTITY.value,
                        parent_category="organizer",
                        agent_type="organizer",
                        track_name="Identity judge",
                    ),
                )
            except Exception:
                logger.warning(
                    "Identity judge failed for a pair in %s; keeping the rules' view",
                    workspace_name,
                    exc_info=True,
                )
                return None
        # A cut-off or filtered answer, or one that isn't an Answer at all (some
        # providers hand back a refusal as text), is no answer: the pair keeps
        # the rules' view, and the other pairs still count.
        answer = cast(object, response.content)
        if degraded := degraded_response_parse_class(response):
            logger.warning(
                "Identity judge answer was %s for a pair in %s; keeping the rules' view",
                degraded,
                workspace_name,
            )
            return None
        if not isinstance(answer, Answer):
            logger.warning(
                "Identity judge answer wasn't an Answer for a pair in %s;"
                + " keeping the rules' view",
                workspace_name,
            )
            return None
        return candidate.accounts, Judgment(
            verdict=answer.verdict,
            reason=" ".join(answer.reason.split()),
            tokens=response.input_tokens + response.output_tokens,
        )

    results = await asyncio.gather(*(one(c) for c in pairs))
    return dict(r for r in results if r is not None)
