"""A decision model's first look at the pairs the identity rules leave at `low`.

Decision models (Jev, or a self-hosted Kev) answer a typed question with a
probability and write no text, through the System One API
(`POST /v1/systemone`). When one is configured (`ORGANIZER_DECISION_MODEL`),
it goes first: a pair it puts at or above `SAME_ABOVE` is judged `same`, at
or below `DIFFERENT_BELOW` `different`, and the rest go on to the per-pair
LLM judge (`src/organizer/judge.py`). It runs at the organizer's `high`
level only, before the judge. Set the thresholds from the model's calibrated probabilities on
your own labeled pairs. A failed call leaves the pair to the next stage.
Experimental: no decision model has been validated on this question yet.
"""

import asyncio
import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import httpx

from src.config import settings
from src.organizer.identity import Account, Candidate, Judgment, Post
from src.organizer.judge import holders, prompt
from src.telemetry import prometheus_metrics

logger = logging.getLogger(__name__)

QUESTION = (
    "Are accounts A and B the same person, posting from two accounts? Two people"
    + " can share a first name; one person can use different names and handles"
    + " on different services."
)


@dataclass(frozen=True)
class Probability:
    """What the decision model said about one pair."""

    same: float
    tokens: int


def configured() -> bool:
    """Whether a decision model is set up: it has a base URL."""
    return bool(settings.ORGANIZER.DECISION_MODEL.BASE_URL)


async def ask(
    pairs: Sequence[Candidate],
    accounts: Iterable[Account],
    posts: Iterable[Post],
    samples: Mapping[str, Sequence[Post]] | None = None,
    *,
    dismissed: Iterable[tuple[str, str]] = (),
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[tuple[str, str], Probability]:
    """The probability that each pair is one person, for the pairs that got an answer.

    The decision model reads the same description of the two accounts as the
    LLM judge. `transport` is for tests.
    """
    config = settings.ORGANIZER.DECISION_MODEL
    if not pairs or not config.BASE_URL:
        return {}
    accounts = list(accounts)
    by_key = {a.key: a for a in accounts}
    posts_by: dict[str, list[Post]] = {}
    for post in posts:
        posts_by.setdefault(post.author, []).append(post)
    held = holders(accounts, dismissed)
    headers = {"Authorization": f"Bearer {config.API_KEY}"} if config.API_KEY else {}
    limit = asyncio.Semaphore(settings.ORGANIZER.CONCURRENCY)

    async with httpx.AsyncClient(
        base_url=config.BASE_URL,
        headers=headers,
        timeout=config.TIMEOUT_SECONDS,
        transport=transport,
    ) as http:

        async def one(
            candidate: Candidate,
        ) -> tuple[tuple[str, str], Probability] | None:
            a, b = by_key[candidate.accounts[0]], by_key[candidate.accounts[1]]
            state = prompt(candidate, a, b, posts_by, held, samples)
            async with limit:
                try:
                    response = await http.post(
                        "/v1/systemone",
                        json={
                            "state": state,
                            "model": config.MODEL,
                            "questions": {
                                "same": {"type": "noul", "instructions": QUESTION}
                            },
                        },
                    )
                    response.raise_for_status()
                    body = cast(dict[str, Any], response.json())
                    usage = cast(dict[str, Any], body.get("usage") or {})
                    tokens = int(usage.get("input_tokens", 0))
                    if settings.METRICS.ENABLED:
                        # Read and billed, whatever the answer: a decision model
                        # writes no tokens.
                        prometheus_metrics.record_organizer_tokens(
                            count=tokens, decision="identity", token_type="input"
                        )
                    same = float(body["answers"]["same"]["noul"])
                except Exception:
                    logger.warning(
                        "Decision model failed for a pair; it goes to the next stage",
                        exc_info=True,
                    )
                    return None
            if not 0.0 <= same <= 1.0:
                return None
            return candidate.accounts, Probability(same=same, tokens=tokens)

        results = await asyncio.gather(*(one(c) for c in pairs))
    return dict(r for r in results if r is not None)


def settled(
    probabilities: Mapping[tuple[str, str], Probability],
) -> dict[tuple[str, str], Judgment]:
    """The pairs the decision model is confident about, as judgments."""
    config = settings.ORGANIZER.DECISION_MODEL
    found: dict[tuple[str, str], Judgment] = {}
    for pair, p in probabilities.items():
        if p.same >= config.SAME_ABOVE:
            verdict = "same"
        elif p.same <= config.DIFFERENT_BELOW:
            verdict = "different"
        else:
            continue
        found[pair] = Judgment(
            verdict=verdict,
            reason=f"a decision model puts the chance they're one person at {p.same:.2f}",
            tokens=p.tokens,
        )
    return found
