"""The identity rules plus the model stage (`src.organizer.judge`) as a benchmark organizer.

The rules run as in `rules_identity.py`; a model then judges the pairs they
leave at `low`, through the server's own code, and people are linked as if a
person accepted every `high` suggestion, the rules' and the model's. It calls
the model configured as `ORGANIZER_MODEL_CONFIG`, so it costs money: the runner
only offers it on request (`--organizer model`). `--organizer cascade` then
has a second model judge the pairs the first was unsure of. Bots are the baseline's
plus the bot rules' `high` suggestions, as in `rules_identity.py`; groups are
the baseline's.
"""

import asyncio
from dataclasses import replace

from src.config import ConfiguredModelSettings
from src.organizer.identity import (
    Account,
    Comparison,
    Judgment,
    Post,
    compare,
    suggest_from,
    to_judge,
)
from src.organizer.judge import judge
from tests.bench.auto_workspaces import baseline
from tests.bench.auto_workspaces.model import Dataset, Prediction
from tests.bench.auto_workspaces.rules_identity import (
    accounts_of,
    bot_findings,
    posts_of,
)

ESCALATION_MODEL = ConfiguredModelSettings(
    transport="anthropic", model="claude-sonnet-5-5"
)
"""The model `--organizer cascade` asks about the pairs the configured one is unsure of."""


def _judgments(
    accounts: list[Account], posts: list[Post], escalate: bool
) -> tuple[Comparison, dict[tuple[str, str], Judgment]]:
    comparison = compare(accounts, posts)
    pairs = to_judge(comparison)
    judgments = asyncio.run(judge("bench", pairs, accounts, posts))
    if escalate:
        unsure = [
            c
            for c in pairs
            if (j := judgments.get(c.accounts)) and j.verdict == "unsure"
        ]
        second = asyncio.run(
            judge("bench", unsure, accounts, posts, model_config=ESCALATION_MODEL)
        )
        for pair, j in second.items():
            # The pair cost both calls.
            judgments[pair] = replace(j, tokens=j.tokens + judgments[pair].tokens)
    return comparison, judgments


def _organize(dataset: Dataset, *, escalate: bool) -> Prediction:
    accounts = accounts_of(dataset)
    posts = posts_of(dataset)
    comparison, judgments = _judgments(accounts, posts, escalate)
    found, _ = suggest_from(comparison, judgments=judgments)
    groups = baseline._UnionFind()  # pyright: ignore[reportPrivateUsage]
    for account in accounts:
        groups.find(account.key)
    for s in found:
        if s.confidence == "high":
            groups.union(*s.accounts)
    rest = baseline.organize(dataset)
    bots = bot_findings(accounts, posts)
    return Prediction(
        person_of={a.key: groups.find(a.key) for a in accounts},
        groups_of=rest.groups_of,
        bots=rest.bots | {f.subject for f in bots if f.confidence == "high"},
        organizer_tokens=sum(j.tokens for j in judgments.values()),
        suggestions=sum(1 for s in found if s.confidence == "low")
        + sum(1 for f in bots if f.confidence == "low"),
    )


def organize(dataset: Dataset) -> Prediction:
    """The configured model judges every pair the rules leave at `low`."""
    return _organize(dataset, escalate=False)


def organize_cascade(dataset: Dataset) -> Prediction:
    """As `organize`, then `ESCALATION_MODEL` judges the pairs the first was unsure of."""
    return _organize(dataset, escalate=True)
