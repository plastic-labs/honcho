"""The identity rules plus the organizer's model work, as a benchmark organizer.

The rules run as in `rules_identity.py`; then the server's model work
(`src.organizer.run.model_judgments`): one roster call (`src.organizer.roster`)
that groups the accounts that are one person. People are linked as if a person
accepted every `high` suggestion, the rules' and the model's. The posts it
reads are cut as the server loads them: a record's text only when it links
somewhere or names a source. It calls the model in `ORGANIZER_MODEL_CONFIG`, so
it costs money: the runner only offers it on request (`--organizer model`). Bots
are the baseline's plus the bot rules' `high` suggestions, as in
`rules_identity.py`; groups are the baseline's.
"""

import asyncio
import re
from dataclasses import replace

from src.organizer.identity import Account, Post, compare, suggest_from
from src.organizer.run import ModelWork, model_judgments
from tests.bench.auto_workspaces import baseline
from tests.bench.auto_workspaces.model import Dataset, Prediction
from tests.bench.auto_workspaces.rules_identity import (
    accounts_of,
    bot_findings,
    posts_of,
)


def as_loaded(accounts: list[Account], posts: list[Post]) -> list[Post]:
    """Posts with text only where the server keeps it: a link or a source's name."""
    sources = sorted({a.source for a in accounts})
    pattern = re.compile(
        r"https?://" + "".join(f"|\\b{re.escape(s)}\\b" for s in sources),
        re.IGNORECASE,
    )
    return [replace(p, text=p.text if pattern.search(p.text) else "") for p in posts]


def judgments_for(accounts: list[Account], posts: list[Post]) -> ModelWork | None:
    """The model work over a workspace's accounts and full posts."""
    return asyncio.run(
        model_judgments("bench", True, accounts, as_loaded(accounts, posts))
    )


def organize(dataset: Dataset) -> Prediction:
    """The rules and one roster call, linking every `high` suggestion."""
    accounts = accounts_of(dataset)
    posts = posts_of(dataset)
    work = judgments_for(accounts, posts)
    found, _ = suggest_from(
        compare(accounts, as_loaded(accounts, posts)),
        judgments=work.judgments if work is not None else {},
    )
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
        organizer_tokens=work.tokens if work is not None else 0,
        suggestions=sum(1 for s in found if s.confidence == "low")
        + sum(1 for f in bots if f.confidence == "low"),
    )
