"""The identity rules plus the organizer's model work, as a benchmark organizer.

The rules run as in `rules_identity.py`; then the server's model work for a
level (`src.organizer.run.model_judgments`): at `low` and `medium` one roster
pass (`src.organizer.roster`), at `high` two passes and the per-pair judge for
what they disagree on. People are linked as if a person accepted every `high`
suggestion, the rules' and the model's. The posts it reads are cut as the
server loads them: a record's text only when it links somewhere or names a
source; the judge reads each account's latest messages in full. It calls the
models in `ORGANIZER_MODEL_CONFIG` and `ORGANIZER_LOW_MODEL_CONFIG`, so it costs
money: the runner only offers it on request (`--organizer model`,
`model-low`, `model-high`). Bots are the baseline's plus the bot rules' `high`
suggestions, as in `rules_identity.py`; groups are the baseline's.
"""

import asyncio
import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import replace

from src.config import OrganizerLevel, settings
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


def judgments_for(
    level: OrganizerLevel, accounts: list[Account], posts: list[Post]
) -> ModelWork:
    """The level's model work over a workspace's accounts and full posts."""
    loaded = as_loaded(accounts, posts)
    by_author: defaultdict[str, list[Post]] = defaultdict(list)
    for post in sorted(posts, key=lambda p: p.at):
        by_author[post.author].append(post)

    async def load_samples(keys: set[str]) -> dict[str, list[Post]]:
        n = settings.ORGANIZER.SAMPLE_MESSAGES
        return {k: by_author[k][-n:] for k in keys if k in by_author}

    comparison = compare(accounts, loaded)
    work = asyncio.run(
        model_judgments(
            "bench", level, comparison, accounts, loaded, set(), load_samples
        )
    )
    return work or ModelWork({}, 0)


def organizer(level: OrganizerLevel) -> Callable[[Dataset], Prediction]:
    def organize(dataset: Dataset) -> Prediction:
        accounts = accounts_of(dataset)
        posts = posts_of(dataset)
        work = judgments_for(level, accounts, posts)
        found, _ = suggest_from(
            compare(accounts, as_loaded(accounts, posts)), judgments=work.judgments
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
            organizer_tokens=work.tokens,
            suggestions=sum(1 for s in found if s.confidence == "low")
            + sum(1 for f in bots if f.confidence == "low"),
        )

    return organize


organize = organizer("medium")
"""The default level: one roster pass with `ORGANIZER_MODEL_CONFIG`."""
