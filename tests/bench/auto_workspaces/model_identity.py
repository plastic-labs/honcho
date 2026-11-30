"""The identity rules plus the model stage (`src.organizer.judge`) as a benchmark organizer.

The rules run as in `rules_identity.py`; a model then judges the pairs they
leave at `low`, through the server's own code, and people are linked as if a
person accepted every `high` suggestion, the rules' and the model's. It calls
the model configured as `ORGANIZER_MODEL_CONFIG`, so it costs money: the runner
only offers it on request (`--organizer model`). Bots are the baseline's
plus the bot rules' `high` suggestions, as in `rules_identity.py`; groups are
the baseline's.
"""

import asyncio

from src.organizer.identity import compare, suggest_from, to_judge
from src.organizer.judge import judge
from tests.bench.auto_workspaces import baseline
from tests.bench.auto_workspaces.model import Dataset, Prediction
from tests.bench.auto_workspaces.rules_identity import (
    accounts_of,
    bot_findings,
    posts_of,
)


def organize(dataset: Dataset) -> Prediction:
    accounts = accounts_of(dataset)
    posts = posts_of(dataset)
    comparison = compare(accounts, posts)
    judgments = asyncio.run(judge("bench", to_judge(comparison), accounts, posts))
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
