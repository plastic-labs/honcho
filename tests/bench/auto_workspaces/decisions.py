"""Judge the identity rules' candidate pairs with a decision method, and score it.

The rules compare far more pairs than they suggest: on the synthetic data their
candidates hold about 95% of the true pairs, but most are left out for weak
evidence. A judge gives every candidate a probability that the two accounts
are one person; pairs at or above a threshold are linked, through the same
conflict check the rules use. Rules `high` pairs are always linked.

Judges:

- `rules`: the rules alone (1 for `high`, 0.5 for `low`, 0 otherwise).
- `scorer`: logistic regression over features of the pair, trained on labels
  from other teams (`fit_scorer`).
- `kev`: a System One decision model (Kev, or Jev, which shares its API),
  asked a yes/no question about each pair.
"""

import math
import os
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from src.organizer import identity
from src.organizer.identity import Account, Candidate, Post, Suggestion, normalize
from tests.bench.auto_workspaces import baseline
from tests.bench.auto_workspaces.model import Dataset, Prediction
from tests.bench.auto_workspaces.rules_identity import accounts_of, posts_of


@dataclass(frozen=True)
class Pair:
    """A candidate pair and what a judge may read about it."""

    candidate: Candidate
    a: Account
    b: Account
    a_posts: tuple[Post, ...]
    b_posts: tuple[Post, ...]
    features: tuple[float, ...]
    context: str = ""
    """What a reader needs from the rest of the workspace, such as namesakes."""


class Judge(Protocol):
    def __call__(self, pairs: Sequence[Pair]) -> list[float]:
        """The probability that each pair's two accounts are one person."""
        ...


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

_LETTERS = re.compile(r"[a-z]+")
_TRAILING = re.compile(r"[\d_.\-]+$")

FEATURES = (
    "email",
    "self_reference",
    "names_strong",
    "names_medium",
    "names_weak",
    "names_rare",
    "work_strong",
    "work_weak",
    "rules_score",
    "same_instance",
    "same_source",
    "talk",
    "display_equal",
    "first_equal",
    "first_rarity",
    "initial_consistent",
    "handle_stem_equal",
    "handle_matches_name",
    "token_overlap",
    "text_cosine",
    "coactive",
    "gap_days_log",
    "min_posts_log",
    "participants_overlap",
)


def _tokens(text: str) -> list[str]:
    return _LETTERS.findall(normalize(text))


def _first(account: Account) -> str | None:
    for name in account.names:
        if tokens := _tokens(name):
            return tokens[0]
    return None


def _surnames(account: Account) -> set[str]:
    return {t for name in account.names for t in _tokens(name)[1:] if len(t) >= 2}


def _stem(account: Account) -> str | None:
    if not account.handle:
        return None
    stem = "".join(_LETTERS.findall(_TRAILING.sub("", account.handle.casefold())))
    return stem or None


def _all_tokens(account: Account) -> set[str]:
    found = {t for name in account.names for t in _tokens(name) if len(t) >= 2}
    if account.handle:
        found |= {t for t in _tokens(account.handle) if len(t) >= 2}
    return found


def _handle_matches_name(handle_of: Account, named: Account) -> bool:
    """`abrennan` for Avery Brennan, `sadeyemi` for Sam Adeyemi, `rlindqvist` for R. L."""
    stem = _stem(handle_of)
    first = _first(named)
    if not stem or not first:
        return False
    for surname in _surnames(named):
        if len(surname) >= 3 and stem in (first[0] + surname, first + surname):
            return True
        if len(surname) == 1 and stem.startswith(first[0] + surname):
            return True
    return False


def _cosine(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b[k] for k, v in a.items() if k in b)
    norm = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(
        sum(v * v for v in b.values())
    )
    return dot / norm if norm else 0.0


def _features(
    c: Candidate,
    a: Account,
    b: Account,
    a_posts: Sequence[Post],
    b_posts: Sequence[Post],
    first_counts: Mapping[str, int],
    bags: Mapping[str, Counter[str]],
) -> tuple[float, ...]:
    level = {(e.signal, e.level) for e in c.evidence}
    signals = {e.signal for e in c.evidence}
    rare = any(e.signal == "names" and e.rare for e in c.evidence)
    first_a, first_b = _first(a), _first(b)
    first_equal = bool(first_a and first_a == first_b)
    sur_a, sur_b = _surnames(a), _surnames(b)
    initial_consistent = bool(
        first_equal
        and sur_a
        and sur_b
        and {s[0] for s in sur_a} & {s[0] for s in sur_b}
    )
    stem_a, stem_b = _stem(a), _stem(b)
    tokens_a, tokens_b = _all_tokens(a), _all_tokens(b)
    overlap = (
        len(tokens_a & tokens_b) / len(tokens_a | tokens_b)
        if tokens_a | tokens_b
        else 0.0
    )
    times_a = [p.at for p in a_posts]
    times_b = [p.at for p in b_posts]
    coactive, gap = 0.0, 0.0
    if times_a and times_b:
        start = max(min(times_a), min(times_b))
        end = min(max(times_a), max(times_b))
        coactive = 1.0 if start <= end else 0.0
        gap = max(0.0, (start - end).total_seconds() / 86400)
    with_a = {x for p in a_posts for x in p.participants}
    with_b = {x for p in b_posts for x in p.participants}
    participants = (
        len(with_a & with_b) / len(with_a | with_b) if with_a | with_b else 0.0
    )
    return (
        float("email" in signals),
        float("self_reference" in signals),
        float(("names", "strong") in level),
        float(("names", "medium") in level),
        float(("names", "weak") in level),
        float(rare),
        float(("shared_work", "strong") in level),
        float(("shared_work", "weak") in level),
        c.score,
        float(c.same_instance),
        float(a.source == b.source),
        float(c.talk),
        float(
            bool(a.names and b.names and normalize(a.names[0]) == normalize(b.names[0]))
        ),
        float(first_equal),
        1.0 / first_counts[first_a] if first_equal and first_a else 0.0,
        float(initial_consistent),
        float(bool(stem_a and stem_a == stem_b)),
        float(_handle_matches_name(a, b) or _handle_matches_name(b, a)),
        overlap,
        _cosine(bags.get(a.key, Counter()), bags.get(b.key, Counter())),
        coactive,
        math.log1p(gap),
        math.log1p(min(len(a_posts), len(b_posts))),
        participants,
    )


def pairs_of(dataset: Dataset) -> list[Pair]:
    """Every candidate the rules compare in a (blind) dataset, ready to judge."""
    return pairs_from(accounts_of(dataset), posts_of(dataset))


def pairs_from(accounts: Sequence[Account], posts: Sequence[Post]) -> list[Pair]:
    """Every candidate the rules compare among these accounts, ready to judge."""
    by_key = {a.key: a for a in accounts}
    posts_by: dict[str, list[Post]] = defaultdict(list)
    for post in posts:
        posts_by[post.author].append(post)
    first_counts = Counter(
        f for a in accounts if not a.bot and (f := _first(a)) is not None
    )
    bags = {
        key: Counter(
            w for p in ps for w in _tokens(identity.own_words(p.text)) if len(w) >= 3
        )
        for key, ps in posts_by.items()
    }
    people = [a for a in accounts if not a.bot and a.kind != "source"]
    sources = sorted({a.source for a in people})
    found: list[Pair] = []
    for c in identity.candidates(accounts, posts):
        a, b = by_key[c.accounts[0]], by_key[c.accounts[1]]
        a_posts, b_posts = posts_by.get(a.key, []), posts_by.get(b.key, [])
        context = [
            f"The workspace has {len(people)} accounts, from {', '.join(sources)}."
        ]
        firsts = {"A": _first(a), "B": _first(b)}
        for first in dict.fromkeys(f for f in firsts.values() if f):
            holders = [label for label, f in firsts.items() if f == first]
            others = first_counts[first] - len(holders)
            context.append(
                f"Besides A and B, {others} other account"
                + ("s are" if others != 1 else " is")
                + f" named {first.title()} (like {' and '.join(holders)})."
            )
        found.append(
            Pair(
                candidate=c,
                a=a,
                b=b,
                a_posts=tuple(a_posts),
                b_posts=tuple(b_posts),
                features=_features(c, a, b, a_posts, b_posts, first_counts, bags),
                context=" ".join(dict.fromkeys(context)),
            )
        )
    return found


# ---------------------------------------------------------------------------
# Judges
# ---------------------------------------------------------------------------


def rules_judge(pairs: Sequence[Pair]) -> list[float]:
    return [{"high": 1.0, "low": 0.5}.get(p.candidate.rules or "", 0.0) for p in pairs]


@dataclass
class Scorer:
    """Logistic regression over `FEATURES`, standardized."""

    model: Any

    def __call__(self, pairs: Sequence[Pair]) -> list[float]:
        if not pairs:
            return []
        return [
            float(p)
            for p in self.model.predict_proba([list(x.features) for x in pairs])[:, 1]
        ]


def fit_scorer(pairs: Sequence[Pair], labels: Sequence[bool]) -> Scorer:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    model: Any = Pipeline(
        [
            ("scale", StandardScaler()),
            ("fit", LogisticRegression(C=1.0, max_iter=2000)),
        ]
    )
    model.fit([list(p.features) for p in pairs], [int(y) for y in labels])
    return Scorer(model)


def describe(pair: Pair, samples: int = 5) -> str:
    """The pair as a decision model reads it: both accounts, a few of their posts."""

    def account(label: str, acc: Account, posts: Sequence[Post]) -> list[str]:
        lines = [
            f"Account {label}: {acc.source} ({acc.instance})",
            f"  names: {', '.join(acc.names) or '(none)'}",
            f"  handle: {acc.handle or '(none)'}",
            f"  posts: {len(posts)}",
        ]
        for post in posts[:samples]:
            text = " ".join(identity.own_words(post.text).split())[:200]
            if text:
                lines.append(f"  - {text}")
        return lines

    evidence = [f"- {e.detail}" for e in pair.candidate.evidence] or ["- none"]
    return "\n".join(
        [
            pair.context,
            *account("A", pair.a, pair.a_posts),
            *account("B", pair.b, pair.b_posts),
            "What the rules found:",
            *evidence,
            "They talk to each other." if pair.candidate.talk else "",
        ]
    ).strip()


@dataclass
class SystemOneJudge:
    """Kev, or Jev, through the System One API: one yes/no question per pair."""

    base_url: str = os.environ.get("KEV_URL", "http://127.0.0.1:8009")
    model: str = os.environ.get("KEV_MODEL", "kev-latest")
    api_key: str | None = os.environ.get("SYSTEM_ONE_API_KEY")
    instructions: str = (
        "Are accounts A and B the same person, posting from two accounts?"
        + " Two people can share a first name; one person can use different"
        + " names and handles on different services."
    )
    input_tokens: int = 0

    def __call__(self, pairs: Sequence[Pair]) -> list[float]:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        found: list[float] = []
        with httpx.Client(base_url=self.base_url, headers=headers, timeout=120) as http:
            for pair in pairs:
                response = http.post(
                    "/v1/systemone",
                    json={
                        "state": describe(pair),
                        "model": self.model,
                        "questions": {
                            "same": {"type": "noul", "instructions": self.instructions}
                        },
                    },
                )
                response.raise_for_status()
                body = response.json()
                self.input_tokens += int(body.get("usage", {}).get("input_tokens", 0))
                found.append(float(body["answers"]["same"]["noul"]))
        return found


# ---------------------------------------------------------------------------
# Deciding and scoring
# ---------------------------------------------------------------------------


def decide(
    pairs: Sequence[Pair],
    probabilities: Sequence[float],
    accounts: Iterable[Account],
    threshold: float,
    review_floor: float = 0.5,
) -> tuple[dict[str, str], int]:
    """Link the pairs at or above the threshold (and every rules `high`).

    The same conflict check as the rules keeps two accounts of one instance,
    or two accounts that talk, from being joined through others. Returns each
    account's person, and how many candidates are left for review: at least
    `review_floor`, not linked.
    """
    accounts = list(accounts)
    people = {a.key: a for a in accounts if not a.bot and a.kind != "source"}
    talks = {p.candidate.accounts for p in pairs if p.candidate.talk}
    suggestions = [
        Suggestion(
            p.candidate.accounts,
            "high" if p.candidate.rules == "high" or prob >= threshold else "low",
            prob,
            p.candidate.evidence,
        )
        for p, prob in zip(pairs, probabilities, strict=True)
        if p.candidate.rules == "high" or prob >= min(review_floor, threshold)
    ]
    checked, _ = identity._without_conflicts(  # pyright: ignore[reportPrivateUsage]
        suggestions, people, talks
    )
    groups = baseline._UnionFind()  # pyright: ignore[reportPrivateUsage]
    for account in accounts:
        groups.find(account.key)
    for s in checked:
        if s.confidence == "high":
            groups.union(*s.accounts)
    review = sum(1 for s in checked if s.confidence == "low")
    return {a.key: groups.find(a.key) for a in accounts}, review


def organizer(
    judge: Judge, threshold: float, review_floor: float = 0.5
) -> Callable[[Dataset], Prediction]:
    """A benchmark organizer that links what `judge` is confident about."""

    def organize(dataset: Dataset) -> Prediction:
        pairs = pairs_of(dataset)
        probabilities = judge(pairs)
        person_of, review = decide(
            pairs, probabilities, accounts_of(dataset), threshold, review_floor
        )
        rest = baseline.organize(dataset)
        return Prediction(
            person_of=person_of,
            groups_of=rest.groups_of,
            bots=rest.bots,
            organizer_tokens=0,
            suggestions=review,
        )

    return organize


def labels(dataset: Dataset, pairs: Sequence[Pair]) -> list[bool]:
    """Whether each pair is truly one person (from the dataset's truth)."""
    truth = dataset.truth.person_of
    return [
        truth.get(p.candidate.accounts[0]) == truth.get(p.candidate.accounts[1])
        and p.candidate.accounts[0] in truth
        for p in pairs
    ]


def brier(probabilities: Sequence[float], truth: Sequence[bool]) -> float:
    """Mean squared error of the probabilities: 0 is perfect, 0.25 a coin flip."""
    if not truth:
        return 0.0
    return sum(
        (p - float(y)) ** 2 for p, y in zip(probabilities, truth, strict=True)
    ) / len(truth)
