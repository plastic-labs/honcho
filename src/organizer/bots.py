"""Which accounts are bots and which sessions are noise: rules over names and posts.

Pure: no database and no model calls, so the server (`src/organizer/run.py`)
and the benchmark (`tests/bench/auto_workspaces/rules_identity.py`) run the
same rules on the same inputs.

A source's own bot flag already keeps a bot from being modeled. These rules
look for the bots a source doesn't flag, such as a webhook or an integration
posting through an ordinary account, and for sessions that are mostly bots.
Every suggestion waits for a person: flagging a person as a bot costs more
than missing a bot. An account whose person also has an account in another
source is never suggested on how it writes alone: issues filed from a shared
template open the same way, but a person who also chats or meets isn't a
bot. Its name still counts: an integration's accounts linked into one peer
are still flagged, and accepting that is refused until they're unlinked.

An account gets one signal from each family it shows:

- **name:** a word of its name or handle says it's automated (`bot`, `alert`,
  `webhook`, `feed`, ...), names a well-known integration (`sentry`,
  `grafana`, `dependabot`, ...), or it is named for a followed channel
  (`Some Server #announcements`).
- **templated:** at least 70% of its latest messages open the same way once
  numbers, links, ids, file paths, bold and code are blanked, and at most two
  other accounts of its source open messages that way: an opening many
  accounts share is the source's own framing, such as "Comment on PR #12:".
- **schedule:** its latest messages come at a fixed interval (every gap within
  10% of their mean, on average).
- **never replies:** others address it (3 or more messages, from 2 or more
  accounts) and it addresses no one. It counts only with another signal: an
  issue reporter looks the same.

The behavior signals need 5 or more messages. Two signals make a `high`
suggestion, and one makes a `low` one, apart from never replies alone, which
makes none.

A session is noisy when at least 80% of its records, and 10 or more, come from
bots: accounts the source flags, accounts a person accepted as bots, and
accounts these rules suggest at `high` that a person didn't dismiss. At 95%
and 20 records it is `high`.
"""

import re
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from src.organizer.identity import Account, Confidence, Evidence, Post, blocks, without

BOT_RULES_VERSION = 1

# How many of each account's latest messages the behavior signals read.
SAMPLE_MESSAGES = 20

MIN_MESSAGES = 5
TEMPLATE_SHARE = 0.7
# An opening this many accounts of a source use is the source's framing.
FRAMING_ACCOUNTS = 3
SCHEDULE_SPREAD = 0.1
ADDRESSED_MESSAGES = 3
ADDRESSED_BY = 2
NOISY_SHARE = 0.8
NOISY_RECORDS = 10
NOISY_HIGH_SHARE = 0.95
NOISY_HIGH_RECORDS = 20

AUTOMATED_WORDS = frozenset(
    {
        "alert",
        "alerting",
        "alerts",
        "automation",
        "bot",
        "bots",
        "cron",
        "feed",
        "notifications",
        "notifier",
        "rss",
        "webhook",
        "webhooks",
    }
)
# Well-known integrations that post as an account of their own.
INTEGRATIONS = frozenset(
    {
        "buildkite",
        "circleci",
        "codecov",
        "coderabbitai",
        "datadog",
        "dependabot",
        "dyno",
        "grafana",
        "ifttt",
        "jenkins",
        "mee6",
        "mergify",
        "midjourney",
        "netlify",
        "pagerduty",
        "readwise",
        "renovate",
        "sentry",
        "snyk",
        "sonarcloud",
        "statuspage",
        "vercel",
        "zapier",
    }
)

_WORD_BREAK = re.compile(r"([a-z])([A-Z])")
_NON_WORD = re.compile(r"[^a-z0-9]+")
_FOLLOWED_CHANNEL = re.compile(r"\s#[a-z][\w-]*$", re.IGNORECASE)
_URL = re.compile(r"<?https?://\S+>?", re.IGNORECASE)
_VARIABLE = re.compile(
    r"\S+/\S+"  # a path or a repository
    + r"|\*\*[^*]+\*\*"  # bold
    + r"|`[^`]+`"  # code
    + r"|\b[0-9a-f]{7,}\b"  # a hash or an id
    + r"|\b[\w.+-]+@[\w-]+\.[\w.]+\b"  # an email address
    + r"|\d+",
    re.IGNORECASE,
)
_OPENING_CHARS = 60
# How much of a line the patterns read. An opening is its first 60 characters
# once links and variables are blanked; the patterns cost the square of a long
# run of non-space characters, so they read no more of a line than an opening
# could come from.
_SKELETON_READ = 1_000


@dataclass(frozen=True)
class Finding:
    """An account that looks like a bot, or a session that looks like noise, and why."""

    subject: str
    """An account key, or a session's name."""
    confidence: Confidence
    score: float
    evidence: tuple[Evidence, ...]


def _words(*names: str | None) -> set[str]:
    words: set[str] = set()
    for name in names:
        if name:
            spaced = _WORD_BREAK.sub(r"\1 \2", name)
            words |= {w for w in _NON_WORD.split(spaced.casefold()) if w}
    return words


def _name_evidence(account: Account) -> Evidence | None:
    names = [*account.names, *((account.handle,) if account.handle else ())]
    words = _words(*names)
    if automated := sorted(words & AUTOMATED_WORDS):
        return Evidence(
            "bot_name", "medium", f"its name says it's automated: {automated[0]}"
        )
    if integration := sorted(words & INTEGRATIONS):
        return Evidence(
            "bot_name", "medium", f"named for an integration: {integration[0]}"
        )
    for name in names:
        if _FOLLOWED_CHANNEL.search(name):
            return Evidence(
                "bot_name", "medium", f"named for a followed channel: {name}"
            )
    return None


def _skeleton(line: str) -> str | None:
    """How a line opens: its first characters with links and variables blanked.

    None when how it opens is unknown. In a line longer than the patterns read,
    the cut can split a token or a bold or code span, which read whole would be
    one variable. The split token is left out. A backtick or `**` the patterns
    left standing, with another past the cut, may open a span that closes
    there: only what comes before it is the opening, and is unknown when it is
    shorter than one. So is what is left when it blanks to less than an opening
    (a link that long hides the text after it).
    """
    read = line[:_SKELETON_READ]
    cut = len(line) > _SKELETON_READ
    if cut and not line[_SKELETON_READ].isspace():
        end = len(read)
        while end and not read[end - 1].isspace():
            end -= 1
        read = read[:end]
    blanked = _VARIABLE.sub("#", _URL.sub("<url>", read.casefold()))
    if cut:
        past = line[len(read) :]
        opens = [
            blanked.find(marker)
            for marker in ("`", "**")
            if marker in blanked and marker in past
        ]
        if opens:
            blanked = blanked[: min(opens)]
    opening = " ".join(blanked.split())[:_OPENING_CHARS]
    if cut and len(opening) < _OPENING_CHARS:
        return None
    return opening


def _lines(text: str) -> list[str]:
    return [
        line.strip()
        for line in without(
            text, blocks(text, "<details>", "</details>", ignore_case=True)
        ).splitlines()
        if line.strip()
    ]


def _openings(
    samples: Mapping[str, Sequence[Post]], sources: Mapping[str, str]
) -> dict[str, list[str | None]]:
    """Each account's messages by how they open, skipping the source's framing.

    A message opens with its first line, or its second when many accounts of
    the source open with the first (a connector's "Comment on PR #12:").
    """
    users: defaultdict[tuple[str, str], set[str]] = defaultdict(set)
    lines = {key: [_lines(p.text)[:2] for p in posts] for key, posts in samples.items()}
    for key, messages in lines.items():
        for first in messages:
            for line in first:
                if (skeleton := _skeleton(line)) is not None:
                    users[(sources.get(key, ""), skeleton)].add(key)
    openings: dict[str, list[str | None]] = {}
    for key, messages in lines.items():
        source = sources.get(key, "")
        found: list[str | None] = []
        for first in messages:
            opening = None
            for line in first:
                skeleton = _skeleton(line)
                if skeleton is None:
                    # Unknown, so neither the source's framing nor an opening.
                    break
                if len(users[(source, skeleton)] - {key}) < FRAMING_ACCOUNTS:
                    opening = skeleton
                    break
            found.append(opening)
        openings[key] = found
    return openings


def _templated(openings: Sequence[str | None]) -> Evidence | None:
    if len(openings) < MIN_MESSAGES:
        return None
    counted = Counter(o for o in openings if o)
    if not counted:
        return None
    opening, n = counted.most_common(1)[0]
    share = n / len(openings)
    if share < TEMPLATE_SHARE:
        return None
    return Evidence(
        "templated",
        "strong" if share >= 0.9 else "medium",
        f"{n} of its latest {len(openings)} messages open the same way: “{opening}”",
    )


def _interval(seconds: float) -> str:
    if seconds < 3600:
        return f"{round(seconds / 60)} minutes"
    if seconds < 2 * 86400:
        return f"{round(seconds / 3600)} hours"
    return f"{round(seconds / 86400)} days"


def _schedule(posts: Sequence[Post]) -> Evidence | None:
    times = sorted(p.at for p in posts)
    gaps = [
        seconds
        for a, b in zip(times, times[1:], strict=False)
        if (seconds := (b - a).total_seconds()) > 0
    ]
    if len(gaps) < MIN_MESSAGES:
        return None
    mean = statistics.mean(gaps)
    if statistics.pstdev(gaps) / mean >= SCHEDULE_SPREAD:
        return None
    return Evidence(
        "schedule",
        "medium",
        f"its latest {len(times)} messages came about every {_interval(mean)}",
    )


def people_in_other_sources(accounts: Iterable[Account]) -> set[str]:
    """Accounts on a person who also has an account in another source.

    `find_bots` suggests them only when the name says they're automated.
    """
    sources: defaultdict[str, set[str]] = defaultdict(set)
    accounts = list(accounts)
    for account in accounts:
        if account.peer is not None:
            sources[account.peer].add(account.source)
    return {a.key for a in accounts if a.peer is not None and len(sources[a.peer]) > 1}


def find_bots(
    accounts: Iterable[Account],
    posts: Iterable[Post],
    samples: Mapping[str, Sequence[Post]],
    excluded_peers: Iterable[str] = (),
) -> list[Finding]:
    """Accounts that look like bots the source didn't flag, strongest first.

    `posts` are all the records, for who addresses whom; `samples` are each
    account's latest messages with their full text. An account the source
    flags, an explicit or source peer, and an account whose person is already
    excluded from modeling get no suggestion, nor does an account whose person
    has an account in another source unless its name says it's automated.
    """
    accounts = list(accounts)
    excluded = set(excluded_peers)
    candidates = {
        a.key: a
        for a in accounts
        if not a.bot
        and a.linkable
        and a.kind in ("external", "provisional")
        and (a.peer is None or a.peer not in excluded)
    }
    elsewhere = people_in_other_sources(accounts)
    written: Counter[str] = Counter()
    addressing: set[str] = set()
    addressed: Counter[str] = Counter()
    addressed_by: defaultdict[str, set[str]] = defaultdict(set)
    for post in posts:
        written[post.author] += 1
        if post.participants:
            addressing.add(post.author)
        for other in set(post.participants) - {post.author}:
            addressed[other] += 1
            addressed_by[other].add(post.author)
    openings = _openings(
        {k: v for k, v in samples.items() if k in candidates},
        {a.key: a.source for a in accounts},
    )

    findings: list[Finding] = []
    for key, account in candidates.items():
        sample = samples.get(key, ())
        behavior = [
            e
            for e in (
                _templated(openings.get(key, [])),
                _schedule(sample) if len(sample) > MIN_MESSAGES else None,
            )
            if e is not None
        ]
        if (
            written[key] >= MIN_MESSAGES
            and key not in addressing
            and addressed[key] >= ADDRESSED_MESSAGES
            and len(addressed_by[key]) >= ADDRESSED_BY
        ):
            behavior.append(
                Evidence(
                    "never_replies",
                    "weak",
                    f"{addressed[key]} messages from {len(addressed_by[key])} others"
                    + " address it, and it addresses no one",
                )
            )
        name = _name_evidence(account)
        if name is None and key in elsewhere:
            continue
        evidence = (*((name,) if name else ()), *behavior)
        if not evidence or [e.signal for e in evidence] == ["never_replies"]:
            continue
        confidence: Confidence = (
            "high" if (name and behavior) or len(behavior) >= 2 else "low"
        )
        score = sum(0.5 if e.signal == "never_replies" else 1.0 for e in evidence)
        findings.append(Finding(key, confidence, score, evidence))
    return sorted(findings, key=lambda f: (-f.score, f.subject))


def noisy_sessions(
    sessions: Mapping[str, bool],
    posts: Iterable[Post],
    bots: Iterable[str],
) -> list[Finding]:
    """Sessions whose records come mostly from bots, strongest first.

    `sessions` maps each imported session to whether it is modeled now: one
    already excluded gets no suggestion. `bots` are the author keys to count
    as bots.
    """
    bot_keys = set(bots)
    records: Counter[str] = Counter()
    by_bots: Counter[str] = Counter()
    for post in posts:
        if post.session is None:
            continue
        records[post.session] += 1
        if post.author in bot_keys:
            by_bots[post.session] += 1
    findings: list[Finding] = []
    for session, modeled in sessions.items():
        n, k = records[session], by_bots[session]
        if not modeled or n < NOISY_RECORDS or k / n < NOISY_SHARE:
            continue
        high = n >= NOISY_HIGH_RECORDS and k / n >= NOISY_HIGH_SHARE
        evidence = Evidence(
            "mostly_bots",
            "strong" if high else "medium",
            f"{k} of its {n} records come from bots",
        )
        findings.append(Finding(session, "high" if high else "low", k / n, (evidence,)))
    return sorted(findings, key=lambda f: (-f.score, f.subject))
