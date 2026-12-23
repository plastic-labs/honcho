"""Which accounts are one person: rules over names, emails and what people write.

Pure: no database and no model calls, so the server (`crud.ingest_suggestions`)
and the benchmark (`tests/bench/auto_workspaces/rules_identity.py`) run the
same rules on the same inputs.

A pair of accounts gets at most one level of evidence from each family:

- **email:** the same email digest (strong).
- **names:** two different names agree, one of them specific (strong); one
  specific name agrees, or a handle matches an initial and surname, or two
  handles share a stem (medium); only a short or common name, a first or last
  name, or the start of a name agrees (weak). A name, stem or initial and
  surname is specific when it has at least 6 characters and no two people
  hold it in one source: full names repeat as much as first names do, and a
  person has one account per source. People, not accounts, are counted:
  accounts already on one peer, or with the same email, count once. An explicit peer ID equal to an account's username,
  case and all, is strong.
- **shared work:** one account links, in another source, to records the other
  created there, within 6 hours of their creation: two or more distinct
  records (strong), or one, or links later on (weak).
- **self-reference:** one account gives the other's handle as its own, in a
  form that names the writer, the other's source and the handle together:
  "I'm on GitHub as alexdev", "my GitHub username is alexdev", "I'm alexdev
  on GitHub", "alexdev on GitHub is me" (strong). Negated sentences, quoted
  lines, code and injected system reminders don't count.

A `high` suggestion has evidence a person can accept at a glance: an email, a
self-reference, two agreeing names, a specific name plus shared work, or a
rare first name plus strong shared work. A `low` one needs a closer look;
the organizer's roster call (`roster.py`) can make one `high`, and finds pairs
the rules never compared. Nothing is applied here.

What keeps two people apart:

- A handle alone is never enough: a username is unique only on its own
  platform, so two people can hold the same one on two platforms.
- Two accounts in one source instance are usually two people. They are
  suggested only on an email or a self-reference.
- Shared work alone is never enough: someone who posts a colleague's pull
  requests links to work that isn't theirs.
- No transitive merging: accepting every `high` suggestion, together with the
  links that already exist, must not put two accounts of one source instance
  on one person without direct evidence between them, nor two accounts that
  talk to each other. Suggestions that would are `low`.
"""

import datetime
import functools
import hashlib
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import combinations, product
from typing import Literal
from urllib.parse import urlsplit, urlunsplit

RULES_VERSION = 1

Confidence = Literal["high", "low"]
# What made a suggestion: the rules, or a model (`roster`, `judge`).
Stage = Literal["rules", "model"]
Signal = Literal[
    "email",
    "names",
    "shared_work",
    "self_reference",
    "conflict",
    "model",
    "bot_name",
    "templated",
    "schedule",
    "never_replies",
    "mostly_bots",
]
Level = Literal["strong", "medium", "weak"]
AccountKind = Literal["external", "provisional", "explicit", "source"]

# How soon after a record was created a link to it counts as sharing your own work.
FRESH = datetime.timedelta(hours=6)

# A name held by more people than this tells nobody apart; it proposes no pairs.
MAX_BLOCK = 50

# The most account pairs one name block may propose.
MAX_BLOCK_PAIRS = MAX_BLOCK * (MAX_BLOCK - 1) // 2

# An address held by more accounts than this is shared (a team inbox, a noreply
# address), not one person's: it counts as no evidence and proposes no pairs.
MAX_EMAIL_BLOCK = 3

_WEIGHT: dict[tuple[Signal, Level], float] = {
    ("email", "strong"): 4.0,
    ("self_reference", "strong"): 3.0,
    ("names", "strong"): 3.0,
    ("names", "medium"): 2.0,
    ("names", "weak"): 0.5,
    ("shared_work", "strong"): 2.0,
    ("shared_work", "weak"): 1.0,
    ("model", "strong"): 2.0,
    ("model", "weak"): 0.5,
}


@dataclass(frozen=True)
class Account:
    """One account in one source, and what is known about it."""

    key: str
    source: str
    instance: str
    kind: AccountKind = "external"
    names: tuple[str, ...] = ()
    """Display name first, then the other names it goes by."""
    handle: str | None = None
    """Its username in the source; for an explicit peer, the peer ID."""
    email_digest: str | None = None
    bot: bool = False
    linkable: bool = True
    """False for an account the source says must never be linked (a meeting
    room's voices): it is still modeled, but never linked with anyone."""
    peer: str | None = None
    """The peer it maps to now: accounts on one peer are already one person."""


@dataclass(frozen=True)
class Post:
    """One record, by its author: what it says and what it points at."""

    author: str
    at: datetime.datetime
    text: str = ""
    url: str | None = None
    """The record's own address in its source, such as a pull request's URL."""
    participants: tuple[str, ...] = ()
    """Accounts it addresses, mentions or replies to."""
    session: str | None = None
    """The session it was imported into."""


@dataclass(frozen=True)
class Evidence:
    signal: Signal
    level: Level
    detail: str
    rare: bool = False
    """A weak name that no third account holds: rare enough to back strong shared work."""


@dataclass(frozen=True)
class Suggestion:
    """Two accounts that look like one person, and why."""

    accounts: tuple[str, str]
    confidence: Confidence
    score: float
    evidence: tuple[Evidence, ...]
    stage: Stage = "rules"
    tokens: int = 0
    """The model tokens it cost: 0 for the rules."""


@dataclass(frozen=True)
class Judgment:
    """A pair the roster call grouped as one person, with its reason."""

    reason: str
    tokens: int = 0


@dataclass(frozen=True)
class Candidate:
    """Two accounts the rules compared, and everything they found."""

    accounts: tuple[str, str]
    evidence: tuple[Evidence, ...]
    rules: Confidence | None
    """What the rules alone make of the pair: None when they suggest nothing."""
    score: float
    same_instance: bool
    talk: bool
    """The two accounts address or reply to each other."""


def email_digest(tenant_id: str, workspace_name: str, email: str) -> str:
    """What ingest keeps of an email address: a digest scoped to one workspace.

    The address is trimmed and casefolded first, so `Alex@Example.com ` and
    `alex@example.com` match. The tenant and workspace go into the digest, so the
    same address digests differently in two workspaces and digests can't be
    compared across them. It isn't keyed with a secret, so someone who can
    read it can check a guessed address against it. `v1` names the scheme, so
    it can change later.
    """
    scope = f"{len(tenant_id)}:{tenant_id}:{len(workspace_name)}:{workspace_name}"
    value = f"honcho-ingest-email:v1:{scope}:{email.strip().casefold()}"
    # surrogatepass: never raise, so an address can't reach an error report.
    return hashlib.sha256(value.encode("utf-8", "surrogatepass")).hexdigest()


# ---------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------

_WORD = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|[0-9]+|[^\W\d_]+")
_TRAILING = re.compile(r"[\d_.\-]+$")


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()


def normalize(name: str) -> str:
    """A name with case, accents, spaces and punctuation removed."""
    return re.sub(r"[\W_]+", "", _fold(name))


def _tokens(name: str) -> list[str]:
    """A name's words, split on spaces, punctuation and case changes."""
    return [_fold(w) for w in _WORD.findall(name)]


def _full_name(name: str) -> bool:
    """At least two words of two or more letters: "David Braun", not "Alex N."."""
    words = [w for w in re.split(r"[\s._-]+", name.strip()) if w]
    return len(words) >= 2 and all(sum(c.isalpha() for c in w) >= 2 for w in words)


def _stem(name: str) -> str:
    """A handle without its trailing digits: "bubjafrig422" → "bubjafrig"."""
    return normalize(_TRAILING.sub("", name.strip()))


def _initial_surname(name: str) -> str | None:
    """ "Vineeth Voruganti" → "vvoruganti"; None unless it is a full name."""
    if not _full_name(name):
        return None
    words = [w for w in _tokens(name) if w.isalpha()]
    return normalize(words[0][0] + words[-1]) if len(words) >= 2 else None


def _all_names(account: Account) -> list[str]:
    names = list(account.names)
    if account.handle:
        names.append(account.handle)
    return [n for n in names if n and n.strip()]


def _name_values(account: Account) -> set[str]:
    """Every normalized form of an account's names: whole, stem, initial and surname."""
    values: set[str] = set()
    for name in _all_names(account):
        values.update({normalize(name), _stem(name), _initial_surname(name) or ""})
    return values - {""}


def _words(account: Account) -> set[str]:
    """The words of an account's names that can stand for a first or last name."""
    return {
        t
        for n in _all_names(account)
        for t in _tokens(n)
        if t.isalpha() and len(t) >= 4
    }


@dataclass(frozen=True)
class _NameIndex:
    """How many people hold each name form and word: a pair's own, or common."""

    counts: Counter[str]
    words: Counter[str]
    crowded: frozenset[str]
    """Name forms two people hold in one source instance."""

    def distinctive(self, value: str) -> bool:
        """At least 6 characters, not all digits, and no two people of one source hold it.

        A person has one account per source, so one holder per source can be one
        person; two in one source are two people, and the name is common.
        """
        return len(value) >= 6 and not value.isdigit() and value not in self.crowded

    def rare(self, *values: str) -> bool:
        """Every value held by at most two people, as a name form or a word."""
        return all(self.counts[v] <= 2 and self.words[v] <= 2 for v in values)


def _name_evidence(a: Account, b: Account, index: _NameIndex) -> Evidence | None:
    if (a.kind == "explicit") != (b.kind == "explicit"):
        explicit, other = (a, b) if a.kind == "explicit" else (b, a)
        if other.handle and other.handle == explicit.handle:
            return Evidence(
                "names",
                "strong",
                f"the peer ID {explicit.handle} is their {other.source} username",
            )
    a_names, b_names = _all_names(a), _all_names(b)
    a_norm = {normalize(n) for n in a_names} - {""}
    b_norm = {normalize(n) for n in b_names} - {""}
    same = a_norm & b_norm
    # A full name or a long handle is specific only when no third account has it:
    # common names repeat, and a full name is no exception.
    specific = {s for s in same if index.distinctive(s)}
    shown = ", ".join(sorted(same))
    if len(same) >= 2 and specific:
        return Evidence("names", "strong", f"same names: {shown}")
    if specific:
        return Evidence("names", "medium", f"same name: {shown}")

    a_stems = {_stem(n) for n in a_names} - {""}
    b_stems = {_stem(n) for n in b_names} - {""}
    a_initials = {i for n in a_names if (i := _initial_surname(n))}
    b_initials = {i for n in b_names if (i := _initial_surname(n))}
    for x, y in ((a_initials, b_norm | b_stems), (b_initials, a_norm | a_stems)):
        if hit := sorted(v for v in x & y if index.distinctive(v)):
            return Evidence("names", "medium", f"initial and surname match: {hit[0]}")
    stems = {s for s in a_stems & b_stems if index.distinctive(s)}
    if stems:
        return Evidence("names", "medium", f"same handle stem: {sorted(stems)[0]}")

    if same:
        return Evidence(
            "names", "weak", f"same short name: {shown}", rare=index.rare(*same)
        )
    a_words, b_words = _words(a), _words(b)
    if shared := sorted(a_words & b_words):
        return Evidence(
            "names",
            "weak",
            f"same first or last name: {shared[0]}",
            rare=index.rare(shared[0]),
        )
    for x in sorted(a_words):
        for y in sorted(b_words):
            if x.startswith(y) or y.startswith(x):
                return Evidence(
                    "names",
                    "weak",
                    f"one name starts the other: {x}, {y}",
                    rare=index.rare(x, y),
                )
    return None


def _name_keys(account: Account) -> set[str]:
    """Blocking keys: accounts sharing one are compared."""
    keys: set[str] = set()
    for name in _all_names(account):
        if value := normalize(name):
            keys.add("n:" + value)
        if (stem := _stem(name)) and len(stem) >= 4:
            keys.add("n:" + stem)
        if initials := _initial_surname(name):
            keys.add("n:" + initials)
        keys.update("t:" + t for t in _tokens(name) if t.isalpha() and len(t) >= 4)
    return keys


# ---------------------------------------------------------------------------
# What a person wrote themselves
# ---------------------------------------------------------------------------

_REMINDER_OPEN = "<system-reminder>"
_REMINDER_CLOSE = "</system-reminder>"
# The Discord connector puts a forward's text after this line, under the
# forwarder's name; Discord doesn't say who wrote the original.
_FORWARDED = re.compile(r"^\[forwarded message\]$", re.MULTILINE)
_FENCED = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE = re.compile(r"`[^`\n]*`")


_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


def blocks(
    text: str, opening: str, closing: str, *, ignore_case: bool = False
) -> list[tuple[int, int]]:
    """The spans of the text's blocks, each an opening tag through the next
    closing tag, found in one pass. An opening tag with no closing tag after it
    is text like any other, and so is every opening tag after that one.

    `ignore_case` matches ASCII letters in either case; the tags are ASCII.
    """
    if ignore_case:
        text = text.translate(_ASCII_LOWER)
        opening, closing = opening.lower(), closing.lower()
    spans: list[tuple[int, int]] = []
    start = text.find(opening)
    while start != -1:
        close = text.find(closing, start + len(opening))
        if close == -1:
            break
        end = close + len(closing)
        spans.append((start, end))
        start = text.find(opening, end)
    return spans


def without(text: str, spans: Iterable[tuple[int, int]]) -> str:
    """The text with each span replaced by a space."""
    kept: list[str] = []
    at = 0
    for start, end in spans:
        kept += [text[at:start], " "]
        at = end
    return "".join([*kept, text[at:]])


def own_words(text: str) -> str:
    """The writer's own text: no forwards, quoted lines, code or system reminders."""
    # A marker inside a code block or a reminder is quoted text, not a forward.
    reminders = blocks(text, _REMINDER_OPEN, _REMINDER_CLOSE)
    quoted = [*reminders, *(m.span() for m in _FENCED.finditer(text))]
    for marker in _FORWARDED.finditer(text):
        if not any(start <= marker.start() < end for start, end in quoted):
            text = text[: marker.start()]
            reminders = [(s, e) for s, e in reminders if e <= marker.start()]
            break
    text = _FENCED.sub(" ", without(text, reminders))
    text = _INLINE_CODE.sub(" ", text)
    return "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith(">")
    )


# ---------------------------------------------------------------------------
# Shared work
# ---------------------------------------------------------------------------

_URL = re.compile(r"https?://[^\s<>()\[\]{}\"'`|]+", re.IGNORECASE)


def normalize_url(url: str) -> str | None:
    """A URL without its query or trailing slash; scheme and host lowercased.

    The fragment stays: on GitHub it names a comment inside a pull request.
    """
    try:
        parts = urlsplit(url.strip().rstrip(".,;:!?)>]"))
    except ValueError:
        return None
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        return None
    path = parts.path.rstrip("/")
    return urlunsplit(("https", parts.netloc.lower(), path, "", parts.fragment))


def _addresses(url: str) -> Iterator[str]:
    """The URL, then up to two path segments shorter.

    A link to a pull request's `/files` page is the pull request's. A link
    with a fragment names one item, such as a comment: it is that item's or
    no one's, never the page's author's.
    """
    yield url
    if "#" in url:
        return
    base = url
    for _ in range(2):
        head = base.rpartition("/")[0]
        if head.count("/") < 3:
            return
        base = head
        yield base


def _shared_work(
    accounts: Mapping[str, Account], posts: Sequence[Post]
) -> dict[tuple[str, str], tuple[int, int]]:
    """(sharer, owner) → (distinct records of the owner linked, of them within FRESH)."""
    owners: dict[str, tuple[datetime.datetime, str]] = {}
    for post in posts:
        url = normalize_url(post.url) if post.url else None
        if url and (url not in owners or post.at < owners[url][0]):
            owners[url] = (post.at, post.author)
    linked: dict[tuple[str, str], dict[str, bool]] = defaultdict(dict)
    for post in posts:
        sharer = accounts.get(post.author)
        if sharer is None or not post.text:
            continue
        for match in _URL.finditer(own_words(post.text)):
            url = normalize_url(match.group(0))
            if url is None:
                continue
            address = next((u for u in _addresses(url) if u in owners), None)
            if address is None:
                continue
            created, owner = owners[address]
            owned = accounts.get(owner)
            if owner == post.author or owned is None or owned.source == sharer.source:
                continue
            fresh = datetime.timedelta(0) <= post.at - created <= FRESH
            seen = linked[(post.author, owner)]
            seen[address] = seen.get(address, False) or fresh
    return {pair: (len(seen), sum(seen.values())) for pair, seen in linked.items()}


# ---------------------------------------------------------------------------
# Self-reference
# ---------------------------------------------------------------------------

_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
_ACCOUNT_WORDS = r"(?:account|handle|username|user\s*name|login|name|id)"
_NEGATION = re.compile(r"\b(?:not|never|no\s+longer)\b|n't\b", re.IGNORECASE)
# The end of a handle: no handle character follows. A dot counts only when more
# of a handle follows it (`alex.dev`), so a sentence's full stop still ends one.
_HANDLE_END = r"(?![\w-]|\.\w)"


# A self-claim is one short sentence. A longer one, or one naming more handles
# than this, is a list or pasted text, and is not read as a claim: it would cost
# a search over the whole sentence for every handle it names.
MAX_CLAIM_SENTENCE = 2_000
MAX_CLAIM_HANDLES = 20


@functools.lru_cache(maxsize=4096)
def _claim(handle: str, source: str) -> re.Pattern[str]:
    """The forms that give `handle` on `source` as the writer's own, as one pattern.

    Only forms that name the writer and the account together: "My friend Bob is
    on GitHub as bobdev" says nothing about the writer. A negated sentence ("I'm
    not on GitHub as bobdev") is never read as a claim (`_self_references`).
    """
    h = r"@?" + re.escape(handle) + _HANDLE_END
    s = re.escape(source)
    return re.compile(
        "|".join(
            (
                # "I'm on GitHub as alexdev", "I am on GitHub as alexdev"
                rf"\bi(?:'m|\s+am)\s+(?:on|at|in)\s+{s}\s+as\s+{h}",
                # "my GitHub (username) is alexdev", "my GitHub: alexdev"
                rf"\bmy\s+{s}(?:\s+{_ACCOUNT_WORDS})?\s*(?:is|:|=)\s*{h}",
                # "I'm alexdev on GitHub", "I am alexdev on GitHub"
                rf"\bi(?:'m|\s+am)\s+{h}\s+(?:on|at|in)\s+{s}\b",
                # "alexdev on GitHub is me"
                rf"(?<![\w@]){h}\s+(?:on|at|in)\s+{s}\s+is\s+me\b",
            )
        ),
        re.IGNORECASE,
    )


def _self_references(
    accounts: Mapping[str, Account], posts: Sequence[Post]
) -> dict[tuple[str, str], int]:
    """(writer, account) → sentences where the writer gives that handle as theirs."""
    by_handle: dict[str, list[Account]] = defaultdict(list)
    for account in accounts.values():
        if account.handle and len(account.handle) >= 4 and account.kind == "external":
            by_handle[account.handle.casefold()].append(account)
    if not by_handle:
        return {}
    alternatives = sorted(by_handle, key=len, reverse=True)
    pattern = re.compile(
        r"(?<![\w./-])@?("
        + "|".join(map(re.escape, alternatives))
        + r")"
        + _HANDLE_END,
        re.IGNORECASE,
    )
    found: Counter[tuple[str, str]] = Counter()
    for post in posts:
        writer = accounts.get(post.author)
        if writer is None or not post.text or not pattern.search(post.text):
            continue
        for sentence in _SENTENCE.split(own_words(post.text)):
            if len(sentence) > MAX_CLAIM_SENTENCE:
                continue
            # Each handle the sentence names, once, however often it names it.
            named = dict.fromkeys(
                m.group(1).casefold() for m in pattern.finditer(sentence)
            )
            if not named or len(named) > MAX_CLAIM_HANDLES:
                continue
            if _NEGATION.search(sentence):
                continue
            for handle in named:
                for account in by_handle[handle]:
                    if account.key != writer.key and _claim(
                        account.handle or "", account.source
                    ).search(sentence):
                        found[(writer.key, account.key)] += 1
    return dict(found)


# ---------------------------------------------------------------------------
# Pairs, confidence and consistency
# ---------------------------------------------------------------------------


def _instance(account: Account) -> tuple[str, str]:
    return (account.source, account.instance)


def _confidence(evidence: Sequence[Evidence]) -> Confidence | None:
    level: dict[Signal, Level] = {e.signal: e.level for e in evidence}
    names, work = level.get("names"), level.get("shared_work")
    rare_name = any(e.signal == "names" and e.rare for e in evidence)
    if "email" in level or "self_reference" in level or names == "strong":
        return "high"
    if names == "medium" and work is not None:
        return "high"
    # A rare first name and a habit of linking your own work right away: a
    # colleague who posts your pull requests rarely has your first name too.
    if names == "weak" and rare_name and work == "strong":
        return "high"
    if names == "medium" or work == "strong" or (names == "weak" and work):
        return "low"
    return None


def known_people(
    accounts: Iterable[Account], dismissed: Iterable[tuple[str, str]] = ()
) -> dict[str, str]:
    """Each person's account, keyed to one account standing for its person.

    Accounts already on one peer are one person, and so are accounts with the
    same email: not an address shared by more than `MAX_EMAIL_BLOCK`
    accounts, such as a team inbox, nor one held by two accounts a person said
    are two people (`dismissed`). Bots and source accounts are left out.
    """
    people = [a for a in accounts if not a.bot and a.linkable and a.kind != "source"]
    shared = {
        digest
        for digest, n in Counter(
            a.email_digest for a in people if a.email_digest
        ).items()
        if n > MAX_EMAIL_BLOCK
    }
    email_of = {a.key: a.email_digest for a in people if a.email_digest}
    for x, y in dismissed:
        if (digest := email_of.get(x)) is not None and digest == email_of.get(y):
            shared.add(digest)
    groups = _Groups()
    first: dict[str, str] = {}
    for account in people:
        groups.find(account.key)
        keys = [f"peer:{account.peer}"] if account.peer else []
        if account.email_digest and account.email_digest not in shared:
            keys.append(f"email:{account.email_digest}")
        for key in keys:
            if key in first:
                groups.union(first[key], account.key)
            else:
                first[key] = account.key
    return {a.key: groups.find(a.key) for a in people}


class _Groups:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x: str, y: str) -> None:
        rx, ry = self.find(x), self.find(y)
        if rx != ry:
            self.parent[max(rx, ry)] = min(rx, ry)


def _without_conflicts(
    suggestions: list[Suggestion],
    accounts: Mapping[str, Account],
    talks: set[tuple[str, str]],
    retained: Iterable[tuple[str, str]] = (),
    apart: Mapping[tuple[str, str], str] | None = None,
) -> tuple[list[Suggestion], dict[tuple[str, str], str]]:
    """Make `low` every `high` suggestion of a group accepting them would break.

    The group is what accepting every `high` suggestion would make, the ones
    made now and the `retained` ones still open from earlier, together with
    the accounts that already share a peer. It breaks when it would hold two
    accounts of one source instance with no direct `high` suggestion or shared
    peer between them, two accounts that talk to each other, or two accounts
    known to be two people (`apart`: each pair with who found that).

    Returns the suggestions made now, and the retained pairs that must drop to
    `low` too, with why.
    """
    made = {s.accounts for s in suggestions}
    kept = {
        pair
        for pair in retained
        if pair[0] in accounts and pair[1] in accounts and pair not in made
    }
    direct = {s.accounts for s in suggestions if s.confidence == "high"} | kept
    groups = _Groups()
    by_peer: dict[str, list[str]] = defaultdict(list)
    for key, account in accounts.items():
        if account.peer is not None:
            by_peer[account.peer].append(key)
    for keys in by_peer.values():
        for other in keys[1:]:
            groups.union(keys[0], other)
    for a, b in direct:
        groups.union(a, b)

    def joined(x: str, y: str) -> bool:
        pair = (min(x, y), max(x, y))
        px, py = accounts[x].peer, accounts[y].peer
        return pair in direct or (px is not None and px == py)

    members: dict[str, list[str]] = defaultdict(list)
    for key in {k for pair in direct for k in pair}:
        members[groups.find(key)] = []
    for key in accounts:
        root = groups.find(key)
        if root in members:
            members[root].append(key)
    known_apart = apart or {}
    broken: dict[str, str] = {}
    for root, keys in members.items():
        for x, y in combinations(sorted(keys), 2):
            if (who := known_apart.get((x, y))) is not None and not joined(x, y):
                broken[root] = f"it would join two accounts {who} are two people"
                break
            if (x, y) in talks:
                broken[root] = "two of the accounts it would join talk to each other"
                break
            if _instance(accounts[x]) == _instance(accounts[y]) and not joined(x, y):
                broken[root] = (
                    f"it would join two {accounts[x].source} accounts with nothing"
                    + " linking them directly"
                )
                break
    if not broken:
        return suggestions, {}
    demoted = {
        pair: broken[groups.find(pair[0])]
        for pair in kept
        if groups.find(pair[0]) in broken
    }
    return [
        replace(
            s,
            confidence="low",
            evidence=(*s.evidence, Evidence("conflict", "strong", reason)),
        )
        if s.confidence == "high" and (reason := broken.get(groups.find(s.accounts[0])))
        else s
        for s in suggestions
    ], demoted


def suggest(accounts: Iterable[Account], posts: Iterable[Post]) -> list[Suggestion]:
    """Pairs of accounts that look like one person, best first."""
    return suggest_with(accounts, posts, retained=())[0]


def suggest_with(
    accounts: Iterable[Account],
    posts: Iterable[Post],
    retained: Iterable[tuple[str, str]],
    dismissed: Iterable[tuple[str, str]] = (),
) -> tuple[list[Suggestion], dict[tuple[str, str], str]]:
    """`suggest`, checked against the `high` pairs still open from earlier.

    Pairs a person `dismissed` are left out, so they neither come back nor
    hold other suggestions to `low` in the conflict check. Returns the
    suggestions, best first, and the retained pairs that would now join two
    people (each with why): they must drop to `low` as well. Each retained or
    dismissed pair is its two account keys in sorted order.
    """
    return suggest_from(compare(accounts, posts, dismissed), retained)


@dataclass(frozen=True)
class Comparison:
    """The rules' comparison of a workspace's accounts."""

    candidates: list[Candidate]
    """Every pair compared, with what the rules found, before the conflict check."""
    people: dict[str, Account]
    talks: set[tuple[str, str]]
    """Pairs of accounts that address or reply to each other."""
    dismissed: frozenset[tuple[str, str]] = frozenset()
    """Pairs a person said are two people."""


def compare(
    accounts: Iterable[Account],
    posts: Iterable[Post],
    dismissed: Iterable[tuple[str, str]] = (),
) -> Comparison:
    """Compare the accounts. Pairs on one peer already, and pairs a person
    `dismissed`, aren't compared."""
    dismissed = frozenset(dismissed)
    found, people, talks = _compare(accounts, posts, dismissed)
    return Comparison(found, people, talks, dismissed)


def candidates(
    accounts: Iterable[Account],
    posts: Iterable[Post],
    dismissed: Iterable[tuple[str, str]] = (),
) -> list[Candidate]:
    """Every pair the rules compare: the ones they make `high` or `low`, and the
    ones they leave out (`rules` is None)."""
    return compare(accounts, posts, dismissed).candidates


def _model_suggestion(
    pair: tuple[str, str],
    judgment: Judgment,
    evidence: tuple[Evidence, ...],
    score: float,
    same_instance: Account | None,
) -> Suggestion:
    """A pair the model grouped: `high`, except two accounts of one source
    instance (`same_instance`), which a model alone never makes `high`: a person
    decides those."""
    noted = (*evidence, Evidence("model", "strong", judgment.reason))
    confidence: Confidence = "high"
    if same_instance is not None:
        confidence = "low"
        noted = (
            *noted,
            Evidence(
                "conflict",
                "strong",
                f"two {same_instance.source} accounts: a person decides",
            ),
        )
    return Suggestion(
        pair,
        confidence,
        score + _WEIGHT[("model", "strong")],
        noted,
        stage="model",
        tokens=judgment.tokens,
    )


def suggest_from(
    comparison: Comparison,
    retained: Iterable[tuple[str, str]] = (),
    judgments: Mapping[tuple[str, str], Judgment] | None = None,
) -> tuple[list[Suggestion], dict[tuple[str, str], str]]:
    """The suggestions from a comparison, best first, after the conflict check.

    A pair the model grouped is `high` unless the rules already make it so: one
    they left at `low` or left out, or one they never compared (a pair the
    roster found). Two accounts of one source instance stay `low`. Model `high`
    suggestions take part in the conflict check like the rules' own, so a pair a
    person dismissed can't be joined through other accounts either: the check
    makes `low` the suggestions that would. Returns the suggestions and the
    `retained` pairs that must drop to `low`.
    """
    judged = judgments or {}
    people = comparison.people
    suggestions: list[Suggestion] = []
    compared: set[tuple[str, str]] = set()
    for c in comparison.candidates:
        compared.add(c.accounts)
        judgment = judged.get(c.accounts) if c.rules != "high" else None
        if judgment is None:
            if c.rules is not None:
                suggestions.append(Suggestion(c.accounts, c.rules, c.score, c.evidence))
            continue
        suggestions.append(
            _model_suggestion(
                c.accounts,
                judgment,
                c.evidence,
                c.score,
                people[c.accounts[0]] if c.same_instance else None,
            )
        )
    for pair, judgment in sorted(judged.items()):
        if pair in compared or pair in comparison.dismissed:
            continue
        a, b = people.get(pair[0]), people.get(pair[1])
        if a is None or b is None or (a.peer is not None and a.peer == b.peer):
            continue
        suggestions.append(
            _model_suggestion(
                pair, judgment, (), 0.0, a if _instance(a) == _instance(b) else None
            )
        )
    apart = dict.fromkeys(comparison.dismissed, "a person said")
    suggestions, demoted = _without_conflicts(
        suggestions, comparison.people, comparison.talks, list(retained), apart
    )
    return sorted(suggestions, key=lambda s: (-s.score, s.accounts)), demoted


def _compare(
    accounts: Iterable[Account],
    posts: Iterable[Post],
    dismissed: Iterable[tuple[str, str]],
) -> tuple[list[Candidate], dict[str, Account], set[tuple[str, str]]]:
    """Every pair worth comparing, with its evidence; the people; who talks to whom."""
    kept_apart = set(dismissed)
    by_key = {a.key: a for a in accounts}
    people = {
        k: a
        for k, a in by_key.items()
        if not a.bot and a.linkable and a.kind != "source"
    }
    post_list = [p for p in posts if p.author in by_key]
    # Names and words are counted by person, not by account.
    person = known_people(people.values(), kept_apart)
    per_source: defaultdict[tuple[str, str, str], set[str]] = defaultdict(set)
    for key, account in people.items():
        for value in _name_values(account):
            per_source[(value, account.source, account.instance)].add(person[key])
    index = _NameIndex(
        crowded=frozenset(v for (v, _, _), held in per_source.items() if len(held) > 1),
        counts=Counter(
            v
            for v, _ in {
                (v, person[k]) for k, a in people.items() for v in _name_values(a)
            }
        ),
        words=Counter(
            w for w, _ in {(w, person[k]) for k, a in people.items() for w in _words(a)}
        ),
    )

    shared_emails = {
        digest
        for digest, n in Counter(
            a.email_digest for a in people.values() if a.email_digest
        ).items()
        if n > MAX_EMAIL_BLOCK
    }

    def email_of(account: Account) -> str | None:
        digest = account.email_digest
        return None if digest in shared_emails else digest

    candidates: set[tuple[str, str]] = set()
    blocks: dict[str, list[str]] = defaultdict(list)
    for key, account in people.items():
        for block in _name_keys(account):
            blocks[block].append(key)
        if digest := email_of(account):
            blocks["e:" + digest].append(key)
    for block, keys in blocks.items():
        if block.startswith("e:"):
            candidates.update(combinations(sorted(set(keys)), 2))
            continue
        # A name block pairs accounts of different people only (one person's
        # accounts are paired by their email block, or already one peer), and
        # is skipped when it holds too many people, or too many pairs.
        held: defaultdict[str, list[str]] = defaultdict(list)
        for key in sorted(set(keys)):
            held[person[key]].append(key)
        sizes = [len(group) for group in held.values()]
        pairs = (sum(sizes) ** 2 - sum(n * n for n in sizes)) // 2
        if len(held) > MAX_BLOCK or pairs > MAX_BLOCK_PAIRS:
            continue
        for first, second in combinations(sorted(held), 2):
            for x, y in product(held[first], held[second]):
                candidates.add((min(x, y), max(x, y)))
    work = _shared_work(people, post_list)
    claims = _self_references(people, post_list)
    for x, y in (*work, *claims):
        candidates.add((min(x, y), max(x, y)))

    talks: set[tuple[str, str]] = set()
    for post in post_list:
        for other in post.participants:
            if other != post.author:
                talks.add((min(post.author, other), max(post.author, other)))

    found: list[Candidate] = []
    for a_key, b_key in sorted(candidates):
        if (a_key, b_key) in kept_apart:
            continue
        a, b = people.get(a_key), people.get(b_key)
        if a is None or b is None or (a.peer is not None and a.peer == b.peer):
            continue
        evidence: list[Evidence] = []
        if email_of(a) and email_of(a) == email_of(b):
            evidence.append(Evidence("email", "strong", "same email address"))
        for writer, other in ((a, b), (b, a)):
            if claims.get((writer.key, other.key)):
                evidence.append(
                    Evidence(
                        "self_reference",
                        "strong",
                        f"{writer.source} account {_label(writer)} gives"
                        + f" {other.handle} on {other.source} as its own",
                    )
                )
                break
        if names := _name_evidence(a, b, index):
            evidence.append(names)
        shared = [
            (*work[(sharer.key, owner.key)], sharer, owner)
            for sharer, owner in ((a, b), (b, a))
            if (sharer.key, owner.key) in work
        ]
        if shared:
            n, fresh, sharer, owner = max(shared, key=lambda s: (s[1], s[0]))
            evidence.append(
                Evidence(
                    "shared_work",
                    "strong" if fresh >= 2 else "weak",
                    f"{sharer.source} account {_label(sharer)} linked {n}"
                    + f" {owner.source} records the other created, {fresh} within"
                    + f" {int(FRESH.total_seconds() // 3600)} h of their creation",
                )
            )
        same_instance = _instance(a) == _instance(b)
        rules = _confidence(evidence)
        # Two accounts of one source instance need an email or a self-reference.
        if same_instance and not any(
            e.signal in ("email", "self_reference") for e in evidence
        ):
            rules = None
        found.append(
            Candidate(
                accounts=(a_key, b_key),
                evidence=tuple(evidence),
                rules=rules,
                score=sum(_WEIGHT.get((e.signal, e.level), 0.0) for e in evidence),
                same_instance=same_instance,
                talk=(a_key, b_key) in talks,
            )
        )
    return found, people, talks


def _label(account: Account) -> str:
    return account.handle or (account.names[0] if account.names else account.key)
