"""The identity and bot rules on a varied workspace: what they find, pinned.

The corpus stays below every bound the rules put on text (sentence length,
mentions per sentence, line length), so the pinned output is what the rules
find with no bound in the way. A change to the rules that shifts a suggestion
fails here; regenerate the file with `UPDATE_RULES_SNAPSHOT=1` only when that
shift is intended.
"""

import datetime
import json
import os
import random
from pathlib import Path
from typing import Any

from src.organizer.bots import find_bots, noisy_sessions
from src.organizer.identity import Account, Post, compare

SNAPSHOT = Path(__file__).with_name("rules_snapshot.json")
T0 = datetime.datetime(2026, 10, 1, 9, tzinfo=datetime.UTC)

FIRST = ["Alex", "Robin", "Dana", "Sam", "Kai", "Noor", "Ivo", "Mira", "Theo", "Lena"]
LAST = ["Kim", "Okafor", "Silva", "Novak", "Haddad", "Berg", "Ito", "Moreau"]


def _corpus() -> tuple[list[Account], list[Post], dict[str, list[Post]]]:
    rng = random.Random(3639)
    accounts: list[Account] = []
    posts: list[Post] = []
    minute = 0

    def at() -> datetime.datetime:
        nonlocal minute
        minute += rng.randint(1, 90)
        return T0 + datetime.timedelta(minutes=minute)

    people: list[tuple[Account, Account, Account | None]] = []
    for n in range(24):
        first, last = FIRST[n % len(FIRST)], LAST[(n * 3) % len(LAST)]
        digest = f"e{n}" if n % 3 == 0 else None
        handle = f"{first.lower()}{last.lower()[:3]}{n}"
        d = Account(
            f"d:{n}", "discord", "g1", names=(f"{first} {last}",),
            handle=f"{first.lower()}_{n}", email_digest=digest, peer=f"d:{n}",
        )  # fmt: skip
        g = Account(
            f"g:{n}", "github", "gh", names=(handle,), handle=handle,
            email_digest=digest if n % 2 == 0 else None, peer=f"g:{n}",
        )  # fmt: skip
        lin = (
            Account(
                f"l:{n}",
                "linear",
                "ln",
                names=(f"{first} {last}",),
                email_digest=digest,
                peer=f"l:{n}",
            )  # fmt: skip
            if n % 4 == 0
            else None
        )
        accounts += [d, g, *([lin] if lin else [])]
        people.append((d, g, lin))

    for n, (d, g, _) in enumerate(people):
        gh = g.handle or ""
        for i in range(3):
            url = f"https://github.com/acme/web/pull/{n * 10 + i}"
            posts.append(Post(g.key, at(), f"PR: fix {i} for {d.names[0]}", url=url))
        claims = [
            f"I'm {gh} on GitHub, ping me there.",
            f"my github username is @{gh}",
            f"I'm not on GitHub as {gh}",
            f"> I'm {gh} on GitHub",
            f"<system-reminder>The user is {gh} on GitHub.</system-reminder> ok",
            f"```\nI'm {gh} on GitHub\n```",
            f"Ask {gh} or @{gh} about it, {gh} knows github.",
            f"Reviewed https://github.com/acme/web/pull/{n * 10} just now",
            f"see https://github.com/acme/web/pull/{((n + 1) % 24) * 10 + 1}/files",
            "lunch?",
        ]
        for text in rng.sample(claims, 4):
            participants = (people[(n + 1) % 24][0].key,) if rng.random() < 0.2 else ()
            posts.append(
                Post(
                    d.key, at(), text, session=f"chan{n % 5}", participants=participants
                )
            )

    for b in range(3):
        bot = Account(
            f"d:bot{b}", "discord", "g1", names=(f"Deploy {b}",),
            handle=f"deploy{b}", peer=f"d:bot{b}",
        )  # fmt: skip
        accounts.append(bot)
        for i in range(12):
            posts.append(
                Post(
                    bot.key,
                    T0 + datetime.timedelta(hours=b * 100 + i * 6),
                    f"Deployed acme/web@{rng.getrandbits(40):010x} to prod\n"
                    + f"build {i * 7} took {rng.randint(30, 99)}s"
                    + f" https://ci.example.com/run/{i}",
                    session="deploys",
                )
            )

    samples: dict[str, list[Post]] = {}
    for post in posts:
        samples.setdefault(post.author, []).append(post)
    return accounts, posts, {k: v[-20:] for k, v in samples.items()}


def _summary() -> dict[str, Any]:
    accounts, posts, samples = _corpus()
    comparison = compare(accounts, posts)
    candidates = sorted(
        [
            list(c.accounts),
            c.rules,
            sorted([e.signal, e.level, e.detail] for e in c.evidence),
            c.talk,
        ]
        for c in comparison.candidates
    )
    found = find_bots(accounts, posts, samples)
    bots = sorted(
        [
            f.subject,
            f.confidence,
            round(f.score, 6),
            sorted(e.detail for e in f.evidence),
        ]
        for f in found
    )
    noisy = noisy_sessions(
        {p.session: True for p in posts if p.session},
        posts,
        {f.subject for f in found if f.confidence == "high"},
    )
    return {
        "candidates": candidates,
        "bots": bots,
        "noisy_sessions": sorted([f.subject, f.confidence] for f in noisy),
    }


def test_the_rules_find_what_they_found_before() -> None:
    summary = json.loads(json.dumps(_summary()))
    if os.environ.get("UPDATE_RULES_SNAPSHOT"):
        SNAPSHOT.write_text(json.dumps(summary, indent=1) + "\n")
    expected = json.loads(SNAPSHOT.read_text())
    assert summary["candidates"] == expected["candidates"]
    assert summary["bots"] == expected["bots"]
    assert summary["noisy_sessions"] == expected["noisy_sessions"]
    # The corpus exercises what it is meant to: self-claims, links, bots.
    signals = {e[0] for c in summary["candidates"] for e in c[2]}
    assert {"self_reference", "shared_work", "email", "names"} <= signals
    assert summary["bots"]
