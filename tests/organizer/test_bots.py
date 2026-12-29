"""The bot rules: which accounts look like bots, and which sessions are noise."""

import datetime

from src.organizer.bots import find_bots, noisy_sessions, people_in_other_sources
from src.organizer.identity import Account, Post

T0 = datetime.datetime(2026, 11, 1, 9, tzinfo=datetime.UTC)


def _account(key: str, name: str, source: str = "discord", **kwargs: object) -> Account:
    return Account(
        key=key,
        source=source,
        instance="acme",
        names=(name,),
        handle=name.casefold().replace(" ", "_"),
        **{"peer": f"peer-{key}", **kwargs},  # pyright: ignore[reportArgumentType]
    )


def _posts(
    author: str,
    texts: list[str],
    *,
    every: datetime.timedelta | None = None,
    session: str = "general",
    participants: tuple[str, ...] = (),
) -> list[Post]:
    posts: list[Post] = []
    for i, text in enumerate(texts):
        # Irregular gaps unless `every` is given.
        offset = every * i if every else datetime.timedelta(minutes=7 * i * i + 3 * i)
        posts.append(
            Post(
                author=author,
                at=T0 + offset,
                text=text,
                session=session,
                participants=participants,
            )
        )
    return posts


def _run(
    accounts: list[Account], posts: list[Post], excluded: tuple[str, ...] = ()
) -> dict[str, tuple[str, list[str]]]:
    samples: dict[str, list[Post]] = {}
    for post in posts:
        samples.setdefault(post.author, []).append(post)
    return {
        f.subject: (f.confidence, [e.signal for e in f.evidence])
        for f in find_bots(accounts, posts, samples, excluded)
    }


ALERTS = [f"Tenant stuck in pending | **t{i}** for {i} minutes" for i in range(8)]
CHAT = [
    "Morning! Pushed the parser fix.",
    "Can someone review the onboarding PR?",
    "Lunch?",
    "The deploy looks good on staging",
    "I'll take the flaky test",
    "Thanks, merging now",
]


def test_a_templated_account_named_like_a_bot_is_high() -> None:
    accounts = [_account("a", "Deploy Bot"), _account("p", "Alex Doe")]
    posts = _posts("a", ALERTS) + _posts("p", CHAT)

    assert _run(accounts, posts) == {"a": ("high", ["bot_name", "templated"])}


def test_one_signal_is_low_and_never_replies_alone_is_nothing() -> None:
    accounts = [
        _account("named", "Readwise Bot"),
        _account("templated", "Tracker"),
        _account("quiet", "Sam Roe"),
        _account("p1", "Alex Doe"),
        _account("p2", "Kim Lee"),
    ]
    # Sam is addressed by two people and never addresses anyone: an issue
    # reporter looks the same, so that alone suggests nothing.
    posts = (
        _posts("named", ["hi"])
        + _posts("templated", ALERTS)
        + _posts("quiet", CHAT)
        + _posts("p1", CHAT[:3], participants=("quiet",))
        + _posts("p2", CHAT[:3], participants=("quiet",))
    )

    assert _run(accounts, posts) == {
        "named": ("low", ["bot_name"]),
        "templated": ("low", ["templated"]),
    }


def test_never_replies_makes_another_signal_high() -> None:
    accounts = [
        _account("hook", "Tracker"),
        _account("p1", "Alex Doe"),
        _account("p2", "Kim Lee"),
    ]
    posts = (
        _posts("hook", ALERTS)
        + _posts("p1", CHAT[:3], participants=("hook",))
        + _posts("p2", CHAT[:3], participants=("hook",))
    )

    assert _run(accounts, posts)["hook"] == ("high", ["templated", "never_replies"])


def test_an_opening_many_accounts_share_is_the_sources_framing() -> None:
    # Every account's records open with the connector's "Comment on PR #N:".
    people = [_account(f"p{i}", f"Person {i}") for i in range(4)]
    posts = [
        post
        for i, person in enumerate(people)
        for post in _posts(
            person.key, [f"Comment on PR #{n}:\n{CHAT[n % 6]} {i}" for n in range(6)]
        )
    ]

    assert _run(people, posts) == {}


def test_a_fixed_interval_is_a_schedule() -> None:
    accounts = [_account("cron", "Nightly Report")]
    posts = _posts(
        "cron",
        [f"{CHAT[i % 6]} {i}" for i in range(8)],
        every=datetime.timedelta(hours=24),
    )

    assert _run(accounts, posts) == {"cron": ("low", ["schedule"])}


def test_flagged_explicit_and_excluded_accounts_get_nothing() -> None:
    accounts = [
        _account("flagged", "Alerts Bot", bot=True),
        _account("explicit", "Webhook", kind="explicit"),
        _account("excluded", "Status Bot"),
    ]
    posts = [p for a in accounts for p in _posts(a.key, ALERTS)]

    assert _run(accounts, posts, excluded=("peer-excluded",)) == {}


def test_an_account_that_is_unlinkable_is_never_a_bot_suggestion() -> None:
    # A room's turns can look templated, but it is modeled on purpose.
    accounts = [_account("room", "Standup Bot", linkable=False)]
    posts = _posts("room", ALERTS)

    assert _run(accounts, posts) == {}


def test_an_account_whose_person_is_in_another_source_is_never_a_bot() -> None:
    # Issues filed from a tracker template open the same way; the person
    # behind them also chats, so the account is theirs, not an integration's.
    tracker = _account("tracker", "Alex R", "linear", peer="alex")
    chat = _account("chat", "Alex R", peer="alex")
    alone = _account("alone", "Kim Lee", "linear")
    filed = [f"Opened ML-{n}: [Experiment] TEST RUN {n}" for n in range(4)]
    posts = (
        _posts("tracker", [*filed, "Comment on ML-3:\nDone, it ran."])
        + _posts("chat", CHAT)
        + _posts("alone", [*filed, "Comment on ML-3:\nDone, it ran."])
    )

    assert _run([tracker, chat, alone], posts) == {"alone": ("low", ["templated"])}
    assert people_in_other_sources([tracker, chat, alone]) == {"tracker", "chat"}


def test_an_account_named_for_an_integration_is_flagged_though_linked() -> None:
    # Two integration accounts linked into one peer are no person: the name
    # still flags them, and with their template they still count as bots.
    slack = _account("slack", "Sentry", "slack", peer="sentry")
    discord = _account("discord", "Sentry", peer="sentry")
    posts = _posts("slack", ALERTS) + _posts("discord", ALERTS)

    assert _run([slack, discord], posts) == {
        "discord": ("high", ["bot_name", "templated"]),
        "slack": ("high", ["bot_name", "templated"]),
    }


def test_people_in_other_sources_still_show_the_sources_framing() -> None:
    # Three of the four reviewers also have a chat account; the "Comment on PR
    # #N:" they share is still the source's framing, not the fourth's template.
    people = [_account(f"p{i}", f"Person {i}", "github") for i in range(4)]
    chats = [_account(f"c{i}", f"Person {i}", peer=f"peer-p{i}") for i in range(3)]
    posts = [
        post
        for i, person in enumerate(people)
        for post in _posts(
            person.key, [f"Comment on PR #{n}:\n{CHAT[n % 6]} {i}" for n in range(6)]
        )
    ]

    assert _run([*people, *chats], posts) == {}


def test_a_session_mostly_from_bots_is_noisy() -> None:
    posts = (
        _posts("bot", ALERTS * 3, session="alerts")  # 24 of 25
        + _posts("p", CHAT[:1], session="alerts")
        + _posts("bot", ALERTS, session="devops")  # 8 of 10
        + _posts("p", CHAT[:2], session="devops")
        + _posts("bot", ALERTS[:5], session="general")  # 5 of 11
        + _posts("p", CHAT, session="general")
        + _posts("bot", ALERTS * 3, session="off")
    )
    sessions = {"alerts": True, "devops": True, "general": True, "off": False}

    found = {
        f.subject: (f.confidence, f.evidence[0].detail)
        for f in noisy_sessions(sessions, posts, {"bot"})
    }

    assert found == {
        "alerts": ("high", "24 of its 25 records come from bots"),
        "devops": ("low", "8 of its 10 records come from bots"),
    }


def test_a_long_line_without_spaces_is_read_in_linear_time() -> None:
    import time

    account = _account("1", "Zed")
    # Two 25,000-character lines with no space and no slash, in every sample.
    posts = _posts("1", [("z" * 25_000 + "\n") * 2] * 20)
    started = time.perf_counter()
    _run([account], posts)
    assert time.perf_counter() - started < 1.0


def test_many_unclosed_details_tags_are_read_in_linear_time() -> None:
    import time

    account = _account("1", "Zed")
    posts = _posts("1", ["<details> x " * 10_000] * 20)
    started = time.perf_counter()
    _run([account], posts)
    assert time.perf_counter() - started < 1.0


def test_a_closed_details_block_is_left_out_of_how_a_message_opens() -> None:
    # Twelve accounts open the same way once their details blocks are left out.
    accounts = [_account(str(n), f"Person {n}") for n in range(12)]
    posts = [
        post
        for n in range(12)
        for post in _posts(
            str(n),
            [f"<DETAILS>run {n}-{i}\n</details>Build passed" for i in range(8)],
        )
    ]
    assert _run(accounts, posts) == _run(
        accounts,
        [
            post
            for n in range(12)
            for post in _posts(str(n), ["Build passed" for _ in range(8)])
        ],
    )


def test_an_opening_cut_off_by_a_long_link_is_no_evidence_of_a_template() -> None:
    account = _account("1", "Robin")
    link = "https://example.com/" + "x" * 1_200
    prose = ["see this", "what do you think", "lunch after", "ugh", "nice", "ok then"]
    posts = _posts("1", [f"{link} {p}" for p in prose])
    found = _run([account], posts)
    assert "templated" not in found.get("1", ("", []))[1]


def test_an_opening_inside_a_span_the_cut_splits_is_no_evidence_of_a_template() -> None:
    account = _account("1", "Robin")
    # A code span read whole is one variable; past the cut, its literal start
    # would fill the opening and make six different messages look alike.
    code = "`" + "select id, name from accounts where active " * 30 + "`"
    prose = ["see this", "what do you think", "lunch after", "ugh", "nice", "ok then"]
    posts = _posts("1", [f"{code} {p}" for p in prose])
    found = _run([account], posts)
    assert "templated" not in found.get("1", ("", []))[1]


def test_an_opening_inside_a_token_the_cut_splits_is_no_evidence_of_a_template() -> (
    None
):
    account = _account("1", "Robin")
    # A path read whole is one variable; cut before its slash, it isn't.
    path = "z" * 1_200 + "/b"
    prose = ["see this", "what do you think", "lunch after", "ugh", "nice", "ok then"]
    posts = _posts("1", [f"{path} {p}" for p in prose])
    found = _run([account], posts)
    assert "templated" not in found.get("1", ("", []))[1]


LONG_TAILS = [
    " ".join(f"{word}{n}" for n in range(220))
    for word in ("alpha", "bravo", "carol", "delta", "eagle", "fable")
]


def test_a_closed_span_in_a_long_line_leaves_its_opening_known() -> None:
    account = _account("1", "Tracker")
    # The span closes well before the cut, so the line opens the way it would
    # read whole; only the tail past the cut differs between messages.
    opening = (
        "Ran `src/a.py --fix` on the staging cluster for the nightly check,"
        + " results follow: "
    )
    posts = _posts("1", [opening + tail for tail in LONG_TAILS])
    assert all(len(p.text) > 1_000 for p in posts)
    assert _run([account], posts) == {"1": ("low", ["templated"])}


def test_a_star_pair_that_opens_no_span_leaves_a_long_lines_opening_known() -> None:
    account = _account("1", "Tracker")
    # One `**` that closes nothing, as in `**kwargs`: no span, so no cut splits one.
    opening = (
        "Called handler(**kwargs) for every queued job in the nightly batch,"
        + " results follow: "
    )
    posts = _posts("1", [opening + tail for tail in LONG_TAILS])
    assert _run([account], posts) == {"1": ("low", ["templated"])}


def test_a_span_split_after_a_whole_opening_leaves_the_opening_known() -> None:
    account = _account("1", "Tracker")
    # The first 60 characters are read before the span that the cut splits.
    header = "Nightly report for the staging cluster, generated by the scheduler: "
    code = "`" + "select id, name from accounts where active " * 30 + "`"
    posts = _posts("1", [f"{header}{code} {tail}" for tail in LONG_TAILS])
    assert _run([account], posts) == {"1": ("low", ["templated"])}


def test_a_marker_a_path_takes_doesnt_hide_a_span_the_cut_splits() -> None:
    account = _account("1", "Robin")
    # `src/**` is a path; the `**` after it opens bold that closes past the cut.
    bold = "**" + "a long bolded note about the release " * 30 + "**"
    prose = ["see this", "what do you think", "lunch after", "ugh", "nice", "ok then"]
    posts = _posts("1", [f"src/** {bold} {p}" for p in prose])
    assert "templated" not in _run([account], posts).get("1", ("", []))[1]
