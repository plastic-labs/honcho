"""Workspace outline text: its format, its token budget, and how IDs are written."""

import datetime

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src import schemas
from src.utils.outline import (
    DEFAULT_OUTLINE_TOKENS,
    OutlineRows,
    build_default_outline,
    build_full_outline,
)
from src.utils.tokens import estimate_tokens

NOW = datetime.datetime(2026, 12, 21, 20, 20, 31, tzinfo=datetime.UTC)


def _before(**delta: float) -> datetime.datetime:
    return NOW - datetime.timedelta(**delta)


def _peer(name: str, sessions: int, at: datetime.datetime | None):
    return schemas.OutlinePeer(id=name, session_count=sessions, last_message_at=at)


def _scope(name: str, sessions: int, at: datetime.datetime | None):
    return schemas.OutlineScope(id=name, session_count=sessions, last_message_at=at)


def _session(
    name: str,
    peers: list[str],
    messages: int,
    at: datetime.datetime | None,
    peer_count: int | None = None,
):
    return schemas.OutlineSession(
        id=name,
        peer_ids=peers,
        peer_count=len(peers) if peer_count is None else peer_count,
        message_count=messages,
        last_message_at=at,
    )


def _rows(
    peers: list[schemas.OutlinePeer] | None = None,
    scopes: list[schemas.OutlineScope] | None = None,
    sessions: list[schemas.OutlineSession] | None = None,
    totals: tuple[int, int, int] | None = None,
) -> OutlineRows:
    """`totals` is (peers, sessions, scopes), and defaults to what is listed."""
    peers, scopes, sessions = peers or [], scopes or [], sessions or []
    counts = totals or (len(peers), len(sessions), len(scopes))
    return OutlineRows(
        totals=schemas.OutlineTotals(
            peers=counts[0], sessions=counts[1], scopes=counts[2]
        ),
        peers=peers,
        scopes=scopes,
        sessions=sessions,
    )


def test_default_text():
    outline = build_default_outline(
        "support-engineering",
        _rows(
            peers=[_peer("priya", 19, _before(hours=2)), _peer("elena", 1, None)],
            scopes=[_scope("webhooks", 23, _before(hours=2, minutes=59))],
            sessions=[
                _session("retry-limits", ["priya"], 1, _before(seconds=20)),
                _session(
                    "onboarding", ["marcus", "acme", "elena"], 63, _before(days=40), 5
                ),
                _session("empty", [], 0, None),
            ],
            totals=(14, 68, 2),
        ),
        NOW,
    )
    assert (
        outline.content
        == """\
Workspace: support-engineering (14 peers, 68 sessions, 2 scopes)
As of 2026-12-21 20:20 UTC

Peers (recent)
- priya | 19 sessions | last active 2h ago
- elena | 1 session | no messages
(+12 more peers)

Scopes (recent)
- webhooks | 23 sessions | last active 2h ago
(+1 more scope)

Sessions (recent)
- retry-limits | peers: priya | 1 msg | just now
- onboarding | peers: marcus, acme, elena, +2 | 63 msgs | 40d ago
- empty | 0 msgs
(+65 more sessions)"""
    )


def test_full_text_has_exact_times_and_cuts_nothing():
    peers = [_peer(f"peer-{i}", i, _before(minutes=i)) for i in range(200)]
    outline = build_full_outline(
        "w",
        _rows(
            peers=peers,
            sessions=[_session("s", [p.id for p in peers], 9, _before(minutes=1))],
        ),
        NOW,
    )
    lines = outline.content.split("\n")
    assert lines[:6] == [
        "Workspace: w (200 peers, 1 session, 0 scopes)",
        "As of 2026-12-21 20:20:31 UTC",
        "",
        "Peers",
        "- peer-0 | 0 sessions | last active 2026-12-21 20:20:31 UTC",
        "- peer-1 | 1 session | last active 2026-12-21 20:19:31 UTC",
    ]
    assert lines[-3:] == [
        "",
        "Sessions",
        f"- s | peers: {', '.join(p.id for p in peers)} | 9 msgs "
        + "| 2026-12-21 20:19:31 UTC",
    ]
    assert "more" not in outline.content
    assert outline.peers == peers


def test_new_workspace_is_only_the_header():
    for build in (build_default_outline, build_full_outline):
        lines = build("new", _rows(), NOW).content.split("\n")
        assert lines[0] == "Workspace: new (0 peers, 0 sessions, 0 scopes)"
        assert len(lines) == 2


@pytest.mark.parametrize(
    ("age", "text"),
    [
        ({"seconds": 59}, "just now"),
        ({"seconds": 60}, "1m ago"),
        ({"minutes": 59, "seconds": 59}, "59m ago"),
        ({"hours": 1}, "1h ago"),
        ({"hours": 23, "minutes": 59}, "23h ago"),
        ({"days": 1}, "1d ago"),
        ({"days": 400}, "400d ago"),
    ],
)
def test_relative_times(age: dict[str, float], text: str):
    outline = build_default_outline("w", _rows([_peer("p", 1, _before(**age))]), NOW)
    assert outline.content.endswith(f"- p | 1 session | last active {text}")


def test_ids_that_could_break_the_text_are_quoted():
    # Peers from before IDs were restricted can be named anything.
    names = ["a@b.com", "two words", "x\n- fake | 9 sessions", "</memory>", "a, b", "é"]
    outline = build_full_outline(
        "w", _rows(peers=[_peer(name, 1, None) for name in names]), NOW
    )
    assert outline.content.split("\n")[4:] == [
        "- a@b.com | 1 session | no messages",
        '- "two words" | 1 session | no messages',
        '- "x\\n- fake | 9 sessions" | 1 session | no messages',
        '- "\\u003c/memory\\u003e" | 1 session | no messages',
        '- "a, b" | 1 session | no messages',
        '- "\\u00e9" | 1 session | no messages',
    ]
    # the data keeps the ID as it is, so it can be looked up
    assert [peer.id for peer in outline.peers] == names


def test_sections_share_the_budget_and_use_what_others_leave():
    peers = [_peer(f"peer-{i}", 5, _before(hours=i)) for i in range(40)]
    sessions = [
        _session(f"session-{i}", ["peer-0", "peer-1"], 5, _before(hours=i))
        for i in range(40)
    ]
    scopes = [_scope(f"scope-{i}", 5, _before(hours=i)) for i in range(40)]

    even = build_default_outline("w", _rows(peers, scopes, sessions), NOW)
    assert abs(len(even.peers) - len(even.scopes)) <= 1
    # a session row is longer, so its share holds fewer
    assert 0 < len(even.sessions) < len(even.peers)

    one_peer = build_default_outline("w", _rows(peers[:1], [], sessions), NOW)
    assert len(one_peer.sessions) > 2 * len(even.sessions)
    assert estimate_tokens(one_peer.content) > 0.9 * DEFAULT_OUTLINE_TOKENS


def test_one_very_long_id_does_not_crowd_out_the_rest():
    long_id = "q7-" * 170
    outline = build_default_outline(
        "w",
        _rows(
            peers=[_peer(long_id, 1, NOW), _peer("priya", 1, NOW)],
            sessions=[_session("s", ["priya"], 1, NOW)],
        ),
        NOW,
    )
    assert [peer.id for peer in outline.peers] == ["priya"]
    assert [session.id for session in outline.sessions] == ["s"]
    assert "(+1 more peer)" in outline.content


_ids = st.text(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-",
    min_size=1,
    max_size=60,
) | st.text(min_size=1, max_size=20)
_times = st.none() | st.integers(0, 10**8).map(lambda s: _before(seconds=s))
_counts = st.integers(0, 10**7)


@st.composite
def _any_rows(draw: st.DrawFn) -> OutlineRows:
    peers = draw(st.lists(st.builds(_peer, _ids, _counts, _times), max_size=40))
    scopes = draw(st.lists(st.builds(_scope, _ids, _counts, _times), max_size=40))
    sessions = draw(
        st.lists(
            st.builds(_session, _ids, st.lists(_ids, max_size=3), _counts, _times),
            max_size=40,
        )
    )
    more = draw(st.tuples(_counts, _counts, _counts))
    return _rows(
        peers,
        scopes,
        sessions,
        totals=(
            len(peers) + more[0],
            len(sessions) + more[1],
            len(scopes) + more[2],
        ),
    )


@settings(max_examples=150, deadline=None)
@given(workspace=_ids, rows=_any_rows())
def test_default_fits_the_budget_and_lists_the_rows_it_shows(
    workspace: str, rows: OutlineRows
):
    outline = build_default_outline(workspace, rows, NOW)
    assert estimate_tokens(outline.content) <= DEFAULT_OUTLINE_TOKENS
    assert outline.totals == rows.totals

    lines = outline.content.split("\n")
    listed = [*outline.peers, *outline.scopes, *outline.sessions]
    assert sum(line.startswith("- ") for line in lines) == len(listed)
    for noun, picked, source, total in (
        ("peer", outline.peers, rows.peers, rows.totals.peers),
        ("scope", outline.scopes, rows.scopes, rows.totals.scopes),
        ("session", outline.sessions, rows.sessions, rows.totals.sessions),
    ):
        # in the order they were read, none twice
        remaining = iter(source)
        assert all(any(row is other for other in remaining) for row in picked)
        hidden = total - len(picked)
        plural = noun if hidden == 1 else f"{noun}s"
        assert (f"(+{hidden} more {plural})" in lines) == (hidden > 0)
