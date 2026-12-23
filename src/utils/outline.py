"""Turns the rows of a workspace outline into text.

The default outline is made for a prompt: it has a fixed token budget, and what
doesn't fit is counted ("+N more"). A full outline cuts nothing and gives exact
times. The rows themselves come from ``crud.outline``.
"""

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime

from src import schemas
from src.utils.tokens import estimate_tokens

DEFAULT_OUTLINE_TOKENS = 500

OutlineRow = schemas.OutlinePeer | schemas.OutlineScope | schemas.OutlineSession


@dataclass
class OutlineRows:
    """The rows an outline is made from, each list most recently active first.

    `totals` counts the whole workspace, whatever the lists hold.
    """

    totals: schemas.OutlineTotals
    peers: list[schemas.OutlinePeer]
    scopes: list[schemas.OutlineScope]
    sessions: list[schemas.OutlineSession]


# IDs created today match RESOURCE_NAME_PATTERN, which is narrower than this. Some
# older ones can hold any character.
_PLAIN_ID = re.compile(r"[A-Za-z0-9_.@:-]+")


def _id(name: str) -> str:
    """An ID as outline text, quoted if it could be read as more than an ID.

    The quoted form is a JSON string, with angle brackets escaped too, so an ID
    can't start a new line, a new column or a tag in the prompt it ends up in.
    """
    if _PLAIN_ID.fullmatch(name):
        return name
    return json.dumps(name).replace("<", "\\u003c").replace(">", "\\u003e")


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def _exact(at: datetime) -> str:
    return at.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def _ago(at: datetime, now: datetime) -> str:
    minutes = int((now - at).total_seconds() // 60)
    if minutes < 1:
        return "just now"
    if minutes < 60:
        return f"{minutes}m ago"
    if minutes < 24 * 60:
        return f"{minutes // 60}h ago"
    return f"{minutes // (24 * 60)}d ago"


def _line(row: OutlineRow, now: datetime | None) -> str:
    """One row as text, with its time relative to `now`, or exact without it."""
    when = None
    if row.last_message_at is not None:
        when = (
            _exact(row.last_message_at)
            if now is None
            else _ago(row.last_message_at, now)
        )
    if isinstance(row, schemas.OutlineSession):
        columns = [_id(row.id)]
        if row.peer_ids:
            names = [_id(peer_id) for peer_id in row.peer_ids]
            if row.peer_count > len(names):
                names.append(f"+{row.peer_count - len(names)}")
            columns.append(f"peers: {', '.join(names)}")
        columns.append(_count(row.message_count, "msg"))
        if when is not None:
            columns.append(when)
    else:
        columns = [
            _id(row.id),
            _count(row.session_count, "session"),
            "no messages" if when is None else f"last active {when}",
        ]
    return "- " + " | ".join(columns)


def _header(workspace_name: str, totals: schemas.OutlineTotals, as_of: str) -> str:
    counts = ", ".join(
        (
            _count(totals.peers, "peer"),
            _count(totals.sessions, "session"),
            _count(totals.scopes, "scope"),
        )
    )
    return f"Workspace: {_id(workspace_name)} ({counts})\nAs of {as_of}\n"


@dataclass
class _Section[Row: OutlineRow]:
    """One list of the default outline, while rows are being picked for it."""

    noun: str
    total: int
    pending: Iterator[Row]
    picked: list[Row] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)
    tokens: int = 0

    @property
    def heading(self) -> str:
        return f"\n{self.noun.capitalize()}s (recent)\n"

    @property
    def more(self) -> str:
        hidden = self.total - len(self.picked)
        return f"(+{hidden} more {self.noun if hidden == 1 else self.noun + 's'})\n"

    def add_next(self, now: datetime, remaining: int, longest: int) -> int | None:
        """Add the next row, and return the tokens it took.

        A row over `longest` is left out and takes none. None means the section is
        finished: it has no more rows, or the next doesn't fit in `remaining`.
        """
        row = next(self.pending, None)
        if row is None:
            return None
        line = _line(row, now) + "\n"
        tokens = estimate_tokens(line)
        if tokens > longest:
            return 0
        if tokens > remaining:
            return None
        self.picked.append(row)
        self.lines.append(line)
        self.tokens += tokens
        return tokens

    def text(self) -> str:
        more = self.more if self.total > len(self.picked) else ""
        return self.heading + "".join(self.lines) + more


def build_default_outline(
    workspace_name: str, rows: OutlineRows, now: datetime
) -> schemas.WorkspaceOutline:
    """The outline for a prompt: the most recently active rows that fit the budget.

    The header, headings and "+N more" lines are set aside first. Rows are then
    added one at a time to whichever section has used the fewest tokens, so the
    sections share the rest evenly and each can use what another leaves.

    An ID is never shortened, because a cut ID can't be looked up. A row that
    would take more than half of the space is left out instead, so that one very
    long ID doesn't crowd out every other row.
    """
    totals = rows.totals
    header = _header(
        workspace_name, totals, now.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")
    )
    peers = _Section("peer", totals.peers, iter(rows.peers))
    scopes = _Section("scope", totals.scopes, iter(rows.scopes))
    sessions = _Section("session", totals.sessions, iter(rows.sessions))
    shown = [section for section in (peers, scopes, sessions) if section.total]

    remaining = DEFAULT_OUTLINE_TOKENS - estimate_tokens(header)
    for section in shown:
        remaining -= estimate_tokens(section.heading) + estimate_tokens(section.more)
    longest = remaining // 2

    filling = list(shown)
    while filling:
        section = min(filling, key=lambda candidate: candidate.tokens)
        added = section.add_next(now, remaining, longest)
        if added is None:
            filling.remove(section)
        else:
            remaining -= added

    return schemas.WorkspaceOutline(
        content=(header + "".join(section.text() for section in shown)).rstrip("\n"),
        totals=totals,
        peers=peers.picked,
        scopes=scopes.picked,
        sessions=sessions.picked,
    )


def build_full_outline(
    workspace_name: str, rows: OutlineRows, now: datetime
) -> schemas.WorkspaceOutline:
    """Every row, with exact times and nothing cut."""
    lines = [_header(workspace_name, rows.totals, _exact(now))]
    for heading, section in (
        ("Peers", rows.peers),
        ("Scopes", rows.scopes),
        ("Sessions", rows.sessions),
    ):
        if section:
            lines.append(heading)
            lines.extend(_line(row, None) for row in section)
            lines.append("")
    return schemas.WorkspaceOutline(
        content="\n".join(lines).rstrip("\n"),
        totals=rows.totals,
        peers=rows.peers,
        scopes=rows.scopes,
        sessions=rows.sessions,
    )
