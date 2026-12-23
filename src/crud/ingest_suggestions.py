"""Suggestions about an import: read what the rules need, store what they say.

The organizer (`src/organizer/run.py`) reads a workspace's imported accounts
and records here, runs the rules (`src/organizer/identity.py` for accounts
that are one person, `src/organizer/bots.py` for bots and noisy sessions)
with no session held, and stores the result here. A person then lists the
suggestions and accepts one or dismisses it. Accepting a `same_peer`
suggestion links the two accounts' people through
`crud.ingest_link.link_peers`, exactly as `POST /ingest/link` does; a `bot`
one stops modeling the account's person (`observe_me` off) and a
`noisy_session` one stops reasoning about the session, as excluding them by
hand does.

An account is a peer binding ingest trusts (it created the binding's peer, or
a person confirmed it), keyed by the binding's ID, or an explicit `peer_id`
author, keyed `peer:<name>`. What a source said about an account (its handle,
aliases, email digest, bot flag) comes from the newest record that carried
it: records keep their people as received (`ingest_records.source_context`).

Suggestions outlive a reset, which deletes the records they were made from:
a refresh only adds or updates `open` suggestions, never deletes one, and each
keeps a snapshot of its two accounts, with how many records each had.

Every statement filters each table on `tenant_id` itself: several tables are
named only in joins, where the ORM tenant hook doesn't reach.
"""

import datetime
import unicodedata
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, cast

from sqlalchemy import (
    ColumnElement,
    DateTime,
    Select,
    and_,
    case,
    delete,
    func,
    literal,
    not_,
    or_,
    select,
    update,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from src import models, schemas
from src.crud.ingest_decisions import EXPLICIT, Action, Actor, log_decision
from src.crud.ingest_fence import take_workspace_fence
from src.crud.ingest_hold import HoldOutcome, held_peers
from src.crud.ingest_link import (
    in_dry_run,
    link_peers_logged,
    lock_memberships,
    restore_bindings,
)
from src.exceptions import (
    ConflictException,
    ResourceNotFoundException,
    ValidationException,
)
from src.organizer.bots import BOT_RULES_VERSION, Finding
from src.organizer.identity import (
    RULES_VERSION,
    Account,
    AccountKind,
    Post,
    Suggestion,
)
from src.utils.config_helpers import get_configuration

_KINDS: dict[str, AccountKind] = {
    "external_id": "external",
    "provisional_name": "provisional",
    "source_peer": "source",
}
# What may join or end the letters of a name word ("Mary-Jane", "O'Brien", "J.").
_NAME_JOINERS = frozenset("-'.\u2019")


@dataclass(frozen=True)
class Inputs:
    """What the rules read, and how to show each account later."""

    accounts: list[Account]
    posts: list[Post]
    snapshots: dict[str, dict[str, Any]]


def _active(record: Any) -> Any:
    session = models.Session
    return (
        select(session.name)
        .where(
            session.tenant_id == record.tenant_id,
            session.workspace_name == record.workspace_name,
            session.name == record.session_name,
            session.is_active.is_(True),
        )
        .exists()
    )


def _record_rows(workspace_name: str) -> Select[Any]:
    """Imported records in active sessions, with what they say: a written record
    joined to its live message, and a held record, whose message waits on the
    record itself (`crud.ingest_hold`). Read their fields through `_RECORD_AT`,
    `_RECORD_CONTENT` and `_RECORD_URL`, which take either."""
    tenant_id = models.scoped_tenant_id()
    record, message = models.IngestRecord, models.Message
    return (
        select()
        .select_from(record)
        .outerjoin(
            message,
            (message.tenant_id == record.tenant_id)
            & (message.workspace_name == record.workspace_name)
            & (message.public_id == record.message_public_id)
            & (message.tenant_id == tenant_id)
            & (message.workspace_name == workspace_name)
            & message.deleted_at.is_(None),
        )
        .where(
            record.tenant_id == tenant_id,
            record.workspace_name == workspace_name,
            or_(message.id.is_not(None), record.derivation == "held"),
            _active(record),
        )
    )


_HELD = models.IngestRecord.held_message
# What one refresh reads, so a workspace's size bounds the rules' work and
# memory. A workspace with more records than `MAX_POSTS` is not organized: the
# rules would see only some of who talks to whom, and a missing reply is what
# keeps two people's accounts apart. Of the records' text, the newest is read up
# to `MAX_POST_TEXT_CHARS` in all; text the rules don't read is evidence they
# don't have for a link, never against one. Both are far above any workspace
# imported so far.
MAX_POSTS = 500_000
MAX_POST_TEXT_CHARS = 50_000_000

_RECORD_AT = func.coalesce(
    models.Message.created_at,
    _HELD["created_at"].astext.cast(DateTime(timezone=True)),
)
_RECORD_CONTENT = func.coalesce(models.Message.content, _HELD["content"].astext)
_RECORD_URL = func.coalesce(
    models.Message.h_metadata["url"].astext, _HELD["metadata"]["url"].astext
)
# Set on a connector's record of a file attached to a message. Its author shared
# the file; who wrote it isn't known.
_ATTACHMENT_OF = func.coalesce(
    models.Message.h_metadata["attachment_of"].astext,
    _HELD["metadata"]["attachment_of"].astext,
)


def _participant_key(
    source: str,
    instance: str,
    container: Mapping[str, Any] | None,
    person: Mapping[str, Any],
) -> tuple[str, str, str, str] | None:
    """The binding key ingest gave a participant (`crud.ingest.peer_key_for`)."""
    name = person.get("name")
    if not isinstance(name, str):
        return None
    if person.get("id") is not None:
        return (source, instance, "external_id", str(person["id"]))
    container_id = (container or {}).get("id")
    scope = (
        f"container:{len(container_id)}:{container_id}"
        if isinstance(container_id, str)
        else "standalone"
    )
    return (source, instance, "provisional_name", f"{scope}:{name.casefold()}")


async def load_inputs(db: AsyncSession, workspace_name: str) -> Inputs | None:
    """Read the accounts and records of a workspace's imports, for the rules.

    None when the workspace has more than `MAX_POSTS` records. SELECT-only: run
    it in a read-only session.
    """
    tenant_id = models.scoped_tenant_id()
    binding, peer = models.IngestPeerBinding, models.Peer
    record, message = models.IngestRecord, models.Message

    total = await db.scalar(
        select(func.count()).select_from(
            _record_rows(workspace_name).add_columns(record.id).subquery()
        )
    )
    if (total or 0) > MAX_POSTS:
        return None

    # Accounts: the bindings ingest trusts, as `ingest_status` counts them.
    bindings = (
        await db.execute(
            select(
                binding.id,
                binding.source,
                binding.source_instance,
                binding.key_kind,
                binding.key_value,
                binding.peer_name,
                binding.display_name,
            )
            .join(
                peer,
                (peer.tenant_id == binding.tenant_id)
                & (peer.workspace_name == binding.workspace_name)
                & (peer.name == binding.peer_name),
            )
            .where(
                binding.tenant_id == tenant_id,
                binding.workspace_name == workspace_name,
                peer.tenant_id == tenant_id,
                peer.workspace_name == workspace_name,
                (peer.internal_metadata["ingest"]["binding_id"].astext == binding.id)
                | binding.confirmed_at.is_not(None),
            )
            .order_by(binding.id)
        )
    ).all()
    by_key = {
        (b.source, b.source_instance, b.key_kind, b.key_value): b for b in bindings
    }

    # What the newest record said about each author, and how many each wrote.
    newest_author = (
        _record_rows(workspace_name)
        .add_columns(record.author_binding_id, record.source_context["author"])
        .where(record.author_binding_id.is_not(None))
        .distinct(record.author_binding_id)
        .order_by(record.author_binding_id, _RECORD_AT.desc())
    )
    profiles: dict[str, dict[str, Any]] = {
        binding_id: context
        for binding_id, context in (await db.execute(newest_author)).tuples()
        if isinstance(context, dict)
    }
    # A Result has `.keys()`, so dict() would read it as a mapping: unpack rows.
    counts: dict[str, int] = {
        binding_id: n
        for binding_id, n in (
            await db.execute(
                _record_rows(workspace_name)
                .add_columns(record.author_binding_id, func.count(record.id))
                .where(record.author_binding_id.is_not(None))
                .group_by(record.author_binding_id)
            )
        ).tuples()
    }
    # Participants: a newer record's word wins, as for authors.
    participant_rows = await db.execute(
        _record_rows(workspace_name)
        .add_columns(
            record.source,
            record.source_instance,
            record.source_context["container"],
            record.source_context["participants"],
            _RECORD_AT,
        )
        .where(func.jsonb_array_length(record.source_context["participants"]) > 0)
    )
    seen_at: dict[str, datetime.datetime] = {}
    for source, instance, container, people, at in participant_rows.tuples():
        listed: list[Any] = people if isinstance(people, list) else []  # pyright: ignore[reportUnknownVariableType]
        for person in listed:
            if not isinstance(person, dict):
                continue
            context: dict[str, Any] = person  # pyright: ignore[reportUnknownVariableType]
            key = _participant_key(source, instance, container, context)
            found = by_key.get(key) if key else None
            # What the account wrote itself wins over how others named it.
            if found is None or (found.id in profiles and found.id not in seen_at):
                continue
            if found.id not in seen_at or at > seen_at[found.id]:
                seen_at[found.id] = at
                profiles[found.id] = context

    # Explicit `peer_id` authors: no binding, so their peer is the account.
    explicit = (
        await db.execute(
            _record_rows(workspace_name)
            .add_columns(message.peer_name, func.count(record.id))
            .where(record.author_binding_id.is_(None))
            .group_by(message.peer_name)
        )
    ).tuples()

    accounts: list[Account] = []
    snapshots: dict[str, dict[str, Any]] = {}
    for b in bindings:
        profile = profiles.get(b.id, {})
        names = [n for n in (b.display_name, profile.get("name")) if n]
        aliases = profile.get("aliases")
        if isinstance(aliases, list):
            names += [a for a in aliases if isinstance(a, str)]  # pyright: ignore[reportUnknownVariableType]
        handle = profile.get("handle")
        digest = profile.get("email_digest")
        account = Account(
            key=b.id,
            source=b.source,
            instance=b.source_instance,
            kind=_KINDS.get(b.key_kind, "external"),
            names=tuple(dict.fromkeys(names)),
            handle=handle if isinstance(handle, str) else None,
            email_digest=digest if isinstance(digest, str) else None,
            bot=profile.get("bot") is True,
            linkable=profile.get("linkable") is not False,
            peer=b.peer_name,
        )
        accounts.append(account)
        snapshots[b.id] = {
            "subject": b.id,
            "kind": account.kind,
            "source": b.source,
            "source_instance": b.source_instance,
            "id": b.key_value if b.key_kind == "external_id" else None,
            "display_name": b.display_name,
            "handle": account.handle,
            "records": counts.get(b.id, 0),
        }
    for peer_name, n in explicit:
        key = EXPLICIT + peer_name
        accounts.append(
            Account(
                key=key,
                source="explicit",
                instance="",
                kind="explicit",
                names=(peer_name,),
                handle=peer_name,
                peer=peer_name,
            )
        )
        snapshots[key] = {
            "subject": key,
            "kind": "explicit",
            "source": "explicit",
            "source_instance": "",
            "id": None,
            "display_name": peer_name,
            "handle": peer_name,
            "records": n,
        }

    # Posts: every record, with its text only when the rules could use it: a
    # link, or a source's name (a self-reference names the other source). A file's
    # text is left out: it isn't its sharer's own words.
    sources = sorted({b.source for b in bindings})
    pattern = r"https?://" + "".join(f"|\\m{s}\\M" for s in sources)
    text = case(
        (_ATTACHMENT_OF.is_not(None), ""),
        (_RECORD_CONTENT.op("~*")(pattern), _RECORD_CONTENT),
        else_="",
    )
    post_rows = await db.execute(
        _record_rows(workspace_name)
        .add_columns(
            record.author_binding_id,
            message.peer_name,
            _RECORD_AT,
            _RECORD_URL,
            record.participant_binding_ids,
            text,
            record.session_name,
        )
        # Newest first, for the text budget.
        .order_by(_RECORD_AT.desc(), record.id.desc())
    )
    posts: list[Post] = []
    budget = MAX_POST_TEXT_CHARS
    for (
        author,
        peer_name,
        at,
        url,
        participants,
        content,
        session_name,
    ) in post_rows.tuples():
        content = content or ""
        if len(content) > budget:
            content = ""
        budget -= len(content)
        posts.append(
            Post(
                author=author or EXPLICIT + peer_name,
                at=at,
                text=content,
                url=url,
                participants=tuple(
                    str(p)
                    for p in (participants if isinstance(participants, list) else [])  # pyright: ignore[reportUnknownVariableType]
                    if isinstance(p, str)
                ),
                session=session_name,
            )
        )
    # Oldest first, as they were written.
    posts.reverse()
    return Inputs(accounts=accounts, posts=posts, snapshots=snapshots)


async def sample_posts(
    db: AsyncSession, workspace_name: str, keys: Iterable[str], per_account: int
) -> dict[str, list[Post]]:
    """Each account's latest `per_account` messages, with their full text.

    `load_inputs` keeps only the text the rules use; the per-pair judge reads
    ordinary messages too, for the accounts it judges. Attached files are left
    out, as there.
    """
    record, message = models.IngestRecord, models.Message
    wanted = set(keys)
    bound = sorted(k for k in wanted if not k.startswith(EXPLICIT))
    explicit = sorted(
        k.removeprefix(EXPLICIT) for k in wanted if k.startswith(EXPLICIT)
    )
    if not bound and not explicit:
        return {}
    author = case(
        (record.author_binding_id.is_not(None), record.author_binding_id),
        else_=literal(EXPLICIT) + message.peer_name,
    )
    ranked = (
        _record_rows(workspace_name)
        .add_columns(
            author.label("author"),
            _RECORD_AT.label("at"),
            _RECORD_CONTENT.label("content"),
            func.row_number()
            .over(
                partition_by=author,
                order_by=(_RECORD_AT.desc(), record.id.desc()),
            )
            .label("n"),
        )
        .where(
            _ATTACHMENT_OF.is_(None),
            or_(
                record.author_binding_id.in_(bound),
                and_(
                    record.author_binding_id.is_(None),
                    message.peer_name.in_(explicit),
                ),
            ),
        )
        .subquery()
    )
    rows = await db.execute(
        select(ranked.c.author, ranked.c.at, ranked.c.content).where(
            ranked.c.n <= per_account
        )
    )
    found: defaultdict[str, list[Post]] = defaultdict(list)
    for key, at, content in rows.tuples():
        found[key].append(Post(author=key, at=at, text=content or ""))
    return dict(found)


async def excluded_peers(db: AsyncSession, workspace_name: str) -> set[str]:
    """The workspace's peers with `observe_me` off: nothing is derived about them."""
    peer = models.Peer
    return set(
        await db.scalars(
            select(peer.name).where(
                peer.tenant_id == models.scoped_tenant_id(),
                peer.workspace_name == workspace_name,
                peer.configuration["observe_me"].as_boolean().is_(False),
            )
        )
    )


async def decided_bots(
    db: AsyncSession, workspace_name: str
) -> tuple[set[str], set[str]]:
    """The accounts a person accepted as bots, and those they said aren't."""
    table = models.IngestSuggestion
    rows = await db.execute(
        select(table.subject_key, table.status).where(
            table.tenant_id == models.scoped_tenant_id(),
            table.workspace_name == workspace_name,
            table.kind == "bot",
            table.status.in_(("accepted", "dismissed")),
        )
    )
    accepted: set[str] = set()
    dismissed: set[str] = set()
    for subject, status in rows.tuples():
        (accepted if status == "accepted" else dismissed).add(subject)
    return accepted, dismissed


def finding_rows(
    workspace_name: str,
    kind: Literal["bot", "noisy_session"],
    findings: Iterable[Finding],
    snapshots: Mapping[str, dict[str, Any]],
    refreshed_at: datetime.datetime,
) -> list[dict[str, Any]]:
    """Rows for `save_suggestions` from the bot rules' findings.

    `snapshots` shows each subject: an account (`load_inputs`), or for a
    noisy session the session itself.
    """
    return [
        {
            "workspace_name": workspace_name,
            "kind": kind,
            "subject_key": f.subject,
            "accounts": [snapshots[f.subject]],
            "confidence": f.confidence,
            "score": f.score,
            "evidence": [
                {"signal": e.signal, "level": e.level, "detail": e.detail}
                for e in f.evidence
            ],
            "stage": "rules",
            "rules_version": BOT_RULES_VERSION,
            "organizer_tokens": 0,
            "status": "open",
            "refreshed_at": refreshed_at,
        }
        for f in findings
    ]


def subject_key(accounts: Sequence[str]) -> str:
    """Two accounts, in sorted order: the same pair is always the same suggestion."""
    return "|".join(sorted(accounts))


async def save_suggestions(
    db: AsyncSession,
    workspace_name: str,
    workspace_id: str,
    found: Iterable[Suggestion],
    snapshots: Mapping[str, dict[str, Any]],
    refreshed_at: datetime.datetime,
    demoted: Mapping[tuple[str, str], str] | None = None,
    withdrawn: Iterable[tuple[str, str]] = (),
    others: Iterable[dict[str, Any]] = (),
    present: Collection[str] = (),
    not_bots: Collection[str] = (),
) -> int:
    """Store a refresh's suggestions; return how many rows it added or updated.

    New pairs are added as `open`. An `open` suggestion the refresh made again
    gets its new evidence, unless a later refresh already wrote it. Accepted
    and dismissed suggestions, and open ones this refresh didn't make, are
    left as they are. `demoted` names earlier open `high` suggestions this
    refresh found would now join two people: they drop to `low`, with why.
    `withdrawn` names pairs whose open suggestions are removed: ones a model
    judged to be two people, and ones a model made earlier that this refresh's
    model work didn't make again. `others` are the bot and noisy-session
    suggestions (`finding_rows`), stored the same way. `present` names the
    accounts the refresh read in records, as writer or participant: a pair
    with one of them is rewritten even if neither account wrote a record.
    `not_bots` names accounts the bot rules no longer suggest on how they
    write (`bots.people_in_other_sources`) and didn't suggest by name this
    refresh: their open bot suggestions are removed.

    Takes the shared workspace fence first, so workspace deletion can't
    interleave, then writes nothing unless the workspace is still the one the
    refresh read (`workspace_id`): a workspace deleted, or deleted and made
    again under its name, after the read gets no suggestions from it. Rows are
    written in key order.
    """
    rows = [
        {
            "workspace_name": workspace_name,
            "kind": "same_peer",
            "subject_key": subject_key(s.accounts),
            "accounts": [snapshots[k] for k in s.accounts],
            "confidence": s.confidence,
            "score": s.score,
            "evidence": [
                {"signal": e.signal, "level": e.level, "detail": e.detail}
                for e in s.evidence
            ],
            "stage": s.stage,
            "rules_version": RULES_VERSION,
            "organizer_tokens": s.tokens,
            "status": "open",
            "refreshed_at": refreshed_at,
        }
        for s in found
    ]
    rows += others
    await take_workspace_fence(db, workspace_name, mode="shared")
    current = await db.scalar(
        select(models.Workspace.id).where(
            models.Workspace.tenant_id == models.scoped_tenant_id(),
            models.Workspace.name == workspace_name,
            models.Workspace.auto_enabled_at.is_not(None),
        )
    )
    if current != workspace_id:
        return 0
    rows.sort(key=lambda r: (r["kind"], r["subject_key"]))
    table = models.IngestSuggestion
    # Each open same-peer suggestion's confidence before this refresh, to log
    # the ones it promotes or drops.
    before: dict[str, str] = {
        key: confidence
        for key, confidence in (
            await db.execute(
                select(table.subject_key, table.confidence).where(
                    table.tenant_id == models.scoped_tenant_id(),
                    table.workspace_name == workspace_name,
                    table.kind == "same_peer",
                    table.status == "open",
                )
            )
        ).tuples()
    }
    after: dict[str, tuple[str, str]] = {}
    """Subject key: (suggestion ID, confidence now), for the rows written."""
    written = 0
    withdrawn_rows: list[models.IngestSuggestion] = []
    if gone := sorted({subject_key(pair) for pair in withdrawn}):
        result = await db.execute(
            delete(table)
            .where(
                table.tenant_id == models.scoped_tenant_id(),
                table.workspace_name == workspace_name,
                table.kind == "same_peer",
                table.status == "open",
                table.subject_key.in_(gone),
            )
            .returning(table)
            .execution_options(synchronize_session=False)
        )
        withdrawn_rows = list(result.scalars().all())
        written += len(withdrawn_rows)
    if cleared := sorted(set(not_bots)):
        result = await db.execute(
            delete(table)
            .where(
                table.tenant_id == models.scoped_tenant_id(),
                table.workspace_name == workspace_name,
                table.kind == "bot",
                table.status == "open",
                table.subject_key.in_(cleared),
            )
            .returning(table.id)
            .execution_options(synchronize_session=False)
        )
        written += len(result.all())
    for pair, reason in sorted((demoted or {}).items()):
        conflict = func.jsonb_build_array(
            func.jsonb_build_object(
                "signal", "conflict", "level", "strong", "detail", reason
            )
        )
        result = await db.execute(
            update(table)
            .where(
                table.tenant_id == models.scoped_tenant_id(),
                table.workspace_name == workspace_name,
                table.kind == "same_peer",
                table.subject_key == subject_key(pair),
                table.status == "open",
                table.confidence == "high",
            )
            .values(
                confidence="low",
                evidence=table.evidence.op("||")(conflict),
                refreshed_at=refreshed_at,
            )
            .returning(table.id)
        )
        for (suggestion_id,) in result.tuples():
            after[subject_key(pair)] = (suggestion_id, "low")
            written += 1
    # A refresh that read no records for a pair (after a reset) never rewrites
    # its open suggestion. One that read records rewrites it, lowering a `high`
    # one to `low` when the rules or the conflict check now say so: keeping a
    # stale `high` would let accepting every `high` suggestion join two people.
    # An account read only as a participant counts as read.
    sighted: list[dict[str, Any]] = []
    blind: list[dict[str, Any]] = []
    shown = set(present)
    for row in rows:
        accounts = cast(list[Mapping[str, Any]], row["accounts"])
        seen = any(a.get("records") or a.get("subject") in shown for a in accounts)
        (sighted if seen else blind).append(row)
    for start in range(0, len(blind), 500):
        statement = pg_insert(table).values(blind[start : start + 500])
        statement = statement.on_conflict_do_nothing(
            constraint="uq_ingest_suggestions_subject"
        ).returning(table.id)
        written += len((await db.execute(statement)).all())
    rows = sighted
    for start in range(0, len(rows), 500):
        statement = pg_insert(table).values(rows[start : start + 500])
        statement = statement.on_conflict_do_update(
            constraint="uq_ingest_suggestions_subject",
            set_={
                name: statement.excluded[name]
                for name in (
                    "accounts",
                    "confidence",
                    "score",
                    "evidence",
                    "stage",
                    "rules_version",
                    "organizer_tokens",
                    "refreshed_at",
                )
            },
            where=(table.status == "open")
            & (table.refreshed_at < statement.excluded.refreshed_at),
        ).returning(table.id, table.kind, table.subject_key, table.confidence)
        for suggestion_id, kind, key, confidence in (
            await db.execute(statement)
        ).tuples():
            written += 1
            if kind == "same_peer":
                after[key] = (suggestion_id, confidence)
    await _log_rescoring(db, workspace_name, before, after, withdrawn_rows)
    return written


async def _log_rescoring(
    db: AsyncSession,
    workspace_name: str,
    before: Mapping[str, str],
    after: Mapping[str, tuple[str, str]],
    withdrawn: Sequence[models.IngestSuggestion],
) -> None:
    """Log what a refresh did to open same-peer suggestions: `promoted` for
    one that rose from `low` to `high`, `dropped` for one that fell from `high`
    to `low` or was withdrawn while `high`. A new suggestion isn't logged, nor
    a `low` one withdrawn: neither ever placed a record."""
    withdrawn = [row for row in withdrawn if row.confidence == "high"]
    changes: dict[str, Action] = {}
    for key, (suggestion_id, confidence) in after.items():
        was = before.get(key)
        if was == "low" and confidence == "high":
            changes[suggestion_id] = "promoted"
        elif was == "high" and confidence == "low":
            changes[suggestion_id] = "dropped"
    if not changes and not withdrawn:
        return
    table = models.IngestSuggestion
    changed = list(
        await db.scalars(
            select(table)
            .where(
                table.tenant_id == models.scoped_tenant_id(),
                table.id.in_(sorted(changes)),
            )
            .order_by(table.id)
        )
    )
    subjects = {a["subject"] for row in (*changed, *withdrawn) for a in row.accounts}
    peers = await current_peers(db, workspace_name, sorted(subjects))
    for row in changed:
        await log_decision(
            db,
            workspace_name,
            action=changes[row.id],
            actor="organizer",
            suggestion=row,
            peers=peers,
        )
    for row in sorted(withdrawn, key=lambda r: r.id):
        await log_decision(
            db,
            workspace_name,
            action="dropped",
            actor="organizer",
            suggestion=row,
            peers=peers,
        )


async def open_high_pairs(
    db: AsyncSession, workspace_name: str
) -> list[tuple[str, str]]:
    """The account pairs of the workspace's open `high` suggestions."""
    table = models.IngestSuggestion
    return await _same_peer_pairs(
        db, workspace_name, table.status == "open", table.confidence == "high"
    )


async def open_pairs(db: AsyncSession, workspace_name: str) -> list[tuple[str, str]]:
    """The account pairs of the workspace's open suggestions."""
    table = models.IngestSuggestion
    return await _same_peer_pairs(db, workspace_name, table.status == "open")


async def applied_pairs(
    db: AsyncSession, workspace_name: str
) -> dict[tuple[str, str], str]:
    """The workspace's links the organizer applied and no person has confirmed:
    each account pair, with its suggestion's ID."""
    table = models.IngestSuggestion
    rows = await db.execute(
        select(table.subject_key, table.id).where(
            table.tenant_id == models.scoped_tenant_id(),
            table.workspace_name == workspace_name,
            table.kind == "same_peer",
            table.status == "applied",
        )
    )
    applied: dict[tuple[str, str], str] = {}
    for key, suggestion_id in rows.tuples():
        first, _, second = key.partition("|")
        if first and second:
            applied[(first, second)] = suggestion_id
    return applied


async def open_model_pairs(
    db: AsyncSession, workspace_name: str
) -> list[tuple[str, str]]:
    """The account pairs of the workspace's open suggestions a model made."""
    table = models.IngestSuggestion
    return await _same_peer_pairs(
        db, workspace_name, table.status == "open", table.stage == "model"
    )


async def dismissed_pairs(
    db: AsyncSession, workspace_name: str
) -> list[tuple[str, str]]:
    """The account pairs a person dismissed in the workspace."""
    return await _same_peer_pairs(
        db, workspace_name, models.IngestSuggestion.status == "dismissed"
    )


async def _same_peer_pairs(
    db: AsyncSession, workspace_name: str, *where: ColumnElement[bool]
) -> list[tuple[str, str]]:
    table = models.IngestSuggestion
    keys = await db.scalars(
        select(table.subject_key).where(
            table.tenant_id == models.scoped_tenant_id(),
            table.workspace_name == workspace_name,
            table.kind == "same_peer",
            *where,
        )
    )
    pairs: list[tuple[str, str]] = []
    for key in keys:
        first, _, second = key.partition("|")
        if first and second:
            pairs.append((first, second))
    return pairs


# ---------------------------------------------------------------------------
# Reading, accepting and dismissing
# ---------------------------------------------------------------------------


def already_linked() -> ColumnElement[bool]:
    """Whether an open `same_peer` suggestion's accounts are already one peer.

    Several accounts of one person are linked through a pair at a time, so the
    other pairs among them stay open with nothing left to decide. They're
    judged by the accounts' bindings now: one an unlink splits again is a
    question again.
    """
    table = models.IngestSuggestion
    binding = models.IngestPeerBinding
    account = func.jsonb_array_elements(table.accounts).table_valued("value")
    subject = account.c.value.op("->>")("subject")
    peer = func.coalesce(
        binding.peer_name,
        case(
            (subject.startswith(EXPLICIT), func.substr(subject, len(EXPLICIT) + 1)),
            else_=None,
        ),
    )
    one_peer = (
        select(
            and_(
                func.count(peer.distinct()) == 1,
                func.count().filter(peer.is_(None)) == 0,
            )
        )
        .select_from(account)
        .outerjoin(
            binding,
            (binding.tenant_id == models.scoped_tenant_id())
            & (binding.workspace_name == table.workspace_name)
            & (binding.id == subject),
        )
        .correlate(table)
        .scalar_subquery()
    )
    return and_(table.kind == "same_peer", table.status == "open", one_peer)


def suggestions_query(
    workspace_name: str,
    *,
    status: str | None,
    confidence: str | None,
    stage: str | None = None,
    kind: str | None = None,
    include_linked: bool = True,
) -> Select[tuple[models.IngestSuggestion]]:
    """A workspace's suggestions, best first.

    Without `include_linked`, open same-peer suggestions whose accounts are
    already one peer (`already_linked`) are left out.
    """
    table = models.IngestSuggestion
    query = select(table).where(
        table.tenant_id == models.scoped_tenant_id(),
        table.workspace_name == workspace_name,
    )
    if not include_linked:
        query = query.where(not_(already_linked()))
    if status is not None:
        query = query.where(table.status == status)
    if confidence is not None:
        query = query.where(table.confidence == confidence)
    if stage is not None:
        query = query.where(table.stage == stage)
    if kind is not None:
        query = query.where(table.kind == kind)
    return query.order_by(table.score.desc(), table.id)


async def current_peers(
    db: AsyncSession, workspace_name: str, subjects: Iterable[str]
) -> dict[str, str]:
    """The peer each account maps to now; a missing binding is left out."""
    wanted = set(subjects)
    peers = {s: s.removeprefix(EXPLICIT) for s in wanted if s.startswith(EXPLICIT)}
    ids = sorted(s for s in wanted if not s.startswith(EXPLICIT))
    if ids:
        binding = models.IngestPeerBinding
        rows = await db.execute(
            select(binding.id, binding.peer_name).where(
                binding.tenant_id == models.scoped_tenant_id(),
                binding.workspace_name == workspace_name,
                binding.id.in_(ids),
            )
        )
        peers.update({binding_id: name for binding_id, name in rows.tuples()})
    return peers


def to_schema(
    row: models.IngestSuggestion,
    peers: Mapping[str, str],
    excluded: Collection[str] = (),
    keeps: str | None = None,
) -> schemas.IngestSuggestion:
    """A stored suggestion as the API shows it.

    `peers` maps each account to the person it maps to now (`current_peers`).
    `excluded` names the subjects of bot and noisy-session suggestions that
    aren't modeled now (`excluded_subjects`). `keeps` is the person accepting
    a same-peer suggestion keeps (`kept_peers`).
    """
    accounts: list[schemas.IngestSuggestionAccount] = []
    session: schemas.IngestSuggestionSession | None = None
    if row.kind == "noisy_session":
        snapshot = row.accounts[0]
        session = schemas.IngestSuggestionSession(
            session_id=snapshot["subject"],
            display_name=snapshot.get("display_name"),
            source=snapshot.get("source"),
            source_instance=snapshot.get("source_instance"),
            records=snapshot.get("records", 0),
        )
    else:
        accounts = [
            schemas.IngestSuggestionAccount(
                source=a["source"],
                source_instance=a["source_instance"],
                id=a.get("id"),
                display_name=a.get("display_name"),
                handle=a.get("handle"),
                peer_id=peers.get(a["subject"]),
                records=a.get("records", 0),
            )
            for a in row.accounts
        ]
    now = [peers.get(a["subject"]) for a in row.accounts]
    return schemas.IngestSuggestion(
        id=row.id,
        kind=row.kind,  # pyright: ignore[reportArgumentType]
        confidence=row.confidence,  # pyright: ignore[reportArgumentType]
        score=row.score,
        status=row.status,  # pyright: ignore[reportArgumentType]
        linked=row.kind == "same_peer" and None not in now and len(set(now)) == 1,
        excluded=row.kind != "same_peer" and row.subject_key in excluded,
        keeps=keeps if row.kind == "same_peer" else None,
        accounts=accounts,
        session=session,
        evidence=[schemas.IngestSuggestionEvidence(**e) for e in row.evidence],
        stage=row.stage,  # pyright: ignore[reportArgumentType]
        refreshed_at=row.refreshed_at,
    )


async def _peers_not_modeled(
    db: AsyncSession, workspace_name: str, names: Iterable[str]
) -> set[str]:
    peer = models.Peer
    return set(
        await db.scalars(
            select(peer.name).where(
                peer.tenant_id == models.scoped_tenant_id(),
                peer.workspace_name == workspace_name,
                peer.name.in_(sorted(set(names))),
                peer.configuration["observe_me"].as_boolean().is_(False),
            )
        )
    )


async def excluded_subjects(
    db: AsyncSession,
    workspace: models.Workspace,
    rows: Iterable[models.IngestSuggestion],
) -> set[str]:
    """The subjects of bot and noisy-session suggestions that aren't modeled now.

    A bot's person has `observe_me` off. A session's reasoning is off as
    `utils.config_helpers.get_configuration` resolves it (the session's
    setting, else the workspace's, else the server default).
    """
    rows = list(rows)
    found: set[str] = set()
    if bots := [r.subject_key for r in rows if r.kind == "bot"]:
        peers = await current_peers(db, workspace.name, bots)
        off = await _peers_not_modeled(db, workspace.name, peers.values())
        found |= {subject for subject in bots if peers.get(subject) in off}
    if sessions := sorted({r.subject_key for r in rows if r.kind == "noisy_session"}):
        table = models.Session
        configured = await db.execute(
            select(table.name, table.configuration).where(
                table.tenant_id == models.scoped_tenant_id(),
                table.workspace_name == workspace.name,
                table.name.in_(sessions),
            )
        )
        for name, configuration in configured.tuples():
            resolved = get_configuration(
                None, models.Session(configuration=configuration or {}), workspace
            )
            if not resolved.reasoning.enabled:
                found.add(name)
    return found


async def _lock_suggestion_memberships(
    db: AsyncSession, workspace_name: str, suggestion_id: str
) -> None:
    """Take the membership locks a link of the suggestion's people can need.

    Read without a row lock: the caller holds the exclusive workspace fence,
    which every writer of links and suggestions takes, so the suggestion and
    who its accounts map to can't change before the row locks.
    """
    table = models.IngestSuggestion
    row = await db.scalar(
        select(table).where(
            table.tenant_id == models.scoped_tenant_id(),
            table.workspace_name == workspace_name,
            table.id == suggestion_id,
        )
    )
    if row is None or row.kind != "same_peer":
        return
    peers = await current_peers(
        db, workspace_name, [a["subject"] for a in row.accounts]
    )
    await lock_memberships(db, workspace_name, peers=sorted(set(peers.values())))


async def _locked(
    db: AsyncSession, workspace_name: str, suggestion_id: str
) -> models.IngestSuggestion:
    table = models.IngestSuggestion
    row = await db.scalar(
        select(table)
        .where(
            table.tenant_id == models.scoped_tenant_id(),
            table.workspace_name == workspace_name,
            table.id == suggestion_id,
        )
        .with_for_update()
    )
    if row is None:
        raise ResourceNotFoundException(f"Suggestion {suggestion_id} not found")
    return row


@dataclass(frozen=True)
class _PeerFacts:
    """What picks the person accepting a suggestion keeps."""

    # Peers a link can't merge away.
    unmergeable: set[str]
    # Words of a person's name in the name each imported peer was made from.
    name_words: dict[str, int]
    # People held for review after the dry run: they rank below everyone else,
    # so a link keeps the person already in the workspace.
    held: set[str] = field(default_factory=set)


async def _peer_facts(
    db: AsyncSession, workspace_name: str, names: Iterable[str]
) -> _PeerFacts:
    """Of `names`, the peers a link can't merge away, and each one's name.

    Link merges away only a person an import created for a source account, so
    a peer anything else made is kept: an explicit peer, or one made by hand
    that an account was linked into. So is a peer holding an account without a
    source ID (a provisional or source account). An imported peer's name is
    the display name of the account it was made for, which stays its name
    when other accounts are linked into it.
    """
    wanted = sorted(set(names))
    if not wanted:
        return _PeerFacts(set(), {})
    owners = {
        name: owner
        for name, owner in (
            await db.execute(
                select(
                    models.Peer.name,
                    models.Peer.internal_metadata["ingest"]["binding_id"].astext,
                ).where(
                    models.Peer.tenant_id == models.scoped_tenant_id(),
                    models.Peer.workspace_name == workspace_name,
                    models.Peer.name.in_(wanted),
                )
            )
        ).tuples()
        if owner is not None
    }
    binding = models.IngestPeerBinding
    rows = await db.execute(
        select(binding.id, binding.display_name).where(
            binding.tenant_id == models.scoped_tenant_id(),
            binding.workspace_name == workspace_name,
            binding.id.in_(sorted(set(owners.values()))),
        )
    )
    display_names = {binding_id: name for binding_id, name in rows.tuples()}
    holds_unmergeable = set(
        await db.scalars(
            select(binding.peer_name).where(
                binding.tenant_id == models.scoped_tenant_id(),
                binding.workspace_name == workspace_name,
                binding.peer_name.in_(wanted),
                binding.key_kind != "external_id",
            )
        )
    )
    return _PeerFacts(
        held=await held_peers(db, workspace_name, wanted),
        unmergeable=(set(wanted) - owners.keys()) | holds_unmergeable,
        name_words={
            name: _name_words(display_names.get(owner))
            for name, owner in owners.items()
        },
    )


def _is_name_word(word: str) -> bool:
    """Letters and their marks, maybe joined: not a handle, emoji or pronoun tag."""
    chars = [c for c in unicodedata.normalize("NFC", word) if c not in _NAME_JOINERS]
    return (
        bool(chars)
        and unicodedata.category(chars[0]).startswith("L")
        and all(unicodedata.category(c)[0] in "LM" for c in chars)
    )


def _name_words(name: str | None) -> int:
    """How many words of a person's name `name` has."""
    return sum(1 for word in (name or "").split() if _is_name_word(word))


def _kept_order(
    row: models.IngestSuggestion, peers: Mapping[str, str], facts: _PeerFacts
) -> list[str]:
    """The suggestion's people, the one accepting keeps first.

    A peer a link can't merge away comes first, and a person held for review
    comes after everyone who isn't. Otherwise the person whose name is most
    complete ("Alex Kim" over "Alex" or "alex_d"), so a team's
    people keep their full names whichever source has more of their records;
    then the account with more records when the suggestion was made; on a
    tie, the suggestion's first account. A person is ranked by its own name,
    not the account's: an account linked into "Alex Kim" earlier counts as
    "Alex Kim".
    """

    def rank(account: Mapping[str, Any]) -> tuple[bool, bool, int, int]:
        peer = peers[account["subject"]]
        must_keep = peer in facts.unmergeable or account["kind"] in (
            "explicit",
            "provisional",
            "source",
        )
        words = facts.name_words.get(peer, _name_words(account.get("display_name")))
        return (
            must_keep,
            peer not in facts.held,
            words,
            int(account.get("records", 0)),
        )

    # A stable sort: on a tie the first account stays first.
    ordered = sorted(row.accounts, key=rank, reverse=True)
    return list(dict.fromkeys(peers[a["subject"]] for a in ordered))


async def unlinkable_held(
    db: AsyncSession,
    workspace_name: str,
    rows: Sequence[models.IngestSuggestion],
) -> set[str]:
    """The IDs of the same-peer suggestions nobody can apply to a held person.

    A held account an import matched by name only (no ID in its source) can't be
    merged away, so it ranks first, and a link that keeps it would merge away a
    person who isn't held: the organizer refuses that, and so does a person's
    accept. Such a suggestion can never place the held person, so it doesn't
    keep it waiting out its hold window.
    """
    pending = [row for row in rows if row.kind == "same_peer"]
    peers = await current_peers(
        db, workspace_name, {a["subject"] for row in pending for a in row.accounts}
    )
    pending = [
        row
        for row in pending
        if all(a["subject"] in peers for a in row.accounts)
        and len({peers[a["subject"]] for a in row.accounts}) > 1
    ]
    if not pending:
        return set()
    facts = await _peer_facts(
        db,
        workspace_name,
        {peers[a["subject"]] for row in pending for a in row.accounts},
    )
    stuck: set[str] = set()
    for row in pending:
        order = _kept_order(row, peers, facts)
        if order[0] in facts.held and not set(order[1:]) <= facts.held:
            stuck.add(row.id)
    return stuck


async def kept_peers(
    db: AsyncSession,
    workspace_name: str,
    rows: Sequence[models.IngestSuggestion],
    peers: Mapping[str, str],
) -> dict[str, str]:
    """The person accepting each suggestion would keep, by suggestion ID.

    Only for a same-peer suggestion that accepting would link: not
    dismissed, both accounts still there and not one person yet.
    """
    pending = [
        row
        for row in rows
        if row.kind == "same_peer"
        and row.status != "dismissed"
        and all(a["subject"] in peers for a in row.accounts)
        and len({peers[a["subject"]] for a in row.accounts}) > 1
    ]
    facts = await _peer_facts(
        db,
        workspace_name,
        (peers[a["subject"]] for row in pending for a in row.accounts),
    )
    return {row.id: _kept_order(row, peers, facts)[0] for row in pending}


async def _exclude_account(
    db: AsyncSession, workspace_name: str, row: models.IngestSuggestion
) -> None:
    """Turn `observe_me` off for a bot suggestion's person.

    Only a person the import created for this account and holding no other
    account: an explicit peer, one made by hand, or one an account was linked
    into may be someone else too, and excluding it would stop modeling them.
    """
    peers = await current_peers(db, workspace_name, [row.subject_key])
    if (peer_name := peers.get(row.subject_key)) is None:
        raise ResourceNotFoundException(
            f"The account of suggestion {row.id} no longer exists"
        )
    binding = models.IngestPeerBinding
    others = await db.scalar(
        select(func.count(binding.id)).where(
            binding.tenant_id == models.scoped_tenant_id(),
            binding.workspace_name == workspace_name,
            binding.peer_name == peer_name,
            binding.id != row.subject_key,
        )
    )
    peer = models.Peer
    created_for = await db.scalar(
        select(peer.internal_metadata["ingest"]["binding_id"].astext).where(
            peer.tenant_id == models.scoped_tenant_id(),
            peer.workspace_name == workspace_name,
            peer.name == peer_name,
        )
    )
    if others or created_for != row.subject_key:
        raise ConflictException(
            f"{peer_name} may be someone else too; take this account out with"
            + " POST /ingest/unlink first."
        )
    await db.execute(
        update(peer)
        .where(
            peer.tenant_id == models.scoped_tenant_id(),
            peer.workspace_name == workspace_name,
            peer.name == peer_name,
        )
        .values(
            configuration=func.coalesce(peer.configuration, literal({}, JSONB)).op(
                "||"
            )(literal({"observe_me": False}, JSONB))
        )
    )


async def _exclude_session(
    db: AsyncSession, workspace_name: str, row: models.IngestSuggestion
) -> None:
    """Turn reasoning off for a noisy-session suggestion's session; summaries go on."""
    table = models.Session
    where = (
        table.tenant_id == models.scoped_tenant_id(),
        table.workspace_name == workspace_name,
        table.name == row.subject_key,
        table.is_active.is_(True),
    )
    found = (
        await db.execute(select(table.configuration).where(*where).with_for_update())
    ).one_or_none()
    if found is None:
        raise ResourceNotFoundException(
            f"The session of suggestion {row.id} no longer exists"
        )
    configuration: dict[str, Any] = dict(found[0] or {})
    reasoning = configuration.get("reasoning")
    configuration["reasoning"] = {
        **(cast(dict[str, Any], reasoning) if isinstance(reasoning, dict) else {}),
        "enabled": False,
    }
    await db.execute(update(table).where(*where).values(configuration=configuration))


async def accept_suggestion(
    db: AsyncSession,
    workspace_name: str,
    suggestion_id: str,
    keep: str | None,
    *,
    actor: Actor = "person",
    released: list[HoldOutcome] | None = None,
) -> tuple[models.IngestSuggestion, schemas.IngestLinkResult | None]:
    """Act on a suggestion, and mark it decided; log the decision.

    A `same_peer` suggestion links its two accounts into one person (a pair
    already on one person has nothing to link); a `bot` one turns `observe_me`
    off for the account's person; a `noisy_session` one turns reasoning off
    for the session. Takes the exclusive workspace fence before any row lock,
    as link does.

    A person's accept marks it `accepted`, which also confirms one the
    organizer applied. The organizer (`actor="organizer"`) acts only on an
    open, `high`, `same_peer` suggestion, and marks it `applied`: during the
    dry run, or after it when everyone it would merge away is held for review
    (the held records are released onto the kept person, and what that wrote
    is appended to `released`). Anything else is refused, and the suggestion
    is left as it was.

    Raises:
        ResourceNotFoundException: no such suggestion, or its account or session
            is gone.
        ConflictException: it was dismissed, `keep` isn't one of its people, the
            link is refused (see `link_peers_logged`), a bot's person holds
            other accounts too, or the organizer may not act on it.
        ValidationException: `keep` given for a suggestion that links no one.
    """
    await take_workspace_fence(db, workspace_name, mode="exclusive")
    await _lock_suggestion_memberships(db, workspace_name, suggestion_id)
    row = await _locked(db, workspace_name, suggestion_id)
    if row.status == "dismissed":
        instead = {
            "same_peer": "link the people with POST /ingest/link instead.",
            "bot": "turn observe_me off for the person instead.",
            "noisy_session": "turn reasoning off for the session instead.",
        }
        raise ConflictException(
            f"Suggestion {suggestion_id} was dismissed; {instead[row.kind]}"
        )
    refused = ConflictException(
        "The organizer applies only open, high, same_peer suggestions, during"
        + " the dry run or for people held for review; "
        + f"{suggestion_id} is left for a person"
    )
    if actor == "organizer" and (
        row.status != "open" or row.kind != "same_peer" or row.confidence != "high"
    ):
        raise refused
    if keep is not None and row.kind != "same_peer":
        raise ValidationException("keep applies only to a same_peer suggestion")
    subjects = [a["subject"] for a in row.accounts]
    peers = await current_peers(db, workspace_name, subjects)
    result: schemas.IngestLinkResult | None = None
    moved: list[dict[str, Any]] = []
    if row.kind == "bot":
        await _exclude_account(db, workspace_name, row)
    elif row.kind == "noisy_session":
        await _exclude_session(db, workspace_name, row)
    else:
        if missing := [s for s in subjects if s not in peers]:
            raise ResourceNotFoundException(
                f"An account of suggestion {suggestion_id} no longer exists: {missing}"
            )
        facts = await _peer_facts(db, workspace_name, peers.values())
        order = _kept_order(row, peers, facts)
        if (
            actor == "organizer"
            and not await in_dry_run(db, workspace_name)
            and not (len(order) > 1 and set(order[1:]) <= facts.held)
        ):
            raise refused
        if len(order) > 1:
            if keep is not None:
                if keep not in order:
                    raise ConflictException(
                        f"Keep one of the suggestion's people: {', '.join(order)}"
                    )
                order = [keep, *(p for p in order if p != keep)]
            result, moved = await link_peers_logged(
                db, workspace_name, order, released=released
            )
    status = "applied" if actor == "organizer" else "accepted"
    # Logged when the status changes, and whenever the accept moved bindings:
    # accepting again after an unlink links again, and undo reads that link.
    if row.status != status or moved:
        await db.execute(
            update(models.IngestSuggestion)
            .where(
                models.IngestSuggestion.tenant_id == row.tenant_id,
                models.IngestSuggestion.id == row.id,
            )
            .values(status=status, decided_at=func.statement_timestamp())
        )
        await log_decision(
            db,
            workspace_name,
            action=status,
            actor=actor,
            suggestion=row,
            peers=peers,
            peer_name=result.peer_id if result is not None else None,
            merged=result.merged if result is not None else (),
            moved_records=result.moved_records if result is not None else 0,
            moved_bindings=moved,
        )
    await db.refresh(row)
    return row, result


async def dismiss_suggestion(
    db: AsyncSession, workspace_name: str, suggestion_id: str
) -> models.IngestSuggestion:
    """Mark an open suggestion dismissed, and log it; a refresh never brings it back.

    Raises:
        ResourceNotFoundException: no such suggestion.
        ConflictException: it was already accepted, or applied.
    """
    await take_workspace_fence(db, workspace_name, mode="shared")
    row = await _locked(db, workspace_name, suggestion_id)
    if row.status == "applied":
        raise ConflictException(
            f"Suggestion {suggestion_id} was applied by the organizer; undo it"
            + f" with POST /ingest/suggestions/{suggestion_id}/undo."
        )
    if row.status == "accepted":
        undo = {
            "same_peer": "take an account back out with POST /ingest/unlink.",
            "bot": "turn observe_me back on for the person to model them again.",
            "noisy_session": "turn reasoning back on for the session instead.",
        }
        raise ConflictException(
            f"Suggestion {suggestion_id} was accepted; {undo[row.kind]}"
        )
    if row.status == "open":
        await db.execute(
            update(models.IngestSuggestion)
            .where(
                models.IngestSuggestion.tenant_id == row.tenant_id,
                models.IngestSuggestion.id == row.id,
            )
            .values(status="dismissed", decided_at=func.statement_timestamp())
        )
        await log_decision(
            db,
            workspace_name,
            action="dismissed",
            actor="person",
            suggestion=row,
            peers=await current_peers(
                db, workspace_name, [a["subject"] for a in row.accounts]
            ),
        )
        await db.refresh(row)
    return row


async def undo_suggestion(
    db: AsyncSession, workspace_name: str, suggestion_id: str
) -> tuple[models.IngestSuggestion, list[schemas.IngestUnlinkResult]]:
    """Take back the link an applied or accepted `same_peer` suggestion made.

    Only during the dry run, when the link moved stored records: every account
    binding the link moved goes back to the person it mapped to before, with
    its records and sessions (`restore_bindings`), so people merged into a
    merged person by an earlier link go back to that person too. The
    suggestion is marked dismissed, so the organizer never applies it again.
    An account unlinked by hand since stays where it is. Logged as `undone`.

    Raises:
        ResourceNotFoundException: no such suggestion.
        ConflictException: it isn't an applied or accepted `same_peer`
            suggestion, the dry run has ended, the kept person has since been
            linked into another, an account can't go back, or no decision
            recorded an account it moved.
    """
    return await _take_back(
        db, workspace_name, suggestion_id, statuses=("applied", "accepted")
    )


async def drop_suggestion(
    db: AsyncSession, workspace_name: str, suggestion_id: str, reason: str
) -> tuple[models.IngestSuggestion, list[schemas.IngestUnlinkResult]]:
    """Take back a link the organizer applied that evidence now contradicts.

    As `undo_suggestion`, for an `applied` suggestion only: a link a person
    accepted is theirs. The suggestion goes back to `open` at `low`, with
    `reason` as conflict evidence, for a person to decide. Logged as
    `dropped` by the organizer.

    Raises:
        ResourceNotFoundException: no such suggestion.
        ConflictException: it isn't an applied `same_peer` suggestion, the
            dry run has ended, a later link into the same peer still stands
            on it (`_refuse_if_built_on`), an account can't go back, or no
            decision recorded an account it moved.
    """
    return await _take_back(
        db, workspace_name, suggestion_id, statuses=("applied",), reason=reason
    )


async def _take_back(
    db: AsyncSession,
    workspace_name: str,
    suggestion_id: str,
    *,
    statuses: tuple[str, ...],
    reason: str | None = None,
) -> tuple[models.IngestSuggestion, list[schemas.IngestUnlinkResult]]:
    """Undo (`reason` None, by a person) or drop (by the organizer) a link."""
    await take_workspace_fence(db, workspace_name, mode="exclusive")
    # The link to take back: the decision that moved bindings. A person's
    # accept that confirmed an applied link moved none.
    decision = models.IngestDecision
    linked = await db.scalar(
        select(decision)
        .where(
            decision.tenant_id == models.scoped_tenant_id(),
            decision.workspace_name == workspace_name,
            decision.suggestion_id == suggestion_id,
            decision.action.in_(("applied", "accepted")),
            func.jsonb_array_length(decision.moved_bindings) > 0,
        )
        .order_by(decision.created_at.desc(), decision.id.desc())
        .limit(1)
    )
    moved = list(linked.moved_bindings) if linked is not None else []
    kept = linked.peer_name if linked is not None else None
    if kept is not None:
        await lock_memberships(
            db,
            workspace_name,
            peers=[kept],
            binding_ids=[m["subject"] for m in moved],
        )
    row = await _locked(db, workspace_name, suggestion_id)
    if row.kind != "same_peer" or row.status not in statuses:
        wanted = " or ".join(statuses)
        raise ConflictException(
            f"Only an {wanted} same_peer suggestion can be"
            + (" undone" if reason is None else " dropped")
            + f"; {suggestion_id} is a {row.status} {row.kind} suggestion"
        )
    if not await in_dry_run(db, workspace_name):
        raise ConflictException(
            "The workspace's dry run has ended: a link can't be undone once memory"
            + " may have been built from it."
        )
    if kept is None or not moved:
        # No logged decision moved an account (a link made before decisions were
        # logged, say): there is nothing to restore, so the suggestion stays
        # as it is rather than read as undone while its accounts stay linked.
        raise ConflictException(
            f"Suggestion {suggestion_id} has no recorded link to take back;"
            + " unlink its accounts instead."
        )
    peers = await current_peers(
        db, workspace_name, [a["subject"] for a in row.accounts]
    )
    # The bindings going back: those of the link still on the kept person.
    now_on = await current_peers(db, workspace_name, [m["subject"] for m in moved])
    restoring = sorted(s for s, name in now_on.items() if name == kept)
    if reason is not None and linked is not None:
        going_back = {m["subject"]: m["peer_id"] for m in moved}
        await _refuse_if_built_on(
            db, workspace_name, linked, {s: going_back[s] for s in restoring}
        )
    unlinked = await restore_bindings(db, workspace_name, kept, moved)
    table = models.IngestSuggestion
    if reason is None:
        values: dict[str, Any] = {
            "status": "dismissed",
            "decided_at": func.statement_timestamp(),
        }
    else:
        conflict = func.jsonb_build_array(
            func.jsonb_build_object(
                "signal", "conflict", "level", "strong", "detail", reason
            )
        )
        values = {
            "status": "open",
            "confidence": "low",
            "evidence": table.evidence.op("||")(conflict),
            "decided_at": None,
        }
    await db.execute(
        update(table)
        .where(table.tenant_id == row.tenant_id, table.id == row.id)
        .values(**values)
    )
    if reason is not None:
        # Logged as it is now, with the conflict that dropped it.
        await db.refresh(row)
    await log_decision(
        db,
        workspace_name,
        action="undone" if reason is None else "dropped",
        actor="person" if reason is None else "organizer",
        suggestion=row,
        peers=peers,
        peer_name=kept,
        merged=sorted({u.peer_id for u in unlinked}),
        moved_records=sum(u.moved_records for u in unlinked),
        # Every binding sent back, with the person it was on until now, so the
        # log of an account the link carried along shows it going back too.
        moved_bindings=[{"subject": s, "peer_id": kept} for s in restoring],
    )
    await db.refresh(row)
    return row, unlinked


async def _refuse_if_built_on(
    db: AsyncSession,
    workspace_name: str,
    linked: models.IngestDecision,
    going_back: Mapping[str, str],
) -> None:
    """Refuse to drop a link that a later link still stands on.

    A later link (a person's accept or link, or another the organizer applied)
    may have joined an account to one this link brought, or confirmed two
    accounts this link put together; a person's direct link into the kept
    person counts as joining every account it held. `going_back` maps each binding the drop
    would send back to the person it goes to. If the accounts of a later link
    that are on one person now would end up on different people, taking this
    link back would split them, so a person decides.

    Raises:
        ConflictException: a later link still stands on this one.
    """
    decision = models.IngestDecision
    later = (
        await db.execute(
            select(
                decision.action,
                decision.peer_name,
                decision.accounts,
                decision.moved_bindings,
            ).where(
                decision.tenant_id == models.scoped_tenant_id(),
                decision.workspace_name == workspace_name,
                decision.action.in_(("applied", "accepted", "linked")),
                decision.created_at > linked.created_at,
            )
        )
    ).all()
    groups: list[set[str]] = [
        {a["subject"] for a in accounts}
        | {m["subject"] for m in moved}
        # A person linked into the kept person joins every account it held,
        # these among them.
        | (
            set(going_back)
            if action == "linked" and into == linked.peer_name
            else set()
        )
        for action, into, accounts, moved in later
    ]
    groups = [g for g in groups if g & going_back.keys()]
    now_on = await current_peers(db, workspace_name, {s for g in groups for s in g})
    for group in groups:
        for person in {now_on[s] for s in group if s in now_on}:
            together = [s for s in group if now_on.get(s) == person]
            if len({going_back.get(s, person) for s in together}) > 1:
                raise ConflictException(
                    f"A later link still stands on this one at {person}; a person"
                    + " decides whether to undo it"
                )


async def suggestion_counts(
    db: AsyncSession, workspace_name: str
) -> dict[tuple[str, str, str], int]:
    """Open suggestions by (kind, stage, confidence).

    Same-peer ones whose accounts are already one peer (`already_linked`)
    aren't counted: there's nothing left to decide.
    """
    table = models.IngestSuggestion
    counts: defaultdict[tuple[str, str, str], int] = defaultdict(int)
    rows = await db.execute(
        select(table.kind, table.stage, table.confidence, func.count(table.id))
        .where(
            table.tenant_id == models.scoped_tenant_id(),
            table.workspace_name == workspace_name,
            table.status == "open",
            not_(already_linked()),
        )
        .group_by(table.kind, table.stage, table.confidence)
    )
    for kind, stage, confidence, n in rows.tuples():
        counts[(kind, stage, confidence)] = n
    return dict(counts)


def refreshing_clause(work_unit_key: str) -> Any:
    """Whether a refresh of a workspace's suggestions is waiting or running.

    `work_unit_key` is the workspace's organize work unit, which names it.
    """
    return or_(
        select(models.QueueItem.id)
        .where(
            models.QueueItem.work_unit_key == work_unit_key,
            models.QueueItem.processed == False,  # noqa: E712
        )
        .exists(),
        select(models.ActiveQueueSession.id)
        .where(models.ActiveQueueSession.work_unit_key == work_unit_key)
        .exists(),
    )
